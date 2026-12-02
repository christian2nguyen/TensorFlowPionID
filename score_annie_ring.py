#!/usr/bin/env python3
"""Apply the ANNIE PMT ring CNN to ROOT events."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import tensorflow as tf

from annie_pmt_response import (
    PMT_RESPONSE_CHOICES,
    PMT_TUNE_VARIANT_CHOICES,
    PMTResponse,
)
from annie_ring_images import DEFAULT_GEOMETRY, PMTGeometry, iterate_ring_images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("root_files", nargs="+", type=Path)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--output", type=Path, default=Path("annie_ring_scores.csv"))
    parser.add_argument("--chunk-size", default="100 MB")
    parser.add_argument("--all-events", action="store_true")
    parser.add_argument(
        "--pion-threshold",
        "--threshold",
        dest="pion_threshold",
        type=float,
        help="Override the pion cut stored in the model metadata",
    )
    parser.add_argument(
        "--fv-threshold",
        type=float,
        help="Override the independent FV cut stored in the model metadata",
    )
    parser.add_argument(
        "--numu-threshold",
        type=float,
        help="Override the independent numu cut stored in the model metadata",
    )
    parser.add_argument(
        "--pmt-response",
        choices=PMT_RESPONSE_CHOICES,
        default="raw",
        help="Use raw for detector data; tuned may be used for simulated input",
    )
    parser.add_argument(
        "--pmt-response-calibration",
        type=Path,
        help="all-PMT calibration ROOT file required for --pmt-response tuned",
    )
    parser.add_argument(
        "--pmt-tune-variant",
        choices=PMT_TUNE_VARIANT_CHOICES,
        help="Defaults to the tune variant stored with the trained model",
    )
    args = parser.parse_args()
    for option, value in (
        ("--pion-threshold", args.pion_threshold),
        ("--fv-threshold", args.fv_threshold),
        ("--numu-threshold", args.numu_threshold),
    ):
        if value is not None and not 0.0 <= value <= 1.0:
            parser.error(f"{option} must be between 0 and 1")

    metadata = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("model_type") != "annie_pion_ring_cnn":
        raise ValueError("The supplied model is not an ANNIE ring CNN")
    model = tf.keras.models.load_model(args.model, compile=False)
    geometry = PMTGeometry(args.geometry, metadata.get("pmt_mask", "bdt"))
    tune_variant = args.pmt_tune_variant or metadata.get("pmt_tune_variant", "final")
    response = PMTResponse(
        args.pmt_response,
        args.pmt_response_calibration,
        tune_variant,
    )
    tankcluster_only = (
        metadata.get("image_channel_source") == "hitPE_tankcluster_only"
        or metadata.get("channels")
        in (
            ["log1p_hitPE_tankcluster"],
            ["log1p_tuned_hitPE_tankcluster"],
            ["log1p_mixed_raw_and_tuned_hitPE_tankcluster"],
        )
    )
    print(response.describe())
    training_response = metadata.get("training_pmt_response", "raw")
    if response.mode == "tuned" and training_response not in {"tuned", "mixed"}:
        raise ValueError(
            "Cannot apply tuned PMT response to a model trained with raw response"
        )
    training_variant = metadata.get("pmt_tune_variant", "final")
    if (
        response.mode == "tuned"
        and training_response in {"tuned", "mixed"}
        and tune_variant != training_variant
    ):
        raise ValueError(
            "The scoring tune variant differs from the variant used for training"
        )
    expected_hash = metadata.get("pmt_response_calibration_sha256")
    if response.mode == "tuned" and expected_hash and (
        response.calibration_sha256 != expected_hash
    ):
        raise ValueError(
            "The scoring calibration differs from the calibration used for training"
        )
    if training_response == "tuned" and response.mode == "raw":
        print(
            "Using raw PMT response with a tuned-MC model; this is intended for "
            "detector data. Use --pmt-response tuned for simulated input."
        )
    elif training_response == "mixed":
        print(
            "This model was trained with both raw and tuned PMT-response inputs; "
            f"scoring with {response.mode} input."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    n_mrd_tracks_truncated = 0
    if args.all_events:
        event_selection = "none"
    elif "event_selection" in metadata:
        event_selection = (
            str(metadata["event_selection"])
            if metadata.get("event_selection_applied", True)
            else "none"
        )
    else:
        # Models written before event_selection metadata used the old BDT cuts.
        event_selection = (
            "legacy_bdt" if metadata.get("bdt_preselection", False) else "none"
        )
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        event_feature_names = list(metadata.get("event_feature_names", []))
        has_mrd_track_set = bool(metadata.get("mrd_track_start_input_name"))
        has_mrd_track_properties = bool(
            metadata.get("mrd_track_property_input_name")
        )
        has_fv_output = "fv_score" in getattr(model, "output_names", [])
        has_numu_output = "numu_score" in getattr(model, "output_names", [])
        if args.fv_threshold is not None and not has_fv_output:
            raise ValueError(
                "--fv-threshold was supplied, but this model has no fv_score output"
            )
        if args.numu_threshold is not None and not has_numu_output:
            raise ValueError(
                "--numu-threshold was supplied, but this model has no "
                "numu_score output"
            )
        threshold = float(
            metadata["threshold"]
            if args.pion_threshold is None
            else args.pion_threshold
        )
        fv_threshold = float(
            metadata.get("fv_threshold", 0.5)
            if args.fv_threshold is None
            else args.fv_threshold
        )
        numu_threshold = float(
            metadata.get("numu_threshold", 0.5)
            if args.numu_threshold is None
            else args.numu_threshold
        )
        print(f"Pion decision: pion_score >= {threshold:.3f}")
        if has_fv_output:
            print(f"FV decision: fv_score >= {fv_threshold:.3f}")
        if has_numu_output:
            print(f"numu decision: numu_score >= {numu_threshold:.3f}")
        max_mrd_tracks = int(metadata.get("max_mrd_tracks", 0))
        track_column_names = [
            name
            for track_index in range(max_mrd_tracks)
            for name in (
                f"MRDTrackStartX_{track_index}",
                f"MRDTrackStartY_{track_index}",
                f"MRDTrackStartZ_{track_index}",
                *(
                    (
                        f"MRDEnergyLoss_{track_index}",
                        f"MRDTrackLength_{track_index}",
                        f"MRDTrackAngle_{track_index}",
                    )
                    if has_mrd_track_properties
                    else ()
                ),
                f"MRDTrackValid_{track_index}",
            )
        ]
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_file",
                "tree_entry",
                "pmt_response",
                "pmt_tune_variant",
                "pmt_response_payload_format",
                *event_feature_names,
                *track_column_names,
                "pion_score",
                "pion_threshold",
                "pion_prediction",
                *(
                    ["fv_score", "fv_threshold", "fv_prediction"]
                    if has_fv_output
                    else []
                ),
                *(
                    ["numu_score", "numu_threshold", "numu_prediction"]
                    if has_numu_output
                    else []
                ),
            ],
        )
        writer.writeheader()
        for chunk in iterate_ring_images(
            args.root_files,
            metadata["tree"],
            geometry,
            metadata["hitpe_branch"],
            metadata["hitid_branch"],
            metadata["tankcluster_branch"],
            metadata["tankcluster_id_branch"],
            int(metadata["image_height"]),
            int(metadata["image_width"]),
            int(metadata["detector_height"]),
            int(metadata["detector_width"]),
            response,
            event_selection,
            False,
            False,
            args.chunk_size,
            include_ring_event_features=bool(
                event_feature_names or has_mrd_track_set
            ),
            tankcluster_only=tankcluster_only,
            ring_event_feature_names=event_feature_names,
            include_normalized_pe_channels=bool(
                metadata.get("include_normalized_pe_channels", False)
            ),
            include_absolute_pe_channels=bool(
                metadata.get("include_absolute_pe_channels", True)
            ),
            hittime_branch=(
                metadata.get("hittime_branch")
                if metadata.get("include_time_channels", False)
                else None
            ),
            tankcluster_time_branch=(
                metadata.get("tankcluster_time_branch")
                if metadata.get("include_time_channels", False)
                else None
            ),
            hitpe_minimum_exclusive=metadata.get("hitpe_minimum_exclusive"),
            hitpe_maximum_exclusive=metadata.get("hitpe_maximum_exclusive"),
            tankcluster_pe_minimum_exclusive=metadata.get(
                "tankcluster_pe_minimum_exclusive"
            ),
            tankcluster_pe_maximum_exclusive=metadata.get(
                "tankcluster_pe_maximum_exclusive"
            ),
        ):
            n_mrd_tracks_truncated += int(chunk["n_mrd_tracks_truncated"])
            images = chunk["images"]
            if len(images) == 0:
                continue
            model_inputs = {
                "pmt_angular_image": images,
                "pmt_unfolded_image": chunk["detector_images"],
            }
            if event_feature_names:
                model_inputs["event_features"] = chunk["event_features"]
            if has_mrd_track_set:
                model_inputs["mrd_track_starts"] = chunk["mrd_track_starts"]
                model_inputs["mrd_track_mask"] = chunk["mrd_track_mask"]
            if has_mrd_track_properties:
                model_inputs["mrd_track_properties"] = chunk[
                    "mrd_track_properties"
                ]
            prediction_outputs = model.predict(model_inputs, verbose=0)
            if isinstance(prediction_outputs, dict):
                scores = prediction_outputs["pion_score"].reshape(-1)
                fv_scores = (
                    prediction_outputs["fv_score"].reshape(-1)
                    if has_fv_output
                    else None
                )
                numu_scores = (
                    prediction_outputs["numu_score"].reshape(-1)
                    if has_numu_output
                    else None
                )
            else:
                scores = prediction_outputs.reshape(-1)
                fv_scores = None
                numu_scores = None
            feature_rows = chunk.get("event_features")
            for row_index, (entry, score) in enumerate(zip(chunk["entries"], scores)):
                output_row = {
                    "source_file": str(chunk["path"]),
                    "tree_entry": int(entry),
                    "pmt_response": response.mode,
                    "pmt_tune_variant": response.tune_variant,
                    "pmt_response_payload_format": response.payload_format,
                    "pion_score": float(score),
                    "pion_threshold": threshold,
                    "pion_prediction": int(score >= threshold),
                }
                if fv_scores is not None:
                    fv_score = float(fv_scores[row_index])
                    output_row.update(
                        {
                            "fv_score": fv_score,
                            "fv_threshold": fv_threshold,
                            "fv_prediction": int(fv_score >= fv_threshold),
                        }
                    )
                if numu_scores is not None:
                    numu_score = float(numu_scores[row_index])
                    output_row.update(
                        {
                            "numu_score": numu_score,
                            "numu_threshold": numu_threshold,
                            "numu_prediction": int(
                                numu_score >= numu_threshold
                            ),
                        }
                    )
                if feature_rows is not None:
                    output_row.update(
                        {
                            name: float(feature_rows[row_index, feature_index])
                            for feature_index, name in enumerate(
                                event_feature_names
                            )
                        }
                    )
                if has_mrd_track_set:
                    for track_index in range(max_mrd_tracks):
                        x, y, z = chunk["mrd_track_starts"][
                            row_index, track_index
                        ]
                        output_row.update(
                            {
                                f"MRDTrackStartX_{track_index}": float(x),
                                f"MRDTrackStartY_{track_index}": float(y),
                                f"MRDTrackStartZ_{track_index}": float(z),
                                f"MRDTrackValid_{track_index}": int(
                                    chunk["mrd_track_mask"][
                                        row_index, track_index
                                    ]
                                    != 0
                                ),
                            }
                        )
                        if has_mrd_track_properties:
                            energy_loss, length, angle = chunk[
                                "mrd_track_properties"
                            ][row_index, track_index]
                            output_row.update(
                                {
                                    f"MRDEnergyLoss_{track_index}": float(
                                        energy_loss
                                    ),
                                    f"MRDTrackLength_{track_index}": float(length),
                                    f"MRDTrackAngle_{track_index}": float(angle),
                                }
                            )
                writer.writerow(output_row)
                written += 1
    print(f"Wrote {written} selected event scores to {args.output}")
    if n_mrd_tracks_truncated:
        print(
            f"Retained the first {max_mrd_tracks} MRD starts for "
            f"{n_mrd_tracks_truncated} selected events with more tracks."
        )


if __name__ == "__main__":
    main()
