"""Build angular and unfolded PMT images from ANNIE ROOT events."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import awkward as ak
import numpy as np
import uproot

from annie_features import (
    BDT_CUT_BRANCHES,
    FIT_INDIVIDUAL_PMT_CUT_BRANCHES,
    MRD_TRACK_PROPERTY_BRANCHES,
    MRD_TRACK_START_BRANCHES,
    NU_MU_CC_CUT_BRANCHES,
    PION_ID_CUT_BRANCHES,
    RING_EVENT_FEATURE_NAMES,
    TRUTH_BRANCHES,
    build_bdt_selection,
    build_fit_individual_pmt_selection,
    build_nu_mu_cc_selection,
    build_pion_id_selection,
    build_pion_labels,
    build_ring_event_features,
    resolve_tankcluster_branch,
)
from annie_pmt_response import PMTResponse


DEFAULT_GEOMETRY = Path(__file__).with_name("PMT_position_id_info.cvs")
DEFAULT_HEIGHT = 16
DEFAULT_WIDTH = 32
DEFAULT_DETECTOR_HEIGHT = 48
DEFAULT_DETECTOR_WIDTH = 32
BEAM_SPLIT_Z = 1.681
VERTEX_BRANCHES = ["simpleRecoVtxX", "simpleRecoVtxY", "simpleRecoVtxZ"]
TRUE_FV_BRANCH = "trueFV"
TRUE_NUMU_BRANCH = "mc_is_numu_cc"

# Synchronized with PMTPositionInfo::ShutoffRecords and UsePMTForTankBDT in
# stv-analysis-Joint. PMT 358 is intentionally retained by the BDT workflow.
KNOWN_SHUTOFF_PMTS = {
    333,
    337,
    342,
    343,
    345,
    346,
    349,
    352,
    358,
    359,
    366,
    408,
    416,
    431,
    444,
    445,
}
BDT_RETAINED_SHUTOFF_PMT = 358
PMT_MASK_CHOICES = ("bdt", "on", "all")


class PMTGeometry:
    def __init__(self, path: Path, mask_mode: str = "bdt"):
        if mask_mode not in PMT_MASK_CHOICES:
            raise ValueError(f"Unknown PMT mask {mask_mode!r}")
        records = []
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if not row or row[0].lstrip().startswith("#") or len(row) < 13:
                    continue
                try:
                    records.append(
                        (
                            int(row[0]),
                            row[2].strip().lower(),
                            float(row[4]),
                            float(row[5]),
                            float(row[6]),
                            row[12].strip().lower(),
                        )
                    )
                except ValueError:
                    continue
        if not records:
            raise ValueError(f"No PMT positions were read from {path}")
        max_id = max(record[0] for record in records)
        self.positions = np.full((max_id + 1, 3), np.nan, dtype=np.float64)
        # 0 = excluded/unknown, 1 = barrel, 2 = top, 3 = bottom.
        self.locations = np.zeros(max_id + 1, dtype=np.int8)
        self.mask_mode = mask_mode
        self.excluded_ids = []
        for detector_id, location, x, y, z, status in records:
            if mask_mode == "bdt":
                excluded = (
                    detector_id in KNOWN_SHUTOFF_PMTS
                    and detector_id != BDT_RETAINED_SHUTOFF_PMT
                )
            elif mask_mode == "on":
                excluded = status != "on"
            else:
                excluded = False
            if excluded:
                self.excluded_ids.append(detector_id)
            else:
                self.positions[detector_id] = (x, y, z)
                if "top" in location:
                    self.locations[detector_id] = 2
                elif "bottom" in location:
                    self.locations[detector_id] = 3
                else:
                    self.locations[detector_id] = 1
        self.excluded_ids.sort()
        self.included_count = len(records) - len(self.excluded_ids)

    def unfolded_bins(self, height: int, width: int) -> Tuple[np.ndarray, np.ndarray]:
        """Map active PMTs onto the barrel/top/bottom layout used by the C++ view."""
        if height < 24 or width < 16:
            raise ValueError("The unfolded detector image must be at least 24 x 16 bins")
        y_bins = np.full(len(self.positions), -1, dtype=np.int64)
        x_bins = np.full(len(self.positions), -1, dtype=np.int64)

        barrel = (self.locations == 1) & np.isfinite(self.positions).all(axis=1)
        if np.any(barrel):
            barrel_positions = self.positions[barrel]
            phi = np.arctan2(
                barrel_positions[:, 0], barrel_positions[:, 2] - BEAM_SPLIT_Z
            )
            y_values = barrel_positions[:, 1]
            y_min, y_max = float(y_values.min()), float(y_values.max())
            x_fraction = (phi + np.pi) / (2.0 * np.pi)
            y_fraction = (y_values - y_min) / max(y_max - y_min, 1e-12)
            x_bins[barrel] = np.clip(
                np.floor(x_fraction * width).astype(np.int64), 0, width - 1
            )
            barrel_y_min = 0.36 * (height - 1)
            barrel_y_max = 0.64 * (height - 1)
            y_bins[barrel] = np.rint(
                barrel_y_min + y_fraction * (barrel_y_max - barrel_y_min)
            ).astype(np.int64)

        endcap = (self.locations >= 2) & np.isfinite(self.positions).all(axis=1)
        if np.any(endcap):
            endcap_positions = self.positions[endcap]
            dx = endcap_positions[:, 0]
            dz = endcap_positions[:, 2] - BEAM_SPLIT_Z
            physical_radius = max(float(np.sqrt(dx * dx + dz * dz).max()), 1e-12)
            pixel_radius = min(0.20 * (height - 1), 0.22 * (width - 1))
            x_center = 0.5 * (width - 1)
            locations = self.locations[endcap]
            y_center = np.where(
                locations == 2, 0.855 * (height - 1), 0.145 * (height - 1)
            )
            x_bins[endcap] = np.rint(
                x_center + pixel_radius * dx / physical_radius
            ).astype(np.int64)
            y_bins[endcap] = np.rint(
                y_center + pixel_radius * dz / physical_radius
            ).astype(np.int64)

        return y_bins, x_bins


def _numpy(values, dtype=np.float64) -> np.ndarray:
    return ak.to_numpy(values).astype(dtype, copy=False)


def _flattened_hit_provenance(
    counts: np.ndarray, aligned: np.ndarray, entry_numbers: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    aligned_counts = counts[aligned]
    event_indices = np.repeat(np.flatnonzero(aligned), aligned_counts)
    flat_entries = entry_numbers[event_indices]
    if len(event_indices) == 0:
        return event_indices, flat_entries, np.empty(0, dtype=np.int64)
    starts = np.repeat(
        np.cumsum(aligned_counts, dtype=np.int64) - aligned_counts,
        aligned_counts,
    )
    hit_indices = np.arange(len(event_indices), dtype=np.int64) - starts
    return event_indices, flat_entries, hit_indices


def _accumulate_channel(
    images: np.ndarray,
    channel: int,
    pe_vectors,
    id_vectors,
    vertices: np.ndarray,
    geometry: PMTGeometry,
    maximum_pe: Optional[float],
    response: Optional[PMTResponse] = None,
    entry_numbers: Optional[np.ndarray] = None,
    response_branch_kind: Optional[int] = None,
    time_vectors=None,
    time_weighted_sums: Optional[np.ndarray] = None,
    time_weights: Optional[np.ndarray] = None,
    raw_pe_minimum_exclusive: Optional[float] = None,
    raw_pe_maximum_exclusive: Optional[float] = None,
) -> np.ndarray:
    pe_counts = _numpy(ak.num(pe_vectors, axis=1), np.int64)
    id_counts = _numpy(ak.num(id_vectors, axis=1), np.int64)
    aligned = pe_counts == id_counts
    if time_vectors is not None:
        time_counts = _numpy(ak.num(time_vectors, axis=1), np.int64)
        aligned &= pe_counts == time_counts
    if not np.any(aligned):
        return aligned

    selected_pe = pe_vectors[aligned]
    selected_ids = id_vectors[aligned]
    raw_pe = _numpy(ak.flatten(selected_pe))
    flat_ids = _numpy(ak.flatten(selected_ids), np.int64)
    raw_time = (
        _numpy(ak.flatten(time_vectors[aligned]))
        if time_vectors is not None
        else None
    )
    if entry_numbers is None:
        entry_numbers = np.arange(len(pe_counts), dtype=np.int64)
    event_indices, flat_entries, hit_indices = _flattened_hit_provenance(
        pe_counts, aligned, entry_numbers
    )
    flat_pe = (
        response.apply(
            raw_pe,
            flat_ids,
            branch_kind=(
                channel if response_branch_kind is None else response_branch_kind
            ),
            entries=flat_entries,
            hit_indices=hit_indices,
        )
        if response is not None
        else raw_pe
    )

    valid_id = (flat_ids >= 0) & (flat_ids < len(geometry.positions))
    positions = np.full((len(flat_ids), 3), np.nan, dtype=np.float64)
    positions[valid_id] = geometry.positions[flat_ids[valid_id]]
    relative = positions - vertices[event_indices]
    distance = np.linalg.norm(relative, axis=1)
    valid = (
        valid_id
        & np.isfinite(raw_pe)
        & (raw_pe >= 0.0)
        & np.isfinite(flat_pe)
        & (flat_pe >= 0.0)
        & np.isfinite(relative).all(axis=1)
        & (distance > 0.0)
    )
    if raw_pe_minimum_exclusive is not None:
        valid &= raw_pe > raw_pe_minimum_exclusive
    if raw_pe_maximum_exclusive is not None:
        valid &= raw_pe < raw_pe_maximum_exclusive
    if maximum_pe is not None:
        valid &= raw_pe < maximum_pe
        if response is None or getattr(response, "payload_format", "") != (
            "final_pmt_tuning_parameters"
        ):
            valid &= flat_pe < maximum_pe
    if not np.any(valid):
        return aligned

    unit = relative[valid] / distance[valid, None]
    # ANNIE convention: y is vertical, z is beam, x is left/right.
    azimuth = np.arctan2(unit[:, 0], unit[:, 2])
    elevation = np.arcsin(np.clip(unit[:, 1], -1.0, 1.0))
    width = images.shape[2]
    height = images.shape[1]
    x_bin = np.floor((azimuth + np.pi) * width / (2.0 * np.pi)).astype(int)
    y_bin = np.floor((elevation + np.pi / 2.0) * height / np.pi).astype(int)
    x_bin = np.clip(x_bin, 0, width - 1)
    y_bin = np.clip(y_bin, 0, height - 1)
    np.add.at(
        images,
        (event_indices[valid], y_bin, x_bin, np.full(valid.sum(), channel)),
        flat_pe[valid],
    )
    if raw_time is not None:
        if time_weighted_sums is None or time_weights is None:
            raise ValueError("Time accumulation arrays were not supplied")
        valid_event_indices = event_indices[valid]
        valid_pe = flat_pe[valid]
        valid_time = raw_time[valid]
        time_valid = np.isfinite(valid_time) & (valid_time >= 0.0)
        if np.any(time_valid):
            time_index = (
                valid_event_indices[time_valid],
                y_bin[time_valid],
                x_bin[time_valid],
                np.full(time_valid.sum(), channel),
            )
            np.add.at(
                time_weighted_sums,
                time_index,
                valid_pe[time_valid] * valid_time[time_valid],
            )
            np.add.at(time_weights, time_index, valid_pe[time_valid])
    return aligned


def _finalize_pe_channels(
    images: np.ndarray,
    include_normalized_pe_channels: bool,
    time_weighted_sums: Optional[np.ndarray] = None,
    time_weights: Optional[np.ndarray] = None,
    include_absolute_pe_channels: bool = True,
) -> np.ndarray:
    """Build absolute/normalized PE and charge-weighted relative-time channels."""
    output_channels = []
    if include_absolute_pe_channels:
        output_channels.append(np.log1p(images))
    if include_normalized_pe_channels:
        totals = np.sum(images, axis=(1, 2), keepdims=True, dtype=np.float64)
        normalized_channels = np.divide(
            images,
            totals,
            out=np.zeros_like(images, dtype=np.float32),
            where=totals > 0.0,
        )
        output_channels.append(normalized_channels)
    if (time_weighted_sums is None) != (time_weights is None):
        raise ValueError("Both time accumulation arrays must be supplied together")
    if time_weighted_sums is not None:
        mean_relative_time = np.divide(
            time_weighted_sums,
            time_weights,
            out=np.zeros_like(time_weighted_sums, dtype=np.float32),
            where=time_weights > 0.0,
        )
        output_channels.append(np.log1p(np.maximum(mean_relative_time, 0.0)))
    if not output_channels:
        raise ValueError("At least one PE or time image channel must be enabled")
    return np.concatenate(output_channels, axis=-1).astype(np.float32, copy=False)


def build_ring_images(
    arrays,
    geometry: PMTGeometry,
    hitpe_branch: str,
    hitid_branch: str,
    tankcluster_branch: str,
    tankcluster_id_branch: str,
    height: int,
    width: int,
    response: Optional[PMTResponse] = None,
    entry_numbers: Optional[np.ndarray] = None,
    tankcluster_only: bool = False,
    include_normalized_pe_channels: bool = False,
    include_absolute_pe_channels: bool = True,
    hittime_branch: Optional[str] = None,
    tankcluster_time_branch: Optional[str] = None,
    hitpe_minimum_exclusive: Optional[float] = None,
    hitpe_maximum_exclusive: Optional[float] = None,
    tankcluster_pe_minimum_exclusive: Optional[float] = None,
    tankcluster_pe_maximum_exclusive: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    vertices = np.column_stack([_numpy(arrays[name]) for name in VERTEX_BRANCHES])
    channel_count = 1 if tankcluster_only else 2
    images = np.zeros((len(arrays), height, width, channel_count), dtype=np.float32)
    include_time_channels = bool(hittime_branch or tankcluster_time_branch)
    if include_time_channels and not tankcluster_time_branch:
        raise ValueError("A tank-cluster time branch is required for time channels")
    if include_time_channels and not tankcluster_only and not hittime_branch:
        raise ValueError("A full-event time branch is required for time channels")
    time_weighted_sums = (
        np.zeros_like(images) if include_time_channels else None
    )
    time_weights = np.zeros_like(images) if include_time_channels else None
    if tankcluster_only:
        full_aligned = np.ones(len(arrays), dtype=bool)
        tank_output_channel = 0
    else:
        full_aligned = _accumulate_channel(
            images,
            0,
            arrays[hitpe_branch],
            arrays[hitid_branch],
            vertices,
            geometry,
            None,
            response,
            entry_numbers,
            time_vectors=arrays[hittime_branch] if include_time_channels else None,
            time_weighted_sums=time_weighted_sums,
            time_weights=time_weights,
            raw_pe_minimum_exclusive=hitpe_minimum_exclusive,
            raw_pe_maximum_exclusive=hitpe_maximum_exclusive,
        )
        tank_output_channel = 1
    tank_aligned = _accumulate_channel(
        images,
        tank_output_channel,
        arrays[tankcluster_branch],
        arrays[tankcluster_id_branch],
        vertices,
        geometry,
        350.0,
        response,
        entry_numbers,
        response_branch_kind=1,
        time_vectors=(
            arrays[tankcluster_time_branch] if include_time_channels else None
        ),
        time_weighted_sums=time_weighted_sums,
        time_weights=time_weights,
        raw_pe_minimum_exclusive=tankcluster_pe_minimum_exclusive,
        raw_pe_maximum_exclusive=tankcluster_pe_maximum_exclusive,
    )
    valid = full_aligned & tank_aligned & np.isfinite(vertices).all(axis=1)
    images = _finalize_pe_channels(
        images,
        include_normalized_pe_channels,
        time_weighted_sums,
        time_weights,
        include_absolute_pe_channels,
    )
    # Duplicate the periodic azimuth edge so the first convolution can see rings
    # crossing -pi/+pi as a connected pattern.
    images = np.pad(images, ((0, 0), (0, 0), (1, 1), (0, 0)), mode="wrap")
    return images, valid


def _accumulate_unfolded_channel(
    images: np.ndarray,
    channel: int,
    pe_vectors,
    id_vectors,
    geometry: PMTGeometry,
    y_bins: np.ndarray,
    x_bins: np.ndarray,
    maximum_pe: Optional[float],
    response: Optional[PMTResponse] = None,
    entry_numbers: Optional[np.ndarray] = None,
    response_branch_kind: Optional[int] = None,
    time_vectors=None,
    time_weighted_sums: Optional[np.ndarray] = None,
    time_weights: Optional[np.ndarray] = None,
    raw_pe_minimum_exclusive: Optional[float] = None,
    raw_pe_maximum_exclusive: Optional[float] = None,
) -> np.ndarray:
    pe_counts = _numpy(ak.num(pe_vectors, axis=1), np.int64)
    id_counts = _numpy(ak.num(id_vectors, axis=1), np.int64)
    aligned = pe_counts == id_counts
    if time_vectors is not None:
        time_counts = _numpy(ak.num(time_vectors, axis=1), np.int64)
        aligned &= pe_counts == time_counts
    if not np.any(aligned):
        return aligned

    raw_pe = _numpy(ak.flatten(pe_vectors[aligned]))
    flat_ids = _numpy(ak.flatten(id_vectors[aligned]), np.int64)
    raw_time = (
        _numpy(ak.flatten(time_vectors[aligned]))
        if time_vectors is not None
        else None
    )
    if entry_numbers is None:
        entry_numbers = np.arange(len(pe_counts), dtype=np.int64)
    event_indices, flat_entries, hit_indices = _flattened_hit_provenance(
        pe_counts, aligned, entry_numbers
    )
    flat_pe = (
        response.apply(
            raw_pe,
            flat_ids,
            branch_kind=(
                channel if response_branch_kind is None else response_branch_kind
            ),
            entries=flat_entries,
            hit_indices=hit_indices,
        )
        if response is not None
        else raw_pe
    )
    valid_id = (flat_ids >= 0) & (flat_ids < len(geometry.positions))
    hit_y = np.full(len(flat_ids), -1, dtype=np.int64)
    hit_x = np.full(len(flat_ids), -1, dtype=np.int64)
    hit_y[valid_id] = y_bins[flat_ids[valid_id]]
    hit_x[valid_id] = x_bins[flat_ids[valid_id]]
    valid = (
        valid_id
        & np.isfinite(raw_pe)
        & (raw_pe >= 0.0)
        & np.isfinite(flat_pe)
        & (flat_pe >= 0.0)
        & (hit_y >= 0)
        & (hit_x >= 0)
    )
    if raw_pe_minimum_exclusive is not None:
        valid &= raw_pe > raw_pe_minimum_exclusive
    if raw_pe_maximum_exclusive is not None:
        valid &= raw_pe < raw_pe_maximum_exclusive
    if maximum_pe is not None:
        valid &= raw_pe < maximum_pe
        if response is None or getattr(response, "payload_format", "") != (
            "final_pmt_tuning_parameters"
        ):
            valid &= flat_pe < maximum_pe
    if np.any(valid):
        charge_index = (
            event_indices[valid],
            hit_y[valid],
            hit_x[valid],
            np.full(valid.sum(), channel),
        )
        np.add.at(images, charge_index, flat_pe[valid])
    if raw_time is not None:
        if time_weighted_sums is None or time_weights is None:
            raise ValueError("Time accumulation arrays were not supplied")
        time_valid = valid & np.isfinite(raw_time) & (raw_time >= 0.0)
        if np.any(time_valid):
            time_index = (
                event_indices[time_valid],
                hit_y[time_valid],
                hit_x[time_valid],
                np.full(time_valid.sum(), channel),
            )
            np.add.at(
                time_weighted_sums,
                time_index,
                flat_pe[time_valid] * raw_time[time_valid],
            )
            np.add.at(time_weights, time_index, flat_pe[time_valid])
    return aligned


def build_unfolded_detector_images(
    arrays,
    geometry: PMTGeometry,
    hitpe_branch: str,
    hitid_branch: str,
    tankcluster_branch: str,
    tankcluster_id_branch: str,
    height: int = DEFAULT_DETECTOR_HEIGHT,
    width: int = DEFAULT_DETECTOR_WIDTH,
    response: Optional[PMTResponse] = None,
    entry_numbers: Optional[np.ndarray] = None,
    tankcluster_only: bool = False,
    include_normalized_pe_channels: bool = False,
    include_absolute_pe_channels: bool = True,
    hittime_branch: Optional[str] = None,
    tankcluster_time_branch: Optional[str] = None,
    hitpe_minimum_exclusive: Optional[float] = None,
    hitpe_maximum_exclusive: Optional[float] = None,
    tankcluster_pe_minimum_exclusive: Optional[float] = None,
    tankcluster_pe_maximum_exclusive: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build annotation-free PE rasters matching the C++ unfolded detector layout."""
    channel_count = 1 if tankcluster_only else 2
    images = np.zeros((len(arrays), height, width, channel_count), dtype=np.float32)
    include_time_channels = bool(hittime_branch or tankcluster_time_branch)
    if include_time_channels and not tankcluster_time_branch:
        raise ValueError("A tank-cluster time branch is required for time channels")
    if include_time_channels and not tankcluster_only and not hittime_branch:
        raise ValueError("A full-event time branch is required for time channels")
    time_weighted_sums = (
        np.zeros_like(images) if include_time_channels else None
    )
    time_weights = np.zeros_like(images) if include_time_channels else None
    y_bins, x_bins = geometry.unfolded_bins(height, width)
    if tankcluster_only:
        full_aligned = np.ones(len(arrays), dtype=bool)
        tank_output_channel = 0
    else:
        full_aligned = _accumulate_unfolded_channel(
            images,
            0,
            arrays[hitpe_branch],
            arrays[hitid_branch],
            geometry,
            y_bins,
            x_bins,
            None,
            response,
            entry_numbers,
            time_vectors=arrays[hittime_branch] if include_time_channels else None,
            time_weighted_sums=time_weighted_sums,
            time_weights=time_weights,
            raw_pe_minimum_exclusive=hitpe_minimum_exclusive,
            raw_pe_maximum_exclusive=hitpe_maximum_exclusive,
        )
        tank_output_channel = 1
    tank_aligned = _accumulate_unfolded_channel(
        images,
        tank_output_channel,
        arrays[tankcluster_branch],
        arrays[tankcluster_id_branch],
        geometry,
        y_bins,
        x_bins,
        350.0,
        response,
        entry_numbers,
        response_branch_kind=1,
        time_vectors=(
            arrays[tankcluster_time_branch] if include_time_channels else None
        ),
        time_weighted_sums=time_weighted_sums,
        time_weights=time_weights,
        raw_pe_minimum_exclusive=tankcluster_pe_minimum_exclusive,
        raw_pe_maximum_exclusive=tankcluster_pe_maximum_exclusive,
    )
    return (
        _finalize_pe_channels(
            images,
            include_normalized_pe_channels,
            time_weighted_sums,
            time_weights,
            include_absolute_pe_channels,
        ),
        full_aligned & tank_aligned,
    )


def _ring_input_requirements(
    tree,
    selection_mode: str,
    hitpe_branch: str,
    hitid_branch: str,
    tankcluster_branch: Optional[str],
    tankcluster_id_branch: str,
    include_truth: bool,
    include_fv_truth: bool,
    include_numu_truth: bool,
    include_ring_event_features: bool,
    scalar_feature_names: List[str],
    tankcluster_only: bool,
    hittime_branch: Optional[str],
    tankcluster_time_branch: Optional[str],
) -> Tuple[str, List[str], List[str], List[List[str]]]:
    """Resolve and classify all branches needed to construct ring inputs."""
    tank_branch = resolve_tankcluster_branch(tree, tankcluster_branch)
    requested = [tank_branch, tankcluster_id_branch, *VERTEX_BRANCHES]
    vector_branches = [tank_branch, tankcluster_id_branch]
    alignment_groups = [[tank_branch, tankcluster_id_branch]]
    if not tankcluster_only:
        requested[0:0] = [hitpe_branch, hitid_branch]
        vector_branches[0:0] = [hitpe_branch, hitid_branch]
        alignment_groups.insert(0, [hitpe_branch, hitid_branch])

    include_time_channels = bool(hittime_branch or tankcluster_time_branch)
    if include_time_channels:
        if not tankcluster_time_branch:
            raise ValueError(
                "A tank-cluster time branch is required for time channels"
            )
        requested.append(tankcluster_time_branch)
        vector_branches.append(tankcluster_time_branch)
        alignment_groups[-1].append(tankcluster_time_branch)
        if not tankcluster_only:
            if not hittime_branch:
                raise ValueError(
                    "A full-event time branch is required for time channels"
                )
            requested.append(hittime_branch)
            vector_branches.append(hittime_branch)
            alignment_groups[0].append(hittime_branch)

    if selection_mode == "nu_mu_cc":
        requested.extend(NU_MU_CC_CUT_BRANCHES)
    elif selection_mode == "pion_id":
        requested.extend(PION_ID_CUT_BRANCHES)
    elif selection_mode == "fit_individual_pmt":
        requested.extend(FIT_INDIVIDUAL_PMT_CUT_BRANCHES)
    elif selection_mode == "legacy_bdt":
        requested.extend(BDT_CUT_BRANCHES)
    if include_truth:
        requested.extend(TRUTH_BRANCHES)
    if include_fv_truth:
        requested.append(TRUE_FV_BRANCH)
    if include_numu_truth:
        requested.append(TRUE_NUMU_BRANCH)
    if include_ring_event_features:
        requested.extend(scalar_feature_names)
        requested.extend(MRD_TRACK_START_BRANCHES)
        requested.extend(MRD_TRACK_PROPERTY_BRANCHES)
        vector_branches.extend(MRD_TRACK_START_BRANCHES)

    return (
        tank_branch,
        list(dict.fromkeys(requested)),
        list(dict.fromkeys(vector_branches)),
        alignment_groups,
    )


def _preflight_ring_input_files(
    paths: List[Path],
    tree_name: str,
    selection_mode: str,
    hitpe_branch: str,
    hitid_branch: str,
    tankcluster_branch: Optional[str],
    tankcluster_id_branch: str,
    include_truth: bool,
    include_fv_truth: bool,
    include_numu_truth: bool,
    include_ring_event_features: bool,
    scalar_feature_names: List[str],
    tankcluster_only: bool,
    hittime_branch: Optional[str],
    tankcluster_time_branch: Optional[str],
) -> None:
    """Check every input ROOT file before constructing any image chunks."""
    failures = []
    for path in paths:
        print(f"Checking input ROOT file: {path}")
        try:
            with uproot.open(path) as root_file:
                if tree_name not in root_file:
                    available_trees = [key.split(";")[0] for key in root_file.keys()]
                    raise ValueError(
                        f"tree {tree_name!r} was not found; available top-level "
                        f"objects: {', '.join(available_trees) or '(none)'}"
                    )
                tree = root_file[tree_name]
                try:
                    (
                        tank_branch,
                        requested,
                        vector_branches,
                        alignment_groups,
                    ) = _ring_input_requirements(
                        tree,
                        selection_mode,
                        hitpe_branch,
                        hitid_branch,
                        tankcluster_branch,
                        tankcluster_id_branch,
                        include_truth,
                        include_fv_truth,
                        include_numu_truth,
                        include_ring_event_features,
                        scalar_feature_names,
                        tankcluster_only,
                        hittime_branch,
                        tankcluster_time_branch,
                    )
                except ValueError as error:
                    raise ValueError(
                        f"input configuration or branch resolution failed: {error}"
                    ) from error

                available = set(tree.keys())
                missing = [name for name in requested if name not in available]
                if missing:
                    raise ValueError(
                        "missing required branches: " + ", ".join(missing)
                    )

                sample_stop = min(10, int(tree.num_entries))
                samples = tree.arrays(
                    vector_branches,
                    entry_start=0,
                    entry_stop=sample_stop,
                    library="ak",
                )
                sampled_counts = {}
                layout_errors = []
                for name in vector_branches:
                    try:
                        sampled_counts[name] = _numpy(
                            ak.num(samples[name], axis=1), np.int64
                        )
                    except Exception:
                        branch = tree[name]
                        layout_errors.append(
                            f"{name} must be a per-event vector but has ROOT type "
                            f"{getattr(branch, 'typename', 'unknown')!r} and "
                            f"Awkward type {ak.type(samples[name])}"
                        )
                for group in alignment_groups:
                    if any(name not in sampled_counts for name in group):
                        continue
                    reference = sampled_counts[group[0]]
                    mismatched = np.zeros(len(reference), dtype=bool)
                    for name in group[1:]:
                        mismatched |= sampled_counts[name] != reference
                    if np.any(mismatched):
                        layout_errors.append(
                            "sampled per-event vector lengths disagree for "
                            + ", ".join(group)
                            + f" ({int(np.count_nonzero(mismatched))} of "
                            f"{len(reference)} sampled entries)"
                        )
                if layout_errors:
                    raise ValueError("; ".join(layout_errors))

                print(
                    f"  OK: {path} — tree={tree_name}, entries={tree.num_entries}, "
                    f"tankcluster_branch={tank_branch}, required_branches="
                    f"{len(requested)}"
                )
        except Exception as error:
            failures.append(f"{path}: {error}")
            print(f"  FAILED: {path} — {error}")

    if failures:
        raise ValueError(
            "ROOT input preflight failed for "
            f"{len(failures)} of {len(paths)} files:\n  - "
            + "\n  - ".join(failures)
        )


def iterate_ring_images(
    paths: List[Path],
    tree_name: str,
    geometry: PMTGeometry,
    hitpe_branch: str,
    hitid_branch: str,
    tankcluster_branch: Optional[str],
    tankcluster_id_branch: str,
    height: int,
    width: int,
    detector_height: int,
    detector_width: int,
    response: PMTResponse,
    event_selection,
    include_truth: bool,
    charged_only: bool,
    chunk_size: str,
    include_ring_event_features: bool = False,
    include_fv_truth: bool = False,
    include_numu_truth: bool = False,
    tankcluster_only: bool = False,
    ring_event_feature_names: Optional[List[str]] = None,
    include_normalized_pe_channels: bool = False,
    include_absolute_pe_channels: bool = True,
    hittime_branch: Optional[str] = None,
    tankcluster_time_branch: Optional[str] = None,
    hitpe_minimum_exclusive: Optional[float] = None,
    hitpe_maximum_exclusive: Optional[float] = None,
    tankcluster_pe_minimum_exclusive: Optional[float] = None,
    tankcluster_pe_maximum_exclusive: Optional[float] = None,
) -> Iterator[Dict[str, object]]:
    if isinstance(event_selection, bool):
        selection_mode = "fit_individual_pmt" if event_selection else "none"
    else:
        selection_mode = str(event_selection)
    if selection_mode not in {
        "none",
        "nu_mu_cc",
        "pion_id",
        "fit_individual_pmt",
        "legacy_bdt",
    }:
        raise ValueError(f"Unknown event selection mode {selection_mode!r}")
    scalar_feature_names = (
        list(RING_EVENT_FEATURE_NAMES)
        if ring_event_feature_names is None
        else list(ring_event_feature_names)
    )
    _preflight_ring_input_files(
        paths,
        tree_name,
        selection_mode,
        hitpe_branch,
        hitid_branch,
        tankcluster_branch,
        tankcluster_id_branch,
        include_truth,
        include_fv_truth,
        include_numu_truth,
        include_ring_event_features,
        scalar_feature_names,
        tankcluster_only,
        hittime_branch,
        tankcluster_time_branch,
    )
    chain_entry_offset = 0
    for path in paths:
        with uproot.open(path) as root_file:
            tree = root_file[tree_name]
            tank_branch, requested, _, _ = _ring_input_requirements(
                tree,
                selection_mode,
                hitpe_branch,
                hitid_branch,
                tankcluster_branch,
                tankcluster_id_branch,
                include_truth,
                include_fv_truth,
                include_numu_truth,
                include_ring_event_features,
                scalar_feature_names,
                tankcluster_only,
                hittime_branch,
                tankcluster_time_branch,
            )

            entry_offset = 0
            for arrays in tree.iterate(
                requested, step_size=chunk_size, library="ak"
            ):
                n_entries = len(arrays)
                entry_numbers = np.arange(
                    entry_offset, entry_offset + n_entries, dtype=np.int64
                )
                tune_entry_numbers = entry_numbers + chain_entry_offset
                images, aligned = build_ring_images(
                    arrays,
                    geometry,
                    hitpe_branch,
                    hitid_branch,
                    tank_branch,
                    tankcluster_id_branch,
                    height,
                    width,
                    response,
                    tune_entry_numbers,
                    tankcluster_only=tankcluster_only,
                    include_normalized_pe_channels=include_normalized_pe_channels,
                    include_absolute_pe_channels=include_absolute_pe_channels,
                    hittime_branch=hittime_branch,
                    tankcluster_time_branch=tankcluster_time_branch,
                    hitpe_minimum_exclusive=hitpe_minimum_exclusive,
                    hitpe_maximum_exclusive=hitpe_maximum_exclusive,
                    tankcluster_pe_minimum_exclusive=(
                        tankcluster_pe_minimum_exclusive
                    ),
                    tankcluster_pe_maximum_exclusive=(
                        tankcluster_pe_maximum_exclusive
                    ),
                )
                detector_images, detector_aligned = build_unfolded_detector_images(
                    arrays,
                    geometry,
                    hitpe_branch,
                    hitid_branch,
                    tank_branch,
                    tankcluster_id_branch,
                    detector_height,
                    detector_width,
                    response,
                    tune_entry_numbers,
                    tankcluster_only=tankcluster_only,
                    include_normalized_pe_channels=include_normalized_pe_channels,
                    include_absolute_pe_channels=include_absolute_pe_channels,
                    hittime_branch=hittime_branch,
                    tankcluster_time_branch=tankcluster_time_branch,
                    hitpe_minimum_exclusive=hitpe_minimum_exclusive,
                    hitpe_maximum_exclusive=hitpe_maximum_exclusive,
                    tankcluster_pe_minimum_exclusive=(
                        tankcluster_pe_minimum_exclusive
                    ),
                    tankcluster_pe_maximum_exclusive=(
                        tankcluster_pe_maximum_exclusive
                    ),
                )
                aligned &= detector_aligned
                selected = aligned.copy()
                if selection_mode == "nu_mu_cc":
                    selected &= build_nu_mu_cc_selection(arrays)
                elif selection_mode == "pion_id":
                    selected &= build_pion_id_selection(arrays)
                elif selection_mode == "fit_individual_pmt":
                    selected &= build_fit_individual_pmt_selection(arrays)
                elif selection_mode == "legacy_bdt":
                    selected &= build_bdt_selection(arrays)
                event_features = None
                mrd_track_starts = None
                mrd_track_properties = None
                mrd_track_mask = None
                mrd_track_overflow = np.zeros(n_entries, dtype=bool)
                if include_ring_event_features:
                    try:
                        (
                            event_features,
                            mrd_track_starts,
                            mrd_track_properties,
                            mrd_track_mask,
                            valid_event_features,
                            mrd_track_overflow,
                        ) = build_ring_event_features(
                            arrays, scalar_feature_names
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid MRD branch layout in {path}, tree "
                            f"{tree_name!r}, entries {entry_offset} through "
                            f"{entry_offset + n_entries - 1}: {error}"
                        ) from error
                    selected &= valid_event_features
                result: Dict[str, object] = {
                    "path": path,
                    "entries": entry_numbers[selected],
                    "images": images[selected],
                    "detector_images": detector_images[selected],
                    "tankcluster_branch": tank_branch,
                    "n_read": n_entries,
                    "n_selected": int(selected.sum()),
                    "n_misaligned": int((~aligned).sum()),
                    "n_mrd_tracks_truncated": int(
                        (selected & mrd_track_overflow).sum()
                    ),
                }
                if event_features is not None:
                    result["event_features"] = event_features[selected]
                    result["mrd_track_starts"] = mrd_track_starts[selected]
                    result["mrd_track_properties"] = mrd_track_properties[selected]
                    result["mrd_track_mask"] = mrd_track_mask[selected]
                if include_truth:
                    result["labels"] = build_pion_labels(arrays, charged_only)[selected]
                    result["truth_pion_counts"] = np.column_stack(
                        [_numpy(arrays[name], np.int64) for name in TRUTH_BRANCHES]
                    )[selected]
                if include_fv_truth:
                    result["fv_labels"] = (
                        _numpy(arrays[TRUE_FV_BRANCH], np.float32) != 0
                    ).astype(np.float32)[selected]
                if include_numu_truth:
                    result["numu_labels"] = (
                        _numpy(arrays[TRUE_NUMU_BRANCH], np.float32) != 0
                    ).astype(np.float32)[selected]
                yield result
                entry_offset += n_entries
            chain_entry_offset += int(tree.num_entries)
