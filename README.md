# PionID

This repository contains a generic tabular pion-ID baseline and the recommended
ANNIE Model C workflow. Model C is a supervised, pion-only TensorFlow
classifier that predicts pion presence from PMT images and reconstructed MRD
information. Fiducial-volume and CC-inclusive models are trained separately
with `train_annie_CCinclusive.py`.

## Expected data for the generic tabular baseline

This section describes `train.py`, not the ANNIE ring-image Model C workflow.
Model C branch requirements are listed later in this README.

Supply either CSV files or ROOT files containing a flat TTree/RNTuple with one
track per entry, numeric feature branches, and an `is_pion` label (`1` for pion,
`0` for background):

```text
momentum,dedx,tof,ecal_energy,is_pion
1.42,2.11,7.36,0.31,1
0.88,1.07,7.91,0.82,0
```

Choose detector observables that are available at inference time. Do not include
truth-level variables, particle ID codes, or columns derived from the label.

## Setup and training

The current ANNIE environment is Python 3.9 with TensorFlow 2.20 and the Keras 3
API. `requirements.txt` records the exact shared-package versions used on
`anniegpvm01`, including NumPy 1.26.4, so a separate environment can reproduce
the same software stack.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import tensorflow as tf, numpy, uproot, awkward, sklearn; print(tf.__version__)"
python -m pip check

python train.py tracks.csv \
  --features momentum dedx tof ecal_energy \
  --output artifacts/pion_classifier.keras
```

The messages saying that CUDA drivers are unavailable and AVX2/FMA could be
enabled are informational. They mean this host will train on the CPU; they do
not indicate a failed TensorFlow import. `pip check` should not report a
TensorFlow dependency conflict.

### ANNIE shared Python packages

On the ANNIE system, first activate the Python 3.9/TensorFlow environment and
then source the project setup:

```bash
cd /exp/annie/app/users/cnguyen/tensorflow_PionID/TensorFlowPionID
source setup.sh
```

The script makes this shared directory available:

```text
/exp/annie/app/users/dajana/myboy/lib/python3.9/site-packages
```

It puts that complete directory first on `PYTHONPATH` and prints the resolved
version and location of every required package. Keeping TensorFlow, NumPy,
Awkward, Uproot, and their compiled extensions in one shared stack avoids
mixing them with older LCG packages.

The currently observed shared versions are:

| Package | Tested version | Setup behavior |
| --- | ---: | --- |
| TensorFlow | 2.20.0 | Required |
| Keras | 3.10 or newer (major version 3) | Required |
| NumPy | 1.26.4 | Required |
| pandas | 2.3.3 | Required |
| scikit-learn | 1.6.1 | Required |
| SciPy | 1.13.1 | Required |
| Uproot | 5.6.9 | Required |
| Awkward | 2.8.12 | Required |
| awkward-cpp | 51 | Required |
| Matplotlib | 3.9.4 | Required |
| packaging | 26.1 | Required |
| gast | 0.7.0 | Required |

The shared directory is built for Python 3.9, so `setup.sh` rejects a different
Python minor version. It also fails immediately if a package is missing or does
not match the tested stack. The environment checker is available on its own:

```bash
python3 verify_python_environment.py
```

For ROOT files, give the tree path and branch names:

```bash
python train.py run_001.root run_002.root \
  --tree events/tracks \
  --features momentum dedx tof ecal_energy \
  --label is_pion \
  --output artifacts/pion_classifier.keras
```

To discover the tree path and available branches:

```bash
python inspect_root.py run_001.root
```

If a ROOT file contains exactly one TTree/RNTuple, `--tree` may be omitted.
Jagged event-level branches are intentionally rejected: flatten the track arrays
and broadcast event-level variables first so every feature and label refers to
the same track.

The command prints validation and test metrics and writes:

- the trained `.keras` model (including its normalization layer), and
- a neighboring `.json` metadata file containing the ordered feature names and
  classification threshold.

For real collision data, create train/validation/test CSV files by splitting on
event, run, and preferably data-taking period first. Then pass them with
`--validation-data` and `--test-data`; this avoids leakage between tracks from the
same event.

## Prediction

```bash
python predict.py artifacts/pion_classifier.keras new_tracks.csv \
  --keep event_id track_id \
  --output pion_scores.csv
```

ROOT input uses the same `--tree events/tracks` option. Predictions are written
to CSV; use `--keep` to retain stable event/track keys for joining the scores
back to the source data. Identifier columns are not passed to the model.

The output adds `pion_score` (the model probability) and `pion_prediction`.
Tune the threshold on validation data for the physics goal: use a lower threshold
for pion efficiency or a higher one for sample purity.

## ANNIE `hitPE` pion model

`train_annie_pion.py` is the dedicated path for the jagged ANNIE event branches.
It follows the feature construction in `stv-analysis-Joint/stv_BDT_ANNIE` and
summarizes both PE vectors using the six BDT variables:

```text
hitPE_sum                    hitPE_tankcluster_sum
hitPE_mean                   hitPE_tankcluster_mean
hitPE_std                    hitPE_tankcluster_std
```

The tank-cluster branch is auto-detected as either `hitPE_tankcluster` or
`hitPE_tankclusters`. The default label is 1 when any of `truePiPlusCher`,
`truePiMinusCher`, or `truePi0` is positive. This is intentionally the inverse
of the old BDT's `tank_bdt_no_pion_score`, so a high `pion_score` means that a
pion is present.

The earlier BDT preselection is enabled by default. Train with:

```bash
python train_annie_pion.py simulation_*.root \
  --tree phaseIITriggerTree \
  --output artifacts/annie_pion.keras
```

Useful variations:

```bash
# Explicitly select the branch spelling used by a file
python train_annie_pion.py simulation.root \
  --tankcluster-branch hitPE_tankcluster

# Charged pions only (ignore pi0 when constructing the target)
python train_annie_pion.py simulation.root --charged-only

# Diagnostic training without the historical BDT event cuts
python train_annie_pion.py simulation.root --no-bdt-cuts
```

Apply the trained network to ROOT files:

```bash
python score_annie_pion.py artifacts/annie_pion.keras sample.root \
  --output annie_pion_scores.csv
```

The score table contains the source filename, original TTree entry number,
`pion_score`, and thresholded prediction. Reading and feature extraction happen
in bounded-memory chunks; training arrays are held in memory after selection.

## PMT ring-image model

The recommended model for recognizing Cherenkov ring structure is
`train_annie_ring.py`. Unlike the six-variable model above, it keeps PMT spatial
information:

1. `hitDetID` and `hitDetID_tankcluster` are mapped to the bundled ANNIE PMT
   geometry.
2. PMT directions are calculated from `simpleRecoVtxX/Y/Z`.
3. Hits are projected into an elevation-versus-azimuth image.
4. A second image unfolds the physical detector into bottom endcap, barrel, and
   top endcap regions, following the geometry in
   `Draw_ANNIE_Single_Event_Detector_Image.cpp`.
5. Full-event and tank-cluster charge and relative hit time form six channels
   in both views: absolute `log1p(PE)` for each charge source, `PE / total PE`
   for each source, and a `log1p` PE-weighted mean relative-time map for each
   matching hit-time vector.
6. Two convolutional towers combine the ring-centered and detector-layout
   information with the MRD inputs before making one event-level `pion_score`.

Before training, render several pion and no-pion events and confirm that the
projection is sensible:

```bash
python view_annie_ring.py simulation.root 42 \
  --tree phaseIITriggerTree \
  --output ring_event_42.png
```

To see exactly what the per-PMT response tune changes for one simulated event,
draw raw PE, tuned PE, and their difference with a shared color scale:

```bash
python view_annie_ring.py simulation.root 42 \
  --compare-pmt-response \
  --pmt-response-calibration individual_pmt_fit_output.root \
  --pmt-tune-variant final \
  --output ring_event_42_raw_vs_tuned.png
```

The four figure rows cover angular full-event PE, angular tank-cluster PE,
unfolded full-event PE, and unfolded tank-cluster PE. Each row reports raw and
tuned total accumulated PE and their percentage change. Simulation pion truth
counts are added to the title when those branches are present.

To automatically find and draw ten truth-pion events that pass the same event
selection used for training:

```bash
python view_annie_ring.py simulation.root -n 10 \
  --output-dir pion_event_plots
```

To search the ordered MC list used for training and compare raw and tuned PE:

```bash
python view_annie_ring.py \
  --file-list training_mc_files.txt \
  -n 10 \
  --compare-pmt-response \
  --pmt-response-calibration individual_pmt_fit_output.root \
  --pmt-tune-variant response \
  --output-dir pion_response_comparisons
```

By default, π⁺, π⁻, or π⁰ makes an event a pion event. Add `--charged-only` to
require π⁺ or π⁻, or `--no-event-cuts` to scan truth pions without the training
selection. The output directory also contains `pion_plots.csv` with each PNG's
source file, local tree entry, chain entry, and three truth-pion counts.

To build a complete, inspectable Model A image dataset from one or more ROOT
files, use:

```bash
python build_annie_training_images.py simulation_*.root \
  --tree phaseIITriggerTree \
  --preview-count 20 \
  --output-dir model_a_images
```

For a quick preprocessing test, add `--max-events 500`. The output directory
contains compressed `shard_*.npz` tensors, a `manifest.json` describing every
branch and preprocessing choice, and PNG files under `previews/`. Each shard
contains `angular_images` with shape `(N, 16, 34, 2)` and `detector_images` with
shape `(N, 48, 32, 2)`. The two channels are full-event PE and tank-cluster PE.
The shards also retain `truth_pion_counts` in the order `truePiPlusCher`,
`truePiMinusCher`, `truePi0`, plus source and tree-entry provenance. The angular
width contains 32 physical bins plus two periodic edge-copy columns. Preview
creation targets an even split between pion and no-pion truth labels, and each
preview title reports the three pion counts. When an odd number is requested,
the extra preview is assigned to the pion class; therefore `--preview-count 1`
requests one pion example.

`build_annie_training_images.py` is the inspectable Model A image-builder path;
it does not train Model C. Model C reads the ROOT files directly with
`train_annie_ring.py` so it can also load MRD inputs and the training-only pion
truth target.

### Model C ROOT branches

Model C reads the following branches. Training-only truth branches are not
requested when applying a saved model to detector data.

Before constructing any image chunks, the loader preflights every ROOT path in
the input list. It prints the full filename, verifies the requested tree and all
required branches, checks that PE/ID/time and required MRD inputs are per-event
vectors, and samples their aligned lengths. If any files fail, one exception
lists every failing filename and its specific missing-branch or layout problem.

| Purpose | Branches | Expected layout |
| --- | --- | --- |
| Full-event PMT image | `hitPE`, `hitDetID` | Aligned per-event vectors |
| Tank-cluster PMT image | `hitPE_tankcluster` or `hitPE_tankclusters`, `hitDetID_tankcluster` | Aligned per-event vectors |
| Full-event timing image | `hitT_zeroed_mintime` | Per-event vector aligned hit by hit with `hitPE`/`hitDetID` |
| Tank-cluster timing image | `hitT_tankcluster_zeroed_mintime` | Per-event vector aligned hit by hit with tank-cluster PE/ID |
| Image direction | `simpleRecoVtxX`, `simpleRecoVtxY`, `simpleRecoVtxZ` | Event scalars |
| Pion preselection scalars | `sel_CCInclusive_reco`, `ccinc_cnn_fv_score_valid`, `ccinc_cnn_fv_score` | Event scalars |
| Pion preselection MRD status | `MRDSide`, `MRDStop`, `MRDThrough` | Non-empty per-event vectors; element 0 is tested |
| MRD multiplicity | `numMRDTracks` | Event scalar |
| MRD track starts | `MRDTrackStartX`, `MRDTrackStartY`, `MRDTrackStartZ` | Per-event vectors; all three lengths must agree with `numMRDTracks` |
| MRD track properties | `MRDEnergyLoss`, `MRDTrackLength`, `MRDTrackAngle` | Per-track vectors or event scalars |
| Pion supervision | `truePiPlusCher`, `truePiMinusCher`, `truePi0` | Training-only event scalars |
| Preferred truth annotations | `truth_leading_pion_pdg`, `truth_leading_pion_kinetic_energy_GeV`, `truth_leading_pion_muon_opening_angle_deg` | Optional training/evaluation-only event scalars |

The default pion label is true when any of the three pion truth counts is
positive. `--charged-only` changes it to require `truePiPlusCher` or
`truePiMinusCher`. Both pion classes must remain after selection. `trueFV` and
`mc_is_numu_cc` are not read or required by this trainer.

The three scalar leading-pion truth branches are preferred for the PDG,
kinetic energy, and opening angle when present. Missing values fall back to
aligned `hadronic_pdgs` and `hadronic_p4`, where each p4 is `[px, py, pz, E]`
in GeV. These values are used only to annotate and slice held-out diagnostics;
they never enter a network head.

Train and score the ring model:

```bash
python train_annie_ring.py simulation_*.root \
  --tree phaseIITriggerTree \
  --pion-threshold 0.70 \
  --epochs 100 \
  --batch-size 64 \
  --output artifacts/annie_ring_pion.keras

python score_annie_ring.py artifacts/annie_ring_pion.keras sample.root \
  --pion-threshold 0.70 \
  --output annie_ring_scores.csv
```

`--epochs` is a maximum: early stopping restores the best weights after 12
epochs without improvement in validation pion PR AUC. The learning rate is
halved after five stagnant epochs. `--seed` controls the reproducible 70/15/15
split and defaults to `20260620`. `--chunk-size` controls bounded ROOT reading,
and now defaults to `50 MB`. The selected PMT images remain resident in memory,
but they are stored as `float16`; TensorFlow still performs the network
calculation in float32. Training, validation, and testing use indexed batches
instead of making complete 70%, 15%, and 15% image copies. Image-normalization
moments are also calculated in bounded batches.

If a CPU-only worker remains short on memory, first try:

```bash
--batch-size 32 --chunk-size "25 MB"
```

Reducing `--batch-size` lowers TensorFlow activation memory, while reducing
`--chunk-size` lowers the temporary ROOT-reading peak. Neither option changes
the selected events. A CUDA `cuInit` error followed by CPU training is normally
informational on a node without a usable GPU; a final bare `Killed` message is
the sign that the operating system terminated the process for memory use.
The pion model now stores six image channels rather than the original two, so
its image-array RAM is approximately tripled. Start with `--batch-size 32` and
`--chunk-size "25 MB"` on the CPU worker, then reduce the batch size to 16 if
the process is still killed.

### Pion-only prediction

The saved ring model has one output head, one binary-cross-entropy loss, and one
decision threshold:

```text
pion_prediction = pion_score >= pion_threshold
total_loss      = pion_loss
```

Training sample weights balance pion and no-pion events. Early stopping and
learning-rate reduction monitor validation pion PR AUC. Omit the scoring
threshold option to use the value stored in the model JSON. Changing the
threshold changes only the binary decision and does not require retraining.

By default, scoring reapplies the event selection stored in the model JSON,
including the precomputed FV-score requirement used for pion training. Use
`--all-events` only when the input was already selected elsewhere or when scores
are intentionally needed for every event. The scoring CSV records only
`pion_score`, its applied threshold, and the pion decision.

For `--output artifacts/annie_ring_pion.keras`, the main artifacts are:

| Artifact | Contents |
| --- | --- |
| `annie_ring_pion.keras` | Pion-only Keras network and adapted normalization layers |
| `annie_ring_pion.json` | Inputs, PMT response provenance, threshold, split/class counts, metrics, and diagnostic filenames |
| `annie_ring_pion.training_summary.txt` | Human-readable file/event/training/performance summary |
| `annie_ring_pion.training_summary.json` | Machine-readable copy of the training summary |
| `annie_ring_pion.history.csv` | Per-epoch pion training and validation losses and metrics |
| `annie_ring_pion.test_predictions.csv` | Held-out provenance, truth, model inputs, pion score, threshold, and decision |
| `annie_ring_pion.training_curves.png` | Pion loss, ROC-AUC, and PR-AUC histories |
| `annie_ring_pion.mrd_permutation_ablation.png` | Full-model performance compared with the same test events after their MRD information is shuffled |
| `annie_ring_pion.mrd_permutation_ablation.csv` | Full metrics and every MRD-shuffling repeat for quantitative comparisons |
| `annie_ring_pion.mrd_branch_importance_beeswarm.png` | SHAP-style event-level impact plot and global ranking for each MRD branch |
| `annie_ring_pion.mrd_branch_importance.csv` | Ranked MRD branch impacts and ROC-AUC/average-precision decreases |
| `annie_ring_pion.misclassified_events.pdf` | Up to 20 annotated pion-head false positives and false negatives in one PDF |
| `annie_ring_pion.pion_examples.pdf` | Up to 20 readable held-out truth-pion events, one event per page with all PMT and Grad-CAM panels |
| `annie_ring_pion.ambiguity_diagnostics.pdf` | Score separation sliced by pion topology, multiplicity, kinetic energy, opening angle, tank-cluster PE, and image occupancy |
| `annie_ring_pion.ambiguity_binned_metrics.csv` | Counts, ambiguous fractions, score means, efficiency/rejection, accuracy, and AUC in every diagnostic bin |
| `annie_ring_pion.ambiguous_events.csv` | Events with `0.20 <= pion_score <= 0.80`, ordered from closest to 0.5 |
| `annie_ring_pion.gradcam_examples.png` | Pion-head Grad-CAM examples for both image towers |

The two training-summary files list every input ROOT file and its response mode,
events read and selected, selected pion/no-pion counts, overall selection
efficiency, 70/15/15 split counts, class weights, requested and completed
epochs, best validation PR AUC, model size, run times, and held-out pion ROC
AUC, average precision, Brier score, efficiency, purity, F1, balanced accuracy,
and MCC.

The other pion validation figures described below are written beside these
files with the same model stem.

### Measuring whether the MRD inputs help

Training now automatically runs an MRD permutation-ablation test on the held-out
test events. For each repeat, it keeps the PMT images and truth labels fixed but
shuffles all MRD inputs together between events: `numMRDTracks`, track-start
positions, energy loss, track length, track angle, and the track mask. It then
recalculates pion ROC-AUC, average precision, Brier score, efficiency, and
purity.

The terminal prints the decreases in pion ROC-AUC, average precision, and
efficiency × purity. A clearly positive decrease means the trained network is
using event-correlated MRD information. A result near zero means the MRD inputs
are adding little measurable information on that held-out sample. Negative
values mean the shuffled inputs performed better, which can indicate statistical
fluctuation or that the model is using the MRD information poorly.

The default is five deterministic shuffling repeats. Increase it for a more
stable uncertainty estimate at the cost of additional inference time:

```bash
python train_annie_ring.py \
  --file-list mc_files.txt \
  --mrd-ablation-repeats 20 \
  --output artifacts/annie_ring_pion.keras
```

This permutation test measures how much the trained model relies on the MRD
inputs. The strongest measurement of their incremental benefit is still to
train an otherwise identical image-only model with the same event split and
compare the two held-out results.

Training also creates a SHAP-style beeswarm that separately ranks:

- `numMRDTracks`
- `MRDTrackStartX`, `MRDTrackStartY`, and `MRDTrackStartZ`
- `MRDEnergyLoss`, `MRDTrackLength`, and `MRDTrackAngle`

For each branch, the plot shows the event-level change
`original pion_score - score after branch permutation`. Positive points mean
the event's real branch information increased its pion score; negative points
mean it decreased the score. Point color shows whether the original branch
value was relatively low or high. For vector branches, the displayed color is
the mean value across valid MRD tracks, while the permutation itself operates
on every retained track slot. The right side ranks branches by mean absolute
pion-score impact.

This is a model-agnostic permutation-impact diagnostic designed to resemble a
SHAP beeswarm; it is not an exact SHAP decomposition. Its default three repeats
require 21 additional inference passes for the seven MRD branches. Change the
precision/runtime tradeoff with:

```bash
--mrd-branch-importance-repeats 10
```

Because the MRD branches can be correlated, their individual permutation
importance can be shared or redistributed between related branches. Interpret
the ranking together with the all-MRD ablation, not as a causal ordering.

Export the trained hybrid model for C++ inference with the exporter in this
project. Its serving signature includes both image tensors, the ordered
`event_features` tensor, and the padded MRD track tensors. Its only output is
the continuous `pion_score` tensor. Downstream C++ should read the pion
threshold from the neighboring JSON:

```bash
python export_annie_ring_saved_model.py \
  artifacts/annie_ring_pion.keras \
  artifacts/annie_ring_pion_saved_model
```

The scalar feature order is saved in the JSON metadata and currently contains
only `numMRDTracks`. The exact MRD start positions are a separate
`mrd_track_starts` tensor with shape `(batch, 4, 3)` in X/Y/Z order. A
`mrd_track_properties` tensor with shape `(batch, 4, 3)` contains
`MRDEnergyLoss`, `MRDTrackLength`, and `MRDTrackAngle` for those same tracks. A
`mrd_track_mask` tensor with shape `(batch, 4)` is 1 for a real track and 0 for
padding. Therefore a one-track event retains its exact start position without
inventing three additional tracks.

The three MRD property branches may be stored either as per-track vectors or as
one scalar per event. Vector values are aligned with their corresponding track.
When a property is an event scalar, that same value is broadcast to every valid
retained track slot; the mask still removes padded slots. A scalar ROOT branch
cannot provide distinct property values for multiple tracks, so the model uses
it as shared event-level context for the track encoder.

Compare the MRD schemas of a working and failing ROOT file with:

```bash
python inspect_annie_mrd_schema.py working.root different.root \
  --tree phaseIITriggerTree
```

The report shows each ROOT type and whether Awkward reads it as an event scalar
or a per-event vector. It also reports sampled vector-length ranges and their
mismatch counts relative to `numMRDTracks`. The MRD start X/Y/Z inputs must be
per-event vectors; an event-scalar start coordinate does not contain enough
information to construct a multi-track set without an explicit interpretation.

For long input lists, place one ROOT path per line in a text file. Blank lines
and comments beginning with `#` are ignored; relative paths are resolved from
the list file's directory:

```bash
python train_annie_ring.py --file-list simulation_files.txt \
  --output artifacts/annie_ring_pion.keras
```

To train with two explicitly different detector-response groups, use one list
for MC that should be convolved on the fly and one list that should remain raw:

```bash
python train_annie_ring.py \
  --tuned-file-list mc_to_convolve.txt \
  --raw-file-list mc_to_leave_raw.txt \
  --pmt-response-calibration fitted_calibration.root \
  --pmt-tune-variant response \
  --output artifacts/annie_ring_pion_mixed_response.keras
```

`--convolved-file-list` is an alias for `--tuned-file-list`, and
`--unconvolved-file-list` is an alias for `--raw-file-list`. Files in the tuned
list are convolved during image construction; therefore, a ROOT file whose PE
branches are already convolved belongs in the raw list to avoid applying the
response twice. The `response` tune variant applies the Gain/Delta/Sigma
response, while `final` also replays residual hits. The saved JSON records each
source group, its response mode, and its selected-event count.

Do not put the same events in both lists merely as raw and tuned copies. The
current event-level random split could place one copy in training and the other
in validation or testing, producing overly optimistic metrics. Use independent
event samples in the two lists.

This command is **Model C**, a hybrid pion-only classifier. `pion_score` uses
absolute and event-normalized versions of the full-event `hitPE` channel and
the `hitPE_tankcluster` (or `hitPE_tankclusters`) channel in the angular and
unfolded image views. It also uses PE-weighted mean relative-time images built
from `hitT_zeroed_mintime` and `hitT_tankcluster_zeroed_mintime`. Relative time
is compressed with `log1p` and then standardized by the Keras normalization
layer fitted on the training split; it is not divided by an event-wide sum of
times. The normalized charge channels preserve ring topology while the
absolute channels retain total-light information. The
scalar tensor contains only `numMRDTracks`. A second input preserves up to four
exact start positions
from `MRDTrackStartX`, `MRDTrackStartY`, and `MRDTrackStartZ`. A third input
provides the aligned per-track `MRDEnergyLoss`, `MRDTrackLength`, and
`MRDTrackAngle` values. Starts and properties are normalized separately, then
combined track by track. The same dense encoder is applied independently to
every valid track, padding is removed with the mask, and global max pooling
makes the result insensitive to track order. Normalization is adapted only to
valid tracks in the training subset. Empty events contain four zero-padded
positions, four zero-padded property rows, and an all-zero mask.
Events with inconsistent X/Y/Z vector lengths or lengths inconsistent with
`numMRDTracks` are rejected. Events with more than four tracks retain the first
four entries in stored branch order; their full multiplicity remains available
through `numMRDTracks`, and the truncated-event count is saved in the model JSON
metadata. `clusterChargeBalance_tankcluster_pmt_filtered` is neither a model
input nor an event-selection cut.

The MRD representation and all six image channels feed the one pion head.
`pion_score` is supervised only by the pion truth label. The only decision
option is `--pion-threshold` (also accepted as `--threshold`). Scoring CSVs and
the exported SavedModel contain only `pion_score`.

Training also writes `annie_ring_pion.history.csv`, containing the per-epoch
training and validation metrics used to identify the best stopping point.
Events are split reproducibly and stratified by the pion truth label into 70%
training, 15% validation, and 15% testing.
Evaluation includes count and true-class-normalized confusion
matrices at the requested `--pion-threshold`. A separate confidence-band matrix
classifies `score < 0.20` as non-pion-like and `score > 0.80` as pion-like;
events in the middle band are excluded and their count is printed on the plot.
This confidence-band matrix is written in count and true-class-normalized forms.
A second count and normalized pair uses the looser confidence bands
`score < 0.30` for non-pion-like and `score > 0.70` for pion-like, excluding
the middle `0.30 <= score <= 0.70` region.
It also writes an efficiency/purity threshold scan as both PNG and CSV. Here,
pion efficiency is `TP/(TP+FN)`, pion purity is `TP/(TP+FP)`, and the third
curve is their product. The plot highlights the `0.20` and `0.80` confidence
boundaries and the configured `--threshold`. The CSV and JSON metadata also
record specificity, balanced accuracy, ordinary accuracy, F1, and the Matthews
correlation coefficient at each evaluated operating point. A Brier score
provides a threshold-independent check of probability calibration.

The ambiguity diagnostics define `0.20 <= pion_score <= 0.80` as the uncertain
region and write one multipage PDF. Its pages compare charged-only, pi0-only,
mixed-pion, and no-pion score distributions; pion multiplicity; leading-pion
kinetic energy; muon-pion opening angle; tank-cluster total PE; occupied
tank-cluster image bins; full-event and tank-cluster PE-weighted timing means
and timing spreads; and the joint kinetic-energy/opening-angle plane. The
companion binned CSV records the statistics behind each curve, while the event
CSV identifies the exact source file, tree entry, and leading-pion PDG for
every uncertain event.

One multipage PDF contains up to 20 unique held-out truth-pion events for visual
validation. It samples charged pions, the highest-scoring pions, events nearest
the configured decision threshold, the lowest-scoring pions, and additional
events when necessary to reach 20. Each event gets its own page with all four
PE image views, all four matching `hitT` image views, both Grad-CAM views, and
a dedicated information box. The four timing panels share one color scale so
their `log1p` PE-weighted mean relative times can be compared directly. The box
keeps the filename, entry, score, truth counts, opening angle, kinetic energies,
MRD multiplicity, and every retained MRD track readable without clipping. If
the test set contains fewer than 20 truth-pion events, all available events are
included and the terminal reports the smaller count.

By default, Model C applies this pion-ID event preselection:

```text
sel_CCInclusive_reco
&& Length$(MRDSide) > 0
&& Length$(MRDStop) > 0
&& Length$(MRDThrough) > 0
&& !MRDSide[0]
&& MRDStop[0]
&& !MRDThrough[0]
&& ccinc_cnn_fv_score_valid
&& ccinc_cnn_fv_score > 0.85
```

Use `--no-event-cuts` to disable this selection. The older spelling
`--no-bdt-cuts` remains available as an alias. Image construction also follows
the calibration feature ranges: full-event PE must be finite and non-negative,
while tank-cluster PE must be finite and in the half-open range `[0, 350)` PE.
Misaligned PMT charge/ID vectors, non-finite model inputs, and inconsistent MRD
track-vector lengths are rejected as input-quality requirements; they are not
additional physics selection cuts.

Training also writes test-set diagnostic products beside the model: ROC and
precision-recall curves, score distributions, efficiency/background rejection
versus threshold, a confusion matrix, a probability-calibration curve, training
history plots, the most confident misclassified events, Grad-CAM examples for
the pion image towers, and the multipage pion-example PDF. Each event page shows
the full-event and tank-cluster PE channels in both angular and unfolded views,
plus angular and unfolded Grad-CAM heatmaps. These pion-head maps measure the
combined influence of all six charge/time channels and are overlaid on
full-event `hitPE` for detector-coordinate context. The annotation also reports
the leading-pion PDG and truth opening angle in degrees between the muon and
leading pion. When present, `truth_leading_pion_pdg`,
`truth_leading_pion_kinetic_energy_GeV`, and
`truth_leading_pion_muon_opening_angle_deg` are used directly. Otherwise, the
leading pion is the highest-momentum `211`, `-211`, or `111` entry in aligned
`hadronic_pdgs` and `hadronic_p4`; p4 order is `[px, py, pz, E]` in GeV. Muon momentum falls
back to `trueFSLMomentum_X/Y/Z`, converted from MeV to GeV and restricted to
`abs(trueFSLPdg) == 13` when that PDG branch is present. None of these truth
values is supplied to the CNN. When the direct kinetic-energy branch is absent,
leading-pion kinetic energy is calculated as `E - m`; the existing
momentum-and-mass calculation is retained as a fallback.
Muon kinetic energy uses `T = sqrt(p^2 + m^2) - m`. Energies are reported in
GeV. The pion-muon opening angle is always written in degrees: radian truth
branches and angles derived with `arccos` are converted before plotting or CSV
output. This truth angle is separate from the reconstructed `MRDTrackAngle`
model input. If the ROOT file instead contains a scalar angle in
degrees, select it explicitly with
`--muon-pion-opening-angle-deg-branch BRANCH_NAME`. The test CSV contains the
same truth counts, opening angle, muon kinetic energy, and leading-pion kinetic
energy together with each event's source and entry. It also records the pion
truth label, all scalar and padded MRD inputs, `pion_score`, `pion_threshold`,
and `pion_prediction`. Its filename and all summary metrics are stored under
`evaluation` in the model JSON.

The misclassified-event output keeps the combined gallery and writes the
selected events to one multipage PDF named
`annie_ring_pion.misclassified_events.pdf` for the default model output. It
does not write separate PNG files for each event. Each event occupies one PDF
page. The selection initially takes up to 10 of the most confident false
positives and 10 of the most confident false negatives, then fills unused slots
from the other category.
Every example includes its source file, tree entry, true and predicted classes,
pion score, truth pion counts, truth muon-pion opening angle, and truth muon and
leading-pion kinetic energies. The reconstructed `MRDTrackAngle` shown in the
event annotation is converted from radians to degrees and labeled with `°`;
the model still receives the original branch value before its learned
normalization. Unavailable truth values are shown as `n/a`.

The unfolded tensor deliberately does not copy presentation-only objects from
the C++ event display. It excludes PMT number labels, titles, axes, legends,
event/run text, charge-histogram insets, detector outlines, region labels, and
truth information. Only the PMT position and accumulated PE are retained. This
prevents the network from learning annotations or other information that will
not be available when scoring data. Pion truth counts are used only for labels,
metadata, and diagnostic figure annotations; truth opening angles and kinetic
energies are also diagnostic-only. None of these truth quantities are image
channels or model inputs.

The angular map uses 16 × 32 bins by default and duplicates the periodic
azimuth edge before convolution. PE is accumulated per angular bin and
transformed with `log(1 + PE)`. Events with misaligned PE and detector-ID
vectors are rejected and counted in the model metadata.

Bad PMTs are masked before either image channel is filled. The default
`--pmt-mask bdt` reproduces the historical BDT policy: known shutoff PMTs are
excluded, except PMT 358, which that workflow deliberately retains. The exact
excluded IDs are saved in the model JSON. Alternative policies are:

```bash
# Keep only PMTs whose geometry-table status is ON
python train_annie_ring.py simulation.root --pmt-mask on

# Include every geometry PMT (diagnostics only)
python view_annie_ring.py simulation.root 42 --pmt-mask all
```

### Optional per-PMT response tuning

The ring model uses raw PE by default. For simulated events it can replay the
`final_pmt_tuning_parameters` payload written by
`Fit_indivdiualPMT_Gaussian_Convolution.cpp`. This payload has independent
regional parameters for full-event `hitPE` (`branch_kind=0`) and tank-cluster
`hitPE` (`branch_kind=1`):

```bash
python build_annie_training_images.py simulation.root \
  --pmt-response tuned \
  --pmt-response-calibration individual_pmt_fit_output.root \
  --pmt-tune-variant final \
  --output-dir model_a_tuned_images

python train_annie_ring.py simulation.root \
  --pmt-response tuned \
  --pmt-response-calibration individual_pmt_fit_output.root \
  --pmt-tune-variant final \
  --output artifacts/annie_ring_pion_tuned.keras
```

For each hit, Python selects the saved row matching PMT ID, branch kind, and
original PE region `[region_min, region_max_exclusive)`, then applies
`Gain*PE + Delta + Normal(0,Sigma)`. The deterministic Gaussian stream matches
the C++ `ordered-field-mixing-v2` implementation. `--pmt-tune-variant response`
stops there. The default, `--pmt-tune-variant final`, additionally replays the
stored residual hit weights as deterministic hit rejection or duplication;
the weights are never multiplied into PE as scale factors. In the image,
duplicated hits are equivalent to accumulating the transformed PE repeatedly
in the same PMT pixel.

For multiple ROOT inputs, the deterministic random stream uses the files in
the exact command-line or `--file-list` order, matching their TChain entry
ordering. Keep that order fixed when reproducing the same tuned simulation.

Older calibration ROOT files containing
`PMT_Calibrations/PMT_<id>/response_map` TGraphs remain supported. Those files
have one shared per-PMT map rather than separate full/tank payloads, and the
tune variant has no effect on them.

The calibration filename, SHA-256 digest, payload format, tune variant, random
stream version, source-file list, and mapped PMT count are saved in the
manifest/model metadata. This permits the exact calibration file to be checked
when tuned simulation is scored later.

The response map transforms **simulation toward detector data**. Therefore:

- train or preview simulated input with `--pmt-response tuned`;
- score simulated input with the same tuned calibration; and
- score beam-on detector data with the default `--pmt-response raw`.

For example, scoring tuned simulation requires:

```bash
python score_annie_ring.py artifacts/annie_ring_pion_tuned.keras simulation.root \
  --pmt-response tuned \
  --pmt-response-calibration individual_pmt_fit_output.root \
  --output tuned_mc_scores.csv
```

Scoring defaults to the tune variant stored with the model and rejects a
different calibration checksum or tune variant. Detector data remains raw.
The stored `sel_nu_mu_cc` decision is not recomputed after tuning, so this
replay changes the CNN images but does not model migration across that
preselection boundary.

The pion model is an event-level, weakly supervised, multi-task classifier:
separate truth labels identify pion presence, fiducial-volume membership, and
the numu CC category, but none provides a ring center or radius. Localizing or
counting individual rings requires corresponding per-ring truth targets (for
example particle direction and vertex) or manually labeled images.

## CC-inclusive tank-cluster model

`train_annie_CCinclusive.py` is a separate two-output trainer. It leaves the
pion model unchanged and learns

```text
ccinclusive_score target = sel_nu_mu_cc == true
fv_score target          = trueFV
```

`sel_nu_mu_cc` and `trueFV` provide supervision only; neither is an inference
input. The outputs use separate image towers and separate dense output branches,
while both also receive the scalar and MRD inputs. `--threshold` sets the
CC-inclusive decision threshold; `--fv-threshold` independently sets the FV
threshold. `--fv-loss-weight` controls the FV head's contribution to the total
training loss and defaults to 1.0.

The PMT input is a two-channel unfolded detector map. Channel 1 is built from
full-event `hitPE`, and channel 2 is built from `hitPE_tankcluster` (or
`hitPE_tankclusters`). The channels are routed separately: `ccinclusive_score`
uses only the tank-cluster channel, while `fv_score` uses both the full-event
and tank-cluster channels in its own CNN tower. The trainer does not request
reconstructed vertex-coordinate branches and does not build the vertex-centered
angular image. It therefore cannot learn from event-vertex coordinates through
its inputs. No reconstructed FV flag, including `sel_vertex_in_FV`, is read or
applied by default.

The model also receives a padded set of up to four MRD tracks. Each track has
`MRDTrackStartX/Y/Z`, `MRDTrackStopX/Y/Z`, `MRDEnergyLoss`, `MRDTrackLength`,
and `MRDTrackAngle`; `mrd_track_mask` distinguishes real tracks from padding.
It also receives these scalar features:

- `trigword == 5`
- `HasTank == 1`
- `HasMRD == 1`
- `TankMRDCoinc == 1`
- `NoVeto == 1`
- `sel_simpleRecoFlag == true`
- `numMRDTracks`

The trainer applies this hard event selection before splitting the sample:

```text
sel_CCInclusive_reco
&& Length$(MRDSide) > 0
&& Length$(MRDStop) > 0
&& Length$(MRDThrough) > 0
&& !MRDSide[0]
&& MRDStop[0]
&& !MRDThrough[0]
&& ccinc_cnn_fv_score_valid
&& ccinc_cnn_fv_score > 0.65
```

The three MRD status branches must be per-event vectors. Empty vectors are
rejected safely before their first element is tested. The precomputed
`ccinc_cnn_fv_score` and its validity flag are used only for preselection and
are not model inputs. The six Boolean scalar expressions listed above remain
model inputs rather than hard cuts. `sel_nu_mu_cc` is the CC-inclusive target
and is deliberately not a cut, so both signal and background remain available.
The trainer also retains both `trueFV = 0` and `trueFV = 1` events for the FV
head. If a restricted study is needed later,
`--apply-reco-fv-cut` enables a reconstructed-FV selection and auto-detects
`simpleRecoFV`, `recoFV`, or `sel_vertex_in_FV` in that order. Combine it with
`--fv-branch BRANCH_NAME` to select a specific reconstructed flag. This opt-in
cut is not recommended when training a general FV classifier.

Train from an MC file list with:

```bash
python train_annie_CCinclusive.py \
  --file-list ccinclusive_mc_files.txt \
  --pmt-response raw \
  --threshold 0.50 \
  --fv-threshold 0.50 \
  --batch-size 64 \
  --output artifacts/annie_CCinclusive.keras
```

Training produces the model and JSON metadata plus ROC, precision-recall,
score-distribution, confusion-matrix,
efficiency/purity, training-history, and held-out prediction files. It also
produces these held-out diagnostic outputs:

- `annie_CCinclusive.fv_roc_curve.png`,
  `annie_CCinclusive.fv_precision_recall_curve.png`, and
  `annie_CCinclusive.fv_score_distribution.png` measure FV separation.
- `annie_CCinclusive.fv_confusion_matrix.png` and its normalized counterpart
  apply `--fv-threshold`; `annie_CCinclusive.fv_efficiency_purity.png` and CSV
  scan the FV operating threshold.

- `annie_CCinclusive.gradcam_examples.png` shows a representative true
  positive, true negative, false positive, and false negative when each
  category is available. It shows separate heat maps from the CC tank-cluster
  tower and the FV two-channel tower.
- `annie_CCinclusive.misclassified_gallery.png` summarizes up to six of the
  most confident mistakes, with source entry, scalar inputs, and MRD tracks.
- `annie_CCinclusive.misclassified_events.pdf` contains up to 20 annotated
  false-positive and false-negative detector images in one PDF.
- `annie_CCinclusive.input_importance_beeswarm.png` gives separate CC and FV
  rankings for every model input: both image channels, all selection-flag
  inputs, `numMRDTracks`, MRD start and stop coordinates, energy loss, length,
  and angle.
- `annie_CCinclusive.input_importance.csv` records separate CC and FV ranks,
  score impacts, ROC-AUC decreases, and average-precision decreases for every
  input.

Use `--input-importance-repeats N` to change the number of permutations per
input; the default is 1 because a complete pass covers 18 inputs for both
outputs. The older `--mrd-branch-importance-repeats` spelling remains an alias.
More repeats reduce random variation but add inference time after training.
Test prediction and permutation diagnostics are streamed in batches rather than
copying the full test-image tensor. The default diagnostic batch size is 32;
lower it with `--diagnostic-batch-size 16` on a memory-constrained node. The
saved model can also be passed to
`export_annie_ring_saved_model.py`; its exported output is named
`ccinclusive_score` alongside `fv_score`.

## Moving the project

Copy the complete project directory to the destination system. The source uses
only relative paths, so it does not depend on its current location. On the target:

```bash
cd PionID
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.__version__)"
```

Each final model consists of two files that must remain together, for example:

```text
artifacts/pion_classifier.keras
artifacts/pion_classifier.json

artifacts/annie_ring_pion.keras
artifacts/annie_ring_pion.json
```

The `.keras` file contains the network and normalization layers. The `.json` file
stores preprocessing settings, the pion output definition and decision
threshold, response-tuning provenance, class counts, data split, test metrics,
and diagnostic filenames. Keep the
bundled `PMT_position_id_info.cvs` beside the Python files when moving the ring
model. ROOT itself is not required on the target because `uproot` reads the
files in Python.
