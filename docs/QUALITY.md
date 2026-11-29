# Official quality evaluation integration status

Paired PSNR/SSIM is implemented in `last.quality`; it is not the VBench2 V-score.
The full18dimension official scorer remains an open reproduction requirement.
Historical small-sample or proxy scores are not imported into the new benchmark.

The first new paired semantic diagnostic is stored in
`results/semantic_quality_integration.json`: one Hunyuan I2V Complex Landscape
case scores0.2for LAST and0.0for its unmarked reference, with one valid video
per state. It uses the official scoring function and auxiliary questions,
explicit local checkpoints, SDPA and SigLIP microbatch4 over all64sampled frames.
The previous full-batch attempt failed with GPU memory exhaustion and remains
in the audit history. This example does not establish an overall quality gain,
independent replication, or a completed V-score; the public summary keeps
`v_score` null and includes raw scores and receipt/video hashes.

The SIGMark comparison's augmented prompts and auxiliary question metadata are
pinned by37Git blob hashes in `configs/quality_metadata_manifest.json`:

```bash
python -m last.upstream --manifest configs/quality_metadata_manifest.json \
  --directory /path/to/SIGMark-quality-metadata --download
```

The script preserves the original files and verifies their bytes. Their source
is SIGMark-release commit3713243f2e002cb21bbc3da896094d39b2b528c9. Match each
augmented prompt to its exact row in the corresponding dimension prompt file,
then retain that row's official auxiliary questions. Do not invent replacement
questions or evaluate these structured dimensions as unrestricted custom input.

Prepare per-dimension metadata against the actual completed primary runs:

```bash
python -m last.quality_inputs --manifest configs/primary_manifest.json \
  --metadata-root /path/to/SIGMark-quality-metadata \
  --run-root /private/primary-runs --family hunyuan --mode i2v --method last \
  --output /private/quality-inputs/hunyuan-i2v-last
```

The command verifies all37upstream file hashes, generation identity and video
presence, preserves official auxiliary fields, and records video hashes. It
withholds scorer files if any of the400inputs are absent, while saving a complete
coverage report. `--allow-partial-diagnostic` explicitly permits diagnostic
metadata but does not permit a full-score claim. Reference uses the paired
unmarked videos from the LAST runs. Output directories must be new, preserving
previous coverage snapshots instead of silently overwriting them.

The primary manifest requires20videos per ordinary dimension (five prompts,
four seeds each), and60Diversity videos (three prompts,20seeds each). A complete
score must include the prescribed inputs, valid/applicable denominators and
all18dimension outputs. Missing or not-applicable results are not zeros.
To prepare a single dimension, add `--dimension Camera_Motion` (or another
dimension name from the frozen manifest). The command checks the official
metadata and scans only the videos assigned to that dimension. By default it
writes scoring inputs once all assigned videos are available. A selected
dimension can have full coverage while overall V-score remains unavailable.
The paired camera example below shows how to run the scorer.

## Official dimension runner

Before loading large scoring models, audit all eighteen dimension imports:

```bash
python -m last.quality_doctor --upstream /path/to/VBench/VBench-2.0 \
  --output /private/quality-import-audit.json
```

Each import runs in its own offline CPU subprocess with a timeout. The audit
retains import tracebacks, scorer source hashes and Python search paths.
For successful imports it also records the actually loaded package versions,
module paths and source hashes, plus loaded MMCV binary-extension hashes. These
can differ from package-manager metadata when compatibility overlays are used.
This inventory is evidence for constructing a standalone environment, not by
itself an installation lockfile or a validation of all compiled GPU operations.
Explicit dependency overlays can be supplied with repeated `--extra-pythonpath` options;
these are recorded, not treated as a clean installation. The output must be new.
Import success does not verify scoring weights, GPU operators or numerical scores.
The audit adds upstream's bundled dependency directories without changing their
files. If an overlay is required, its packages must still be pinned and validated
in the eventual standalone quality environment.

Audit reused package source against its installed wheel RECORD before claiming
an unmodified environment:

```bash
python -m last.package_audit --dist-info /env/site-packages/mmdet-3.0.0.dist-info \
  /env/site-packages/mmcv-2.2.0.dist-info --output /private/package-integrity.json
```

This checks Python-source hashes without importing the packages. RECORD itself
is local evidence, not proof of upstream authenticity. The reused diagnostic
environment has a disclosed MMDetection 3.0.0 modification: its MMCV upper-version
guard was increased to 2.3.0 to permit the locally built MMCV 2.2.0. The audit
found this one changed Python file among 1,158 MMDetection files and none among
128 MMCV files. This bypass is not an upstream-supported compatibility claim.
A small CUDA ROI Align check passed, but full anatomy evaluation and a standalone
validated environment remain pending. Do not reproduce this environment merely
by installing these two version numbers and assume the same behavior.

Acquire the exact upstream source (including its license files) without
executing its code during download:

```bash
python -m last.source_archive --manifest configs/vbench_source.json \
  --archive /path/to/cache/VBench-fd18b3d0.zip \
  --directory /path/to/VBench --download
```

An existing matching archive can be reused by omitting `--download`. The full
archive SHA256 is checked before extraction, unsafe paths are rejected, and
`LAST_SOURCE_RECEIPT.json` records every extracted file hash. Output must be a
new directory. The fixed upstream revision is preserved; this does not install
its dependencies or download scoring weights, and its own license applies.

`last.quality_score` calls the upstream `compute_<dimension>` function without
changing its questions, frames, model code or score formula. Use VBench source
revision `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`, with `--upstream` pointing to
its `VBench-2.0` directory. Install that scorer's dependencies separately; the
LAST video environment alone does not include all official scoring models.

```bash
python -m last.quality_score --upstream /path/to/VBench/VBench-2.0 \
  --inputs /private/quality-inputs/hunyuan-i2v-last \
  --dimension Camera_Motion --submodules /private/camera-submodules.json \
  --device cuda --output /private/quality-scores/hunyuan-i2v-last/Camera_Motion
```

The submodules JSON is the exact dictionary expected by the upstream dimension
function (for Camera Motion: `{"repo":"facebookresearch/co-tracker","model":"cotracker2"}`).
Upstream model acquisition may require network access. For the tracker-based
dimensions, an explicit `--cotracker-checkpoint /path/to/cotracker2.pth` avoids
unversioned `torch.hub` code acquisition: it uses the selected VBench checkout's
bundled CoTracker2 predictor with `window_len=8` and strict checkpoint loading.
The receipt identifies this model-loading adaptation and hashes both the weight
file and all bundled tracker Python files. The official scoring function remains
unchanged. Other hub requests fail instead of silently downloading a substitute.
Without that option the official model loader is used as-is. This entry point
does not silently redirect checkpoints, patch official code or substitute scores.
For LLaVA-based dimensions, `--llava-siglip /path/to/local/siglip` explicitly
selects a local vision tower through the bundled LLaVA implementation. Combine
it with `--llava-attention sdpa` (default for this adapter) or
`--llava-attention flash_attention_2`. The adapter records the attention backend,
SigLIP file hashes and bundled LLaVA Python hashes. SDPA is a disclosed backend
adaptation, not a claim of bit-identical Flash Attention outputs. The dimension's
official questions, 64-frame sampling where prescribed, generation parameters
and score function remain unchanged. Set `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` when testing cached models so an upstream fallback cannot
silently acquire a different model. The submodules JSON must still supply the
local LLaVA checkpoint under `llava`. Runtime validation of these large models
is separate from the CPU import audit.
If full-batch SigLIP encoding exhausts GPU memory, the explicit option
`--llava-vision-batch 4` processes the same sampled images in groups of four,
concatenating features in original frame order. This does not remove frames or
change questions, pooling or downstream scoring. The receipt records the
microbatch size; the default0 retains the original full batch. SigLIP encodes
each image independently, but a changed batch shape may change floating-point
roundoff. Tests verify frame count/order using an independent-image fixture;
they do not prove bit-identical scores from the pretrained model. Keep runtime
failures and compare actual scoring results before declaring this adapter valid.
The receipt records source, question-input and submodule-configuration hashes,
runtime, seed and applicability counts. `official_result.json` retains raw
outputs. Missing/duplicate video results or unexpected score ranges fail the
run. `-1` remains not applicable; all-not-applicable gives a null mean.
Diversity uses prompt-level units and requires 20 videos per prompt, even in
explicit diagnostic mode. Other dimensions use video-level units.

This runner has unit coverage for missing outputs, applicability and Diversity
denominators; full GPU scorer integration is still pending. Official model
acquisition, isolated scorer dependencies and aggregate validation still need
completion in this release. Do not interpret availability of this command as
evidence of a completed V-score.

## Aggregate verified dimension outputs

Store each dimension's output under `scores/<Dimension>/` as in the command
above, then run:

```bash
python -m last.quality_report --inputs /private/quality-inputs/hunyuan-i2v-last \
  --scores /private/quality-scores/hunyuan-i2v-last \
  --output /private/quality-scores/hunyuan-i2v-last/summary.json
```

The report checks question-input hashes, recomputes dimension means from raw
official outputs, and checks the prescribed five prompts times four videos per
ordinary dimension and three prompts times twenty videos for Diversity. It
averages dimensions within each of the five official categories, then averages
the five categories equally. This is not an unweighted mean of eighteen scores.
Missing, failed or entirely not-applicable dimensions yield a null V-score;
partial input coverage also yields null. Valid/applicable counts remain visible
for every dimension; not-applicable samples are never converted to zeros.
Receipts and raw outputs are hashed into the report for traceability.
# Paired fidelity table aggregation

Run `python -m last.fidelity_summary --plan /private/primary-plan.json --root
/private/primary --output /private/new-fidelity-summary.json` to aggregate the
planned PSNR/SSIM pairs. The command rechecks each reference/marked MP4 hash and
generation identity. Missing samples prevent final scores. The main aggregate
is the arithmetic mean of per-video PSNR; PSNR computed from average MSE is
reported separately and must not be silently substituted. Identical pairs have
infinite PSNR, represented by null plus an explicit infinity flag, not zero.
This table does not supply the official V-score or perceptual/dynamic quality.

The output's `receipts` list contains one entry per available pair, including
the sample ID, method, backbone, generation mode, MP4 hashes and per-video
scores. To reproduce a cell's observed SSIM, select entries with the same
`family`, `mode` and `method` and average their `ssim` values with equal
weight. The corresponding `cells` entry lists the expected count and missing IDs.

The [first 60 Hunyuan I2V LAST sample IDs](../results/hunyuan_i2v_last_first60_fidelity.json)
provide a worked example. The snapshot covers all 60 pairs. Both videos in
each measured pair were re-read from MP4 for the original metric, and both
file hashes were checked against that receipt when collecting the snapshot.

| Prompt dimension | Measured / planned in prefix | Mean video PSNR (dB) | Mean SSIM |
| --- | ---: | ---: | ---: |
| Camera Motion | 20 / 20 | 31.44 | 0.9379 |
| Complex Landscape | 20 / 20 | 32.25 | 0.9275 |
| Complex Plot | 20 / 20 | 32.98 | 0.9409 |
| All observed pairs | 60 / 60 | 32.22 | 0.9354 |

The frozen primary branch has 400 samples. These three dimensions appear
first in manifest order, so the interim means characterize that prefix.

## MMCV build compatibility work (not yet an accepted scorer environment)

The upstream anatomy stack uses MMDetection 3.0, whose version check requires
MMCV below 2.1. MMCV 2.0.1 forces C++14, whereas the selected PyTorch 2.5 build
requires C++17. `tools/build_mmcv201.py` provides the explicit build-only fix:
it verifies the pinned source archive, records the patch and hashes, changes
only compiler-standard flags, and builds a wheel without installing it. It
does not bypass MMDetection's version guard or change scoring formulas.

With the intended quality-environment Python and PyTorch already installed:

```bash
python tools/build_mmcv201.py --output /private/new-mmcv-build \
  --cuda-home /usr/local/cuda-12.1 --cuda-arch 8.9 --jobs 4
```

Use an unused output directory. An existing downloaded archive can be supplied
with `--source-archive`; the same SHA-256 check applies. Architecture 8.9 is the
L40 used here, not a universal GPU setting. Compilation hides CUDA devices and
does not launch GPU kernels. `receipt.json`, `cpp17.patch`, and `build.log`
retain provenance and failures. The CUDA toolkit and host compiler must be
available in addition to PyTorch; this command does not install system tools.

The server build subsequently completed. The wheel SHA-256 is
`14f5cdbf75a27ddb046c1920627a0ebccfb3112d166f7a2cd5f28b6ed044c0cc`.
MMEngine0.10.5 initially failed to import with PyTorch2.5 because of duplicate
Adafactor registration; the official0.10.6 compatibility fix resolved that error
([release notes](https://github.com/open-mmlab/mmengine/releases/tag/v0.10.6)).
After correcting the validation script to call the functional ROIAlign operator
with positional arguments, its CPU forward and backward checks passed with
MMCV2.0.1 and PyTorch2.5.1+cu124. Both failed validation attempts are retained.
After installing the upstream quality-specific dependency versions, all18
modules pass import checks in the isolated environment. A small CPU/CUDA
ROIAlign forward/backward parity test also passes on L40 (maximum absolute
errors5.96e-8 and1.19e-7). `results/quality_environment_progress.json` records
the scorer source hashes and compiled-extension hash. The quality environment
uses fsspec2024.9.0 and timm0.4.12; the video environment remains unchanged.
RetinaFace/OpenCV dependency-metadata conflicts, a final clean-install lock,
model-weight validation and full real-video scorer execution remain unresolved.
This is not a completed V-score installation or an overall quality result.


### Shared bundled-dependency paths

The import doctor and real scorer now use `last.quality_paths.scorer_paths` to
load the same bundled third-party directories. Previously, the doctor supplied
these paths but the real scorer only supplied the VBench root (plus optional
LLaVA), so Instance Preservation failed with `No module named swift` despite a
successful import audit. An isolated offline subprocess reproduced that failure;
the corrected path setup imports the bundled official Swift successfully.
This fixes module discovery only, without changing scorer formulas or weights.
The actual scorer records its bundled search paths in the receipt. Successful
imports still do not establish successful model loading or complete V-score.

### Input video provenance

Quality-input preparation now compares each marked MP4 with its previously
recorded generation hash, rather than accepting a new hash of any file at that
path. For reference MP4s, it uses a recorded generation reference hash when
available. Older LAST runs can instead use an existing paired `quality.json`:
both reference and marked hashes must match, and the marked hash must also
match generation. Missing provenance or changed files stop preparation; hashes
are not backfilled into old receipts. Each coverage entry records which receipt
anchored the video. These checks do not change official scoring or applicability.

The scorer also verifies every selected MP4 against the prepared coverage before
loading scoring models and after evaluation. This includes all 20 seeds in a
Diversity group, not just the representative path used in the official result.
Metadata, submodule configuration and coverage hashes are checked again before
a result can be marked completed. Changed files cause failure; official output
already produced is retained for diagnosis rather than counted as a valid score.

Coverage produced before this check may lack explicit video paths. Regenerate it
with `last.quality_inputs` using the same manifest and original run receipts in
a **new output directory**, then pass that directory to `last.quality_score`.
Do not add hashes or paths manually to old coverage: preparation must verify the
existing generation or paired-fidelity evidence. Keep previous scoring outputs
and their source revision for provenance. Frozen running experiments keep their
original version; this change does not retroactively certify their inputs.

### Fresh-environment semantic scorer check

[Verified paired evidence](../results/quality_fresh_semantic_pair.json) records
one `Complex_Landscape` pair (`paper-020`) evaluated from public revision
`723f62ad22f584ed481016a91b466f526ff007b2` in the fresh quality environment,
without historical Python overlays. LAST scored 0.2 and its reference 0.0;
both had one applicable video, and both official outputs exactly matched the
previous environment. The reference zero is an actual valid score, not a value
substituted for a failed or inapplicable evaluation.

An independent post-run audit checked the actual MP4s, metadata, submodule
configuration, receipts and raw result hashes, and matched the loading adapters.
The disclosed adapter used SDPA attention and vision microbatches of four while
retaining all 64 sampled frames. This is a runtime consistency check for one
dimension and one pair, not a full V-score or evidence of improved video quality.

### Camera Motion on all 20 planned Hunyuan I2V pairs

Five camera-motion prompts have four samples each. All 40 videos received a
valid official score using the same CoTracker checkpoint on the L40. The
reference mean was 0.35 and the LAST mean was 0.25. Five pairs scored 1 for
both videos, thirteen scored 0 for both, and two scored 1 for the reference
and 0 for LAST. These scores cover one dimension of VBench2.

The [paired scores](../results/quality_camera_motion_20_pairs.json) include the
sample IDs, MP4 hashes, scorer revision, checkpoint hash and raw result hashes.

The camera scorer uses the 204,396,415-byte `cotracker2.pth` from Meta's
[`facebook/cotracker` release](https://huggingface.co/facebook/cotracker/blob/60495999ebd33af25fc51d89f83d1d6de3bc18a5/cotracker2.pth).
To populate the model cache from a fixed revision, run:

```bash
TRACKER="$(hf download facebook/cotracker cotracker2.pth --revision 60495999ebd33af25fc51d89f83d1d6de3bc18a5)"
```

Alternatively, download the linked file and set `TRACKER` to its local path.
The scoring example below checks its SHA-256 against the measured run.

To score the same subset, run the following from the repository root in the
quality environment. Set `PRIMARY_RUNS` to the primary campaign output,
`QUALITY_METADATA` to the pinned SIGMark metadata directory, `VBENCH` to the
`VBench-2.0` source directory, `TRACKER` to the local CoTracker2 checkpoint
and `CAMERA_OUT` to a new output directory. Both states read the same LAST
sample directories. Each directory must contain its marked and reference videos.

```bash
(
  set -eu
  mkdir "${CAMERA_OUT:?}"
  printf '%s\n' '{"repo":"facebookresearch/co-tracker","model":"cotracker2"}' > "$CAMERA_OUT/tracker.json"
  printf '%s  %s\n' 362f5274376d610dc987b6daf2c2fefe63e06e1835f4ec1a10d0a15c5a4eef4f "${TRACKER:?}" | sha256sum --check
  for state in last reference; do
    inputs="$CAMERA_OUT/$state-inputs"
    python -m last.quality_inputs --manifest configs/primary_manifest.json \
      --metadata-root "${QUALITY_METADATA:?}" --run-root "${PRIMARY_RUNS:?}" \
      --family hunyuan --mode i2v --method "$state" --dimension Camera_Motion --output "$inputs"
    python tools/export_quality_dimension.py --manifest configs/primary_manifest.json \
      --inputs "$inputs" --check-inputs Camera_Motion
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m last.quality_score \
      --upstream "${VBENCH:?}" --inputs "$inputs" --dimension Camera_Motion \
      --submodules "$CAMERA_OUT/tracker.json" --cotracker-checkpoint "$TRACKER" \
      --device cuda --allow-partial-diagnostic --output "$CAMERA_OUT/$state"
  done
)
```

Each state's `receipt.json` contains the mean and valid-video count.
`official_result.json` contains the per-video scores. The partial-input flag
allows the other dimensions to be absent while the sample check above requires
full Camera Motion coverage.

### Hunyuan I2V paired LLaVA scoring

Use the same `PRIMARY_RUNS`, `QUALITY_METADATA` and `VBENCH` paths as above.
For Complex Landscape use `DIMENSION=Complex_Landscape` (default). For the two temporal dimensions use `DIMENSION=Dynamic_Attribute` or `DIMENSION=Dynamic_Spatial_Relationship`. Export the selected value and set `LANDSCAPE_OUT` to a new directory for that dimension, `LLAVA` to the local LLaVA checkpoint
directory, `QWEN` to the local Qwen checkpoint and `SIGLIP` to the local SigLIP directory. Run in the quality
environment from the repository root. Both arms must contain the same 20
planned sample IDs before either arm is scored.

```bash
(
  set -eu
  dimension="${DIMENSION:-Complex_Landscape}"
  case "$dimension" in Complex_Landscape|Dynamic_Attribute|Dynamic_Spatial_Relationship) ;; *) exit 2 ;; esac
  mkdir "${LANDSCAPE_OUT:?}"
  python -c 'import json,sys; from pathlib import Path; print(json.dumps({k: str(Path(v).resolve(strict=True)) for k, v in zip(("llava", "qwen"), sys.argv[1:])}))' \
    "${LLAVA:?}" "${QWEN:?}" > "$LANDSCAPE_OUT/submodules.json"
  for state in last reference; do
    inputs="$LANDSCAPE_OUT/$state-inputs"
    python -m last.quality_inputs --manifest configs/primary_manifest.json \
      --metadata-root "${QUALITY_METADATA:?}" --run-root "${PRIMARY_RUNS:?}" \
      --family hunyuan --mode i2v --method "$state" --dimension "$dimension" --output "$inputs"
    python tools/export_quality_dimension.py --manifest configs/primary_manifest.json \
      --inputs "$inputs" --check-inputs "$dimension"
  done
  for state in last reference; do
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m last.quality_score \
      --upstream "${VBENCH:?}" --inputs "$LANDSCAPE_OUT/$state-inputs" \
      --dimension "$dimension" --submodules "$LANDSCAPE_OUT/submodules.json" \
      --llava-siglip "${SIGLIP:?}" --llava-attention sdpa --llava-vision-batch 4 \
      --device cuda --allow-partial-diagnostic --output "$LANDSCAPE_OUT/$state"
  done
)
```

For each state, read the dimension mean together with `valid_units` and
`not_applicable_units` in `receipt.json`. Match rows in `official_result.json`
by the parent sample directory of the video path when examining paired outcomes.


The [20 measured Complex Landscape pairs](../results/hunyuan_i2v_complex_landscape_20_pairs.json)
scored 0.13 on average in each arm. All 40 videos received valid scores. LAST
scored higher on three pairs, lower on three and equally on fourteen. The
JSON records the official per-video scores and the hashes of the MP4s, raw
outputs and scoring receipts.

For Dynamic Attribute, the official scorer samples 64 frames uniformly and asks the auxiliary questions for that prompt. A video scores 1 if every answer contains “yes” (case-insensitive), and 0 otherwise. Average the 20 video scores per arm. The coverage and scoring receipts identify the inputs used for each mean.
The [verified Dynamic Spatial Relationship inputs](../results/hunyuan_i2v_dynamic_spatial_verified_inputs.json)
cover manifest IDs `paper-160` through `paper-179` for LAST and its unmarked
reference. Each arm has four seeds for each of five prompts. The upstream
scorer samples 64 frames uniformly. It asks the first question on the first 32 sampled
frames and the second on the final sampled frame. Both responses must contain “yes”
for a video to score one. The dimension mean uses 20 video scores per arm.
The input record contains sample identifiers and MP4 hashes only.

Wan-2.2 T2V Camera Motion has [20 paired official scores](../results/wan22_t2v_camera_motion_20_pairs.json). The scorer marked 12/20 LAST and 11/20 unmarked references correct; all 40 clips were applicable. This is one quality dimension.

### Reuse a completed official dimension after coverage grows

Add `--prior-dimension NAME ORIGINAL_INPUT_DIRECTORY SCORE_DIRECTORY` to
`last.quality_report` for each previously scored dimension. Supply the
current input directory through `--inputs` and the regular dimension-score
root through `--scores`. A dimension can have only one supplied score source.
The report checks family, generation mode, method, manifest digest, exact
dimension metadata, video hashes and scoring receipt against the original
and current snapshots. It recomputes the mean from the official raw result.

The [LAST](../results/hunyuan_i2v_quality_four_dimensions_last.json) and
[reference](../results/hunyuan_i2v_quality_four_dimensions_reference.json)
reports cover Composition, Camera Motion, Complex Landscape and Complex Plot
for Hunyuan I2V. Add both files via `--quality` to the Hunyuan
`last.clean_table` command to display measured coverage of 4/18 dimensions.
Each dimension has 20 valid video scores per arm. A full V-score remains
pending until the remaining dimensions and primary input coverage are complete.

Hunyuan I2V also has 60 Diversity videos per arm (three scoring units).
The [five-dimension LAST report](../results/hunyuan_i2v_quality_five_dimensions_last.json)
and [matching reference report](../results/hunyuan_i2v_quality_five_dimensions_reference.json)
combine that evidence with the preceding four dimensions. Creativity is the
mean of Composition and Diversity: 0.397738 for LAST and 0.402432 for the
reference. Both are category scores. The Table 1 command accepts these
two files in place of the four-dimension snapshots.

To reproduce a public per-unit evidence file from a completed official run:

```bash
python tools/export_quality_dimension.py --manifest configs/primary_manifest.json \
  --inputs /private/scoring-inputs --scores /private/completed-dimension \
  --output quality-units.json
```

The command checks the prompt and seed assignment, rehashes every MP4,
and recomputes the mean and applicable unit count from official results.
For Diversity, each of the three scores is attached to all 20 of its
corresponding video IDs. Ordinary dimensions attach one score to each video.

Hunyuan T2V [native VideoMark camera scores](../results/hunyuan_t2v_videomark_camera_units.json)
were evaluated on paper-000 through paper-019. The official metric awarded
4/20, compared with 4/20 for LAST and 3/20 for the unmarked LAST reference
on the same manifest IDs. The [VideoMark dimension report](../results/hunyuan_t2v_videomark_quality.json)
can be passed to Table 1 via `--quality`. It covers Camera Motion and Complex Landscape (2/18 dimensions).
Six Table 1 inputs for the completed Camera Motion dimension on Hunyuan T2V, Wan-2.2 I2V and Wan-2.2 T2V are in [results/camera_motion](../results/camera_motion/). For each pipeline and method, the camera_units file contains the 20 individual official scores and MP4 fingerprints; the camera_quality file is accepted by `python -m last.clean_table --quality`. LAST/reference means are 0.20/0.15, 0.80/0.75 and 0.60/0.55 respectively. Every difference is one video out of 20. These six results reuse the existing official model evaluations.

Before launching an expensive scorer on an available dimension of a partial
primary run, verify the full set of assigned prompts, seed order and MP4
fingerprints. Repeat for both input directories for a paired comparison:

```bash
python tools/export_quality_dimension.py --manifest configs/primary_manifest.json \
  --inputs /private/scoring-inputs --check-inputs Complex_Landscape
```

This command reports input coverage only. A completed official scorer receipt
and its individual scores are required for a dimension mean.

For a CPU recount using the exported official scoring units in this repository,
run each command from the repository root in Bash:

```bash
python tools/quality_units_table.py results/hunyuan_i2v_quality_units/*_last.json
python tools/quality_units_table.py results/hunyuan_i2v_quality_units/*_reference.json
```

The five Hunyuan I2V dimensions cover 140 distinct videos per arm. Diversity
is scored per prompt. The GitHub Actions artifact `audited-partial-clean-tables`
includes the Hunyuan and Wan Table 1 files and the per-pipeline dimension
means used to build them in `quality/`. Each workflow run recomputes those
means from the published scoring units.

Diversity
contributes three prompt-level scores from 60 videos. Each other dimension
contributes 20 video scores. The tool checks all video IDs and prompt groupings
against the primary manifest before averaging applicable units within each
dimension and dimensions within each complete category.

In Table 1 a quality coverage label such as `pending (5/18 dimensions)`
counts dimensions with complete dimension inputs and at least one applicable
official scoring unit. A partial input set stays outside this count, including
a set with the expected number of units but incomplete prompt/seed grouping.
If official results include inapplicable units, the table lists their counts
below the affected rows. An all-inapplicable dimension has no mean.

The [November 26 inventory](../results/quality_input_inventory_all_nov26.json) covers 18 dimensions for all six methods in all four pipelines. Hunyuan T2V VideoMark has 39 verified videos, including 19 of the 20 required Complex Landscape videos. Hunyuan I2V SIGMark has one input. The inventory counts generated videos whose hashes match their receipts; scoring uses separate evaluator outputs.

After generation of `paper-039`, the Hunyuan T2V VideoMark run reached
[20 verified Complex Landscape inputs](../results/hunyuan_t2v_videomark_landscape_verified_inputs.json).
They cover five prompts with four assigned seeds each. The [official per-video scores](../results/hunyuan_t2v_videomark_landscape_units.json) average 0.17 across 20 valid videos. The evaluator's attention-mask warning is retained in the run log.

For Hunyuan I2V Camera Motion, the [paired scoring input list](../results/hunyuan_i2v_last_lfg_camera_inputs20.json) identifies the 20 assigned videos for both LAST and LFG. All 40 video hashes match the marked outputs in the [paired fidelity report](../results/hunyuan_i2v_fidelity20.json). The [official LAST scoring units](../results/hunyuan_i2v_quality_units/camera_all20_last.json) give 5/20 (0.25); the [official LFG units](../results/hunyuan_i2v_lfg_camera_units.json) give 8/20 (0.40).

Across the four pipelines, compare the official binary Camera Motion scores by
joining each LAST video to its unmarked reference on the same video ID. Each
row covers 20 videos (five prompts, four seeds each).

| Pipeline | Both satisfy the prompt | LAST only | Reference only | Neither |
|---|---:|---:|---:|---:|
| Hunyuan I2V | 5 | 0 | 2 | 13 |
| Hunyuan T2V | 3 | 1 | 0 | 16 |
| Wan-2.2 I2V | 15 | 1 | 0 | 4 |
| Wan-2.2 T2V | 11 | 1 | 0 | 8 |

The scorer changed its binary judgment on 5 of 80 paired observations. These
observations reuse prompts across pipelines. To reproduce the counts, group
the paired scores by their ordered value (LAST, reference) using the
[Hunyuan I2V units](../results/hunyuan_i2v_quality_units/) and the
[other three pipelines' units](../results/camera_motion/).
This dimension assesses the requested camera movement; visual fidelity and the
overall V-score require separate measurements.

On these 20 Camera Motion cases, all five videos satisfying the official criterion under LAST also satisfied it under LFG. Three additional videos satisfied it only under LFG; the other twelve scored zero under both methods. The reference from the LAST generation branch scored 7/20. The 20 videos comprise five prompts with four seeds each. This paired comparison measures adherence to the specified camera motion.

After verifying the score files with the Table 1 workflow, reproduce the binary counts from the repository root:

```python
import json
from collections import Counter
from pathlib import Path

root = Path("results")
def camera_scores(path):
    report = json.loads(path.read_bytes())
    assert report["dimension"] == "Camera_Motion"
    scores = {unit["videos"][0]["video_id"]: unit["score"] for unit in report["units"]}
    assert len(scores) == 20 and set(scores.values()) <= {0, 1}
    return scores

last = camera_scores(root / "hunyuan_i2v_quality_units/camera_all20_last.json")
lfg = camera_scores(root / "hunyuan_i2v_lfg_camera_units.json")
assert last.keys() == lfg.keys()
print(Counter((last[key], lfg[key]) for key in last))
```

The [November 29 scoring backlog](../results/quality-score-gaps-nov29.md) lists every fully supplied dimension awaiting an official score. It joins the input inventory with the same dimension reports used for Table 1. The ten rows cover 200 video evaluations. Hunyuan I2V LFG still has 20 inputs awaiting scores for each of Complex Landscape and Complex Plot. Its completed [Composition scoring units](../results/hunyuan_i2v_lfg_composition_units.json) average 0.54, compared with 0.55 each for LAST and the unmarked reference across the same five prompts and four seeds. LAST and LFG tie on 19 videos, and LAST scores higher on one. To rebuild this list from the repository root using only the Python standard library:

```bash
PYTHONPATH=src python3 -S tools/quality_score_gaps.py --inventory results/quality_input_coverage_nov29.json \
  --scores results/camera_motion/*_quality.json results/hunyuan_i2v_quality_six_dimensions_*.json \
  results/hunyuan_t2v_videomark_quality.json results/hunyuan_i2v_lfg_quality.json
```

The [November 28 inventory](../results/quality_input_coverage_nov28.json) covers six methods or reference arms in all four pipelines. Hunyuan T2V VideoMark has 20/20 inputs for both Camera Motion and Complex Landscape. The landscape inputs span paper-020 through paper-039; the official evaluator scored all 20. The input metadata and all 20 MP4 fingerprints match the archived run, so the [per-video scores](../results/hunyuan_t2v_videomark_landscape_units.json) can be reused. Their mean is 0.17. Hunyuan I2V LAST and its reference have complete inputs for seven of 18 dimensions. The inventory can be rebuilt with the command below using all default methods.

The [November 25 input inventory](../results/quality_input_coverage_nov25.json)
records available and expected videos for each dimension before semantic
scoring. LAST and its reference had complete inputs for six Hunyuan I2V,
three Hunyuan T2V, two Wan I2V and one Wan T2V dimensions. LFG had partial
videos in all four pipelines and no complete dimension input set. Input
availability measures a different stage from the number of official scores.
During acquisition an older generation may finish before its paired fidelity
receipt binds the reference MP4. The preparer lists that reference as missing
while the campaign is running and checks it on the next pass.

The [native baseline input inventory](../results/native_quality_input_inventory_nov25.json) covers the same 400 assigned samples and 18 dimensions in each pipeline. Hunyuan T2V VideoMark has all 20 Camera Motion inputs and 18/20 Complex Landscape inputs. The Camera Motion MP4 hashes match the published 20 scoring units, so the existing 4/20 score can be reused. Hunyuan I2V VideoShield has one Camera Motion input. The remaining ten native pipelines have no verified inputs under the formal acquisition root.

To rebuild this inventory, set the two paths to the official metadata checkout and primary generation root:

```bash
python tools/quality_input_inventory.py --metadata-root "$QUALITY_METADATA" --run-root "$PRIMARY_RUNS" \
  --methods sigmark videoshield videomark > native-quality-inputs.json
```

Omit `--methods` to include LAST, its unmarked reference and LFG in the same inventory. Counts describe inputs at the time of the scan.

The [November 26 scan after the 17:00 Beijing release](../results/quality_input_inventory_nov26_after1700.json)
checked each MP4 against its recorded fingerprint and its prompt and seed against the
manifest. For LAST, the number of dimensions with all assigned input videos was:

| Pipeline | Verified LAST clips | Dimensions with all inputs | Dimensions with reported scores in the 17:00 Table 1 |
|---|---:|---:|---:|
| Hunyuan I2V | 180 | 7/18 | 5/18 |
| Hunyuan T2V | 74 | 3/18 | 1/18 |
| Wan I2V | 44 | 2/18 | 1/18 |
| Wan T2V | 24 | 1/18 | 1/18 |

Hunyuan I2V still needs official scores for Dynamic Attribute and Dynamic
Spatial Relationship on its available inputs. On Hunyuan T2V the two
ready dimensions awaiting scores are Complex Landscape and Complex Plot.
Wan I2V has all 20 Complex Landscape inputs. The inventory includes the
per-dimension denominators, including 60 assigned clips for Diversity.

For a dimension with a published unit report, check the current prepared MP4s before scheduling inference:

```bash
python tools/export_quality_dimension.py --manifest configs/primary_manifest.json \
  --inputs "$VIDEOMARK_T2V_INPUTS" --match-units results/hunyuan_t2v_videomark_camera_units.json
```

This command verifies the pipeline, manifest, sample IDs, seed grouping and video bytes, then recounts applicability and the mean from the existing scores. For the published VideoMark camera run it returns 20 matched videos, 20 valid units and a mean of 0.20. Scorer and question provenance remain attached to the original scoring receipt.

For Hunyuan I2V Dynamic Spatial Relationship, the [LAST scoring units](../results/hunyuan_i2v_quality_units/spatial_relationship_all20_last.json) and [unmarked reference units](../results/hunyuan_i2v_quality_units/spatial_relationship_all20_reference.json) agree on all 20 clips. Both means are 0.25. The video fingerprints match the primary fidelity records.

### Per-unit LAST and reference comparisons

For the Hunyuan I2V primary run `paper-291`, LAST and LFG used identical
reference MP4 bytes. LAST measured 35.49 dB PSNR and 0.9585 SSIM. LFG
measured 25.03 dB and 0.8137 SSIM. Recompute the two measurements from
their generation and fidelity receipts with:

```bash
python tools/paired_prefix_fidelity.py --report results/hunyuan_i2v_primary_slice291.json \
  --root "$PRIMARY_RUNS" > fidelity-paper291.json
```

The archived output is [the paper-291 paired fidelity report](../results/hunyuan_i2v_paired_fidelity_slice291.json).
Across this case and the preceding [21-case prefix](../results/hunyuan_i2v_fidelity21.json),
the per-video means are 31.66 dB / 0.9382 for LAST and 22.68 dB / 0.7405
for LFG. Each method is compared with its own reference. Three of the
22 pairs have identical reference MP4 fingerprints across methods.

The Hunyuan I2V subset has official scores on six of 18 dimensions. Diversity
uses one scoring unit per prompt (20 videos each). The other five dimensions
use one scoring unit per video.

| Official dimension | LAST mean | Unmarked mean | Units where LAST scored higher / equal / lower |
|---|---:|---:|---:|
| Camera Motion | 0.25 | 0.35 | 0 / 18 / 2 |
| Composition | 0.55 | 0.55 | 0 / 20 / 0 |
| Diversity | 0.24548 | 0.25486 | 0 / 0 / 3 |
| Complex Landscape | 0.13 | 0.13 | 3 / 14 / 3 |
| Complex Plot | 0.08 | 0.07 | 1 / 19 / 0 |
| Dynamic Spatial Relationship | 0.25 | 0.25 | 0 / 20 / 0 |

The following command checks both MP4 fingerprints against the paired
fidelity records before comparing the official scores. It excludes a
pair from the difference if the scorer marked either unit inapplicable.

```bash
units=results/hunyuan_i2v_quality_units
for dim in camera_all20 composition_all20 plot_all20 landscape_all20 diversity_all60 spatial_relationship_all20; do
  python tools/paired_quality_units.py --fidelity results/hunyuan_i2v_primary_fidelity_180.json \
    "$units/${dim}_last.json" "$units/${dim}_reference.json"
done
```

### Matched Hunyuan I2V camera motion

The official camera-motion evaluator scored all 20 assigned videos for LFG,
LAST and the unmarked reference from the LAST runs. The means were 0.40,
0.25 and 0.35 respectively. LFG and LAST received identical scores on 17
videos. On the remaining three, LFG scored one and LAST scored zero.
Recount the [LFG scoring units](../results/hunyuan_i2v_lfg_camera_units.json)
against the primary marked-video fingerprints with
`python tools/quality_units_table.py results/hunyuan_i2v_lfg_camera_units.json --primary results/hunyuan_i2v_primary20.json`.

To verify dimensions whose scored videos come from separate primary batches,
pass each disjoint report once. This example checks the fingerprints of all
40 LAST MP4s and recomputes Camera Motion (0.25) and Composition (0.55).

```bash
python tools/quality_units_table.py \
  results/hunyuan_i2v_quality_units/{camera,composition}_all20_last.json \
  --primary results/hunyuan_i2v_primary20.json \
  --primary results/hunyuan_i2v_primary_056_094.json
```
This is one of the 18 dimensions in the overall V-score.

### Matched Hunyuan T2V camera motion

The official Camera Motion evaluator judged the requested motion present on
4/20 LAST videos and 4/20 VideoMark videos. Of the 20 matched manifest cases,
both methods passed on paper-013, LAST alone passed on three, VideoMark alone
passed on three, and both scored zero on thirteen. The reference from the LAST
generation branch passed on 3/20. This comparison uses each method's own MP4
and the same 20 prompt/seed assignments. It measures a single dimension of
video quality.

Verify the video fingerprints and recount the three means on CPU from the
repository root:

```bash
python tools/quality_units_table.py results/camera_motion/hunyuan_t2v_last_camera_units.json --primary results/hunyuan_t2v_last_first74.json
python tools/quality_units_table.py results/hunyuan_t2v_videomark_camera_units.json --primary results/hunyuan_t2v_videomark_first40.json
python tools/quality_units_table.py results/camera_motion/hunyuan_t2v_reference_camera_units.json --fidelity results/hunyuan_t2v_last_fidelity74.json
```
