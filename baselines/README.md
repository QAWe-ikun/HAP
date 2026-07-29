# HAP Baseline Reproduction

This directory keeps every comparison under one reproducible interface without
vendoring third-party repositories into the HAP Git history.

## Baseline tiers

| Tier | Method | Role in the HAP paper | Implementation |
| --- | --- | --- | --- |
| Primary | PlaceIt3D | Closest dense language-guided 3D placement baseline | Official code |
| Primary | RoboPoint | Image-space language-conditioned free-space/keypoint baseline | Official code |
| Primary | AnyPlace | Geometry-focused local 6-DoF placement baseline | Official code |
| Primary | LayoutVLM | VLM initialization plus test-time differentiable optimization | Official code; adapted single-object protocol |
| Primary | MetaSpatial | RL-trained direct 3D layout prediction baseline | Official code |
| System | SAGE | Agentic, physics-validated scene and robot-task generation | Pinned official code |
| System | SceneSmith | Agentic, simulation-ready full-scene construction baseline | Official code |
| System | Holodeck | LLM-planned simulation-ready full-scene generation | Pinned official code |
| System | SceneReVis / Qwen | Iterative VLM tool-call baseline already present in `hap/` | In-tree implementation |
| Candidate | OptiScene | SFT plus two-stage DPO full-scene/editing baseline | Awaiting a verified public repository/checkpoint |

The primary object-placement comparison should not use SAGE, SceneSmith, or OptiScene
as pixel-level baselines. They are evaluated at the final pose or complete-scene
level. PlaceIt3D and RoboPoint may additionally be evaluated in their native
dense/keypoint spaces.

The repository also contains a modified `sage/` tree in which HAP replaces the
native floor/on-object placement backend. Report this only as `SAGE+HAP` in the
ours/hybrid section. Native `SAGE` results must come from the pinned official
tree under `baselines/upstreams/sage` without the HAP placement modification.

## Directory layout

```text
baselines/
  manifest.json             official source and reproduction status
  UPSTREAM_LOCK.json        exact revisions used by this checkout
  storage.paths.json        F-drive model/data/output roots
  ARTIFACTS.md              checkpoint/data requirements and official links
  common/
    hap_baseline_input.schema.json
    hap_baseline_output.schema.json
  adapters/                 HAP-to-upstream conversion code
  scripts/
    fetch_upstreams.ps1     clone official repositories locally
    status_upstreams.ps1    report repository revisions
    preflight.ps1           check source pins and F-drive artifacts
  upstreams/                ignored local clones
  data/                     ignored datasets
  checkpoints/              ignored model weights
```

## Common evaluation tracks

### A. Removed-object placement

All non-target objects remain fixed. Every method receives the same target
asset, instruction, camera calibration, and scene geometry to the extent its
native interface supports them. Reproduce and report each baseline with its
official evaluator and metrics before any HAP comparison. Do not add HAP's
release search, pose correction, or drop-and-settle to an upstream baseline.

Report only the metrics defined by the upstream benchmark. Runtime and resource
logs may be retained for debugging, but they are not benchmark metrics and must
not appear in the comparison table.

Methods that require adaptation must be named explicitly, for example
`LayoutVLM-adapted`; adapted results must not be presented as native upstream
benchmark results.

### B. Zero-to-complete construction

All systems receive the same room boundary, asset inventory, object dimensions,
and structured semantic constraints. HAP places objects sequentially in support
topological order. Full-scene methods may use their native generation loop.

Use the selected full-scene benchmark's released evaluator and metric names.
Do not introduce a new aggregate score or a locally chosen pass threshold.
Open-loop and closed-loop systems must still be identified separately as
protocol variants, not merged into one result.

### C. Native benchmark reproduction

Run each official evaluation unchanged before adapting it to HAP. This separates
installation or checkpoint failures from adapter failures and prevents claims
based only on a method-level reimplementation.

## Setup order

1. Run `powershell -ExecutionPolicy Bypass -File baselines/scripts/fetch_upstreams.ps1`.
2. Run `powershell -ExecutionPolicy Bypass -File baselines/scripts/status_upstreams.ps1`.
3. Follow the per-method notes in `baselines/adapters/README.md`.
4. Run `powershell -ExecutionPolicy Bypass -File baselines/scripts/setup_storage.ps1`
   once to create the F-drive storage roots and local junctions.
5. Dot-source `baselines/scripts/activate_storage.ps1` before model commands.
6. Download datasets and checkpoints through the junctions or directly into the
   configured F-drive roots.
7. Run `powershell -ExecutionPolicy Bypass -File baselines/scripts/preflight.ps1`
   to see which methods are ready for native evaluation.

Do not place API keys in JSON fixtures or repository files. Holodeck uses the
`OPENAI_API_KEY` environment variable and its released code selects
`gpt-4o-2024-05-13`. SAGE uses configurable
model endpoints and key files, SceneSmith currently requires an OpenAI API key
for its default agent configuration, and LayoutVLM's official entry point also
expects an OpenAI API key.

## License boundary

The ignored `upstreams/` trees retain their original licenses and are not part of
the HAP source distribution. SAGE, RoboPoint, and MetaSpatial are Apache-2.0;
AnyPlace and SceneSmith are MIT. PlaceIt3D uses a restrictive Niantic research license.
The LayoutVLM checkout contains no license file, so do not copy or redistribute
its source through the HAP repository without obtaining permission.

## Storage policy

Third-party source code remains under `E:\project\HAP\baselines\upstreams`, but
all weights, model caches, datasets, and generated outputs live on F:. The
tracked paths are defined in `storage.paths.json`; local junctions make upstream
adapters see the conventional `baselines/checkpoints`, `baselines/data`, and
`baselines/outputs` paths without duplicating files on E:.

`activate_storage.ps1` sets `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TORCH_HOME`, and
the HAP baseline root variables for the current PowerShell process. Run it with
dot sourcing so the environment changes persist:

```powershell
. .\baselines\scripts\activate_storage.ps1
```

For WSL, source the Bash equivalent. It converts the Windows paths in
`storage.paths.json` to their `/mnt/<drive>/...` forms:

```bash
source baselines/scripts/activate_storage.sh
bash baselines/scripts/preflight.sh
```

Use a separate Conda environment for each upstream method. In particular,
RoboPoint uses Python 3.10; do not install its pinned PyTorch stack into a
Python 3.13 base environment.

The complete native Holodeck setup and scene-generation command is recorded in
`baselines/HOLODECK_REPRO.md`.

### RoboPoint on a single RTX 4090

The full 13B checkpoint does not leave enough memory for native FP16 inference
on a 24 GB card. After completing the official interactive smoke test, run the
batch evaluator through the non-invasive quantized wrapper:

```bash
python baselines/adapters/robopoint_quantized_eval.py \
  --model-path /mnt/f/models/HAP/baselines/robopoint/robopoint-v1-vicuna-v1.5-13b \
  --image-folder /mnt/f/3D_Datasets/HAP_baselines/robopoint/where2place/images \
  --question-file /mnt/f/3D_Datasets/HAP_baselines/robopoint/where2place/point_questions.jsonl \
  --answer-file /mnt/f/outputs/HAP/baselines/robopoint/where2place-8bit.jsonl \
  --load-8bit \
  --temperature 0
```

Add `--limit 1` for a one-question batch smoke test. The wrapper leaves the
official evaluator untouched, preserves its raw JSONL, and writes a `.run.json`
sidecar labeling the result `RoboPoint-8bit`. Quantized results must be reported
separately from the native FP16 baseline.

### HAP semantic heatmap on Where2Place

Where2Place has no target-object crop, depth, camera calibration, or 3D scene
geometry. Consequently, the adapter below evaluates only HAP's learned semantic
heatmap and must be reported as `HAP-semantic-only-zero-shot`, not as the full
HAP system. It uses zero object tokens, keeps the original semantic instruction,
and evaluates top heatmap-cell centres against the official masks.

```bash
python baselines/adapters/eval_hap_where2place.py \
  --checkpoint /path/to/hap/checkpoints/best_peak.pth \
  --data-dir /mnt/f/3D_Datasets/HAP_baselines/robopoint/where2place \
  --output-dir /mnt/f/outputs/HAP/baselines/hap/where2place
```

Use `--limit 1` for a smoke test and `--save-heatmaps` when qualitative figures
are needed. The adapter writes an answer JSONL in the official format. Calculate
and report only the `Accuracy` printed by RoboPoint's released
`robopoint/eval/summarize_vqa.py`; do not add heatmap-specific metrics.

### AnyPlace low-level pose reproduction

The released AnyPlace evaluator uses Python 3.8, PyTorch 1.13.1+cu117,
`torch-scatter`, and `torch-cluster`. Its documented KNN_CUDA 0.2 wheel is no
longer available at the published URL. The compatibility module under
`baselines/compat/knn_cuda` preserves that import and implements its interface
with `torch.cdist`; the released inference path itself uses `torch_cluster` FPS
and does not instantiate KNN_CUDA.

The adapter stages copies of evaluation scenes under the output directory, so
the downloaded dataset remains immutable, then calls the official evaluator and
preserves every raw `*_relative_pose_prediction.npy` file:

```bash
conda activate anyplace
cd /mnt/e/project/HAP

python baselines/adapters/run_anyplace_official.py \
  --task stacking \
  --eval-root /mnt/f/3D_Datasets/HAP_baselines/anyplace/extracted/anyplace_eval \
  --object-root /mnt/f/3D_Datasets/HAP_baselines/anyplace/extracted/obj_cad_files/eval \
  --checkpoint /mnt/f/models/HAP/baselines/anyplace/anyplace_ckpts/anyplace_multitask/model.pth \
  --output-dir /mnt/f/outputs/HAP/baselines/anyplace/stacking-official
```

Valid tasks are `stacking`, `inserting`, `vial_inserting`, and `hanging`. Add
`--limit 1` only to verify execution on an official-parameter scene. The runner
does not expose model-parameter overrides.

The released hanging configuration requests Molmo point files named
`scaledrack_*_points_3d.npy`, but these files are absent from the official eval,
checkpoint, object-CAD, and training archives. Preserve the native failure as a
release-artifact failure; do not report an altered fallback result.

Pose generation alone is not the paper's physical success metric. Native task
success additionally requires the separately installed Isaac Lab, CuRobo, and
AnyGrasp execution pipeline described by the upstream repository.
