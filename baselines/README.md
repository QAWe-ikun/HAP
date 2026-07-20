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
native interface supports them. The final candidate pose is evaluated through
the same HAP bitset release test and Isaac Sim drop-and-settle protocol.

Report valid-region hit, relation satisfaction, valid rotation, initial
collision-free rate, support validity, stability, penetration, tilt, horizontal
drift, SimReady, latency, and API cost.

Methods that require adaptation must be named explicitly, for example
`LayoutVLM-adapted`; adapted results must not be presented as native upstream
benchmark results.

### B. Zero-to-complete construction

All systems receive the same room boundary, asset inventory, object dimensions,
and structured semantic constraints. HAP places objects sequentially in support
topological order. Full-scene methods may use their native generation loop.

Report object completion versus step, final scene completion, collision rate,
support-DAG validity, semantic relation satisfaction, stability, runtime, and
API cost. Open-loop and closed-loop systems must be identified separately.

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

Do not place API keys in JSON fixtures or repository files. SAGE uses configurable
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
