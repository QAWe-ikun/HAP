# HAP: SAGE Agent + HAP Placement

This repository combines SAGE scene generation with HAP placement and
simulator-native release. It is a single workspace with one default execution
path:

1. SAGE plans the room, selects or generates assets, and proposes object
   orientation and dimensions.
2. HAP predicts a dense semantic placement field and selects the highest-score
   geometrically admissible release anchor.
3. HAP-Sim releases the object directly in the downstream Isaac Sim runtime and
   returns the settled, simulator-ready pose to SAGE.

The integrated path does not load SceneReVis 7B and does not use SAGE DFS for
floor or on-object placement. DFS remains available only as an explicit
baseline through `SAGE_OBJECT_PLACEMENT_BACKEND=dfs`.

## Repository Layout

```text
HAP/
|-- hap/       learned placement, geometry release search, physics worker
|-- sage/      agent, asset generation, scene assembly, Isaac MCP extension
`-- scripts/   unified WSL and Windows launchers
```

Pretrained models and training checkpoints live outside the source tree at
`F:\models\HAP` (`/mnt/f/models/HAP` in WSL). No model-directory junctions are
required.

## Start HAP-Sim on Windows

Open PowerShell and keep the process running:

```powershell
Set-Location E:\project\HAP
.\scripts\start_hap_sim_windows.ps1 -Headless
```

The launcher starts one persistent Isaac Sim process named HAP-Sim. It serves
both SAGE MCP scene operations and HAP drop-and-settle requests on port `18080`.

## Run SAGE + HAP in WSL

```bash
cd /mnt/e/project/HAP
source /home/llm/miniforge3/etc/profile.d/conda.sh
conda activate simgen
source scripts/setup_wsl.sh
cd sage
```

Verify that no model path falls back to a remote Hugging Face id:

```bash
cd /mnt/e/project/HAP
python scripts/verify_model_paths.py
```

Generate one room with:

```bash
cd /mnt/e/project/HAP
bash sage/client/scripts/generate_from_room_desc.sh "A small modern bedroom."
```

The environment defaults to:

```text
SAGE_OBJECT_PLACEMENT_BACKEND=hap
HAP_PROJECT_ROOT=/mnt/e/project/HAP/hap
HAP_MODEL_ROOT=/mnt/f/models/HAP
HAP_CHECKPOINT_ROOT=/mnt/f/models/HAP/checkpoints
HAP_PHYSICS_BACKEND=hap_sim
ISAAC_MCP_PORT=18080
```

SAGE audit artifacts are written beneath
`sage/server/results/<layout_id>/hap/`. Per-object HAP manifests and physics
results are kept in each request's `.result_work/` directory.

## Tests

HAP tests use the `scenerevis` environment:

```bash
cd /mnt/e/project/HAP/hap
conda activate scenerevis
python -m pytest tests/test_hap_place.py tests/test_hap_tool.py tests/test_physics_backend.py -q
```

SAGE integration tests use the `simgen` environment:

```bash
cd /mnt/e/project/HAP/sage
conda activate simgen
PYTHONPATH=server python -m pytest server/tests/test_hap_placement.py -q
```

## Upstream Projects

- HAP code originated from the SceneReVis research repository and retains
  historical training and baseline utilities under `hap/`.
- SAGE code originated from NVIDIA SAGE and retains its original license under
  `sage/LICENSE`.

The original repositories at `E:\project\SceneReVis` and `E:\project\SAGE`
are not modified by this integration.
