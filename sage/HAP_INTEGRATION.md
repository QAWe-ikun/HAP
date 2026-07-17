# SAGE + HAP Placement

HAP is the default placement tool for new floor and on-object assets in SAGE.
SAGE remains responsible for scene planning, asset generation, object rotation,
and asset dimensions. HAP predicts translation, performs conservative geometric
release search, and releases the object directly in the downstream simulator.

The integration does not load SceneReVis 7B and does not ask a VLM to emit
rotation, scale, or coordinates.

## Placement Boundary

- Floor objects: HAP
- Objects placed on existing objects: HAP
- Wall-mounted objects: existing SAGE wall placement
- Physics execution: HAP-Sim, the same persistent Isaac process used by SAGE
- Failure behavior: failed HAP placements are omitted and reported; there is no
  silent DFS fallback
- DFS is retained only as an explicit experiment baseline through
  `SAGE_OBJECT_PLACEMENT_BACKEND=dfs`

## 1. Start the HAP-Sim Unified Runtime

HAP-Sim runs SAGE scene operations and HAP release-and-settle in one persistent
Isaac process. Run this in PowerShell and leave it open:

```powershell
Set-Location E:\project\HAP
.\scripts\start_hap_sim_windows.ps1 `
  -IsaacSimPath E:\isaac-sim-standalone-6.0.1-windows-x86_64 `
  -Port 18080 `
  -Headless
```

Do not start `run_isaac_consumer.py` for the default HAP-Sim path.

## 2. Configure WSL

```bash
cd /mnt/e/project/HAP
source /home/llm/miniforge3/etc/profile.d/conda.sh
conda activate simgen
source scripts/setup_wsl.sh
cd sage
```

The script configures:

```bash
SAGE_OBJECT_PLACEMENT_BACKEND=hap
HAP_PROJECT_ROOT=/mnt/e/project/HAP/hap
HAP_MODEL_ROOT=/mnt/f/models/HAP
HAP_PYTHON=$HOME/miniforge3/envs/scenerevis/bin/python
HAP_CHECKPOINT=$HAP_MODEL_ROOT/checkpoints/heatmap_dinov2_twoway_hd256/best_peak.pth
HAP_PHYSICS_BACKEND=hap_sim
```

Then run the normal SAGE generation command. `place_objects` routes floor and
on-object placement through HAP automatically.

## Outputs

Each SAGE tool call writes its audit artifacts below:

```text
<RESULTS_DIR>/<layout_id>/hap/<request_uuid>/request.json
<RESULTS_DIR>/<layout_id>/hap/<request_uuid>/result.json
```

Per-object HAP geometry, release manifests, physics results, and optional USD
debug files are stored beside the result under `.result_work/`:

```text
<RESULTS_DIR>/<layout_id>/hap/<request_uuid>/.result_work/<object_id>/physics_result.json
```

The returned `pose_sage` is expressed in SAGE's Z-up metric coordinate frame.
Only `release_ready` or `simulator_ready` objects are written into the layout.

## Geometry-Only Debug Mode

To validate HAP without waiting for Isaac Sim:

```bash
export HAP_PHYSICS_BACKEND=none
```

This returns `release_ready` poses after learned placement and geometric release
testing. It does not claim that the result is simulator-ready.

## Legacy Queue Backend

`HAP_PHYSICS_BACKEND=isaac_queue` remains available for standalone HAP batch
evaluation, but it is not used by the integrated SAGE + HAP-Sim runtime.
