# AnyPlace reproduction status

Captured on 2026-07-23 against upstream revision
`3049f78ad226ba0d9e54c63e2ca7ad7bbcfaa45e`.

## Environment and artifacts

- WSL2 Ubuntu, NVIDIA GeForce RTX 4090 (24 GiB).
- Conda environment: `anyplace`, Python 3.8.20.
- PyTorch 1.13.1+cu117, torchvision 0.14.1+cu117.
- torch-scatter 2.1.1+pt113cu117 and torch-cluster
  1.6.1+pt113cu117; both CUDA kernels were executed successfully.
- Evaluation data: 219 scenes (10 hanging, 99 inserting, 100 stacking,
  10 vial-inserting).
- Checkpoints: hanging, peg insertion, stacking, vial insertion, and multitask.

The upstream setup metadata mixes evaluation requirements with training,
Jupyter, and documentation extras. The evaluation environment intentionally
uses cffi 1.15.1 instead of the unbuildable `cffi<=1.12.3`, and networkx 2.8.8
instead of urdfpy's Python-incompatible `networkx==2.2` pin. These changes do not
alter the AnyPlace model or inference algorithm.

The published KNN_CUDA 0.2 wheel URL returns HTTP 404. AnyPlace imports its KNN
class unconditionally but the released inference path uses `torch_cluster` FPS.
`baselines/compat/knn_cuda` supplies the missing API; no smoke run instantiated
the fallback KNN class.

## Verified low-level pose inference

All successful official-setting runs used the released multitask checkpoint,
seed 0, 50 refinement rounds, and the task config's candidate count.

| Task / mode | Status | Raw output |
| --- | --- | --- |
| Stacking, 1 scene | Passed | 100 finite 4x4 transforms |
| Inserting, 1 scene | Passed | 100 finite 4x4 transforms |
| Vial inserting, 1 scene / 10 Molmo holes | Passed | 200 finite 4x4 transforms |
| Hanging, released config | Blocked | Missing released Molmo point file |

Raw files and run metadata are under
`/mnt/f/outputs/HAP/baselines/anyplace/smoke-*-official`.

## Released hanging-data defect

The hanging config enables Molmo cropping. For scene
`rackcup_0_on_scaledrack_0`, the evaluator requests:

```text
obj_cad_files/eval/scaledrack/scaledrack_0_place_info/
scaledrack_0_points_3d.npy
```

No `scaledrack_*_points_3d.npy` files exist in the released evaluation,
checkpoint, object-CAD, or training archives. The unmodified released path is
therefore recorded as a native artifact failure. No altered fallback result is
reported.

## Paper metrics and target values

The local paper `docs/2502.04531v2.pdf` defines three official metrics:

- **Success rate:** the robot places the object at the correct location and the
  object remains stable after release; successful trials are divided by all
  trials.
- **Coverage:** the number of distinct predicted placement locations divided by
  the total number of possible locations for multimodal tasks.
- **Precision:** translation distance and rotation-angle errors from a predicted
  pose to the closest viable placement pose. For symmetric insertion objects,
  yaw is excluded. The paper reports the error distributions.

Table 1 reports the following AnyPlace success rates on the synthetic benchmark:

| Training | Object stacking | Peg insertion | Cup hang | Vial insertion |
| --- | ---: | ---: | ---: | ---: |
| Single-task | 80.16% | 30.95% | 94.80% | 92.74% |
| Multi-task | 78.28% | 24.99% | 94.12% | 75.25% |

These are the reproduction targets.

## Official-only reproduction rule

Do not add HAP collision search, clearance, drop-and-settle, candidate reranking,
or a new threshold to AnyPlace. Do not modify files under
`baselines/upstreams/anyplace`. Run the released pipeline in its documented
order:

1. `anyplace/eval/evaluate_official.py` generates placement transforms.
2. `isaac_lab_pick_place/data/preprocess_data.py` extracts meshes and adds the
   released physics properties.
3. `grasp_detection/main.py` runs AnyGrasp.
4. `isaac_lab_pick_place/main.py` executes the released Isaac Lab + CuRobo
   pick-and-place pipeline, normally with 100 parallel environments.
5. Use the released post-processing for success, coverage, and precision.

The in-tree `run_anyplace_official.py` wrapper only stages an immutable copy and
invokes the official low-level evaluator; it does not change upstream model
code. The final paper comparison still requires the official execution and
post-processing stages above.

## Remaining gate for native paper metrics

The released low-level script only generates relative placement transforms. It
does not calculate the paper's physical task success rate. Native success-rate
reproduction requires the separate Isaac Lab + CuRobo + AnyGrasp pick-and-place
pipeline. None of those three dependencies is currently installed in WSL, so no
physical success value should be claimed from the pose-generation smoke tests.
Low-level pose generation alone does not reproduce the paper metrics and must
not be reported as the final AnyPlace result.
