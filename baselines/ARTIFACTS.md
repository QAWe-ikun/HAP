# Baseline model and data artifacts

All paths below are on F:. Source repositories remain under
`E:\project\HAP\baselines\upstreams`.

| Method | Models/checkpoints | Data | Reproduction note |
| --- | --- | --- | --- |
| PlaceIt3D | `F:\models\HAP\baselines\placeit3d` | `F:\3D_Datasets\HAP_baselines\placeit3d` | Requires the official PlaceWizard and SPFormer checkpoints, PlaceIt3D H5 files, superpoints, PointBERT embeddings, and licensed ScanNet scans. Official evaluation also uses the published Docker image. |
| RoboPoint | `F:\models\HAP\baselines\robopoint` | `F:\3D_Datasets\HAP_baselines\robopoint` | Use the full `wentao-yuan/robopoint-v1-vicuna-v1.5-13b` checkpoint for the main paper result and `wentao-yuan/where2place` for native evaluation. Quantized inference must be reported separately. |
| AnyPlace | `F:\models\HAP\baselines\anyplace` | `F:\3D_Datasets\HAP_baselines\anyplace` | The official `yuchiallanzhao/anyplace` Hugging Face dataset repository contains checkpoints and evaluation assets. Molmo, SAM-2, and IsaacLab are separate dependencies. |
| LayoutVLM | `F:\models\HAP\baselines\layoutvlm` | `F:\3D_Datasets\HAP_baselines\layoutvlm` | The official path is API-driven and has no released model checkpoint in the checkout. It requires an OpenAI API key, Blender Python, and the Rotated-IoU CUDA extension. |
| MetaSpatial | `F:\models\HAP\baselines\metaspatial` | `F:\3D_Datasets\HAP_baselines\metaspatial` | Official training data: `zhenyupan/3d_layout_reasoning`. Reproduction additionally depends on Qwen2.5-VL, EasyR1/VERL, Blender, MinkowskiEngine, DGL, OpenShape, and an OpenAI API key for parts of data curation. |
| SAGE | `F:\models\HAP\baselines\sage` | `F:\3D_Datasets\HAP_baselines\sage` | Native generation uses Isaac Sim 4.2, Objathor, TRELLIS, MatFuse, Qwen3-VL-32B-Thinking, Qwen3-VL-30B-A3B-Instruct, and gpt-oss-120b endpoints. The full official model stack is not a single-RTX-4090 workload. SAGE-10K is 870 GB, so start with a scene subset rather than the complete dataset. |
| SceneSmith | `F:\models\HAP\baselines\scenesmith` | `F:\3D_Datasets\HAP_baselines\scenesmith` | Existing `F:\models\sam3\sam3.pt` can be reused. Paper configuration additionally needs gated SAM-3D Objects checkpoints, ArtVIP, materials, and about 45 GB aggregate GPU memory. HSSD retrieval is an alternative but its model library is about 72 GB. |
| Holodeck | `F:\models\HAP\baselines\holodeck` | `F:\3D_Datasets\HAP_baselines\holodeck\objathor` | Native generation uses Objathor version `2023_09_23`, OpenCLIP ViT-L/14, all-mpnet-base-v2, and the released AI2-THOR commit. The pinned code selects `gpt-4o-2024-05-13`, while the paper reports `gpt-4-1106-preview`; keep these protocols distinct. The four Objathor downloads total about 22.0 GiB (21.58 GiB assets, 370 MiB features, 73 MiB base data, 9 MiB annotations). |

## Official artifact locations

- PlaceIt3D: use the Google Drive links recorded in
  `baselines/upstreams/placeit3d/README.md`; ScanNet access is governed by its
  own license.
- RoboPoint model: `https://huggingface.co/wentao-yuan/robopoint-v1-vicuna-v1.5-13b`
- RoboPoint benchmark: `https://huggingface.co/datasets/wentao-yuan/where2place`
- AnyPlace bundle: `https://huggingface.co/datasets/yuchiallanzhao/anyplace`
- MetaSpatial data: `https://huggingface.co/datasets/zhenyupan/3d_layout_reasoning`
- SAGE official code: `https://github.com/NVlabs/sage`
- SAGE-10K: `https://huggingface.co/datasets/nvidia/SAGE-10k`
- SceneSmith SAM3D: `https://huggingface.co/facebook/sam-3d-objects`
- SceneSmith SAM3: `https://huggingface.co/facebook/sam3`
- SceneSmith HSSD alternative: `https://huggingface.co/datasets/hssd/hssd-models`
- Holodeck code and data instructions: `https://github.com/allenai/Holodeck`

Do not download RoboPoint's 1.4M training mixture for inference-only experiments.
Do not download all 870 GB of SAGE-10K for the initial reproduction. Select and
record a deterministic subset of scene archives first.
Do not report the modified in-tree `sage/` implementation as native SAGE; label
it `SAGE+HAP` and use the pinned official tree for the baseline.
Do not treat a SceneSmith Hunyuan3D smoke test as reproduction of the paper's
SAM3D configuration.
