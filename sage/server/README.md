# MCP Server: Scene Generation Backend

This repository contains the server-side implementation for the MCP Scene Generation pipeline.

## 1. Preparation & Setup

### 1.0 Background Layout Data Preparations
SAGE retrieves door textures from the objathor dataset. Please follow the following instructions (Copied from Holodeck: https://github.com/allenai/Holodeck/blob/main/README.md) You might need to install the objathor package:

Download the data by running the following commands:
```bash
python -m objathor.dataset.download_holodeck_base_data --version 2023_09_23
python -m objathor.dataset.download_assets --version 2023_09_23
python -m objathor.dataset.download_annotations --version 2023_09_23
python -m objathor.dataset.download_features --version 2023_09_23
```
by default these will save to `~/.objathor-assets/...`.


You might need the doors materials and texture coordinates. Link here: https://drive.google.com/file/d/1frgSjaYj7rp_CDcKOVTuvbCl6St1W6Fo/view?usp=drive_link

### 1.1 Start the TRELLIS Server
Refer to the startup script of trellis. We hosted with docker on remote cluster.
```bash
./start_trellis_server.sh
```
Huggingface token `HF_TOKEN` is needed for ckpt downloading.


### 1.2 Start the Vision-Language Model (VLM)
We utilize **Qwen3-VL** hosted with vllm.

**Download and Serve:**
```bash
# Download model
hf download Qwen/Qwen3-VL-30B-A3B-Instruct --local-dir /tmp/Qwen3-VL-30B-A3B-Instruct

# Serve model
cd /tmp
vllm serve Qwen3-VL-30B-A3B-Instruct \
    --port 8080 \
    --max-model-len 32768 \
    --async-scheduling \
    --media-io-kwargs '{"video": {"num_frames": -1, "fps": -1}}' \
    --mm-processor-cache-gb 0
```

### 1.3 Configure the General LLM
The general-purpose text model uses the hosted **Qwen3.7-Max** API through
Alibaba Cloud Model Studio's OpenAI-compatible endpoint. Local vLLM hosting is
not required.

```bash
export DASHSCOPE_API_KEY="your-api-key"
export LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export LLM_MODEL="qwen3.7-max"
```

These values can alternatively be placed in `../client/key.json` as
`LLM_API_TOKEN`, `LLM_BASE_URL`, and `LLM_MODEL`. For layout JSON generation,
the client disables thinking mode so reasoning text does not interfere with
the response parser.

### 1.4 Configuration
Populate `../client/key.json` with the VLM, Qwen3.7-Max, TRELLIS, and optional
Flux API keys and URLs. Environment variables take precedence over this file.

## 2. Generation

For detailed usage instructions on triggering generations, please refer to the **`../client`** directory documentation.

## 3. Augmentation

### 3.1 General Pose Augmentation
To perform pose augmentation for small, on-top objects within a scene, use the following script:
```bash
./augment/scripts/general_pose_augmentation.sh
```

### 3.2 General Object Category-Level Augmentation
To perform category-level augmentation for objects within a scene, use the following script:
```bash
./augment/scripts/general_cat_augmentation.sh
```

## 4. Robot Data Generation

### 4.1 Prerequisites
Ensure **IsaacLab** and **M2T2** are installed. Refer to their respective installation guides at `../IsaacLab` and `../M2T2`.

### 4.2 Static Franka Arm Tasks
For object category-level augmentation applied to robot data generation:
```bash
./augment/scripts/robot_data_generation_franka_arm.sh
```

### 4.3 Mobile Franka Tasks
This pipeline supports scene layout-level augmentation for robot data generation. Currently, it supports automatic data generation for one round of **navigation + pick-and-place**.

**Option A: Pose Augmentation Only (Task-Related Objects)**
```bash
./augment/scripts/robot_data_generation_mobile_franka.sh
```

**Option B: Scene Layout-Level Augmentation**
1.  **Generate Layout Augmentation:** Refer to the `../client/` README for layout generation instructions.
2.  **Generate Data with Pose Augmentation:**
```bash
./augment/scripts/robot_data_generation_mobile_franka_scene_aug.sh
```

## 5. Policy Training

For policy training instructions, please refer to the `../robomimic` documentation and use the generated HDF5 data.
