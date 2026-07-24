# 热力图放置模型训练指南

本目录包含 SceneReVis 热力图放置模型的完整数据准备、训练和可视化流程。

## 架构概述

当前训练与默认 checkpoint 使用 **DINOv2 房间编码器 + SigLIP 物体/文本编码器 + two-way decoder**：

- **DINOv2-B/14** (`facebook/dinov2-base`)
  - 房间俯视图（默认 518×518）→ 37×37 空间特征网格（768 维）
- **SigLIP SO400M** (`google/siglip-so400m-patch14-384`)
  - 物体参考图（384×384）→ 27×27 patch token（1152 维）
  - 文本描述 → 最多 64 个 token（1152 维）
- **Prompt 投影**：物体 patch token 与文本 token 拼接并投影到 decoder hidden dim（默认 256）
- **Two-way decoder**：房间 token 与物体/文本 prompt token 进行双向注意力交互（默认 3 层、8 个头）
- **热力图头**：两级转置卷积上采样后输出 256×256 logits，再经 sigmoid 得到放置概率热力图
- **冻结策略**：DINOv2 与 SigLIP 编码器均冻结，只训练投影、two-way decoder、上采样层和热力图头

代码仍保留 `--room_encoder siglip` 作为对照实验选项，但它不是当前默认实验方法。

## 数据准备

本轮重新生成的数据集目标为 **100,000 个最终有效样本**。该数量包含逐步场景补全轨迹的原始样本与无碰撞位移增强样本；失败、碰撞、越界或文本不合格的候选不计入目标数量。所有增强样本必须继承源房间的 train/val/test split，以保持 room-disjoint。

### 1. 生成训练数据

从 3D-FUTURE 场景 JSON 生成训练样本：

```bash
cd script/pretreatment

# 使用默认配置
python generate_data.py --config config.yaml

# 命令行覆盖路径
python generate_data.py \
  --config config.yaml \
  --scene_dir /path/to/scene_jsons \
  --model_dir /path/to/3D-FUTURE-model \
  --output_dir ./output/heatmap_data
```

**配置项** (`config.yaml`):
- `data.scene_dir`: 场景 JSON 目录
- `data.model_dir`: 3D-FUTURE 模型文件目录
- `data.metadata_dir`: 元数据 JSON 目录 (默认 `model_dir/../metadata`)
- `data.output_dir`: 输出目录
- `generation.image_size`: 图像分辨率 (默认 1024)
- `generation.heatmap_sigma`: 高斯热力图 sigma (默认 15 像素)
- `generation.adaptive_sigma`: 是否使用物体尺寸自适应 sigma (默认 false)
- `generation.max_object_nums`: 每个场景最多处理物体数 (默认 5)
- `generation.trajectory.*`: 多物体逐步补全轨迹配置
- `generation.text.*`: 文本增强配置
- `generation.vlm.*`: VLM 描述生成配置 (见下方 [VLM 描述生成](#vlm-描述生成))

**输出结构**:
```
output/heatmap_data/
├── train/
│   ├── train.json                 # 训练集元数据
│   └── scene_001/
│       ├── plane_images/          # 房间俯视图 (剔除目标物体)
│       │   └── obj_xxx.png
│       ├── object_images/         # 物体参考图 (居中)
│       │   └── obj_xxx_object.png
│       ├── masks/                 # GT 热力图
│       │   └── obj_xxx_mask.png
│       ├── after_images/           # 当前目标加入后的下一状态
│       │   └── obj_xxx_after.png
│       └── original_images/        # 最终完整场景，仅用于审计/可视化
├── val/
│   ├── val.json
│   └── ...
└── test/
    ├── test.json
    └── ...
```

**JSON 元数据格式**:
```json
[
  {
    "sample_id": "obj_xxx",
    "scene_dir": "train/scene_001",
    "plane_image_path": "plane_images/obj_xxx.png",
    "object_image_path": "object_images/obj_xxx_object.png",
    "mask_path": "masks/obj_xxx_mask.png",
    "object_desc": "a wooden chair with armrests",
    "split": "train",
    "scene_name": "scene_001",
    "text_source": "text_processor",
    "after_image_path": "after_images/obj_xxx_after.png",
    "original_image_path": "original_images/obj_xxx_original.png",
    "trajectory": {
      "trajectory_id": "scene_001_trajectory_000",
      "step_index": 0,
      "total_steps": 5,
      "order": "footprint_desc"
    },
    "removed_object": {
      "jid": "abc123",
      "model_id": "abc123",
      "desc": "椅子",
      "pos": [1.5, 0.0, 3.2],
      "rot": [0, 0.707, 0, 0.707],
      "size": [0.5, 0.8, 0.9]
    }
  }
]
```

**字段说明**:
| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `sample_id` | str | 是 | 样本唯一标识 (`obj_{jid}`) |
| `scene_dir` | str | 是 | 场景相对路径 (`{split}/{scene_name}`) |
| `plane_image_path` | str | 是 | 当前步骤放置目标前的房间俯视图 |
| `after_image_path` | str | 是 | 只加入当前目标后的下一状态俯视图 |
| `object_image_path` | str | 是 | 物体参考图 (居中渲染) |
| `mask_path` | str | 是 | GT 高斯热力图 (灰度) |
| `object_desc` | str | 是 | 物体描述 (TextProcessor 或 VLM 生成) |
| `split` | str | 是 | 数据集划分 (train/val/test) |
| `scene_name` | str | 否 | 场景名称 |
| `text_source` | str | 是 | 描述来源: `"text_processor"` 或 `"vlm_api"` |
| `original_image_path` | str | 否 | 最终完整场景俯视图，用于审计和可视化 |
| `trajectory` | dict | 是 | 轨迹 ID、步骤序号、总步骤数和对象顺序 |
| `removed_object` | dict | 否 | 被移除物体的 3D 元数据 (见下) |

**removed_object 字段**:
| 字段 | 说明 |
|------|------|
| `jid` | 物体实例 ID |
| `model_id` | 3D-FUTURE 模型 ID |
| `desc` | 原始简短描述 |
| `pos` | 世界坐标位置 `[x, y, z]` |
| `rot` | 四元数旋转 `[x, y, z, w]` |
| `size` | 包围盒尺寸 `[w, h, d]` |

### 2. 数据组件

- **SceneBuilder**: 加载场景 JSON + 3D-FUTURE `.glb` 模型
- **OrthoRenderer**: 正交投影渲染 (与 SceneReVis Blender 相机对齐)
  - 房间俯视图: `ortho_scale = span * 1.2`
  - 物体参考图: 居中于原点，使用相同 ortho_scale
- **HeatmapGenerator**: 生成高斯 GT 热力图
  - mask 网格约定: `heatmap[row=Z, col=X]`，其中 `row=0 → z_min`
  - 与 `utils/placement_mask.py` 直接对齐，无需翻转
- **TextProcessor**: 从多个元数据源加载丰富的物体描述
  - `model_info_3dfuture_assets.json`: summary
  - `model_info_3dfuture_assets_prompts.json`: 多变体描述
  - `model_info_3dfuture_assets_simple_descs.json`: 简单分类
- **VLMClient**: 使用 OpenAI-compatible 千问多模态 API 生成摆放位置描述
- **SampleSaver**: 保存图片和元数据 JSON

### 3. 测试数据生成

```bash
# 检查生成的数据
python -c "
import json
from pathlib import Path
data_dir = Path('./output/heatmap_data/train')
with open(data_dir / 'train.json') as f:
    samples = json.load(f)
print(f'训练样本数: {len(samples)}')
print(f'示例: {json.dumps(samples[0], indent=2, ensure_ascii=False)}')
"
```

## VLM 描述生成

启用 VLM 后，使用千问多模态 API 对比 3 张图生成英文摆放请求。默认固定到支持图像输入的 `qwen3.7-max-2026-06-08`，并对 train/val/test 全部处理。

### 工作流程

1. 从完整场景选择多个地面物体并同时移除，得到轨迹初态 `S0`。
2. 按物体 XZ footprint 从大到小逐个恢复；每一步保存 `before` 和 `after=before+target`。
3. 将 before、after 和目标参考图送入 API，要求只引用 before 中已经存在的参照物。
4. API 返回必须以 `Please place ...` 开始且不超过 80 个词，否则自动重试；最终失败时保留 TextProcessor 描述。
5. 描述缓存在 `vlm_desc_cache.json`，中断后重新执行不会重复调用已完成样本。

### 启用配置

```yaml
generation:
  vlm:
    enabled: true
    backend: "api"
    api_model: "qwen3.7-max-2026-06-08"
    api_key_env: "DASHSCOPE_API_KEY"
    env_file: "/mnt/e/project/HAP/sage/.env"
    api_workers: 8
    api_image_size: 768
    max_tokens: 128
    temperature: 0.2
    cache_enabled: true
```

正式全量运行前先执行单样本 API smoke test：

```bash
python generate_data.py --config config.yaml --phase 2 \
  --vlm-splits val --vlm-limit 1 --vlm-batch-size 1
```

### 向后兼容

- `vlm.enabled: false`: 只使用 TextProcessor 描述
- 旧 JSON + 新代码: 新字段不存在时自动跳过 (`if key in sample`)
- 新 JSON + 旧代码: 多余字段被忽略
- **模型代码 (`placement_heatmap.py`) 零改动**: SigLIP text encoder 不关心文本来源

## 训练

### 使用训练脚本

```bash
cd script/pretreatment

# 基础训练
python train_heatmap.py \
  --data_dir /path/to/heatmap_data \
  --output_dir "$HAP_CHECKPOINT_ROOT/heatmap" \
  --room_encoder dinov2 \
  --epochs 100 \
  --batch_size 4 \
  --lr 1e-4

# 快速测试学习率 (1 epoch 内 cosine 衰减)
python train_heatmap.py \
  --data_dir /path/to/heatmap_data \
  --output_dir "$HAP_CHECKPOINT_ROOT/test_lr_1e-4" \
  --lr 1e-4 \
  --test_lr

# 恢复训练
python train_heatmap.py \
  --data_dir /path/to/heatmap_data \
  --output_dir "$HAP_CHECKPOINT_ROOT/heatmap" \
  --epochs 100 \
  --lr 1e-4 \
  --resume "$HAP_CHECKPOINT_ROOT/heatmap/latest.pth"

```

**训练参数**:
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | (必填) | 数据目录 |
| `--output_dir` | `$HAP_CHECKPOINT_ROOT/heatmap` | 检查点输出目录 |
| `--epochs` | 100 | 训练轮数 |
| `--batch_size` | 4 | 批量大小 |
| `--lr` | 1e-4 | 初始学习率 |
| `--weight_decay` | 1e-4 | 权重衰减 |
| `--image_size` | 384 | 图像分辨率 (匹配 SigLIP 输入) |
| `--num_workers` | 4 | 数据加载线程数 |
| `--resume` | None | 恢复训练的检查点路径 |
| `--test_lr` | false | LR 测试模式: 1 epoch 内 cosine 衰减 |

**学习率调度**: CosineAnnealingLR (`eta_min=1e-6`)
- 正常模式: 按 epoch 衰减
- `--test_lr` 模式: 按 batch 衰减，1 epoch 内完成扫描

**损失函数**: 加权 Binary Cross Entropy
```python
loss = F.binary_cross_entropy(
    pred_heatmap, mask_resized,
    weight=torch.where(
        mask_resized > 0.1,
        torch.tensor(10.0),  # 峰值区域 10 倍权重
        torch.tensor(1.0),
    ),
)
```

**进度条指标**:
```
Epoch 1 [Train]: 39%|...| loss=0.0495, avg=0.0779, peak=25%, hm=[0.00,0.59], lr=1.0e-04
```
- `loss`: 当前 batch 损失
- `avg`: 累计平均损失
- `peak`: 峰值准确率 (预测峰值与 GT 峰值距离 < 32px)
- `hm`: 预测热力图值域 `[min, max]`
- `lr`: 当前学习率

### 使用 PyTorch Dataset

```python
from script.pretreatment.dataset import HeatmapPlacementDataset, collate_fn
from torch.utils.data import DataLoader
from pathlib import Path

dataset = HeatmapPlacementDataset(
    data_dir=Path("./output/heatmap_data"),
    split="train",
    image_size=1024,
    mask_size=256,
    normalize=True,
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=4,
)

for batch in loader:
    room_images = batch["room_image"]       # (B, 3, 1024, 1024)
    object_images = batch["object_image"]   # (B, 3, 1024, 1024)
    masks = batch["mask"]                   # (B, 1, 256, 256)
    descs = batch["object_desc"]            # list of str
    # 可选新字段:
    # batch["scene_name"]                   # list of str
    # batch["text_source"]                  # list of str
    # batch["removed_object"]               # list of dict
```

## 可视化

### 可视化训练结果

```bash
python visualize_results.py \
  --data_dir /path/to/heatmap_data \
  --checkpoint "$HAP_CHECKPOINT_ROOT/heatmap/latest.pth" \
  --num_samples 10 \
  --output_dir visualizations \
  --split val
```

输出 **2×4 布局** 的对比图:

| 位置 | 内容 |
|------|------|
| [1,1] | 原始完整场景 (含所有物体，VLM 未启用时显示 N/A) |
| [1,2] | 房间俯视图 (剔除目标物体后) |
| [1,3] | 物体参考图 |
| [1,4] | GT 热力图 + 峰值标记 |
| [2,1] | 预测热力图 + 峰值标记 |
| [2,2] | GT 摆放位置叠加 (房间 + 热力图 + 圆圈) |
| [2,3] | 预测摆放位置叠加 |
| [2,4] | 预测 vs GT 对比 (蓝/红圆圈 + 黄色连接线) |

标题格式: `[scene_name] (text_source) object_desc`

## 关键设计

### 正交投影对齐

渲染器与 SceneReVis 推理流程保持一致：
- `ortho_scale = span * 1.2`
- `span = max(x_max - x_min, z_max - z_min)`
- 相机位姿: 右=+X, 上=-Z, 后=+Y

### Mask 网格约定

热力图网格直接对应 `placement_mask.py`：
```python
# 世界坐标 → 图像像素坐标
pixel_col = ((world_x - cx) / ortho_scale + 0.5) * image_size
pixel_row = ((world_z - cz) / ortho_scale + 0.5) * image_size

# NumPy 图像索引：第一维是行/Z，第二维是列/X
heatmap[pixel_row, pixel_col]
```

无需在推理时翻转轴。

### DINOv2 + SigLIP 多模态特征

- 房间图像：`dinov2.encode_spatial(room_image)` → 37×37×768 空间特征
- 物体图像：`siglip.encode_patches(object_image)` → 729×1152 patch token，不做全局池化
- 文本描述：`siglip_text.encode(description)` → 最多 64×1152 token，并保留 padding mask
- 融合方式：物体与文本 token 构成 prompt 序列，与房间空间 token 通过 two-way attention 反复交互

## 故障排除

### 内存不足

- 减小 `batch_size`
- 使用梯度累积
- DINOv2 与 SigLIP 编码器默认已经冻结；可进一步减小 batch size 或 decoder hidden dim

### 训练不稳定

- 降低学习率 (从 1e-4 降到 1e-5)
- 使用 `--test_lr` 快速扫描合适的学习率
- 增加 `heatmap_sigma` 使 GT 更平滑

### 热力图值域异常

- `hm=[1.00,1.00]`: 模型输出均匀 → 检查是否误加了 max 归一化
- `hm=[0.00,0.00]`: logit_bias 过负 → 检查学习率是否过大

### 数据加载慢

- 增加 `num_workers`
- 使用 SSD 存储
- 预处理图像到更小分辨率 (如 384×384)

## 文件列表

- `generate_data.py`: 数据生成入口
- `data_generator.py`: 数据生成器主类
- `config.yaml`: 数据生成配置
- `train_heatmap.py`: 训练脚本 (含 `--test_lr` 模式)
- `dataset.py`: PyTorch Dataset 类
- `visualize_results.py`: 训练结果可视化
- `test_forward.py`: 模型前向传播测试
- `components/`:
  - `scene_builder.py`: 场景构建
  - `renderer.py`: 正交投影渲染
  - `heatmap_generator.py`: GT 热力图生成
  - `sample_saver.py`: 样本保存
  - `text_processor.py`: 文本增强
  - `vlm_client.py`: VLM 描述生成 (Qwen3-VL)
- `models.py`: 数据结构定义

## HAP-Place P0 pipeline

The complete release pipeline is implemented by:

- `utils/hap_place.py`: calibrated rays, exact first-hit mesh intersections,
  packed 3D occupancy, target voxelization, and score-ordered release search.
- `run_hap_place.py`: heatmap inference, SceneReVis pose loading, scene
  reconstruction, release search, result JSON, and the Isaac Sim handoff.
- `run_isaac_settle.py`: Isaac Sim 6.x drop-and-settle worker.

Install the exact ray-intersection dependency in the WSL environment:

```bash
pip install rtree
```

SceneReVis results must be keyed by `sample_id` and contain an `add_object`
tool call with `rotation` plus either `scale` or `size`:

```json
{
  "obj_0001_example": {
    "tool_calls": [
      {
        "name": "add_object",
        "arguments": {
          "rotation": [0.0, 0.0, 0.0, 1.0],
          "size": [0.8, 1.1, 0.7]
        }
      }
    ]
  }
}
```

Generate the pose file with the SceneReVis-7B checkpoint. The command resumes
valid records in the existing JSON; `--refresh` explicitly regenerates all
selected samples, while invalid records are retried automatically.

```bash
python script/pretreatment/generate_scenerevis_poses.py \
  --data_dir /mnt/f/scenerevis/output/heatmap_data \
  --split test \
  --scene_json_dir /mnt/d/3D-Dataset/dataset-ssr3dfront/scenes \
  --model "$SCENEREVIS_MODEL" \
  --backend vllm \
  --output_json outputs/scenerevis_pose_results.json \
  --batch_size 8 \
  --max_tokens 768
```

Run release search without starting Isaac Sim:

```bash
python script/pretreatment/run_hap_place.py \
  --data_dir /mnt/f/scenerevis/output/heatmap_data \
  --split val \
  --checkpoint "$HAP_CHECKPOINT_ROOT/heatmap_dinov2_twoway_hd256/best_peak.pth" \
  --scene_json_dir /mnt/d/3D-Dataset/dataset-ssr3dfront/scenes \
  --model_dir /mnt/d/3D-Dataset/3D-FUTURE-model \
  --scenerevis_results outputs/scenerevis_pose_results.json \
  --output_json outputs/hap_place_val.json \
  --num_samples 10 \
  --voxel_resolution 256 \
  --minimum_release_height_voxels 1 \
  --physics_backend none
```

`--minimum_release_height_voxels` adds a fixed empty layer below the target
voxel kernel. Each unique first-hit surface candidate is tested exactly once at
this height. A collision rejects the candidate immediately and advances the
search to the next-highest heatmap response; release height is never traversed.

For a one-sample geometry smoke test, `--allow_metadata_pose` explicitly uses
the removed-object metadata instead of SceneReVis rotation/scale. Results from
this debug mode must not be reported as the full HAP-Place method.

For a one-sample Isaac Sim smoke test, run the integrated backend. This starts
one Isaac process per sample and is intended for debugging rather than dataset
evaluation:

```bash
python script/pretreatment/run_hap_place.py \
  --data_dir /mnt/f/scenerevis/output/heatmap_data \
  --split test \
  --checkpoint "$HAP_CHECKPOINT_ROOT/heatmap_dinov2_twoway_hd256/best_peak.pth" \
  --scene_json_dir /mnt/d/3D-Dataset/dataset-ssr3dfront/scenes \
  --model_dir /mnt/d/3D-Dataset/3D-FUTURE-model \
  --scenerevis_results outputs/scenerevis_pose_results.json \
  --output_json outputs/hap_place_isaac_smoke.json \
  --num_samples 1 \
  --physics_backend isaac \
  --isaac_python /path/to/isaac-sim/python.sh \
  --save_physics_usd
```

### HAP-Sim unified SAGE execution

The integrated SAGE path uses **HAP-Sim**, a single persistent Isaac Sim
process that hosts both the SAGE MCP scene tools and HAP release-and-settle.
SAGE invokes `run_hap_tool.py --physics_backend none` to generate portable
release manifests, sends each manifest to the `hap_sim_settle_release` MCP
command, then runs `finalize_hap_tool_result.py` to merge the simulator-written
pose back into the HAP tool result. Do not start `run_isaac_consumer.py` for
this path.

The queue deployment below remains available for standalone HAP batch
evaluation where SAGE MCP is not running.

### Windows Isaac Sim producer-consumer execution

The recommended dataset-scale deployment keeps model inference in WSL and runs
one or more persistent Isaac Sim consumers on Windows. Download the Isaac Sim
6.x workstation archive, extract it to `C:\isaacsim`, and complete its one-time
setup from PowerShell:

```powershell
Set-Location C:\isaacsim
.\isaac-sim.compatibility_check.bat
.\post_install.bat
$env:OMNI_KIT_ACCEPT_EULA = "YES"
```

First run `run_hap_place.py --physics_backend none` in WSL. It writes portable
manifests whose internal geometry and result paths are relative to each
manifest. Publish all valid release poses to a queue on the shared Windows
drive:

```bash
python script/pretreatment/enqueue_isaac_jobs.py \
  --input_json /mnt/e/project/HAP/hap/outputs/hap_place_val.json \
  --shared_root /mnt/e/project/HAP/hap \
  --queue_root /mnt/e/project/HAP/hap/outputs/physics_queue \
  --max_retries 2
```

On this workstation Isaac Sim 6.0.1 is installed at
`E:\isaac-sim-standalone-6.0.1-windows-x86_64`. Before starting the consumer,
run the deterministic cube-on-floor smoke test. `WARP_CACHE_PATH` is required
because the default user Warp cache may not be writable on this machine:

```powershell
$IsaacRoot = "E:\isaac-sim-standalone-6.0.1-windows-x86_64"
$IsaacCacheRoot = "E:\project\HAP\hap\outputs\isaac_cache"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:WARP_CACHE_PATH = "$IsaacCacheRoot\warp"
$env:OPTIX_CACHE_PATH = "$IsaacCacheRoot\optix"

& "$IsaacRoot\python.bat" `
  E:\project\HAP\hap\script\pretreatment\create_isaac_smoke_fixture.py `
  --output_dir E:\project\HAP\hap\outputs\isaac_smoke

& "$IsaacRoot\python.bat" `
  E:\project\HAP\hap\script\pretreatment\run_isaac_settle.py `
  --manifest E:\project\HAP\hap\outputs\isaac_smoke\manifest.json `
  --headless
```

The checked result must report `stable=true`, `support_valid=true`, and
`sim_ready=true`; the cube's final prepared Y coordinate should be near zero.

Start a persistent Windows consumer. One `SimulationApp` is created at startup
and reused for every claimed job:

```powershell
& "$IsaacRoot\python.bat" `
  E:\project\HAP\hap\script\pretreatment\run_isaac_consumer.py `
  --shared_root E:\project\HAP\hap `
  --queue_root E:\project\HAP\hap\outputs\physics_queue `
  --worker_id isaac-gpu0 `
  --gpu 0
```

For multiple GPUs, start one command in a separate PowerShell terminal per GPU
and give every process a unique `--worker_id` and `--gpu`. Begin with one
consumer on a single GPU; multiple full Isaac applications on the same GPU can
reduce throughput through memory pressure and context contention.

The queue has `pending`, `running/<worker_id>`, `done`, and `failed` states.
Publishing and claiming use atomic same-volume renames. Consumers emit heartbeat
leases while physics is running. Inspect the queue or recover consumers that
have stopped heartbeating for ten minutes:

```bash
python script/pretreatment/manage_isaac_queue.py status \
  --queue_root /mnt/e/project/HAP/hap/outputs/physics_queue

python script/pretreatment/manage_isaac_queue.py recover \
  --queue_root /mnt/e/project/HAP/hap/outputs/physics_queue \
  --stale_seconds 600 \
  --watch_interval 30
```

An Isaac execution exception is retried up to `--max_retries`. A completed
simulation that returns `sim_ready=false` is a valid physical evaluation and
moves to `done`; it is not retried. After consumers drain the queue, merge all
available settled results into one JSON from WSL:

```bash
python script/pretreatment/manage_isaac_queue.py merge \
  --input_json /mnt/e/project/HAP/hap/outputs/hap_place_val.json \
  --output_json /mnt/e/project/HAP/hap/outputs/hap_place_val_simready.json \
  --shared_root /mnt/e/project/HAP/hap
```

Use `--refresh_terminal` when enqueueing only when intentionally rerunning jobs
already in `done` or `failed`. Existing `pending` or `running` jobs are never
duplicated.

For a local same-system batch evaluation, `run_isaac_batch.py` remains a simpler
alternative. It processes every emitted manifest in one Isaac Sim process and
merges the settled poses into a new single JSON:

```bash
export OMNI_KIT_ACCEPT_EULA=YES

python script/pretreatment/run_isaac_batch.py \
  --input_json outputs/hap_place_val.json \
  --output_json outputs/hap_place_val_simready.json \
  --isaac_python /path/to/isaac-sim/python.sh \
  --timeout 7200
```

Batch execution reruns all manifests by default. Pass `--skip_completed` only
when intentionally resuming valid `hap_place_isaac_result_v2` files.

The default camera exactly matches the current orthographic training renderer.
For an arbitrary calibrated perspective view, pass `--camera_json` with this
shape:

```json
{
  "projection": "perspective",
  "image_width": 1024,
  "image_height": 1024,
  "convention": "opencv",
  "intrinsics": [[800, 0, 512], [0, 800, 512], [0, 0, 1]],
  "camera_to_world": [
    [1, 0, 0, 0],
    [0, 1, 0, 1.5],
    [0, 0, 1, -3],
    [0, 0, 0, 1]
  ]
}
```

`run_hap_place.py` writes one crash-resilient JSON. Simulator geometry and
manifests are kept under a hidden `.<output_stem>_work` directory next to it.
Each successful record contains the score-ordered release candidate, exact
mesh first hit, packed scene/target voxel statistics, release transform, and a
`simulator_record`. With the Isaac backend, `simulator_record.pose_stage` is
`settled`; otherwise it is `release`. The 4x4 `original_to_world` transform is
the authoritative pose and avoids ambiguity from scale encoded in legacy
`jid` strings.

Both scene occupancy and the transformed target kernel are packed into
`uint64` rows. Candidate collision checks shift the target rows to the release
anchor and use bitwise intersection. Occupancy construction uses conservative
triangle-AABB voxelization: triangle bounds provide the broad phase, a 13-axis
SAT test marks every intersecting voxel, and watertight surfaces are filled.
The cubic grid extent is derived only from the room envelope with 2% padding;
target height never expands `max_y`. Within that finite grid, every voxel whose
center lies outside the room's extruded XZ polygon or below/above its
floor/ceiling interval is explicitly set to one. A target kernel extending
beyond the finite grid is also rejected as a collision.
Mesh-ray projection strictly requires `rtree`; there is no voxel-ray fallback.
A sample also fails if any scene mesh cannot be voxelized, so incomplete
occupancy is never accepted silently. Result JSON records the method as
`conservative_triangle_aabb_sat_v1`.

Run the focused WSL checks before a full evaluation:

```bash
source setup_env.sh
pip install rtree pytest
python -m pytest tests/test_hap_place.py -q
python -m pytest tests/test_isaac_settle.py -q

python script/pretreatment/generate_scenerevis_poses.py \
  --data_dir /mnt/f/scenerevis/output/heatmap_data \
  --split val \
  --scene_json_dir /mnt/d/3D-Dataset/dataset-ssr3dfront/scenes \
  --model "$SCENEREVIS_MODEL" \
  --backend vllm \
  --output_json outputs/scenerevis_pose_smoke.json \
  --num_samples 1 \
  --batch_size 1 \
  --refresh

python script/pretreatment/run_hap_place.py \
  --data_dir /mnt/f/scenerevis/output/heatmap_data \
  --split val \
  --checkpoint "$HAP_CHECKPOINT_ROOT/heatmap_dinov2_twoway_hd256/best_peak.pth" \
  --scene_json_dir /mnt/d/3D-Dataset/dataset-ssr3dfront/scenes \
  --model_dir /mnt/d/3D-Dataset/3D-FUTURE-model \
  --scenerevis_results outputs/scenerevis_pose_smoke.json \
  --output_json outputs/hap_place_smoke.json \
  --num_samples 1 \
  --physics_backend none
```

The Isaac worker reads PhysX contact reports directly. It converts negative
contact separation into penetration depth and evaluates the maximum depth over
the settled low-velocity window. SceneReVis geometry, calibration, and result
JSON use a right-handed Y-up frame. At the simulator boundary, the worker maps
project coordinates $(x,y,z)$ to Isaac Sim Z-up coordinates $(x,-z,y)$ for the
scene, target, release pose, gravity, and contact tests. It maps the settled
transform back to project Y-up before merging results. Therefore debug
`settled.usda` files use Isaac's native Z-up convention, while final JSON poses
remain in SceneReVis Y-up. A result is simulator-ready only when all of the
following hold by default:

- linear speed below `0.01 m/s` and angular speed below `0.05 rad/s` for 60
  consecutive frames at 120 Hz;
- support must first be established by a bottom PhysX contact with
  `abs(dot(contact_normal, world_up)) >= 0.7`; after PhysX puts the rigid body
  to sleep, the support state is retained only while motion remains below the
  thresholds and bottom height stays within the contact-height tolerance;
- settled penetration at most `0.005 m`;
- tilt from the prepared SceneReVis orientation at most `15 degrees`;
- horizontal displacement from the semantic release anchor at most `0.1 m`.

The JSON also records peak transient penetration, raw contact/support frame
counts, sleep-latched support frames, final speeds, tilt, displacement, contact
force, and both prepared and original asset transforms. `--save_physics_usd`
exports a per-sample `settled.usda` for debugging.

Export any successful release or settled result as an interactive GLB:

```bash
python script/pretreatment/visualize_hap_place_3d.py \
  --result_json outputs/hap_place_smoke.json \
  --output_glb outputs/hap_place_smoke.glb
```

The scene is gray, the placed target is green, the exact first surface hit is
orange, the release anchor is blue, and the dataset GT anchor is magenta. Use
`--hide_gt` for a prediction-only visualization. The exporter automatically
uses the settled pose after an Isaac run and the release pose otherwise.
