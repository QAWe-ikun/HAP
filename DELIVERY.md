# HAP 统一项目交付文档

## 1. 交付概览

- 交付目录：`E:\project\HAP`
- 文档更新：2026-08-04
- 项目形态：SAGE 与 HAP 的单 Git 仓库
- 默认物体放置后端：HAP
- 默认物理执行后端：HAP-Sim（Windows Isaac Sim 6.0.1）

统一项目完成了以下闭环：

```text
SAGE Agent 规划与资产生成
    -> SAGE 提供物体旋转和真实尺寸
    -> HAP 预测语义放置热力图
    -> 首可见表面提升与保守体素碰撞检查
    -> HAP-Sim 在目标 Isaac Sim 中释放并稳定
    -> 稳定后的 simulator-ready 位姿回写 SAGE 场景
```

## 2. 目录结构

```text
E:\project\HAP
|-- hap                   HAP 模型、训练、推理、几何释放与物理结果整理
|-- sage                  SAGE Agent、资产生成、场景装配与 Isaac MCP
|-- scripts
|   |-- setup_wsl.sh      WSL 统一环境入口
|   `-- start_hap_sim_windows.ps1
|                         Windows HAP-Sim 统一进程入口
|-- docs                  对比论文与项目方法文档
|-- report                数据生成与复现报告
|-- README.md             快速开始
|-- DELIVERY.md           本交付文档
`-- UPSTREAMS.md          两个来源工作树的分支与提交记录
```

`E:\project\HAP` 是统一代码与文档工作区。

## 3. 组件职责

### SAGE

- 理解房间和具身任务描述；
- 规划物体集合与关系；
- 选择或生成 3D 资产；
- 给出目标物体旋转和资产尺寸；
- 调用 HAP 工具并接收最终位姿；
- 继续完成场景装配、导出和下游任务生成。

### HAP

- 接收移除目标后的场景几何、目标网格和语言放置条件；
- 通过 HAP-100K 两阶段流水线生成相机对齐的图像、几何 GT 和英文指令；
- 通过 DINOv2 room encoder、SigLIP object/text encoder 和 two-way decoder
  输出稠密放置热力图；
- 按热力图分数从高到低检查候选点；
- 对候选像素求第一个可见表面交点；
- 使用保守三角形 AABB + SAT 体素化和 bitset 占用检查释放可行性；
- 输出 release pose 与物理 manifest。

### HAP-100K 数据生成

当前方案索引：`docs/HAP-100K_DATASET.md`；完整字段说明：
`report/dataset_generation_pipeline.md`。

Phase 1 使用确定性场景重建、固定旋转平移增强、SAT 碰撞检查和透视渲染生成监督：

```text
场景加载
  -> 支撑 DAG 叶子剔除
  -> 父物体优先重建
  -> 原始/平移增强位姿
  -> 候选中心 F-focus 大视角相机
  -> before/depth/instance/after
  -> 三维支撑平面米制高斯
  -> collision + depth-first mask
  -> instruction_spec
  -> metadata.pending.jsonl
```

支撑类型按 `floor → ceiling → object_surface` 判定：

- `floor`：目标底部位于地面接触容差内；
- `ceiling`：AABB 中心高度加中心到顶部高度与天花板高度误差不超过 `0.08 m`；
- `object_surface`：目标高于地面，并选择 footprint 下方最高的承载物体。

每个候选位姿逐个采样 2 个有效透视视角，视角夹角至少为 `60°`。安全失败预算为有效视角需求量的两倍，当前为 4。每次采样执行房间构图、目标锚点入画、depth first-hit 无遮挡、支撑实例可见和关系参考实例可见检查。

GT 在三维支撑平面以米定义，截断半径为 `1.0 m`、`sigma=1/3 m`，再投影到 `512×512` 图像。64×64 SAT 网格使用 cell 四角逻辑与形成保守碰撞 mask。

Phase 2 调用 Qwen3.7-Max API，将 `instruction_spec` 转换为英文放置指令并校验实例引用与关系覆盖。最终规模为 train/val/test = 80K/10K/10K。

### HAP-Sim

- 复用 SAGE 已启动的同一个 Isaac Sim 进程；
- 在目标下游仿真器中执行 drop-and-settle；
- 检查稳定性、支撑、穿透、倾斜和水平漂移；
- 将最终位姿从 Isaac Z-up 坐标系转换回 SAGE 坐标系；
- 返回 `simulator_ready` 或明确的失败原因。

## 4. 模型与本地配置

预训练权重与训练 checkpoint 位于 F 盘：

| 类型 | 目录 |
| --- | --- |
| 预训练模型 | `F:\models\HAP\ckpt` |
| HAP 训练结果 | `F:\models\HAP\checkpoints` |

代码通过 `HAP_MODEL_ROOT=/mnt/f/models/HAP` 访问这些目录。训练输出根目录为
`/mnt/f/models/HAP/checkpoints`。

Qwen API 配置从 `E:\project\SAGE\.env`（WSL：`/mnt/e/project/SAGE/.env`）
读取。`sage/client/key.json` 由根仓库忽略，避免本地 API 凭据进入 Git。

## 5. 启动顺序

### 5.1 Windows：启动唯一的 Isaac Sim 进程

在 PowerShell 中运行并保持窗口开启：

```powershell
Set-Location E:\project\HAP
.\scripts\start_hap_sim_windows.ps1 -Headless
```

默认参数：

- Isaac Sim：`E:\isaac-sim-standalone-6.0.1-windows-x86_64`
- MCP 监听地址：`0.0.0.0:18080`
- 运行时名称：`HAP-Sim`
- HAP 根目录：`E:\project\HAP\hap`

运行期间保持一个 HAP-Sim/Isaac Sim 主进程。

### 5.2 WSL：加载统一环境

```bash
cd /mnt/e/project/HAP
source /home/llm/miniforge3/etc/profile.d/conda.sh
conda activate simgen
source scripts/setup_wsl.sh
```

正常情况下应看到：

```text
HAP_PROJECT_ROOT: /mnt/e/project/HAP/hap
HAP_MODEL_ROOT: /mnt/f/models/HAP
SAGE_PROJECT_ROOT: /mnt/e/project/HAP/sage
HAP_PHYSICS_BACKEND: hap_sim
```

检查所有 HAP 模型都从 F 盘本地加载：

```bash
cd /mnt/e/project/HAP
python scripts/verify_model_paths.py
```

### 5.3 确认 TRELLIS 服务

SAGE 生成新资产前，TRELLIS 服务必须可访问：

```bash
curl http://127.0.0.1:8080/health
```

如果返回连接拒绝，先在 WSL 启动服务：

```bash
cd /mnt/e/project/HAP/sage
bash scripts/start_wsl_trellis_background.sh
```

### 5.4 运行一次房间生成

```bash
cd /mnt/e/project/HAP
bash sage/client/scripts/generate_from_room_desc.sh "A small modern bedroom."
```

生成脚本会自动激活 `simgen`、加载模型缓存路径、发现 Windows WSL Host
地址，并使用 `hap` 物体放置后端。

### 5.5 生成 HAP-100K

Phase 1：

```bash
cd /mnt/e/project/HAP
conda activate scenerevis

python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 1
```

Phase 2：

```bash
python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 2 \
  --vlm-batch-size 8
```

正式生成前可添加 `--max-scenes 1000` 完成 1K 标定。Phase 1 支持断点恢复，达到各 split 的 110% 几何池配额后停止；Phase 2 按 80K/10K/10K 截取通过文本契约的样本。

### 5.6 多 GPU 生成 100K

多 GPU 采用进程级 scene sharding。每张 GPU 运行一个 Phase 1 进程，每个进程读取互斥的场景子集并写入独立输出目录。场景级 train/val/test 哈希划分保持不变，因此合并后仍为 room-disjoint split。

#### 5.6.1 创建确定性场景分片

以下示例创建 4 个场景分片。分片目录只保存指向原始 JSON 的符号链接：

```bash
cd /mnt/e/project/HAP
conda activate scenerevis

export HAP_SCENE_ROOT=/mnt/d/3D-Dataset/dataset-ssr3dfront/scenes
export HAP_SCENE_SHARD_ROOT=/home/llm/hap100k_scene_shards
export HAP_GPU_COUNT=4

python - <<'PY'
import os
from pathlib import Path

source = Path(os.environ["HAP_SCENE_ROOT"])
target = Path(os.environ["HAP_SCENE_SHARD_ROOT"])
gpu_count = int(os.environ["HAP_GPU_COUNT"])

for rank in range(gpu_count):
    (target / f"shard_{rank:02d}").mkdir(parents=True, exist_ok=True)

for index, scene in enumerate(sorted(source.glob("*.json"))):
    link = target / f"shard_{index % gpu_count:02d}" / scene.name
    if not link.exists():
        link.symlink_to(scene)
PY
```

排序后按 `index % GPU_COUNT` 分片保证结果可复现，同一场景只由一个 worker 处理。

#### 5.6.2 启动 Phase 1 worker

每个 worker 设置独立的 `CUDA_VISIBLE_DEVICES`、`EGL_DEVICE_ID`、scene 目录和输出目录。4 GPU 示例：

```bash
cd /mnt/e/project/HAP
conda activate scenerevis

export PYOPENGL_PLATFORM=egl
export HAP_SHARD_OUTPUT_ROOT=/mnt/f/3D_Datasets/HAP-100K-shards
mkdir -p ${HAP_SHARD_OUTPUT_ROOT}

for GPU_ID in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=${GPU_ID} \
  EGL_DEVICE_ID=${GPU_ID} \
  python hap/script/pretreatment/generate_data.py \
    --config hap/script/pretreatment/config.yaml \
    --phase 1 \
    --scene-dir /home/llm/hap100k_scene_shards/shard_$(printf '%02d' ${GPU_ID}) \
    --output-dir ${HAP_SHARD_OUTPUT_ROOT}/gpu_$(printf '%02d' ${GPU_ID}) \
    > ${HAP_SHARD_OUTPUT_ROOT}/gpu_$(printf '%02d' ${GPU_ID}).log 2>&1 &
done

wait
```

每个 shard 输出目录都包含独立的 `manifest.json`、`metadata.pending.jsonl`、图像、热力图、mask、场景快照和计数器。相同命令可以在对应输出目录继续断点生成。

#### 5.6.3 合并 Phase 1 分片

合并目标目录为 `/mnt/f/3D_Datasets/HAP-100K`。合并过程执行以下确定性规则：

1. 按 `gpu_00 → gpu_N`、`split`、`sample_id` 排序读取 shard；
2. 复制 `before/after/object/heatmap/valid_mask` 与场景快照；
3. 以 `sample_id` 去重合并 `metadata.pending.jsonl`；
4. 以 `scene_name` 去重合并 `splits/*.txt`；
5. 分别截取 train/val/test 的 Phase 1 几何池到 88K/11K/11K；
6. 写入统一 `manifest.json`，记录 shard 数、GPU 列表、各 shard 样本数和合并后计数。

`sample_id` 包含场景、目标实例、增强编号和相机编号，因此互斥 scene shard 可以直接合并。每个 worker 使用独立输出根目录，JSONL、manifest 和 VLM cache 均保持单写者。

#### 5.6.4 执行 Phase 2

Phase 2 在合并后的目录执行一次：

```bash
cd /mnt/e/project/HAP
conda activate scenerevis

python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 2 \
  --output-dir /mnt/f/3D_Datasets/HAP-100K \
  --vlm-batch-size 8
```

Qwen API 并发由 `generation.vlm.api_workers` 控制，生产配置为 8。Phase 2 最终写出 train/val/test = 80K/10K/10K，并将文本失败记录写入各 split 的 `metadata.retry.jsonl`。

#### 5.6.5 资源规划

- Phase 1：每张 GPU 一个 EGL 渲染进程；
- CPU：每个 worker 独立维护网格缓存，内存按 worker 数增长；
- 磁盘：所有 shard 与合并目录位于 F 盘；
- Phase 2：API 并发任务，GPU 数量不影响并发度；
- 监控：分别检查 `gpu_XX.log` 和各 shard 的 `logs/phase1_counters.json`；
- 完成条件：合并后几何池达到 88K/11K/11K，Phase 2 完成记录达到 80K/10K/10K。

## 6. 输出位置

HAP-100K 默认输出：

```text
F:\3D_Datasets\HAP-100K\
```

目录包含 `manifest.json`、场景快照、split 清单、`before/after/object` 图像、热力图、合法区域 mask、pending metadata 与最终 metadata。

主要场景结果：

```text
E:\project\HAP\sage\server\results\<layout_id>\
```

每次 HAP 工具调用的审计结果：

```text
sage/server/results/<layout_id>/hap/<request_uuid>/request.json
sage/server/results/<layout_id>/hap/<request_uuid>/result.json
sage/server/results/<layout_id>/hap/<request_uuid>/.result_work/<object_id>/manifest.json
sage/server/results/<layout_id>/hap/<request_uuid>/.result_work/<object_id>/physics_result.json
```

其中 `result.json` 是 SAGE 与 HAP 的主接口结果；`physics_result.json` 包含
稳定性、支撑、穿透、位移、仿真步数以及最终坐标变换。

## 7. 验证记录

交付时已完成：

| 检查项 | 结果 |
| --- | --- |
| WSL 统一环境脚本语法与路径 | 通过 |
| Windows PowerShell 启动脚本语法 | 通过 |
| HAP 几何、工具协议、物理后端测试 | 25 passed |
| SAGE-HAP 适配器契约测试 | 3 passed |
| HAP-100K 轨迹、几何、相机与数据 smoke tests | 19 passed |
| HAP-100K 依赖轻量生成检查 | 10 passed |
| 真实 3D-FRONT 单场景数据 smoke test | 14 条有效样本 |
| F 盘模型与 checkpoint 可见性 | 通过直接路径验证 |

复现测试命令：

```bash
source /home/llm/miniforge3/etc/profile.d/conda.sh

conda activate scenerevis
cd /mnt/e/project/HAP/hap
python -m pytest \
  tests/test_hap_place.py \
  tests/test_hap_tool.py \
  tests/test_physics_backend.py -q

conda activate simgen
cd /mnt/e/project/HAP/sage
PYTHONPATH=server python -m unittest server.tests.test_hap_placement -v

conda activate scenerevis
cd /mnt/e/project/HAP
python -m pytest -q \
  hap/tests/test_data_generation_trajectory.py \
  hap/tests/test_hap100k_geometry.py \
  hap/tests/test_hap100k_pipeline_smoke.py
python hap/tests/run_generation_checks.py
```

## 8. 当前运行边界

- 数据生成入口：`hap/script/pretreatment/generate_data.py`；
- 数据配置：`hap/script/pretreatment/config.yaml`；
- metadata schema：`report/dataset_generation_pipeline.md`；
- 物理后端：HAP-Sim/Isaac Sim；
- 支撑类型：`floor`、`ceiling`、`object_surface`；
- 相机协议：候选位姿级 F-focus 大视角透视相机。

## 9. 交付验收标准

一次完整运行满足以下条件即可视为验收通过：

- HAP-100K `manifest.json` 记录三类支撑、透视相机和米制 GT 配置；
- Phase 1 样本同时包含 before/after/object、heatmap、valid mask 和 pending metadata；
- 每条数据的锚点无遮挡、相机夹角与关系实例可见性验证通过；
- Phase 2 指令覆盖结构化支撑和空间关系；
- Windows 只存在一个 HAP-Sim/Isaac Sim 主进程；
- SAGE 生成有效 `layout_id`；
- `result.json` 中放置后端为 `hap`；
- HAP 对目标物体生成 `physics_result.json`；
- 成功样本返回 `sim_ready: true`；
- 最终对象位姿已回写到 SAGE layout；
- 场景可继续导出 USD/GLB 或交给下游具身任务流水线。
