# HAP 统一项目交付文档

## 1. 交付概览

- 交付目录：`E:\project\HAP`
- 文档更新：2026-08-04
- 项目形态：SAGE 与 HAP 的单 Git 仓库
- 默认物体放置后端：HAP
- 默认物理执行后端：HAP-Sim（Windows Isaac Sim 6.0.1）
- 原始目录：`E:\project\SceneReVis` 与 `E:\project\SAGE` 均未删除或覆盖

统一项目完成了以下闭环：

```text
SAGE Agent 规划与资产生成
    -> SAGE 提供物体旋转和真实尺寸
    -> HAP 预测语义放置热力图
    -> 首可见表面提升与保守体素碰撞检查
    -> HAP-Sim 在目标 Isaac Sim 中释放并稳定
    -> 稳定后的 simulator-ready 位姿回写 SAGE 场景
```

默认链路不加载 SceneReVis-7B，也不使用 SAGE DFS 搜索地面或承载面上的
物体位置。DFS 只作为显式实验基线保留。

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

两个来源项目的嵌套 `.git` 均未复制。`E:\project\HAP` 已初始化为独立 Git
仓库，后续只需要维护这一套代码。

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

约 20 GB 的预训练权重与训练 checkpoint 已从 E 盘迁移到 F 盘：

| 类型 | 目录 |
| --- | --- |
| 预训练模型 | `F:\models\HAP\ckpt` |
| HAP 训练结果 | `F:\models\HAP\checkpoints` |

代码通过 `HAP_MODEL_ROOT=/mnt/f/models/HAP` 直接访问这些目录，不使用
Junction。新训练的默认输出根目录为 `/mnt/f/models/HAP/checkpoints`。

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

不要再同时启动独立的 `run_isaac_consumer.py`，否则会重新出现两个 Isaac
Sim 进程和显存重复占用。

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
| 旧绝对运行路径扫描 | 已清理 |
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

`simgen` 当前未安装 pytest，因此 SAGE 侧使用标准库 `unittest` 运行，不影响
测试内容。

## 8. 已知边界与下一步

1. 本次验证没有重新启动 Windows Isaac Sim 跑完整新目录端到端生成；代码
   合约与启动路径已验证，建议交付后用第 5 节命令完成一次最终 smoke run。
2. 当前训练数据入口为 HAP-100K v2 两阶段流水线，配置和 metadata schema 以
   `hap/script/pretreatment/config.yaml` 与 `report/dataset_generation_pipeline.md`
   为准。
3. 当前默认后端是 Isaac Sim。模块边界仍由 HAP tool request/result 与 physics
   backend 契约隔离，后续接入 MuJoCo、Bullet 或其他下游仿真器时，不需要
   修改 HAP 热力图模型和 SAGE Agent 主流程。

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
