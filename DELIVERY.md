# HAP 统一项目交付文档

## 1. 交付概览

- 交付目录：`E:\project\HAP`
- 交付日期：2026-07-17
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
- 通过 DINOv2 room encoder、SigLIP object/text encoder 和 two-way decoder
  输出稠密放置热力图；
- 按热力图分数从高到低检查候选点；
- 对候选像素求第一个可见表面交点；
- 使用保守三角形 AABB + SAT 体素化和 bitset 占用检查释放可行性；
- 输出 release pose 与物理 manifest。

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

原 SAGE 的 `.env` 已复制到 `E:\project\HAP\sage\.env`，并由根
`.gitignore` 忽略。`sage/client/key.json` 同样被根仓库忽略，避免本地 API
凭据进入 Git。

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

## 6. 输出位置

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
```

`simgen` 当前未安装 pytest，因此 SAGE 侧使用标准库 `unittest` 运行，不影响
测试内容。

## 8. 已知边界与下一步

1. 本次验证没有重新启动 Windows Isaac Sim 跑完整新目录端到端生成；代码
   合约与启动路径已验证，建议交付后用第 5 节命令完成一次最终 smoke run。
2. HAP 中仍保留 SceneReVis 历史训练、baseline 与论文实验代码，用于结果
   复现；它们不属于 SAGE + HAP 默认执行链路。
3. 当前默认后端是 Isaac Sim。模块边界仍由 HAP tool request/result 与 physics
   backend 契约隔离，后续接入 MuJoCo、Bullet 或其他下游仿真器时，不需要
   修改 HAP 热力图模型和 SAGE Agent 主流程。

## 9. 交付验收标准

一次完整运行满足以下条件即可视为验收通过：

- Windows 只存在一个 HAP-Sim/Isaac Sim 主进程；
- SAGE 生成有效 `layout_id`；
- `result.json` 中放置后端为 `hap`；
- HAP 对目标物体生成 `physics_result.json`；
- 成功样本返回 `sim_ready: true`；
- 最终对象位姿已回写到 SAGE layout；
- 场景可继续导出 USD/GLB 或交给下游具身任务流水线。
