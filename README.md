# HAP: Human-Aligned Physics-Grounded Placement

HAP 将语言条件映射为相机对齐的语义放置热力图，通过确定性几何生成 release pose，并在 Isaac Sim 中得到稳定的 simulator-ready 位姿。

```text
SAGE 场景与目标规划
  -> HAP 语义热力图
  -> depth first-hit 三维提升
  -> 房间边界与保守 SAT 碰撞验证
  -> HAP-Sim drop-and-settle
  -> 最终位姿回写 SAGE
```

## 目录

```text
HAP/
|-- hap/       模型、HAP-100K 生成、几何释放与物理接口
|-- sage/      场景规划、资产生成、场景装配与 Isaac MCP
|-- docs/      当前方法文档与对比论文
|-- report/    数据生成和 baseline 复现报告
`-- scripts/   WSL 与 Windows 启动入口
```

模型位于 `F:\models\HAP`，数据集默认输出到 `F:\3D_Datasets\HAP-100K`。

## HAP-100K

数据生成采用两阶段流程：

1. Phase 1 生成支撑 DAG 轨迹、固定旋转平移候选、F-focus 大视角透视图像、米制 GT、碰撞 mask、depth first-hit mask 和 `instruction_spec`；
2. Phase 2 使用 Qwen3.7-Max API 生成与候选位姿一致的英文指令。

生成目标包含 `floor`、`ceiling` 和 `object_surface` 三类支撑。每个候选位姿采样 2 个夹角至少为 60° 的有效视角。GT 在三维支撑平面中使用 1.0 m 截断半径和 1/3 m sigma，再投影到 512×512 图像。

```bash
cd /mnt/e/project/HAP
conda activate scenerevis

python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 1

python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 2 \
  --vlm-batch-size 8
```

完整方案见 [HAP-100K 数据生成文档](docs/HAP-100K_DATASET.md)。

## 启动 HAP-Sim

Windows PowerShell：

```powershell
Set-Location E:\project\HAP
.\scripts\start_hap_sim_windows.ps1 -Headless
```

HAP-Sim 使用 `E:\isaac-sim-standalone-6.0.1-windows-x86_64`，监听 `0.0.0.0:18080`。

## 运行 SAGE + HAP

```bash
cd /mnt/e/project/HAP
source /home/llm/miniforge3/etc/profile.d/conda.sh
conda activate simgen
source scripts/setup_wsl.sh
bash sage/client/scripts/generate_from_room_desc.sh "A small modern bedroom."
```

场景结果写入 `sage/server/results/<layout_id>/`，每次 HAP 请求的结果写入对应的 `hap/<request_uuid>/` 目录。

## 测试

HAP-100K 数据生成：

```bash
cd /mnt/e/project/HAP
conda activate scenerevis
python -m pytest -q \
  hap/tests/test_data_generation_trajectory.py \
  hap/tests/test_hap100k_geometry.py \
  hap/tests/test_hap100k_pipeline_smoke.py
python hap/tests/run_generation_checks.py
```

HAP 放置与物理接口：

```bash
cd /mnt/e/project/HAP/hap
conda activate scenerevis
python -m pytest -q \
  tests/test_hap_place.py \
  tests/test_hap_tool.py \
  tests/test_physics_backend.py
```

SAGE-HAP 接口：

```bash
cd /mnt/e/project/HAP/sage
conda activate simgen
PYTHONPATH=server python -m unittest server.tests.test_hap_placement -v
```

当前 HAP-100K 验证结果为 `19 passed` 和 `GENERATION_CHECKS_OK count=10`。
