# HAP-100K v2.1 数据生成

完整设计规范见 [dataset_generation_pipeline.md](../../../report/dataset_generation_pipeline.md)。

## 数据目标

HAP-100K 生成 100,000 个透视相机对齐的物体放置样本：

| Split | 样本数 |
| --- | ---: |
| train | 80,000 |
| val | 10,000 |
| test | 10,000 |

每条完成样本包含：

- 512×512 `before RGB`
- 512×512 `after RGB`
- 384×384 目标物体参考图
- 512×512 相机坐标系 GT 热力图
- 512×512 碰撞与 depth first-hit 联合 mask
- 支撑平面、固定旋转平移、SAT、相机和轨迹 metadata
- 原始 scene JSON 快照及可执行的 `before -> add_object -> after` 场景状态差分
- Qwen3.7-Max 生成的英文放置指令

## 两阶段流程

Phase 1 执行：

1. 加载 3D-FRONT 场景与 3D-FUTURE 资产；
2. 过滤有效物体少于 2 个的场景，从支撑 DAG 当前叶子中稳定随机选择剔除目标，并为初始 before 保留至少 2 个物体；
3. 将叶子剔除集合按父物体优先的拓扑顺序重建，形成逐步场景补全轨迹；
4. 按 `floor → ceiling → object_surface` 的顺序解析三类支撑平面；
5. 保持目标旋转与尺度，生成 1 个原始位姿和最多 8 个支撑面平移位姿；
6. 使用 64×64 SAT 有效性网格及四角逻辑与采样验证房间边界和碰撞状态；
7. 每个位姿以目标包围盒中心执行 F-focus 构图，从不同轨道位置生成最多 2 个夹角不小于 60° 的透视视角；
8. 在三维支撑平面生成半径 1.0 m、3σ 截断的米制高斯；
9. 将米制高斯与房间包含/SAT 碰撞 mask、depth first-hit mask 组合后投影到相机图像，并显式校验目标锚点无遮挡；
10. 使用 before 实例 first-hit 分割筛选可见像素不少于 64 的关系参考物，生成 `instruction_spec` 并写入 `metadata.pending.jsonl`。

每个平移候选独立建立相机、`before RGB`、`before depth` 和实例可见性结果，并生成对应的 `after RGB` 与投影 GT。
相机以放置后目标包围盒中心为聚焦参考，加入最大 0.05 倍房间跨度的确定性水平偏移。从不同房间轨道方向逐个采样观察位置，第二个有效视角与已接受视角的三维观察方向夹角至少为 60°。采样在收集到设定数量的有效视角后立即停止；单个候选位姿的安全失败阈值为有效视角需求量的两倍，达到阈值后继续处理下一个候选，直至各 split 达到目标样本数。相机根据房间三维 AABB 的实际投影求解距离，使包围框覆盖率达到 1.15，且地面 AABB 至少一对对角顶点同时超出屏幕边界 2% 图像尺寸。每次采样继续执行锚点在画面内、depth first-hit 无遮挡、支撑实例可见和关系实例可见验证。

Phase 1 按最终配额的 110% 建立几何候选池，Phase 2 按 80K/10K/10K 汇总通过文本契约的完成样本。

Phase 2 执行：

1. 读取 Phase 1 pending 记录；
2. 向 Qwen3.7-Max API 提交 before、after、object 和 `instruction_spec`；
3. 校验关系覆盖、引用实例和文本格式；
4. 写入 `metadata.jsonl`；
5. 将待重试记录写入 `metadata.retry.jsonl`。

## 运行环境

```bash
cd /mnt/e/project/HAP
conda activate scenerevis

export HAP_BASELINE_MODEL_ROOT=/mnt/f/models/HAP/baselines
export HAP_BASELINE_DATA_ROOT=/mnt/f/3D_Datasets/HAP_baselines
export HAP_BASELINE_OUTPUT_ROOT=/mnt/f/outputs/HAP/baselines
export HF_HOME=/mnt/f/models/HAP/huggingface
export HF_HUB_CACHE=/mnt/f/models/HAP/huggingface/hub
export TORCH_HOME=/mnt/f/models/HAP/torch
```

API 配置由 `/mnt/e/project/SAGE/.env` 提供：

```dotenv
DASHSCOPE_API_KEY=...
API_URL_QWEN=...
```

## 生成命令

Phase 1：

```bash
python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 1
```

Phase 2：

```bash
python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 2 \
  --vlm-batch-size 256 \
  --vlm-splits train,val,test
```

连续执行：

```bash
python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase all
```

场景通过 `seed + scene_name` 的稳定哈希分配到 train/val/test，完整生成、`--max-scenes` 标定与断点续跑保持房间级划分一致。

1K 标定使用独立输出目录，记录几何接受率、渲染耗时、热力图耗时、API 延迟与文件体积：

```bash
python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 1 \
  --max-scenes 1000 \
  --output-dir /mnt/f/3D_Datasets/HAP-100K-calibration
```

## 输出结构

```text
HAP-100K/
├── manifest.json
├── splits/
│   ├── train_scenes.txt
│   ├── val_scenes.txt
│   └── test_scenes.txt
├── train/
│   ├── metadata.pending.jsonl
│   ├── metadata.jsonl
│   ├── metadata.retry.jsonl
│   └── <scene_name>/
│       ├── before_images/
│       ├── after_images/
│       ├── object_images/
│       ├── heatmaps/
│       └── valid_masks/
├── val/
├── test/
└── cache/
    └── vlm_desc_cache.json
```

训练入口读取各 split 的 `metadata.jsonl`：

```bash
python hap/script/pretreatment/train_heatmap.py \
  --data_dir /mnt/f/3D_Datasets/HAP-100K \
  --room_encoder dinov2 \
  --room_image_size 518 \
  --object_image_size 384 \
  --heatmap_res 512 \
  --epochs 100 \
  --batch_size 4
```

## 验证

```bash
python -m compileall -q hap/script/pretreatment
python hap/tests/run_generation_checks.py
```

验证覆盖：

- 逐步轨迹每步加入一个目标；
- 支撑 DAG 叶子剔除闭包与父物体优先重建；
- 固定旋转平移；
- 地板上贴墙目标沿墙平移；
- 64×64 SAT 网格与四角保守采样；
- 透视相机投影；
- 三维支撑平面高斯投影；
- 实例 first-hit 关系参考物可见性；
- Phase 1 端到端 v2 文件生成；
- Phase 2 结构化文本契约。
