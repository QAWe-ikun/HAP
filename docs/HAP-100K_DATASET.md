# HAP-100K 当前数据生成方案

本文记录 HAP-100K v2 的生产定义。实现入口为 `hap/script/pretreatment/generate_data.py`，完整 schema 见 `report/dataset_generation_pipeline.md`。

## 数据规模

| split | 最终样本 | Phase 1 几何池 |
| --- | ---: | ---: |
| train | 80,000 | 88,000 |
| val | 10,000 | 11,000 |
| test | 10,000 | 11,000 |

Phase 1 生成几何、图像、GT 与 `instruction_spec`；Phase 2 使用 Qwen3.7-Max API 生成英文指令。

## 支撑分类

分类顺序为 `floor → ceiling → object_surface`：

1. 目标底部位于地面接触容差内时归为 `floor`；
2. 目标 AABB 顶部与 `floor_y + room_height` 的误差不超过 `0.08 m` 时归为 `ceiling`；
3. 其余高于地面的目标归为 `object_surface`，承载实例取 footprint 下方顶部最高的物体。

天花板顶部计算为：

```text
object_top_y = object_aabb_center_y + object_upper_height
```

## 候选位姿

- 目标资产、尺度与旋转保持固定；
- 每个目标包含原始位姿和最多 8 个平移增强位姿；
- 地板上贴墙物体沿原墙切线移动；
- 其他目标在对应支撑平面的局部坐标中移动；
- 房间边界、支撑范围与 SAT 碰撞验证通过后形成候选。

碰撞热力图使用 64×64 网格，每个 cell 由四个角的逻辑与决定。

## 相机增强

每个候选位姿以放置后目标 AABB 中心执行 F-focus，从大幅不同的轨道方向逐个采样 2 个有效透视视角：

- 视角间三维夹角至少为 `60°`；
- 房间 AABB 投影满足构图覆盖与对角点出屏条件；
- 目标锚点位于画面内并满足 depth first-hit；
- 支撑实例与文本关系实例满足可见像素阈值。

安全失败预算为 `ceil(有效视角数 × 2)`，当前为 4。达到预算后继续下一个候选，并按 split 总量持续补采。

## GT 热力图

GT 在三维支撑平面中按米生成：

```text
radius_m = 1.0
sigma_m = 1.0 / 3.0
truncate_sigma = 3.0
```

米制高斯经当前透视相机投影到 512×512 图像，并与 SAT 碰撞合法区域及 depth first-hit mask 相交。支撑解析 mask 不参与 GT，最终有效区域最大值归一化为 1。

## 文本对齐

`instruction_spec` 仅引用 `before` 实例 first-hit 分割中可见像素不少于 64 的物体。Phase 2 将 `before`、`after`、目标图像和结构化关系提交给 Qwen3.7-Max，输出与当前候选位姿一致的英文放置指令。

## 运行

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

当前验证为 `19 passed`、`GENERATION_CHECKS_OK count=10`；真实 3D-FRONT 单场景 smoke test 生成 14 条有效样本。
