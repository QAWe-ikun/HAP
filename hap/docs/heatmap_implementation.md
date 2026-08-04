# HAP-100K 数据与热力图实施指南

## 1. 当前实现入口

| 模块 | 路径 | 职责 |
| --- | --- | --- |
| 命令入口 | `hap/script/pretreatment/generate_data.py` | Phase 1/2 参数解析与运行 |
| 主生成器 | `hap/script/pretreatment/data_generator.py` | 轨迹、候选、相机、渲染、GT、metadata |
| 场景加载 | `components/scene_builder.py` | 3D-FRONT/3D-FUTURE 场景重建 |
| 支撑解析 | `components/support_resolver.py` | `floor/ceiling/object_surface` 与锚点 |
| 平移增强 | `components/translation_augmenter.py` | 固定旋转的支撑平面平移 |
| 几何验证 | `components/conservative_sat.py` | 房间、支撑和 SAT 碰撞验证 |
| 透视渲染 | `components/perspective_renderer.py` | F-focus 相机、RGB、depth、实例 first-hit |
| GT 生成 | `components/support_plane_heatmap.py` | 三维米制高斯、投影和 mask |
| 文本结构 | `components/relation_structurer.py` | 可见关系与 `instruction_spec` |
| VLM API | `components/vlm_client.py` | Qwen3.7-Max 描述与缓存 |
| 样本保存 | `components/sample_saver.py` | 原子写入、断点恢复与 manifest |

## 2. 生产配置

配置文件为 `hap/script/pretreatment/config.yaml`。关键参数：

```yaml
generation:
  scene_image_size: 512
  object_image_size: 384
  heatmap_size: 512
  max_object_nums: 5
  min_scene_objects: 2
  min_remaining_objects: 2
  target_samples:
    train: 80000
    val: 10000
    test: 10000
  phase1_reserve_factor: 1.10

  support:
    room_height: 2.8
    contact_tolerance: 0.08
    ceiling_contact_tolerance: 0.08
    wall_distance: 0.25

  augmentation:
    object_rotation: fixed
    translations_per_object: 8
    max_attempts: 320
    min_translation_m: 0.25
    min_pair_distance_m: 0.25

  camera:
    variants_per_pose: 2
    position_mode: candidate_focus_large_orbit
    min_view_angle_degrees: 60.0
    failure_budget_multiplier: 2.0
    room_bbox_coverage_ratio: 1.15
    focus_jitter_ratio: 0.05
    room_diagonal_margin_ratio: 0.02

  heatmap:
    radius_m: 1.0
    truncate_sigma: 3.0
    validity_grid_size: 64
    visibility_tolerance_m: 0.08

  relations:
    min_visible_pixels: 64
```

## 3. 支撑分类实现

`SupportResolver.resolve()` 使用以下顺序：

```text
bottom_y <= floor_y + contact_tolerance
  -> floor

abs((aabb_center_y + upper_height) - (floor_y + room_height))
  <= ceiling_contact_tolerance
  -> ceiling

target above floor
  -> choose highest supporting object below target footprint
  -> object_surface
```

落地且顶部接触天花板的物体按第一条规则归为 `floor`。`object_surface` 的承载实例用于建立支撑 DAG；目标平移后保留原始 `anchor_to_object_offset_xyz`。

## 4. 支撑 DAG 与重建轨迹

父节点指向其承载的子节点。初始剔除从当前 DAG 叶子中稳定随机采样，剔除集合天然满足闭合条件。生成轨迹按父物体优先的拓扑顺序逐个添加目标：

```text
initial before
  -> add parent target
  -> add child target
  -> complete scene
```

每个 step 的 `scene_state.before`、`scene_state.after` 与 `scene_edit` 足以从保存的原始场景快照重建 after 状态。

## 5. 候选和碰撞 mask

每个目标生成原始位姿及最多 8 个平移增强。旋转、缩放、资产和锚点偏移保持固定。

64×64 有效性网格对每个 cell 的四个角执行房间包含和 SAT 碰撞判断：

```text
cell_valid = corner_00 AND corner_01 AND corner_10 AND corner_11
```

该网格形成保守的碰撞合法区域。支撑解析结果用于确定高斯平面和锚点，不作为热力图 mask。

## 6. 大视角相机采样

相机围绕当前候选网格 AABB 中心逐个采样。第一个有效视角建立参考方向，后续视角与全部已接受视角的夹角满足：

```text
angle(view_i, view_j) >= 60 degrees
```

每个位姿需要 `variants_per_pose` 个有效视角。总失败预算由以下公式派生：

```text
max_failed_view_samples_per_pose =
    ceil(variants_per_pose * failure_budget_multiplier)
```

每次候选相机依次执行：

1. 房间 AABB 构图检查；
2. 目标锚点入画检查；
3. `before` RGB、depth 与实例 first-hit 渲染；
4. 支撑实例可见检查；
5. 关系参考实例可见检查；
6. 锚点 depth first-hit 无遮挡检查；
7. GT 非空检查；
8. `after` 渲染与原子保存。

通过的视角立即保存，达到需求量立即停止。失败预算耗尽后继续下一个候选，split 计数达到 Phase 1 配额后停止。

## 7. GT 热力图实现

`SupportPlaneHeatmapGenerator` 将每个相机像素射线与三维支撑平面求交，得到米制局部坐标 `(s,t)`。高斯定义为：

```text
sigma_m = radius_m / truncate_sigma
r_m = ||(s,t) - (s0,t0)||_2
G = exp(-r_m^2 / (2*sigma_m^2)),  r_m <= radius_m
```

生产参数 `radius_m=1.0`、`truncate_sigma=3.0`。最终结果与碰撞 mask 和 depth first-hit mask 相交，最大值归一化为 1。图像分辨率只控制投影采样精度，高斯物理范围由米制参数决定。

## 8. metadata 核心字段

每条 pending 记录包含：

- `scene_state`：before/after 可见实例集合；
- `scene_edit`：添加目标所需资产、缩放、旋转和平移；
- `support`：支撑类型、平面、局部多边形和承载实例；
- `augmentation`：原始/增强位姿及平移信息；
- `geometry`：支撑、房间和 SAT 验证结果；
- `camera`：内外参、F-focus、夹角与采样编号；
- `heatmap`：米制参数、投影峰值、可见性和网格配置；
- `instruction_spec`：目标、支撑和可见空间关系；
- `validation`：锚点、关系实例与 GT 的一致性检查；
- `provenance`：场景快照、SHA256、模型根目录与随机种子。

## 9. 运行命令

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

1K 标定：

```bash
python hap/script/pretreatment/generate_data.py \
  --config hap/script/pretreatment/config.yaml \
  --phase 1 \
  --max-scenes 1000
```

## 10. 验证

```bash
pytest -q \
  hap/tests/test_data_generation_trajectory.py \
  hap/tests/test_hap100k_geometry.py \
  hap/tests/test_hap100k_pipeline_smoke.py

python hap/tests/run_generation_checks.py
```

当前验证结果为 `19 passed` 与 `GENERATION_CHECKS_OK count=10`。真实 3D-FRONT 单场景 smoke test 生成 14 条有效样本。
