# HAP-100K 数据生成规范

更新日期：2026-07-30

## 1. 数据集目标

HAP-100K 从 3D-FRONT 场景和 3D-FUTURE 资产生成 100,000 个相机对齐的物体放置样本。

| Split | 最终有效样本数 |
| --- | ---: |
| train | 80,000 |
| val | 10,000 |
| test | 10,000 |
| 总计 | 100,000 |

每条样本定义一个条件放置任务：

- 输入：当前透视相机下的 `before RGB`、目标物体参考图和英文放置指令；
- 输出：与 `before RGB` 像素对齐的 512×512 放置热力图；
- 监督中心：目标物体在支撑面上的放置或安装锚点；
- 目标姿态：保持原始旋转和尺度，在支撑平面内进行平移；
- 文本来源：train/val/test 统一使用 Qwen3.7-Max 多模态 API；
- 最终样本状态：`generation_status = complete`。

HAP 数据集负责几何合法性、结构化语义、文本—位置一致性和相机—GT 对齐。SAGE/VLM 等上游模块负责场景规划、物体选择、功能合理性和场景分布管理。

## 2. 两阶段总体架构

数据生成沿用 `generate_data.py --phase 1/2/all` 的两阶段框架。

```text
Phase 1：几何与结构化监督生成
  场景与资产加载
  -> 房间级 split
  -> 支撑关系与放置锚点
  -> 逐步场景补全轨迹
  -> 原始位姿与平移增强候选
  -> 支撑边界、房间边界与 SAT 验证
  -> 候选位姿级 F-focus 大视角轨道增强
  -> before / after / object RGB
  -> 3D 支撑平面高斯与合法区域
  -> 相机对齐 GT 热力图
  -> instruction_spec
  -> metadata.pending.jsonl

Phase 2：自然语言生成
  pending 记录
  -> Qwen3.7-Max 结构化改写
  -> 关系、引用和格式校验
  -> metadata.jsonl
```

Phase 1 产生可复现的几何、图像、GT 和文本结构。Phase 2 将文本结构转换为自然英文。两个阶段通过 `sample_id` 和 `instruction_spec` 对齐。

## 3. 输入与坐标约定

输入路径：

```text
D:\3D-Dataset\dataset-ssr3dfront\scenes
D:\3D-Dataset\3D-FUTURE-model
```

输入规模：

- 14,992 个场景 JSON；
- 39,136 个 3D-FUTURE 模型目录。

统一坐标约定：

```text
World: +X right, +Y up, +Z forward
World unit: meter
Quaternion: [x, y, z, w]
Image: u right, v down, origin at top-left
Matrix storage: row-major
```

场景构建读取：

- 房间地面、墙面与天花板；
- 家具 mesh、位置、旋转和尺度；
- 实例 ID、资产 ID、类别和外观描述；
- 物体支撑关系；
- 地板、桌面、柜面、床面和天花板支撑区域。

## 4. 房间级数据划分

场景名称与固定随机种子 `42` 通过 SHA-256 形成稳定哈希值 `u∈[0,1)`，再进行房间级划分：

```text
train 80% / val 10% / test 10%
```

`u<0.8` 对应 train，`0.8≤u<0.9` 对应 val，`u≥0.9` 对应 test。该映射只取决于 `seed + scene_name`，因此完整生成、`--max-scenes` 标定和断点续跑对同一房间保持相同 split。同一房间产生的轨迹步骤、原始位姿、平移增强和相机增强继承相同 split。`splits/train_scenes.txt`、`val_scenes.txt` 和 `test_scenes.txt` 保存本次运行处理的房间清单。

## 5. 逐步场景补全

场景加载后保留有效物体数至少为 2 的场景。系统在支撑 DAG 中反复构造当前叶子集合，并以稳定随机种子从叶子中选择剔除目标。只有当一个支撑物的全部上层对象已经进入剔除集合后，该支撑物才成为可剔除叶子，因此初始 `before` 不包含失去支撑的悬空对象。剔除数量上限为 `scene_object_count - 2`，保证初始 `before` 至少包含 2 个物体。剔除集合随后按父物体优先的支撑拓扑和 XZ footprint 顺序逐个恢复。当前轨迹至少包含 2 个剔除目标，因此可生成轨迹的场景实际包含至少 4 个有效物体。

示例：

```text
S0：沙发、茶几、椅子、落地灯处于缺失状态
S1：加入沙发
S2：加入茶几
S3：加入椅子
S4：加入落地灯
```

第 `i` 步生成：

- `before`：早期目标已经恢复，当前目标与后续目标处于缺失状态；
- `after`：在 `before` 基础上加入当前目标；
- `object RGB`：当前目标参考图；
- `trajectory`：轨迹 ID、步骤索引、已恢复对象和后续对象。

轨迹 metadata：

```json
{
  "trajectory_id": "scene_000001_trajectory_000",
  "step_index": 2,
  "total_steps": 5,
  "scene_object_count": 7,
  "initial_removed_object_ids": ["obj_0001", "obj_0002", "obj_0003"],
  "initial_remaining_object_count": 4,
  "min_remaining_object_count": 2,
  "placed_before_object_ids": ["obj_0001", "obj_0002"],
  "remaining_after_object_ids": [],
  "order": "support_dag_footprint_desc"
}
```

## 6. 支撑关系与放置锚点

每个目标建立支撑类型、支撑面和放置锚点。

| 目标示例 | `support.type` | 支撑平面 |
| --- | --- | --- |
| 沙发、桌子、落地灯 | `floor` | 地板 |
| 书、杯子、摆件 | `object_surface` | 桌面、柜面或床面 |
| 吸顶灯、吊灯 | `ceiling` | 天花板 |

支撑类型按以下顺序判定：

1. 目标底部位于地面接触容差内时判定为 `floor`；
2. 目标顶部位于天花板接触容差内时判定为 `ceiling`；
3. 其余目标原点高于地面时判定为 `object_surface`，并在目标 footprint 下方选择顶部最高的承载物体；

天花板高度与接触误差定义为：

```text
ceiling_y = floor_y + room_height
object_top_y = object_aabb_center_y + object_upper_height
ceiling_error = abs(object_top_y - ceiling_y)
ceiling = ceiling_error <= ceiling_contact_tolerance
```

当前 `ceiling_contact_tolerance = 0.08 m`。

通用 3D 支撑平面：

```text
Plane Π: n dot (X - P0) = 0
X(s,t) = P0 + s*e1 + t*e2
```

- `P0`：平面原点；
- `n`：平面法线；
- `e1/e2`：平面内正交切线；
- `(s,t)`：以米表示的平面局部坐标。

放置锚点定义：

| 支撑类型 | 锚点 |
| --- | --- |
| 地板 | 目标底部支撑中心 |
| 物体表面 | 目标底部接触中心 |
| 天花板 | 目标与天花板的连接点 |

物体原点由锚点和固定偏移恢复：

```text
object_origin = placement_anchor + anchor_to_object_offset
```

## 7. 平移增强

候选位姿集合由 1 个原始位姿和最多 8 个支撑平面内的平移位姿组成。目标旋转、尺度、资产和 `anchor_to_object_offset` 保持固定。每个目标最多执行 320 次确定性采样尝试，以收集满足几何约束和最小间隔的增强位置。

### 7.1 原始位姿

原始位姿记录：

```json
{
  "is_original_pose": true,
  "type": "none",
  "translation_world_xyz": [0.0, 0.0, 0.0],
  "translation_distance_m": 0.0,
  "rotation_changed": false
}
```

原始位姿进入完整的支撑、边界、SAT、相机、GT 和文本流程。

### 7.2 靠墙物体

系统根据目标 footprint 到墙段的距离识别原墙。靠墙增强保持原始旋转和墙面法向距离，沿墙切线方向采样新锚点。

```text
P_new = P_original + delta * wall_tangent
```

采样区间结合墙段长度和目标沿墙方向的半投影长度。角落物体使用与角落边界相容的局部采样区间。

### 7.3 非靠墙物体

非靠墙物体在整个合法支撑区域内采样新的 `(s,t)`。候选满足：

- 与原始位置达到配置的最小平移距离；
- 与同一目标的其他增强位置达到配置的最小间隔；
- 支撑、边界和 SAT 状态全部有效；
- 位置能够形成明确的 `instruction_spec`。

最小距离用于样本去重。每个通过候选独立生成 `after`、文本结构、VLM 文本和 GT。

### 7.4 各类支撑面上的平移

- 地板目标沿地板局部 `e1/e2` 平移；
- 桌面目标沿桌面局部 `e1/e2` 平移并保持接触高度；
- 天花板目标沿天花板局部 `e1/e2` 平移并保持悬挂偏移。

## 8. SAT 保守几何验证

每个目标按原始旋转建立保守 footprint 或体素模板。候选通过平移模板完成单阶段验证。

有效候选满足：

```text
support_contained = true
room_contained = true
sat_collision_free = true
support_contact_valid = true
movement_rule_valid = true
```

验证内容：

1. 目标接触 footprint 位于支撑区域；
2. 目标保守体积位于房间和安装边界；
3. 目标与障碍物的法向/高度范围发生交叠时执行切平面 SAT；
4. 目标与场景物体保持 `collision_free`；
5. 锚点与支撑面保持接触；
6. 地板上贴墙目标保持在原墙移动带中。

几何验证结果写入 `geometry` metadata。Isaac Sim 用于抽样审计和下游物理实验。

## 9. 相机与图像生成

每个候选位姿独立建立最多两组 F-focus 增强透视相机。放置后目标网格的包围盒中心形成构图参考点，再加入最大 `0.05` 倍房间跨度的稳定随机水平偏移。相机从不同轨道位置逐个采样，第二个有效相机与全部已接受相机相对于目标中心的三维观察方向夹角至少为 `60°`。达到有效视角需求量后立即停止；单个候选位姿的安全失败阈值由 `ceil(variants_per_pose × failure_budget_multiplier)` 计算，当前为 `2 × 2 = 4`。达到阈值后处理下一个候选，并由 split 目标计数持续补采。相机二分求解满足条件的最远距离：房间三维 AABB 覆盖率至少为 `1.15`，并且地面 AABB 的 `(xmin,zmin)-(xmax,zmax)` 或 `(xmax,zmin)-(xmin,zmax)` 至少一对顶点投影后同时超出屏幕边界 `0.02` 倍图像尺寸。焦距缩放后重新求解距离。

推荐配置：

```yaml
support:
  room_height: 2.8
  contact_tolerance: 0.08
  ceiling_contact_tolerance: 0.08
  wall_distance: 0.25

camera:
  projection: perspective
  image_size: 512
  variants_per_pose: 2
  position_mode: candidate_focus_large_orbit
  min_view_angle_degrees: 60.0
  failure_budget_multiplier: 2.0
  room_bbox_coverage_ratio: 1.15
  focus_jitter_ratio: 0.05
  room_diagonal_margin_ratio: 0.02
  rotation_jitter:
    yaw_deg: [-8.0, 8.0]
    pitch_deg: [-5.0, 5.0]
    roll_deg: [-2.0, 2.0]
  zoom_jitter:
    factor: [0.9, 1.1]
```

焦距增强：

```text
fx_aug = zoom_factor * fx_base
fy_aug = zoom_factor * fy_base
cx = cy = 255.5
```

每个候选位姿独立渲染对应视角的 `before RGB`、`before depth`、实例 first-hit 分割和 `after RGB`，并投影 GT。同一条样本的 `before`、`after` 和 GT 使用相同的相机内外参。每次视角采样执行房间 AABB 构图、锚点在画面内、支撑面 depth first-hit、目标锚点无遮挡、支撑实例可见和关系参考实例可见检查；通过后才形成样本。metadata 记录请求聚焦点、实际聚焦点、相对上一有效视角的夹角、最小夹角和采样尝试编号。

正式样本保存：

- 512×512 `before RGB`；
- 512×512 `after RGB`；
- 384×384 `object RGB`。

## 10. 3D 支撑平面高斯

对于接受锚点在支撑平面中的局部坐标 `(s0,t0)`，生成二维高斯：

```text
G(s,t) = exp(-((s-s0)^2 + (t-t0)^2) / (2*sigma_m^2))
```

高斯采用真实米制截断直径：

```text
heatmap_resolution = 512
radius_m = 1.0
diameter_m = 2 * radius_m = 2.0
truncate_sigma = 3
sigma_m = radius_m / truncate_sigma = 0.333333
```

令 `r_m = sqrt((s-s0)^2 + (t-t0)^2)`。当 `r_m > radius_m` 时高斯值为零。图像像素仅用于相机射线采样，GT 尺寸由支撑平面中的米制距离决定。

世界支撑平面碰撞有效区域：

```text
M_collision = M_room_containment AND M_SAT
H_plane = G * M_collision
```

目标 footprint 通过房间包含和 SAT 决定碰撞可行区域。支撑解析负责确定高斯所在平面、候选生成和中心锚点验收，其 `support_contained`、`support_contact_valid` 与运动关系规则不形成图像掩码。`H_plane` 使用 `max = 1` 归一化，与加权 BCE 训练目标一致。

## 11. 相机对齐 GT 投影

相机图像中的每个像素 `(u,v)` 产生一条世界射线。射线与当前目标支撑平面相交后得到交点 `Q`。支撑平面使用 64×64 网格执行固定旋转目标的 SAT 验证；查询点所在网格单元的四个角均通过 SAT 时，碰撞 mask 才标记为有效。

```python
ray = camera.pixel_to_ray(u, v)
q = intersect_plane(ray, support_plane)

if q is not None and support_valid(q) and visible_from_camera(q):
    s, t = support_plane.world_to_local(q)
    camera_heatmap[v, u] = gaussian_metric(s, t) * conservative_sat_cell(s, t)
else:
    camera_heatmap[v, u] = 0
```

`visible_from_camera` 使用完整 `before` 场景的 depth first-hit 距离执行可见性门控。最终 GT 为米制高斯、房间包含/SAT 碰撞 mask 与 depth first-hit mask 的交集。目标锚点投影深度与场景 first-hit 深度的误差位于 `visibility_tolerance_m` 内时，`target_anchor_unoccluded=true`；其他物体先命中射线时，该候选进入 `occlusion_retry`。支撑解析结果不作为额外图像掩码。

相机热力图按最大值归一化，并保存为 512×512 uint8 PNG。透视投影自然产生随视角、距离和支撑面方向变化的高斯形状。

## 12. Phase 1 文本结构

Phase 1 对 `before` 场景执行实例 first-hit 分割，统计每个几何实例在当前相机中的无遮挡像素数。可见像素数不少于 64 的对象进入关系候选集合，Phase 1 再从最终锚点、支撑关系、当前相机和该候选集合生成 `instruction_spec`。物体表面支撑实例同样满足该可见性阈值。

```json
{
  "target": {
    "instance_id": "chair_003",
    "category": "chair",
    "attributes": ["brown", "wooden"]
  },
  "support": {
    "relation": "on",
    "type": "floor",
    "reference_id": "room_floor"
  },
  "relations": [
    {
      "type": "near",
      "reference_id": "desk_001",
      "reference_category": "desk",
      "frame": "world",
      "confidence": 0.93
    },
    {
      "type": "right_of",
      "reference_id": "sofa_002",
      "reference_category": "sofa",
      "frame": "camera",
      "confidence": 0.88
    }
  ],
  "room_region": "near_wall",
  "mentioned_reference_ids": ["room_floor", "desk_001", "sofa_002"],
  "forbidden_reference_ids": ["future_object_004"],
  "visible_reference_ids": ["desk_001", "sofa_002"]
}
```

结构生成规则：

- `support` 表达目标与支撑面的关系；
- `relations` 选择具有充分几何 margin 的一到两个空间关系；
- `frame = world` 表示世界关系；
- `frame = camera` 表示当前视角下的左右关系；
- `mentioned_reference_ids` 来自支撑引用和 `before` 中具有至少 64 个 first-hit 像素的对象；
- `visible_reference_ids` 记录通过实例可见性门控的对象；
- `forbidden_reference_ids` 记录后续轨迹对象；
- `confidence` 记录关系判定稳定性。

Phase 1 成功记录写入 `metadata.pending.jsonl`，状态为：

```json
{
  "generation_status": "text_pending",
  "instruction_spec": {},
  "text": {
    "status": "pending",
    "instruction": null,
    "source": null,
    "model": null
  }
}
```

## 13. Phase 2 VLM 文本

Phase 2 读取 `text_pending` 记录并向 Qwen API 提供：

1. `before RGB`；
2. `after RGB`；
3. `object RGB`；
4. `instruction_spec`；
5. 允许与受限引用实例集合。

正式模型：

```text
qwen3.7-max-2026-06-08
```

API 将结构化事实改写成自然英文，并返回结构化结果：

```json
{
  "instruction": "Please place the brown wooden chair on the floor near the desk and to the right of the sofa.",
  "expressed_relations": [
    ["near", "desk_001"],
    ["right_of", "sofa_002"]
  ],
  "mentioned_reference_ids": ["desk_001", "sofa_002"]
}
```

文本验证规则：

- 指令以 `Please place ...` 开头；
- 指令长度小于等于 80 词；
- `expressed_relations` 覆盖 `instruction_spec.relations`；
- `mentioned_reference_ids` 属于允许集合；
- 指令使用英文空间描述；
- 指令内容对应当前 `before`、`after` 和 GT。

验证成功记录写入最终 `metadata.jsonl`：

```json
{
  "generation_status": "complete",
  "text": {
    "status": "valid",
    "source": "vlm_api",
    "model": "qwen3.7-max-2026-06-08",
    "prompt_version": "placement_structure_v1"
  }
}
```

需要再次调用 API 的记录写入 `metadata.retry.jsonl`。缓存键：

```text
model:prompt_version:scene_id:target_id:augmentation_id:camera_id
```

Phase 1 建立 geometry-ready 候选余量。Phase 2 从 `complete` 记录中按 split 汇总 80K/10K/10K 最终样本。

## 14. 保存目录

```text
heatmap_data/
├── manifest.json
├── splits/
│   ├── train_scenes.txt
│   ├── val_scenes.txt
│   └── test_scenes.txt
├── train/
│   ├── metadata.pending.jsonl
│   ├── metadata.jsonl
│   ├── metadata.retry.jsonl
│   └── scene_000001/
│       ├── before_images/
│       ├── after_images/
│       ├── object_images/
│       ├── heatmaps/
│       └── valid_masks/
├── val/
│   ├── metadata.pending.jsonl
│   ├── metadata.jsonl
│   └── ...
├── test/
│   ├── metadata.pending.jsonl
│   ├── metadata.jsonl
│   └── ...
├── cache/
│   └── vlm_desc_cache.json
└── logs/
```

| 内容 | 格式 |
| --- | --- |
| before / after | 512×512 RGB PNG |
| object | 384×384 RGB PNG |
| GT 热力图 | 512×512 uint8 PNG，范围 0–255 |
| 相机合法位置 mask | 512×512 二值 PNG |
| Phase 1 索引 | `metadata.pending.jsonl` |
| Phase 2 最终索引 | `metadata.jsonl` |
| Phase 2 重试索引 | `metadata.retry.jsonl` |
| 全局配置 | `manifest.json` |

## 15. 全局 manifest

```json
{
  "schema_version": "2.1",
  "dataset_name": "HAP-100K",
  "target_samples": {
    "train": 80000,
    "val": 10000,
    "test": 10000
  },
  "image": {
    "scene_resolution_hw": [512, 512],
    "object_resolution_hw": [384, 384],
    "heatmap_resolution_hw": [512, 512],
    "color_space": "RGB"
  },
  "heatmap": {
    "coordinate_space": "camera_image",
    "source": "projected_3d_support_plane",
    "diameter_m": 2.0,
    "radius_m": 1.0,
    "sigma_m": 0.333333,
    "truncate_sigma": 3.0,
    "diameter_definition": "support_plane_metric_cutoff",
    "mask_application": "collision_and_depth_first",
    "support_parser_mask": "none",
    "valid_mask_usage": "heatmap_intersection",
    "normalization": "max",
    "storage": "uint8_png"
  },
  "camera": {
    "projection": "perspective",
    "variants_per_pose": 2,
    "position_mode": "candidate_focus_large_orbit",
    "focus_target": "candidate_bounds_center",
    "min_view_angle_degrees": 60.0,
    "sampling_policy": "stream_until_variants_or_failure_limit",
    "failure_budget_multiplier": 2.0,
    "max_failed_view_samples_per_pose": 4,
    "dataset_top_up_to_split_target": true,
    "room_bbox_coverage_ratio": 1.15,
    "focus_jitter_ratio": 0.05,
    "room_diagonal_margin_ratio": 0.02,
    "room_floor_aabb_diagonal_outside_required": true,
    "yaw_jitter_deg": [-8.0, 8.0],
    "pitch_jitter_deg": [-5.0, 5.0],
    "roll_jitter_deg": [-2.0, 2.0],
    "zoom_factor": [0.9, 1.1]
  },
  "augmentation": {
    "object_rotation": "fixed",
    "object_translation": true,
    "floor_objects_adjacent_to_wall": "translate_along_original_wall",
    "collision_check": "conservative_sat"
  },
  "support": {
    "enabled_types": ["floor", "object_surface", "ceiling"],
    "classification_order": ["floor", "ceiling", "object_surface"],
    "ceiling_height_definition": "floor_y_plus_room_height",
    "ceiling_contact_definition": "aabb_center_y_plus_upper_height",
    "ceiling_contact_tolerance_m": 0.08,
    "object_surface_definition": "target_above_floor_with_highest_support_below_footprint"
  },
  "visibility": {
    "method": "exact_mesh_first_hit"
  },
  "split_policy": {
    "unit": "scene",
    "room_disjoint": true,
    "assignment": "stable_scene_hash",
    "seed": 42
  },
  "text": {
    "source": "vlm_api",
    "model": "qwen3.7-max-2026-06-08",
    "generation": "phase2_structured_verbalization",
    "prompt_version": "placement_structure_v1",
    "required_prefix": "Please place"
  },
  "responsibility": {
    "hap": [
      "geometry_validity",
      "semantic_position_alignment",
      "camera_gt_alignment"
    ],
    "upstream": [
      "scene_planning",
      "object_selection",
      "global_functional_plausibility",
      "scene_distribution"
    ]
  }
}
```

## 16. 每样本 metadata

`metadata.jsonl` 每行保存一条最终记录。矩阵字段在生成时写入真实相机参数。

```json
{
  "schema_version": "2.1",
  "sample_id": "scene_000001_obj_0003_aug_001_cam_000",
  "generation_status": "complete",
  "split": "train",
  "scene_name": "scene_000001",
  "paths": {
    "before_rgb": "scene_000001/before_images/obj_0003_aug_001_cam_000.png",
    "after_rgb": "scene_000001/after_images/obj_0003_aug_001_cam_000.png",
    "object_rgb": "scene_000001/object_images/obj_0003.png",
    "heatmap": "scene_000001/heatmaps/obj_0003_aug_001_cam_000.png",
    "valid_mask": "scene_000001/valid_masks/obj_0003_aug_001_cam_000.png"
  },
  "instruction_spec": {
    "target": {
      "instance_id": "obj_0003",
      "category": "cabinet",
      "attributes": []
    },
    "support": {
      "relation": "on",
      "type": "floor",
      "reference_id": "room_floor"
    },
    "relations": [
      {
        "type": "near",
        "reference_id": "sofa_002",
        "reference_category": "sofa",
        "frame": "world",
        "confidence": 0.91
      },
      {
        "type": "against",
        "reference_id": "wall_002",
        "reference_category": "wall",
        "frame": "world",
        "confidence": 0.96
      }
    ],
    "mentioned_reference_ids": ["sofa_002", "wall_002"],
    "forbidden_reference_ids": []
  },
  "text": {
    "instruction": "Please place the cabinet on the floor against the wall near the sofa.",
    "source": "vlm_api",
    "model": "qwen3.7-max-2026-06-08",
    "prompt_version": "placement_structure_v1",
    "status": "valid",
    "cache_key": "qwen3.7-max-2026-06-08:placement_structure_v1:scene_000001:obj_0003:aug_001:cam_000"
  },
  "target": {
    "instance_id": 3,
    "geom_name": "obj_0003",
    "jid": "asset-id",
    "model_id": "asset-id",
    "category": "cabinet",
    "size_xyz": [1.2, 1.8, 0.5],
    "rotation_xyzw": [0.0, 0.7071, 0.0, 0.7071],
    "original_object_origin_xyz": [1.4, 0.0, 2.1],
    "final_object_origin_xyz": [2.0, 0.0, 2.1],
    "original_anchor_world_xyz": [1.4, 0.0, 2.1],
    "final_anchor_world_xyz": [2.0, 0.0, 2.1],
    "anchor_to_object_offset_xyz": [0.0, 0.0, 0.0]
  },
  "support": {
    "type": "floor",
    "support_object_id": null,
    "surface_id": "room_floor",
    "plane_origin_world_xyz": [0.0, 0.0, 0.0],
    "plane_normal_world_xyz": [0.0, 1.0, 0.0],
    "plane_e1_world_xyz": [1.0, 0.0, 0.0],
    "plane_e2_world_xyz": [0.0, 0.0, 1.0]
  },
  "augmentation": {
    "is_original_pose": false,
    "type": "wall_translation",
    "parent_sample_id": "scene_000001_obj_0003_original",
    "translation_world_xyz": [0.6, 0.0, 0.0],
    "translation_distance_m": 0.6,
    "rotation_changed": false,
    "wall_segment_id": 2,
    "wall_tangent_xz": [1.0, 0.0],
    "wall_normal_xz": [0.0, 1.0],
    "original_wall_distance_m": 0.12
  },
  "geometry": {
    "support_contained": true,
    "room_contained": true,
    "sat_collision_free": true,
    "support_contact_valid": true,
    "conservative_geometry": true
  },
  "camera": {
    "camera_id": "cam_000",
    "projection": "perspective",
    "width": 512,
    "height": 512,
    "position_world_xyz": [4.2, 5.1, 6.7],
    "rotation_xyzw": [0.12, 0.31, 0.04, 0.94],
    "intrinsics": [
      [477.0, 0.0, 255.5],
      [0.0, 477.0, 255.5],
      [0.0, 0.0, 1.0]
    ],
    "camera_to_world": [],
    "world_to_camera": [],
    "augmentation": {
      "yaw_delta_deg": 4.2,
      "pitch_delta_deg": -2.1,
      "roll_delta_deg": 0.0,
      "zoom_factor": 1.05
    },
    "framing": {
      "mode": "candidate_focus_large_orbit",
      "focus_world_xyz": [2.0, 1.4, 2.0],
      "requested_focus_world_xyz": [2.0, 1.4, 2.0],
      "focus_offset_world_xyz": [0.04, 0.0, -0.03],
      "view_angle_from_previous_deg": 72.4,
      "minimum_view_angle_deg": 60.0,
      "sampling_attempt_index": 1,
      "camera_distance_m": 4.1,
      "room_bbox_coverage_ratio": 1.15,
      "room_bbox_uv": [-18.2, -6.4, 534.8, 497.1],
      "room_bbox_exceeds_image": true,
      "room_aabb_diagonal_outside": true,
      "room_aabb_diagonal_outside_margin_px": 10.24,
      "room_aabb_outside_diagonal_indices": [0, 2],
      "room_aabb_diagonal_uv": [[-18.2, 184.6], [534.8, 497.1]]
    }
  },
  "heatmap": {
    "coordinate_space": "camera_image",
    "source_space": "3d_support_plane",
    "resolution_hw": [512, 512],
    "projected_peak_uv": [276.8, 352.4],
    "projected_depth_m": 5.3,
    "diameter_m": 2.0,
    "radius_m": 1.0,
    "sigma_world_m": 0.333333,
    "truncate_sigma": 3.0,
    "diameter_definition": "support_plane_metric_cutoff",
    "mask_application": "collision_and_depth_first",
    "support_parser_mask": "none",
    "valid_mask_usage": "heatmap_intersection",
    "normalization": "max",
    "peak_value": 1.0,
    "visible": true
  },
  "trajectory": {
    "trajectory_id": "scene_000001_trajectory_000",
    "step_index": 2,
    "total_steps": 5,
    "scene_object_count": 7,
    "initial_removed_object_ids": ["obj_0001", "obj_0002", "obj_0003"],
    "initial_remaining_object_count": 4,
    "min_remaining_object_count": 2,
    "placed_before_object_ids": ["obj_0001", "obj_0002"],
    "remaining_after_object_ids": [],
    "order": "support_dag_footprint_desc"
  },
  "scene_state": {
    "scene_ref": "scenes/scene_000001.json",
    "scene_sha256": "...",
    "coordinate_frame": "world",
    "linear_unit": "meter",
    "before": {
      "visible_object_ids": ["obj_0000", "obj_0001", "obj_0002"],
      "excluded_object_ids": ["obj_0003"]
    },
    "after": {
      "visible_object_ids": ["obj_0000", "obj_0001", "obj_0002", "obj_0003"],
      "added_object_id": "obj_0003"
    }
  },
  "scene_edit": {
    "operation": "add_object",
    "source_state": "before",
    "result_state": "after",
    "object": {
      "instance_id": 3,
      "geom_name": "obj_0003",
      "jid": "asset-id",
      "model_id": "asset-id",
      "asset_relative_path": "asset-id/normalized_model.glb",
      "asset_root": "/mnt/d/3D-Dataset/3D-FUTURE-model",
      "transform_order": ["scale", "rotate", "translate"],
      "scale_xyz": [1.0, 1.0, 1.0],
      "rotation_xyzw": [0.0, 0.7071, 0.0, 0.7071],
      "translation_xyz": [2.0, 0.0, 2.1]
    }
  },
  "validation": {
    "target_anchor_in_frame": true,
    "support_visible": true,
    "target_anchor_unoccluded": true,
    "anchor_scene_depth_m": 5.28,
    "anchor_depth_error_m": 0.02,
    "visibility_method": "depth_first_hit",
    "heatmap_nonempty": true,
    "projection_roundtrip_error_m": 0.004,
    "heatmap_peak_error_px": 0.7,
    "vlm_contract_valid": true
  },
  "provenance": {
    "scene_json": "/mnt/d/3D-Dataset/dataset-ssr3dfront/scenes/scene_000001.json",
    "scene_ref": "scenes/scene_000001.json",
    "scene_sha256": "...",
    "model_root": "/mnt/d/3D-Dataset/3D-FUTURE-model",
    "generator_version": "hap_dataset_v2.1",
    "random_seed": 42
  }
}
```

## 17. 状态、计数与恢复

样本状态机：

```text
candidate
-> geometry_ready
-> text_pending
-> complete
```

重试状态：

```text
geometry_retry
camera_retry
render_retry
heatmap_retry
text_retry
```

Phase 1 完成几何、相机、渲染、GT 和结构校验后写入 pending JSONL。Phase 2 完成文本校验后写入最终 JSONL。`complete` 记录构成最终 100K。

每个 split 维护：

```text
attempted_candidates
geometry_ready
geometry_rejected
camera_retry
render_retry
heatmap_retry
instruction_spec_retry
text_pending
text_retry
complete
```

样本文件采用临时文件、完整性校验和原子重命名。VLM 缓存、已完成 sample ID、split 计数器和随机状态定期持久化，实现两个阶段的断点恢复。

## 18. 自动质量检查

### 18.1 坐标闭环

```text
世界锚点
-> 相机投影像素
-> 像素射线与支撑面求交
-> 恢复世界锚点
```

记录 `projection_roundtrip_error_m`。

### 18.2 GT峰值

相机热力图峰值与锚点投影像素对应，记录 `heatmap_peak_error_px`。

### 18.3 几何抽检

对热力图有效区域中的反投影锚点执行支撑包含和 SAT 复核，记录通过率。

### 18.4 可见性

first-hit 距离验证热力图有效区域与当前支撑平面的可见部分一致。实例 first-hit 分割验证每个辅助关系引用具有至少 64 个无遮挡像素，并在 metadata 中记录 `relation_reference_visible_pixels` 与 `relation_references_visible`。

### 18.5 Split

train/val/test 的 `scene_name` 集合保持两两独立。

### 18.6 文本

正式记录满足：

- `text.source = vlm_api`；
- `text.status = valid`；
- `instruction` 以 `Please place` 开头；
- `expressed_relations` 覆盖结构化关系；
- 引用实例来自允许集合；
- 文本、结构、目标锚点和 GT 对应。

## 19. 生产规模与1K标定

RTX 4090、每个候选位姿最多两个大轨道视角、Qwen API 并发 8 的生产预算：

- 流水线运行时间：约 2–4 天；
- 本地存储：约 20–50 GB；
- API 图片上传流量：约 15–40 GB。

正式生产前生成 1,000 条 `complete` 样本，记录：

- 几何候选接受率；
- SAT 平均耗时；
- RGB 渲染平均耗时；
- 支撑平面投影平均耗时；
- API 平均延迟和 P95 延迟；
- API 重试率；
- 单样本平均文件大小。

最终时间估算：

```text
T_100K = 100 * T_1K
```

## 20. 实施模块

生成系统由以下模块组成：

```text
generate_data.py
data_generator.py
components/
  scene_builder.py
  support_resolver.py
  placement_anchor.py
  translation_augmenter.py
  conservative_sat.py
  perspective_renderer.py
  support_plane_heatmap.py
  camera_projector.py
  relation_structurer.py
  vlm_client.py
  sample_saver.py
```

职责划分：

| 模块 | 职责 |
| --- | --- |
| `scene_builder` | 场景、资产和房间结构 |
| `support_resolver` | 支撑对象、支撑类型和支撑区域 |
| `placement_anchor` | 锚点与物体原点变换 |
| `translation_augmenter` | 原始位姿与支撑平面平移候选 |
| `conservative_sat` | 支撑、边界和碰撞验证 |
| `perspective_renderer` | 基础相机、相机增强和 RGB |
| `support_plane_heatmap` | 3D 平面高斯与合法区域 |
| `camera_projector` | 射线、平面交点、first-hit 和相机 GT |
| `relation_structurer` | `instruction_spec` |
| `vlm_client` | Phase 2 结构化语言生成与缓存 |
| `sample_saver` | PNG、JSONL、manifest 和原子落盘 |

实现顺序：

```text
支撑面与锚点
-> SAT与平移增强
-> 透视相机与RGB
-> 支撑平面高斯与投影
-> instruction_spec
-> Phase 2 VLM
-> JSONL与质量检查
-> 1K标定
-> 100K生产
```
