# HAP 语义热力图放置系统

## 1. 系统目标

HAP 将语言放置条件映射为与当前相机视角对齐的二维语义热力图，再由确定性几何和物理模拟完成可执行位姿验证。系统主线为：

```text
语义热力图
  -> 米制支撑平面候选
  -> 房间边界与 SAT 碰撞约束
  -> 相机 depth first-hit 可见性
  -> release pose
  -> 物理模拟与最终稳定姿态
```

模型负责语义排序，几何模块负责合法性，物理后端负责稳定性与最终状态。

## 2. HAP-100K 两阶段数据流程

### Phase 1：几何、图像和结构化监督

1. 加载 3D-FRONT 场景与 3D-FUTURE 网格；
2. 过滤有效物体少于 2 个的场景；
3. 从支撑 DAG 当前叶子中稳定随机选择剔除目标；
4. 按父物体优先的拓扑顺序逐个恢复目标，构造 `before → after` 轨迹；
5. 为原始位姿及固定旋转的平移增强位姿生成几何监督；
6. 为每个候选位姿建立候选中心 F-focus 透视相机；
7. 渲染 `before RGB`、`before depth`、实例 first-hit 分割与 `after RGB`；
8. 在三维支撑平面生成米制高斯并投影到相机图像；
9. 写入 `instruction_spec` 与 `metadata.pending.jsonl`。

### Phase 2：自然语言生成

Qwen3.7-Max API 读取 `before`、`after`、目标图像与 `instruction_spec`，生成对应英文指令。结构化关系、实例引用与格式校验通过后写入 `metadata.jsonl`。

## 3. 支撑类型

生成目标使用三类支撑：

| 判定顺序 | 类型 | 判定规则 |
| --- | --- | --- |
| 1 | `floor` | 目标底部位于地面接触容差内 |
| 2 | `ceiling` | 目标顶部与天花板高度误差位于配置容差内 |
| 3 | `object_surface` | 目标高于地面，并在 footprint 下方存在承载物体 |

天花板规则为：

```text
ceiling_y = floor_y + room_height
object_top_y = object_aabb_center_y + object_upper_height
ceiling_error = abs(object_top_y - ceiling_y)
ceiling = ceiling_error <= ceiling_contact_tolerance
```

生产配置使用 `ceiling_contact_tolerance = 0.08 m`。`object_surface` 从目标 footprint 下方选择顶部最高的承载实例，从而建立支撑 DAG 和局部支撑平面。

## 4. 几何有效的平移增强

目标资产、尺度和旋转保持固定。每个目标包含一个原始位姿和最多 8 个增强位姿：

- 地板上贴墙目标沿原墙切线移动，保持墙面法向距离；
- 其他地板目标在房间合法区域内平移；
- 桌面、柜面和床面目标在承载平面的局部 `(s,t)` 坐标中移动；
- 天花板目标在天花板局部 `(s,t)` 坐标中移动。

候选通过房间包含、支撑包含、固定旋转 SAT 碰撞以及最小位移间隔验证。热力图有效性网格为 64×64，每个 cell 使用四角逻辑与判定，形成保守碰撞 mask。

## 5. 候选位姿级大视角相机

每个候选位姿以放置后目标网格 AABB 中心为 F-focus 参考点，并加入最大 0.05 倍房间跨度的确定性水平偏移。相机从不同轨道位置逐个采样：

- 每个位姿需要 2 个有效视角；
- 后续视角与全部已接受视角的三维观察方向夹角至少为 60°；
- 房间三维 AABB 投影覆盖率至少为 1.15；
- 地面 AABB 至少一对对角顶点同时位于屏幕边界之外；
- 每次采样执行锚点入画、depth first-hit、支撑实例可见和关系实例可见验证。

采样达到有效视角需求量后立即停止。单个位姿的安全失败预算为：

```text
max_failed_views = ceil(variants_per_pose * failure_budget_multiplier)
```

当前 `variants_per_pose = 2`、`failure_budget_multiplier = 2`，因此失败预算为 4。达到预算后继续下一个候选，数据生成器按 split 目标数量持续补采。

## 6. 米制 GT 热力图

GT 定义在三维支撑平面，而不是固定像素半径中。令目标锚点在支撑平面的局部坐标为 `(s0,t0)`：

```text
r_m = sqrt((s-s0)^2 + (t-t0)^2)
G(s,t) = exp(-r_m^2 / (2*sigma_m^2))
```

生产参数为：

- 截断半径 `radius_m = 1.0 m`；
- `truncate_sigma = 3`；
- `sigma_m = radius_m / 3`；
- 图像和热力图分辨率 `512×512`。

相机射线与支撑平面求交得到每个像素对应的 `(s,t)`。最终监督为：

```text
GT = metric_gaussian
     * collision_valid_mask
     * depth_first_hit_mask
```

支撑解析 mask 不参与 GT。有效区域最大值归一化为 1，并以 uint8 PNG 保存。

## 7. 可见性和文本对齐

目标锚点投影必须位于画面内，并满足场景 depth 与支撑平面交点深度误差阈值。关系参考物通过 `before` 场景实例 first-hit 分割筛选，生产配置要求可见像素不少于 64。

因此同一条样本中的以下内容共享完全相同的相机内外参和候选位姿：

- `before RGB`；
- `after RGB`；
- GT 热力图；
- 合法区域 mask；
- `instruction_spec`；
- Phase 2 英文指令。

## 8. 数据规模与输出

目标规模为 100K：

| split | 最终样本数 | Phase 1 几何池 |
| --- | ---: | ---: |
| train | 80,000 | 88,000 |
| val | 10,000 | 11,000 |
| test | 10,000 | 11,000 |

Phase 1 主要输出：

```text
HAP-100K/
  manifest.json
  splits/
  scenes/
  train|val|test/
    before/
    after/
    object/
    heatmap/
    valid_mask/
    metadata.pending.jsonl
```

Phase 2 生成每个 split 的 `metadata.jsonl` 与重试记录。

实现入口见 `hap/script/pretreatment/generate_data.py`，完整字段定义见 `report/dataset_generation_pipeline.md`。
