# HAP 对比方法复现状态

更新日期：2026-07-29

## 1. 判定口径

本报告按以下口径记录复现状态：

- **已完成**：方法的完整推理链路已经实际运行，并产生该方法原生形式的输出，例如二维点、候选 4×4 位姿或带物体位姿的场景文件。
- **部分完成**：已经跑通单样本或部分任务模式并产生有效输出，但尚未覆盖完整 benchmark、全部任务模式或论文原生配置。
- **未复现**：只有源码、数据集或环境准备，尚无实际推理输出。
- 下载完成、源码 checkout、依赖安装和单元测试通过均不单独视为复现完成。
- 不引入自定义成功阈值或自定义评价指标；论文结果只使用上游项目发布的原生指标。

当前阶段以“完整流程能够输出位姿或场景”为最低目标，不强制要求先完成论文全部指标。

## 2. 状态总览

| 方法 | 当前状态 | 已有结果 | 仍缺少的工作 |
| --- | --- | --- | --- |
| RoboPoint / Where2Place | 已完成 8-bit 变体 | Where2Place 100 条推理及官方汇总，Accuracy = `0.4452326797` | 原生 FP16 13B 主结果尚未运行；RTX 4090 24 GB 难以直接承载 |
| Holodeck | 已完成 Qwen3.7-Max 适配版 | 完整生成一室场景 JSON、19 个物体位姿，并通过 AI2-THOR 加载和渲染 | 官方 OpenAI dated-model 文本生成未运行；不能把适配版称为 native/paper-exact Holodeck |
| AnyPlace | 部分完成 | stacking、inserting、vial-inserting 的官方低层位姿生成各跑通一个场景 | hanging 受官方发布数据缺文件阻塞；完整物理执行链和论文指标未运行 |
| PlaceIt3D | 部分完成 | 单样本原生模型推理并导出 `tx, ty, tz, rotation` | 完整 ScanNet benchmark、完整数据几何和官方 Docker 规则评测未运行 |
| LayoutVLM | 未复现 | 官方源码已 checkout | 尚未建立并运行 API、Blender Python、Rotated-IoU CUDA 完整流程；输出目录为空 |
| MetaSpatial | 未复现 | 官方源码和 `3d_layout_reasoning` 数据已准备 | 模型目录和输出目录为空；尚需训练或获得 checkpoint，并运行官方布局推理 |
| SAGE | 未复现 | 官方源码及确定性的 SAGE-10K 100 场景子集已准备 | 尚未启动官方模型服务、资产生成服务和 Isaac Sim 流程，无场景输出 |
| SceneSmith | 未复现 | 官方源码已 checkout | 模型、主要资产和输出均未准备完整；论文配置约需 45 GB 聚合显存 |
| OptiScene | 未复现且受阻 | 3D-SynthPlace 数据已下载 | 尚无已验证的官方仓库、checkpoint 和可运行推理链，不能声明官方复现 |
| LaviGen / LayoutGen | 未开始 | 本地已有论文 `docs/LayoutGen.pdf` | 尚未加入 baseline manifest，也没有源码 checkout、环境、模型或输出 |

MesaTask-10K 和 3D-SynthPlace 是数据集，不作为独立 baseline 方法统计。

## 3. 已产生的结果证据

### 3.1 RoboPoint / Where2Place

- 变体名称：`RoboPoint-8bit`
- 样本数：100
- 原始输出：`F:\outputs\HAP\baselines\robopoint\where2place-8bit.jsonl`
- 运行元数据：`F:\outputs\HAP\baselines\robopoint\where2place-8bit.jsonl.run.json`
- 使用上游 `summarize_vqa.py` 得到的官方 Accuracy：`0.44523267973856206`

该结果可以作为单独标注的量化变体，不能替代论文原生 FP16 13B 结果。

### 3.2 Holodeck-Qwen3.7-Max

- 输出目录：`F:\outputs\HAP\baselines\holodeck-qwen3.7-max\a_small_living_room_with_a_sof-2026-07-28-17-31-09-960266`
- 场景 JSON：`a_small_living_room_with_a_sof.json`
- AI2-THOR 渲染：`a_small_living_room_with_a_sof.png`
- 运行元数据：`a_small_living_room_with_a_sof.run.json`
- 验证结果：1 个房间、19 个物体；每个物体均包含 `assetId`、`position` 和 `rotation`。

官方示例 JSON 到 AI2-THOR 的原生加载与渲染也已通过：

`F:\outputs\HAP\baselines\holodeck\official-example-top-down.png`

当前完整文本生成结果必须标记为 `Holodeck-Qwen3.7-Max`。

### 3.3 AnyPlace

已使用官方设置输出候选相对位姿：

| 任务 | 场景数 | 输出 |
| --- | ---: | --- |
| stacking | 1 | 100 个有限 4×4 候选变换 |
| inserting | 1 | 100 个有限 4×4 候选变换 |
| vial-inserting | 1 | 200 个有限 4×4 候选变换 |
| hanging | 1 | 失败；官方发布包缺少 `scaledrack_0_points_3d.npy` |

结果根目录：`F:\outputs\HAP\baselines\anyplace`

这些结果证明低层 pose-generation 路径能够运行，但尚不等同于 AnyPlace 的完整物理执行和论文指标复现。

### 3.4 PlaceIt3D

- 单样本预测目录：`F:\outputs\HAP\baselines\placeit3d\native-smoke\native-smoke-worker1\result`
- 原生 HDF5 输出：`val_predictions.h5`
- 导出位姿：`val_predictions.json`
- 当前导出结果：

```json
{
  "entry_id": 0,
  "dataset_idx": -1,
  "tx": 0.6222711288292406,
  "ty": -1.9180913554067605,
  "tz": 0.658148443910122,
  "rotation": 0.0
}
```

该结果是单样本 native smoke，不代表完整 benchmark 已经完成。

## 4. 尚未产生输出的方法

以下目录目前没有有效推理产物：

- `F:\outputs\HAP\baselines\layoutvlm`
- `F:\outputs\HAP\baselines\metaspatial`
- `F:\outputs\HAP\baselines\scenesmith`
- SAGE 尚未建立结果目录。

OptiScene 只有约 38 GB 的 3D-SynthPlace 数据及 prompts，不存在可验证的模型输出。数据下载不能视为方法复现。

## 5. 建议执行顺序

1. **LayoutVLM**：与 HAP 的布局任务最接近，额外大模型下载较少，优先跑通原生 complete-scene 输出。
2. **LaviGen / LayoutGen**：先核查论文所指开源仓库和运行资源，再加入 baseline manifest；它与 LayoutVLM benchmark 和完整布局生成直接相关。
3. **SAGE 小规模官方流程**：使用已下载的 100 场景子集，但必须使用 `baselines/upstreams/sage`，不能把项目内修改版 `sage/` 当作 native SAGE。
4. **MetaSpatial**：确认是否存在可用 checkpoint；若官方未发布，则需要按官方训练流程训练后才能推理。
5. **SceneSmith**：受单卡显存和 gated 资产限制，放在后续硬件条件允许时处理。
6. **OptiScene**：等待并验证官方代码和 checkpoint；在此之前只保留为候选对比工作。

AnyPlace 和 PlaceIt3D 已证明能够输出位姿，后续工作主要是扩大任务与样本覆盖，因此优先级可低于完全没有输出的方法。

## 6. 报告命名规则

- `RoboPoint-8bit` 必须与原生 FP16 主结果分开。
- `Holodeck-Qwen3.7-Max` 必须与 native Holodeck 和 paper-exact Holodeck 分开。
- 对上游方法加入 HAP 的物理搜索、碰撞处理或位姿修正时，必须作为组合/适配消融单列，不能冒充上游原生结果。
- SAGE 的项目内修改版本只能命名为 `SAGE+HAP`，native SAGE 结果必须来自锁定的官方上游代码。
