# Adapter implementation notes

Every adapter must preserve the original upstream output before converting it
to `hap_baseline_output.schema.json`. Store both outputs so failures in parsing,
coordinate conversion, and physical execution can be separated.

## PlaceIt3D

- Native input: scene point cloud, asset representation, and language prompt.
- Native output: valid location mask, anchor mask, and rotation mask.
- HAP adapter: convert calibrated HAP geometry to a point cloud, retain all
  predicted valid locations, and evaluate both native mask quality and the final
  score-selected pose through the common executor.

## RoboPoint

- Native input: RGB image and normalized-coordinate point question.
- Native output: a set of image-space points.
- HAP adapter: use the unchanged GT instruction, parse every valid point, lift
  through the common first-hit camera geometry, and run score/order-independent
  geometric filtering. Do not give RoboPoint privileged depth in its prompt.

## AnyPlace

- Native input: RGB-D semantic proposal followed by local target/support point
  clouds.
- Native output: one or more precise relative placement transformations.
- HAP adapter: use the same RGB-D observation and target mesh; separately report
  failures from semantic proposal and local pose prediction.

## LayoutVLM

- Native track: run complete-scene generation with the same room boundary and
  asset inventory as HAP.
- Removed-object track: freeze all non-target poses and optimize only target
  translation/yaw. This requires an adapter change and must be named
  `LayoutVLM-adapted`.
- Evaluate upstream oriented-box feasibility and HAP mesh/bitset/Isaac metrics.

## MetaSpatial

- Run the official native benchmark first.
- Use it as the direct-coordinate/RL baseline and as a reference ablation for
  physics-aware reward shaping.
- Do not describe its scene-level reward as equivalent to HAP valid-region
  coverage unless the reward is explicitly replaced and retrained.

## SAGE

- Native baseline: run `baselines/upstreams/sage` with the official layout,
  object-composition, visual-critic, and physics-critic loop unchanged.
- Evaluate it only on zero-to-complete and final-pose/system tracks; SAGE does
  not emit a pixel-space placement heatmap.
- The repository's top-level `sage/` tree routes floor and on-object placement
  through HAP. Name that system `SAGE+HAP`, place it in the ours/hybrid section,
  and never mix its results into the native SAGE row.
- For paired comparison, use identical room/task prompts, asset policy, random
  seeds, model endpoints, critic budget, and physics acceptance thresholds.
- Report scene completion, semantic constraint satisfaction, collision/support
  validity, post-simulation stability, generation latency, model/API cost, and
  the number of critic iterations.

## SceneSmith

- Use only for zero-to-complete system evaluation.
- Start with the HSSD retrieval strategy to obtain a lightweight pipeline smoke
  test before enabling SAM3D, ArtVIP, and full material generation.
- Export the scene and pass it through the common collision, support, stability,
  prompt-faithfulness, latency, and cost evaluator.
- Its designer/critic/orchestrator loop is closed-loop and must not be mixed with
  one-shot layout baselines in the same unlabeled column.

## SceneReVis / Qwen

The implementation already lives in this repository. Preserve the raw tool call,
count invalid or unparsable calls as failures, and pass recovered poses through
the same physical executor.
