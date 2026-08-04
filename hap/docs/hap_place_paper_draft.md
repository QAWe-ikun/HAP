# HAP-Place: Fast Simulator-Ready Object Re-placement for Embodied AI

## Abstract

Embodied agents need large-scale scene data whose object arrangements are both
semantically meaningful and physically executable in the deployment simulator.
General-purpose VLMs can reason about placement intent, but direct coordinate
generation is often imprecise. Physics-first construction can provide valid
poses, but iterative test-time search is expensive and can fail under a fixed
budget. We propose HAP-Place, an amortized placement tool that combines a dense
demonstration-aligned response field with deterministic geometric release
reasoning and simulator-native drop-and-settle. HAP-Place predicts a dense 2D
placement heatmap in one neural forward pass. It examines heatmap locations in
descending score order, lifts each location to its first visible surface hit,
and tests a fixed release pose against conservative bitset occupancy. The first
feasible candidate is released directly in the target downstream simulator.
This avoids global simulation search and any intermediate-simulator conversion.
The same tool boundary can be called by an agentic scene generator: the agent
provides object identity, mesh, rotation, and dimensions, while HAP-Place solves
translation and physical release. We evaluate fine-grained placement accuracy,
simulator-ready success, failure rate, and end-to-end latency on room-disjoint
indoor scenes.

## 1. Introduction

Physically valid placement is not sufficient for useful embodied-AI data. Many
empty locations can support a chair, lamp, or cabinet, but only a small subset
matches the demonstrated layout, functional relationships, and local visual
context. At the same time, a semantically plausible coordinate is not useful if
the corresponding object penetrates geometry, lacks support, or becomes unstable
when instantiated in the downstream simulator.

This creates a practical tension. Language and vision-language models offer
strong semantic reasoning but are not specialized dense localizers. Physics-first
methods offer reliable geometric execution but often spend substantial test-time
compute searching a large pose space. For scalable simulation-data generation,
semantic search should be amortized by learning, while physics should validate
and project a promising release pose into the executable state space.

HAP-Place follows this decomposition. A DINOv2 room encoder, SigLIP object/text
encoders, and a multi-layer two-way decoder predict a dense placement response
field. HAP-Place then performs a score-ordered constrained maximum over the
discretized heatmap domain. Every candidate is ray-cast to the first visible
scene surface. Scene and target meshes are conservatively voxelized by exact
triangle-AABB overlap tests using the separating axis theorem. A compact bitset
intersection rejects colliding release poses. Search stops at the first feasible
candidate, which is then dropped and settled directly in the target simulator.

HAP-Place is exposed as an agent tool rather than tied to one scene generator or
one simulator. In our SAGE integration, SAGE performs high-level planning and
asset generation and supplies the generated mesh, orientation, dimensions, and
placement request. HAP-Place replaces DFS translation search for floor and
on-object placement. Its physics backend is selected by the downstream task;
Isaac Sim is the reference implementation and experimental backend.

Our contributions are:

1. A simulator-ready object placement formulation that jointly measures valid
   output, physical execution, and fine-grained placement quality.
2. A dense multimodal placement prior that amortizes semantic test-time search
   into one neural forward pass.
3. A score-ordered first-hit release solver with conservative SAT voxelization,
   packed occupancy bitsets, fixed release clearance, and deterministic early
   exit.
4. A modular physics-backend contract that releases directly in the target
   downstream simulator without an intermediate conversion stage.
5. An agent-tool integration that replaces SAGE DFS floor/on-object placement
   while preserving the agent's planning, rotation, and asset generation.

## 2. Related Work

### 2.1 Agentic 3D Scene Generation

Agentic systems decompose scene generation into planning, asset acquisition,
placement, rendering, and verification tools. This structure is scalable, but
placement can remain a search bottleneck when every candidate is explored by
DFS, optimization, or simulation. HAP-Place is complementary to the agent: it
replaces only the translation and release tool while retaining the upstream
planner and generated assets.

### 2.2 Physics-Grounded Scene Construction

Physics-grounded pipelines evaluate collision, penetration, support, and
stability during generation. PhyScene3D-style methods use constructive rules or
test-time optimization to obtain physically consistent scenes. Their strength is
explicit validity; their limitation for large-scale generation is repeated
test-time search. HAP-Place instead learns the semantic search distribution and
uses physics only after deterministic geometric filtering.

### 2.3 Vision-Language and Layout Reasoning

LayoutGPT-style methods serialize a scene and ask a language model to generate
object poses. VLM baselines can additionally consume rendered observations.
These methods are valuable semantic baselines, but precise coordinate emission
and output parsing remain potential failure modes. HAP-Place predicts a dense
response surface and therefore preserves spatial alternatives before constrained
selection.

### 2.4 Dense Prediction and Affordance Fields

Heatmaps are widely used for keypoint localization, pose estimation, affordance
prediction, grasping, and interactive segmentation. HAP-Place treats placement
as dense conditional prediction, then connects the 2D response field to exact
scene geometry and target-simulator execution.

## 3. Task Definition

Let the observed scene geometry without the target object be:

$$
S^{-} = \{o_i\}_{i=1}^{N}.
$$

The tool receives a room observation, target observation, placement request,
calibrated camera, scene mesh, and target mesh:

$$
c = (I_{\mathrm{room}}, I_{\mathrm{obj}}, q, \Pi, M_S, M_o).
$$

The upstream agent provides the target orientation and physical asset size. HAP
predicts a release translation and the downstream simulator returns the settled
pose:

$$
T_{\mathrm{release}} = (t_0, R),
\qquad
T_{\mathrm{final}} = \Phi_{\mathrm{phys}}(T_{\mathrm{release}}, M_o, M_S).
$$

The output is simulator-ready only when it is valid, collision-free after
settling, stable, support-valid, and below the penetration threshold:

$$
\mathrm{SimReady} =
\mathbb{1}[V \land C \land S \land U \land P].
$$

## 4. Method

### 4.1 Dense Placement Prior

The neural model predicts a dense response field:

$$
H_{\theta} = f_{\theta}(I_{\mathrm{room}}, I_{\mathrm{obj}}, q),
\qquad
H_{\theta} \in [0,1]^{h \times w}.
$$

The architecture contains a DINOv2-B/14 room encoder, SigLIP object and text
encoders, three two-way attention decoder layers, and a learned convolutional
upsampling head. The pretrained encoders are frozen; training checkpoints store
only trainable placement parameters.

### 4.2 Heatmap Supervision

Supervision is constructed on the target support plane in metric 3D
coordinates. Let $(s_0,t_0)$ be the placement anchor and $(s(u,v),t(u,v))$ be
the first support-plane intersection of the calibrated camera ray at pixel
$(u,v)$. The Gaussian target is

$$
Y(u,v) =
\exp\left(
-\frac{\lVert [s(u,v),t(u,v)] - [s_0,t_0] \rVert_2^2}
{2\sigma_m^2}
\right).
$$

We use a 1.0 m truncation radius and $\sigma_m=1/3$ m. The response is
intersected with a conservative room/SAT collision mask and a depth first-hit
visibility mask, then normalized to unit maximum. This metric construction
keeps the physical target extent independent of perspective scale and image
resolution.

Training examples use 512-by-512 perspective observations. Each translated
candidate is framed by a target-centered F-focus camera. Two valid views are
sampled with at least 60 degrees between their 3D viewing directions. The room
AABB framing, target-anchor visibility, support visibility, and referenced
instance visibility are revalidated for every view.

HAP-100K is synthesized in two stages. The deterministic first stage samples
support-DAG leaf removals, reconstructs objects in parent-first topological
order, generates fixed-rotation translations, and stores images, heatmaps, and
a structured instruction specification. Supports are classified in the order
floor, ceiling, and object surface. Ceiling contact is determined by comparing
the mesh AABB top with $y_{floor}+h_{room}$ under a 0.08 m tolerance; elevated
targets use the highest supporting object below their footprint. The second
stage uses Qwen3.7-Max to verbalize the validated structure while preserving
the referenced instances and relations. The final room-disjoint split contains
80K/10K/10K train/validation/test examples.

Training uses weighted binary cross entropy. Localization is evaluated using:

$$
d_{\mathrm{peak}} =
\left\lVert
\operatorname*{arg\,max}_{u} H_{\theta}(u) - u_{\mathrm{gt}}
\right\rVert_2.
$$

### 4.3 Score-Ordered Candidate Search

All finite heatmap cells are stably sorted in descending score order:

$$
H_{\theta}(u_1) \geq H_{\theta}(u_2) \geq \cdots.
$$

The default heatmap contains 65,536 cells, equal to the default candidate
budget, so the complete discretized domain can be examined. Search does not
extract local top-K peaks and does not enumerate release heights. It stops at
the first candidate that passes the fixed release test:

$$
u^{\star} =
\operatorname*{arg\,max}_{u \in \mathcal U}
H_{\theta}(u)
\quad
\mathrm{s.t.}
\quad
M_{\mathrm{rel}}(u,R)=1.
$$

This is the exact maximizer over the examined discretized candidate set under
the release constraint.

### 4.4 First-Visible-Surface Lifting

Each heatmap coordinate is mapped to the rendered image and converted to a ray
using the calibrated camera model:

$$
r_u(\lambda) = o_u + \lambda d_u.
$$

HAP uses the nearest triangle-mesh intersection:

$$
\lambda^{\star} =
\min \{\lambda > 0 \mid r_u(\lambda) \in M_S\}.
$$

Only this first visible surface is considered. Occluded surfaces are recovered
through changed observations or active exploration rather than by selecting
deeper intersections along the same ray. The camera abstraction supports
calibrated orthographic and perspective rays; current placement training uses
candidate-focused perspective observations with large orbit-view changes.

### 4.5 Conservative Packed Occupancy

For every scene triangle, HAP enumerates voxels overlapping the triangle AABB
and applies the 13-axis triangle-box separating-axis test. A voxel is occupied
whenever its closed AABB intersects at least one triangle. Watertight components
are additionally interior-filled. Per-mesh occupancy is merged by bitwise OR:

$$
B_S = \bigvee_i B_i.
$$

The prepared target mesh is voxelized by the same conservative rule. Its local
voxel indices are packed into 64-bit rows. This design does not depend on parity
ray crossing and remains conservative for non-watertight surface geometry.

### 4.6 Fixed Release Test

The target kernel is shifted upward by a fixed minimum release clearance. In the
default setting this clearance is one voxel. For a first-hit anchor, feasibility
is tested by packed bitset intersection:

$$
M_{\mathrm{rel}}(u,R) =
\mathbb{1}
\left[
B_S \wedge \tau_{a(u)}(B_o^R) = 0
\right].
$$

If the test fails, HAP immediately advances to the next lower-scoring heatmap
location. It does not raise the target repeatedly at the same image location.
This preserves the semantic ordering of the learned response field and bounds
geometric work by the number of tested candidates.

### 4.7 Target-Simulator Drop-and-Settle

The first geometrically feasible pose is released directly in the target
simulator with gravity enabled and zero initial velocity. The simulator advances
until linear and angular velocities remain below thresholds for a fixed number
of frames or until timeout. The result records support contact, penetration,
tilt, horizontal drift, final transform, and failure code.

HAP defines a `PhysicsBackend` contract:

```text
release manifest + geometry -> target simulator -> normalized settle result
```

The reference backend is Isaac Sim. A persistent Windows consumer processes jobs
produced by the WSL model process through a durable shared file queue. Additional
simulators can implement the same contract. There is no physics reranking across
multiple candidates: geometric search selects one release pose, and physics
projects that pose to its stable downstream state.

### 4.8 Agent-Tool Integration

The agent-tool request includes scene mesh, room bounds, target mesh, semantic
description, placement request, support identifier, rotation, dimensions, and
mass. Coordinate frames are converted by a proper rigid basis transform. In the
SAGE integration, HAP replaces floor and on-object DFS placement. Successful
settled objects are inserted into the scene before the next object is processed,
allowing sequential whole-scene construction. Failed objects are reported and
are not silently routed through DFS.

## 5. Experiments

### 5.1 Dataset Protocol

We remove one object at a time from indoor scenes and retain the original object
pose as supervision. Train, validation, and test splits are disjoint by room.
The final paper will report rooms, scenes, objects, and samples for every split,
with more than 5,000 samples in the room-disjoint test set.

### 5.2 Baselines

1. LayoutGPT-style structured coordinate generation.
2. Qwen3-VL direct coordinate generation, counting invalid outputs as failures.
3. PhyScene3D-style physics-first search under a fixed optimization budget.
4. SAGE DFS placement using the same assets and downstream simulator.
5. Heatmap argmax without geometric release reasoning.
6. Heatmap plus fixed geometric release test without simulation.
7. HAP-Place with target-simulator drop-and-settle.

The PhyScene3D-style baseline must report initialization, pose search space,
objective terms, maximum iterations, timeout, convergence rule, and failure
definition. All physical methods receive the same scene geometry, target mesh,
rotation, dimensions, and simulator protocol.

### 5.3 Metrics

- Peak accuracy and median peak distance.
- Valid-output and invalid-output rates.
- Initial collision and final collision-free rates.
- Support-valid and stable rates.
- Maximum penetration and excessive-tilt rates.
- SimReady rate as the end-to-end primary physical metric.
- Mean, median, and P95 end-to-end runtime.
- Forward, geometric search, queue wait, and simulation runtime breakdown.
- TTO timeout and fixed-budget failure rates for iterative baselines.

### 5.4 Main Result Template

| Method | Peak@32 | Median Dist. | SimReady | Invalid | TTO Fail | P50 Runtime | P95 Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| LayoutGPT-style | XX | XX | XX | XX | - | XX | XX |
| Qwen3-VL | XX | XX | XX | XX | - | XX | XX |
| PhyScene3D-style | XX | XX | XX | - | XX | XX | XX |
| SAGE DFS | XX | XX | XX | 0.0 | XX | XX | XX |
| Heatmap argmax | XX | XX | XX | 0.0 | - | XX | XX |
| Heatmap + release | XX | XX | XX | 0.0 | - | XX | XX |
| HAP-Place | XX | XX | XX | 0.0 | 0.0 | XX | XX |

### 5.5 Release-Test Ablation

| Variant | Peak@32 | Initial Collision | Final SimReady | Tested Candidates | Runtime |
|---|---:|---:|---:|---:|---:|
| Heatmap argmax | XX | XX | XX | 1 | XX |
| Score order + point test | XX | XX | XX | XX | XX |
| Score order + conservative target kernel | XX | XX | XX | XX | XX |
| Full + target simulator | XX | XX | XX | XX | XX |

### 5.6 Runtime Breakdown

| Method | Neural Forward | Search/TTO | Bitset Test | Simulator | Total P50 | Total P95 |
|---|---:|---:|---:|---:|---:|---:|
| PhyScene3D-style | - | XX | - | XX | XX | XX |
| SAGE DFS | - | XX | - | XX | XX | XX |
| HAP-Place | XX | - | XX | XX | XX | XX |

## 6. Discussion

HAP-Place separates three responsibilities. The learned response field ranks
demonstration-consistent image locations. Deterministic geometry finds the
highest-ranked fixed-clearance release pose that does not intersect conservative
occupancy. The selected downstream simulator turns that release pose into the
state consumed by the embodied agent. This division avoids using simulation as
a global semantic search procedure while preserving native physical execution.

The agent integration is deliberately narrow. HAP does not replace scene
planning, asset generation, object identity, orientation reasoning, or material
generation. It replaces a translation-search bottleneck and exposes auditable
request, release, physics, and failure records for every object.

## 7. Limitations

The current dataset uses target-focused perspective observations rather than
arbitrary embodied-agent camera trajectories. Very thin geometry remains
resolution-dependent under voxelization. Physical results
depend on collider generation, mass, friction, and timestep configuration in the
target simulator. Wall-mounted placement is outside the current drop-and-settle
tool scope. Finally, the current SAGE integration invokes the HAP model process
per placement batch; a persistent model service is future systems work.

## 8. Conclusion

HAP-Place is a fast simulator-ready placement tool for scalable embodied-AI scene
generation. It combines a one-pass dense placement prior, score-ordered first-hit
lifting, conservative packed release testing, and native downstream simulation.
The modular tool replaces iterative translation search without replacing the
upstream scene agent, and produces physically auditable poses directly in the
simulator used by the downstream task.

## Notes for the Next Revision

- Fill all room-disjoint dataset statistics and result tables.
- Add exact Isaac Sim collider, gravity, timestep, stability, support, and
  penetration settings.
- Implement and evaluate at least one additional `PhysicsBackend` to support the
  simulator-modularity claim experimentally.
- Report SAGE DFS and PhyScene3D-style fixed-budget failures and P95 latency.
- Add whole-scene generation success, objects per scene, and simulator-ready
  scenes per hour.
