# Contact Adapter Plan

## Project Reframing

The project goal is an open-box adapter that converts a gripper policy into a
hand policy when a trigger is active.

Runtime behavior:

- Trigger off: execute the original gripper policy.
- Trigger on: reuse the gripper policy motion context, especially the gripper
  wrist SE(3), and switch to a learned hand adapter policy.

The adapter should ultimately be data-driven at inference time. Gradient-based
kinematic optimization is allowed offline as a data generator, teacher, rollout
oracle, or evaluator, but not as the deployed policy.

## Current Insight

The previous `dense_contact` direction learned contact maps from complete object
point clouds. That is useful for understanding contact supervision, but it is
not aligned with the final adapter setting:

- The gripper policy already chooses a grasp pose, so the adapter does not need
  to solve the global "where to grasp" problem from scratch.
- Runtime observations are partial camera point clouds, not complete meshes.
- The useful input is local geometry around the gripper pose, transformed into a
  gripper-centric frame.
- A full-object dense contact prior tends to reproduce dataset contact modes and
  does not by itself produce new executable hand grasps.

The new main line should therefore be local, gripper-conditioned, contact-aware,
and data-driven.

## Main Formulation

Input:

- Partial point cloud observed by the camera.
- Gripper policy state, at minimum the gripper wrist SE(3).
- Optional gripper action attributes such as width, approach direction, closing
  direction, pregrasp/grasp phase, and trigger state.

Canonical input representation:

- Crop points around the gripper pose.
- Transform cropped points into the gripper frame.
- Represent local points as `(N, 3)` plus optional per-point features.

Output:

- Hand wrist residual relative to the gripper frame.
- Hand joint configuration or short action trajectory.
- Optional local contact heatmap on the visible/cropped points.
- Optional predicted gripper-object contact heatmap under the original gripper
  policy.
- Optional success/confidence score for candidate selection.

Runtime pipeline target:

```text
partial cloud + gripper state
  -> contact-aware adapter model
  -> K hand candidates
  -> learned critic / confidence selection
  -> executable hand action
```

No inference-time gradient optimization should be required.

## Role of Contact

Contact should remain central because it is interpretable and lower-dimensional
than hand joints, but its role changes.

Contact is not the final standalone generator. It is:

- An auxiliary prediction target.
- A structured bottleneck for hand-object interaction.
- A diagnostic view into what the model thinks the hand should touch.
- A possible conditioning signal for the hand action generator.
- A target for teacher data generation and post-training.
- A way to represent what the gripper policy intends to touch before converting
  that action into a hand action.

Preferred model structure:

```text
partial local cloud + gripper state
  -> shared local geometry representation
  -> contact heatmap head
  -> hand action generator head
  -> success critic head
```

Contact supervision should be defined on the visible/local points whenever
possible, not on full-object vertices that are unavailable at runtime.

## Parallel Line: Gripper-Policy Contact Predictor

There is a second useful contact-centered line that should run in parallel with
direct hand-adapter learning:

```text
partial local cloud + gripper state
  -> predicted object contact heatmap under the gripper policy
```

This predicts where the original gripper strategy will contact the object, not
where the hand should contact it. The data should be easier to collect because
the gripper policy can be rolled out directly in simulation and its actual
object contacts can be recorded.

Why this is useful:

- It produces a local, action-conditioned contact representation that matches
  the adapter runtime input.
- It avoids asking the model to hallucinate full-object hand grasps from sparse
  human/dataset contacts.
- It can provide an interpretable condition for the hand adapter: the hand
  should adapt around, replace, or complement the gripper's intended contact.
- It can provide trigger evidence: if the gripper contact prediction is
  uncertain or poor, the adapter should be conservative.
- It is a natural pretraining task for local contact understanding.

Data collection:

1. Run the gripper policy in simulation.
2. Save the pre-contact partial/local point cloud in the gripper frame.
3. Save the gripper action state and SE(3).
4. Execute the gripper policy.
5. Record object-side gripper contact points, distances, forces, or touched
   surface labels.
6. Project those contacts onto the saved local partial points to build a
   contact heatmap or binary contact label.
7. Keep both successful and failed/no-contact rollouts.

Important distinction:

- This predictor is not yet a hand grasp generator.
- It should be evaluated both as a standalone contact predictor and as a
  conditioning signal for the downstream hand adapter.
- A high-quality gripper-contact heatmap is useful only if it improves hand
  adapter prediction, candidate ranking, trigger decisions, or rollout success.

## Role of Offline Baseline

`code/offline_baseline` is not the final policy. It should be used for offline
data construction and evaluation:

- Roll out candidate hand grasps in simulation.
- Optimize or refine hand grasps to collect successful teacher labels.
- Generate positive and negative examples around gripper policy poses.
- Produce contact labels from successful hand-object interaction.
- Provide success/failure metrics for training a learned critic.

The desired transition is:

```text
slow offline optimization / simulation
  -> dataset
  -> learned adapter
  -> fast runtime inference
```

## Cross-Embodiment Direction

The long-term direction is cross-embodiment adaptation, where the model should
not require hard-coded knowledge of the specific gripper or hand geometry.

This is not the first implementation milestone, but the new code should avoid
unnecessary assumptions that make cross-embodiment impossible later.

Design constraints:

- Do not hard-code a particular hand mesh or gripper mesh into the core data
  schema.
- Keep embodiment-specific details in adapters/configs, not in the central
  dataset format.
- Prefer observed state, local geometry, action context, and learned embodiment
  descriptors over fixed geometry assumptions.
- Allow optional embodiment tokens or learned descriptors in future models.

Initial implementation can still target the current gripper-hand pair, but the
interfaces should not prevent generalization.

## Data and Dependency Contract

### Policy_A

The first required external dependency is a trained gripper policy, named
`Policy_A`.

Requirements:

- Strong grasping ability on held-out objects.
- Frozen checkpoint, config, code version, and observation/action interface.
- Logs of raw policy inputs, not only processed grasp poses.
- Logs of generated gripper SE(3), width, approach direction, closing action,
  and full action trajectory.
- Rollout success/failure labels.
- Object-side gripper contact labels collected after executing the policy.

Policy_A defines the data distribution for both the contact predictor and the
future trigger policy. If Policy_A is weak on unseen objects, the adapter data
will inherit that bias.

### Objects

Objects should initially come from the current available datasets. For each
object asset, the rollout pipeline should know:

- mesh path and scale;
- category / instance id;
- train/val/test split;
- physics parameters, at least mass, friction, and collision geometry;
- stable initial poses or reset distribution.

The first split should include held-out object instances. Later splits can add
held-out categories and held-out embodiments.

### Hands

Hand assets are available under:

```text
data/HandsAndObejects/hands/
```

Known URDF assets include Allegro, Barrett, LEAP, Ability, Schunk, and Shadow
hands. The first implementation can target one hand, but the schema should keep
`hand_id`, wrist frame, joint names, joint limits, and action representation
explicit.

### Simulation Backend

The simulator package is not fixed yet. The code should define a backend
interface before depending on a specific simulator:

```text
reset(object)
set_policy_A(...)
get_policy_observation()
step(action)
get_partial_point_cloud()
get_contacts()
get_success()
export_episode()
```

The backend must support:

- partial point cloud or depth rendering;
- gripper policy rollout;
- object-side contact extraction;
- success/failure evaluation;
- enough throughput for dataset collection.

Isaac-style GPU simulation is a likely candidate, but should be isolated behind
the backend interface. The core learning/data environment should not directly
depend on Isaac Lab/Isaac Sim until the backend is chosen.

### Data Format

Use a LeRobot-style episode-directory format for actions, observations,
metadata, and deployment-facing training. Heavy geometry/contact arrays are
stored as per-episode `.npz` payloads referenced by `episode.json`.

Recommended structure:

```text
collection_id/
  collection.json
  episodes.jsonl
  episode_000000/
    episode.json
    arrays/
      candidates.npz
      contacts.npz
      cameras.npz
      robot.npz
      metadata.npz
    ply/
      observed_partial_points_world.ply
      gripper_contact_heatmap_world.ply
    preview.png
    images/top/frame_000000.png
    images/wrist/frame_000000.png
```

`episode.json` uses LeRobot-style keys such as `observation.state`, `action`,
`next.success`, `observation.images.camera`, and `observation.images`.
Current collection stores only successful grasps; failed attempts should be put
into a separate negative-data collection later if critic training requires them.

### Core Environment

The confirmed core environment is for data conversion, point-cloud/contact
processing, model training, and LeRobot-compatible dataset handling. Simulator
packages are deliberately excluded until the backend is selected.

Recommended Python version:

```text
python=3.10
```

Install PyTorch separately with the CUDA build that matches the machine. The
current dense-contact environment has worked with PyTorch `2.6.0` and CUDA
`12.4` wheels.

Core Python packages:

- `torch`, `torchvision`, `torchaudio`
- `numpy`
- `scipy`
- `tqdm`
- `trimesh`
- `pyyaml`
- `pandas`
- `pyarrow`
- `h5py`
- `zarr`
- `numcodecs`
- `opencv-python-headless`
- `matplotlib`
- `einops`
- `pytorch-kinematics`
- `lerobot`

Optional later packages:

- Isaac Lab / Isaac Sim, if selected as the simulator backend.
- MuJoCo or SAPIEN, if selected instead.
- `open3d`, if interactive point-cloud processing becomes necessary.
- experiment tracking packages such as `wandb`.

## Dataset Schema

Each training item should describe a gripper-conditioned local adapter case.

Required fields:

- `sample_id`
- `object_id`
- `gripper_T_world` or `world_T_gripper`
- `partial_points_world`
- `partial_points_gripper`
- `crop_radius` or crop metadata
- `gripper_state`
- `hand_wrist_T_gripper` or wrist residual target
- `hand_joints`
- `success`

Recommended fields:

- `hand_surface_contact_points`
- `object_contact_points`
- `gripper_object_contact_points`
- `penetration_depth`
- `contact_coverage`
- `joint_limit_violation`
- `teacher_source`
- `rollout_seed`
- `camera_T_world`
- `visibility_mask` if complete mesh data is available offline

The partial point cloud should be saved in gripper coordinates so the model sees
a stable local frame:

```text
p_gripper = inverse(world_T_gripper) * p_world
```

## Data Sources

Potential sources, in order of usefulness:

1. Existing dataset grasps converted into local gripper-frame cases.
2. Gripper policy poses paired with offline hand optimization results.
3. Simulation rollouts that generate successful and failed adapter attempts.
4. Synthetic partial observations from complete meshes for pretraining.
5. Real partial point clouds later, after the simulation pipeline is stable.

The first dataset does not need to be perfect. It should be good enough to test
whether the local formulation and evaluation are meaningful.

## Simulation Data Collection Plan

Current development focus:

- Select a strong gripper policy baseline as `Policy_A`.
- Build an automated simulation environment that rolls out `Policy_A`.
- Export LeRobot-style episode directories plus point-cloud/contact array
  payloads.
- Use this dataset first for gripper-policy contact prediction, then for the
  downstream hand adapter.

### Policy_A Decision

The first strong baseline should be AnyGrasp, wrapped behind the local
`PolicyInterface` rather than called directly from rollout/export code.

Reasons:

- It predicts 6-DoF parallel-jaw gripper grasps from point clouds, which matches
  the immediate need for `world_T_gripper`, width, score, and ranked candidates.
- It is stronger and more deployment-like than an analytic mesh oracle.
- Its output can be normalized into the same schema later used by VGN, an
  oracle baseline, or VLA-derived grasp proposals.

Implementation rule:

- Core simulation/export code depends only on `PolicyInterface`.
- The AnyGrasp SDK, checkpoint, native config, camera-frame conventions, and
  post-processing live in an `AnyGraspPolicy` adapter.
- Native AnyGrasp outputs should be preserved in per-candidate metadata for
  debugging and reproducibility.

Current baseline status, 2026-06-04:

- AnyGrasp remains the target strong `Policy_A`. The SDK is local at
  `data/githubRepo/anygrasp_sdk`; license registration is waiting on the
  upstream license response.
- VGN is the active interim baseline for environment bring-up and policy
  reproduction. The local repo, environment, pretrained model, and URDF data
  have been verified at `data/githubRepo/vgn` with Python
  `/data/home/wjh/miniforge3/envs/vgn/bin/python`.
- The data-collection code should still depend only on `PolicyInterface`.
  `VGNPolicy` and `AnyGraspPolicy` are separate adapters that normalize native
  outputs into the same candidate schema.

The normalized Policy_A output should include:

- `policy_A_id`: stable model/checkpoint/config identifier.
- `world_T_gripper`: commanded wrist pose at grasp time.
- `width_m`: commanded gripper opening.
- `score`: AnyGrasp confidence or post-processed score.
- `rank`: candidate rank after filtering.
- `pregrasp_approach_m`: distance used by the rollout controller.
- optional command waypoints: pregrasp, approach, close, lift.

### Simulator Backend Strategy

The backend should be chosen for data throughput and contact observability, not
for final deployment fidelity.

Preferred first backend:

- SAPIEN/ManiSkill-style environment, because it is lighter than Isaac for the
  first data loop and supports RGB-D/point-cloud observations, rigid-body
  contacts, and scripted manipulation rollouts.

Later backend option:

- Isaac Lab if SAPIEN/ManiSkill cannot provide stable enough gripper contacts,
  object interaction, or throughput for the selected assets.

Backend abstraction:

```text
reset(object_asset, seed)
render_observation()
build_policy_observation()
run_policy_A(policy_observation)
execute_gripper_candidate(candidate or command_waypoints)
collect_contacts()
compute_success()
export_episode()
```

The simulator-specific layer owns:

- object loading from `data/HandsAndObejects/object/sim_assets`;
- gripper URDF/articulation loading;
- camera placement and partial point-cloud rendering;
- collision/contact queries;
- success criteria such as lift height and object stability;
- action interpolation and low-level position/velocity control.

The simulator-independent layer owns:

- `PolicyObservation` and `PolicyPrediction` schemas;
- gripper-frame point-cloud crop generation;
- contact projection onto visible/local points;
- LeRobot-style episode metadata and array payload paths;
- train/val/test split bookkeeping;
- reproducibility metadata.

### Collection Pipeline

Per rollout:

1. Sample object id, object pose, camera pose, and rollout seed.
2. Reset simulator and render pre-contact partial point cloud.
3. Build `PolicyObservation` with point cloud, frame transforms, object id, and
   current gripper state.
4. Run AnyGrasp through `PolicyInterface.predict`.
5. Select a candidate by rank/score after collision and workspace filtering.
6. Execute pregrasp, approach, close, and lift.
7. Record actual gripper-object contacts during approach/close/lift.
8. Project object-side contacts onto the saved partial/local point cloud.
9. Compute success/failure and diagnostic metrics.
10. Export a LeRobot-style episode directory plus per-episode array payload only
    if the rollout succeeds.

For the current data-collection pass, keep only successful grasps. Failures,
no-contact attempts, unstable grasps, and filtered-out candidates should be
logged only for console diagnostics or placed into a separate negative-data
collection later when critic/contact-confidence training needs them.

### Export Contract

LeRobot-style episode metadata fields in `episode_XXXXXX/episode.json`:

- `episode_index`
- `episode_id`
- `collection_id`
- `frame_index` or single-step sample index
- `timestamp`
- `observation.state`
- `action`
- `next.success`
- `object_id`
- `object_asset`
- `policy_A_id`
- `selected_candidate_rank`
- `world_T_gripper`
- `gripper_width_m`
- `episode_path`
- `arrays_dir`
- `observation.images.camera`
- `observation.images`
- `preview_path`

Candidate arrays in `episode_XXXXXX/arrays/candidates.npz`:

- `candidate_world_T_gripper`: `(K, 4, 4) float32`
- `candidate_width_m`: `(K,) float32`
- `candidate_score`: `(K,) float32`

Metadata arrays in `episode_XXXXXX/arrays/metadata.npz`:

- `metadata_json`: scalar metadata, rollout metrics, and trajectory summaries

Trajectory-level arrays in `episode_XXXXXX/arrays/cameras.npz`,
`episode_XXXXXX/arrays/robot.npz`, and `episode_XXXXXX/arrays/contacts.npz`:

- `camera_<camera_id>_rgb`: optional `(T, H, W, 3) uint8`, low-frame-rate
  camera view across approach, close, lift, and settle.
- `camera_<camera_id>_depth_m`: optional `(T, H, W) float32`.
- `camera_<camera_id>_world_T_camera`: `(T, 4, 4) float32`, including dynamic
  wrist-camera poses.
- `camera_<camera_id>_partial_points_world`: optional `(N, 3) float32`,
  first-frame visible object points from that camera in world coordinates,
  filtered by simulator object segmentation.
- `camera_<camera_id>_partial_colors`: optional `(N, 3) uint8`.
- `camera_timestamp_s`: `(T,) float32`.
- `robot_timestamp_s`: `(R,) float32`.
- `robot_world_T_gripper`: `(R, 4, 4) float32`, floating gripper TCP pose trajectory.
- `robot_gripper_width_m`: `(R,) float32`.
- `robot_joint_positions`: optional `(R, J) float32`; absent for the current
  VGN/PyBullet backend because it loads only the Panda hand, not a full arm.
- `robot_joint_velocities`: optional `(R, J) float32`; absent for the current
  VGN/PyBullet backend.
- `robot_command_phase`: optional string/JSON metadata for pregrasp, approach,
  close, lift, and settle phases.
- `contact_timestamp_s`: `(C,) float32`.
- `gripper_object_contact_points_world`: `(M, 3) float32`
- `contact_normal_world`: optional `(C, 3) float32`.
- `contact_force_n`: optional `(C,) float32`.
- `contact_phase_id`: `(C,) int32`.

Per-episode PLY files in `episode_XXXXXX/ply/`:

- `observed_partial_points_world.ply`: merged top+wrist observed partial point
  cloud in world coordinates.
- `gripper_contact_heatmap_world.ply`: gripper-object contact heatmap colored
  on the merged observed partial object cloud.

These trajectory arrays can be downsampled aggressively. The first target is
debuggable and reproducible rollouts, not high-frequency control learning.
Recommended first rates:

- camera RGB/depth: 2-5 Hz;
- robot state: 10-20 Hz;
- contacts: every simulator step where contact exists, then compacted into a
  per-contact event table.

Required reproducibility metadata:

- simulator backend and version;
- AnyGrasp code version, checkpoint, and config hash/path;
- gripper asset id and frame convention;
- object asset id, mesh path, scale, mass, and friction;
- camera intrinsics/extrinsics, including fixed top-camera pose and per-frame
  wrist-camera pose;
- random seed;
- contact threshold/projection rule;
- controller parameters for approach, close, and lift.

### Milestones And Progress

Phase 0: interface and assets.

- [x] Prepare object simulation assets and manifest.
- [x] Define `PolicyInterface` for gripper baselines.
- [x] Decide to use a separate `contact_adapter_sim` environment for AnyGrasp
  and simulator dependencies.
- [x] Define simulator backend interface.
- [x] Define dataset episode-directory and array-payload schema in code.
- [x] Verify the VGN environment, pretrained model, and local VGN data folder.
- [x] Verify a headless VGN simulated grasp smoke test.

Phase 1a: VGN baseline reproduction and bridge.

- [x] Add `policies/vgn_policy.py` implementing `PolicyInterface` for VGN.
- [x] Normalize VGN grasp pose, width, score, and rank into `GraspCandidate`.
- [x] Add a small VGN baseline runner under `scripts/data_collection/`.
- [x] Export VGN rollout summaries into a contact-adapter JSONL manifest.
- [x] Save enough metadata to reproduce the VGN command, checkpoint, object set,
  seed, scene type, and selected candidate.
- [x] Decide which VGN signals can be exported immediately and which require a
  simulator bridge for contact arrays.

Current VGN export boundary:

- Available now from VGN native logs: TSDF grid, high-resolution scene point
  cloud, selected grasp pose, width, score, success/failure label, integration
  time, planning time, round id, scene id, scene type, object set, and seed.
- Not available cleanly from VGN native logs: object-side contact points,
  per-contact force, contact duration, and contact projection onto visible local
  partial points. These should be collected by the upcoming
  `SimBackendInterface` bridge rather than guessed from VGN CSVs.

Phase 1: minimal simulator loop.

- [x] Load one VGN object scene and one Panda parallel-jaw gripper.
- [x] Render a pre-contact partial point cloud with camera metadata.
- [x] Execute a selected VGN grasp candidate through the backend.
- [x] Extract gripper-object contacts and success/failure.
- [x] Export one successful debug episode directory with camera trajectory,
  robot trajectory, contact events, candidates, point clouds, and rollout
  metrics.
- [x] Add fixed top-camera preview frames for headless inspection.
- [x] Add wrist-camera rollout frames and per-frame camera poses.
- [x] Save top and wrist RGB-D frames at `400x400` with square-pixel camera
  intrinsics.
- [x] Bind the wrist camera to commanded TCP poses so it does not drift with
  PyBullet constraint/body tracking error.
- [x] Add a center-mounted wrist-camera candidate extrinsic that sees the
  gripper crossbar, both fingers, and target object.
- [x] Use blue-gray rendered background/table color for white-object
  separation.
- [ ] Add batch collection over VGN scene/object sets and random seeds.

Phase 2: AnyGrasp integration.

- [x] Locate AnyGrasp SDK.
- [ ] Receive/register AnyGrasp license.
- [ ] Verify AnyGrasp import, checkpoint loading, and one point-cloud inference.
- [ ] Implement `AnyGraspPolicy`.
- [ ] Normalize AnyGrasp poses, widths, scores, and frame conventions.
- [ ] Add candidate filtering for workspace, table collision, and object
  collision where available.
- [ ] Roll out top-1 and top-K candidate selection policies.

Phase 3: dataset builder.

- [ ] Batch over object split and random seeds.
- [x] Save LeRobot-style episode metadata and `.npz` array payloads.
- [x] Keep only successful episodes in the main collection.
- [ ] Build aggregate dataset summary and per-object statistics.
- [ ] Add resume/retry behavior for long collection jobs.

Phase 4: validation and first learning target.

- [ ] Visualize partial cloud, gripper frame, candidate poses, and projected
  contact heatmap.
- [ ] Compare contact projection thresholds.
- [ ] Train the first gripper-policy contact predictor.
- [ ] Compare against geometric/contact-nearest heuristic baselines.
- [ ] Use contact confidence and rollout success as candidate-scoring signals.

### First Acceptance Criteria

The first complete collection loop is acceptable when:

- A command can collect at least one LeRobot-style shard from multiple objects.
- Every sample contains pre-contact partial points in both world and gripper
  frames.
- Every sample contains the AnyGrasp candidate set, selected candidate, rollout
  success, and actual gripper-object contact labels.
- Visualization confirms that gripper-frame crops, candidate poses, and contact
  heatmaps are geometrically aligned.
- Teacher/top-ranked AnyGrasp candidates succeed more often than random or
  heavily perturbed grasp candidates in the same simulator.

## Evaluation First

Before training more generators, build an evaluation tool that measures whether
a candidate adapter output is useful.

Adapter-level metrics:

- Success rate in simulation.
- Penetration depth / collision violation.
- Joint limit violation.
- Wrist residual magnitude relative to the gripper frame.
- Contact coverage on the object.
- Contact concentration / spread across fingers.
- Stability or grasp-quality proxy if available.

Prediction metrics:

- Hand joint error against teacher labels.
- Wrist residual error.
- Contact AUPRC/top-k on partial visible points.
- Gripper-policy contact AUPRC/top-k on partial visible points.
- Calibration of predicted contact confidence.
- Success critic accuracy/calibration.

Diversity metrics:

- For the same partial cloud and gripper pose, sample `K` candidates.
- Count valid candidates after collision and joint-limit checks.
- Measure diversity among valid hand joints and contact patterns.
- Penalize diversity that only produces invalid grasps.

Important evaluation split:

- Seen objects / seen gripper poses.
- Seen objects / new gripper poses.
- Held-out objects.
- Later: held-out embodiments.

## Baseline Experiments

### A. Dataset Builder Sanity Check

Goal:

- Convert a small number of cases into the new local adapter schema.

Minimum output:

- Local partial point cloud in gripper frame.
- Teacher hand joints.
- Wrist residual.
- Success label.
- Optional contact heatmap.

Success criterion:

- Visual exports show the crop is correctly aligned around the gripper frame.
- Teacher hand pose is in the expected local relation to the gripper pose.

### B. Evaluation Tool

Goal:

- Evaluate stored candidate hand actions without training a model.

Minimum output:

- Per-sample JSON metrics.
- Aggregate success/collision/contact statistics.
- Optional PLY/NPZ visualization export.

Success criterion:

- The tool can compare teacher actions, perturbed actions, and random actions.
- Teacher actions score better than random or heavily perturbed actions.

### C. Gripper-Policy Contact Predictor

Goal:

- Predict where the original gripper policy will contact the object from the
  local partial observation and gripper state.

Model:

```text
PointNet(partial_points_gripper, gripper_state)
  -> gripper_contact_heatmap_partial
  -> optional gripper contact success/confidence
```

Training data:

- Simulation rollouts of the gripper policy.
- Labels from actual gripper-object contacts after execution.
- Include successful grasps, failed contacts, and no-contact cases.

Success criterion:

- Predicts gripper contact locations better than geometric heuristics.
- Contact confidence correlates with gripper rollout success/failure.
- The predicted heatmap improves at least one downstream use: hand adapter
  conditioning, trigger decision, or candidate scoring.

### D. Deterministic Local Adapter Baseline

Goal:

- Test whether local partial geometry plus gripper state can predict a useful
  hand action.

Model:

```text
PointNet(partial_points_gripper, gripper_state)
  -> wrist residual
  -> hand joints
  -> optional contact heatmap
```

Success criterion:

- Better than mean-pose baseline.
- Reasonable evaluation metrics on held-out cases.
- Contact auxiliary head improves or at least explains predictions.

### E. Hand Contact Predictor Pretraining

Goal:

- Pretrain local contact prediction before learning the full adapter.

Inputs:

- Partial/local points in gripper frame.
- Optional gripper state.

Targets:

- Contact heatmap on partial visible points.

Use cases:

- Auxiliary loss for adapter training.
- Conditioning input for hand action generator.
- Diagnostic output for interpretability.

### F. Generative Adapter

Goal:

- Generate multiple hand candidates for the same gripper-conditioned partial
  observation.

Candidates:

- CVAE over hand joints/wrist residual.
- Diffusion model over hand action trajectories.
- Autoregressive or flow model if the action representation demands it.

Required companion:

- Learned critic or success/confidence head to select among samples.

Success criterion:

- Generates multiple valid grasps, not only multiple invalid joint variations.
- Improves valid diversity over the deterministic baseline.

## Immediate Next Steps

The immediate next implementation step is a batch collection script around the
verified single-rollout VGN/PyBullet collector.

1. Add `scripts/data_collection/collect_vgn_pybullet_batch.py`.
2. Iterate over `scene`, `object_set`, object count, and seed ranges while
   calling the existing single-rollout collection path.
3. Keep the main collection success-only: failed rollouts should not create
   `episode_XXXXXX/` directories or append `episodes.jsonl`.
4. Add resume behavior by reading the existing collection root and continuing
   from the next episode index.
5. Write a batch summary JSON with attempted rollouts, successful episodes,
   skipped failures, per-scene/per-object-set counts, seeds, command metadata,
   and output collection path.
6. Keep the implementation simple first: serial execution, deterministic seeds,
   concise console progress, and no multiprocessing until the single-process
   pipeline is stable.
7. Verify the batch script with a small run using
   `/data/home/wjh/miniforge3/envs/vgn/bin/python`, for example two to five
   successful episodes from `blocks` before expanding to `packed` objects.
8. When the AnyGrasp license arrives, implement `AnyGraspPolicy` against the
   same `PolicyInterface` and compare AnyGrasp vs VGN on the same simulator
   loop.

## Open Questions

- What is the first source of gripper SE(3) poses: existing dataset alignment,
  a gripper policy rollout, or a heuristic approximation from hand grasps?
- Which simulator/evaluator should define success for the first adapter
  dataset?
- How should gripper-object contact be represented: binary touched points,
  distance field, contact force, contact duration, or a combination?
- Should the gripper-contact predictor label only visible partial points, or
  should it also learn an unobserved contact completion target for simulation
  pretraining?
- Should the first action target be a single hand pose or a short trajectory?
- Which hand representation is most stable: full joint vector, synergy latent,
  or residual from a canonical grasp?
- How should partial visibility be simulated from complete meshes before real
  camera data is used?
- How should trigger confidence be trained: contact confidence, action critic,
  rollout success, or a combination?

## Non-Goals for This Stage

- Do not continue expanding full-object dense contact generation as the main
  task.
- Do not require inference-time gradient optimization.
- Do not solve cross-embodiment generalization in the first implementation.
- Do not assume full object point clouds at runtime.
- Do not judge progress only by sampled contact AUPRC.

## Current Decision

The new main direction is:

```text
gripper-conditioned partial local point cloud
  -> interpretable local contact representation
  -> data-driven hand adapter action
```

`dense_contact` remains useful as historical evidence and possible pretraining
material, but the active project stage moves to `code/contact_adapter`.
