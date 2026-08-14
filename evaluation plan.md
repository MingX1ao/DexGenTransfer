# Evaluation Plan

## 1 Module ablation

* Latent alignment loss remove test
* Partial point cloud only test
* Backbone
* Backbone + RL

## 2 Different hand type

* shadow hand
* sharpa wave
* wuji hand
* panda gripper
* ......

for different hands, train different MLPs by RL.

## 3 Multi-Stage evaluation

### 3.1 DexGraspNet-style static grasp metrics

* distance between contact point and obj
* force-closure
* penetration
* self-penetration
* joints limit

quantitative evaluation using static metrics.

### 3.2 Grasp success rate

* free-hands
* in robodex env
* using current `debug_grasp_generator_rl_env.py` 's execution process

quantitative evaluation using whether successfully lift objects.

### 3.3 Whole task success rate

A whole process of an pick and place task

* approach
* Pre-grasp, grasp
* Lift
* Move
* Drop

it will based on a gripper policy, which can't be test now.

## 4 Comparation with other policy

compare it with other open-source policy, test different dataset's objects.

in different stage, compared with different policy, considering which is suitable.

## 5 Open-source policies that can be evaluated without training

Research checked on 2026-08-12. The inclusion criterion here is stricter than
"code available": the official project must provide downloadable pretrained
weights (or commit the weights in the repository) and an inference/evaluation
entry point. "No training" means that the authors' checkpoint can be evaluated
directly; it does not mean zero integration work. None of the projects below is
a drop-in policy for the current RoboDex/SAPIEN environment. A fair comparison
still requires an adapter for object units, point-cloud normalization,
coordinates, hand pose convention, and robot-hand assets.

### 5.1 Recommended candidates

| Priority | Paper / policy | Official repository and weights | Native input / hand | Suitable comparison stage | Why it is useful and required adaptation |
| --- | --- | --- | --- | --- | --- |
| **P0** | **DexGrasp Anything: Towards Universal Robotic Dexterous Grasping with Physics Awareness** (CVPR 2025 Highlight) | [repository](https://github.com/4DVLab/DexGrasp-Anything); [weights](https://huggingface.co/GaussionZhong/Dexgraspanyting) (official README provides checkpoints trained on RealDex, DexGraspNet, UniDexGrasp, MultiDex, and DexGRAB) | Object point cloud; Shadow Hand | **3.1 static metrics**, then **3.2 free-hand lift** | Best direct backbone comparison: it generates a complete Shadow-Hand grasp and supplies sampling plus Isaac Gym stability-test scripts. Use the DexGraspNet checkpoint for same-dataset evaluation and the other four checkpoints for cross-dataset generalization. Convert its Shadow pose to this project's joint/root convention; feed every method the same complete or partial cloud and recompute metrics locally rather than quoting its native score. |
| **P0** | **DexGraspNet 2.0: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes** (CoRL 2024) | [repository](https://github.com/PKU-EPIC/DexGraspNet2); [weights and evaluation data](https://huggingface.co/datasets/lhrlhr/DexGraspNet2.0) | Multi-view scene point cloud; LEAP Hand (dexterous checkpoint), also parallel gripper | **3.1 static metrics**, **3.2 grasp success**, especially clutter / partial observations | Strong scene-level comparison for the partial-point-cloud ablation. The official repository provides pose prediction, Isaac Gym evaluation, and seen/similar/novel splits. It is not a MANO or Shadow output: either add LEAP to the hand comparison or compare before retargeting only after defining a hand-independent contact metric. Its parallel-gripper branch can later serve as a 3.3 grasp proposal, but is not itself a full pick-and-place policy. |
| **P0** | **DexDiffuser: Generating Dexterous Grasps with Diffusion Models** (RA-L 2024) | [repository](https://github.com/yulihn/DexDiffuser); [sampler and evaluator checkpoints](https://drive.google.com/drive/folders/1geJ0jmjvlqQATZakMC41JafjMVBCIaIX) | Partial object point cloud; Allegro Hand | **3.1 static metrics**, **3.2 free-hand lift** | Closely matches the proposed diffusion/partial-cloud setting and includes generation, evaluator-guided refinement, and optional Isaac Gym testing. The repository is already present locally at `data/githubRepo/DexDiffuser`, including sampler/evaluator checkpoints. Add an Allegro RoboDex adapter or replay its generated grasp in a common simulator; do not compare its learned evaluator score directly with geometric metrics. |
| **P1** | **GenDexGrasp: Generalizable Dexterous Grasping** (ICRA 2023) | [repository](https://github.com/tengyu-liu/GenDexGrasp); pretrained CMap-CVAE weights are committed under [`ckpts`](https://github.com/tengyu-liu/GenDexGrasp/tree/main/ckpts) | Complete object point cloud -> hand-agnostic contact map -> pose optimization; Shadow, Allegro, Barrett, Robotiq-3F, EZGripper | **3.1 static metrics**, **3.2 stability/lift**, and **Section 2 cross-hand** | Particularly valuable for the "different hand type" claim because one learned contact representation is optimized for several hands, including an unseen-hand setting. It provides inference, grasp generation, and Isaac Gym stability-test commands. Its per-object pose optimization is much slower than a one-pass policy, so report generation time and success together. For the cleanest first comparison use Shadow Hand; other hands need corresponding assets/adapters. |
| **P1** | **AnyDexGrasp: General Dexterous Grasping for Different Hands with Human-level Learning Efficiency** (2025) | [repository](https://github.com/graspnet/AnyDexGrasp); [official model/data bundle](https://drive.google.com/drive/folders/1XfJmEkg29vq7swCndnS_B0Y4djwWhZRo) | RealSense RGB-D / scene point cloud; Inspire, DH3, Allegro implementations | **3.2 grasp success** and future **3.3 approach-grasp-lift**; also **Section 2 cross-hand** | The most relevant system-level baseline for scene perception through robot execution: its README supplies pretrained representation/decision weights and robot-grasp commands. It is less suitable for MANO-level 3.1 because its output and score are hand-specific. First evaluate Allegro grasps through a simulator adapter; real robot scripts assume vendor drivers/IPs and do not implement the evaluation plan's Move/Drop stages. |
| **P2** | **DexGANGrasp: Dexterous Generative Adversarial Grasping Synthesis for Task-Oriented Manipulation** (2024) | [repository](https://github.com/david-s-martinez/Dex-GAN-Grasp); generator/evaluator weights are stored through Git LFS under [`models`](https://github.com/david-s-martinez/Dex-GAN-Grasp/tree/main/models) | Single-view object observation; Robotiq 3-Finger hand | **3.1 generation quality**; limited **3.2/3.3** system baseline | Useful low-latency generative baseline and includes offline inference plus Panda/Robotiq execution code. The official evaluation is MAGD, not the planned force-closure/penetration suite, so export grasps and score them with the common evaluator. It has no common RoboDex lift benchmark and its real-robot path is hardware-specific; treat it as lower priority. |

### 5.2 Suggested comparison matrix

Use shared objects, seeds, object poses, point-cloud visibility, and a fixed number
of proposals per object. Report both native-hand results and any retargeted results;
otherwise retargeting error is silently charged to only some methods.

| Evaluation stage | Primary external baselines | Comparison unit |
| --- | --- | --- |
| **3.1 complete-cloud / static grasp** | DexGrasp Anything, GenDexGrasp; DexDiffuser if its expected partial observation is also reported | Per generated grasp and best-of-K: contact distance, force closure, object/hand penetration, self-penetration, joint-limit violation, diversity, generation time. Use native robot geometry; the current model may additionally report MANO-space metrics. |
| **3.1 partial-cloud ablation** | DexDiffuser, DexGraspNet 2.0, DexGANGrasp | Use exactly the same visible points and camera transforms. Do not give a watertight mesh/full cloud to one method and a single view to another. |
| **3.2 free-hand lift** | DexGrasp Anything (Shadow), DexDiffuser (Allegro), GenDexGrasp (start with Shadow), DexGraspNet 2.0 (LEAP) | Replay the predicted root and joints with the current `debug_grasp_generator_rl_env.py` close/lift sequence. Keep friction, mass, gravity, lift threshold, proposal budget, and collision geometry fixed. Report native-pose success first and retargeted-pose success separately. |
| **Section 2 cross-hand** | GenDexGrasp, AnyDexGrasp; DexGraspNet 2.0 as a LEAP-specific reference | Compare only hands supported by both the baseline and the local registry, or implement and validate a new adapter. Include per-hand failure rates and inference/optimization time. |
| **3.3 whole pick-and-place** | No verified drop-in candidate in the reviewed dexterous-grasp list | The shortlisted methods mostly output a grasp or close/lift controller, not a full approach-move-drop policy. Use their grasp as the proposal inside one shared arm planner/controller; then the grasp generator is the only changing component. Do not label native grasp-only success as whole-task success. |

### 5.3 Relevant projects not currently eligible for the no-training table

* **CrossDex** ([repository](https://github.com/PKU-RL/CrossDex)): highly relevant
  to cross-embodiment RL, but the official instructions train per-object experts,
  a DAgger policy, and retargeting networks; no downloadable policy checkpoint is
  documented. Keep it as a training-required extension, not a pretrained baseline.
* **UniDexGrasp** ([repository](https://github.com/PKU-EPIC/UniDexGrasp)): provides
  generation/policy training and evaluation code plus data, but its official README
  does not document downloadable pretrained proposal or execution-policy weights.
* **Dexonomy** ([repository](https://github.com/JYChen18/Dexonomy)): reproducible
  without learning because it is template-based optimization and supports Shadow,
  Allegro, LEAP, MANO, and Unitree G1. It is a useful non-learning oracle for 3.1,
  but it does not satisfy the requested "open model weights" condition and needs
  one annotated template per hand/grasp type.
* **DexGraspVLA**, **RobustDexGrasp**, and **Cross-Embodiment Dexterous Grasping
  with Reinforcement Learning** are scientifically relevant, but the reviewed
  public pages do not currently establish both downloadable policy weights and a
  direct no-training evaluation path. Recheck them if their release status changes.

### 5.4 Practical order

1. Integrate **DexGrasp Anything (Shadow)** and **DexDiffuser (Allegro)** first:
   both have explicit checkpoints and simulation-test paths, and together cover
   complete/partial point-cloud generation.
2. Add **GenDexGrasp (Shadow, then other supported hands)** for the cross-hand claim.
3. Add **DexGraspNet 2.0 (LEAP)** when evaluating clutter and novel categories.
4. Use **AnyDexGrasp** only after the common scene-to-execution interface exists;
   use **DexGANGrasp** if a fast older generator baseline is needed.

## 6 Evaluation Setting

### 6.1 Stage 1: Static metrics

Compared with other policy:

| Method & hand \ Datasets        | ContactDB | YCB  | EGAD | DexGraspNet |
| ------------------------------- | --------- | ---- | ---- | ----------- |
| DexGrasp Anything + Shadow Hand |           |      |      |             |
| DexGraspNet 2.0 + LEAP Hand     |           |      |      |             |
| DexDiffuser + Allegro Hand      |           |      |      |             |
| ours + Shadow Hand              |           |      |      |             |
| ours + Allegro Hand             |           |      |      |             |
| ours + Sharap Wave              |           |      |      |             |
| ours + LEAP Hand                |           |      |      |             |
| ours + Wuji                     |           |      |      |             |

**DexGrasp Anything**: Towards Universal Robotic Dexterous Grasping with Physics Awareness (CVPR 2025 Highlight)

**DexGraspNet 2.0**: Learning Generative Dexterous Grasping in Large-scale Synthetic Cluttered Scenes (CoRL 2024)

**DexDiffuser**: Generating Dexterous Grasps with Diffusion Models (RA-L 2024)

`ours` represent for `4` in ablation study.

It can also test whether the policy is suit for different hands type.

### 6.2 Stage 2: Free-hand grasp and lift

Currently only two hands are ready for the test, Sharpa wave and Wuji. So will only test those two hand type.

| Method & hand                   | ContactDB | YCB  | EGAD | DexGraspNet |
| ------------------------------- | --------- | ---- | ---- | ----------- |
| DexDiffuser + Allegro Hand      |           |      |      |             |
| DexGrasp Anything + Shadow Hand |           |      |      |             |
| 4 + Allegro Hand                |           |      |      |             |
| 4 + Shadow Hand                 |           |      |      |             |
| 4 + Sharpa Wave                 |           |      |      |             |
| 4 + Wuji                        |           |      |      |             |

### 6.3 Stage 3: Pick and Place task

Based on an existing PickandPlace gripper policy. 

Only using robot's status and objects' position as input, with no image. RL is used as learning method.

When policy predicts gripper's closing, hand's policy taking the charge. After robot hand's closure, gripper policy transport item to the destination, then drop the item by opening robot hand.

Calculate the success rate of complete task. 

| Policy & hand                    | Item1 | Item2 | Item3 | Item4 |
| -------------------------------- | ----- | ----- | ----- | ----- |
| gripper policy + Panda Gripper   |       |       |       |       |
| gripper policy + 4 + Sharpa Wave |       |       |       |       |
| gripper policy + 4 + Wuji        |       |       |       |       |

### 6.4 Ablation Study

Ablation, representing in mano:

| Ablation\Module | partial point cloud branch | complete point cloud branch | Latent alignment loss | rf   | Datasets | ContactDB | YCB  | EGAD | DexGraspNet |
| --------------- | -------------------------- | --------------------------- | --------------------- | ---- | -------- | --------- | ---- | ---- | ----------- |
| 1               | √                          |                             |                       |      | metrics  |           |      |      |             |
| 2               | √                          | √                           |                       |      |          |           |      |      |             |
| 3               | √                          | √                           | √                     |      |          |           |      |      |             |
| 4               | √                          | √                           | √                     | √    |          |           |      |      |             |

Quantitatively evaluating by DexGraspNet-like static metrics.

rf stands for contact optimization refinement.

### 6.5 Real Word Experiment

Only Wuji hand, may test grasp on a few objects, then calculating success rate of grasp.

Select some success grasp as demo.

| Method & hand | Success Rate |
| ------------- | ------------ |
| 4 + Wuji      |              |

