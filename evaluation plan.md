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

quantitative evaluation using static metrics. Using the initial mano representation to avoid retargeting error.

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

