# Code Structure

| Directory | Responsibilities |
| --- | --- |
| `grasp_generator/` | Models, data loading and preprocessing, training, inference, hand retargeting, and contact optimization |
| `sapien_env/` | RGB-D perception, simulation scenes, and free-hand execution |
| `gripper2dex/` | Gripper PPO training and robotic arm control |
| `external policy/` | Adapters, standalone processes, and single-object execution entry points for external grasping methods |

`grasp_generator` does not depend on `sapien_env` or `gripper2dex`. Simulation
and external methods reuse its inference, retargeting, and contact optimization
interfaces. Command-line scripts parse arguments and orchestrate workflows,
while shared logic lives in the corresponding modules.

Features implemented in a single file live directly in their respective packages.
Models, datasets, inference, contact optimization, retargeting, and simulation
scenes retain dedicated directories so that code can be located by responsibility.

## Shared Interfaces

- `grasp_generator.inference.checkpoint`: Checkpoint weights, normalization, and coordinate conventions.
- `grasp_generator.inference.runtime`: Inference and retargeting workflows in world coordinates.
- `grasp_generator.refinement.semantic_contacts`: Geometric semantic contact labels.
- `grasp_generator.retargeting.hand_registry`: Hand registration and adapters.
- `grasp_generator.retargeting.grasp_export`: Mesh export for generated and optimized results.
- `sapien_env.execution`: Free-hand closing, contraction, and lifting workflows.
- `sapien_env.simulation.object_setup`: Object pose and support configuration.

## Command Entry Points

Add `code` to `PYTHONPATH` when running module commands. In PowerShell:

```powershell
$env:PYTHONPATH = "code"
python -m grasp_generator.scripts.train_grasp_generator --help
python -m sapien_env.execute_generator_grasp --help
python -m gripper2dex.train_ppo --help
```

Dataset construction entry points are in `grasp_generator.scripts.datasets`.
The PPO training shortcut is `gripper2dex/train_ppo.sh`. Validation during
training is used to monitor convergence and save checkpoints.
See each package's README for detailed arguments.
