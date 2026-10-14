# Gripper-Hand-Adapter

Generate MANO grasps from object point clouds, retarget them to robot hands,
refine geometric finger contacts, and execute grasps in SAPIEN. The repository
also includes PPO training for two gripper pick-and-place experts.

## Repository layout

```text
Gripper-Hand-Adapter/
  README.md
  environment.yml        # Shared Conda environment
  grasp_generator/       # Models, datasets, training, inference, and retargeting
  sapien_env/            # RGB-D perception, simulation, and grasp execution
  gripper2dex/           # Gripper PPO training, tasks, and robot controllers
  checkpoints/
    gripper2dex/          # Existing PPO checkpoint files
  data/                  # Local datasets, third-party repositories, and assets (ignored)
  outputs/               # Generator training and execution results (ignored)
  runs/                  # PPO logs and training checkpoints (ignored)
```

The three Python packages live at the repository root. Run module commands
from this directory; no additional `PYTHONPATH` setting is required.
`data/`, `outputs/`, and `runs/` are created or populated when needed.

| Package | Responsibilities | Documentation |
| --- | --- | --- |
| `grasp_generator` | Data preparation, grasp models, training, inference, MANO-to-robot retargeting, and contact refinement | [Generator guide](grasp_generator/README.md) |
| `sapien_env` | RGB-D point-cloud fusion, simulation scenes, free-hand closing, and lifting | [Simulation guide](sapien_env/README.md) |
| `gripper2dex` | PPO experts, demonstration loading, pick-and-place tasks, and arm controllers | [PPO guide](gripper2dex/README.md) |

`grasp_generator` does not depend on the other two packages. `sapien_env`
reuses its inference, retargeting, and refinement interfaces. Command-line
entry points orchestrate workflows; shared logic stays in the relevant package.
Keep package-specific scripts with their package. Add `docs/`, `configs/`, or
`tests/` when they contain actual project documentation, reusable configurations,
or tests; these directories are not ignored.

## Environment

The environment targets Python 3.10, PyTorch 2.6, CUDA 12.4, SAPIEN 3.0.3,
and ManiSkill 3.0.0b22. GPU simulation and rendering require a compatible
Linux/NVIDIA setup. PyTorch 2.6 is installed through pip because its official
releases no longer provide Conda packages.

```bash
conda env create -f environment.yml
conda activate grasp-generator
```

Datasets, licensed MANO models, robot meshes, and external repositories must
be supplied separately. See the package guides for the required asset paths
and command-line overrides. In particular, PPO robot assets belong under
`gripper2dex/task/assets/`; they are not included in this checkout.

## Entry points

Run from the repository root after installing the environment:

```bash
python -m grasp_generator.scripts.train_grasp_generator --help
python -m sapien_env.execute_generator_grasp --help
python -m gripper2dex.train_ppo --help
```

Dataset builders live in `grasp_generator.scripts.datasets`. PPO training
shortcuts are provided by `gripper2dex/train_ppo.sh`; their interpreter,
asset paths, and demonstration paths can be overridden with environment variables.

The existing PPO weights are in [checkpoints/gripper2dex](checkpoints/README.md).
Generator weights and datasets are supplied separately. Keep future large model
releases in release assets or Git LFS rather than accumulating training files
in the source packages.

## Shared interfaces

- `grasp_generator.inference.checkpoint`: Weights, normalization, and coordinate conventions.
- `grasp_generator.inference.runtime`: World-coordinate inference and retargeting workflows.
- `grasp_generator.refinement.semantic_contacts`: Geometric semantic contact labels.
- `grasp_generator.retargeting.hand_registry`: Hand registration and adapters.
- `grasp_generator.retargeting.grasp_export`: Generated and optimized mesh export.
- `sapien_env.execution`: Free-hand closing, contraction, and lifting workflows.
- `sapien_env.simulation.object_setup`: Object pose and support configuration.
