import tempfile
import unittest
from pathlib import Path

import torch

from anygrasp_sapien.rl.checkpoint import (
    CheckpointContractError,
    build_contract,
    load_checkpoint,
    resume_compatibility_contract,
    runtime_compatibility_contract,
    save_checkpoint,
    validate_contract,
)
from anygrasp_sapien.rl.policy import ResidualActorCritic, ResidualPolicyConfig


class CheckpointTest(unittest.TestCase):
    def test_round_trip_and_contract_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator = root / "generator.pt"
            segmentation = root / "segmentation.pt"
            generator.write_bytes(b"generator")
            segmentation.write_bytes(b"segmentation")
            contract = build_contract(
                observation_dim=4,
                action_dim=2,
                observation_fields=[{"name": "state", "size": 4}],
                action_transform_version=1,
                action_group_limits={"translation": 0.03},
                joint_names=("joint",),
                joint_limits=[[0.0, 1.0]],
                hand_type="sharpa_wave_right",
                robot_uid="robot",
                normalization={"type": "running"},
                reward={"lift_height_m": 0.10},
                environment={"env_id": "test"},
                source_generator_checkpoint=generator,
                source_segmentation_checkpoint=segmentation,
            )
            policy = ResidualActorCritic(
                4, 2, config=ResidualPolicyConfig(hidden_sizes=(8,))
            )
            path = root / "policy.pt"
            save_checkpoint(path, policy=policy, contract=contract, update=3)
            restored = ResidualActorCritic(
                4, 2, config=ResidualPolicyConfig(hidden_sizes=(8,))
            )
            payload = load_checkpoint(path, policy=restored, expected_contract=contract)
            self.assertEqual(payload["update"], 3)
            for expected, actual in zip(policy.parameters(), restored.parameters()):
                torch.testing.assert_close(expected, actual)
            with self.assertRaises(CheckpointContractError):
                load_checkpoint(
                    path,
                    expected_contract={"observation_dim": 5},
                )

    def test_runtime_compatibility_ignores_training_provenance(self):
        contract = {
            "observation_dim": 726,
            "hand_type": "sharpa_wave_right",
            "object_split": {"objects": ["train-object"]},
            "source_git_commit": "training-commit",
        }
        expected = runtime_compatibility_contract(
            {
                **contract,
                "object_split": {"objects": ["held-out-object"]},
                "source_git_commit": "evaluation-commit",
            }
        )
        self.assertNotIn("object_split", expected)
        self.assertNotIn("source_git_commit", expected)
        self.assertEqual(expected["observation_dim"], 726)

        validate_contract(expected, contract)
        with self.assertRaises(CheckpointContractError):
            validate_contract({**expected, "hand_type": "other_hand"}, contract)

        resume_expected = resume_compatibility_contract(
            {**contract, "source_git_commit": "resume-commit"}
        )
        validate_contract(resume_expected, contract)
        with self.assertRaises(CheckpointContractError):
            validate_contract(
                resume_compatibility_contract(
                    {**contract, "object_split": {"objects": ["other-object"]}}
                ),
                contract,
            )


if __name__ == "__main__":
    unittest.main()
