import unittest

import numpy as np
import torch

from anygrasp_sapien.rl.policy import ResidualActorCritic, ResidualPolicyConfig
from anygrasp_sapien.rl.ppo import PPOConfig, PPOTrainer, compute_gae, make_rollout_batch
from anygrasp_sapien.rl.ppo import ObservationNormalizer


class PolicyTest(unittest.TestCase):
    def test_contact_encoder_is_invariant_to_point_permutation(self):
        config = ResidualPolicyConfig(
            hidden_sizes=(16,),
            contact_point_count=3,
            contact_state_size=2,
            contact_embedding_size=8,
        )
        policy = ResidualActorCritic(14, 2, config=config)
        points = torch.randn(1, 3, 4)
        state = torch.randn(1, 2)
        first = torch.cat((points.reshape(1, -1), state), dim=1)
        second = torch.cat((points[:, [2, 0, 1]].reshape(1, -1), state), dim=1)
        torch.testing.assert_close(policy(first), policy(second))

    def test_contact_normalization_shares_statistics_across_points(self):
        normalizer = ObservationNormalizer(14, point_count=3, point_feature_size=4)
        observations = torch.randn(5, 14)
        normalizer.update(observations)
        means = normalizer.mean[:12].reshape(3, 4)
        variances = normalizer.var[:12].reshape(3, 4)
        torch.testing.assert_close(means[0], means[1])
        torch.testing.assert_close(means[1], means[2])
        torch.testing.assert_close(variances[0], variances[2])

    def test_zero_initialized_mean_and_bounded_sampling(self):
        policy = ResidualActorCritic(
            4, 3, config=ResidualPolicyConfig(hidden_sizes=(16, 16))
        )
        observations = torch.zeros(8, 4)
        np.testing.assert_allclose(policy.action_mean(observations).detach().numpy(), 0.0)
        output = policy.act(observations)
        self.assertTrue(torch.all(output.action < 1.0))
        self.assertTrue(torch.all(output.action > -1.0))
        self.assertTrue(torch.isfinite(output.log_prob).all())
        deterministic = policy.act(observations, deterministic=True)
        torch.testing.assert_close(deterministic.action, torch.zeros(8, 3))

    def test_gae_one_step_is_reward_minus_value(self):
        advantages, returns = compute_gae(
            torch.tensor([2.0]),
            torch.tensor([0.5]),
            torch.tensor([1.0]),
            0.0,
        )
        torch.testing.assert_close(advantages, torch.tensor([1.5]))
        torch.testing.assert_close(returns, torch.tensor([2.0]))

    def test_ppo_updates_actor_and_zero_learning_rate_is_stable(self):
        torch.manual_seed(4)
        policy = ResidualActorCritic(3, 2, config=ResidualPolicyConfig(hidden_sizes=(8,)))
        observations = torch.randn(8, 3)
        with torch.no_grad():
            sampled = policy.act(observations)
        batch = make_rollout_batch(
            observations,
            sampled.action,
            sampled.log_prob,
            torch.linspace(-1.0, 1.0, 8),
            torch.ones(8),
            sampled.value,
        )
        trainer = PPOTrainer(
            policy,
            config=PPOConfig(
                learning_rate=1e-2,
                update_epochs=1,
                minibatch_size=8,
                entropy_coef=0.0,
                residual_anchor_coef=0.0,
            ),
        )
        before = {name: value.detach().clone() for name, value in policy.named_parameters()}
        trainer.update(batch)
        self.assertTrue(
            any(not torch.equal(before[name], value) for name, value in policy.named_parameters())
        )

        stable = ResidualActorCritic(3, 2, config=ResidualPolicyConfig(hidden_sizes=(8,)))
        stable_before = {name: value.detach().clone() for name, value in stable.named_parameters()}
        stable_trainer = PPOTrainer(
            stable,
            config=PPOConfig(
                learning_rate=0.0,
                update_epochs=1,
                minibatch_size=8,
                entropy_coef=0.0,
                residual_anchor_coef=0.0,
            ),
        )
        with torch.no_grad():
            stable_sample = stable.act(observations)
        stable_batch = make_rollout_batch(
            observations,
            stable_sample.action,
            stable_sample.log_prob,
            torch.ones(8),
            torch.ones(8),
            stable_sample.value,
        )
        stable_trainer.update(stable_batch)
        for name, value in stable.named_parameters():
            torch.testing.assert_close(value, stable_before[name])

    def test_ppo_stops_remaining_epochs_when_batch_kl_exceeds_target(self):
        torch.manual_seed(7)
        policy = ResidualActorCritic(
            3, 2, config=ResidualPolicyConfig(hidden_sizes=(8,))
        )
        observations = torch.randn(32, 3)
        with torch.no_grad():
            sampled = policy.act(observations)
        batch = make_rollout_batch(
            observations,
            sampled.action,
            sampled.log_prob,
            torch.linspace(-1.0, 1.0, 32),
            torch.ones(32),
            sampled.value,
        )
        trainer = PPOTrainer(
            policy,
            config=PPOConfig(
                learning_rate=0.1,
                update_epochs=4,
                minibatch_size=32,
                entropy_coef=0.0,
                residual_anchor_coef=0.0,
                target_kl=1e-8,
            ),
        )
        metrics = trainer.update(batch)
        self.assertTrue(metrics.stopped_early)
        self.assertEqual(metrics.update_epochs, 1)
        self.assertGreater(metrics.approx_kl, trainer.config.target_kl)


if __name__ == "__main__":
    unittest.main()
