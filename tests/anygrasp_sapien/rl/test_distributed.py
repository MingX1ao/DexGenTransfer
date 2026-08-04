import unittest

from anygrasp_sapien.rl.distributed import (
    DistributedContext,
    shard_episode_indices,
)
from anygrasp_sapien.scripts.train.train_grasp_generator_rl import (
    _canonical_backend,
    _local_backend,
    merge_rollouts,
)


class DistributedRolloutTest(unittest.TestCase):
    def test_global_episode_batch_is_partitioned_without_overlap(self):
        shards = [
            list(
                shard_episode_indices(
                    19, DistributedContext(True, rank, rank, 8)
                )
            )
            for rank in range(8)
        ]
        self.assertEqual(sorted(index for shard in shards for index in shard), list(range(19)))
        self.assertEqual([len(shard) for shard in shards], [3, 3, 3, 2, 2, 2, 2, 2])

    def test_rollout_merge_preserves_rank_counts(self):
        first = _rollout([1.0, 2.0])
        second = _rollout([3.0])
        empty = _rollout([])
        merged = merge_rollouts([first, second, empty])
        self.assertEqual(merged["rewards"], [1.0, 2.0, 3.0])
        self.assertEqual(merged["episodes_per_rank"], [2, 1, 0])

    def test_gpu_backends_are_rank_local_but_contract_is_stable(self):
        self.assertEqual(_local_backend("physx_cuda", 5), "physx_cuda:5")
        self.assertEqual(_local_backend("sapien_cuda:2", 5), "sapien_cuda:2")
        self.assertEqual(_canonical_backend("physx_cuda:5"), "physx_cuda")


def _rollout(rewards):
    count = len(rewards)
    return {
        "raw_observations": list(range(count)),
        "policy_observations": list(range(count)),
        "actions": list(range(count)),
        "log_probs": list(range(count)),
        "values": list(range(count)),
        "rewards": rewards,
        "successes": [False] * count,
        "failures": ["lost_after_close"] * count,
        "reward_terms": [{} for _ in rewards],
        "retarget_errors": [{} for _ in rewards],
        "placement_displacements_m": [0.0] * count,
        "rank": 0,
    }


if __name__ == "__main__":
    unittest.main()
