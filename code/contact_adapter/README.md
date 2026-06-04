# Contact Adapter

Current focus: gripper-policy simulation rollout collection for local,
gripper-conditioned hand-adapter data.

## Layout

- `plan.md`: active project plan and progress checklist.
- `interfaces/policy.py`: normalized gripper Policy_A input/output contract.
- `interfaces/sim_backend.py`: simulator backend contract and contact
  projection utilities.
- `policies/vgn_policy.py`: VGN-to-`PolicyInterface` adapter.
- `dataset/dataset_schema.py`: LeRobot-compatible row plus sidecar export
  schema.
- `scripts/sim/`: simulation asset and backend utilities.
- `scripts/data_collection/`: rollout collection and dataset export utilities.
- `env/`: environment setup notes and dependency files, including AnyGrasp and
  VGN setup.

Run package imports from the repository root with:

```bash
PYTHONPATH=code python -c "from contact_adapter.interfaces.policy import PolicyInterface"
```

Run a minimal VGN baseline smoke test with:

```bash
PYTHONPATH=code MPLCONFIGDIR=/tmp/mplconfig-vgn \
/data/home/wjh/miniforge3/envs/vgn/bin/python \
  code/contact_adapter/scripts/data_collection/run_vgn_baseline.py \
  --vgn-repo data/githubRepo/vgn \
  --output-root outputs/contact_adapter/vgn_baseline_smoke \
  --description smoke \
  --scene pile \
  --object-set blocks \
  --num-objects 1 \
  --num-rounds 1 \
  --seed 7
```
