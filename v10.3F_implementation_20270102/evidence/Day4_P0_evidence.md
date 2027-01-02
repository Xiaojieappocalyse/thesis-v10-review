# Day 4 P0 evidence (2027-01-02)

## Test run

```bash
cd "07_仿真原型_可行性验证/sim"
python -m unittest discover -s tests -p "test_*.py"
```

```text
Ran 71 tests in 10.4s
OK
```

## P0 fixes implemented in this increment

- **P0-1 PolicyContext enforcement**
  - `policy_context.py`: `GuardedTask` / `GuardedPool` proxies + `guard_decision()` + `require_guarded()`.
  - `policies_v103f.py` / `eval_v103f.py` policy entries reject raw unguarded calls with `TypeError`.
  - `GuardedTask` / `GuardedPool` block `_task` / `_pool` internal refs; hidden fields raise `PermissionError`.
  - `scenario_runner_v103f.run_policy_v103f` passes guarded task/pools to every policy; direct access to `task.output_tokens`, `task.cloud_net`, `pool.busy_count()` now raises inside runner.
  - Tests: `test_day4_p0.py::TestPolicyContextEnforce`, `TestPolicyContextNoBypass`; legacy `policies.make_policies` through guard also works without hidden access.
- **P0-2 keyed RNG**
  - `rng_keyed.py`: keyed seed = SHA256(`master_seed|event_type|task_id|event_id`); order-independent.
  - `policies_v103f.B3Policy` uses `keyed_uniform(seed, "b3_epsilon", task.tid, 0)`; removed stateful `self.rng`.
  - Tests: `TestKeyedRNG`.
- **P0-3 intervention audit**
  - `scenario_runner_v103f.intervention_audit` / `assert_intervention_boundary`: tasks/state hashes, physical mask equality, mask formula match, mask diff only business, same-action probe (reward/execution/next obs 1–25).
  - Tests: `TestInterventionAudit`.
- **P0-4 MaskedDQN semantics**
  - `MaskedDQN.train` now raises on nonterminal all-False next mask (no silent zero bootstrap); terminal episode returns `terminated=True, truncated=False` in `gym_env_v103f` so task-stream exhaustion is terminal.
  - `masked_target_max(q, mask, dones)` refuses nonterminal all-False; terminal all-False → 0.
  - Tests: `TestMaskedDQNBoundaries` (target semantics + replay mask alignment) + existing MaskedDQN smoke.
- **P0-6 experiment manifest**
  - `experiment_manifest.py`: fields `code_commit`, `obs_schema_hash`, `checkpoint_hash`, `scenario_config_hash`, `seed_manifest`, `policy_version`, `reward_version`, `rng_version`; `manifest_hash` / `verify_manifest`.
  - Tests: `TestManifestAndSchema::test_manifest_and_hash`.
- **P1-8 schema semantics + P1-9 PPO all-False end-to-end + P1-10 audit fields**
  - 26D schema tests check all 26 dims fields/ranges/finite/one-hot.
  - runner test for PPO/None all-False: unserved recorded, task consumed, no silent fallback to cloud.
  - env/runner events add `seed/episode_id/simulation_step/mask_source/fallback_reason_code/environment_state_hash`.
- **P0-5 valid 26D DQN checkpoint**
  - Automated `tests/test_day4_checkpoint.py::TestValidCheckpointRoundtrip`: 26D env DQN train 4 steps, save, metadata with obs_version/hash, `load_dqn_v103f` load, observation_space=(26,), predict; wrong schema hash rejected; cleanup safe.
- **P0-3 all-policy intervention path audit**
  - `scenario_runner_v103f.policy_path_audit`: covers Static, EDF, Greedy, B3-2, PPO, DQN; verifies mask diffs only business bits and events identical before first mask diff; test passes.

## Still open (not claimed pass)

- 26D evaluate CLI/CSV/formal output directory; C-03 E1 semantics freeze; T7 E0 golden regression; statistics pre-registration; independent clean-env rerun; full Gate B/C raw evidence.
- **5,790 remains NO-GO.**
