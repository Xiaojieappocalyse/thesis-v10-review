# Day 3 evidence (2027-01-02)

## Test run

```bash
cd "07_仿真原型_可行性验证/sim"
python -m unittest discover -s tests -p "test_*.py" -v
```

```text
Ran 57 tests in 2.579s
OK
```

## D3-0 smoke

- `evaluate_v103f("E4", seeds=(1,), load_mult=0.2, policies=("static_rule","edf","greedy_ept"))`
  - rows=3, events=2052, n_tasks=684
  - `obs_version="26d-v10.3F"`, schema hash `0e12c3d5a494c17ec254a68b803d5abf649ea1c5101b26467ffcd4595740eb58`
- DQN loader rejects metadata lacking 26D version/schema hash before `DQN.load`.

## D3-1 pairing audit

- seed=42, load_mult=0.2, state_model=RunStateModel(seed=42)
- tasks hash (E4 == E4-neutral): `03041cf5ec599b13…`
- state hash: `4a604a93b869539b…`
- obs 1–25 equal: True; E4 dim26=0 / E4-neutral dim26=1 on alarm cloud_allowed=False fixture.
- tamper one task deadline -> `assert_pair_contract` raises AssertionError.

## D3-2/D3-3/D3-4

- All rule/Static/EDF/B3 variants legal on `cloud_allowed=False`.
- PPO mask all-False returns None without calling predict.
- `masked_target_max(Q=[[10,9,8,100]], mask=[[1,1,1,0]])` = 10 (not 100); all-False masks -> 0.
- `MaskedDQN` online predict + learn 6 steps smoke OK.
- event logs distinguish illegal request/forced fallback vs unserved vs normal legal.
- PolicyContext denies `task.output_tokens`, `pool.busy_count_true`; restricted view `busy_count()` raises PermissionError.

## Status

5,790 remains NO-GO. Day 4 pending: T7/E0 regression, formal eval runner/DQN valid checkpoint load, C-03 freeze, statistics pre-registration, remaining integration.
