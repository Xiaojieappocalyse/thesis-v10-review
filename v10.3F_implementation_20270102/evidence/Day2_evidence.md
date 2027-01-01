# Day 2 evidence (2027-01-02)

## Commands run

```bash
cd "07_仿真原型_可行性验证/sim"
python -m unittest discover -s tests -p "test_*.py" -v
```

Result:

```text
Ran 47 tests in 1.273s
OK
```

## New tests

- `tests/test_integration_26d.py` (7): schema contract/meta validation; all scenario Gym full episode shape; illegal action recorded fallback; no-legal-action unserved; missing cloud_allowed error; PPO v103f rejects old meta.
- `tests/test_busy_count.py` (4): pool counts/frac/pending; zero/negative slots; restricted view PermissionError; pending boundaries and `_loads`.
- `tests/test_state_integration.py` (5): legacy E0/E1 RNG sequence; E3/E4 require state; state affects alarm only; replay deterministic; different state models affect alarm only.

## Schema hash

`obs_schema_v10.3F_26D.json` (13,175 bytes):
`0e12c3d5a494c17ec254a68b803d5abf649ea1c5101b26467ffcd4595740eb58`

## Status

- Not all Day 2–4 gates closed.
- 5,790 remains NO-GO.
- Pending: E4/E4-neutral paired runner (D3-1), mask all paths (D3-2), formal PolicyContext (D3-4), full T1–T7 (D4-1), E0 regression (D4-2), statistics pre-registration (D4-3).
