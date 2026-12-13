---
paths:
  - "tests/**"
  - "scripts/validate.py"
---
# Testing

- **Tests before implementation.** A test must fail on wrong results, not only on crashes: assert values, counts and invariants, and check that a deliberately broken input is detected.
- **Three kinds of test:**
  1. Unit tests on synthetic data (hand-checked numbers, both attacking directions, edge cases: no extra time, red cards, missing files, empty possessions).
  2. Golden tests on the reference match (World Cup 2026 final, 5828004): score 1-0 a.e.t., Argentina 0 shots in the first 90', E. Fernández sent off at 92', Ferrán Torres goal in the second half of extra time, Wyscout pure possession 42:58 / 23:22.
  3. Hook and configuration tests (`tests/test_hooks.py`, `tests/test_config.py`).
- Mark tests that load the full tracking file with `@pytest.mark.slow`; the PostToolUse hook runs only `-m "not slow"`.
- Skip (not fail) when the reference data is absent, using the markers in `tests/conftest.py`.
- Output must stay short: `-q --tb=line`. Never print DataFrames in assertions; assert on scalars.
- After a change, record the result with `scripts/validate.py --fast|--full` (the Stop hook checks it).
- The test-validator never approves its own implementation; the code-reviewer reviews tests too.
