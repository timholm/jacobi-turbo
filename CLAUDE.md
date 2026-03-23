# jacobi-turbo

## Build & Test

- Test: `make test` (runs `python3 -m pytest`)
- Lint: `make lint` (runs `python3 -m ruff check .`)
- No separate build step; single-module Python library

## Architecture

Single-module library (`jacobi_turbo.py`, ~490 lines) with no subpackages:

- **Protocols** (`TargetModel`, `DraftModel`): Abstract interfaces users implement. `TargetModel.forward()` returns per-position distributions; `DraftModel.draft()` returns n token IDs.
- **`JacobiConfig`**: Frozen dataclass with all tuning knobs (window_size, max_jacobi_iters, entropy_threshold, continuation_budget, temperature, top_k, seed).
- **Entropy helpers**: `entropy()`, `apply_temperature()`, `apply_top_k()`, `sample_from()` — pure functions operating on numpy arrays.
- **Acceptance logic**: `acceptance_prob()`, `rejection_resample()` — speculative decoding math for lossless token verification.
- **`JacobiState`**: Mutable dataclass tracking one decoding window (context, draft_tokens, converged flags, iteration count).
- **`DecodingStats`**: Mutable dataclass collecting performance metrics (tokens_generated, forward_calls, acceptance_rate, tokens_per_call).
- **`JacobiTurbo`**: Main class. `decode()` is the public entry point. Internally calls `_decode_window()` → `_init_draft()` (PAC-P) → `_verify_and_update()` (PAC-C) → `_autoregressive_step()` (fallback).

Data flow: `decode()` loops over windows → `_init_draft()` checks entropy and optionally calls draft model → `_decode_window()` runs Jacobi iterations calling `target.forward()` → `_verify_and_update()` accepts/rejects tokens with adaptive continuation → accepted tokens appended to output.

## Patterns

- **Protocol-based interfaces**: `TargetModel` and `DraftModel` use `typing.Protocol` — no base classes to inherit from, just implement the methods.
- **Frozen config**: `JacobiConfig` is a frozen dataclass; create a new one to change settings.
- **NumPy throughout**: All distributions are `np.ndarray` (shape `(V,)`, dtype float64, summing to 1). No PyTorch dependency.
- **RNG via `np.random.Generator`**: Seeded in `__init__`, used for all stochastic decisions. Same seed = deterministic output.
- **Stats reset per decode**: `self.stats` is reset at the start of each `decode()` call.
- **Test mocks**: Tests use purpose-built mock models (`DeterministicModel`, `UniformModel`, `BimodalModel`, `SimpleDraftModel`, `SequenceDraftModel`) rather than mocking frameworks.
- **Test organization**: Tests grouped by class (`TestEntropy`, `TestApplyTemperature`, `TestJacobiTurboGreedy`, `TestProactiveDrafting`, `TestAdaptiveContinuation`, `TestEdgeCases`, `TestSpeedupCharacteristics`).

## Common Tasks

- **Add a new config parameter**: Add field to `JacobiConfig`, use it in `JacobiTurbo` methods, add tests.
- **Change acceptance logic**: Modify `_should_accept_token()` for the acceptance criterion or `_verify_and_update()` for the verification loop.
- **Add a new drafting strategy**: Modify `_init_draft()` to add conditions alongside the existing entropy-threshold check.
- **Fix a bug**: Reproduce with a targeted mock model in `test_jacobi_turbo.py`, then fix in `jacobi_turbo.py`.
- **Run tests**: `make test`
- **Run lint**: `make lint`
