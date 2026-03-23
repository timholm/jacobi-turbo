# jacobi-turbo

## Overview

A Jacobi speculative decoding accelerator implementing SJD-PAC (Speculative Jacobi Decoding with Proactive drafting and Adaptive Continuation) for autoregressive text-to-image models. Combines parallel Jacobi iteration, entropy-aware proactive drafting, and post-rejection adaptive continuation to achieve ~3.8x lossless speedup. Single-module Python library using NumPy.

## Quick Start

```bash
pip install -e .
make test
```

## Key Files

- `jacobi_turbo.py` — Entire library: `TargetModel`/`DraftModel` protocols, `JacobiConfig`, entropy/acceptance helpers, `JacobiState`, `DecodingStats`, and `JacobiTurbo` accelerator class
- `test_jacobi_turbo.py` — Full test suite with mock models covering helpers, acceptance logic, greedy/stochastic decoding, proactive drafting, adaptive continuation, edge cases, and speedup verification
- `pyproject.toml` — Project metadata (Python 3.11+, setuptools)
- `Makefile` — `make test` (pytest), `make lint` (ruff)
- `SPEC.md` — Original requirements and design rationale

## How to Extend

- **New config parameter**: Add a field to `JacobiConfig` (frozen dataclass), reference it in the relevant `JacobiTurbo` method, add tests.
- **New drafting strategy**: Add logic to `JacobiTurbo._init_draft()` alongside the existing entropy-threshold branch.
- **Custom acceptance criterion**: Modify `JacobiTurbo._should_accept_token()` for per-token decisions or `_verify_and_update()` for the verification loop structure.
- **New helper function**: Add to the helpers section of `jacobi_turbo.py`, follow the pure-function pattern (take numpy arrays, return values).
- **Interfaces**: Implement `TargetModel` protocol (needs `vocab_size` property and `forward()` method) or `DraftModel` protocol (needs `vocab_size` property and `draft()` method). No base class inheritance required.

## Testing

- **Run**: `make test` (or `python3 -m pytest`)
- **Add tests**: Add test classes/methods to `test_jacobi_turbo.py`. Use the existing mock models (`DeterministicModel` for predictable sequences, `UniformModel` for max-entropy, `BimodalModel` for mixed entropy, `SimpleDraftModel`/`SequenceDraftModel` for draft testing).
- **Strategy**: Unit tests for helper functions, integration tests for full `decode()` runs with mock models, edge case tests for boundary conditions (empty prompt, zero tokens, single-token window). Tests verify both correctness and speedup characteristics.
