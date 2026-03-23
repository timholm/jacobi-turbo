# jacobi-turbo

Jacobi speculative decoding accelerator for autoregressive text-to-image models, implementing SJD-PAC for ~3.8x lossless speedup.

## What it does

Autoregressive text-to-image models are slow because they generate tokens one at a time, and standard speculative decoding suffers from low acceptance rates in high-entropy visual regions. jacobi-turbo implements SJD-PAC (Speculative Jacobi Decoding with Proactive drafting and Adaptive Continuation) from [arxiv.org/abs/2603.18599](https://arxiv.org/abs/2603.18599), combining parallel Jacobi iteration with entropy-aware draft seeding and post-rejection token salvaging to achieve ~3.8x lossless speedup.

## Install

```bash
pip install -e .
```

Requires Python 3.11+ and NumPy.

## Usage

### Basic decoding with a target model

```python
from jacobi_turbo import JacobiTurbo, JacobiConfig

# Implement the TargetModel protocol
class MyModel:
    @property
    def vocab_size(self) -> int:
        return 8192

    def forward(self, token_ids):
        # Return list of next-token distributions, one per input position
        ...

config = JacobiConfig(window_size=8, temperature=1.0, seed=42)
turbo = JacobiTurbo(MyModel(), config)
output = turbo.decode(prompt_tokens=[1, 2, 3], max_tokens=256)

print(f"Tokens/call: {turbo.stats.tokens_per_call:.2f}")
print(f"Acceptance rate: {turbo.stats.acceptance_rate:.1%}")
```

### With proactive drafting via a draft model

```python
from jacobi_turbo import JacobiTurbo, JacobiConfig

class MyDraftModel:
    @property
    def vocab_size(self) -> int:
        return 8192

    def draft(self, token_ids, n):
        # Generate n draft tokens cheaply
        ...

config = JacobiConfig(
    window_size=8,
    entropy_threshold=2.0,  # Use draft model when entropy exceeds this
    continuation_budget=4,  # Try 4 positions past first rejection
    seed=42,
)
turbo = JacobiTurbo(MyModel(), config, draft_model=MyDraftModel())
output = turbo.decode([1, 2, 3], max_tokens=256)
```

## API

### `JacobiConfig(window_size, max_jacobi_iters, entropy_threshold, continuation_budget, temperature, top_k, seed)`

Configuration dataclass (frozen).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `window_size` | `int` | `8` | Tokens to decode in parallel per Jacobi window |
| `max_jacobi_iters` | `int` | `6` | Max refinement iterations before autoregressive fallback |
| `entropy_threshold` | `float` | `2.0` | Shannon entropy (nats) above which proactive drafting activates |
| `continuation_budget` | `int` | `4` | Positions to verify past first rejection (PAC-C) |
| `temperature` | `float` | `1.0` | Sampling temperature for the target model |
| `top_k` | `int` | `0` | Top-k filtering; 0 disables |
| `seed` | `int \| None` | `None` | RNG seed for reproducibility |

### `JacobiTurbo(target_model, config=None, draft_model=None)`

Main accelerator class.

- **`decode(prompt_tokens: Sequence[int], max_tokens: int) -> list[int]`** — Decode up to `max_tokens` new tokens. Returns the full sequence (prompt + generated).
- **`stats: DecodingStats`** — Statistics from the last `decode()` call.

### `DecodingStats`

| Property | Type | Description |
|----------|------|-------------|
| `tokens_generated` | `int` | Total tokens produced |
| `target_forward_calls` | `int` | Number of target model forward passes |
| `draft_calls` | `int` | Number of draft model calls |
| `jacobi_iterations` | `int` | Total Jacobi iterations |
| `accepted_tokens` | `int` | Tokens accepted from drafts |
| `rejected_tokens` | `int` | Tokens rejected |
| `proactive_drafts` | `int` | Times proactive drafting activated |
| `adaptive_continuations` | `int` | Times adaptive continuation was attempted |
| `acceptance_rate` | `float` | `accepted / (accepted + rejected)` |
| `tokens_per_call` | `float` | `tokens_generated / target_forward_calls` (effective speedup) |

### Protocols

**`TargetModel`** — Must implement:
- `vocab_size: int` (property)
- `forward(token_ids: Sequence[int]) -> list[Distribution]` — Returns one distribution per input position

**`DraftModel`** — Must implement:
- `vocab_size: int` (property)
- `draft(token_ids: Sequence[int], n: int) -> list[int]` — Returns `n` draft token IDs

### Helper functions

- **`entropy(dist) -> float`** — Shannon entropy in nats
- **`apply_temperature(logits, temperature) -> Distribution`** — Softmax with temperature scaling
- **`apply_top_k(dist, k) -> Distribution`** — Zero out entries outside top-k, renormalize
- **`sample_from(dist, rng) -> int`** — Sample one token ID from a distribution
- **`acceptance_prob(p_target, p_draft) -> float`** — Speculative decoding acceptance probability: `min(1, p_target/p_draft)`
- **`rejection_resample(target_dist, draft_dist, rng) -> int`** — Sample from `max(0, p_target - p_draft)` for lossless rejection

## Architecture

Single-module Python library in `jacobi_turbo.py`:

- **Protocols** (`TargetModel`, `DraftModel`) — Interfaces users implement to plug in their models
- **`JacobiConfig`** — Frozen dataclass holding all tunable parameters
- **Entropy helpers** (`entropy`, `apply_temperature`, `apply_top_k`, `sample_from`) — Distribution manipulation utilities
- **Acceptance logic** (`acceptance_prob`, `rejection_resample`) — Speculative decoding math
- **`JacobiState`** — Mutable state tracking one Jacobi decoding window (context, draft tokens, convergence)
- **`DecodingStats`** — Statistics collector for profiling speedup
- **`JacobiTurbo`** — Core accelerator orchestrating Jacobi iteration, proactive drafting (PAC-P), and adaptive continuation (PAC-C)

Tests live in `test_jacobi_turbo.py` with mock models (`DeterministicModel`, `UniformModel`, `BimodalModel`) and cover entropy helpers, acceptance logic, greedy/stochastic decoding, proactive drafting, adaptive continuation, and edge cases.

## License

MIT
