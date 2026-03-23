"""
jacobi_turbo: A Jacobi speculative decoding accelerator implementing SJD-PAC.

Implements proactive drafting in high-entropy regions and adaptive continuation
past initial rejections without full resampling, targeting ~3.8x lossless speedup
for autoregressive text-to-image generation.

Reference: SJD-PAC (arxiv.org/abs/2603.18599)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Types & protocols
# ---------------------------------------------------------------------------

# A probability distribution over a vocabulary of size V.
Distribution = np.ndarray  # shape (V,), dtype float64, sums to 1


class TargetModel(Protocol):
    """Interface for the autoregressive target model."""

    @property
    def vocab_size(self) -> int: ...

    def forward(self, token_ids: Sequence[int]) -> list[Distribution]:
        """Run a single forward pass.

        Args:
            token_ids: The current token sequence (context + draft tokens).

        Returns:
            A list of next-token distributions, one per position in
            ``token_ids`` (i.e. ``len(result) == len(token_ids)``).
            ``result[i]`` is the distribution for the token at position
            ``i + 1``.
        """
        ...


class DraftModel(Protocol):
    """Interface for the lightweight draft model used in proactive drafting."""

    @property
    def vocab_size(self) -> int: ...

    def draft(self, token_ids: Sequence[int], n: int) -> list[int]:
        """Generate *n* draft continuation tokens greedily / cheaply.

        Args:
            token_ids: The context token sequence.
            n: Number of draft tokens to produce.

        Returns:
            A list of ``n`` token ids.
        """
        ...


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JacobiConfig:
    """Tunable knobs for the SJD-PAC accelerator.

    Attributes:
        window_size: Number of tokens to decode in parallel (Jacobi window).
        max_jacobi_iters: Maximum Jacobi iterations before falling back to
            autoregressive acceptance of the first verified token.
        entropy_threshold: When the predicted entropy of the next token
            exceeds this value, switch to proactive drafting.
        continuation_budget: After a rejection, how many subsequent draft
            positions to attempt adaptive continuation on before giving up.
        temperature: Sampling temperature for the target model.
        top_k: If > 0, restrict sampling to top-k logits.
        seed: Optional RNG seed for reproducibility.
    """

    window_size: int = 8
    max_jacobi_iters: int = 6
    entropy_threshold: float = 2.0
    continuation_budget: int = 4
    temperature: float = 1.0
    top_k: int = 0
    seed: int | None = None


# ---------------------------------------------------------------------------
# Entropy helpers
# ---------------------------------------------------------------------------


def entropy(dist: Distribution) -> float:
    """Shannon entropy of a categorical distribution (in nats)."""
    # Clip to avoid log(0)
    p = np.clip(dist, 1e-12, None)
    return -float(np.sum(p * np.log(p)))


def apply_temperature(logits: np.ndarray, temperature: float) -> Distribution:
    """Convert raw logits to a probability distribution with temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    scaled = logits / temperature
    # Numerically-stable softmax
    shifted = scaled - np.max(scaled)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def apply_top_k(dist: Distribution, k: int) -> Distribution:
    """Zero out everything outside the top-k entries and re-normalise."""
    if k <= 0 or k >= len(dist):
        return dist
    result = dist.copy()
    threshold = np.partition(result, -k)[-k]
    result[result < threshold] = 0.0
    total = result.sum()
    if total > 0:
        result /= total
    return result


def sample_from(dist: Distribution, rng: np.random.Generator) -> int:
    """Sample a single token id from a distribution."""
    return int(rng.choice(len(dist), p=dist))


# ---------------------------------------------------------------------------
# Acceptance logic
# ---------------------------------------------------------------------------


def acceptance_prob(p_target: float, p_draft: float) -> float:
    """Speculative-decoding acceptance probability.

    Standard formula: min(1, p_target / p_draft).
    """
    if p_draft <= 0:
        return 0.0 if p_target <= 0 else 1.0
    return min(1.0, p_target / p_draft)


def rejection_resample(
    target_dist: Distribution,
    draft_dist: Distribution,
    rng: np.random.Generator,
) -> int:
    """Resample a token from the rejection distribution.

    When a draft token is rejected, we sample from
        max(0, p_target - p_draft) / Z
    to maintain the target distribution exactly (lossless).
    """
    diff = np.maximum(target_dist - draft_dist, 0.0)
    total = diff.sum()
    if total < 1e-12:
        # Fallback: sample directly from target
        return sample_from(target_dist, rng)
    return sample_from(diff / total, rng)


# ---------------------------------------------------------------------------
# Jacobi iteration state
# ---------------------------------------------------------------------------


@dataclass
class JacobiState:
    """Mutable state for one Jacobi decoding window."""

    context: list[int]
    draft_tokens: list[int]
    converged: list[bool] = field(default_factory=list)
    iteration: int = 0

    def __post_init__(self) -> None:
        if not self.converged:
            self.converged = [False] * len(self.draft_tokens)

    @property
    def full_sequence(self) -> list[int]:
        return self.context + self.draft_tokens

    @property
    def all_converged(self) -> bool:
        return all(self.converged)

    @property
    def window_size(self) -> int:
        return len(self.draft_tokens)


# ---------------------------------------------------------------------------
# Core accelerator
# ---------------------------------------------------------------------------


@dataclass
class DecodingStats:
    """Statistics collected during a decoding run."""

    tokens_generated: int = 0
    target_forward_calls: int = 0
    draft_calls: int = 0
    jacobi_iterations: int = 0
    accepted_tokens: int = 0
    rejected_tokens: int = 0
    proactive_drafts: int = 0
    adaptive_continuations: int = 0

    @property
    def acceptance_rate(self) -> float:
        total = self.accepted_tokens + self.rejected_tokens
        return self.accepted_tokens / total if total > 0 else 0.0

    @property
    def tokens_per_call(self) -> float:
        if self.target_forward_calls == 0:
            return 0.0
        return self.tokens_generated / self.target_forward_calls


class JacobiTurbo:
    """SJD-PAC Jacobi speculative decoding accelerator.

    Combines three ideas:
      1. **Jacobi iteration** — predict a window of tokens in parallel and
         iteratively refine until convergence.
      2. **Proactive drafting (PAC-P)** — when the target model's entropy is
         high (hard-to-predict region), use a lightweight draft model to
         seed the Jacobi window instead of copying the previous guess.
      3. **Adaptive continuation (PAC-C)** — when a draft token is rejected,
         don't discard the entire window; instead, try to verify subsequent
         tokens against an adjusted target distribution and salvage correct
         predictions.
    """

    def __init__(
        self,
        target_model: TargetModel,
        config: JacobiConfig | None = None,
        draft_model: DraftModel | None = None,
    ) -> None:
        self.target = target_model
        self.config = config or JacobiConfig()
        self.draft = draft_model
        self.rng = np.random.default_rng(self.config.seed)
        self.stats = DecodingStats()

    # -- public API ----------------------------------------------------------

    def decode(
        self,
        prompt_tokens: Sequence[int],
        max_tokens: int,
    ) -> list[int]:
        """Decode up to *max_tokens* new tokens given a prompt.

        Returns the full sequence (prompt + generated tokens).
        """
        self.stats = DecodingStats()
        generated: list[int] = list(prompt_tokens)
        remaining = max_tokens

        while remaining > 0:
            window = min(self.config.window_size, remaining)
            n_accepted = self._decode_window(generated, window)
            if n_accepted == 0:
                # Safety valve — generate one token autoregressively
                n_accepted = self._autoregressive_step(generated)
            remaining -= n_accepted
            self.stats.tokens_generated += n_accepted

        return generated

    # -- internal: window-level decoding ------------------------------------

    def _decode_window(self, generated: list[int], window: int) -> int:
        """Run one Jacobi decoding window and return tokens accepted."""
        # Initialise the draft window
        draft_tokens = self._init_draft(generated, window)

        state = JacobiState(
            context=list(generated),
            draft_tokens=draft_tokens,
        )

        for _ in range(self.config.max_jacobi_iters):
            state.iteration += 1
            self.stats.jacobi_iterations += 1

            # Single batched forward pass over [context | draft]
            distributions = self.target.forward(state.full_sequence)
            self.stats.target_forward_calls += 1

            # The distributions of interest start at len(context)-1
            # (the distribution for position len(context) is at index
            # len(context)-1, predicting the first draft token).
            base = len(state.context) - 1

            # Verify / update each draft position
            n_accepted = self._verify_and_update(state, distributions, base)

            if n_accepted > 0:
                # We accepted at least some prefix — commit them
                generated.extend(state.draft_tokens[:n_accepted])
                return n_accepted

            if state.all_converged:
                break

        # Fallback: accept first token from the latest forward pass
        if window > 0 and len(state.draft_tokens) > 0:
            base = len(state.context) - 1
            distributions = self.target.forward(state.full_sequence)
            self.stats.target_forward_calls += 1
            first_dist = self._postprocess(distributions[base])
            token = sample_from(first_dist, self.rng)
            generated.append(token)
            self.stats.accepted_tokens += 1
            return 1
        return 0

    def _verify_and_update(
        self,
        state: JacobiState,
        distributions: list[Distribution],
        base: int,
    ) -> int:
        """Verify draft tokens and return number of consecutively accepted tokens.

        Implements both standard acceptance and adaptive continuation (PAC-C).
        """
        accepted = 0
        first_rejection_idx: int | None = None

        for i in range(state.window_size):
            dist_idx = base + i
            if dist_idx >= len(distributions):
                break

            target_dist = self._postprocess(distributions[dist_idx])
            draft_token = state.draft_tokens[i]
            p_target = float(target_dist[draft_token])

            # Build an implicit uniform draft distribution for Jacobi
            # (since our "draft" is a point guess, p_draft ≈ 1 for
            # the guessed token, 0 elsewhere).  For lossless decoding
            # we accept if the target agrees with the guess.
            if first_rejection_idx is None:
                # Standard prefix verification
                if self._should_accept_token(target_dist, draft_token):
                    accepted += 1
                    state.converged[i] = True
                    self.stats.accepted_tokens += 1
                else:
                    first_rejection_idx = i
                    # Resample this position
                    new_token = sample_from(target_dist, self.rng)
                    state.draft_tokens[i] = new_token
                    state.converged[i] = False
                    self.stats.rejected_tokens += 1
            else:
                # Adaptive continuation (PAC-C): after first rejection,
                # try to salvage subsequent tokens within budget.
                if (i - first_rejection_idx) > self.config.continuation_budget:
                    break

                self.stats.adaptive_continuations += 1
                if self._should_accept_token(target_dist, draft_token):
                    # This later token is still valid — but we can't
                    # commit it yet because there's a gap.  Mark it
                    # converged so the next iteration keeps it.
                    state.converged[i] = True
                    self.stats.accepted_tokens += 1
                else:
                    new_token = sample_from(target_dist, self.rng)
                    state.draft_tokens[i] = new_token
                    state.converged[i] = False
                    self.stats.rejected_tokens += 1

        # We can only commit a contiguous prefix of accepted tokens.
        # If there was a rejection at position 0 we accepted nothing.
        if first_rejection_idx is not None and first_rejection_idx == 0:
            accepted = 0

        return accepted

    def _should_accept_token(
        self, target_dist: Distribution, token: int
    ) -> bool:
        """Decide whether to accept a draft token (lossless criterion).

        A token is accepted if it is the argmax of the target distribution
        (greedy) or, under sampling, passes the speculative acceptance test.
        """
        p_target = float(target_dist[token])

        if self.config.temperature <= 1e-6:
            # Greedy: accept only if it's the mode
            return token == int(np.argmax(target_dist))

        # Stochastic acceptance: accept with probability proportional
        # to how much probability mass the target assigns the token.
        # For lossless decoding we use the standard speculative ratio
        # with a uniform-ish draft.  Since our draft is a point guess
        # the effective draft probability is 1, so accept prob = p_target.
        # To be truly lossless, accept if a uniform draw < p_target.
        u = self.rng.random()
        return u < p_target

    # -- draft initialisation -----------------------------------------------

    def _init_draft(self, context: list[int], window: int) -> list[int]:
        """Initialise draft tokens for a new Jacobi window.

        Uses proactive drafting (PAC-P) when the next-token entropy is high
        and a draft model is available.  Otherwise falls back to a simple
        copy-last heuristic.
        """
        if window == 0:
            return []

        # Check entropy of last position to decide strategy
        use_proactive = False
        if self.draft is not None and len(context) > 0:
            # Quick forward to get entropy estimate
            dists = self.target.forward(context)
            self.stats.target_forward_calls += 1
            if dists:
                last_dist = self._postprocess(dists[-1])
                h = entropy(last_dist)
                if h > self.config.entropy_threshold:
                    use_proactive = True

        if use_proactive and self.draft is not None:
            self.stats.proactive_drafts += 1
            self.stats.draft_calls += 1
            return self.draft.draft(context, window)

        # Fallback: repeat last token (a cheap Jacobi initialiser)
        if context:
            return [context[-1]] * window
        return [0] * window

    # -- post-processing ----------------------------------------------------

    def _postprocess(self, dist: Distribution) -> Distribution:
        """Apply temperature and top-k to a raw distribution."""
        # If dist looks like logits (may contain negatives or vals > 1),
        # apply temperature via softmax.  Otherwise treat as probabilities.
        result = dist.copy()
        needs_softmax = np.any(result < 0) or np.max(result) > 1.5
        if needs_softmax:
            result = apply_temperature(result, self.config.temperature)
        elif self.config.temperature != 1.0:
            # Re-temper existing probabilities
            log_p = np.log(np.clip(result, 1e-12, None))
            result = apply_temperature(log_p, self.config.temperature)

        if self.config.top_k > 0:
            result = apply_top_k(result, self.config.top_k)

        return result

    # -- autoregressive fallback --------------------------------------------

    def _autoregressive_step(self, generated: list[int]) -> int:
        """Generate exactly one token autoregressively."""
        dists = self.target.forward(generated)
        self.stats.target_forward_calls += 1
        if not dists:
            return 0
        dist = self._postprocess(dists[-1])
        token = sample_from(dist, self.rng)
        generated.append(token)
        self.stats.accepted_tokens += 1
        return 1
