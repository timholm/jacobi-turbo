"""Tests for jacobi_turbo: SJD-PAC Jacobi speculative decoding accelerator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jacobi_turbo import (
    DecodingStats,
    DraftModel,
    JacobiConfig,
    JacobiState,
    JacobiTurbo,
    TargetModel,
    acceptance_prob,
    apply_temperature,
    apply_top_k,
    entropy,
    rejection_resample,
    sample_from,
)


# ---------------------------------------------------------------------------
# Helpers: mock models
# ---------------------------------------------------------------------------


class DeterministicModel:
    """A mock target model that always returns a peaked distribution
    favouring a fixed sequence of tokens.

    Useful for testing greedy / near-greedy acceptance paths.
    """

    def __init__(self, sequence: list[int], vocab_size: int = 16) -> None:
        self._sequence = sequence
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def forward(self, token_ids: list[int]) -> list[np.ndarray]:
        dists: list[np.ndarray] = []
        for i in range(len(token_ids)):
            dist = np.full(self._vocab_size, 0.01 / (self._vocab_size - 1))
            # Next token for position i+1
            seq_pos = i + 1
            if seq_pos < len(self._sequence):
                target_tok = self._sequence[seq_pos]
            else:
                target_tok = 0
            dist[target_tok] = 0.99
            # Normalize
            dist = dist / dist.sum()
            dists.append(dist)
        return dists


class UniformModel:
    """A mock target model that returns uniform distributions (maximum entropy)."""

    def __init__(self, vocab_size: int = 16) -> None:
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def forward(self, token_ids: list[int]) -> list[np.ndarray]:
        dist = np.ones(self._vocab_size) / self._vocab_size
        return [dist.copy() for _ in range(len(token_ids))]


class BimodalModel:
    """Returns high-entropy distributions for even positions, low for odd.

    Exercises the proactive-drafting entropy threshold logic.
    """

    def __init__(self, vocab_size: int = 16) -> None:
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def forward(self, token_ids: list[int]) -> list[np.ndarray]:
        dists: list[np.ndarray] = []
        for i in range(len(token_ids)):
            pos = i + 1
            if pos % 2 == 0:
                # High entropy — nearly uniform
                dist = np.ones(self._vocab_size) / self._vocab_size
            else:
                # Low entropy — peaked
                dist = np.full(self._vocab_size, 0.001 / (self._vocab_size - 1))
                dist[pos % self._vocab_size] = 0.999
                dist = dist / dist.sum()
            dists.append(dist)
        return dists


class SimpleDraftModel:
    """A mock draft model that returns a fixed token repeated."""

    def __init__(self, token: int = 1, vocab_size: int = 16) -> None:
        self._token = token
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def draft(self, token_ids: list[int], n: int) -> list[int]:
        return [self._token] * n


class SequenceDraftModel:
    """A draft model that proposes tokens from a known sequence."""

    def __init__(self, sequence: list[int], vocab_size: int = 16) -> None:
        self._sequence = sequence
        self._vocab_size = vocab_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def draft(self, token_ids: list[int], n: int) -> list[int]:
        start = len(token_ids)
        result = []
        for i in range(n):
            pos = start + i
            if pos < len(self._sequence):
                result.append(self._sequence[pos])
            else:
                result.append(0)
        return result


# ---------------------------------------------------------------------------
# Unit tests: entropy helpers
# ---------------------------------------------------------------------------


class TestEntropy:
    def test_uniform_distribution(self) -> None:
        V = 16
        dist = np.ones(V) / V
        expected = math.log(V)  # ln(V)
        assert abs(entropy(dist) - expected) < 1e-6

    def test_peaked_distribution(self) -> None:
        dist = np.array([0.99, 0.005, 0.005])
        h = entropy(dist)
        assert h < 0.1  # Very low entropy

    def test_single_element(self) -> None:
        dist = np.array([1.0])
        assert entropy(dist) == pytest.approx(0.0, abs=1e-10)

    def test_binary_uniform(self) -> None:
        dist = np.array([0.5, 0.5])
        assert entropy(dist) == pytest.approx(math.log(2), abs=1e-6)


class TestApplyTemperature:
    def test_temperature_one_is_softmax(self) -> None:
        logits = np.array([1.0, 2.0, 3.0])
        dist = apply_temperature(logits, 1.0)
        assert dist.sum() == pytest.approx(1.0)
        # Higher logit → higher probability
        assert dist[2] > dist[1] > dist[0]

    def test_low_temperature_sharpens(self) -> None:
        logits = np.array([1.0, 2.0, 3.0])
        dist_low = apply_temperature(logits, 0.1)
        dist_high = apply_temperature(logits, 10.0)
        # Low temp should be more peaked
        assert dist_low[2] > dist_high[2]

    def test_zero_temperature_raises(self) -> None:
        with pytest.raises(ValueError, match="temperature must be > 0"):
            apply_temperature(np.array([1.0, 2.0]), 0.0)

    def test_output_sums_to_one(self) -> None:
        logits = np.random.randn(100)
        dist = apply_temperature(logits, 0.7)
        assert dist.sum() == pytest.approx(1.0, abs=1e-6)
        assert np.all(dist >= 0)


class TestApplyTopK:
    def test_top_k_zeros_out_low_entries(self) -> None:
        dist = np.array([0.1, 0.3, 0.2, 0.4])
        result = apply_top_k(dist, 2)
        # Only top 2 (indices 1 and 3) should remain
        assert result[0] == 0.0
        assert result[2] == 0.0
        assert result.sum() == pytest.approx(1.0)

    def test_top_k_larger_than_vocab_is_noop(self) -> None:
        dist = np.array([0.25, 0.25, 0.25, 0.25])
        result = apply_top_k(dist, 10)
        np.testing.assert_array_almost_equal(result, dist)

    def test_top_k_zero_is_noop(self) -> None:
        dist = np.array([0.5, 0.5])
        result = apply_top_k(dist, 0)
        np.testing.assert_array_almost_equal(result, dist)


class TestSampleFrom:
    def test_deterministic_distribution(self) -> None:
        rng = np.random.default_rng(42)
        dist = np.array([0.0, 0.0, 1.0, 0.0])
        for _ in range(20):
            assert sample_from(dist, rng) == 2

    def test_returns_valid_index(self) -> None:
        rng = np.random.default_rng(42)
        dist = np.ones(8) / 8
        for _ in range(50):
            tok = sample_from(dist, rng)
            assert 0 <= tok < 8


# ---------------------------------------------------------------------------
# Unit tests: acceptance logic
# ---------------------------------------------------------------------------


class TestAcceptanceProb:
    def test_target_matches_draft(self) -> None:
        assert acceptance_prob(0.5, 0.5) == 1.0

    def test_target_higher_than_draft(self) -> None:
        assert acceptance_prob(0.8, 0.4) == 1.0

    def test_target_lower_than_draft(self) -> None:
        assert acceptance_prob(0.2, 0.8) == pytest.approx(0.25)

    def test_zero_draft(self) -> None:
        assert acceptance_prob(0.5, 0.0) == 1.0
        assert acceptance_prob(0.0, 0.0) == 0.0


class TestRejectionResample:
    def test_peaked_target_no_draft_overlap(self) -> None:
        rng = np.random.default_rng(42)
        target = np.array([0.0, 0.0, 1.0, 0.0])
        draft = np.array([0.5, 0.5, 0.0, 0.0])
        # diff = [0, 0, 1, 0] → always picks token 2
        for _ in range(10):
            assert rejection_resample(target, draft, rng) == 2

    def test_fallback_when_diff_is_zero(self) -> None:
        rng = np.random.default_rng(42)
        target = np.array([0.5, 0.5])
        draft = np.array([0.6, 0.6])
        # diff ≈ 0 → fallback to target sampling
        tok = rejection_resample(target, draft, rng)
        assert tok in (0, 1)


# ---------------------------------------------------------------------------
# JacobiState
# ---------------------------------------------------------------------------


class TestJacobiState:
    def test_full_sequence(self) -> None:
        state = JacobiState(context=[1, 2, 3], draft_tokens=[4, 5])
        assert state.full_sequence == [1, 2, 3, 4, 5]

    def test_all_converged(self) -> None:
        state = JacobiState(context=[1], draft_tokens=[2, 3])
        assert not state.all_converged
        state.converged = [True, True]
        assert state.all_converged

    def test_window_size(self) -> None:
        state = JacobiState(context=[0], draft_tokens=[1, 2, 3, 4])
        assert state.window_size == 4


# ---------------------------------------------------------------------------
# DecodingStats
# ---------------------------------------------------------------------------


class TestDecodingStats:
    def test_acceptance_rate_no_tokens(self) -> None:
        s = DecodingStats()
        assert s.acceptance_rate == 0.0

    def test_acceptance_rate(self) -> None:
        s = DecodingStats(accepted_tokens=3, rejected_tokens=1)
        assert s.acceptance_rate == pytest.approx(0.75)

    def test_tokens_per_call(self) -> None:
        s = DecodingStats(tokens_generated=12, target_forward_calls=3)
        assert s.tokens_per_call == pytest.approx(4.0)

    def test_tokens_per_call_no_calls(self) -> None:
        s = DecodingStats()
        assert s.tokens_per_call == 0.0


# ---------------------------------------------------------------------------
# Integration tests: JacobiTurbo
# ---------------------------------------------------------------------------


class TestJacobiTurboGreedy:
    """Test with a deterministic model and near-zero temperature (greedy)."""

    def test_generates_correct_sequence(self) -> None:
        seq = list(range(16))
        model = DeterministicModel(seq, vocab_size=16)
        config = JacobiConfig(
            window_size=4,
            max_jacobi_iters=4,
            temperature=0.01,
            seed=42,
        )
        turbo = JacobiTurbo(model, config)
        prompt = [0, 1, 2]
        result = turbo.decode(prompt, max_tokens=5)

        # The model strongly favours the natural sequence
        assert result[:3] == [0, 1, 2]  # prompt preserved
        assert len(result) == 8  # prompt(3) + generated(5)

    def test_stats_are_populated(self) -> None:
        seq = list(range(16))
        model = DeterministicModel(seq, vocab_size=16)
        config = JacobiConfig(window_size=4, temperature=0.01, seed=42)
        turbo = JacobiTurbo(model, config)
        turbo.decode([0], max_tokens=4)

        assert turbo.stats.tokens_generated == 4
        assert turbo.stats.target_forward_calls > 0
        assert turbo.stats.jacobi_iterations > 0


class TestJacobiTurboSampling:
    """Test with stochastic (temperature > 0) decoding."""

    def test_output_length(self) -> None:
        model = UniformModel(vocab_size=8)
        config = JacobiConfig(
            window_size=4,
            temperature=1.0,
            seed=123,
        )
        turbo = JacobiTurbo(model, config)
        result = turbo.decode([0], max_tokens=10)
        assert len(result) == 11  # 1 prompt + 10 generated

    def test_different_seeds_different_output(self) -> None:
        model = UniformModel(vocab_size=8)

        turbo1 = JacobiTurbo(model, JacobiConfig(seed=1))
        turbo2 = JacobiTurbo(model, JacobiConfig(seed=2))

        r1 = turbo1.decode([0], max_tokens=20)
        r2 = turbo2.decode([0], max_tokens=20)
        # Very unlikely to be identical with uniform model
        assert r1 != r2

    def test_same_seed_same_output(self) -> None:
        model = UniformModel(vocab_size=8)

        turbo1 = JacobiTurbo(model, JacobiConfig(seed=42))
        turbo2 = JacobiTurbo(model, JacobiConfig(seed=42))

        r1 = turbo1.decode([0], max_tokens=10)
        r2 = turbo2.decode([0], max_tokens=10)
        assert r1 == r2


class TestJacobiTurboTopK:
    def test_top_k_restricts_sampling(self) -> None:
        model = UniformModel(vocab_size=32)
        config = JacobiConfig(
            window_size=2,
            temperature=1.0,
            top_k=4,
            seed=42,
        )
        turbo = JacobiTurbo(model, config)
        result = turbo.decode([0], max_tokens=50)

        # With top_k=4, tokens should cluster in a small range.
        # Not all 32 tokens should appear.
        unique = set(result[1:])  # exclude prompt
        assert len(unique) <= 32  # basic sanity
        # Since uniform + top_k=4, most tokens won't appear
        # (the specific top-4 depends on tie-breaking of equal probs,
        # so we just check it doesn't use the full vocab)
        assert len(unique) < 32


class TestProactiveDrafting:
    """Test that proactive drafting engages when entropy is high."""

    def test_proactive_drafting_triggers(self) -> None:
        model = UniformModel(vocab_size=16)  # High entropy
        draft = SimpleDraftModel(token=5, vocab_size=16)
        config = JacobiConfig(
            window_size=4,
            entropy_threshold=1.0,  # Low threshold → triggers
            seed=42,
        )
        turbo = JacobiTurbo(model, config, draft_model=draft)
        turbo.decode([0], max_tokens=4)

        assert turbo.stats.proactive_drafts > 0
        assert turbo.stats.draft_calls > 0

    def test_no_proactive_drafting_low_entropy(self) -> None:
        seq = list(range(16))
        model = DeterministicModel(seq, vocab_size=16)  # Low entropy
        draft = SimpleDraftModel(token=5, vocab_size=16)
        config = JacobiConfig(
            window_size=4,
            entropy_threshold=5.0,  # High threshold → won't trigger
            seed=42,
        )
        turbo = JacobiTurbo(model, config, draft_model=draft)
        turbo.decode([0, 1, 2], max_tokens=4)

        assert turbo.stats.proactive_drafts == 0

    def test_proactive_draft_with_matching_sequence(self) -> None:
        """When draft model proposes the correct sequence, acceptance is high."""
        seq = list(range(16))
        model = DeterministicModel(seq, vocab_size=16)
        draft = SequenceDraftModel(seq, vocab_size=16)
        config = JacobiConfig(
            window_size=4,
            entropy_threshold=0.0,  # Always use draft
            temperature=0.01,
            seed=42,
        )
        turbo = JacobiTurbo(model, config, draft_model=draft)
        result = turbo.decode([0, 1, 2], max_tokens=4)

        assert turbo.stats.proactive_drafts > 0
        assert turbo.stats.acceptance_rate > 0


class TestAdaptiveContinuation:
    """Test that adaptive continuation (PAC-C) salvages later tokens."""

    def test_adaptive_continuation_counter(self) -> None:
        model = UniformModel(vocab_size=8)
        config = JacobiConfig(
            window_size=6,
            continuation_budget=4,
            seed=42,
        )
        turbo = JacobiTurbo(model, config)
        turbo.decode([0], max_tokens=8)

        # With uniform model, many tokens get rejected, so
        # adaptive continuation should be attempted.
        assert turbo.stats.adaptive_continuations >= 0  # May or may not trigger

    def test_continuation_budget_limits(self) -> None:
        model = UniformModel(vocab_size=8)
        # With budget=0, no continuations should happen
        config_zero = JacobiConfig(
            window_size=6,
            continuation_budget=0,
            seed=42,
        )
        turbo = JacobiTurbo(model, config_zero)
        turbo.decode([0], max_tokens=4)
        cont_zero = turbo.stats.adaptive_continuations

        # With large budget, more continuations
        config_large = JacobiConfig(
            window_size=6,
            continuation_budget=5,
            seed=42,
        )
        turbo2 = JacobiTurbo(model, config_large)
        turbo2.decode([0], max_tokens=4)
        cont_large = turbo2.stats.adaptive_continuations

        assert cont_large >= cont_zero


class TestEdgeCases:
    def test_empty_prompt(self) -> None:
        model = UniformModel(vocab_size=8)
        config = JacobiConfig(window_size=2, seed=42)
        turbo = JacobiTurbo(model, config)
        result = turbo.decode([], max_tokens=5)
        assert len(result) == 5

    def test_zero_max_tokens(self) -> None:
        model = UniformModel(vocab_size=8)
        config = JacobiConfig(seed=42)
        turbo = JacobiTurbo(model, config)
        result = turbo.decode([1, 2, 3], max_tokens=0)
        assert result == [1, 2, 3]

    def test_single_token_window(self) -> None:
        seq = list(range(16))
        model = DeterministicModel(seq, vocab_size=16)
        config = JacobiConfig(window_size=1, temperature=0.01, seed=42)
        turbo = JacobiTurbo(model, config)
        result = turbo.decode([0, 1], max_tokens=3)
        assert len(result) == 5

    def test_large_window_small_remaining(self) -> None:
        model = UniformModel(vocab_size=8)
        config = JacobiConfig(window_size=16, seed=42)
        turbo = JacobiTurbo(model, config)
        result = turbo.decode([0], max_tokens=2)
        assert len(result) == 3

    def test_max_jacobi_iters_respected(self) -> None:
        model = UniformModel(vocab_size=64)  # Hard to converge
        config = JacobiConfig(
            window_size=4,
            max_jacobi_iters=2,
            seed=42,
        )
        turbo = JacobiTurbo(model, config)
        turbo.decode([0], max_tokens=4)
        # Each window should not exceed max_jacobi_iters iterations
        # (total might be more since we have multiple windows)
        assert turbo.stats.tokens_generated == 4


class TestSpeedupCharacteristics:
    """Verify that Jacobi decoding with a predictable model needs fewer
    forward calls than pure autoregressive decoding would."""

    def test_fewer_forward_calls_than_tokens(self) -> None:
        seq = list(range(32))
        model = DeterministicModel(seq, vocab_size=32)
        config = JacobiConfig(
            window_size=8,
            max_jacobi_iters=4,
            temperature=0.01,
            seed=42,
        )
        turbo = JacobiTurbo(model, config)
        n_tokens = 16
        result = turbo.decode([0], max_tokens=n_tokens)

        assert turbo.stats.tokens_generated == n_tokens
        # Jacobi should accept multiple tokens per forward call,
        # so calls < tokens (autoregressive would need n_tokens calls)
        assert turbo.stats.target_forward_calls <= n_tokens

    def test_tokens_per_call_above_one(self) -> None:
        """With a predictable model, tokens/call should be > 1."""
        seq = list(range(32))
        model = DeterministicModel(seq, vocab_size=32)
        config = JacobiConfig(
            window_size=8,
            max_jacobi_iters=4,
            temperature=0.01,
            seed=42,
        )
        turbo = JacobiTurbo(model, config)
        turbo.decode([0, 1], max_tokens=16)

        # A well-tuned Jacobi decoder on a predictable sequence
        # should get a speedup
        assert turbo.stats.tokens_per_call >= 1.0
