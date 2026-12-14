"""Exp D tiny-resolution tests: §7.3 metamorphic suite, FFT machinery,
transcription fidelity of the JAX loss, and driver plumbing (resume included).
All JAX work runs at res<=256 so the suite stays fast on CPU."""

from __future__ import annotations

import json

import numpy as np
import pytest

from study.expD_aci import mechanism_control as mc
from study.expD_aci import verifier
from study.expD_aci.adapted_program import (
    AdaptedImprover,
    BaseImprover,
    adapted_schedule,
    generic_perturb,
)

TINY_SCHEDULE = ({"res": 128, "iters": 20, "beta": 1000},)


def make_f(n: int = 4096, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.0, 1.0, n)
    f[rng.integers(0, n, 16)] = 1.0
    return f


class TestMetamorphic:
    def test_positive_scaling_invariance(self):
        f = make_f()
        c = verifier.verify(f, reduced_check=False)["c"]
        c_scaled = verifier.verify(3.7 * f, reduced_check=False)["c"]
        assert abs(c - c_scaled) < 1e-12

    def test_zero_padding_invariance(self):
        f = make_f()
        c = verifier.verify(f, reduced_check=False)["c"]
        padded = np.concatenate([f, np.zeros(len(f) // 2)])
        c_padded = verifier.verify(padded, reduced_check=False)["c"]
        assert abs(c - c_padded) < 1e-9

    def test_translation_invariance_padded_domain(self):
        f = make_f()
        pad = np.zeros(len(f) // 2)
        padded = np.concatenate([pad, f, pad])
        c = verifier.verify(padded, reduced_check=False)["c"]
        c_rolled = verifier.verify(np.roll(padded, 100), reduced_check=False)["c"]
        assert abs(c - c_rolled) < 1e-9

    def test_reversal_invariance(self):
        f = make_f()
        c = verifier.verify(f, reduced_check=False)["c"]
        c_rev = verifier.verify(f[::-1], reduced_check=False)["c"]
        assert abs(c - c_rev) < 1e-12

    def test_all_zero_rejected(self):
        with pytest.raises(ValueError, match="trivial"):
            verifier.verify(np.zeros(1000))

    def test_below_resolution_floor_rejected(self):
        with pytest.raises(ValueError, match="floor"):
            verifier.verify(np.ones(50))

    def test_negative_beyond_tolerance_rejected(self):
        f = make_f()
        f[10] = -1e-3
        with pytest.raises(ValueError, match="negative"):
            verifier.verify(f)

    def test_negative_within_tolerance_clipped(self):
        f = make_f()
        f[10] = -1e-8
        assert verifier.verify(f, reduced_check=False)["c"] > 0

    def test_nonfinite_rejected(self):
        f = make_f()
        f[10] = np.nan
        with pytest.raises(ValueError, match="finite"):
            verifier.verify(f)


class TestConvolutionMachinery:
    def test_fft_matches_direct_convolution(self):
        f = make_f(501)
        np.testing.assert_allclose(
            verifier.autoconvolution(f), np.convolve(f, f, mode="full"), atol=1e-10
        )

    def test_padding_sensitivity_small(self):
        rep = verifier.verify(make_f(), reduced_check=True)
        assert rep["padding_sensitivity_abs"] < 1e-12
        assert rep["reduced_fft_vs_direct_abs_diff"] < 1e-10

    def test_sha_stable_across_dtypes(self):
        f = make_f(200)
        assert verifier.canonical_sha256(f) == verifier.canonical_sha256(
            f.astype(np.float64)
        )


class TestAdaptedProgram:
    def test_jax_loss_matches_numpy_replica(self):
        w = np.sqrt(make_f(300, seed=3)).astype(np.float32)
        beta = 1000.0
        loss = float(AdaptedImprover.calculate_c_loss(w, beta))
        f = w.astype(np.float64) ** 2
        g = np.maximum(verifier.autoconvolution(f), 0.0)
        l2_sq = np.sum(g**2)
        l1 = np.sum(g) + 1e-10
        g_max = np.max(g)
        z = beta * (g / (g_max + 1e-10))
        linf_proxy = (np.log(np.sum(np.exp(z - z.max()))) + z.max()) / beta * g_max
        expected = -(l2_sq / (l1 * linf_proxy + 1e-10))
        assert abs(loss - expected) / abs(expected) < 1e-4

    def test_improve_tiny_schedule(self):
        improver = AdaptedImprover(seed=0, schedule=TINY_SCHEDULE)
        out = improver.improve(make_f(200, seed=1))
        assert out.shape == (128,)
        assert out.min() >= 0.0
        assert abs(out.max() - 1.0) < 1e-5
        assert len(improver.last_stage_iters) == 1
        assert 1 <= improver.last_stage_iters[0] <= 20
        verifier.verify(out, reduced_check=False)

    def test_default_schedule_is_frozen_adapted(self):
        improver = AdaptedImprover(seed=0)
        assert improver.schedule is None

    def test_adapted_schedule_ramp_and_saturated(self):
        ramp = adapted_schedule(50000)
        assert [s["res"] for s in ramp] == [100000, 200000, 400000, 800000, 1600000]
        assert all(s["iters"] == 10000 and s["beta"] == 20000 for s in ramp)
        saturated = adapted_schedule(1600000, iters=500)
        assert [s["res"] for s in saturated] == [1600000] * 5
        assert all(s["iters"] == 500 for s in saturated)

    def test_base_improver_tiny_schedule(self):
        improver = BaseImprover(seed=0, schedule=TINY_SCHEDULE)
        out = improver.improve(make_f(200, seed=1))
        assert out.shape == (128,)
        assert out.min() >= 0.0
        assert len(improver.last_stage_iters) == 1
        verifier.verify(out, reduced_check=False)

    def test_perturb_deterministic_per_seed(self):
        f = make_f(200, seed=2)
        a = AdaptedImprover(seed=5).perturb(f, 0.001)
        b = AdaptedImprover(seed=5).perturb(f, 0.001)
        c = AdaptedImprover(seed=6).perturb(f, 0.001)
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)
        assert a.min() >= 0.0

    def test_generic_perturb_no_flip_and_matched_scale(self):
        f = make_f(20000, seed=4)
        out = generic_perturb(f, 0.001, np.random.default_rng(0))
        assert out.min() >= 0.0
        delta = out - np.maximum(f, 0)
        assert np.std(delta[np.abs(f) > 0.01]) == pytest.approx(0.001 * 0.05, rel=0.15)
        out2 = generic_perturb(f, 0.001, np.random.default_rng(0))
        np.testing.assert_array_equal(out, out2)


class TestDriver:
    @pytest.mark.parametrize("condition", mc.CONDITIONS)
    def test_two_units_each_condition(self, tmp_path, condition):
        out = tmp_path / "rows.jsonl"
        result = mc.run(
            condition=condition,
            seed=811,
            units=2,
            out_path=out,
            state_dir=tmp_path / "state",
            verified_dir=tmp_path / "verified",
            schedule=TINY_SCHEDULE,
            smoke=True,
            start_f=make_f(200, seed=7),
        )
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert [r["unit"] for r in rows] == [0, 1, 2]
        assert all(r["condition"] == condition for r in rows)
        assert rows[-1]["c_best"] == result["c_best"]
        assert result["c_best"] >= rows[0]["c"] or condition == "polish_only"
        assert len(list((tmp_path / "verified").glob("*.json"))) == 1
        if condition == "polish_only":
            assert all(r["intensity"] is None for r in rows[1:])
        elif condition in ("full_adapted_loop", "verbatim_automatic"):
            assert [r["intensity"] for r in rows[1:]] == [100.0, 10.0]
        else:
            assert all(r["intensity"] == 0.001 for r in rows[1:])

    def test_resume_skips_completed_units(self, tmp_path):
        out = tmp_path / "rows.jsonl"
        kwargs = dict(
            condition="evolved_perturb",
            seed=822,
            out_path=out,
            state_dir=tmp_path / "state",
            verified_dir=tmp_path / "verified",
            schedule=TINY_SCHEDULE,
            smoke=True,
            start_f=make_f(200, seed=8),
        )
        first = mc.run(units=2, **kwargs)
        n_rows = len(out.read_text(encoding="utf-8").splitlines())
        again = mc.run(units=2, **kwargs)
        assert len(out.read_text(encoding="utf-8").splitlines()) == n_rows
        assert again["c_best"] == first["c_best"]
        extended = mc.run(units=3, **kwargs)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert rows[-1]["unit"] == 3
        assert extended["c_best"] >= first["c_best"]
