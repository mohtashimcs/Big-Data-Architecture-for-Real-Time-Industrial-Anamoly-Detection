"""SACE: guarantee, equivalences, robustness, persistence, runtime, independence."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sace import SACE, MicroBatchRuntime, RingBuffer, conformal_threshold, shard_of
from sace.conformal import roc_auc
from sace.synthetic import make_asset

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def fleet():
    rng = np.random.default_rng(0)
    return [make_asset(rng, 200) for _ in range(40)]


@pytest.fixture(scope="module")
def _fitted(fleet):
    xs, cs = zip(*fleet)
    return SACE().fit(xs[:20], cs[:20]).calibrate(xs[20:], cs[20:], alpha=0.1)


@pytest.fixture
def engine(_fitted):
    _fitted.reset_state()
    return _fitted


def test_only_numpy_and_stdlib_are_imported():
    code = ("import sys; before=set(sys.modules); import sace, sace.synthetic;"
            "print(sorted({m.split('.')[0] for m in set(sys.modules)-before}"
            "-set(sys.stdlib_module_names)-{'sace','numpy'}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_conformal_threshold_order_statistic_and_small_sample():
    assert conformal_threshold(np.arange(1, 20), 0.1) == 18  # ceil(20 * 0.9) = 18th smallest
    assert conformal_threshold(np.arange(8), 0.1) == np.inf  # 8 assets cannot support 10%
    assert np.isfinite(conformal_threshold(np.arange(9), 0.1))


def test_conformal_lifetime_false_alarm_rate_is_controlled():
    rng = np.random.default_rng(1)
    rates = []
    for _ in range(400):  # heavy-tailed, autocorrelated "assets"
        peaks = np.cumsum(rng.standard_t(3, (39, 50)), axis=1).max(1)
        rates.append(np.mean(peaks[19:] > conformal_threshold(peaks[:19], 0.1)))
    assert np.mean(rates) <= 0.1 + 3 * np.std(rates) / 20


def test_roc_auc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(2)
    y, s = rng.integers(0, 2, 500), rng.integers(0, 20, 500)
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_batched_scores_equal_one_at_a_time(fleet, engine):
    xs, cs = zip(*fleet[:3])
    batched = engine.score_series(xs, cs)
    for i in range(3):
        alone = [engine.update([i], xs[i][t], cs[i][t]).score[0] for t in range(len(xs[i]))]
        np.testing.assert_allclose(alone, batched[i], atol=1e-9)


def test_score_is_causal(fleet, engine):
    x, c = fleet[0]
    changed = x.copy()
    changed[150:] += 50
    a, b = engine.score_series([x], [c])[0], engine.score_series([changed], [c])[0]
    np.testing.assert_allclose(a[:150], b[:150])


def test_persistent_fault_keeps_alarming_and_is_attributed(engine):
    x, c = make_asset(np.random.default_rng(5), 600)
    x[200:, 3] += 5.0
    alarms = np.array([engine.update([0], x[t], c[t]).alarm[0] for t in range(600)])
    assert alarms[201:].all()  # v1 recalibrated itself silent after 50 flags
    share = engine.explain(0)
    assert share.argmax() == 3 and share.sum() == pytest.approx(1)


def test_missing_and_infinite_readings_stay_finite_and_quiet(fleet, engine):
    x, c = (a.copy() for a in fleet[25])
    clean = engine.score_series([x], [c])[0]
    x[::7, 2], x[50:55], x[0] = np.nan, np.inf, np.nan
    s = engine.score_series([x], [c])[0]
    assert np.isfinite(s).all() and s.max() < clean.max() + 0.5


def test_affine_sensor_units_do_not_change_scores(fleet):
    xs, cs = zip(*fleet[:12])
    k, b = np.logspace(-3, 3, 8), np.linspace(-50, 50, 8)
    s0 = SACE().fit(xs, cs).score_series(xs[:2], cs[:2])
    ys = [x * k + b for x in xs]
    s1 = SACE().fit(ys, cs).score_series(ys[:2], cs[:2])
    np.testing.assert_allclose(s0[0], s1[0], rtol=1e-3, atol=1e-3)


def test_constant_channel_is_dropped(fleet):
    xs, cs = zip(*fleet[:12])
    eng = SACE().fit([np.c_[x, np.full(len(x), 518.67)] for x in xs], cs)
    assert 8 not in eng.keep and len(eng.keep) == 8


def test_save_load_resumes_mid_stream(tmp_path, fleet, engine):
    x, c = fleet[1]
    for t in range(60):
        engine.update([0], x[t], c[t])
    path = str(tmp_path / "ck.npz")
    engine.save(path)
    other = SACE.load(path)
    assert other.threshold == engine.threshold
    for t in range(60, 90):
        assert other.update([0], x[t], c[t]).score == pytest.approx(engine.update([0], x[t], c[t]).score)


def test_reset_one_asset_leaves_others(fleet, engine):
    x, c = fleet[2]
    for t in range(10):
        engine.update([0, 1], x[[t, t]], c[[t, t]])
    engine.reset_state([0])
    assert engine.n[0] == 0 and engine.n[1] == 10


def test_bad_input_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.update([0, 0], np.zeros((2, 8)), np.zeros((2, 1)))
    with pytest.raises(ValueError):
        engine.update([0], np.zeros(5), np.zeros(1))
    with pytest.raises(RuntimeError):
        SACE().update([0], np.zeros(8))


def test_ring_buffer_wraps_bounds_and_counts_drops():
    buf = RingBuffer(5, 1)
    assert buf.push(0.0, np.arange(4), np.arange(4.0)) == 4
    assert buf.pop(3)[1].tolist() == [0, 1, 2]
    assert buf.push(0.0, np.arange(10, 16), np.arange(6.0)) == 4
    assert buf.dropped == 2
    assert buf.pop(99)[1].tolist() == [3, 10, 11, 12, 13]
    assert buf.pop(1, timeout=0.01) is None


def test_runtime_matches_offline_scores_with_repeats_in_a_batch(fleet, engine):
    xs, cs = zip(*fleet[:3])
    want = engine.score_series(xs, cs)
    got = {0: [], 1: [], 2: []}
    buf = RingBuffer(1000, 8, 1)
    for t in range(200):
        buf.push(0.0, np.arange(3), np.stack([x[t] for x in xs]), np.stack([c[t] for c in cs]))
    buf.close()
    rt = MicroBatchRuntime(engine, buf, max_batch=70,
                           on_result=lambda s, _t, r: [got[i].append(v) for i, v in zip(s, r.score)])
    rt.run()
    assert rt.processed == 600
    for i in range(3):
        np.testing.assert_allclose(got[i], want[i], atol=1e-9)


def test_shard_routing_is_stable_and_spread():
    shards = [shard_of(f"rig-{i}", 4) for i in range(1000)]
    assert shards == [shard_of(f"rig-{i}", 4) for i in range(1000)]
    assert min(np.bincount(shards, minlength=4)) > 150


def test_command_line_round_trip(tmp_path, capsys):
    from sace.__main__ import main
    rng = np.random.default_rng(3)

    def write(path, assets):
        with open(path, "w") as f:
            f.write("unit," + ",".join(f"s{i}" for i in range(8)) + ",load\n")
            for k, (x, c) in assets.items():
                for a, b in zip(x, c):
                    f.write(k + "," + ",".join(map(repr, map(float, a))) + f",{float(b[0])!r}\n")
    write(tmp_path / "h.csv", {f"u{i}": make_asset(rng, 120) for i in range(60)})
    bad = make_asset(rng, 120)
    bad[0][80:, 3] += 8
    write(tmp_path / "l.csv", {"new": bad})
    opts = ["--asset", "unit", "--context", "load"]
    main(["fit", str(tmp_path / "h.csv"), *opts, "--out", str(tmp_path / "m.npz")])
    capsys.readouterr()
    main(["monitor", str(tmp_path / "l.csv"), *opts, "--model", str(tmp_path / "m.npz")])
    rows = [r.split(",") for r in capsys.readouterr().out.split()[1:]]
    assert len(rows) == 120 and rows[-1][4] == "3"
    assert all(r[3] == "1" for r in rows[86:])  # fault starts at row 80


def test_age_matched_auc_gives_no_credit_for_age():
    from benchmarks.run_sace import age_matched_auc
    rng = np.random.default_rng(0)
    age = np.tile(np.arange(200), 200)
    y = rng.random(len(age)) < age / 250  # older cycles are positive more often
    assert roc_auc(y, age.astype(float)) > 0.75
    assert age_matched_auc(y, age.astype(float), age) < 0.56
    assert age_matched_auc(y, y + 0.1 * rng.normal(size=len(y)), age) > 0.99
