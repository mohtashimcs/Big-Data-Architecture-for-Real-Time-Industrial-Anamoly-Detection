"""Regressions for the defects found in v1's evaluation and scoring."""
from __future__ import annotations

import numpy as np
import pytest

from analytics.autoencoder import AutoencoderDetector
from analytics.dmd_decomposer import _moving_average
from benchmarks.run_experiments import make_windows, train_val_split, window_starts
from evaluation.metrics_engine import CompositeScoringEngine, DynamicThresholder
from ingestion.benchmark_loader import load_nasa_cmapss


def test_cmapss_labels_use_true_remaining_life():
    d = load_nasa_cmapss()
    # 25 of the 100 truncated test engines get within 30 cycles of failure.
    assert len(np.unique(d.test_groups[d.test_labels == 1])) == 25
    assert d.test_labels.sum() == 307  # v1 labelled 3000


def test_windows_never_span_two_machines():
    g = np.repeat([1, 2, 3], [40, 35, 10])
    for s in window_starts(g, 30, 5):
        assert len(set(g[s:s + 30])) == 1
    assert len(make_windows(np.zeros((85, 2)), 30, 5, g)) == len(window_starts(g, 30, 5))


def test_validation_split_is_disjoint_by_machine_and_by_time():
    w = np.arange(100.0)[:, None, None]
    owners = np.repeat(np.arange(10), 10)
    tr, va = train_val_split(w, 0.2, owners=owners)
    assert not set(owners[tr[:, 0, 0].astype(int)]) & set(owners[va[:, 0, 0].astype(int)])
    tr, va = train_val_split(w, 0.2, gap=6)
    assert va.min() - tr.max() == 7


def test_moving_average_has_no_edge_artefact():
    np.testing.assert_allclose(_moving_average(np.full(30, 9000.0), 10), 9000.0)


def test_autoencoder_notices_a_small_scale_channel():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(200, 10, 2)) * [20.0, 0.01] + [9000.0, 8.4]
    det = AutoencoderDetector(architecture="dense", epochs=10, hidden_dim=16, latent_dim=8).fit(w)
    bad = w[0].copy()
    bad[:, 1] += 0.1  # ten standard deviations, invisible on raw units
    assert det.score_window(bad).score > 5 * det.score_window(w[0]).score


def test_either_signal_can_raise_the_composite_score():
    w = np.random.default_rng(0).normal(size=(50, 10, 2))
    eng = CompositeScoringEngine(4).fit(w, np.random.default_rng(1).normal(1, 0.1, 50))
    base = eng.score(w[0], 1.0).composite
    assert eng.score(w[0], 9.0).composite > base + 10
    assert eng.score(w[0] + 20, 1.0).composite > base + 10


def test_persistent_fault_is_not_silenced_by_default():
    th = DynamicThresholder()
    th.warm_start(np.random.default_rng(0).normal(1, 0.1, 300))
    assert all(th.evaluate(9.0)[0] for _ in range(300))


def test_unknown_fusion_rejected():
    with pytest.raises(ValueError):
        CompositeScoringEngine(fusion="bogus")
