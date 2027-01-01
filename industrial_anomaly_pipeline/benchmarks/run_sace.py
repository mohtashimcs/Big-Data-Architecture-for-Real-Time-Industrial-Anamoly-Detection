"""Accuracy benchmark: SACE vs ablations, repaired v1 engines and standard baselines.

Protocol, identical for every method:
  * C-MAPSS run-to-failure engines are split by WHOLE engine: 40% fit, 30%
    calibrate, 30% evaluate. Healthy = remaining life > 125 cycles.
  * Every method's alarm threshold is the same asset-level conformal quantile
    (alpha = 0.10) of its own scores on the calibration engines.
  * AUC is measured on the official test files with the true remaining life
    (positive = under 30 cycles), on cycles where every method has a score.

    python benchmarks/run_sace.py                 # all datasets, seeds 0-4
    python benchmarks/run_sace.py --seeds 100 --datasets FD001 --out dev.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # parallelism is across jobs, one thread each

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sace import SACE, SACEConfig, conformal_threshold
from sace.conformal import roc_auc
from sace.synthetic import FAULTS, make_asset

ALPHA, HEALTHY_RUL, FAIL_RUL, W = 0.10, 125, 30, 30
ONSET = 200
ABLATIONS = {
    "SACE": {},
    "SACE - context": {"use_context": False},
    "SACE - self-reference": {"use_self_reference": False},
    "SACE - memory": {"memories": (1.0,)},
    "SACE - level view": {"use_level": False},
    "SACE - dynamics view": {"use_dynamics": False},
}


def load_cmapss(subset: str):
    """Returns (train, test), each a list of (sensors, settings, remaining_life)."""
    d = ROOT / "data" / "nasa_cmapss"
    final = np.loadtxt(d / f"RUL_{subset}.txt")
    out = []
    for split in ("train", "test"):
        a = np.loadtxt(d / f"{split}_{subset}.txt")
        units = []
        for u in np.unique(a[:, 0]).astype(int):
            m = a[a[:, 0] == u]
            rul = m[-1, 1] - m[:, 1] + (final[u - 1] if split == "test" else 0)
            units.append((m[:, 5:26], m[:, 2:5], rul))
        out.append(units)
    return out


# --------------------------------------------------------------------------- #
# Scorers: fn(fit, groups) -> {method: [per-series score arrays per group]}
# --------------------------------------------------------------------------- #
def sace_scores(fit, groups):
    out = {}
    for name, kw in ABLATIONS.items():
        eng = SACE(SACEConfig(**kw)).fit([x for x, _ in fit], [c for _, c in fit])
        out[name] = [eng.score_series([x for x, _ in g], [c for _, c in g]) for g in groups]
    return out


def age_scores(fit, groups):
    """No sensors at all: the score is the cycle count. Guards against run-to-failure bias,
    where a detector looks good only because faults come at the end of every record."""
    return {"Age only": [[np.arange(1.0, len(x) + 1) for x, _ in g] for g in groups]}


def baseline_scores(fit, groups):
    import torch
    from sklearn.ensemble import IsolationForest

    from analytics.autoencoder import AutoencoderDetector
    from analytics.dmd_decomposer import DMDSTLDetector
    from evaluation.metrics_engine import CompositeScoringEngine

    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    norm = SACE().fit([x for x, _ in fit], [c for _, c in fit])  # reused only for context removal

    def residual(x, c):
        return norm.residual(x, c)

    keep = np.concatenate([x for x, _ in fit]).std(0) > 1e-9

    def windows(a, stride=1):
        if len(a) < W:
            return np.zeros((0, W, a.shape[1]))
        return np.lib.stride_tricks.sliding_window_view(a, W, axis=0)[::stride].transpose(0, 2, 1)

    def rolling(per_step, n):
        cs = np.cumsum(np.r_[0.0, per_step])
        return (cs[n:] - cs[:-n]) / n

    def spread(fn, view):
        """Apply a window-batch scorer to every series; the first W-1 samples have no score."""
        res = []
        for g in groups:
            rows = []
            for x, c in g:
                w = windows(view(x, c))
                s = np.full(len(x), np.nan)
                if len(w):
                    s[W - 1:] = fn(w)
                rows.append(s)
            res.append(rows)
        return res

    def raw(x, c):
        return x[:, keep]

    fit_raw = np.concatenate([windows(raw(x, c), 5) for x, c in fit])
    fit_res = np.concatenate([windows(residual(x, c), 5) for x, c in fit])
    out = {}

    def ae(arch, data):
        det = AutoencoderDetector(architecture=arch, epochs=40, hidden_dim=32, latent_dim=12,
                                  batch_size=64, early_stopping_patience=6, device="cpu").fit(data)

        def err(w):
            z = torch.from_numpy(((w - det._channel_mean) / det._channel_std).astype(np.float32))
            with torch.no_grad():
                return np.concatenate([((det.model(b) - b) ** 2).mean((1, 2)).numpy() for b in z.split(1024)])
        return err

    def composite(err):
        """v1 scoring node with the repaired fusion (calibrated maximum)."""
        eng = CompositeScoringEngine(k_centroids=8).fit(fit_raw, warm_start_errors=err(fit_raw))
        cen = eng._ref.centroids
        (dm, ds), (em, es) = eng._norm

        def fn(w):  # w holds consecutive windows, so per-step distances are shared
            steps = np.concatenate([w[0], w[1:, -1]])
            dist = rolling(np.sqrt(((steps[:, None] - cen) ** 2).sum(-1)).min(-1), W)
            return np.maximum((dist - dm) / ds, (err(w) - em) / es)
        return fn

    dmd = DMDSTLDetector(stl_period=30, dmd_rank=8).fit(fit_raw)

    def dmd_err(w):
        """Vectorised DMDSTLDetector._raw_score."""
        k = max(3, dmd.stl_period // 3)
        pad = np.pad(w, ((0, 0), (k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
        cs = np.cumsum(np.pad(pad, ((0, 0), (1, 0), (0, 0))), axis=1)
        res = w - (cs[:, k:] - cs[:, :-k]) / k
        res -= res.mean(1, keepdims=True)
        stl = (res ** 2).mean(1) / np.maximum(dmd._stl.residual_std, 1e-8) ** 2
        step = np.linalg.norm(w[:, 1:] - w[:, :-1] @ dmd._dmd.A.T, axis=2).mean(1)
        return 0.5 * stl.mean(1) + 0.5 * step / dmd._dmd.prediction_error_std

    some = fit_raw[:20]
    assert np.allclose(dmd_err(some), [dmd._raw_score(a)[0] for a in some], rtol=1e-4)
    out["v1 DMD (repaired)"] = spread(composite(dmd_err), raw)
    out["v1 Dense AE (repaired)"] = spread(composite(ae("dense", fit_raw)), raw)
    out["v1 LSTM AE (repaired)"] = spread(composite(ae("lstm", fit_raw)), raw)
    out["LSTM AE + context"] = spread(ae("lstm", fit_res), residual)

    m = fit_res.mean(1)
    mu, sd = m.mean(0), m.std(0) + 1e-9
    _, sv, vt = np.linalg.svd((m - mu) / sd, full_matrices=False)
    var = sv ** 2 / len(m)
    k = int(np.searchsorted(np.cumsum(var) / var.sum(), 0.9)) + 1

    def pca(w, stats=None):
        z = (w.mean(1) - mu) / sd
        p = z @ vt[:k].T
        t2, spe = (p ** 2 / var[:k]).sum(1), ((z - p @ vt[:k]) ** 2).sum(1)
        return np.stack([t2, spe], 1)
    ref = pca(fit_res)
    a, b = ref.mean(0), ref.std(0) + 1e-9
    out["PCA T2+SPE + context"] = spread(lambda w: ((pca(w) - a) / b).max(1), residual)
    forest = IsolationForest(n_estimators=200, random_state=0).fit(m)
    out["Isolation Forest + context"] = spread(lambda w: -forest.score_samples(w.mean(1)), residual)
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def top(s):
    s = s[~np.isnan(s)]
    return s.max() if len(s) else -np.inf


def age_matched_auc(y, score, age, width=20):
    """AUC over pairs of cycles whose ages fall in the same bin, so age itself explains little of it."""
    num = den = 0.0
    for b in np.unique(age // width):
        m = age // width == b
        pairs = float(y[m].sum()) * float((~y[m]).sum())
        if pairs:
            num += pairs * roc_auc(y[m], score[m])
            den += pairs
    return num / den


FAMILIES = {"sace": sace_scores, "baselines": baseline_scores, "age": age_scores}


def run_cmapss(subset: str, seed: int, family: str) -> list[dict]:
    train, test = load_cmapss(subset)
    order = np.random.default_rng(seed).permutation(len(train))
    a, b = int(0.4 * len(train)), int(0.7 * len(train))
    fit_u, cal_u, ev_u = ([train[i] for i in part] for part in (order[:a], order[a:b], order[b:]))

    def healthy(units):
        return [(x[r > HEALTHY_RUL], c[r > HEALTHY_RUL]) for x, c, r in units]

    fit = [(x, c) for x, c in healthy(fit_u) if len(x) >= 3]
    groups = [healthy(cal_u), [(x, c) for x, c, _ in ev_u], [(x, c) for x, c, _ in test]]
    rows = []
    for name, (cal, ev, te) in FAMILIES[family](fit, groups).items():
        thr = conformal_threshold(np.array([top(s) for s in cal]), ALPHA)
        fa, lead = [], []
        for s, (_, _, r) in zip(ev, ev_u):
            fa.append(top(s[r > HEALTHY_RUL]) > thr)
            hit = np.flatnonzero((r <= HEALTHY_RUL) & (np.nan_to_num(s, nan=-np.inf) > thr))
            lead.append(r[hit[0]] if len(hit) else 0)
        fa_test = [top(s[r > HEALTHY_RUL]) > thr for s, (_, _, r) in zip(te, test)]
        y = np.concatenate([(r < FAIL_RUL)[W - 1:] for _, _, r in test])
        sc = np.concatenate([s[W - 1:] for s in te])
        age = np.concatenate([np.arange(W, len(r) + 1) for _, _, r in test])
        rows.append(dict(dataset=subset, seed=seed, method=name,
                         auc=roc_auc(y, sc), auc_age_matched=age_matched_auc(y, sc, age),
                         false_alarm=float(np.mean(fa)), false_alarm_test=float(np.mean(fa_test)),
                         detected=float(np.mean(np.array(lead) >= FAIL_RUL)),
                         lead=float(np.median(lead))))
    return rows


def run_synthetic(_subset: str, seed: int, family: str) -> list[dict]:
    rng = np.random.default_rng(1000 + seed)
    fit = [make_asset(rng) for _ in range(40)]
    groups = [[make_asset(rng) for _ in range(40)], [make_asset(rng) for _ in range(40)]]
    groups += [[make_asset(rng, fault=f, onset=ONSET) for _ in range(25)] for f in FAULTS]
    rows = []
    for name, (cal, ok, *bad) in FAMILIES[family](fit, groups).items():
        thr = conformal_threshold(np.array([top(s) for s in cal]), ALPHA)
        row = dict(dataset="synthetic", seed=seed, method=name,
                   false_alarm=float(np.mean([top(s) > thr for s in ok])))
        for f, g in zip(FAULTS, bad):
            row[f] = float(np.mean([top(s[ONSET:]) > thr for s in g]))
        row["detected"] = float(np.mean([row[f] for f in FAULTS]))
        rows.append(row)
    return rows


def job(ds: str, seed: int, family: str):
    t = time.time()
    return (run_synthetic if ds == "synthetic" else run_cmapss)(ds, seed, family), time.time() - t


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["FD001", "FD002", "FD003", "FD004", "synthetic"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "sace_accuracy.json"))
    args = p.parse_args()

    rows = []
    cost = {"synthetic": 3, "FD004": 2, "FD002": 1}  # longest first packs the workers better
    jobs = sorted(((d, s, f) for d in args.datasets for s in args.seeds for f in args.families),
                  key=lambda j: (j[2] != "baselines", -cost.get(j[0], 0)))
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(job, *j) for j in jobs]):
            r, sec = f.result()
            rows += r
            print(f"done {r[0]['dataset']} seed {r[0]['seed']} ({r[0]['method']}...) in {sec:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["dataset"], r["seed"], not r["method"].startswith("SACE")))
    Path(args.out).write_text(json.dumps({"alpha": ALPHA, "healthy_rul": HEALTHY_RUL,
                                          "fail_rul": FAIL_RUL, "rows": rows}, indent=1))
    for ds in args.datasets:
        sub = [r for r in rows if r["dataset"] == ds]
        keys = [k for k in sub[0] if k not in ("dataset", "seed", "method")]
        print(f"\n{ds}\n{'':28s}" + "".join(f"{k[:11]:>13s}" for k in keys))
        for m in dict.fromkeys(r["method"] for r in sub):
            v = np.array([[r[k] for k in keys] for r in sub if r["method"] == m])
            print(f"{m:28s}" + "".join(f"{a:7.3f}±{s:5.3f}" for a, s in zip(v.mean(0), v.std(0))))


if __name__ == "__main__":
    main()
