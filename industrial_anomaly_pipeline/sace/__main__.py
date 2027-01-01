"""Command line for CSV files.

    python -m sace fit     healthy.csv --asset unit --context load --out model.npz
    python -m sace monitor live.csv    --asset unit --context load --model model.npz > scores.csv

Rows must be in time order within each asset. Every column that is not the
asset id or a context column is treated as a sensor; empty cells are missing.
"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np

from sace.engine import SACE


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _rows(path: str, asset: str, context: list[str]):
    """Yield (asset id, sensors, context) per CSV row."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        absent = [c for c in (asset, *context) if c not in names]
        if absent:
            raise SystemExit(f"{path}: missing column(s) {absent}; found {names}")
        sensors = [n for n in names if n != asset and n not in context]
        for row in reader:
            yield row[asset], [_number(row[s]) for s in sensors], [_number(row[c]) for c in context]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="sace", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "monitor"):
        q = sub.add_parser(name)
        q.add_argument("csv")
        q.add_argument("--asset", required=True)
        q.add_argument("--context", nargs="*", default=[])
    sub.choices["fit"].add_argument("--out", required=True)
    sub.choices["fit"].add_argument("--alpha", type=float, default=0.1)
    sub.choices["fit"].add_argument("--seed", type=int, default=0)
    sub.choices["monitor"].add_argument("--model", required=True)
    a = p.parse_args(argv)

    if a.cmd == "fit":
        data: dict[str, tuple[list, list]] = {}
        for key, x, c in _rows(a.csv, a.asset, a.context):
            xs, cs = data.setdefault(key, ([], []))
            xs.append(x)
            cs.append(c)
        ids = np.random.default_rng(a.seed).permutation(sorted(data))
        half = (len(ids) + 1) // 2
        x, c = ([np.array(data[i][k]) for i in ids] for k in (0, 1))
        eng = SACE().fit(x[:half], c[:half]).calibrate(x[half:], c[half:], a.alpha)
        if not np.isfinite(eng.threshold):
            raise SystemExit(f"{len(ids) - half} calibration assets cannot support alpha={a.alpha}; "
                             "add assets or raise --alpha")
        eng.save(a.out)
        print(f"fit on {half} assets, calibrated on {len(ids) - half}; threshold {eng.threshold:.3f}")
        return

    eng, slots = SACE.load(a.model), {}
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["row", "asset", "score", "alarm", "top_sensor_index"])
    for i, (key, x, c) in enumerate(_rows(a.csv, a.asset, a.context)):
        s = slots.setdefault(key, len(slots))
        r = eng.update([s], x, c)
        out.writerow([i, key, f"{r.score[0]:.4f}", int(r.alarm[0]),
                      int(eng.explain(s).argmax()) if r.alarm[0] else ""])


if __name__ == "__main__":
    main()
