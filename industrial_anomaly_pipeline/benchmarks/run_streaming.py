"""End-to-end streaming benchmark: scheduled emission time -> decision.

Open loop: samples are stamped with the time they were DUE, so a stalled
system cannot hide its queueing delay. v1 reported only the time spent inside
the model, which excludes the queue and is why it looked healthy at overload.
v1 is fed one packet object at a time through its asyncio queue, as it was
designed; SACE takes array rows. That difference is part of what is measured.

    python benchmarks/run_streaming.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import asyncio
import json
import logging
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.run_sace import load_cmapss
from sace import SACE, MicroBatchRuntime, RingBuffer

SLA_MS, SECONDS, CAPACITY = 20.0, 3.0, 20_000


def healthy_rows():
    units = [(x[r > 125], c[r > 125]) for x, c, r in load_cmapss("FD004")[0]]
    return [u for u in units if len(u[0]) >= 30]


def summary(lat_s, offered, sent, dropped, elapsed, **extra):
    ms = np.asarray(lat_s) * 1000
    ok = len(ms) > 0
    return dict(offered_per_s=offered, sent=int(sent), dropped=int(dropped), decided=len(ms),
                decided_per_s=len(ms) / elapsed, p50_ms=float(np.percentile(ms, 50)) if ok else None,
                p99_ms=float(np.percentile(ms, 99)) if ok else None,
                sla_violation=float((ms > SLA_MS).mean()) if ok else None, **extra)


def run_sace(engine, X, C, n_assets, rate):
    engine.reset_state()
    engine.update(np.arange(n_assets), X[:n_assets], C[:n_assets])  # allocate state
    buf = RingBuffer(CAPACITY, X.shape[1], C.shape[1])
    rt = MicroBatchRuntime(engine, buf)
    worker = threading.Thread(target=rt.run)
    worker.start()
    total, i, t0 = int(rate * SECONDS), 0, time.perf_counter()
    while i < total:
        due = min(total, int((time.perf_counter() - t0) * rate))
        if due > i:
            k = np.arange(i, due)
            buf.push(t0 + k / rate, k % n_assets, X[k % len(X)], C[k % len(X)])
            i = due
        time.sleep(0.0005)
    buf.close()
    worker.join()
    el = time.perf_counter() - t0
    return summary(np.concatenate(rt.latencies_s), rate, total, buf.dropped, el,
                   mean_batch=float(np.mean(rt.batch_sizes)))


def run_v1(detector, X, n_assets, rate):
    from ingestion.stream_consumer import StreamConsumer
    from ingestion.stream_producer import SensorPacket

    lat, lock = [], threading.Lock()

    def handler(_pid, window, meta):
        detector.score_window(window)
        with lock:
            lat.append(time.perf_counter() - meta.last_packet_timestamp)

    async def go():
        q, stop = asyncio.Queue(maxsize=CAPACITY), asyncio.Event()
        cons = StreamConsumer(window_size=30, stride=1, handler=handler, max_workers=4)
        task = asyncio.create_task(cons.run(q, stop_event=stop, poll_timeout=0.05))
        loop, total, drop, t0 = asyncio.get_running_loop(), int(rate * SECONDS), [0], time.perf_counter()

        def put(batch):
            for p in batch:
                try:
                    q.put_nowait(p)
                except asyncio.QueueFull:
                    drop[0] += 1

        def feed():  # same pacing, and the same separate thread, as run_sace
            i = 0
            while i < total:
                due = min(total, int((time.perf_counter() - t0) * rate))
                if due > i:
                    loop.call_soon_threadsafe(put, [
                        SensorPacket(k // n_assets, f"a{k % n_assets}", t0 + k / rate, X[k % len(X)])
                        for k in range(i, due)])
                    i = due
                time.sleep(0.0005)
            loop.call_soon_threadsafe(stop.set)
        threading.Thread(target=feed).start()
        await stop.wait()
        await task
        return total, drop[0], time.perf_counter() - t0
    total, drop, el = asyncio.run(go())
    # The first 29 samples of each asset only fill its window.
    return summary(lat, rate, total, drop, el, warmup=29 * n_assets)


def _shard(args):
    """One worker process scoring its own 1000 assets flat out."""
    path, seconds = args
    eng = SACE.load(path)
    rows = healthy_rows()
    X, C = np.concatenate([r[0] for r in rows])[:1000], np.concatenate([r[1] for r in rows])[:1000]
    slots, n = np.arange(1000), 0
    eng.update(slots, X, C)
    start = time.time()
    while time.time() - start < seconds:
        eng.update(slots, X, C)
        n += 1000
    return n, start, time.time()


def main():
    from analytics.dmd_decomposer import DMDSTLDetector

    logging.basicConfig(level=logging.ERROR)
    units = healthy_rows()
    X, C = (np.concatenate([u[i] for u in units]) for i in (0, 1))
    half = len(units) // 2
    t = time.perf_counter()
    eng = SACE().fit([u[0] for u in units[:half]], [u[1] for u in units[:half]])
    fit_s = time.perf_counter() - t
    eng.calibrate([u[0] for u in units[half:]], [u[1] for u in units[half:]], 0.1)
    dmd = DMDSTLDetector(stl_period=30, dmd_rank=8).fit(
        np.stack([u[0][s:s + 30] for u in units[:half] for s in range(0, len(u[0]) - 29, 5)]))

    out = {"sla_ms": SLA_MS, "seconds_per_point": SECONDS, "cpu_count": os.cpu_count(),
           "fit_seconds": fit_s, "fit_rows": int(sum(len(u[0]) for u in units[:half])), "runs": []}

    def add(system, n, r):
        out["runs"].append(dict(system=system, assets=n, **r))
        print(f"{system:5s} assets={n:5d} offered={r['offered_per_s']:>7d}/s decided={r['decided_per_s']:>9.0f}/s "
              f"drop={r['dropped'] / r['sent']:6.1%} p50={r['p50_ms']:8.2f}ms p99={r['p99_ms']:8.2f}ms", flush=True)

    for rate in (500, 1000, 2000, 5000):
        add("v1", 20, run_v1(dmd, X, 20, rate))
        add("SACE", 20, run_sace(eng, X, C, 20, rate))
    for rate in (10_000, 50_000, 100_000, 200_000):
        add("SACE", 1000, run_sace(eng, X, C, 1000, rate))

    path = str(ROOT / "benchmarks" / "results" / "_shard.npz")
    eng.save(path)
    out["sharding"] = []
    for n in (1, 2, 4):
        with ProcessPoolExecutor(n) as pool:
            res = list(pool.map(_shard, [(path, 2.5)] * n))
        rate = sum(c / (b - a) for c, a, b in res)
        out["sharding"].append({"processes": n, "samples_per_s": rate})
        print(f"shards={n} {rate:,.0f} samples/s")
    os.remove(path)
    (ROOT / "benchmarks" / "results" / "sace_streaming.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
