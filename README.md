# Scalable Big Data Architecture for Real-Time Industrial Anomaly Detection in Multivariate Time-Series

Streaming anomaly detection for fleets of machines. The main component is **SACE**
(`industrial_anomaly_pipeline/sace/`), a standalone NumPy-only detector that limits the chance
that a healthy machine *ever* raises a false alarm. The original modular pipeline ("v1"), with a
target of **20 ms per window**, remains as a set of repaired baselines.

The project's premise is that the streaming system — not just the model — is the object
of study. Published MTS anomaly-detection results are almost always offline batch metrics
computed on a shuffled test set, decoupled from the architecture that would have to deliver
them in production. Here, latency, backpressure behaviour and numerical robustness are
measured, SLA-bound properties of the delivered system.

In v1, a non-blocking `asyncio` / thread-pool ingestion layer with explicit backpressure and
bounded in-flight concurrency feeds two interchangeable analytical engines behind one
`BaseAnomalyDetector` interface:

- **Engine 1 — mathematical fast-track:** a closed-form, rank-*r* truncated-SVD Dynamic
  Mode Decomposition (DMD) operator plus per-channel residual energy (STL when a window holds two
  seasonal periods, otherwise a moving average; the benchmark always uses the latter).
  No gradient descent anywhere in `fit()`.
- **Engine 2 — deep reconstruction:** a PyTorch LSTM encoder–decoder or Dense
  flattened-window autoencoder, trained on normal-operation windows only.

Detections come from an evaluation engine that combines a reference-centroid Euclidean-distance
term with each engine's own error. Both are standardised on normal data and the larger one is used.

---

## Results at a glance

| | SACE | Isolation Forest (best baseline) | v1 engines (repaired) |
|---|---:|---:|---:|
| Mean AUC, C-MAPSS FD001-FD004 | **0.980** | 0.964 | 0.926-0.930 |
| Mean AUC among cycles of similar age | **0.967** | 0.935 | 0.866-0.873 |
| Engines warned 30+ cycles before failure | **88.5%** | 83.5% | 67-70% |
| Lifetime false alarms (target: at most 10%) | 8.0% | 9.5% | 8.0-8.4% |
| Sustained rate, one process | 200,000/s | not measured | about 650/s (DMD) |

C-MAPSS figures are means over 5 random engine splits. Baselines do better in some individual cases.
Engine age alone, with no sensors, already scores 0.844 (0.553 among cycles of similar age), so plain AUC
on C-MAPSS flatters every method.
Full tables, ablations and limitations: [paper v2](industrial_anomaly_pipeline/paper/research_paper_v2.md).

> **Earlier results are invalid.** The accuracy figures in `experiment_results.json` and in the
> original paper (`research_paper.md/.docx/.pdf`, `ieee_paper.html`) used C-MAPSS labels of which
> about 90 % were wrong: test engines are truncated *before* failure, but their last 30 cycles were
> labelled as near-failure. The latency figures there cover model time only and exclude queueing.

---

## Repository layout

```
industrial_anomaly_pipeline/
  sace/                     # Standalone detector: engine, conformal calibration, runtime, CLI
  analytics/                # v1 engines
    base.py                 # BaseAnomalyDetector Strategy interface; latency-instrumented scoring
    dmd_decomposer.py       # Engine 1: STL baseline + closed-form DMD operator fit
    autoencoder.py          # Engine 2: LSTM / Dense autoencoders, guarded inference, int8 hook
  evaluation/
    metrics_engine.py       # k-means++ centroids, composite score, DynamicThresholder, metrics
  ingestion/
    stream_producer.py      # SensorStreamProducer, overflow policies, boundary sanitisation
    stream_consumer.py      # Windowing consumer, bounded in-flight dispatch
    benchmark_loader.py     # LoadedDataset schema; C-MAPSS, SMAP/MSL, MVTec, TCM5 loaders
  benchmarks/
    run_sace.py             # Accuracy: SACE, ablations and all baselines
    run_streaming.py        # End-to-end latency and throughput, SACE vs v1
    run_experiments.py      # v1 harness: fit -> calibrate -> stream -> stress test -> results
    test_latency.py         # LatencyTracker plus six SLA regression tests
    visualize_results.py    # Regenerates the v1 figures
    results/                # sace_accuracy.json, sace_streaming.json; experiment_results.json (v1, invalid)
  tests/                    # 77 of the 83 regression tests (the other 6 are SLA tests above)
  paper/                    # research_paper_v2.* (current), v1 paper, defense cheat sheet, builders
  data/nasa_cmapss/         # C-MAPSS FD001-FD004 (ships with the repo)
  main.py                   # CLI runner wiring producers -> queue -> consumer -> detector
configs/config.yaml         # Retained from the earlier offline phase; see the note below
```

> **Note on `configs/config.yaml`.** It is a leftover from an earlier offline Phase 1/2
> pipeline whose `src/` code is no longer part of this repository. No module in the current
> pipeline reads it — `benchmarks/run_experiments.py` takes its window size, stride and
> engine hyperparameters from CLI flags and in-code defaults. It is kept for reference only.

---

## Getting started

```bash
pip install numpy                                           # enough for SACE itself
pip install -r industrial_anomaly_pipeline/requirements.txt  # v1 engines, baselines and tests
```

The NASA C-MAPSS turbofan degradation benchmark (simulated data) ships with the repository under
`industrial_anomaly_pipeline/data/nasa_cmapss/`. The synthetic five-channel Tool Condition
Monitoring stream (TCM5) is generated from a fixed seed and needs no download, so the latency
and stress experiments are reproducible anywhere.

Two further sources are implemented in the loader but not bundled:

- **NASA SMAP / MSL** — supported against the standard `telemanom` per-channel layout, but
  licence-gated. Place the extracted contents under `data/smap_msl/` and the loader will pick
  them up; otherwise it raises with setup instructions rather than substituting other data.
- **MVTec-AD** — an image-patch visual-defect benchmark, not representable as an MTS window
  stream. The loader documents the mismatch and raises rather than reshaping pixels into a
  fake sensor vector.

### Run the full benchmark suite

```bash
cd industrial_anomaly_pipeline

python benchmarks/run_sace.py                   # all methods, several minutes; overwrites results/sace_accuracy.json
python benchmarks/run_sace.py --families sace --out sace_only.json   # SACE and ablations only
python benchmarks/run_streaming.py              # run on an otherwise idle machine

# v1 harness
python benchmarks/run_experiments.py            # full run, writes benchmarks/results/experiment_results.json
python benchmarks/run_experiments.py --quick    # smaller run for a fast smoke test
python benchmarks/run_experiments.py --skip-stress

python benchmarks/visualize_results.py          # regenerate the v1 figures
```

For each (dataset, engine) pair the v1 harness fits the engine on normal-operation windows,
calibrates the composite scoring node on a held-out normal split, then streams the labelled
test split through **in temporal order**, recording per-window latency and classification
outcome exactly as a deployed system would encounter them. A separate harness drives the real
`asyncio` pipeline (producers → bounded queue → consumer → engine) well beyond provisioned
capacity to measure throughput, drop rate and latency stability under load.

### Exercise the ingestion layer end to end

```bash
python main.py --n-producers 5 --n-features 20 --messages-per-producer 500
```

`main.py` wires the producers, queue and consumer to a minimal baseline detector purely to
demonstrate the ingestion path; the production engines live in `analytics/`.

---

## Testing

```bash
cd industrial_anomaly_pipeline
python -m pytest tests/ benchmarks/test_latency.py -v
```

83 test functions across seven modules. Each maps to a specific behaviour or a specific
reliability finding, so a regression re-surfaces the exact defect it guards against:

| Module | Tests | Coverage |
|---|---:|---|
| `tests/test_ingestion.py` | 16 | Producer contracts, overflow policies, windowing and stride, bounded in-flight dispatch as real backpressure, handler-exception isolation, thread-safe aggregation, NaN/Inf sanitisation |
| `tests/test_analytics.py` | 17 | Both engines under the SLA, shape and channel guards, NaN imputation, zero-variance channels, no-autograd-graph inference, determinism, Dense vs LSTM window-length behaviour |
| `tests/test_evaluation.py` | 17 | Harmonic-mean singularities, threshold behaviour before sufficient history, the anomaly-cannot-drag-the-baseline rule, recovery from sustained drift, degenerate centroid inputs |
| `benchmarks/test_latency.py` | 6 | SLA assertions per engine, relative Dense/LSTM cost, end-to-end composite scoring, quantised-inference non-regression |
| `tests/test_sace.py` | 18 | False-alarm control, causality, batch/stream equivalence, missing data, unit invariance, save/load, runtime, CLI, NumPy-only imports, age-matched AUC |
| `tests/test_v1_repairs.py` | 8 | Regressions for the audited defects: labels, windows spanning engines, leakage, scaling, fusion, silenced faults |
| `tests/test_visualize_results.py` | 1 | All four result figures render to non-empty files |

Several tests assert on **timing** rather than state, because the defects they guard against
are temporal — a state-only assertion would pass against both the correct and the defective
implementation.

---

## Design notes

**Why bound in-flight dispatch.** A `ThreadPoolExecutor`'s internal work queue has no size
limit. Submitting to it unconditionally as packets arrive lets queued-but-not-yet-run handler
calls — each holding a reference to its own window array — accumulate without bound whenever
handlers cannot keep pace. Nothing raises and nothing logs; the process grows until it is
killed. Bounding in-flight tasks with an `asyncio.Semaphore` converts that silent failure into
a visible one: a saturated pool suspends dispatch, which stops intake, which fills the queue,
which finally backpressures the producers — one coherent, testable chain.

**Why DMD for the fast-track engine.** It is a closed-form linear-algebra fit (an SVD plus a
few matrix products), so there is no training loop and initialisation is bounded by matrix
factorisation rather than an optimiser. Per-window inference is a single small matrix product,
which is what keeps p99 latency in the sub-millisecond range regardless of window length.

**Why not the harmonic mean for fusion.** `2·d·e / (d + e + ε)` follows the *smaller* input, so a
window scores low if *either* term is low, and on unscaled inputs one term replaces the other. v1
used it, and the networks' output never reached the C-MAPSS decision. The default is now the larger
of the two standardised terms; `fusion="harmonic"` reproduces v1.

**Why only non-flagged scores update the threshold baseline.** Otherwise a sustained anomaly drags
the boundary up until it stops flagging itself. v1 also re-learned its baseline after 50 consecutive
flags to follow drift, which silenced persistent faults. That is now off by default; set
`stuck_run_length` where drift is expected and faults are brief.

**Window-level labelling policy.** A window inherits the anomalous label if *any* reading
inside it is anomalous. This is standard in the industrial CPS literature and favours recall on
partial-window anomalies, but it is a modelling choice that materially affects reported F1 — a
longer window mechanically raises the anomaly rate.

**C-MAPSS labels and splits.** Test labels use the true remaining life from the supplied RUL files.
The trailing 30-cycle horizon is trimmed from training, windows never span two engines, and
validation holds out whole engines.

---

## Known limitations

- C-MAPSS is a simulation and TCM5 and the SACE fleet are synthetic. No field data was evaluated.
- The SACE false-alarm bound assumes new machines resemble the calibration machines and run about as long.
- v1 has no drift model: with fault silencing removed, its F1 on the drifting TCM5 stream is about 0.26.
- Everything ran on one computer. Network, serialisation, broker and multi-node effects are untested.
- The system is decision support with a human in the loop, not a protective function.

---

## Documents

- **Current paper** — `industrial_anomaly_pipeline/paper/research_paper_v2` (`.md` is the source;
  `node build_v2.js` then `./render_pdfs.sh` builds the DOCX, HTML and PDF).
- **Defense cheat sheet** — `defense_cheat_sheet.html/.pdf`, matching paper v2.
- **Original paper** — `research_paper.*`, `ieee_paper.html`: superseded, see above.
- **Supporting material** — context and literature, project life cycle and tools, verification
  and traceability, results, professional/ethical/social/sustainability considerations, and a
  critical appraisal. Kept outside this repository; any v1 accuracy figures in it need updating.

---

## Key references

- Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic
  Thresholding*, KDD 2018.
- Malhotra et al., *Long Short Term Memory Networks for Anomaly Detection in Time Series*,
  ESANN 2015.
- Schmid, *Dynamic mode decomposition of numerical and experimental data*, JFM 2010.
- Cleveland et al., *STL: A Seasonal-Trend Decomposition Procedure Based on Loess*,
  J. Official Statistics 1990.
- Saxena et al., *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*,
  PHM 2008 — the C-MAPSS benchmark.
- Kim et al., *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*, AAAI 2022.
- Wu & Keogh, *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the
  Illusion of Progress*, IEEE TKDE 2023.
