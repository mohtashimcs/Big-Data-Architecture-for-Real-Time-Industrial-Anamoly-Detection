# SACE: Lifetime False-Alarm Control for Streaming Anomaly Detection over Machine Fleets

Mohtashim Ali · Ulster University, Manchester · Ali-M61@ulster.ac.uk

> Supersedes `research_paper.md`. Section II lists the errors in that version. All numbers come from
> `benchmarks/results/sace_accuracy.json` and `sace_streaming.json`.

## Abstract

Industrial monitoring systems are usually calibrated per sample, although operators experience alarms per machine. We present SACE (Self-referenced Asset Conformal Evidence), a streaming detector that bounds the probability that a healthy machine *ever* raises a false alarm during its healthy life. SACE removes the effect of operating conditions, compares each machine with its own baseline through a closed-form Bayesian posterior that carries its own uncertainty, accumulates evidence at several time scales, and calibrates on whole machines rather than correlated samples. Fitting is closed form, scoring is recursive, and the implementation needs only NumPy. On the four simulated C-MAPSS turbofan subsets (5 random engine splits) SACE reaches a mean AUC-ROC of 0.980, against 0.964 for the best baseline (0.967 against 0.935 when only cycles of similar age are compared), and warns at least 30 cycles before failure on 88.5% of engines against 83.5%, at a measured lifetime false-alarm rate of 8.0% for a 10% target. One process sustains 200,000 samples/s with end-to-end p99 latency below 15 ms. We also report an audit of our earlier pipeline, in which 90% of the anomaly labels were wrong.

## I. Problem

A fleet of machines streams multivariate samples $x_{a,t}$ with optional operating context $c_{a,t}$ (load, altitude, speed). Three facts make fixed thresholds fail:

1. **Context moves sensors more than faults do.**
2. **Healthy machines differ.** Manufacturing variation makes one machine's normal another's fault.
3. **Samples are not independent.** A per-sample false-alarm rate says little about how often a machine will raise a false alarm over its life, which is what operators pay for.

**Contributions.** (i) Run-level conformal calibration, already used in other fields, applied to machine fleets, so that the false-alarm guarantee covers a machine's healthy lifetime. (ii) A multivariate self-reference with explicit uncertainty, which lets a machine be scored from its first sample. (iii) A constant-time recursive form with load-adaptive micro-batching. (iv) A corrected, engine-disjoint C-MAPSS protocol and an audit of common errors.

## II. Audit of the previous version

| # | Defect | Evidence | Consequence |
|---|---|---|---|
| 1 | Test engines are truncated *before* failure, but their last 30 cycles were labelled "near failure"; the supplied RUL file was ignored | 3000 rows labelled, 307 correct; 25 of 100 engines actually get that close | All published C-MAPSS accuracy figures are invalid |
| 2 | Unscaled distance and error fused by harmonic mean, which follows the *smaller* term | LSTM and Dense autoencoders had identical metrics to 16 digits, equal to distance alone | The neural networks had no effect on C-MAPSS results |
| 3 | Autoencoders trained on raw units (channel means from about 0 to 9061) | Median reconstruction MSE $1.0\times10^7$ (LSTM) | The networks did not learn the signal |
| 4 | STL needs two periods; windows held one | Zero STL calls in the benchmark configuration | "DMD+STL" never used STL |
| 5 | Zero-padded moving average | Code review; regression test | Artificial residual at window edges on offset channels |
| 6 | After 50 flags the threshold re-learned the fault as normal | A 300-window fault was flagged 50 times | Persistent faults were silenced |
| 7 | Windows joined two different engines; overlapping windows were shuffled across train and validation | 22% of test windows spanned two engines | Artificial jumps; leakage |
| 8 | "Latency" excluded queueing | Section V-C | Overload looked healthy |
| 9 | Paper and artefacts disagreed | Reported stress results (e.g. 65.1% drop) differ from the stored run (0%); "single CPU core" was not enforced; C-MAPSS was called real but is simulated; "VersaGuardian" had no citation and we could not locate a source | Claims withdrawn |
| 10 | `eval()` on a downloaded CSV | Code review | Possible code execution; now `ast.literal_eval` |

The v1 engines were repaired (1-3, 5-7, 10; the STL fallback now logs a warning) and serve as baselines below. One repair has a visible cost: on the drifting synthetic TCM5 stream, v1's F1 falls from about 0.7 to 0.26 (quick configuration), where it flags almost everything. Its earlier score relied on defect 6 to absorb the drift; v1 has no proper drift model.

## III. Related work

Benchmark practice in this field has been criticised for flawed datasets [6] and for evaluation choices that inflate scores [7]; our audit found mislabelled ground truth, one of the flaws named in [6], in our own work. The ingredients of SACE are established: Hotelling/EWMA control charts, dynamic mode decomposition, empirical Bayes, and split conformal prediction. Online DMD has been used for change-point detection in industrial streams [1]; conformal martingales address multivariate change points [2]; residual-based detection with healthy-data thresholds has been studied on N-CMAPSS, a newer dataset from the same simulator [3]; and normalising sensors within operating regimes is established practice [4].

**Closest work.** Calibrating on one maximum score per run is not new. Jing et al. [8] use it to bound the probability of *ever* crossing a threshold while monitoring diffusion models, and Ward et al. [9] use it to detect robot failures. ConfGuard [10] calibrates on whole C-MAPSS engine trajectories and anchors its score to each engine's own history, but it guards remaining-life predictions against attacks, and it bounds the expected *share* of a clean engine's windows that are flagged, not the probability that the engine ever alarms. What SACE adds is the combination: context removal, a per-machine posterior with explicit uncertainty, and run-level calibration over a machine fleet. Our search found no earlier method with all three, but it was limited and does not prove priority.

## IV. Method

**Context.** A quadratic ridge map $f$ fitted on healthy fleet data gives $r = (x - f(c))/s$. Channels fully explained by context are dropped.

**Joint whitening.** Let $S$ be the within-machine covariance (lightly shrunk) and $B$ the between-machine covariance of $r$. We choose $M$ with $M^\top S M = I$ and $M^\top B M = \Lambda$ diagonal, and set $y = M^\top r$.

**Self-reference with uncertainty.** Machine $a$ has an unknown offset $b_a \sim N(0,\Lambda)$. With $n$ earlier samples and autocorrelation inflation $\kappa_j = (1+\rho_j)/(1-\rho_j)$,

$$\hat b_j = \frac{\lambda_j \sum_i y_{ij}}{n\lambda_j + \kappa_j}, \qquad P_j = \frac{\lambda_j \kappa_j}{n\lambda_j+\kappa_j}, \qquad z = y-\hat b .$$

Learning stops after 30 samples, so a slow fault is not absorbed later. Our first design shrank each channel separately and omitted $P$. It detected only 21% of synthetic faults on development seeds, because early baseline error inflated the threshold; the form above detected 96%.

**Evidence.** For memories $g\in\{1, 0.3, 0.1, 0.03\}$:

- *level:* $\sum_j \bar z_{g,j}^2/(\mathrm{Var}[\bar z_{g,j}] + P_j)$, where $\bar z_g$ is an EWMA;
- *dynamics:* an EWMA of $\lVert v\rVert^2$, where $v$ is the whitened innovation of a one-step linear operator.

Each log statistic is scaled so that a typical healthy life peaks at 1. The score is the maximum.

**Lifetime calibration.** For $n$ calibration machines not used in fitting, let $m_i$ be the largest score over machine $i$'s healthy life. The threshold $\tau$ is the $\lceil (n+1)(1-\alpha)\rceil$-th smallest $m_i$. If a new machine is exchangeable with them,

$$P\big(\max_t \mathrm{score}_t > \tau\big) \le \alpha ,$$

in finite samples and for any within-machine dependence, since each machine contributes one number. The bound is marginal over calibration draws. It does not hold if the new machine runs much longer than the calibration lives or under conditions the fleet never saw.

**Attribution.** The level statistic splits additively over sensors, so a level alarm can be traced to the channels that caused it.

**Runtime.** State is a struct of arrays, one row per machine, and no window is stored. The consumer takes whatever is waiting: batches are small when idle and grow with load. State is per machine, so hash sharding needs no coordination.

## V. Evaluation

### A. Protocol

C-MAPSS [5] simulates turbofan engines that run to failure, each starting with a different initial wear. Engines are split by whole engine: 40% fit, 30% calibrate, 30% evaluate. Healthy means remaining life above 125 cycles. Every method gets the same lifetime calibration at $\alpha=0.10$. AUC uses the official test files with true remaining life (positive below 30 cycles). "Detected" means the first alarm after the healthy period comes with at least 30 cycles left. Results are means over seeds 0-4. Design decisions used only seeds 100-102; those development splits draw on the same engine pool, so the two sets are not fully independent. "Age only" scores the cycle count and nothing else. The "+ context" baselines receive SACE's own context removal.

### B. Accuracy

AUC-ROC, and fraction of engines detected at least 30 cycles ahead:

| Method | AUC FD001 | FD002 | FD003 | FD004 | **Mean AUC** | **Age-matched AUC** | Det. FD001 | FD002 | FD003 | FD004 | **Mean det.** | Lifetime false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SACE** | 0.984 | 0.979 | 0.977 | 0.978 | **0.980** | **0.967** | 0.960 | 0.954 | 0.847 | 0.779 | **0.885** | 0.080 |
| Isolation Forest + context | 0.954 | 0.965 | 0.978 | 0.958 | 0.964 | 0.935 | 0.807 | 0.846 | 0.867 | 0.821 | 0.835 | 0.095 |
| LSTM AE + context | 0.948 | 0.971 | 0.962 | 0.948 | 0.957 | 0.923 | 0.793 | 0.741 | 0.727 | 0.627 | 0.722 | 0.089 |
| PCA T²+SPE + context | 0.942 | 0.949 | 0.956 | 0.940 | 0.946 | 0.903 | 0.793 | 0.659 | 0.693 | 0.659 | 0.701 | 0.106 |
| v1 LSTM AE (repaired) | 0.938 | 0.895 | 0.976 | 0.912 | 0.930 | 0.873 | 0.807 | 0.562 | 0.807 | 0.592 | 0.692 | 0.080 |
| v1 DMD (repaired) | 0.929 | 0.895 | 0.978 | 0.913 | 0.929 | 0.866 | 0.827 | 0.577 | 0.787 | 0.589 | 0.695 | 0.084 |
| v1 Dense AE (repaired) | 0.936 | 0.888 | 0.976 | 0.903 | 0.926 | 0.867 | 0.807 | 0.510 | 0.813 | 0.544 | 0.669 | 0.083 |
| Age only (no sensors) | 0.911 | 0.879 | 0.836 | 0.751 | 0.844 | 0.553 | 0.647 | 0.700 | 0.313 | 0.432 | 0.523 | 0.101 |

SACE has the best mean AUC and detection, but not every cell. On FD003 and FD004, Isolation Forest (given SACE's context removal) detects slightly more engines, and on FD003 several methods have equal AUC. FD003 detection varies strongly between splits (SD 0.245 for SACE), as thresholds there rest on 30 calibration engines.

**Is it only detecting age?** Every C-MAPSS engine degrades towards failure as it ages, so a detector can look good by tracking age alone; [6] calls this run-to-failure bias, and [7] recommends simple baselines. A score that is only the cycle count, with no sensors, reaches a mean AUC of 0.844 and on FD002 detects 70% of engines, more than PCA and all three v1 engines. Mean plain AUC on this dataset therefore flatters every method. The age-matched AUC compares only cycles in the same 20-cycle age band, where age alone scores 0.553. SACE keeps 0.967 there and its lead over Isolation Forest widens from 0.016 to 0.032. We added this check after seeing the main results; no method was changed because of it.

**Ablation.**

| Variant | Mean AUC | Mean detection | Synthetic detection |
|---|---:|---:|---:|
| Full SACE | 0.980 | 0.885 | 0.984 |
| without self-reference | 0.945 | 0.665 | 0.392 |
| without context | 0.980 | 0.787 | 0.761 |
| without memory | 0.976 | 0.786 | 0.965 |
| without level view | 0.981 | 0.770 | 0.947 |
| without dynamics view | 0.979 | **0.951** | 0.849 |

Self-reference matters most. The dynamics view *costs* detection on C-MAPSS, whose faults are slow level drifts, and is kept because without it changes in dynamics are almost invisible (5.6% detected against 100%). We did not switch the default after seeing these results. Users who expect only slow wear should set `use_dynamics=False`.

**Synthetic fleet** (known onsets; 25 machines per fault and seed; fraction detected):

| Method | spike | level | drift | correlation | dynamics | noise | stuck | false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SACE | 0.94 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.120 |
| v1 DMD (repaired) | 0.09 | 0.06 | 0.06 | 0.28 | 0.99 | 0.34 | 0.29 | 0.125 |
| LSTM AE + context | 0.08 | 0.09 | 0.10 | 0.20 | 0.98 | 0.12 | 0.47 | 0.160 |

We wrote this generator, and its offsets and load effects are what SACE models, so it shows which fault types each part catches and is not independent evidence of superiority. The 12.0% false-alarm rate is above the 10% target but within the sampling error of 5 splits with 40 calibration and 40 healthy test machines each (standard error about 3 points).

### C. Streaming

Latency runs from the time a sample was *due* to its decision, queueing included. Desktop CPU with 16 logical cores, Python, BLAS limited to one thread.

| System | Machines | Offered/s | Decided/s | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|
| v1 DMD | 20 | 500 | 301* | 4.0 | 22.2 |
| v1 DMD | 20 | 1,000 | 563 | 584 | 1,289 |
| v1 DMD | 20 | 5,000 | 646 | 9,843 | 19,119 |
| SACE | 20 | 1,000 | 999 | 2.1 | 3.6 |
| SACE | 20 | 5,000 | 4,997 | 1.4 | 54.1† |
| SACE | 1,000 | 50,000 | 49,940 | 1.4 | 2.9 |
| SACE | 1,000 | 200,000 | 199,818 | 3.2 | 14.4 |

\* Includes window warm-up (580 of 1,500 samples); v1 kept up at this rate. † 2.7 ms in an earlier run. This is an ordinary desktop, not a real-time system, so tail latency is not guaranteed.

v1 scores one window per call and receives packet objects; SACE receives array rows and batches them. The comparison is between system designs, not only algorithms. Closed-loop scoring reached 0.38, 0.76 and 1.30 million samples/s with 1, 2 and 4 processes on one computer. Network transport and multi-node operation were not tested.

## VI. Limitations

- C-MAPSS is a simulation. No field data was evaluated. Engine age alone predicts failure fairly well in it, which inflates plain AUC for every method.
- "Healthy above 125 cycles" is a convention; some engines may already be degrading there, which penalises sensitive detectors.
- At least $\lceil 1/\alpha\rceil-1$ calibration machines are required. With fewer than about 20 fitting machines the threshold rises and detection slows.
- A fault present during a machine's first 30 samples is partly absorbed into its baseline.
- Legitimate long-term drift will eventually alarm. This is deliberate: call `reset_state` after maintenance.
- Mostly missing samples are skipped, so sensor outages need a separate check.

## VII. Conclusion

Calibrating on machine lifetimes gives a guarantee that matches how alarms are experienced, and a posterior baseline with explicit uncertainty makes it useful from the first sample. The audit shows how easily a pipeline with passing tests can report meaningless accuracy. Field data, drift-aware recalibration and multi-node operation are the next steps.

## References

[1] M. Wadinger, M. Kvasnica and Y. Kawahara, "Change-Point Detection in Industrial Data Streams based on Online Dynamic Mode Decomposition with Control," arXiv:2407.05976, 2024.

[2] C. Eliades and H. Papadopoulos, "Multivariate Change-Point Detection Using Feature-Based Inductive Conformal Martingales," Proc. Machine Learning Research, vol. 329, pp. 633-651, 2026.

[3] C.-C. Hsu, G. Frusque and O. Fink, "A Comparison of Residual-based Methods on Fault Detection," Annual Conf. of the PHM Society, vol. 15, no. 1, 2023, doi:10.36001/phmconf.2023.v15i1.3444.

[4] M. Adeel, "Operating-Condition Normalization in C-MAPSS: Matched Historical Baselines, Multi-Seed Robustness, and Prognostic-Score Trade-offs," arXiv:2611.28759, 2026.

[5] A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," Int. Conf. on Prognostics and Health Management, pp. 1-9, 2008, doi:10.1109/PHM.2008.4711414.

[6] R. Wu and E. J. Keogh, "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress," IEEE Trans. Knowledge and Data Engineering, 2021 (early access), doi:10.1109/TKDE.2021.3112126.

[7] S. Kim, K. Choi, H.-S. Choi, B. Lee and S. Yoon, "Towards a Rigorous Evaluation of Time-Series Anomaly Detection," Proc. AAAI Conf. on Artificial Intelligence, vol. 36, no. 7, pp. 7194-7201, 2022.

[8] Y. Jing, C.-Y. Hsu, M. Hoseinpour and Z. Zhang, "Valid Early Detection of Memorization in Diffusion Models," arXiv:2610.34617, 2026.

[9] I. R. Ward et al., "Foundational World Models Accurately Detect Bimanual Manipulator Failures," arXiv:2603.06987, 2026 (accepted at IEEE ICRA 2026).

[10] Arunkumar V, Gangadharan G. R. and S. Senthilkumar, "ConfGuard: A Physics-Grounded Reference Monitor for Predictive-Maintenance Large-Language-Model Agents," arXiv:2611.22288, 2026.
