# SACE

Streaming anomaly detection for fleets of machines. Needs Python 3.10+ and NumPy, nothing else. Copy this folder into any project.

```python
from sace import SACE

model = SACE().fit(healthy_series, contexts)     # lists of (time, channels) arrays, one per machine
model.calibrate(other_series, other_contexts, alpha=0.1)  # healthy machines NOT used in fit
score, alarm = model.update(slots, samples, context)      # one new sample for each listed machine
model.explain(slot)                              # share of the level evidence per sensor
model.reset_state([slot])                        # after maintenance
model.save("model.npz"); SACE.load("model.npz")  # includes live state
```

For CSV files: `python -m sace fit --help` and `python -m sace monitor --help`.

**Guarantee.** A healthy machine from the same fleet has at most probability `alpha` of *ever* alarming over a life comparable to the calibration lives. `alpha=0.1` needs at least 9 calibration machines; with fewer, the threshold is infinite and nothing alarms.

**Advice.** Use 20+ fitting machines. Set `SACEConfig(use_dynamics=False)` if you only expect slow wear. Use `MicroBatchRuntime` for live streams and `shard_of` to spread machines over processes.

Method, results and limitations: `../paper/research_paper_v2.md`.
