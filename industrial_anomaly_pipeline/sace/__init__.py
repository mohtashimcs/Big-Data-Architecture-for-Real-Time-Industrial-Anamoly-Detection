"""SACE: Self-referenced Asset Conformal Evidence.

A standalone (NumPy + standard library only) streaming anomaly detector for
fleets of machines. See sace/README.md for the method and its guarantee.
"""
from sace.conformal import conformal_threshold
from sace.engine import SACE, SACEConfig, StepResult
from sace.runtime import MicroBatchRuntime, RingBuffer, shard_of

__all__ = ["SACE", "SACEConfig", "StepResult", "MicroBatchRuntime", "RingBuffer",
           "conformal_threshold", "shard_of"]
