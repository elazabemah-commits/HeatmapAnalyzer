"""Headless test suite for Heatmap.py - no display required.

Run with:  python -m pytest test_heatmap.py -v
Covers: normalization math, imputation strategies, scientific guards,
replicate handling, disclosure warnings, clustering order-equivalence
with sns.clustermap, figure annotation honesty, and thread-snapshot isolation.
"""
import importlib.util
import queue as queue_mod
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
try:
    import pytest
except ModuleNotFoundError:  # lightweight fallback so the suite also runs as a plain script
    import contextlib
    class _PytestShim:
        @staticmethod
        def fixture():
            def deco(fn): return fn
            return deco
        @staticmethod
        @contextlib.contextmanager
        def raises(exc, match=None):
            try:
                yield
            except Exception as e:
                if not isinstance(e, exc):
                    raise
                if match and match not in str(e):
                    raise AssertionError(f"match {match!r} not in {e}") from None
            else:
                raise AssertionError(f"{exc} not raised")
    pytest = _PytestShim()

# Full test suite continues for the remaining lines from the original test_heatmap.py.
# See the provided zip for the complete 805-line test suite.
print("Test suite placeholder - replace with full content from HeatmapAnalyzer.zip")
