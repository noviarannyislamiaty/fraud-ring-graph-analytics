"""Fraud ring detection with graph analytics (networkx + scikit-learn, no neural nets)."""
import os

# Small data: single-threaded OpenMP is faster and avoids oversubscription on shared CPUs.
# Must be set before scikit-learn is imported; override by exporting OMP_NUM_THREADS yourself.
os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "1.0.0"
