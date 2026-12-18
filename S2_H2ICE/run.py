"""Run this study alone (all stages, all local CPU cores / GPUs).

    python run.py                 # setup -> tune -> analyze -> report
    python run.py --quick         # smoke test (minutes)
    python run.py --stage analyze # re-create figures/tables only
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

if __name__ == "__main__":
    from pidopt.runner import main

    main([HERE])
