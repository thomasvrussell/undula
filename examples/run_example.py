"""Run one of UNDULA's example cases from the command line.

    python examples/run_example.py CASE [--backend cpu|gpu] [--size N] [--data DIR] [--out DIR]

CASE is roman_reference_only, roman_joint, jwst_reference_only or jwst_joint. The notebooks in
this folder run the same cases step by step, with figures; both use ``undula_examples.py``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from undula_examples import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
