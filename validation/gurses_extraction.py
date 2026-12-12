"""Gurses et al., arXiv:2206.04525v2: lumped-model parameters from the published measurements.

Run from the repository root: python -m validation.gurses_extraction
"""
import csv
from pathlib import Path

from meshtherm.lumped import gurses_table


def main():
    rows = gurses_table()
    for quantity, ours, paper, where in rows:
        ref = "" if paper is None else f"   paper {paper:.4g} ({where})"
        print(f"{quantity:58s} {ours:9.4g}{ref}")
    out = Path(__file__).parent / "results" / "gurses_extraction.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        csv.writer(f).writerows([("quantity", "this_code", "paper", "source"), *rows])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
