"""Build the manuscript PDFs, keeping LaTeX intermediates beside their sources.

Usage: python scripts/build_papers.py [manuscript_stem ...]
With no arguments, build all registered manuscripts. Requires pdflatex on PATH.
"""

import argparse
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PAPERS = (
    "exact_sparsification",
    "c_star_companion_note",
    "feature_pruning_bridge",
    "random_subset_support_note",
    "conditional_mean_support_note",
    "support_width_note",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("papers", nargs="*", metavar="MANUSCRIPT",
                        help="Manuscript stem; omit to build all papers.")
    args = parser.parse_args()
    unknown = set(args.papers) - set(PAPERS)
    if unknown:
        parser.error("Unknown manuscript(s): " + ", ".join(sorted(unknown)))
    executable = shutil.which("pdflatex")
    if executable is None:
        parser.error("pdflatex is not on PATH; install a LaTeX distribution first.")
    for stem in args.papers or PAPERS:
        command = [executable, "-interaction=nonstopmode", "-halt-on-error",
                   "-output-directory=papers", f"papers/{stem}.tex"]
        for _ in range(2):
            result = subprocess.run(command, cwd=ROOT, capture_output=True,
                                    text=True, errors="replace")
            if result.returncode:
                print("\n".join(result.stdout.splitlines()[-35:]))
                print(result.stderr)
                raise SystemExit(result.returncode)
        print(f"Built papers/{stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
