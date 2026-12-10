"""Build manuscripts and their one-page summaries beside their LaTeX sources.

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
    "local_global_support_gap",
    "from_local_support_to_feature_count",
    "local_support_transfer",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("papers", nargs="*", metavar="MANUSCRIPT",
                        help="Manuscript stem; omit to build all papers.")
    parser.add_argument("--summaries-only", action="store_true",
                        help="Build only the one-page companion PDFs.")
    args = parser.parse_args()
    unknown = set(args.papers) - set(PAPERS)
    if unknown:
        parser.error("Unknown manuscript(s): " + ", ".join(sorted(unknown)))
    executable = shutil.which("pdflatex")
    if executable is None:
        parser.error("pdflatex is not on PATH; install a LaTeX distribution first.")
    for stem in args.papers or PAPERS:
        paper_directory = Path("papers") / stem
        sources = [] if args.summaries_only else [paper_directory / f"{stem}.tex"]
        summary = paper_directory / f"{stem}_one_page.tex"
        if summary.is_file():
            sources.append(summary)
        for source in sources:
            command = [executable, "-interaction=nonstopmode", "-halt-on-error",
                       f"-output-directory={paper_directory.as_posix()}",
                       source.as_posix()]
            for _ in range(2):
                result = subprocess.run(command, cwd=ROOT, capture_output=True,
                                        text=True, errors="replace")
                if result.returncode:
                    print("\n".join(result.stdout.splitlines()[-35:]))
                    print(result.stderr)
                    raise SystemExit(result.returncode)
            print(f"Built {source.with_suffix('.pdf').as_posix()}", flush=True)



if __name__ == "__main__":
    main()
