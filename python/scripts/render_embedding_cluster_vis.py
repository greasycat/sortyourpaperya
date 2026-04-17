from __future__ import annotations

import argparse
import json
from pathlib import Path

from syp_paperfetch.analysis.visualization import write_markmap_html


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a markmap-based cluster visualization from embedding-analysis artifacts."
    )
    parser.add_argument("analysis_dir", type=Path, help="Path to an analysis output directory.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path. Defaults to <analysis_dir>/vis.html.",
    )
    parser.add_argument(
        "--title",
        default="SciJudgeBench Diverse Cluster Map",
        help="Page title and root markmap title.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis_dir = args.analysis_dir.resolve()
    assignments_path = analysis_dir / "best_cluster_assignments.json"
    assignments = json.loads(assignments_path.read_text(encoding="utf-8"))

    output_path = args.output.resolve() if args.output else analysis_dir / "vis.html"
    write_markmap_html(output_path, assignments=assignments, title=args.title)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
