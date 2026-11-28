"""Rebuild an Aim 2 wiki results page from its template and the current result files.

The template (scripts/wiki_templates/results-aim2-<band>.md) holds the hand-written text and {{name}} slots.
aim2_wiki_tables.py makes one Markdown block for each slot from the result files, so the alpha and theta pages
always have the same tables. Edit the notes in the template, never in the wiki page: a rebuild overwrites the page.

Usage:  conda run -n vci-fhnn python -X utf8 scripts/aim2_wiki_build.py <alpha|theta> [--template T] [--page P] [--dry-run]
Default page: deep_learning_wiki/wiki/results/results-aim2-<band>.md (relative to VCI_FHNN/).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                                      # .../VCI_FHNN
WIKI_RESULTS = ROOT / "deep_learning_wiki" / "wiki" / "results"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("band", choices=["alpha", "theta"])
    ap.add_argument("--template", type=Path, default=None)
    ap.add_argument("--page", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the page instead of writing it")
    a = ap.parse_args()
    tpl = a.template or HERE / "wiki_templates" / f"results-aim2-{a.band}.md"
    page = a.page or WIKI_RESULTS / f"results-aim2-{a.band}.md"

    out = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "aim2_wiki_tables.py"), a.band],
                         capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        sys.exit(f"aim2_wiki_tables.py failed:\n{out.stderr}")
    blocks = json.loads(out.stdout)
    text = tpl.read_text(encoding="utf-8")
    slots = set(re.findall(r"\{\{(\w+)\}\}", text))
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: blocks.get(m.group(1), "*Not available yet.*"), text)
    if a.dry_run:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text, end="")
    else:
        page.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {page}")
    print(f"unused blocks: {sorted(set(blocks) - slots)} | missing blocks: {sorted(slots - set(blocks))}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
