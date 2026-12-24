"""Use an independent, complete-file cache. No changes to the earlier split on disk."""

from pathlib import Path
import sys, json
from nvraw import data
from nvraw.focus import load

ROWS = json.loads(Path(__file__).with_name("manifest.json").read_text())


def ids(split):
    return [k for k, v in ROWS.items() if v["split"] == split]


def complete():
    # In the previous loader 'pilot' selects complete files and SHA checking.
    data.ROWS.clear()
    data.ROWS.update({k: dict(r, split="pilot") for k, r in ROWS.items()})


if __name__ == "__main__":
    complete()
    data.fetch(Path(sys.argv[1]), "all")
