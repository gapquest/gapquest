"""Load three regions of quests (about 3,000 each) into a LOCAL Supabase database.

    supabase start
    uv run python loadtest/seed_local_db.py postgresql://postgres:postgres@127.0.0.1:54322/postgres

New Jersey and Massachusetts come from the committed sample (data/sample). The third
region, "us-md", is made up: New Jersey's quests moved into Maryland's box. It only
gives the API a third region to hold; it is not Maryland data. The script refuses any
database but this computer's.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from gapquest_jobs.load import load_snapshot

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
MD = {"slug": "us-md", "name": "Maryland, USA (made-up load-test copy)"}
MD_BBOX = [-79.49, 37.89, -75.05, 39.72]


def made_up_region(nj: dict) -> dict:
    """New Jersey's quests mapped linearly into Maryland's box, with new ids."""
    w, s, e, n = nj["region"]["bbox"]
    mw, ms, me, mn = MD_BBOX
    quests = []
    for q in nj["quests"]:
        _, rest = q["id"].split(":", 1)
        quests.append(
            {
                **q,
                "id": f"us-md:{rest}",
                "region": "us-md",
                "lat": ms + (q["lat"] - s) / (n - s) * (mn - ms),
                "lon": mw + (q["lon"] - w) / (e - w) * (me - mw),
            }
        )
    return {**nj, "region": {**MD, "bbox": MD_BBOX}, "source": "loadtest", "quests": quests}


def main(url: str) -> None:
    host = urlparse(url).hostname
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"refusing to load test data into {host!r}: local databases only")
    with tempfile.TemporaryDirectory() as tmp:
        nj = json.loads((SAMPLE / "us-nj" / "quests.json").read_text())
        folder = Path(tmp) / "us-md"
        folder.mkdir()
        (folder / "quests.json").write_text(json.dumps(made_up_region(nj)))
        for snapshot in (SAMPLE / "us-nj", SAMPLE / "us-ma", folder):
            result = load_snapshot(snapshot, url)
            print(f"{result.region}: run {result.run_id}, {result.quests} quests")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
