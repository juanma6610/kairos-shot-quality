#!/usr/bin/env python3
"""Check that the SkillCorner basketball open-data clone is complete and real.

The tracking files live in Git LFS. If you cloned without git-lfs installed (or
with GIT_LFS_SKIP_SMUDGE=1), they are 133-byte pointer stubs that look like
corrupt JSON when you try to read them. This tells you which is which.

Usage:
    python scripts/verify_data.py /path/to/opendata-basketball
    python scripts/verify_data.py            # uses $SKC_REPO, else ./opendata-basketball
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

LFS_MAGIC = b"version https://git-lfs"


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def is_lfs_pointer(path: Path) -> tuple[bool, int]:
    """Return (is_pointer, declared_size). declared_size is 0 for real files."""
    with open(path, "rb") as fh:
        head = fh.read(200)
    if not head.startswith(LFS_MAGIC):
        return False, 0
    for line in head.decode("utf-8", "replace").splitlines():
        if line.startswith("size "):
            return True, int(line.split()[1])
    return True, 0


def main() -> int:
    root = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else os.environ.get("SKC_REPO", "opendata-basketball")
    ).expanduser().resolve()

    if not (root / "data" / "matches").is_dir():
        print(f"! {root} does not look like the opendata-basketball repo")
        print("  expected a data/matches/ directory inside it")
        return 1

    print(f"repo: {root}\n")

    games = sorted(p for p in (root / "data" / "matches").iterdir() if p.is_dir())
    print(f"{len(games)} game folder(s) found\n")

    print(f"{'game':>8}  {'tracking':>12}  {'events':>10}  {'meta':>8}  status")
    print("-" * 62)

    pointers, real, missing = [], [], []
    for g in games:
        gid = g.name
        trk = g / f"{gid}_tracking_data.jsonl.gz"
        evt = g / f"{gid}_dynamic_events.json"
        meta = g / f"{gid}_game_data.json"

        if not trk.exists():
            missing.append(gid)
            status, trk_s = "TRACKING MISSING", "-"
        else:
            ptr, declared = is_lfs_pointer(trk)
            if ptr:
                pointers.append(gid)
                status = f"LFS POINTER (needs {human(declared)})"
                trk_s = human(trk.stat().st_size)
            else:
                real.append(gid)
                status = "ok"
                trk_s = human(trk.stat().st_size)

        evt_s = human(evt.stat().st_size) if evt.exists() else "MISSING"
        meta_s = human(meta.stat().st_size) if meta.exists() else "MISSING"
        print(f"{gid:>8}  {trk_s:>12}  {evt_s:>10}  {meta_s:>8}  {status}")

    print()
    for name, path in (
        ("matches.json", root / "data" / "matches.json"),
        ("player_id_aliases.csv", root / "data" / "player_id_aliases.csv"),
    ):
        print(f"  {name:<24} {'ok' if path.exists() else 'MISSING'}")
    agg = root / "data" / "aggregates"
    if agg.is_dir():
        for f in sorted(agg.glob("*.csv")):
            print(f"  {f.name:<24} {human(f.stat().st_size)}")

    if pointers:
        print(f"\n! {len(pointers)} tracking file(s) are LFS pointers, not data.")
        print("  Fix with:")
        print("      git lfs install")
        print('      git lfs pull --include="data/matches/*/*tracking*"')
        print("  (or one game at a time:")
        print(f'      git lfs pull --include="data/matches/{pointers[0]}/*tracking*")')
        return 2

    if missing:
        print(f"\n! tracking file absent for: {', '.join(missing)}")
        return 2

    # One real file: confirm it decompresses and matches the documented schema.
    probe = min(real) if real else None
    if probe:
        trk = root / "data" / "matches" / probe / f"{probe}_tracking_data.jsonl.gz"
        with gzip.open(trk, "rt") as fh:
            first = json.loads(fh.readline())
        expected = {"frameIdx", "wallClock", "gameClock", "period",
                    "homePlayers", "awayPlayers", "ball"}
        got = set(first)
        print(f"\nprobe {probe}: first frame keys ok"
              if expected <= got
              else f"\n! probe {probe}: unexpected keys {sorted(expected - got)} missing")

    print(f"\n{len(real)}/{len(games)} games have real tracking data. Ready to build the cache.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
