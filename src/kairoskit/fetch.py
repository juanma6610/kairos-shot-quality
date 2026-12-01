"""Download the SkillCorner opendata-basketball checkout.

The only module that touches the network.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from kairoskit.paths import Source, source_candidates
from kairoskit.validate import check_source, is_pointer

__all__ = ["FetchError", "fetch"]

log = logging.getLogger(__name__)

UPSTREAM = "https://github.com/SkillCorner/opendata-basketball.git"
MEDIA = "https://media.githubusercontent.com/media/SkillCorner/opendata-basketball/main/{path}"
_CHUNK = 1 << 20


class FetchError(RuntimeError):
    """The dataset could not be downloaded."""


def _git(
    *args: str, cwd: Path | None = None, timeout: int = 600
) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=env,
            timeout=timeout,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FetchError("git is not installed or not on PATH") from exc
    except subprocess.SubprocessError as exc:
        raise FetchError(f"git {args[0]} failed: {exc}") from exc


def _pointer(path: Path) -> tuple[str, int] | None:
    """The (sha256, size) an LFS stub promises, or None if this isn't a stub."""
    if not is_pointer(path):
        return None
    text = path.read_text(errors="replace")
    oid = re.search(r"oid sha256:([0-9a-f]{64})", text)
    size = re.search(r"size (\d+)", text)
    return (oid.group(1), int(size.group(1))) if oid and size else None


def _restore_stubs(layout: Source, games: list[int]) -> None:
    """Put LFS stubs back so there is something to re-download against.

    The stub carries the checksum and size, so deleting a tracking file destroys
    the only record of what it should be. Git has the stub — it is what is
    committed — so delete, then check the paths out with the smudge disabled.
    """
    paths = [layout.tracking(g) for g in games]
    for path in paths:
        path.unlink(missing_ok=True)
    rel = [p.relative_to(layout.root).as_posix() for p in paths]
    proc = _git("checkout", "--", *rel, cwd=layout.root, timeout=120)
    if proc.returncode != 0:
        raise FetchError(f"could not restore LFS stubs:\n{proc.stderr.strip()}")


def _download(url: str, dest: Path, size: int, oid: str, retries: int = 3) -> None:
    """Download and verify, or raise."""
    for attempt in range(1, retries + 1):
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "kairoskit"})
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                open(part, "wb") as fh,
            ):
                digest = hashlib.sha256()
                while chunk := response.read(_CHUNK):
                    fh.write(chunk)
                    digest.update(chunk)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            part.unlink(missing_ok=True)
            if attempt == retries:
                raise FetchError(f"{type(exc).__name__}: {exc}") from exc
            time.sleep(2 * attempt)
            continue

        if digest.hexdigest() == oid:
            part.replace(dest)
            return
        got = part.stat().st_size
        part.unlink()
        if got < 1000:
            raise FetchError("server returned a stub, not the object")
        if attempt == retries:
            raise FetchError(f"checksum mismatch after {got} bytes")


def fetch(
    dest=None,
    *,
    games: list[int] | None = None,
    verify: bool = True,
    force: bool = False,
) -> Source:
    """Download the checkout and return where it landed.

    Parameters
    ----------
    dest
        Defaults to the last place `kairoskit.paths.source` looks — the user cache.
    games
        Pull tracking only for these ids. None pulls all. Events,
        metadata and aggregates always arrive with the clone.
    verify
        Run `check_source` before returning.
    force
        Re-download tracking even where it is already present.
    """
    started = time.perf_counter()
    root = Path(dest).expanduser() if dest else source_candidates()[-1]
    layout = Source(root.resolve())

    if not (layout.root / ".git").exists():
        log.info("cloning into %s (LFS deferred)", layout.root)
        layout.root.parent.mkdir(parents=True, exist_ok=True)
        proc = _git("clone", "--depth", "1", UPSTREAM, str(layout.root))
        if proc.returncode != 0:
            raise FetchError(f"git clone failed:\n{proc.stderr.strip()}")

    available = layout.game_ids()
    if not available:
        raise FetchError(f"no game directories under {layout.root}")
    if games and (unknown := sorted(set(games) - set(available))):
        raise FetchError(f"unknown game id(s) {unknown}; available: {available}")
    wanted = sorted(set(games) & set(available)) if games else available

    # A missing file has no stub to download against, so restore it first.
    if stale := (
        wanted if force else [g for g in wanted if not layout.tracking(g).exists()]
    ):
        _restore_stubs(layout, stale)

    pending = {g: p for g in wanted if (p := _pointer(layout.tracking(g)))}
    log.info(
        "%d to download, %d already present", len(pending), len(wanted) - len(pending)
    )

    if pending:
        patterns = ",".join(f"data/matches/{g}/*tracking*" for g in pending)
        proc = _git("lfs", "pull", "--include", patterns, cwd=layout.root, timeout=1800)
        if proc.returncode != 0:
            log.info("git-lfs unavailable or failed, using HTTPS")
        pending = {g: p for g, p in pending.items() if _pointer(layout.tracking(g))}

    for game_id, (oid, size) in sorted(pending.items()):
        target = layout.tracking(game_id)
        rel = target.relative_to(layout.root).as_posix()
        log.info("downloading %s (%.0f MB)", rel, size / 1e6)
        _download(MEDIA.format(path=rel), target, size, oid)

    if verify:
        report = check_source(layout, games=wanted)
        if not report.ok:
            raise FetchError(str(report))

    log.info("ready at %s (%.1fs)", layout.root, time.perf_counter() - started)
    return layout


def main(argv: list[str] | None = None) -> int:
    """Thin CLI: parse, call the library, print. `python -m kairoskit.fetch`."""
    import argparse

    parser = argparse.ArgumentParser(description="Download the ACB open dataset.")
    parser.add_argument("--dest")
    parser.add_argument("--games", nargs="*", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        layout = fetch(
            args.dest, games=args.games, force=args.force, verify=not args.no_verify
        )
    except FetchError as exc:
        print(f"error: {exc}")
        return 1
    print(layout.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
