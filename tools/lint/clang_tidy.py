#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Group changed files by translation unit and run oneAPI clang-tidy from tools/lint/run.sh."""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from itertools import chain
from pathlib import Path


@cache
def includes(source: Path) -> set[str]:
    try:
        text = source.read_text(errors="replace")
    except FileNotFoundError:  # A generated source in the database may not exist yet.
        return set()
    names = set()
    for delim, name in re.findall(r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]', text, re.M):
        names.add("include/" + name)
        if delim == '"':  # Private headers may be included relative to the source.
            names.add(Path(name).name)
    return names


def plan(build: Path, files: list[Path]) -> dict[Path, list[Path]]:
    entries = json.loads((build / "compile_commands.json").read_text())
    sources = {Path(os.path.relpath(Path(e["directory"]) / e["file"])) for e in entries}
    targets: dict[Path, list[Path]] = {}
    for f in files:
        if f.suffix == ".cpp":
            if f in sources:
                targets[f] = [f]
            else:  # Do not let clang-tidy guess flags for sources this build does not compile.
                print(f"== clang-tidy: {f} skipped (not compiled in {build})")

    # Prefer changed sources, then reuse auxiliary TUs, before searching the rest of the build.
    # A header needs its includer's flags (e.g. -fsycl) and macros defined before the include.
    ordered = sorted(sources)

    def includer(keys: set[str]) -> Path | None:
        for source in chain(targets, ordered):
            if source in sources and not keys.isdisjoint(includes(source)):
                return source
        return None

    for h in files:
        if h.suffix != ".hpp":
            continue
        key = str(h) if h.is_relative_to("include") else h.name
        tu = includer({key})
        if tu is None:
            # Some public headers are included only by another header (e.g. shapes in layout.hpp).
            parents = {str(p) for p in Path("include").rglob("*") if p.is_file() and key in includes(p)}
            tu = includer(parents)
        targets.setdefault(tu or h, []).append(h)
    return targets


def main(tidy: str, build: Path, jobs: str, files: list[Path]) -> int:
    if not re.fullmatch(r"[1-9][0-9]*", jobs):
        sys.exit("XESTRATA_LINT_JOBS must be a positive integer")
    targets = plan(build, files)
    if not targets:
        return 0
    workers = min(int(jobs), len(targets))
    print(f"== clang-tidy: {len(targets)} translation units, {workers} jobs", flush=True)
    command = [tidy, "--quiet", "-p", str(build), f"--config-file={Path(__file__).with_name('clang-tidy.yaml')}",
               "--warnings-as-errors=*", "--header-filter=.*"]
    status = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        # Approximate longest processing time first by source size to avoid a long serial tail.
        for tu in sorted(targets, key=lambda p: p.stat().st_size, reverse=True):
            # Absolute names keep external paths containing /src/../ out of the findings.
            lines = json.dumps([{"name": str(f.absolute())} for f in targets[tu]])
            future = pool.submit(subprocess.run, [*command, f"--line-filter={lines}", str(tu)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            pending[future] = tu
        for future in as_completed(pending):
            tu = pending[future]
            result = future.result()
            headers = "".join(f" + {f}" for f in targets[tu] if f != tu)
            outcome = f" (exit {result.returncode})" if result.returncode else ""
            print(f"== clang-tidy {tu}{headers}{outcome}", flush=True)
            sys.stdout.buffer.write(result.stdout)
            if result.returncode:
                status = 1
    return status


if __name__ == "__main__":
    tool, directory, count, *paths = sys.argv[1:]
    changed = list(dict.fromkeys(Path(os.path.relpath(f)) for f in paths))
    sys.exit(main(tool, Path(directory), count, changed))
