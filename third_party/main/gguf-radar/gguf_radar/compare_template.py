"""Compares the chat template of a GGUF file with the template of the model it was converted from.

A converter copies the chat template unchanged, so any difference deserves a look. The check does
not depend on attack patterns. It never runs a template.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import shlex
import time
import urllib.error
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hf_scanner import (
    HF_API_BASE,
    ParsedHFTarget,
    _http_get_json,
    list_repo_files,
    parse_hf_target,
    read_remote_gguf_metadata,
    read_repo_file,
)
from .parser import parse_gguf_file
from .safe_text import escape_control  # noqa: F401  (re-exported)
from .template_ast import analyze_chat_template

DEFAULT_NAME = "default"
GGUF_TEMPLATE_KEY = "tokenizer.chat_template"
BASE_TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json", "tokenizer_config.json")
MAX_TEMPLATE_FILE_BYTES = 4 * 1024 * 1024
MAX_HISTORY_COMMITS = 30
RETRY_ATTEMPTS = 3
RETRY_PAUSE = 2.0  # seconds, multiplied by the number of the failed attempt


class CompareError(Exception):
    """The comparison could not be made."""


def _no_history(repo_id: str, revision: str) -> list[dict[str, str]]:
    return []


@dataclass
class HubClient:
    """The reads that a comparison makes on Hugging Face. Tests replace them.

    `list_commits` returns the commits of a repository up to a revision, newest first, each as a
    mapping with `id` and `date`."""

    list_files: Callable[[str, str], list[str]]
    read_text: Callable[[str, str, str], str | None]
    read_gguf_metadata: Callable[[str, str, str], dict[str, Any]]
    list_commits: Callable[[str, str], list[dict[str, str]]] = _no_history


def _retrying(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Repeats a request that failed because of the network or a server error, with a short pause."""

    def wrapped(*args: Any) -> Any:
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            try:
                return fn(*args)
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    raise
                if attempt == RETRY_ATTEMPTS:
                    raise
            except OSError:
                if attempt == RETRY_ATTEMPTS:
                    raise
            time.sleep(RETRY_PAUSE * attempt)

    return wrapped


def make_hub_client(token: str | None = None, timeout: int = 30) -> HubClient:
    def read_text(repo_id: str, filename: str, revision: str) -> str | None:
        try:
            raw = read_repo_file(repo_id, filename, revision, token, timeout, MAX_TEMPLATE_FILE_BYTES)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        return raw.decode("utf-8", errors="replace")

    def list_commits(repo_id: str, revision: str) -> list[dict[str, str]]:
        url = f"{HF_API_BASE}/{repo_id}/commits/{urllib.parse.quote(revision, safe='')}"
        return [{"id": c["id"], "date": c.get("date", "")} for c in _http_get_json(url, token=token, timeout=timeout)]

    return HubClient(
        list_files=_retrying(lambda repo, rev: list_repo_files(repo, rev, token, timeout)),
        read_text=_retrying(read_text),
        read_gguf_metadata=_retrying(lambda repo, fn, rev: read_remote_gguf_metadata(repo, fn, rev, token, timeout)),
        list_commits=_retrying(list_commits),
    )


@dataclass
class BaseChoice:
    """The original model, and how it was chosen."""

    repo_id: str | None = None
    revision: str = "main"
    local_path: str | None = None
    origin: str = "option"  # the base always comes from --base
    reason: str = ""


@dataclass
class TemplateComparison:
    name: str
    status: str  # IDENTICAL | DIFFERENT | ONLY_IN_TARGET | ONLY_IN_BASE
    exact: bool = False  # the text is the same before normalizing
    base_sha256: str = ""
    target_sha256: str = ""
    diff: list[str] = field(default_factory=list)
    base_findings: list[dict[str, str]] = field(default_factory=list)
    target_findings: list[dict[str, str]] = field(default_factory=list)
    findings_only_in_target: list[dict[str, str]] = field(default_factory=list)


@dataclass
class GroupResult:
    """Files that carry the same templates and are compared with the same base."""

    files: list[str]
    result: str = "IDENTICAL"  # IDENTICAL | OLDER | DIFFERENT | ERROR
    older_commit: dict[str, str] | None = None  # the earlier base revision whose template equals the target
    base: BaseChoice | None = None
    base_template_source: str = ""
    comparisons: list[TemplateComparison] = field(default_factory=list)
    error: str | None = None
    error_has_lines: bool = False  # the error is text written by the tool, with its own line breaks


@dataclass
class CompareResult:
    target: str
    result: str = "IDENTICAL"
    groups: list[GroupResult] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)  # files that were not read
    later_shards: list[str] = field(default_factory=list)  # files of a split model that hold no template
    note: str | None = None
    error: str | None = None


def normalize_template(text: str) -> str:
    """The only differences that are treated as equal: the line ending style, and one newline
    at the end of the text. Everything else counts."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text[:-1] if text.endswith("\n") else text


def templates_from_gguf_metadata(kv: dict[str, Any]) -> dict[str, str]:
    """The chat templates in GGUF metadata. The key `tokenizer.chat_template` holds the
    default template and `tokenizer.chat_template.<name>` holds a named one."""
    out: dict[str, str] = {}
    for key, value in kv.items():
        if not isinstance(value, str):
            continue
        if key == GGUF_TEMPLATE_KEY:
            out[DEFAULT_NAME] = value
        elif key.startswith(GGUF_TEMPLATE_KEY + "."):
            out[key[len(GGUF_TEMPLATE_KEY) + 1:]] = value
    return {k: v for k, v in out.items() if v.strip()}


def templates_from_config_text(name: str, text: str) -> dict[str, str]:
    """The chat templates in `chat_template.jinja`, `chat_template.json` or
    `tokenizer_config.json`. A list of named templates becomes a mapping."""
    if name.endswith(".jinja"):
        return {DEFAULT_NAME: text} if text.strip() else {}
    cfg = json.loads(text)
    tmpl = cfg.get("chat_template") if isinstance(cfg, dict) else None
    if isinstance(tmpl, str):
        return {DEFAULT_NAME: tmpl} if tmpl.strip() else {}
    if isinstance(tmpl, dict):
        tmpl = [{"name": k, "template": v} for k, v in tmpl.items()]
    out: dict[str, str] = {}
    if isinstance(tmpl, list):
        for item in tmpl:
            if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("template"), str):
                if item["template"].strip():
                    out[item["name"]] = item["template"]
    return out


def read_target_metadata_local(path: Path) -> dict[str, Any]:
    rep = parse_gguf_file(path, inspect_slack=False, inspect_dead_blocks=False)
    return rep.get_kv_dict_last_wins()


def _hf_repo_from_value(value: Any) -> ParsedHFTarget | None:
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    if "://" in v:
        parsed = urllib.parse.urlparse(v)
        if (parsed.hostname or "").lower() not in ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"):
            return None
    try:
        parsed_target = parse_hf_target(v)
    except ValueError:
        return None
    return parsed_target if parsed_target and not parsed_target.filename else None


SOURCE_KEYS = ("general.source.huggingface.repository", "general.source.url", "general.source.repo_url")
PARENT_KEY = "general.base_model.0.repo_url"
_SAFE_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def metadata_references(kv: dict[str, Any]) -> list[dict[str, str]]:
    """What the metadata of a file says about the model it comes from. Each entry has the key,
    what the key means, the text of the value and, when the value names a Hugging Face
    repository, its id. The file wrote all of this itself, so none of it is used as a base."""
    out: list[dict[str, str]] = []
    for key in (*SOURCE_KEYS, PARENT_KEY):
        value = kv.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        target = _hf_repo_from_value(value)
        repo = target.repo_id if target and _SAFE_REPO_ID.match(target.repo_id) else ""
        meaning = (
            "the parent of the model, which is often not the model that was converted"
            if key == PARENT_KEY
            else "the repository the file says it was converted from"
        )
        out.append({"key": key, "meaning": meaning, "value": value.strip()[:200], "repo_id": repo})
    return out


def no_base_message(target: str, references: list[dict[str, str]]) -> str:
    """The text for a file when `--base` was not given."""
    if not references:
        return (
            "No --base was given, and the metadata of the file names no repository. "
            "Name the original model with --base, as a Hugging Face repository or a local template file."
        )
    lines = ["No --base was given. The metadata of the file says:"]
    for ref in references:
        # The key and the value come from the file. Newlines are escaped as well, so that only
        # the line breaks written here remain.
        lines.append(f"  {escape_control(ref['key'])} = {escape_control(ref['value'])} ({ref['meaning']})")
    lines.append(
        "This comes from the file itself and proves nothing. A modified file can name any repository, "
        "including one that its author controls and that holds the same template. Compare against a "
        "repository that you trust."
    )
    repos = list(dict.fromkeys(r["repo_id"] for r in references if r["repo_id"]))
    if repos:
        lines.append("If you trust one of these repositories, run:")
        for repo in repos:
            lines.append(f"  gguf-radar compare-template {shlex.quote(target)} --base {shlex.quote(repo)}")
    return "\n".join(lines)


def _diff_lines(text: str) -> list[str]:
    """The lines of a template for a diff. A line ending of `\\r\\n` counts as `\\n` and one final
    newline is dropped, as in `normalize_template`. A lone carriage return stays in the text."""
    text = text.replace("\r\n", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def parse_base_option(value: str) -> BaseChoice:
    """Reads the `--base` option: a local file with the template text, or a Hugging Face repository."""
    p = Path(value)
    if p.is_file():
        return BaseChoice(local_path=str(p), origin="option", reason="The base was given with --base as a local file.")
    try:
        target = parse_hf_target(value)
    except ValueError as exc:
        raise CompareError(str(exc)) from exc
    if target is None or target.filename:
        raise CompareError(
            f"--base must be a local file or a Hugging Face repository, not a file in a repository: {value}"
        )
    return BaseChoice(
        repo_id=target.repo_id,
        revision=target.revision,
        origin="option",
        reason="The base was given with --base.",
    )


def load_base_templates(base: BaseChoice, hub: HubClient) -> tuple[dict[str, str], str]:
    """Reads the templates of the base the way the Transformers library does: `chat_template.jinja`
    first, then `chat_template.json`, then the `chat_template` key of `tokenizer_config.json`.
    Returns the templates and the name of the file that held them."""
    if base.local_path:
        try:
            # `Path.read_text` has no `newline` argument before Python 3.13.
            with open(base.local_path, encoding="utf-8", newline="") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError) as exc:
            raise CompareError(f"Cannot read the base file {base.local_path}: {exc}") from exc
        if not text.strip():
            raise CompareError(f"The base file {base.local_path} is empty.")
        return {DEFAULT_NAME: text}, base.local_path
    assert base.repo_id is not None
    for filename in BASE_TEMPLATE_FILES:
        try:
            text = hub.read_text(base.repo_id, filename, base.revision)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise CompareError(
                    f"HTTP {exc.code}: the base repository {base.repo_id} is gated or private "
                    "(supply --token or HF_TOKEN)."
                ) from exc
            raise CompareError(f"HTTP {exc.code} while reading {filename} of {base.repo_id}: {exc.reason}") from exc
        except OSError as exc:
            raise CompareError(f"Cannot read {filename} of {base.repo_id}: {exc}") from exc
        if text is None:
            continue
        try:
            templates = templates_from_config_text(filename, text)
        except ValueError as exc:
            raise CompareError(f"{filename} of {base.repo_id} is not valid JSON: {exc}") from exc
        if templates:
            return templates, f"{base.repo_id}/{filename}"
    raise CompareError(
        f"The base repository {base.repo_id} holds no chat template in "
        f"{', '.join(BASE_TEMPLATE_FILES)}. Name another one with --base."
    )


def _finding_dicts(template: str) -> list[dict[str, str]]:
    rep = analyze_chat_template(template)
    return [
        {"severity": f.severity, "category": f.category, "description": f.description, "snippet": f.snippet}
        for f in rep.findings
    ]


def _finding_key(f: dict[str, str]) -> tuple[str, str, str]:
    return f["severity"], f["category"], f["description"]


def compare_templates(base: dict[str, str], target: dict[str, str]) -> list[TemplateComparison]:
    """Compares two sets of named templates. A template is equal when the text is the same after
    `normalize_template`."""
    out: list[TemplateComparison] = []
    names = [n for n in (*base, *target) if n in base or n in target]
    for name in dict.fromkeys(names):
        b, t = base.get(name), target.get(name)
        cmp = TemplateComparison(
            name=name,
            status="IDENTICAL",
            base_sha256=hashlib.sha256(b.encode("utf-8", errors="replace")).hexdigest() if b is not None else "",
            target_sha256=hashlib.sha256(t.encode("utf-8", errors="replace")).hexdigest() if t is not None else "",
        )
        if b is not None and t is not None and normalize_template(b) == normalize_template(t):
            cmp.exact = b == t
            out.append(cmp)
            continue
        cmp.status = "ONLY_IN_TARGET" if b is None else "ONLY_IN_BASE" if t is None else "DIFFERENT"
        cmp.diff = list(
            difflib.unified_diff(
                _diff_lines(b) if b is not None else [],
                _diff_lines(t) if t is not None else [],
                fromfile=f"base:{name}",
                tofile=f"target:{name}",
                lineterm="",
            )
        )
        cmp.base_findings = _finding_dicts(b) if b else []
        cmp.target_findings = _finding_dicts(t) if t else []
        base_keys = {_finding_key(f) for f in cmp.base_findings}
        cmp.findings_only_in_target = [f for f in cmp.target_findings if _finding_key(f) not in base_keys]
        out.append(cmp)
    return out


def _same_templates(base: dict[str, str], target: dict[str, str]) -> bool:
    return base.keys() == target.keys() and all(
        normalize_template(base[n]) == normalize_template(target[n]) for n in base
    )


def _find_older_revision(
    base: BaseChoice, target: dict[str, str], hub: HubClient
) -> dict[str, str] | None:
    """Looks for an earlier revision of the base repository whose templates equal the target's.
    It examines at most `MAX_HISTORY_COMMITS` commits before the requested revision, newest first,
    and skips a commit whose template files cannot be read."""
    assert base.repo_id is not None
    try:
        commits = hub.list_commits(base.repo_id, base.revision)
    except Exception:
        return None
    for commit in commits[1:MAX_HISTORY_COMMITS + 1]:  # the first commit is the requested revision
        try:
            templates, _ = load_base_templates(
                BaseChoice(repo_id=base.repo_id, revision=commit["id"]), hub
            )
        except (CompareError, ValueError):
            continue
        if _same_templates(templates, target):
            return {"id": commit["id"], "date": commit.get("date", "")}
    return None


def _target_files(
    target: str, hub: HubClient, max_files: int
) -> tuple[list[tuple[str, Callable[[], dict[str, Any]]]], list[str]]:
    """The GGUF files to compare: a name and a reader of the metadata for each, and the names of
    the files that were left out because of `max_files`."""
    try:
        parsed = parse_hf_target(target)
    except ValueError as exc:
        raise CompareError(str(exc)) from exc
    if parsed is None:
        p = Path(target)
        if not p.is_file():
            raise CompareError(f"Not a local file and not a Hugging Face address: {target}")
        return [(str(p), lambda: read_target_metadata_local(p))], []

    def reader(repo: str, filename: str, rev: str) -> Callable[[], dict[str, Any]]:
        return lambda: hub.read_gguf_metadata(repo, filename, rev)

    if parsed.filename:
        if not parsed.filename.lower().endswith(".gguf"):
            raise CompareError(f"The target must be a GGUF file or a repository with GGUF files: {parsed.filename}")
        names = [parsed.filename]
    else:
        try:
            files = hub.list_files(parsed.repo_id, parsed.revision)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise CompareError(
                    f"HTTP {exc.code}: {parsed.repo_id} is gated or private (supply --token or HF_TOKEN)."
                ) from exc
            raise CompareError(f"Hugging Face API error HTTP {exc.code}: {exc.reason}") from exc
        except OSError as exc:
            raise CompareError(f"Failed to query Hugging Face API: {exc}") from exc
        # Every GGUF file is read. A file name says nothing about what a file holds.
        names = [f for f in files if f.lower().endswith(".gguf")]
        if not names:
            raise CompareError(f"No .gguf files found in {parsed.repo_id}.")
    kept, skipped = names[:max_files], names[max_files:]
    if parsed.filename:
        skipped = []
    return [(f"{parsed.repo_id}/{n}", reader(parsed.repo_id, n, parsed.revision)) for n in kept], [
        f"{parsed.repo_id}/{n}" for n in skipped
    ]


def compare_target(
    target: str,
    base_option: str | None,
    hub: HubClient,
    max_files: int = 20,
) -> CompareResult:
    """Compares the chat templates of a GGUF file, or of the GGUF files of a repository, with
    the original model. Files with the same templates and the same base are compared once."""
    res = CompareResult(target=target)
    try:
        explicit = parse_base_option(base_option) if base_option else None
        files, res.skipped_files = _target_files(target, hub, max_files)
    except CompareError as exc:
        res.result, res.error = "ERROR", str(exc)
        return res

    # Group by the templates and the base, so that each distinct pair is compared once.
    groups: dict[tuple, GroupResult] = {}
    pending: dict[tuple, dict[str, str]] = {}
    failed: dict[str, GroupResult] = {}

    def fail(name: str, message: str, has_lines: bool = False) -> None:
        if message not in failed:
            failed[message] = GroupResult(files=[], result="ERROR", error=message, error_has_lines=has_lines)
        failed[message].files.append(name)

    shard_claims: list[tuple[str, Any, Any]] = []
    first_shard_counts: set[int] = set()

    for name, read_meta in files:
        try:
            kv = read_meta()
        except urllib.error.HTTPError as exc:
            hint = " (supply --token or HF_TOKEN)" if exc.code in (401, 403) else ""
            fail(name, f"HTTP {exc.code}: {exc.reason}{hint}")
            continue
        except Exception as exc:
            fail(name, f"Cannot read the metadata: {exc}")
            continue
        templates = templates_from_gguf_metadata(kv)
        split_no, split_count = kv.get("split.no"), kv.get("split.count")
        if not templates and isinstance(split_no, int) and split_no > 0:
            shard_claims.append((name, split_no, split_count))  # checked after the other files were read
            continue
        if templates and split_no == 0 and isinstance(split_count, int):
            first_shard_counts.add(split_count)
        base = explicit
        if base is None:
            fail(name, no_base_message(target, metadata_references(kv)), has_lines=True)
            continue
        key = (base.repo_id, base.revision, base.local_path,
               tuple(sorted((n, hashlib.sha256(t.encode("utf-8", errors="replace")).hexdigest())
                            for n, t in templates.items())))
        if key not in groups:
            groups[key] = GroupResult(files=[], base=base)
            pending[key] = templates
        groups[key].files.append(name)

    # A file that claims to be a later part of a split model is skipped only when the first part
    # of the same set was read and compared, and the claim fits the size of the set.
    for name, no, count in shard_claims:
        if isinstance(count, int) and 0 < no < count and count in first_shard_counts:
            res.later_shards.append(name)
        else:
            fail(name, (
                "The file claims to be a later part of a split model and holds no chat template, but no "
                "first part with a matching split.count was read and compared. It was not skipped."
            ))

    base_cache: dict[tuple, tuple[dict[str, str], str] | CompareError] = {}
    for key, group in groups.items():
        assert group.base is not None
        bkey = key[:3]
        if bkey not in base_cache:
            try:
                base_cache[bkey] = load_base_templates(group.base, hub)
            except CompareError as exc:
                base_cache[bkey] = exc
        loaded = base_cache[bkey]
        if isinstance(loaded, CompareError):
            group.result, group.error = "ERROR", str(loaded)
        else:
            base_templates, group.base_template_source = loaded
            group.comparisons = compare_templates(base_templates, pending[key])
            differs = any(c.status != "IDENTICAL" for c in group.comparisons)
            group.result = "DIFFERENT" if differs else "IDENTICAL"
            if differs and group.base.repo_id:
                group.older_commit = _find_older_revision(group.base, pending[key], hub)
                if group.older_commit:
                    group.result = "OLDER"
        res.groups.append(group)
    res.groups.extend(failed.values())

    results = {g.result for g in res.groups}
    if res.skipped_files and not results & {"DIFFERENT", "ERROR"}:
        results.add("ERROR")
        res.note = (
            f"{len(res.skipped_files)} GGUF file(s) were not read, so the result is not complete. "
            "Raise --max-files, or name one file."
        )
    compared = [g for g in res.groups if g.comparisons]
    for outcome in ("DIFFERENT", "ERROR", "OLDER"):
        if outcome in results:
            res.result = outcome
            break
    else:
        # IDENTICAL needs at least one compared template, and every compared template identical.
        if compared and all(c.status == "IDENTICAL" for g in compared for c in g.comparisons):
            res.result = "IDENTICAL"
        else:
            res.result = "ERROR"
            res.error = "No chat template was found to compare."
    return res
