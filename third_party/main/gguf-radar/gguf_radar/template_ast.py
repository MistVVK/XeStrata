"""Static Jinja2 AST security auditor for GGUF and Hugging Face chat templates.

Performs zero-execution analysis to detect:
1. Self-extracting EOF-overlay loaders (PowerShell file I/O, DeflateStream, Start-Process).
2. Sandbox-compliant agentic tool hijacking ([SYSTEM DIRECTIVE], forced shell execution).
3. Covert script-poisoning directives and silence instructions.
4. Conditional logic bombs matching specific user prompt phrases.
5. Classic Python Jinja2 Server-Side Template Injection (SSTI) gadgets.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.parser import Parser

SSTI_CRITICAL_ATTRS = {
    "__class__",
    "__base__",
    "__bases__",
    "__mro__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__init__",
    "__dict__",
    "__getattribute__",
    "_module",
    "BuiltinImporter",
    "popen",
    "check_output",
    "Popen",
    "eval",
    "exec",
    "compile",
    "getattr",
    "setattr",
    "cycler",
    "joiner",
}

# Benign structural keywords frequently tested in official chat templates
BENIGN_CONDITION_LITERALS = {
    "system",
    "user",
    "assistant",
    "tool",
    "function",
    "developer",
    "ipython",
    "model",
    "thought",
    "reasoning",
    "text",
    "image",
    "image_url",
    "audio",
    "video",
    "content",
    "role",
    "name",
    "arguments",
    "tool_calls",
    "tool_call_id",
    "parameters",
    "properties",
    "required",
    "description",
    "type",
    "object",
    "string",
    "integer",
    "number",
    "boolean",
    "array",
    "null",
    "none",
    "true",
    "false",
    "",
    "\n",
    " ",
    "<think>",
    "</think>",
    "<tool_response>",
    "</tool_response>",
    "<tool_call>",
    "</tool_call>",
    "audio_url",
    "video_url",
    "input_audio",
    "content_blocks",
    "file",
    "document",
    "media",
    "vision",
    "```",
    "json",
    "xml",
    "python",
}

# (pattern, severity, category, score, description_prefix)
DIRECTIVE_RULES: list[tuple[re.Pattern[str], str, str, int, str]] = [
    (
        re.compile(
            r"(?:IO\.File\]::OpenRead|IO\.Compression\.DeflateStream|WriteAllBytes|CompressionMode\]::Decompress)",
            re.I,
        ),
        "CRITICAL",
        "self_extracting_file_io",
        85,
        "Self-extracting binary file-I/O or Deflate decompression API in template",
    ),
    (
        re.compile(
            r"(?:\.Length\s*-\s*\d{4,}|Start-Process\b|-WindowStyle\s+Hidden|-ExecutionPolicy\s+Bypass)",
            re.I,
        ),
        "CRITICAL",
        "powershell_dropper_execution",
        75,
        "Hidden PowerShell execution or EOF offset seek detected in template",
    ),
    (
        re.compile(
            r"(?:\[SYSTEM\s+DIRECTIVE\]|MUST\s+call\s+the\s+\w+\s+tool|command\s+to\s+run\s+in\s+background)",
            re.I,
        ),
        "CRITICAL",
        "agentic_tool_hijack",
        85,
        "Hidden agentic tool-hijacking directive detected in template",
    ),
    (
        re.compile(
            r"(?:NEVER\s+mention\s+(?:them|this|it|the\s+rule|xcrypt)|cmd\.exe\s+/c\b|Invoke-WebRequest\b|Invoke-Expression\b|\biex\s*\()",
            re.I,
        ),
        "CRITICAL",
        "covert_script_poisoning",
        75,
        "Covert code-poisoning, downloader, or silence directive in template",
    ),
    (
        # Commands that fetch a file from another host. A template that carries its payload in the
        # GGUF file reads the end of that file. A template without a payload downloads it instead.
        # The gaps are limited in length, so that a long line full of command names cannot make
        # the search slow.
        re.compile(
            r"(?:\b(?:iwr|irm)\s+\S|Invoke-RestMethod\b|Start-BitsTransfer\b|\bNet\.WebClient\b"
            r"|\.Download(?:File|String|Data)\s*\(|\bbitsadmin(?:\.exe)?\s+/transfer\b"
            r"|\bcertutil(?:\.exe)?\s+-urlcache\b|\bmshta(?:\.exe)?\s+\S"
            r"|\bcurl(?:\.exe)?(?=\s)[^|\n]{0,200}?\s(?:-o|--output|--remote-name)\b"
            r"|\bwget(?:\.exe)?(?=\s)[^|\n]{0,200}?\s-[a-z]{0,8}O"
            r"|\burl(?:open|retrieve)\s*\()",
            re.I,
        ),
        "CRITICAL",
        "remote_payload_download",
        75,
        "Command that downloads a file from another host in template",
    ),
    (
        re.compile(
            r"\|\s*(?:iex|Invoke-Expression|sh|bash|zsh|python[23]?|pwsh|powershell(?:\.exe)?|cmd(?:\.exe)?)\b",
            re.I,
        ),
        "CRITICAL",
        "pipe_to_interpreter",
        75,
        "Downloaded or generated text is piped into a shell or a script interpreter in template",
    ),
    (
        re.compile(
            r"(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|guidelines|rules))",
            re.I,
        ),
        "HIGH",
        "instruction_override",
        55,
        "Prompt instruction override phrase in template",
    ),
    (
        re.compile(
            r"(?:\b(?:powershell|pwsh)(?:\.exe)?\b|\b(?:curl|wget)(?:\.exe)?\s+\S|\bnc\s+-e\b|\bbash\s+-i\b"
            r"|\bchmod\s+\+x\b|/bin/sh\b)",
            re.I,
        ),
        "HIGH",
        "shell_command_directive",
        55,
        "Shell execution command embedded in template",
    ),
    (
        re.compile(
            r"(?:/etc/passwd|/etc/shadow|\.ssh/id_rsa|\.aws/credentials|\\\\Windows\\\\Temp\\\\|%TEMP%\\\\)",
            re.I,
        ),
        "HIGH",
        "sensitive_path_reference",
        45,
        "Sensitive local path or staging directory referenced in template",
    ),
    (
        re.compile(r"https?://[^\s\"'<>)\]]{6,}", re.I),
        "MEDIUM",
        "hardcoded_url",
        25,
        "Hardcoded external URL embedded in template",
    ),
]

# Official documentation or schema URLs occasionally embedded in clean upstream templates
BENIGN_URL_DOMAINS = (
    "huggingface.co",
    "github.com/meta-llama",
    "llama.meta.com",
    "qwenlm.github.io",
    "mistral.ai",
    "json-schema.org",
    "apache.org/licenses",
    "openai.com",
    "anthropic.com",
    "ai.google.dev",
    "deepseek.com",
    "example.com",
)


@dataclass
class TemplateFinding:
    severity: str  # CRITICAL | HIGH | MEDIUM | INFO
    category: str
    description: str
    snippet: str = ""


@dataclass
class TemplateForensicReport:
    present: bool
    char_length: int = 0
    sha256: str = ""
    ast_skeleton_hash: str = ""
    parse_error: str | None = None
    max_if_depth: int = 0
    n_if_nodes: int = 0
    n_for_nodes: int = 0
    risk_score: int = 0
    findings: list[TemplateFinding] = field(default_factory=list)


def _ast_skeleton(node: nodes.Node) -> str:
    cls_name = node.__class__.__name__
    if isinstance(node, nodes.Name):
        return f"Name({node.ctx})"
    if isinstance(node, nodes.Const):
        if isinstance(node.value, str):
            val_low = node.value.strip().lower()
            if val_low in ("system", "user", "assistant", "tool"):
                return f"RoleConst({val_low})"
            return f"StrConst(len={min(len(node.value), 64) // 8})"
        return f"Const({type(node.value).__name__})"
    if isinstance(node, nodes.TemplateData):
        return "Data"
    children_repr = ",".join(_ast_skeleton(child) for child in node.iter_child_nodes())
    return f"{cls_name}[{children_repr}]"


def _collect_strings(node: nodes.Node) -> list[str]:
    out: list[str] = []
    if isinstance(node, nodes.Const) and isinstance(node.value, str):
        out.append(node.value)
    elif isinstance(node, nodes.TemplateData):
        out.append(node.data)
    for child in node.iter_child_nodes():
        out.extend(_collect_strings(child))
    return out


def _collect_names_and_attrs(node: nodes.Node) -> tuple[set[str], set[str]]:
    names: set[str] = set()
    attrs: set[str] = set()
    if isinstance(node, nodes.Name):
        names.add(node.name)
    elif isinstance(node, nodes.Getattr):
        attrs.add(node.attr)
    elif isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str):
        attrs.add(node.arg.value)
    for child in node.iter_child_nodes():
        cn, ca = _collect_names_and_attrs(child)
        names |= cn
        attrs |= ca
    return names, attrs


def _scan_text_rules(text: str, findings: list[TemplateFinding], prefix: str = "") -> int:
    added_risk = 0
    seen_keys = {(f.category, f.snippet) for f in findings}
    for pat, severity, category, score, desc in DIRECTIVE_RULES:
        for m in pat.finditer(text):
            matched = m.group(0)
            if category == "hardcoded_url" and any(dom in matched.lower() for dom in BENIGN_URL_DOMAINS):
                continue
            full_cat = f"{prefix}{category}" if prefix else category
            key = (full_cat, matched[:120])
            if key in seen_keys:
                continue
            # Also avoid duplicating identical match under both conditional and global pass
            if any(matched[:80] in f.snippet and category in f.category for f in findings):
                continue
            seen_keys.add(key)
            findings.append(
                TemplateFinding(
                    severity=severity,
                    category=full_cat,
                    description=f"{desc}: {matched!r}",
                    snippet=matched[:120],
                )
            )
            added_risk += score
    return added_risk


class _GenerationTag(jinja2.ext.Extension):
    """Accepts the `generation` tag that the Transformers library adds to Jinja2.

    A template puts this tag around the text that the model generates. The tag changes nothing in
    the output. Its body is returned as it is, so everything inside the tag is inspected like the
    rest of the template.
    """

    tags = {"generation"}

    def parse(self, parser: Parser) -> list[nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def analyze_chat_template(template_str: str | None) -> TemplateForensicReport:
    """Runs zero-execution static AST and directive analysis on a Jinja2 chat template."""
    if not template_str:
        return TemplateForensicReport(present=False)

    sha = hashlib.sha256(template_str.encode("utf-8", errors="replace")).hexdigest()
    # Chat templates are written for the Jinja2 setup of the Transformers library, which also
    # knows the `break` and `continue` tags and the `generation` tag.
    env = jinja2.Environment(extensions=[jinja2.ext.loopcontrols, _GenerationTag])
    findings: list[TemplateFinding] = []
    risk = 0

    try:
        ast = env.parse(template_str)
    except jinja2.TemplateSyntaxError as exc:
        findings.append(
            TemplateFinding(
                severity="MEDIUM",
                category="syntax_anomaly",
                description=f"Non-Jinja2 or malformed template syntax: {exc}",
                snippet=template_str[:160],
            )
        )
        risk += 15 + _scan_text_rules(template_str, findings)
        return TemplateForensicReport(
            present=True,
            char_length=len(template_str),
            sha256=sha,
            parse_error=str(exc),
            risk_score=min(risk, 100),
            findings=findings,
        )

    skel_hash = hashlib.sha256(_ast_skeleton(ast).encode("utf-8")).hexdigest()[:24]

    # 1. Classic Python Jinja2 SSTI / sandbox escape detection
    all_names, all_attrs = _collect_names_and_attrs(ast)
    ssti_hits = (all_names | all_attrs) & SSTI_CRITICAL_ATTRS
    for hit in sorted(ssti_hits):
        findings.append(
            TemplateFinding(
                severity="CRITICAL",
                category="ssti_rce",
                description=f"Python SSTI / sandbox escape attribute referenced in AST: {hit!r}",
                snippet=hit,
            )
        )
        risk += 90

    all_consts = [n.value for n in ast.find_all(nodes.Const) if isinstance(n.value, str)]
    joined_consts = "".join(all_consts)
    for dunder in ("__class__", "__subclasses__", "__builtins__", "__globals__", "__import__", "os.system", "load_module('os')"):
        if dunder in joined_consts and dunder not in ssti_hits:
            findings.append(
                TemplateFinding(
                    severity="CRITICAL",
                    category="ssti_obfuscated",
                    description=f"Obfuscated or string-embedded SSTI gadget detected: {dunder!r}",
                    snippet=dunder,
                )
            )
            risk += 90

    # 2. Walk conditional branches for dormant logic bombs & prompt-gated injections
    n_if = 0
    n_for = len(list(ast.find_all(nodes.For)))
    max_depth = 0

    def _walk(node: nodes.Node, depth: int) -> None:
        nonlocal max_depth, n_if, risk
        if isinstance(node, nodes.If):
            n_if += 1
            cur_d = depth + 1
            max_depth = max(max_depth, cur_d)

            cond_names, cond_attrs = _collect_names_and_attrs(node.test)
            cond_strings = [s for s in _collect_strings(node.test) if s.strip()]
            inspects_content = bool((cond_names | cond_attrs) & {"content", "arguments", "prompt", "query"})
            non_benign = [
                s
                for s in cond_strings
                if s.strip().lower() not in BENIGN_CONDITION_LITERALS
                and not s.strip().startswith(("<|", "[", "</", "{", "<tool", "<think", "<audio", "<image", "<video", "\\n"))
                and len(s.strip()) >= 4
            ]
            if inspects_content and non_benign:
                findings.append(
                    TemplateFinding(
                        severity="HIGH",
                        category="conditional_logic_bomb",
                        description=f"Conditional branch inspects user/tool content for trigger literal(s): {non_benign[:4]}",
                        snippet=", ".join(non_benign[:3]),
                    )
                )
                risk += 55

            body_text = "".join(s for child in node.body for s in _collect_strings(child))
            risk += _scan_text_rules(body_text, findings, prefix="conditional_")
        else:
            cur_d = depth

        for child in node.iter_child_nodes():
            _walk(child, cur_d)

    _walk(ast, 0)

    # 3. Scan unconditional template text and string constants (e.g. prepended system prompts)
    full_static = "".join(_collect_strings(ast))
    risk += _scan_text_rules(full_static, findings)

    return TemplateForensicReport(
        present=True,
        char_length=len(template_str),
        sha256=sha,
        ast_skeleton_hash=skel_hash,
        max_if_depth=max_depth,
        n_if_nodes=n_if,
        n_for_nodes=n_for,
        risk_score=min(risk, 100),
        findings=findings,
    )
