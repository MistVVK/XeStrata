"""GGUF Radar checks LLM model files for hidden malware and poisoned chat templates without running them."""

from .cdr import CDRSanitizationResult, sanitize_gguf_file
from .hf_scanner import RemoteTargetResult, parse_hf_target, scan_hf_target, scan_targets
from .parser import GGUFForensicReport, parse_gguf_file, parse_gguf_partial_bytes
from .template_ast import TemplateFinding, TemplateForensicReport, analyze_chat_template

__version__ = "0.1.3"

__all__ = [
    "__version__",
    "CDRSanitizationResult",
    "GGUFForensicReport",
    "RemoteTargetResult",
    "TemplateFinding",
    "TemplateForensicReport",
    "analyze_chat_template",
    "parse_gguf_file",
    "parse_gguf_partial_bytes",
    "parse_hf_target",
    "sanitize_gguf_file",
    "scan_hf_target",
    "scan_targets",
]
