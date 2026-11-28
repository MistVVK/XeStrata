"""Makes text that comes from a model file or a repository safe to print."""

from __future__ import annotations


def escape_control(text: str, keep_newline: bool = False) -> str:
    """Makes text from a model file or a repository safe to print. Control characters, including
    ESC, DEL, a lone carriage return and the C1 range, and the characters that change the
    direction of text or end a line in Unicode, are written in a visible form. A tab is kept,
    and a newline is kept when `keep_newline` is true."""
    out: list[str] = []
    for ch in text:
        o = ord(ch)
        if ch == "\t" or (ch == "\n" and keep_newline):
            out.append(ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif o < 0x20 or 0x7F <= o <= 0x9F:
            out.append(f"\\x{o:02x}")
        elif o in (0x2028, 0x2029) or 0x200B <= o <= 0x200F or 0x202A <= o <= 0x202E or 0x2066 <= o <= 0x2069:
            out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    return "".join(out)
