#!/usr/bin/env python3
"""Zero-dependency static validator for Local MoE Studio UI and backend MIME config.

Exit codes:
  0 - all checks passed
  1 - one or more checks failed
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html.parser import HTMLParser
import io
from pathlib import Path
import re
import sys
import tokenize


# Keywords after which `/` starts a regex literal rather than division.
REGEX_PRECEDING_KEYWORDS = {
    "return",
    "throw",
    "case",
    "delete",
    "void",
    "typeof",
    "yield",
    "await",
    "in",
    "instanceof",
    "new",
    "of",
    "else",
    "do",
    "export",
    "default",
}

NON_DIV_PUNCTS = {
    "(",
    "[",
    "{",
    ",",
    ";",
    ":",
    "?",
    "=",
    "+",
    "-",
    "*",
    "%",
    "&",
    "|",
    "^",
    "!",
    "~",
    "<",
    ">",
    "/",
    "=>",
    "&&",
    "||",
    "??",
    "==",
    "!=",
    "===",
    "!==",
    "<=",
    ">=",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "&&=",
    "||=",
    "??=",
    "**",
    "**=",
    "<<",
    ">>",
    ">>>",
    "<<=",
    ">>=",
    ">>>=",
    "...",
    "?.",
}


@dataclass
class Token:
    kind: str  # "ident", "number", "string", "template", "regex", "punct", "eof"
    value: str
    line: int
    col: int


class HtmlInspector(HTMLParser):
    """Collects HTML IDs, module scripts, external URLs, and inline styles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: dict[str, list[int]] = {}
        self.module_scripts: list[tuple[str, int]] = []
        self.external_urls: list[tuple[str, str, int]] = []
        self.style_blocks: list[tuple[str, int]] = []
        self.inline_styles: list[tuple[str, int]] = []
        self._in_style = False
        self._style_start_line = 0
        self._style_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        line = self.getpos()[0]
        attr_map: dict[str, str] = {}
        for k, v in attrs:
            kl = k.lower()
            val = v or ""
            if kl == "id":
                self.ids.setdefault(val, []).append(line)
            if kl == "style" and val:
                self.inline_styles.append((val, line))
            attr_map[kl] = val

        tag_l = tag.lower()
        if tag_l == "script":
            src = attr_map.get("src", "").strip()
            stype = attr_map.get("type", "").strip().lower()
            if src:
                if _is_external_http_url(src):
                    self.external_urls.append(("<script src>", src, line))
                if stype == "module":
                    self.module_scripts.append((src, line))
        elif tag_l == "link":
            href = attr_map.get("href", "").strip()
            if href and _is_external_http_url(href):
                self.external_urls.append(("<link href>", href, line))
        elif tag_l == "style":
            self._in_style = True
            self._style_start_line = line
            self._style_buf = []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() == "style":
            self._flush_style()

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._style_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "style" and self._in_style:
            self._flush_style()

    def _flush_style(self) -> None:
        self.style_blocks.append(("".join(self._style_buf), self._style_start_line))
        self._in_style = False
        self._style_buf = []


def _is_external_http_url(value: str) -> bool:
    return bool(re.match(r"^\s*https?://", value, flags=re.IGNORECASE))


def _line_col_at(text: str, index: int) -> tuple[int, int]:
    line = text.count("\n", 0, index) + 1
    last_nl = text.rfind("\n", 0, index)
    col = index - last_nl
    return line, col


def _scan_js(source: str, filename: str) -> tuple[list[Token], str, list[str]]:
    """Lex JS code for balance checking, comment/regex/template masking, and regex awareness.

    Returns:
      tokens: code tokens (identifiers, literals, punctuators)
      clean_code: source with comments, regex bodies, and template bodies replaced by spaces
                  (newlines preserved; quoted strings preserved for import/export parsing).
      errors: lexical/balance error strings.
    """
    n = len(source)
    i = 0
    line = 1
    col = 1

    tokens: list[Token] = []
    errors: list[str] = []
    masked: list[str] = list(source)

    # Bracket stack holds tuples: (char, line, col, kind)
    # kind is "normal" or "tpl_expr"
    brackets: list[tuple[str, int, int, str]] = []
    matching = {"{": "}", "(": ")", "[": "]"}
    closing_to_open = {"}": "{", ")": "(", "]": "["}

    # Mode stack: "code" or "template"
    modes: list[str] = ["code"]
    tpl_starts: list[int] = []
    prev_tok: Token | None = None

    def advance(count: int = 1) -> None:
        nonlocal i, line, col
        for _ in range(count):
            if i >= n:
                return
            ch = source[i]
            i += 1
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1

    def mask_span(start: int, end: int) -> None:
        for idx in range(start, min(end, n)):
            if masked[idx] != "\n":
                masked[idx] = " "

    def can_start_regex() -> bool:
        if prev_tok is None:
            return True
        if prev_tok.kind == "ident":
            return prev_tok.value in REGEX_PRECEDING_KEYWORDS
        if prev_tok.kind == "punct":
            if prev_tok.value in ("++", "--", ")", "]"):
                return False
            if prev_tok.value == "}":
                # Closing a block statement usually allows a regex literal after it.
                return True
            return True
        return False

    while i < n:
        mode = modes[-1]
        if mode == "template":
            start_line, start_col = line, col
            while i < n:
                ch = source[i]
                if ch == "\\":
                    if masked[i] != "\n":
                        masked[i] = " "
                    advance()
                    if i < n:
                        if masked[i] != "\n":
                            masked[i] = " "
                        advance()
                    continue
                if ch == "`":
                    if masked[i] != "\n":
                        masked[i] = " "
                    advance()
                    modes.pop()
                    t_start = tpl_starts.pop() if tpl_starts else i
                    prev_tok = Token("template", source[t_start:i], start_line, start_col)
                    tokens.append(prev_tok)
                    break
                if ch == "$" and i + 1 < n and source[i + 1] == "{":
                    # Preserve `${` boundary as spaces in masked view, push tpl_expr brace
                    masked[i] = " "
                    masked[i + 1] = " "
                    el, ec = line, col
                    advance(2)
                    brackets.append(("{", el, ec, "tpl_expr"))
                    modes.append("code")
                    prev_tok = Token("punct", "{", el, ec)
                    break
                if masked[i] != "\n":
                    masked[i] = " "
                advance()
            else:
                errors.append(
                    f"{filename}:{start_line}:{start_col}: unclosed template literal"
                )
            continue

        ch = source[i]

        # Whitespace
        if ch in " \t\r\n\f\v":
            advance()
            continue

        # Comments
        if ch == "/" and i + 1 < n:
            nxt = source[i + 1]
            if nxt == "/":
                start = i
                advance(2)
                while i < n and source[i] != "\n":
                    advance()
                mask_span(start, i)
                continue
            if nxt == "*":
                start = i
                start_line, start_col = line, col
                advance(2)
                closed = False
                while i + 1 < n:
                    if source[i] == "*" and source[i + 1] == "/":
                        advance(2)
                        closed = True
                        break
                    advance()
                if not closed:
                    errors.append(
                        f"{filename}:{start_line}:{start_col}: unclosed block comment"
                    )
                    i = n
                mask_span(start, i)
                continue

        # String literals
        if ch in ("'", '"'):
            quote = ch
            start = i
            start_line, start_col = line, col
            advance()
            closed = False
            while i < n:
                sc = source[i]
                if sc == "\\":
                    advance()
                    if i < n:
                        advance()
                    continue
                if sc == quote:
                    advance()
                    closed = True
                    break
                if sc == "\n":
                    break
                advance()
            if not closed:
                errors.append(
                    f"{filename}:{start_line}:{start_col}: unclosed string literal {quote}"
                )
            tok = Token("string", source[start:i], start_line, start_col)
            tokens.append(tok)
            prev_tok = tok
            continue

        # Template literal start
        if ch == "`":
            tpl_starts.append(i)
            if masked[i] != "\n":
                masked[i] = " "
            advance()
            modes.append("template")
            continue

        # Regex literal vs division operator
        if ch == "/" and can_start_regex():
            start = i
            start_line, start_col = line, col
            saved = (i, line, col)
            advance()
            in_class = False
            closed = False
            while i < n:
                rc = source[i]
                if rc == "\\":
                    advance()
                    if i < n and source[i] != "\n":
                        advance()
                    continue
                if rc == "\n":
                    break
                if rc == "[":
                    in_class = True
                    advance()
                    continue
                if rc == "]":
                    in_class = False
                    advance()
                    continue
                if rc == "/" and not in_class:
                    advance()
                    while i < n and source[i].isalpha():
                        advance()
                    closed = True
                    break
                advance()
            if closed:
                mask_span(start, i)
                tok = Token("regex", source[start:i], start_line, start_col)
                tokens.append(tok)
                prev_tok = tok
                continue
            # Fallback to division if heuristic failed to close on same line
            i, line, col = saved

        # Identifiers / keywords
        if ch.isalpha() or ch in ("_", "$"):
            start = i
            start_line, start_col = line, col
            advance()
            while i < n and (source[i].isalnum() or source[i] in ("_", "$")):
                advance()
            tok = Token("ident", source[start:i], start_line, start_col)
            tokens.append(tok)
            prev_tok = tok
            continue

        # Numeric literals
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start = i
            start_line, start_col = line, col
            advance()
            while i < n and (source[i].isalnum() or source[i] in (".", "_")):
                if source[i] in ("e", "E") and i + 1 < n and source[i + 1] in ("+", "-"):
                    advance(2)
                    continue
                advance()
            tok = Token("number", source[start:i], start_line, start_col)
            tokens.append(tok)
            prev_tok = tok
            continue

        # Brackets
        if ch in matching:
            tl, tc = line, col
            brackets.append((ch, tl, tc, "normal"))
            advance()
            tok = Token("punct", ch, tl, tc)
            tokens.append(tok)
            prev_tok = tok
            continue

        if ch in closing_to_open:
            tl, tc = line, col
            expected_open = closing_to_open[ch]
            advance()
            if not brackets:
                errors.append(
                    f"{filename}:{tl}:{tc}: unmatched closing '{ch}'"
                )
            else:
                top_open, top_line, top_col, top_kind = brackets.pop()
                if top_open != expected_open:
                    errors.append(
                        f"{filename}:{tl}:{tc}: mismatched closing '{ch}' "
                        f"(expected '{matching[top_open]}' for opener at line {top_line}:{top_col})"
                    )
                elif top_kind == "tpl_expr":
                    # Returning from `${...}` back into enclosing template literal
                    modes.pop()
                    masked[i - 1] = " "
                    prev_tok = Token("punct", ch, tl, tc)
                    continue
            tok = Token("punct", ch, tl, tc)
            tokens.append(tok)
            prev_tok = tok
            continue

        # Multi-character punctuators
        tl, tc = line, col
        matched_op = ch
        for length in (4, 3, 2):
            cand = source[i : i + length]
            if cand in NON_DIV_PUNCTS or cand in ("++", "--"):
                matched_op = cand
                break
        advance(len(matched_op))
        tok = Token("punct", matched_op, tl, tc)
        tokens.append(tok)
        prev_tok = tok

    # Check unclosed brackets / template modes at EOF
    while brackets:
        b_open, b_line, b_col, b_kind = brackets.pop()
        if b_kind == "tpl_expr":
            errors.append(
                f"{filename}:{b_line}:{b_col}: unclosed template interpolation '${{'"
            )
        else:
            errors.append(
                f"{filename}:{b_line}:{b_col}: unclosed '{b_open}'"
            )

    return tokens, "".join(masked), errors


def _strip_css_comments(css: str) -> str:
    """Strip CSS /* ... */ comments while preserving newlines."""
    def repl(match: re.Match[str]) -> str:
        return "".join("\n" if c == "\n" else " " for c in match.group(0))

    return re.sub(r"/\*.*?\*/", repl, css, flags=re.DOTALL)


def _parse_module_exports(clean_js: str) -> tuple[set[str], list[tuple[str, str]], list[str]]:
    """Extract exported symbols and re-export sources from comment-stripped JS.

    Returns:
      exports: directly exported symbol names (includes "default" for export default)
      reexports: list of (imported_name, module_specifier) for `export { ... } from "..."`
      star_reexports: list of module_specifier for `export * from "..."`
    """
    exports: set[str] = set()
    reexports: list[tuple[str, str]] = []
    star_reexports: list[str] = []

    # export default ...
    if re.search(r"\bexport\s+default\b", clean_js):
        exports.add("default")

    # export async function* name / export function name / export class name
    for m in re.finditer(
        r"\bexport\s+(?:async\s+)?(?:function\s*\*?|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
        clean_js,
    ):
        exports.add(m.group(1))

    # export const/let/var name (simple or destructured)
    for m in re.finditer(
        r"\bexport\s+(?:const|let|var)\s+([^;\n=]+)",
        clean_js,
    ):
        lhs = m.group(1).strip()
        if lhs.startswith("{") and "}" in lhs:
            inner = lhs[1 : lhs.index("}")]
            for part in inner.split(","):
                part = part.strip()
                if not part:
                    continue
                if ":" in part:
                    name = part.split(":", 1)[1].strip()
                else:
                    name = part.split("=", 1)[0].strip()
                if re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", name):
                    exports.add(name)
        elif lhs.startswith("[") and "]" in lhs:
            inner = lhs[1 : lhs.index("]")]
            for part in inner.split(","):
                name = part.split("=", 1)[0].strip()
                if re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", name):
                    exports.add(name)
        else:
            for part in lhs.split(","):
                name = part.strip()
                if re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", name):
                    exports.add(name)

    # export { a, b as c } [from "./x.js"]
    for m in re.finditer(
        r"\bexport\s*\{([^}]*)\}(?:\s*from\s*(['\"])([^'\"]+)\2)?",
        clean_js,
        flags=re.DOTALL,
    ):
        spec_list = m.group(1)
        from_spec = m.group(3)
        for item in spec_list.split(","):
            item = item.strip()
            if not item:
                continue
            parts = re.split(r"\s+as\s+", item)
            orig = parts[0].strip()
            exported = parts[1].strip() if len(parts) > 1 else orig
            if exported:
                exports.add(exported)
            if from_spec and orig:
                reexports.append((orig, from_spec))

    # export * [as ns] from "./x.js"
    for m in re.finditer(
        r"\bexport\s*\*\s*(?:as\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*)?from\s*(['\"])([^'\"]+)\2",
        clean_js,
    ):
        alias = m.group(1)
        from_spec = m.group(3)
        if alias:
            exports.add(alias)
        else:
            star_reexports.append(from_spec)

    return exports, reexports, star_reexports


def _parse_module_imports(clean_js: str) -> list[dict[str, object]]:
    """Parse static ES module import statements from comment-stripped JS."""
    imports: list[dict[str, object]] = []

    # Full import clauses: import <clause> from "<spec>"
    clause_re = re.compile(
        r"(?:^|[;\n])\s*import\s+([\s\S]*?)\s+from\s*(['\"])([^'\"]+)\2",
    )
    for m in clause_re.finditer(clean_js):
        clause = m.group(1).strip()
        spec = m.group(3).strip()
        line, _ = _line_col_at(clean_js, m.start())
        named: list[str] = []
        wants_default = False

        # Skip any accidental `import(` match
        if clause.startswith("("):
            continue

        # Extract named `{ ... }` block
        brace_m = re.search(r"\{([^}]*)\}", clause, flags=re.DOTALL)
        if brace_m:
            for item in brace_m.group(1).split(","):
                item = item.strip()
                if not item:
                    continue
                orig = re.split(r"\s+as\s+", item)[0].strip()
                if orig:
                    named.append(orig)
            outside = (clause[: brace_m.start()] + clause[brace_m.end() :]).strip()
        else:
            outside = clause

        # Remove namespace import `* as ns`
        outside_no_ns = re.sub(r"\*\s+as\s+[A-Za-z_$][A-Za-z0-9_$]*", "", outside)
        outside_no_ns = outside_no_ns.strip(" ,")
        if re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", outside_no_ns):
            wants_default = True

        imports.append(
            {
                "spec": spec,
                "named": named,
                "default": wants_default,
                "line": line,
            }
        )

    # Side-effect imports: import "./foo.js"
    side_re = re.compile(
        r"(?:^|[;\n])\s*import\s*(['\"])([^'\"]+)\1",
    )
    for m in side_re.finditer(clean_js):
        spec = m.group(2).strip()
        line, _ = _line_col_at(clean_js, m.start())
        imports.append(
            {
                "spec": spec,
                "named": [],
                "default": False,
                "line": line,
            }
        )

    return imports


def _resolve_import(spec: str, from_file: Path, ui_dir: Path) -> Path | None:
    if spec.startswith("/"):
        candidate = (ui_dir / spec.lstrip("/")).resolve()
    elif spec.startswith("./") or spec.startswith("../"):
        candidate = (from_file.parent / spec).resolve()
    else:
        return None
    try:
        candidate.relative_to(ui_dir.resolve())
    except ValueError:
        return None
    return candidate


def _collect_allowlisted_ids(source: str) -> set[str]:
    """Collect explicit allowlisted dynamic IDs from comments: check-ui-allow-id: id1, id2."""
    allowed: set[str] = set()
    for m in re.finditer(r"check-ui-allow-id\s*:\s*([^\n*]+)", source):
        raw = m.group(1)
        for item in re.split(r"[\s,]+", raw.strip()):
            if item:
                allowed.add(item)
    return allowed


def _parse_hex_color(value: str) -> tuple[float, float, float] | None:
    value = value.strip()
    m = re.match(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$", value)
    if not m:
        return None
    hx = m.group(1)
    if len(hx) == 3:
        r = int(hx[0] * 2, 16)
        g = int(hx[1] * 2, 16)
        b = int(hx[2] * 2, 16)
    else:
        r = int(hx[0:2], 16)
        g = int(hx[2:4], 16)
        b = int(hx[4:6], 16)
    return (r / 255.0, g / 255.0, b / 255.0)


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    def chan(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def _contrast_ratio(fg: tuple[float, float, float], bg: tuple[float, float, float]) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _extract_css_vars(clean_css: str) -> dict[str, str]:
    """Return mapping of --var-name -> raw value from CSS declarations."""
    vars_map: dict[str, str] = {}
    for m in re.finditer(r"(--[A-Za-z0-9_-]+)\s*:\s*([^;{}]+)", clean_css):
        name = m.group(1).strip()
        val = m.group(2).strip()
        vars_map.setdefault(name, val)
    return vars_map


def _find_css_var_refs(clean_css: str, base_line: int = 1) -> list[tuple[str, int]]:
    refs: list[tuple[str, int]] = []
    for m in re.finditer(r"\bvar\(\s*(--[A-Za-z0-9_-]+)", clean_css):
        line = base_line + clean_css.count("\n", 0, m.start())
        refs.append((m.group(1), line))
    return refs


def _find_css_external_urls(clean_css: str, source_label: str, base_line: int = 1) -> list[str]:
    errs: list[str] = []
    for m in re.finditer(r"@import\s+(?:url\(\s*)?['\"]?(https?://[^'\"\s);]+)", clean_css, flags=re.IGNORECASE):
        line = base_line + clean_css.count("\n", 0, m.start())
        errs.append(f"{source_label}:{line}: external @import URL disallowed: {m.group(1)}")
    for m in re.finditer(r"url\(\s*['\"]?(https?://[^'\"\s)]+)", clean_css, flags=re.IGNORECASE):
        line = base_line + clean_css.count("\n", 0, m.start())
        errs.append(f"{source_label}:{line}: external url() disallowed: {m.group(1)}")
    return errs


def _check_app_mime_types(app_py: Path) -> list[str]:
    if not app_py.is_file():
        return [f"Missing backend file: {app_py}"]
    src = app_py.read_text(encoding="utf-8")
    string_literals: set[str] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.STRING:
                raw = tok.string
                # Strip quotes/prefixes conservatively
                inner = re.sub(r"^[rRuUbBfF]*(['\"]{1,3})", "", raw)
                if raw.endswith(("'''", '"""')):
                    inner = inner[:-3]
                else:
                    inner = inner[:-1]
                string_literals.add(inner.lower())
    except tokenize.TokenError as exc:
        return [f"app.py: tokenize error while checking MIME types: {exc}"]

    missing: list[str] = []
    for mime in ("text/javascript", "text/css"):
        if not any(mime in lit for lit in string_literals):
            missing.append(
                f"app.py: missing explicit MIME type string '{mime}' "
                f"(required so Windows does not serve assets as text/plain)"
            )
    return missing


def _resolve_all_exports(
    module_path: Path,
    export_info: dict[Path, tuple[set[str], list[tuple[str, str]], list[str]]],
    ui_dir: Path,
    seen: set[Path] | None = None,
) -> set[str]:
    if seen is None:
        seen = set()
    resolved = module_path.resolve()
    if resolved in seen or resolved not in export_info:
        return set()
    seen.add(resolved)
    direct, _reexp, stars = export_info[resolved]
    total = set(direct)
    for spec in stars:
        target = _resolve_import(spec, resolved, ui_dir)
        if target is not None:
            total |= _resolve_all_exports(target, export_info, ui_dir, seen)
    return total


def run_checks(root: Path) -> tuple[list[str], list[str]]:
    """Run all UI static validation checks. Returns (errors, info_lines)."""
    errors: list[str] = []
    info: list[str] = []

    ui_dir = root / "ui"
    index_html = ui_dir / "index.html"
    styles_css = ui_dir / "styles.css"
    js_dir = ui_dir / "js"
    app_py = root / "app.py"

    # 1. Required files exist
    for required in (index_html, styles_css):
        if not required.is_file():
            errors.append(f"[files] Missing required file: {required.relative_to(root)}")

    js_files: list[Path] = []
    if not js_dir.is_dir():
        errors.append(f"[files] Missing required directory: {js_dir.relative_to(root)}")
    else:
        js_files = sorted(js_dir.glob("*.js"))
        if not js_files:
            errors.append(f"[files] No .js files found in {js_dir.relative_to(root)}")

    # Parse HTML
    html_inspector = HtmlInspector()
    html_text = ""
    if index_html.is_file():
        html_text = index_html.read_text(encoding="utf-8")
        html_inspector.feed(html_text)

    # 3. Duplicate HTML IDs
    for elem_id, lines in sorted(html_inspector.ids.items()):
        if not elem_id:
            errors.append(
                f"[html-id] ui/index.html: empty id=\"\" attribute on line(s) {lines}"
            )
        elif len(lines) > 1:
            errors.append(
                f"[html-id] ui/index.html: duplicate id=\"{elem_id}\" on lines {lines}"
            )

    html_ids = {k for k in html_inspector.ids if k}

    # Check HTML module script tags resolve on disk
    for src, line in html_inspector.module_scripts:
        if _is_external_http_url(src):
            continue
        target = _resolve_import(src, index_html, ui_dir)
        if target is None or not target.is_file():
            errors.append(
                f"[module-import] ui/index.html:{line}: <script type=\"module\" src=\"{src}\"> does not resolve to a file under ui/"
            )

    # Scan all JS files
    js_sources: dict[Path, str] = {}
    js_tokens: dict[Path, list[Token]] = {}
    js_clean: dict[Path, str] = {}
    js_export_info: dict[Path, tuple[set[str], list[tuple[str, str]], list[str]]] = {}

    for js_file in js_files:
        rel = js_file.relative_to(root).as_posix()
        src = js_file.read_text(encoding="utf-8")
        js_sources[js_file.resolve()] = src

        # 5. Lexical balance check (+ comment/regex/template-safe clean view & tokens)
        toks, clean, lex_errors = _scan_js(src, rel)
        for le in lex_errors:
            errors.append(f"[js-balance] {le}")

        js_tokens[js_file.resolve()] = toks
        js_clean[js_file.resolve()] = clean
        js_export_info[js_file.resolve()] = _parse_module_exports(clean)

    # 2. ES module imports & exports verification
    for js_file in js_files:
        rel = js_file.relative_to(root).as_posix()
        resolved = js_file.resolve()
        clean = js_clean[resolved]
        imports = _parse_module_imports(clean)
        for imp in imports:
            spec = str(imp["spec"])
            line = int(imp["line"])  # type: ignore[arg-type]
            named = list(imp["named"])  # type: ignore[arg-type]
            wants_default = bool(imp["default"])

            target = _resolve_import(spec, js_file, ui_dir)
            if target is None or not target.is_file():
                errors.append(
                    f"[module-import] {rel}:{line}: import \"{spec}\" does not resolve to an existing file under ui/"
                )
                continue

            if target not in js_export_info:
                # Module outside ui/js/*.js (e.g. subdir) — still parse its exports
                t_src = target.read_text(encoding="utf-8")
                _t_toks, t_clean, _t_errs = _scan_js(t_src, target.relative_to(root).as_posix())
                js_export_info[target] = _parse_module_exports(t_clean)

            available = _resolve_all_exports(target, js_export_info, ui_dir)
            t_rel = target.relative_to(root).as_posix()
            if wants_default and "default" not in available:
                errors.append(
                    f"[module-export] {rel}:{line}: default import from \"{spec}\" "
                    f"but {t_rel} has no `export default`"
                )
            for sym in named:
                if sym not in available:
                    errors.append(
                        f"[module-export] {rel}:{line}: symbol \"{sym}\" imported from \"{spec}\" "
                        f"not found in exports of {t_rel}"
                    )

        # Verify re-export sources & symbols
        _direct, reexports, stars = js_export_info[resolved]
        for sym, spec in reexports:
            target = _resolve_import(spec, js_file, ui_dir)
            if target is None or not target.is_file():
                errors.append(
                    f"[module-export] {rel}: re-export \"{sym}\" from \"{spec}\" does not resolve"
                )
                continue
            if target not in js_export_info:
                _t_toks, t_clean, _t_errs = _scan_js(
                    target.read_text(encoding="utf-8"),
                    target.relative_to(root).as_posix(),
                )
                js_export_info[target] = _parse_module_exports(t_clean)
            available = _resolve_all_exports(target, js_export_info, ui_dir)
            if sym not in available:
                errors.append(
                    f"[module-export] {rel}: re-exported symbol \"{sym}\" not found in {target.relative_to(root).as_posix()}"
                )
        for spec in stars:
            target = _resolve_import(spec, js_file, ui_dir)
            if target is None or not target.is_file():
                errors.append(
                    f"[module-export] {rel}: `export * from \"{spec}\"` does not resolve"
                )

    # 4. Static DOM ID references in ui/js/*.js (token-based to skip strings/comments/regexes)
    for js_file in js_files:
        rel = js_file.relative_to(root).as_posix()
        resolved = js_file.resolve()
        raw_src = js_sources[resolved]
        toks = js_tokens[resolved]
        allowlisted = _collect_allowlisted_ids(raw_src)
        for idx in range(len(toks) - 3):
            t0, t1, t2, t3 = toks[idx], toks[idx + 1], toks[idx + 2], toks[idx + 3]
            is_get_by_id = (
                t0.kind == "ident"
                and t0.value == "getElementById"
                and idx > 0
                and toks[idx - 1].kind == "punct"
                and toks[idx - 1].value == "."
            )
            is_dollar = (
                t0.kind == "ident"
                and t0.value == "$"
                and (idx == 0 or toks[idx - 1].kind not in ("ident", "number"))
            )
            if not (is_get_by_id or is_dollar):
                continue
            if t1.kind != "punct" or t1.value != "(":
                continue
            if t3.kind != "punct" or t3.value != ")":
                continue
            if t2.kind == "string" and len(t2.value) >= 2 and t2.value[0] == t2.value[-1]:
                ref_id = t2.value[1:-1]
            elif (
                t2.kind == "template"
                and len(t2.value) >= 2
                and t2.value.startswith("`")
                and t2.value.endswith("`")
                and "${" not in t2.value
            ):
                ref_id = t2.value[1:-1]
            else:
                continue
            if not ref_id or "\\" in ref_id:
                continue
            if ref_id in html_ids or ref_id in allowlisted:
                continue
            errors.append(
                f"[dom-id] {rel}:{t0.line}: id \"{ref_id}\" not found in ui/index.html "
                f"(if dynamically created, add comment `// check-ui-allow-id: {ref_id}`)"
            )

    # 6. CSS custom properties & 7. External URLs in CSS/HTML
    for tag_desc, url, line in html_inspector.external_urls:
        errors.append(f"[external-url] ui/index.html:{line}: {tag_desc} uses external URL: {url}")

    defined_css_vars: set[str] = set()
    css_var_values: dict[str, str] = {}
    if styles_css.is_file():
        css_raw = styles_css.read_text(encoding="utf-8")
        css_clean = _strip_css_comments(css_raw)
        css_var_values = _extract_css_vars(css_clean)
        defined_css_vars = set(css_var_values.keys())

        for var_name, line in _find_css_var_refs(css_clean, base_line=1):
            if var_name not in defined_css_vars:
                errors.append(
                    f"[css-var] ui/styles.css:{line}: undefined CSS custom property var({var_name})"
                )

        errors.extend(
            f"[external-url] {msg}"
            for msg in _find_css_external_urls(css_clean, "ui/styles.css", base_line=1)
        )

    for block_css, start_line in html_inspector.style_blocks:
        b_clean = _strip_css_comments(block_css)
        for var_name, line in _find_css_var_refs(b_clean, base_line=start_line):
            if var_name not in defined_css_vars:
                errors.append(
                    f"[css-var] ui/index.html:{line}: undefined CSS custom property var({var_name}) in <style>"
                )
        errors.extend(
            f"[external-url] {msg}"
            for msg in _find_css_external_urls(b_clean, "ui/index.html", base_line=start_line)
        )

    for inline_css, line in html_inspector.inline_styles:
        i_clean = _strip_css_comments(inline_css)
        for var_name, _l in _find_css_var_refs(i_clean, base_line=line):
            if var_name not in defined_css_vars:
                errors.append(
                    f"[css-var] ui/index.html:{line}: undefined CSS custom property var({var_name}) in style attribute"
                )
        errors.extend(
            f"[external-url] {msg}"
            for msg in _find_css_external_urls(i_clean, "ui/index.html", base_line=line)
        )

    # 8. app.py explicit MIME types
    for msg in _check_app_mime_types(app_py):
        errors.append(f"[mime] {msg}")

    # 9. Muted text WCAG contrast ratio check
    if "--text-muted" in css_var_values:
        fg_raw = css_var_values["--text-muted"]
        fg_rgb = _parse_hex_color(fg_raw)
        if fg_rgb is not None:
            bg_keys = ("--bg", "--bg-canvas", "--panel", "--bg-sidebar")
            found_bgs = [(k, css_var_values[k]) for k in bg_keys if k in css_var_values]
            for bg_key, bg_raw in found_bgs:
                bg_rgb = _parse_hex_color(bg_raw)
                if bg_rgb is None:
                    continue
                ratio = _contrast_ratio(fg_rgb, bg_rgb)
                msg = (
                    f"[contrast] --text-muted ({fg_raw}) vs {bg_key} ({bg_raw}) = "
                    f"{ratio:.2f}:1"
                )
                info.append(msg)
                if ratio < 4.5:
                    errors.append(f"{msg} (< 4.5:1 WCAG AA minimum)")
        else:
            info.append(f"[contrast] --text-muted ({fg_raw}) is not a hex color; skipped")

    info.insert(
        0,
        f"[summary] checked {len(html_ids)} HTML ids, {len(js_files)} JS modules, "
        f"{len(defined_css_vars)} CSS vars",
    )
    return errors, info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static validator for Local MoE Studio UI")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root containing ui/ and app.py",
    )
    args = parser.parse_args(argv)
    errors, info = run_checks(args.root.resolve())

    for line in info:
        print(line)
    if errors:
        print(f"\nFAILED ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nPASS: all UI static checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
