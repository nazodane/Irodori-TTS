#!/usr/bin/env python3
"""Manage ``irodori`` entries in Speech Dispatcher's user ``speechd.conf``.

Pure stdlib so ``install.sh`` and the GTK reader app can share the same logic without
pulling in PyTorch or GTK dependencies.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import tempfile
from pathlib import Path

MODULE_NAME = "irodori"
SYSTEM_SPEECHD_CONF = Path("/etc/speech-dispatcher/speechd.conf")

_ADD_MODULE_RE = re.compile(r"^\s*AddModule\b", re.IGNORECASE)
_DEFAULT_MODULE_RE = re.compile(r"^\s*DefaultModule\b", re.IGNORECASE)
_LANG_DEFAULT_RE = re.compile(r"^\s*LanguageDefaultModule\b", re.IGNORECASE)


def default_speechd_conf_path(xdg_config_home: Path | None = None) -> Path:
    """Return the user's ``speechd.conf`` path."""
    if xdg_config_home is not None:
        return xdg_config_home / "speech-dispatcher" / "speechd.conf"
    value = os.environ.get("XDG_CONFIG_HOME")
    base = Path(value).expanduser() if value else Path.home() / ".config"
    return base / "speech-dispatcher" / "speechd.conf"


def _quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _parse_directive(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return []
    try:
        return shlex.split(stripped, comments=True, posix=True)
    except ValueError:
        return stripped.split()


def format_add_module_line(module_bin: str, module_conf: str) -> str:
    return f'AddModule "{MODULE_NAME}" {_quote(module_bin)} {_quote(module_conf)}'


def _is_irodori_add_module(line: str) -> bool:
    if not _ADD_MODULE_RE.match(line):
        return False
    tokens = _parse_directive(line)
    return len(tokens) >= 2 and tokens[0].lower() == "addmodule" and tokens[1] == MODULE_NAME


def _default_module_target(line: str) -> str | None:
    if not _DEFAULT_MODULE_RE.match(line):
        return None
    tokens = _parse_directive(line)
    if len(tokens) >= 2 and tokens[0].lower() == "defaultmodule":
        return tokens[1]
    return None


def _is_irodori_lang_default(line: str) -> bool:
    if not _LANG_DEFAULT_RE.match(line):
        return False
    tokens = _parse_directive(line)
    return (
        len(tokens) >= 3
        and tokens[0].lower() == "languagedefaultmodule"
        and tokens[2] == MODULE_NAME
    )


def has_exact_add_module(text: str, module_bin: str, module_conf: str) -> bool:
    """Return True iff active ``AddModule`` entries resolve ``irodori`` to the given paths."""
    found: list[tuple[str, str]] = []
    for line in text.splitlines():
        if not _ADD_MODULE_RE.match(line):
            continue
        tokens = _parse_directive(line)
        if len(tokens) >= 4 and tokens[0].lower() == "addmodule" and tokens[1] == MODULE_NAME:
            found.append((tokens[2], tokens[3]))
    return found == [(module_bin, module_conf)]


def ensure_add_module(text: str, module_bin: str, module_conf: str) -> str:
    """Insert or update ``AddModule "irodori" ...`` without touching other lines."""
    target_line = format_add_module_line(module_bin, module_conf)
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    replaced = False
    for line in lines:
        if _is_irodori_add_module(line):
            if not replaced:
                ending = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
                out.append(target_line + ending)
                replaced = True
            continue
        out.append(line)
    if not replaced:
        if out and not out[-1].endswith(("\n", "\r")):
            out[-1] = out[-1] + "\n"
        out.append(target_line + "\n")
    return "".join(out)


def remove_module_entries(text: str) -> str:
    """Remove active ``AddModule``, ``DefaultModule``, and ``LanguageDefaultModule`` lines for ``irodori``."""
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        if _is_irodori_add_module(line):
            continue
        if _default_module_target(line) == MODULE_NAME:
            continue
        if _is_irodori_lang_default(line):
            continue
        out.append(line)
    return "".join(out)


def is_default_module(text: str) -> bool:
    """Return True iff the effective (last active) ``DefaultModule`` is ``irodori``."""
    effective: str | None = None
    for line in text.splitlines():
        target = _default_module_target(line)
        if target is not None:
            effective = target
    return effective == MODULE_NAME


def _is_commented_irodori_default(line: str) -> bool:
    stripped = line.lstrip()
    if not stripped.startswith("#"):
        return False
    uncommented = stripped.lstrip("#").lstrip()
    return _default_module_target(uncommented) == MODULE_NAME


def _line_ending(line: str) -> str:
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith("\n"):
        return "\n"
    return ""


def set_default_module(text: str, enabled: bool) -> str:
    """Switch ``irodori`` between default module (enabled=True) and optional module (False)."""
    lines = text.splitlines(keepends=True)
    if enabled:
        out: list[str] = []
        replaced = False
        has_active_default = any(_default_module_target(line) is not None for line in lines)
        for line in lines:
            if has_active_default:
                if _default_module_target(line) is not None:
                    if not replaced:
                        out.append(f"DefaultModule {MODULE_NAME}{_line_ending(line)}")
                        replaced = True
                    continue
                out.append(line)
                continue
            if _is_commented_irodori_default(line):
                if not replaced:
                    out.append(f"DefaultModule {MODULE_NAME}{_line_ending(line)}")
                    replaced = True
                    continue
            out.append(line)
        if not replaced:
            if out and not out[-1].endswith(("\n", "\r")):
                out[-1] = out[-1] + "\n"
            out.append(f"DefaultModule {MODULE_NAME}\n")
        return "".join(out)

    return "".join(
        f"# {line.lstrip()}" if _default_module_target(line) == MODULE_NAME else line
        for line in lines
    )


def write_text_atomic(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` via a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def ensure_speechd_conf_exists(path: Path, *, system_conf: Path = SYSTEM_SPEECHD_CONF) -> bool:
    """Ensure ``path`` exists, copying ``system_conf`` when available. Returns True if created."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if system_conf.is_file():
        shutil.copy2(system_conf, path)
    else:
        path.write_text("", encoding="utf-8")
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Update irodori entries in speechd.conf.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ensure_p = sub.add_parser("ensure-module", help="Add or update AddModule for irodori.")
    ensure_p.add_argument("--config", type=Path, required=True)
    ensure_p.add_argument("--module-bin", required=True)
    ensure_p.add_argument("--module-conf", required=True)
    ensure_p.add_argument("--system-conf", type=Path, default=SYSTEM_SPEECHD_CONF)

    remove_p = sub.add_parser("remove-module", help="Remove irodori entries from speechd.conf.")
    remove_p.add_argument("--config", type=Path, required=True)

    default_p = sub.add_parser("set-default", help="Toggle DefaultModule irodori.")
    default_p.add_argument("--config", type=Path, required=True)
    default_p.add_argument("--enabled", choices=("true", "false"), required=True)

    status_p = sub.add_parser("status", help="Print whether irodori is the default module.")
    status_p.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path: Path = args.config.expanduser()

    if args.cmd == "ensure-module":
        created = ensure_speechd_conf_exists(cfg_path, system_conf=args.system_conf)
        original = cfg_path.read_text(encoding="utf-8")
        updated = ensure_add_module(original, args.module_bin, args.module_conf)
        if updated != original:
            write_text_atomic(cfg_path, updated)
            verb = "Created and updated" if created else "Updated"
            print(f"{verb} AddModule in {cfg_path}")
        else:
            print(f"AddModule already up to date in {cfg_path}")
        return 0

    if args.cmd == "remove-module":
        if not cfg_path.is_file():
            print(f"Not present: {cfg_path}")
            return 0
        original = cfg_path.read_text(encoding="utf-8")
        updated = remove_module_entries(original)
        if updated != original:
            write_text_atomic(cfg_path, updated)
            print(f"Removed irodori entries from {cfg_path}")
        else:
            print(f"No irodori entries in {cfg_path}")
        return 0

    if args.cmd == "set-default":
        ensure_speechd_conf_exists(cfg_path)
        original = cfg_path.read_text(encoding="utf-8")
        enabled = args.enabled == "true"
        updated = set_default_module(original, enabled)
        if updated != original:
            write_text_atomic(cfg_path, updated)
        state = "default" if enabled else "optional"
        print(f"Set irodori as {state} module in {cfg_path}")
        return 0

    if args.cmd == "status":
        text = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""
        print("default" if is_default_module(text) else "optional")
        return 0

    raise ValueError(f"Unknown command: {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
