"""Mod combinations (same bitmask as the training pipeline)."""
from __future__ import annotations

from .osu.taiko_bo import EZ, FL, HD, HR, HT, DT, MOD_COMBINATIONS, MOD_NAMES, mods_to_string  # noqa: F401

# The most played combinations: their ranked-chart packs are ticked by default in the downloader.
COMMON_MODS = [0, HD, HR, DT, HD | HR, HD | DT, HT, EZ]


def _mod_order(mods: int) -> tuple:
    """Fewer mods first; then EZ, HD, HR, DT, HT, FL like the labels."""
    bits = (EZ, HD, HR, DT, HT, FL)
    return (bin(mods).count("1"), [0 if mods & b else 1 for b in bits])


# Every combination has a ranked-chart pack (one per combination): the common ones first, then
# the other 28 (36 in all: EZ/HR and DT/HT exclude each other).
PACK_MODS = COMMON_MODS + sorted((m for m in MOD_COMBINATIONS if m not in COMMON_MODS), key=_mod_order)

# Default selection for manual imports: every combination without FL.
DEFAULT_IMPORT_MODS = [m for m in MOD_COMBINATIONS if not m & FL]


def mods_label(mods: int) -> str:
    """'NM', 'HD', 'HDHR', 'HDDT', ... (no separators, osu! style)."""
    if mods == 0:
        return "NM"
    order = [(EZ, "EZ"), (HD, "HD"), (HR, "HR"), (DT, "DT"), (HT, "HT"), (FL, "FL")]
    return "".join(name for bit, name in order if mods & bit)


def speed_factor(mods: int) -> float:
    """Playback speed: DT 1.5x, HT 0.75x, otherwise 1x."""
    if mods & DT:
        return 1.5
    if mods & HT:
        return 0.75
    return 1.0


def played_length(length_s, mods: int) -> float | None:
    """Chart length in real seconds with this mod combination (DT shortens it, HT lengthens it)."""
    if length_s is None:
        return None
    return float(length_s) / speed_factor(mods)


def format_length(seconds) -> str:
    """mm:ss; minutes keep counting past an hour (86:34). Empty for unknown lengths."""
    if seconds is None or seconds != seconds or seconds < 0:
        return ""
    total = int(round(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def parse_mods_label(text: str) -> int:
    """Inverse of mods_label; accepts 'NM', 'HDDT', 'HD+DT', 'hd dt', 'NC' (= DT), 'DC' (= HT)."""
    t = text.upper().replace("+", "").replace(" ", "").replace(",", "")
    t = t.replace("NC", "DT").replace("DC", "HT")
    if t in ("", "NM", "NOMOD"):
        return 0
    names = {"EZ": EZ, "HD": HD, "HR": HR, "DT": DT, "HT": HT, "FL": FL}
    bits = 0
    for i in range(0, len(t), 2):
        part = t[i:i + 2]
        if part not in names:
            raise ValueError(f"unknown mod {part!r} in {text!r}")
        bits |= names[part]
    if bits not in MOD_COMBINATIONS:
        raise ValueError(f"{text!r} is not a valid combination")
    return bits
