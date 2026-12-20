r"""Check that nothing private ends up in the published source code or in a release.

    python privacy_check.py                 # repository source + dist\release (+ the packages in dist\base and dist\importer)

What counts as private:
  * every path and string in builder\local_paths.json ("paths" values and "private_strings"),
    plus your Windows user name and home folder;
  * in text files (source, docs, json, release notes): any absolute Windows path (like
    X:\<folder>), any home-folder path (like /home/<name>), and any e-mail address.

Binary files (chart database, weights) are searched for the private strings only (UTF-8,
UTF-16 and UTF-32 encodings; strings shorter than 7 characters are skipped there, because
random compressed bytes could match them by chance).

Speed (2026-12-01; a release's ~10 GB of packages took about an hour before, at ~4 MB/s):
  * no case-insensitive regex on raw bytes (the slow part): each chunk is ASCII-lowercased once
    (bytes.lower) and searched with a plain alternation of the lowercased needles; a private
    string that contains another one (every path contains your user or folder name) is left
    out, since finding the shorter one is enough. About 35x faster on one core.
  * the package files are scanned in parallel worker processes (--workers, default: CPU count,
    at most 8), largest first;
  * a cache (dist\.privacy_cache.json, never published) remembers files that were clean with
    the same rules (same private strings): a file whose size and modification time haven't
    changed isn't read again, so after e.g. --redo_core only the core pack is scanned.

make_release.py runs this automatically and refuses to print the publish commands if
anything is found.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
LOCAL_CONFIG = HERE / "local_paths.json"
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".bat", ".ps1", ".cfg", ".toml", ".ini", ".yml", ".yaml",
                 ".gitignore", ".csv", ".html"}
ALWAYS_SKIP_DIRS = {".git", "__pycache__", "dist", "data", "runtime"}
MIN_BINARY_LEN = 7
BINARY_ENCODINGS = ("utf-8", "utf-16-le", "utf-32-le")
CHUNK = 32 << 20                          # per read; a worker holds about 3 chunks in memory
PARALLEL_MIN_BYTES = 256 << 20           # below this, scanning in one process is quicker
CACHE_NAME = ".privacy_cache.json"
RULES_VERSION = 2                         # part of the cache key: bump when the binary rules change
_GENERIC_TEXT = [
    ("absolute Windows path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\(?=[^\s\"'`<>|*?]{2})")),
    ("home-folder path", re.compile(r"(?<![A-Za-z0-9])/(?:home|Users)/[A-Za-z0-9_.-]+")),
    ("e-mail address", re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
]


def load_local_config() -> dict:
    try:
        return json.loads(LOCAL_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def private_strings(cfg: dict | None = None) -> list[str]:
    cfg = load_local_config() if cfg is None else cfg
    out = set()
    for v in (cfg.get("paths") or {}).values():
        if isinstance(v, str) and len(v) >= 4:
            out.add(v.rstrip("\\/"))
    for v in cfg.get("private_strings") or []:
        if isinstance(v, str) and len(v) >= 4:
            out.add(v)
    for env in ("USERNAME", "USERPROFILE"):
        v = os.environ.get(env, "")
        if len(v) >= 4 and v.lower() not in ("root", "user", "admin", "administrator"):
            out.add(v)
    variants = set()
    for s in out:
        variants |= {s, s.replace("\\", "/"), s.replace("/", "\\")}
    return sorted(variants, key=len, reverse=True)


def binary_needles(strings: list[str]) -> list[bytes]:
    """The byte patterns searched for in binary data, ASCII-lowercased (matched against
    ASCII-lowercased data, which is the same as a case-insensitive search of the ASCII letters).
    A string that contains a shorter eligible one is left out: wherever it occurs, the shorter
    one does too."""
    def fold(x: str) -> str:                                  # ASCII-only lowercase, like bytes.lower
        return x.encode("utf-8").lower().decode("utf-8")

    eligible = sorted({fold(x) for x in strings if len(x) >= MIN_BINARY_LEN}, key=len)
    minimal: list[str] = []
    for x in eligible:
        if not any(t in x for t in minimal):
            minimal.append(x)
    # a fixed order (longest first, then bytewise): the cache key hashes this list, and a set's order changes
    # from one Python process to the next
    return sorted({x.encode(enc).lower() for x in minimal for enc in BINARY_ENCODINGS}, key=lambda b: (-len(b), b))


def scan_stream(fh, needles: list[bytes], chunk: int = CHUNK) -> int | None:
    """Byte offset of the first needle found in the stream (None: clean). The chunk is
    ASCII-lowercased once and searched with one case-SENSITIVE alternation of the (lowercased)
    needles: measured 0.35 s per 64 MB for 18 needles, against 0.5 s for 18 separate finds and
    16 s for the old case-insensitive regex on the raw bytes."""
    if not needles:
        return None
    rx = re.compile(b"|".join(re.escape(nd) for nd in needles))
    overlap = max(len(nd) for nd in needles) - 1
    tail, offset = b"", 0                     # offset: position in the file of the start of `block`
    while True:
        block = fh.read(chunk)
        if not block:
            return None
        data = (tail + block).lower()
        m = rx.search(data)
        if m:
            return offset - len(tail) + m.start()
        tail = data[-overlap:] if overlap > 0 else b""
        offset += len(block)


def _scan_file_job(args) -> tuple[str, int | None]:
    path, needles = args
    with open(path, "rb") as fh:
        return path, scan_stream(fh, needles)


class Checker:
    def __init__(self, strings: list[str]):
        self.strings = strings
        self.findings: list[str] = []
        self._text_re = re.compile("|".join(re.escape(s) for s in strings), re.IGNORECASE) if strings else None
        self.needles = binary_needles(strings)

    def text(self, name: str, text: str):
        if self._text_re:
            for m in self._text_re.finditer(text):
                self._report(name, text, m, "private string")
        for label, rx in _GENERIC_TEXT:
            for m in rx.finditer(text):
                self._report(name, text, m, label)

    def _report(self, name, text, m, label):
        line = text.count("\n", 0, m.start()) + 1
        self.findings.append(f"{name}:{line}: {label}: {m.group(0)!r}")

    def binary_stream(self, name: str, fh, chunk: int = CHUNK):
        self._binary_result(name, scan_stream(fh, self.needles, chunk))

    def _binary_result(self, name: str, pos: int | None):
        if pos is not None:
            self.findings.append(f"{name}: private string in binary data near byte {pos:,}")

    def binary_files(self, files: list[tuple[str, Path]], workers: int | None = None, cache: "ScanCache | None" = None):
        """Scan binary files, in parallel worker processes when there's enough data; files the
        cache knows as clean (same size, modification time and rules) are skipped."""
        todo = []
        for name, p in files:
            if cache is not None and cache.clean(p):
                continue
            todo.append((name, Path(p)))
        if not todo or not self.needles:
            return
        todo.sort(key=lambda t: t[1].stat().st_size, reverse=True)       # largest first: better balance
        total = sum(p.stat().st_size for _, p in todo)
        workers = min(len(todo), workers or min(os.cpu_count() or 1, 8))
        names = {str(p): name for name, p in todo}
        jobs = [(str(p), self.needles) for _, p in todo]
        if workers > 1 and total >= PARALLEL_MIN_BYTES:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_scan_file_job, jobs))
        else:
            results = [_scan_file_job(j) for j in jobs]
        for path, pos in results:
            self._binary_result(names[path], pos)
            if pos is None and cache is not None:
                cache.mark_clean(Path(path))

    def path(self, p: Path, display: str | None = None):
        display = display or str(p.name)
        if is_text_name(p.name):
            self.text(display, p.read_text(encoding="utf-8", errors="replace"))
        else:
            with open(p, "rb") as fh:
                self.binary_stream(display, fh)

    def zip(self, p: Path):
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                name = f"{p.name} / {info.filename}"
                self.text(name + " (entry name)", info.filename)
                if is_text_name(info.filename):
                    self.text(name, z.read(info).decode("utf-8", errors="replace"))
                else:
                    with z.open(info) as fh:
                        self.binary_stream(name, fh)


class ScanCache:
    """Files found clean before, keyed by full path, with size, modification time and a hash of
    the rules (the needles): change any of them and the file is scanned again. Kept in dist
    (never published); holds no private strings, only file paths and hashes."""

    def __init__(self, path: Path, needles: list[bytes]):
        self.path = Path(path)
        self.rules = hashlib.sha256(repr((RULES_VERSION, MIN_BINARY_LEN, needles)).encode()).hexdigest()[:16]
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = data["files"] if data.get("rules") == self.rules else {}
        except (OSError, ValueError, KeyError, TypeError):
            self.entries = {}

    @staticmethod
    def _stamp(p: Path) -> list[int]:
        st = p.stat()
        return [st.st_size, st.st_mtime_ns]

    def clean(self, p: Path) -> bool:
        try:
            return self.entries.get(str(Path(p).resolve())) == self._stamp(Path(p))
        except OSError:
            return False

    def mark_clean(self, p: Path):
        self.entries[str(Path(p).resolve())] = self._stamp(Path(p))

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"rules": self.rules, "files": self.entries}), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass


def is_text_name(name: str) -> bool:
    n = name.lower()
    return any(n.endswith(s) for s in TEXT_SUFFIXES) or "." not in n.rsplit("/", 1)[-1]


def repository_files(root: Path = REPO_ROOT) -> list[Path]:
    """Files git would publish (tracked + untracked-not-ignored); without git, a walk that
    skips the usual ignored folders and the private local config."""
    if (root / ".git").exists():
        try:
            out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=root,
                                 capture_output=True, text=True, check=True).stdout
            return [root / line for line in out.splitlines() if line and (root / line).is_file()]
        except (OSError, subprocess.CalledProcessError):
            pass
    files = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if not p.is_file() or ALWAYS_SKIP_DIRS & set(rel.parts) or rel.parts[0].startswith("dist"):
            continue
        if p == LOCAL_CONFIG or p.suffix == ".zip" or re.search(r"\.zip\.\d{3}$", p.name) or p.suffix == ".pyc":
            continue
        files.append(p)
    return files


def check(release_dir: Path | None = None, package_dirs=(), source_root: Path | None = REPO_ROOT,
          strings: list[str] | None = None, workers: int | None = None, cache_path: Path | None = None,
          verbose: bool = False) -> list[str]:
    t0 = time.time()
    c = Checker(private_strings() if strings is None else strings)
    cache = ScanCache(cache_path, c.needles) if cache_path is not None else None
    if source_root is not None:
        for p in repository_files(source_root):
            c.path(p, f"source/{p.relative_to(source_root).as_posix()}")
    if release_dir is not None and Path(release_dir).exists():
        for p in sorted(Path(release_dir).iterdir()):
            if p.suffix == ".zip" and not p.name.startswith("taiko_"):
                c.zip(p)                                   # the app zip (packages are checked unzipped below)
            elif p.suffix in (".json", ".md"):
                c.path(p, f"release/{p.name}")
    binaries = []
    for d in package_dirs:
        d = Path(d)
        if (d / "manifest.json").exists():
            c.path(d / "manifest.json", f"{d.name}/manifest.json")
            for name in json.loads((d / "manifest.json").read_text(encoding="utf-8"))["files"]:
                if is_text_name(name):
                    c.path(d / name, f"{d.name}/{name}")
                else:
                    binaries.append((f"{d.name}/{name}", d / name))
    n_cached = sum(1 for _, p in binaries if cache is not None and cache.clean(p))
    c.binary_files(binaries, workers, cache)
    if cache is not None:
        cache.save()
    if verbose:
        size = sum(p.stat().st_size for _, p in binaries)
        print(f"privacy check: {len(binaries)} package files ({size / 2**30:,.1f} GB; {n_cached} unchanged since "
              f"they were last found clean, skipped) in {time.time() - t0:.0f} s")
    return c.findings


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, help="parallel worker processes for the package files "
                                                 "(default: CPU count, at most 8)")
    ap.add_argument("--no_cache", action="store_true", help="scan every file again, even unchanged clean ones")
    args = ap.parse_args(argv)
    dist = REPO_ROOT / "dist"
    pkg = [d for d in (dist / "base").glob("*") if d.is_dir() and d.name != "_work"] if (dist / "base").is_dir() else []
    findings = check(dist / "release", pkg + [dist / "importer"], workers=args.workers,
                     cache_path=None if args.no_cache else dist / CACHE_NAME, verbose=True)
    if findings:
        print("PRIVATE INFORMATION FOUND:\n  " + "\n  ".join(findings))
        sys.exit(1)
    print("privacy check passed: no private paths, names or e-mail addresses in the source or the release files")


if __name__ == "__main__":
    main()
