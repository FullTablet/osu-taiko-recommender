"""Installed packages, versions, and downloads from GitHub.

Packages (model_format 3, 2026-11-30):
    core           charts.sqlite (the ranked charts' list and metadata, no per-note values) and
                   skill_quantiles.json. Required for everything else.
    mods_<LABEL>   one per mod combination, all 36 (mods_NM, mods_HD, ..., mods_HDHRHTFL; the
                   common ones, NM HD HR DT HDHR HDDT HT EZ, are ticked by default in the
                   downloader): variants.sqlite, that combination's per-note values for every
                   ranked chart (same chart ids as the core).
    importer       note_net.npz: the note subnet in NumPy, for importing .osu/.osz files into
                   the player's own chart database (was the "expansion pack").
A mod pack or the importer pack is used only if its model_id matches the core's (and, for mod
packs, its version too: chart ids belong to one core build).

manifest.json: {"package": kind, "version", "model_id", "pipeline_version", "model_format",
                "created", "files": {name: {"size", "sha256"}}, ["mods": int]}
model_format 3 = great/ok/miss model + this layout. Older packages (2: one "base" package +
"expansion"; 1: accuracy-only model) count as not installed; their folders can be deleted
(obsolete_packages()).

versions.json (a release asset; the app reads the one of the LATEST release via
https://github.com/<repo>/releases/latest/download/versions.json):
    {"format": 2,
     "app":      {"version", "url"},
     "packages": {kind: {"version", "model_id", "pipeline_version", "model_format", "size",
                         "sha256", "parts": [{"url", "size", "sha256"}, ...]}, ...}}
Large zips are split into parts (GitHub's per-asset limit is 2 GiB); the app
downloads the parts, joins them and checks every hash.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .mods import COMMON_MODS, PACK_MODS, mods_label

APP_NAME = "osu!taiko recommender"
CORE = "core"
IMPORTER = "importer"
MOD_PREFIX = "mods_"
OBSOLETE_KINDS = ("base", "expansion")          # folders of the previous layout (model_format <= 2)
USER_AGENT = "osu-taiko-recommender"
ATTRIBUTION = "chart data and statistics derived from osu! data (data.ppy.sh)"
TOKEN_ENV = "OTR_GITHUB_TOKEN"            # developer use: download from a private repository
TEST_RELEASE_ENV = "OTR_TEST_RELEASE"     # developer use (with the token): a release by tag, drafts included
API_BASE = os.environ.get("OTR_GITHUB_API", "https://api.github.com")


MODEL_FORMAT = 3                          # great/ok/miss model + core / mod packs / importer layout


class PackageError(Exception):
    pass


def mod_kind(mods: int) -> str:
    """Package kind of a mod combination: 72 -> 'mods_HDDT'."""
    return MOD_PREFIX + mods_label(mods)


MOD_KINDS = {mod_kind(m): m for m in PACK_MODS}          # all 36, common ones first
COMMON_KINDS = [mod_kind(m) for m in COMMON_MODS]


def kind_mods(kind: str) -> int | None:
    return MOD_KINDS.get(kind)


def all_kinds() -> list[str]:
    """Every package kind, in the order the downloader lists them."""
    return [CORE] + list(MOD_KINDS) + [IMPORTER]


def package_files(kind: str) -> list[str]:
    if kind == CORE:
        return ["charts.sqlite", "skill_quantiles.json"]
    if kind == IMPORTER:
        return ["note_net.npz"]
    if kind in MOD_KINDS:
        return ["variants.sqlite"]
    raise PackageError(f"unknown package kind {kind!r}")


def package_title(kind: str) -> str:
    if kind == CORE:
        return "core (chart list + skill table)"
    if kind == IMPORTER:
        return "importer pack (import your own .osu/.osz files)"
    return f"{mods_label(MOD_KINDS[kind])} charts"


def is_current_format(manifest: dict) -> bool:
    try:
        return int(manifest.get("model_format", 1)) == MODEL_FORMAT
    except (TypeError, ValueError):
        return False


def app_root() -> Path:
    return Path(__file__).resolve().parent.parent


def app_config() -> dict:
    try:
        return json.loads((app_root() / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"app_version": "0.0.0", "github_repo": ""}


def install_root() -> Path:
    """The installation folder (the one holding app/, runtime/ and the launcher)."""
    return app_root().parent


def data_dir() -> Path:
    """Everything the app writes lives in <installation folder>/data (nothing outside
    the installation folder). OTR_DATA_DIR overrides it (tests)."""
    env = os.environ.get("OTR_DATA_DIR")
    return Path(env) if env else install_root() / "data"


def package_dir(kind: str) -> Path:
    return data_dir() / kind


def user_dir() -> Path:
    return data_dir() / "user"


def read_manifest(kind: str) -> dict | None:
    p = package_dir(kind) / "manifest.json"
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if all((package_dir(kind) / f).exists() for f in package_files(kind)):
        return m
    return None


def obsolete_packages() -> list[tuple[Path, int]]:
    """(folder, size in bytes) of installed packages of the previous layout."""
    out = []
    for kind in OBSOLETE_KINDS:
        d = package_dir(kind)
        if d.is_dir():
            out.append((d, sum(f.stat().st_size for f in d.rglob("*") if f.is_file())))
    return out


def delete_obsolete():
    for d, _ in obsolete_packages():
        shutil.rmtree(d, ignore_errors=True)


def version_tuple(v: str) -> tuple:
    out = []
    for part in str(v).replace("-", ".").split("."):
        out.append(int(part) if part.isdigit() else 0)
    return tuple(out)


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- install
def zip_kind(zip_path) -> str:
    """The package kind a zip contains (from its manifest)."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            kind = json.loads(z.read("manifest.json")).get("package")
    except (KeyError, ValueError, zipfile.BadZipFile, OSError):
        raise PackageError(f"not an {APP_NAME} package (no readable manifest.json)") from None
    if kind in OBSOLETE_KINDS:
        raise PackageError("this package is for an older version of the app (single base / expansion pack)")
    package_files(kind)                                       # raises for unknown kinds
    return kind


def install_zip(zip_path, kind: str | None = None, expected_model_id: str | None = None, progress=None) -> dict:
    """Validate and install a package zip (kind read from its manifest when not given).
    Returns its manifest."""
    if kind is None:
        kind = zip_kind(zip_path)
    package_files(kind)
    dest = package_dir(kind)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{kind}_", dir=dest.parent))
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            if "manifest.json" not in names:
                raise PackageError(f"not an {APP_NAME} package (no manifest.json)")
            manifest = json.loads(z.read("manifest.json"))
            if manifest.get("package") != kind:
                raise PackageError(f"this is a {manifest.get('package')!r} package, not {kind!r}")
            members = ["manifest.json"] + list(manifest.get("files", {}))
            for i, name in enumerate(members):
                if name not in names or "/" in name or "\\" in name or name.startswith("."):
                    raise PackageError(f"package is missing or has an invalid file: {name}")
                z.extract(name, tmp)
                if progress:
                    progress(0.5 * (i + 1) / len(members))
        for i, (name, info) in enumerate(manifest["files"].items()):
            if sha256_file(tmp / name) != info["sha256"]:
                raise PackageError(f"{name} is damaged (checksum mismatch); download it again")
            if progress:
                progress(0.5 + 0.5 * (i + 1) / len(manifest["files"]))
        if not is_current_format(manifest):
            raise PackageError("this package is for a different version of the app's model "
                               "(update the app, or download the current package)")
        missing = [f for f in package_files(kind) if f not in manifest["files"]]
        if missing:
            raise PackageError(f"package lacks {missing}")
        if expected_model_id and manifest.get("model_id") != expected_model_id:
            raise PackageError("package model does not match the expected one")
        replace_dir(tmp, dest, kind)
        return manifest
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


IN_USE_HELP = ("a file in it is in use. close any other copy of the app and programs that may be reading "
               "that folder (an antivirus scan, a sync or backup tool), then try again")


def _retry(action, what: str, attempts: int = 8, delay: float = 0.5):
    """Windows refuses to rename a folder while a file in it is open; antivirus scanners and
    sync tools hold files briefly, so retry for a few seconds before giving up."""
    for i in range(attempts):
        try:
            return action()
        except PermissionError as e:
            if i == attempts - 1:
                raise PackageError(f"couldn't {what}: {IN_USE_HELP}. ({e})") from e
            time.sleep(delay)


def replace_dir(new: Path, dest: Path, kind: str = "package", attempts: int = 8, delay: float = 0.5):
    """Swap the freshly unpacked folder `new` into place at `dest`, keeping the old one if
    anything fails. The caller must have closed every file it had open in `dest`."""
    for stale in dest.parent.glob(dest.name + ".old*"):           # leftovers of earlier attempts
        shutil.rmtree(stale, ignore_errors=True)
    old = dest.with_name(f"{dest.name}.old-{int(time.time() * 1000)}")
    if dest.exists():
        _retry(lambda: dest.rename(old), f"replace the installed {kind} package", attempts, delay)
    try:
        _retry(lambda: new.rename(dest), f"install the new {kind} package", attempts, delay)
    except BaseException:
        if old.exists() and not dest.exists():
            old.rename(dest)                                      # put the previous version back
        raise
    shutil.rmtree(old, ignore_errors=True)


def uninstall(kind: str):
    shutil.rmtree(package_dir(kind), ignore_errors=True)


# --------------------------------------------------------------------------- remote
class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """GitHub serves release assets by redirecting to a storage host that rejects an
    Authorization header; drop it when the redirect leaves the original host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            for h in ("Authorization", "authorization"):
                new.headers.pop(h, None)
                new.unredirected_hdrs.pop(h, None)
        return new


def ssl_context() -> ssl.SSLContext:
    """Certificate checking for downloads. Python's own check on Windows only sees the root
    certificates Windows has already cached, and Windows adds roots lazily, so a site whose
    root it hasn't needed yet fails with 'unable to get issuer certificate'. truststore asks
    Windows itself to verify (it fetches missing roots, and honours company/antivirus roots);
    without it, the default store plus certifi's root list is used."""
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:                                                       # noqa: BLE001
        pass
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:                                                       # noqa: BLE001
        pass
    return ctx


_opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context()), _DropAuthOnRedirect)


def _token() -> str:
    return os.environ.get(TOKEN_ENV, "").strip()


def test_release() -> str:
    """The release tag set in OTR_TEST_RELEASE, when a token is set too (else ''): the app then
    reads that release instead of the latest one, even while it's still a draft."""
    return os.environ.get(TEST_RELEASE_ENV, "").strip() if _token() else ""


def test_release_ignored() -> bool:
    return bool(os.environ.get(TEST_RELEASE_ENV, "").strip()) and not _token()


def _open(url: str, timeout: float = 30, accept: str | None = None, auth: bool = False):
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    if auth and _token():
        headers["Authorization"] = f"Bearer {_token()}"
    return _opener.open(urllib.request.Request(url, headers=headers), timeout=timeout)


def _api_json(path: str) -> dict:
    with _open(f"{API_BASE}{path}", accept="application/vnd.github+json", auth=True) as r:
        return json.loads(r.read().decode("utf-8"))


_release_cache: dict = {}


def find_release(repo: str, tag: str) -> dict:
    """The release with this tag, drafts included (token mode). GitHub's releases/tags/<tag>
    endpoint only finds published releases; a draft is only in the release list, which shows
    drafts to accounts that can push to the repository."""
    key = (repo, tag)
    if key not in _release_cache:
        try:
            rel = _api_json(f"/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            rel = None
            for page in range(1, 11):
                listed = _api_json(f"/repos/{repo}/releases?per_page=100&page={page}")
                rel = next((r for r in listed if r.get("tag_name") == tag), None)
                if rel is not None or len(listed) < 100:
                    break
            if rel is None:
                raise PackageError(f"there's no release {tag} in {repo} (a draft release is only visible with the "
                                   "token of an account that can push to the repository)") from None
        _release_cache[key] = rel
    return _release_cache[key]


def _asset_api_url(browser_url: str) -> str:
    """https://github.com/<owner>/<repo>/releases/download/<tag>/<name> -> API asset URL
    (token mode only; works for draft releases too)."""
    parts = urllib.parse.urlsplit(browser_url).path.strip("/").split("/")
    if len(parts) < 6 or parts[2:4] != ["releases", "download"]:
        raise PackageError(f"unexpected download URL {browser_url}")
    owner, repo, tag, name = parts[0], parts[1], urllib.parse.unquote(parts[4]), urllib.parse.unquote(parts[5])
    for asset in find_release(f"{owner}/{repo}", tag).get("assets", []):
        if asset["name"] == name:
            return asset["url"]
    raise PackageError(f"{name} is not in release {tag}")


def _open_download(browser_url: str, timeout: float = 60):
    if _token():
        return _open(_asset_api_url(browser_url), timeout, accept="application/octet-stream", auth=True)
    return _open(browser_url, timeout)


def _hint(e: Exception) -> str:
    if "CERTIFICATE_VERIFY_FAILED" in str(e) or isinstance(getattr(e, "reason", None), ssl.SSLError):
        return (" (the secure connection couldn't be verified: run Install.bat again to update the app's "
                "certificate support, and check the computer's date and time)")
    return "" if _token() else " (if the repository is private, set OTR_GITHUB_TOKEN)"


def fetch_versions(repo: str | None = None) -> dict:
    repo = repo or app_config().get("github_repo", "")
    if not repo or "/" not in repo or repo.startswith("OWNER"):
        raise PackageError("no GitHub repository is configured in config.json")
    try:
        if _token():                     # private repository or a draft release (developer testing)
            _release_cache.clear()
            tag = test_release()
            rel = find_release(repo, tag) if tag else _api_json(f"/repos/{repo}/releases/latest")
            asset = next((a for a in rel.get("assets", []) if a["name"] == "versions.json"), None)
            if asset is None:
                raise PackageError(f"release {tag or rel.get('tag_name', 'latest')} has no versions.json")
            with _open(asset["url"], accept="application/octet-stream", auth=True) as r:
                return json.loads(r.read().decode("utf-8"))
        with _open(f"https://github.com/{repo}/releases/latest/download/versions.json") as r:
            return json.loads(r.read().decode("utf-8"))
    except PackageError:
        raise
    except Exception as e:                                                  # noqa: BLE001
        raise PackageError(f"couldn't check for updates: {e}{_hint(e)}") from e


def remote_packages(versions: dict) -> dict:
    """kind -> entry of the packages a versions.json offers (current layout only)."""
    pk = versions.get("packages") or {}
    return {k: e for k, e in pk.items() if k in all_kinds() and int(e.get("model_format", 0)) == MODEL_FORMAT}


def download_packages(items: list[tuple[str, dict]], progress=None, cancelled=lambda: False) -> list[dict]:
    """Download and install several packages one after another; progress(fraction, text) covers
    all of them (weighted by size). A failure stops there (packages already installed stay)."""
    total = sum(int(e.get("size") or 0) for _, e in items) or 1
    done, out = 0, []
    for i, (kind, entry) in enumerate(items):
        size = int(entry.get("size") or 0)
        title = package_title(kind)

        def sub(f, text, done=done, size=size, i=i, title=title):
            if progress:
                progress((done + f * size) / total, f"{i + 1}/{len(items)}: {title}\n{text}")

        try:
            out.append(download_package(entry, kind, progress=sub, cancelled=cancelled))
        except PackageError as e:
            raise PackageError(f"{title}: {e}") from e
        done += size
    return out


def download_package(entry: dict, kind: str, progress=None, cancelled=lambda: False) -> dict:
    """Download (all parts), verify, and install. progress(fraction, text)."""
    total = int(entry.get("size") or sum(p["size"] for p in entry["parts"]))
    work = data_dir() / "downloads"
    work.mkdir(parents=True, exist_ok=True)
    zip_path = work / f"{kind}.zip"
    try:
        try:
            _download_parts(entry, zip_path, total, progress, cancelled)
        except (urllib.error.URLError, ssl.SSLError, TimeoutError, ConnectionError) as e:
            raise PackageError(f"download failed: {getattr(e, 'reason', e)}{_hint(e)}") from e
        if progress:
            progress(0.9, "installing")
        return install_zip(zip_path, kind, entry.get("model_id"),
                           progress=(lambda f: progress(0.9 + 0.1 * f, "installing")) if progress else None)
    finally:
        try:
            zip_path.unlink()
        except OSError:
            pass


def _download_parts(entry: dict, zip_path: Path, total: int, progress, cancelled):
    done = 0
    h = hashlib.sha256()
    with open(zip_path, "wb") as out:
        for pi, part in enumerate(entry["parts"]):
            ph = hashlib.sha256()
            with _open_download(part["url"]) as r:
                while True:
                    if cancelled():
                        raise PackageError("download cancelled")
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    ph.update(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(0.9 * done / max(total, 1),
                                 f"downloading part {pi + 1}/{len(entry['parts'])}: "
                                 f"{done / 2**20:,.0f} / {total / 2**20:,.0f} MB")
            if part.get("sha256") and ph.hexdigest() != part["sha256"]:
                raise PackageError(f"part {pi + 1} is damaged; try again")
    if entry.get("sha256") and h.hexdigest() != entry["sha256"]:
        raise PackageError("download is damaged (checksum mismatch); try again")


def open_url(url: str):
    """Open a web page in the default browser."""
    import webbrowser

    webbrowser.open(url)


def python_info() -> str:
    return sys.version.split()[0]
