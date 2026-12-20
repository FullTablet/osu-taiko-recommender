# Releasing osu!taiko recommender (step by step)

The repository holds the source code (this folder). Users download the app and the
data packages from **GitHub releases**, never from the source tree.

## One-time setup

1. Install **git** (https://git-scm.com/download/win) and **GitHub CLI** (https://cli.github.com/).
2. Log in once (opens the browser):
   ```
   gh auth login
   ```
   Choose GitHub.com → HTTPS → "Login with a web browser".
3. Turn this folder into a git repository. **This must be done once, before the first release**;
   otherwise `git add -A` fails with "fatal: not a git repository". The easiest way:
   ```
   cd /d "<your copy of taiko_app>"
   python builder\git_setup.py --apply
   ```
   It runs `git init -b main`, sets your commit identity to your GitHub name and GitHub's private
   no-reply address (read from your `gh` login, so your real e-mail never appears in a commit) and
   adds the `origin` remote. It doesn't commit or push. Run `python builder\git_setup.py` (without
   `--apply`) at any time to see what is set up and which commands are still needed.

   The same by hand:
   ```
   git init -b main
   git config user.name "FullTablet"
   git config user.email "<id>+FullTablet@users.noreply.github.com"
   git remote add origin https://github.com/FullTablet/osu-taiko-recommender.git
   ```
   (the address with your numeric id is at GitHub → Settings → Emails). On that page, also tick
   "Keep my email addresses private" and "Block command line pushes that expose my email".

4. First commit and push:
   ```
   git add -A
   git status
   git commit -m "first version"
   git push -u origin main
   ```
   `git status` must not list `builder/local_paths.json`, `dist/` or `data/` (`.gitignore` keeps
   them out). Check the identity afterwards with `git log -1 --format="%an <%ae>"`.
   If the push is rejected ("fetch first") because the repository on GitHub already has commits
   (a README or license created on the website, for example), merge them in and push again:
   ```
   git pull origin main --allow-unrelated-histories --no-edit -X ours
   git push -u origin main
   ```
   Files that exist only on GitHub are kept; where both sides have the same file, yours wins.

   `.gitattributes` fixes the line endings (LF for everything, CRLF for `.bat`/`.ps1`), so git
   shows no "LF will be replaced by CRLF" warnings. Those warnings were harmless anyway.

## If a commit contains something it shouldn't

`git_setup.py --apply` installs two git hooks that refuse, on `git commit` and on `git push`:
build output (`dist/`, `data/`, `runtime/`), compiled files, `builder/local_paths.json`,
data/package files (`.zip`, `.pt`, `.npz`, `.sqlite`, ...), any file over 20 MB, and text with your
private paths, names or e-mail addresses. They work even if `.gitignore` is missing, and the
push hook checks every commit being pushed, so a file committed and deleted later is still caught.

If a bad commit exists locally but was never pushed, undo it while keeping your files:
```
git reset origin/main
```
(or `git reset HEAD~1` to undo just the last commit), then `git add -A` and commit again.
To also free the disk space the big files took inside `.git`:
```
git reflog expire --expire=now --all
git gc --prune=now
```
Never use `git rm -r .` to "start fresh": it deletes the files from the folder, not only from git.

## Your paths stay private

`code_dir` in that file is the folder that contains `difficulty_nn` and `taiko_pipeline`, which the
builders import. `taiko_app` doesn't have to be in the same place: if you move it, nothing else
changes. If git then reports "dubious ownership" for the new folder, run
`python builder\git_setup.py --apply` once in the new location.

Your input paths live in `builder\local_paths.json`, which git ignores; the repository only has
`builder\local_paths.example.json` with placeholders. Before printing the publish commands,
`make_release.py` runs `privacy_check.py` over everything that would be published: the
repository source and every release file, including the chart database, weights and app zip.
It looks for:
- every path and string in `local_paths.json` (add more under `private_strings`);
- your Windows user name and home folder;
- in text files, any absolute path or e-mail address.

If it finds anything, it stops and lists it. You can also run it on its own:
`python builder\privacy_check.py`. Run it before every `git push` too.

The ~10 GB of chart packs are scanned in parallel (one worker process per CPU core, at most 8;
`--workers N` to change it), at roughly 140 MB/s per core, so the first scan takes about a
minute or less (mostly the time to read the files) instead of the hour it used to. Files it found clean are remembered in
`dist\.privacy_cache.json` (file sizes, dates and a hash of the rules, no private strings): a
later run skips any package file that hasn't changed since, and scans everything again when you
change your private strings. `--no_cache` forces a full scan.

## Every release

All builder steps run with the same `python` you use for `train.py` (it needs PyTorch).
`train.py` can keep running: the script builds from a verified copy of `checkpoint_last.pt`.

1. Build everything:
   ```
   cd /d "<your copy of taiko_app>\builder"
   python release_all.py --app_version 0.1.0 --data_version 2026.11.1
   ```
   It runs, in order, and stops at the first problem:

   | step | what it does |
   |---|---|
   | check | input files exist, the dataset is the new one, `plays_db` and `congregal_db` are the files the dataset was built from, the plays database has star ratings, PyTorch/CUDA, free disk space |
   | snapshot | copies `checkpoint_last.pt` to `dist\work\` and checks the copy loads and matches the dataset |
   | base | builds `dist\base\core` (chart list + skill quantiles) and one mod pack per combination, all 36, `dist\base\mods_NM` … `mods_HDHRHTFL` (about 10 GB); read `dist\base\build_report.txt` |
   | importer | builds `dist\importer` and checks the NumPy note subnet against PyTorch |
   | release | zips everything into `dist\release`, writes `versions.json` and `release_notes.md`, runs the privacy check, and prints the `gh` commands |

   The two database checks also run before the base step when you leave the check step out
   (`--allow_other_inputs` / `--no_star_ratings` override them, e.g. after moving the files).
   To redo only some steps: `--steps base,release`. For a quick trial with a partially trained
   net: `--limit 200 --tag v0.0.1-test` (only 200 charts in the packs).

   **If the build stops** (Ctrl+C, crash, power cut, reboot): run the same command again. The
   base step continues where it was left off (it commits every 200 charts in
   `dist\base\_work`, so at most a few minutes are redone), and the snapshot step keeps the
   checkpoint copy the unfinished build started from, even if `train.py` has saved a newer
   checkpoint since. To throw away the unfinished build and start over from the current
   checkpoint, add `--fresh`. A different checkpoint, `--data_version` or `--bits` is refused
   while an unfinished build exists; add `--fresh` in that case.

   **Chart lengths** (first to last note) are read from the `.osu` files in `osu_dir`
   (`builder\local_paths.json`, the folder with the `<beatmap_id>.osu` files). The check step stops
   if that folder doesn't exist, and the base step checks a sample of 200 charts before it starts
   and stops if fewer than 90% of their files are there and readable. (`--no_lengths` builds
   without lengths.) To add or fix the lengths of a finished build without recomputing the mod
   packs (minutes instead of hours; the chart ids stay the same, so the mod packs stay valid):
   ```
   python release_all.py --app_version 0.3.0 --data_version 2026.11.30 --steps base,release --redo_core
   ```
   Only the core zip, `versions.json`, `release_notes.md` and the app zip change; the mod pack zips
   come out byte for byte the same. If those were already uploaded to a (draft) release, upload
   just the changed ones: `gh release upload <tag> --clobber taiko_core_<version>.zip versions.json
   osu-taiko-recommender-<app_version>.zip`.
   The same applies after a change to the neo ★ scale (e.g. its basis changed from 98% expected
   accuracy to 98% of the notes hit on 2026-12-10): a finished core with a scale file of the older
   kind is remade automatically by the same `--steps base,release` command, no `--redo_core` needed.
   A test install that already has the older core shows percentiles and offers the core again.

2. Run the commands printed at the end. They are:
   1. `git add -A`, `git commit`, `git push` (the source code of this version). If the one-time
      git setup isn't done yet, the printout lists its commands first (the `check` step also
      warns about it at the start);
   2. one `gh release create <tag> ... --latest` uploading every file in `dist\release`;
   3. `gh release view <tag>` to check.

   If an upload is interrupted, `gh release upload <tag> --clobber <files>` adds the missing files.

3. The app finds releases through "latest", so the newest release must be marked latest (the
   printed command does that).

To test a release with the app before anyone else can see it, add `--draft` (next section).

**Versions:** app `0.1.0`, `0.1.1`, … (tag `v0.1.0`). Core, mod and importer packages `2026.11.1`
(data month + build number). If you publish only a new app version, keep the old packages
without re-uploading them:
```
python release_all.py --app_version 0.1.1 --data_version 2026.11.1 --steps release --previous "<old versions.json>"
```
after deleting `dist\base` and `dist\importer` (or the packages in them are uploaded again).

## The great/ok/miss model (first release with it)

From app 0.3.0 the app uses the great/ok/miss model; packages of the old accuracy-only model
don't work with it, and old apps can't use the new packages. So that release must contain all
three parts, built from a converted checkpoint:

1. Add the judgment targets to the dataset and convert the checkpoint (see
   `taiko_pipeline\HOW_TO_TRAIN.md`, "Switching to the great/ok/miss model"), then train it a while.
2. Point `checkpoint` in `builder\local_paths.json` at the converted (and trained) checkpoint.
   The builders refuse an old-head checkpoint with a message.
3. Build everything (no `--previous`: `make_release.py` refuses to reuse old-model packages):
   ```
   python release_all.py --app_version 0.3.0 --data_version 2026.12.1
   ```

Users then get, after updating the app: the old packages show as not installed (download the new
ones), imported charts need "recompute for the installed model", and plays they entered before
show "no miss count" until they edit them.

## Testing a release before it's public (draft releases)

A **draft** release is invisible to everyone except accounts that can push to the repository,
and it never counts as "latest", so users' apps keep getting the current release. The app can
download from a draft with your token, which is the same developer mode used while the
repository was private, plus the variable `OTR_TEST_RELEASE` naming the draft's tag.

1. Build with `--draft`:
   ```
   python release_all.py --app_version 0.3.0 --data_version 2026.12.1 --draft
   ```
   The printed commands then do the steps below in this order (the files and the build are the
   same as for a normal release; only the commands differ).
2. Create the draft and upload the files:
   ```
   cd /d "<taiko_app>\dist\release"
   gh release create v0.3.0 --repo <owner/repo> --title "osu!taiko recommender 0.3.0" --notes-file release_notes.md --draft <files...>
   gh release view v0.3.0 --repo <owner/repo>
   ```
   (`view` must say draft. An interrupted upload continues with `gh release upload v0.3.0 --clobber <files>`.)
3. Test the app against the draft. Unzip the new app zip (from `dist\release`) into a test folder, run `Install.bat`
   there, then start it with a launcher like this `test_draft.bat` in the same folder:
   ```
   @echo off
   cd /d "%~dp0"
   for /f %%t in ('gh auth token') do set OTR_GITHUB_TOKEN=%%t
   set OTR_TEST_RELEASE=v0.3.0
   "osu!taiko recommender.bat"
   ```
   "downloads & updates" then says "developer mode … from test release v0.3.0", and "check for
   updates" lists the draft's packages. Without `OTR_TEST_RELEASE`, the token alone reads the
   latest published release as before.
   To fix something: delete the draft (`gh release delete v0.3.0 --repo <owner/repo> --yes`),
   build again and repeat step 2, or replace single files with `gh release upload --clobber`.
4. When it works, commit and push the source code (the printed git commands). Do this before
   step 5: publishing creates the tag `v0.3.0` on the main branch as it is at that moment.
5. Make it public and the latest release:
   ```
   gh release edit v0.3.0 --repo <owner/repo> --draft=false --latest
   ```
   Then check it as a user would: a new command prompt without `OTR_GITHUB_TOKEN` or
   `OTR_TEST_RELEASE`, start the app normally, "check for updates".

The download links in `versions.json` already point to the release's tag, so they work
anonymously once the draft is published. Nothing has to be rebuilt.

**While the repository itself is private,** anonymous downloads fail, so use the token for every
test (without `OTR_TEST_RELEASE` it reads the latest release):
```
cd /d "<installation folder>"
for /f %t in ('gh auth token') do set OTR_GITHUB_TOKEN=%t
"osu!taiko recommender.bat"
```
(in a `.bat` file write `%%t` instead of `%t`). Users of the public repository never need either
variable.

To try the app without the installer, from this folder: `python app\main.py` (with numpy and
PySide6 installed in that Python). It keeps its data in `taiko_app\data` (ignored by git).
