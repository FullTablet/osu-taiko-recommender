# osu!taiko recommender

Estimates your osu!taiko skill in five dimensions (α, β, γ, δ, ε) from the accuracy and misses
of your plays, and recommends charts that expose your weaknesses at the accuracy you're aiming for.
The difficulty model is a neural network trained on the plays of the top 10,000 taiko players.

The five skill dimensions aren't defined by hand: they come out of the training, which looks for
whatever set of skills best predicts the accuracy players actually get. So they don't necessarily
match the categories a person would come up with. From my own testing, this is how I'd describe
them (better descriptions from more skilled players are welcome):

- **α (alpha):** pattern complexity and density.
- **β (beta):** raw speed and stamina.
- **γ (gamma):** finger control at high speeds.
- **δ (delta):** reading, especially slider velocity and rhythm changes.
- **ε (epsilon):** rhythm complexity, keeping accuracy at lower speeds and high OD (overall difficulty).

_chart data and statistics derived from osu! data (data.ppy.sh)_

## Install (Windows 10 or later)

1. Download `osu-taiko-recommender-<version>.zip` from the latest release and unzip it anywhere.
2. Run `Install.bat` in the unzipped folder. It downloads a private copy of Python and the
   libraries the app needs into that folder (nothing is installed or written anywhere else).
3. Start `osu!taiko recommender.bat`. On first start the app downloads the chart database
   (tab "downloads & updates") and asks for your pp rank.

To update, unzip the new version over the old folder and run `Install.bat` again; your data
(the `data` folder) is kept. To uninstall, delete the folder.

---

# For developers

```
taiko_app/
  builder/   scripts run on the training machine (need PyTorch) to make the downloads
             release_all.py runs them all step by step; see RELEASING.md
  app/       the end-user application (its own Python, NumPy + PySide6)
  dist/      builder output (not in the repository)
  tests/     test_all.py: maths, storage, importer, builders end to end, GUI (offscreen)
```

The builders and tests also use the `difficulty_nn` and `taiko_pipeline` folders (the model and
the data pipeline). They're found through `code_dir` in `builder/local_paths.json` (private), or
the environment variable `OTR_CODE_DIR`; without either, next to this folder. So `taiko_app` can
live in a different place from them.

## What the user downloads

| Package | Contents | Needed for |
|---|---|---|
| App (`osu-taiko-recommender-<ver>.zip`) | `Install.bat` + `app/` | everything |
| Core (`taiko_core_<ver>.zip`) | `charts.sqlite`: every ranked + approved native taiko chart (metadata, and osu!'s star ratings per mod combination where the dump has them); `skill_quantiles.json`: 1,000 keypoints per skill dimension; `star_scale.json`: the neo ★ scale (below; optional) | everything below |
| Mod packs (`taiko_mods_<LABEL>_<ver>.zip`, one for each of the 36 mod combinations: NM, HD, HR, DT, HDHR, HDDT, HT, EZ, then FL, EZHD, … HDHRHTFL) | `variants.sqlite`: the 4 per-note values of the great/ok/miss model (slope_a, slope_b, bias_a, bias_b; 12 numbers per note) of every ranked chart with that mod combination, 8-bit quantized; roughly 250 MB each | recommendations and plays with that combination |
| Importer pack (`taiko_importer_<ver>.zip`) | `note_net.npz`: the note subnet (no skill subnet) + feature normalization | importing `.osu`/`.osz` files into your own chart database |

The downloads tab ticks the core and the 8 common mod packs (NM, HD, HR, DT, HDHR, HDDT, HT, EZ,
marked "common") on a fresh install; "all (36)", "common (8)" and "none" retick the mod packs in
one click. The importer pack is off by default. Unticking an installed pack removes it when the
changes are applied.

Every package and chart database carries a **model id** (a hash of the note-subnet weights, the feature normalization and the feature pipeline version). The app only combines files with the same id:
- A mod pack or importer pack from another model is set aside (shown as "other model" in the downloads tab). A mod pack must also have the core's version, since chart ids belong to one core build.
- Imported charts from another model are set aside until they're recomputed, which works from each chart's stored `.osu` with the matching importer pack.

Packages carry `model_format` 3 (the great/ok/miss model in this core + mod packs layout).
Packages of older app versions (format 2: one "base" package + "expansion"; format 1: the
accuracy-only model) count as not installed and are refused; the downloads tab offers to delete
their folders. An imported-charts database of an old format is kept and upgraded when its charts
are recomputed ("my charts" → "recompute for the installed model").

## Building a release (your machine)

See **RELEASING.md**. In short:
```
cd builder
python release_all.py --app_version 0.1.0 --data_version 2026.11.1
```
`release_all.py` reads your input paths from `builder/local_paths.json` (private, ignored by git;
start from `local_paths.example.json`) and runs, step by step: input checks, a verified
snapshot of the checkpoint, `build_base_package.py`, `build_importer_pack.py` and
`make_release.py`. The last one runs `privacy_check.py` over the source and every release file,
then prints the `gh` commands to publish the release.
Before the first release, set up the repository once with `python builder\git_setup.py --apply`
(git init, GitHub no-reply identity, remote); RELEASING.md has the details.

**`build_base_package.py`:** writes `dist\base\core` and the 36 mod packs `dist\base\mods_NM` … `mods_HDHRHTFL` (about 10 GB in all; the GPU part takes about 4.5 times as long as with the old 8 combinations).
- **Resumable:** the work happens in `dist\base\_work`, committed every 200 charts. If the build stops (Ctrl+C, crash, power cut), run the same command again (or `release_all.py` again): it checks that the checkpoint (model id), `--version`, `--bits` and `--limit` are the same, skips the charts already done (chart ids are fixed by the sorted beatmap IDs) and the finished packages, whose combinations aren't computed again. `--restart` discards an unfinished build; `--overwrite` replaces finished packages of another build. `_work` is deleted at the end.
- **Disk:** each mod pack's work file is deleted as soon as its package is written, so the peak stays near one copy of the packs.
- **Lengths:** first to last note, from each chart's `.osu` file in `--osu_dir`. A sample of 200 charts is checked before the build starts, and it stops if the folder is missing or fewer than 90% of the files are there and readable (`--no_lengths` builds without). The report counts the charts without a length and why. `--redo_core` remakes only the core (e.g. to add the lengths later); finished mod packs are kept.
- **GPU:** `--mods_per_pass` combinations of a chart per pass (default 12); lower it if the GPU runs out of memory.
- **Charts:** a chart needs congregal values for the 8 common combinations; one missing a rarer combination is left out of that pack only (the report counts them).
- **Eligible:** every beatmap with `eligible = 1` in `taiko_plays.sqlite` (playmode 1, approved 1/2) that has congregal values. Per-note values are computed on the GPU with the checkpoint's note subnet. The checkpoint must have the great/ok/miss head: the builders refuse an old accuracy-only checkpoint (convert it with `difficulty_nn/convert_to_judgments.py`, see `taiko_pipeline/HOW_TO_TRAIN.md`).
- **neo ★ scale (`star_scale.json`, `app/taiko_core/starscale.py`):** for every ranked chart and mod combination without HD/FL that has an osu! star rating, the balanced skill quantile at which a player is expected to hit 98% of its notes, i.e. miss 2% (`q98`, `recommend.hitpower`; only the hit/miss part of the model counts, an ok is a hit), computed from the finished mod packs in `--workers` processes. The `q98` list and the star-rating list are sorted independently (each chart/mod pair counted once) and paired by rank, stored as 1,000 keypoints with the same linear interpolation and tail extrapolation as the skill table. `neo_star(q)` and `quantile(star)` are exact inverses. HD/FL are left out because osu!'s star rating ignores them while the model doesn't. Without star ratings in the plays database the file is skipped and the app shows percentiles. Until 2026-12-10 the scale was built from the quantile for 98% expected accuracy; the app rejects such a file (meta without `"basis": "hit_rate"`), shows percentiles and offers that core for download again, and the builder remakes a finished core with such a file by itself (the mod packs are kept).
- **Skill quantiles:** for each play in `taiko_plays.sqlite`, the player's skill at that moment, on their own time axis from `player.db`, interpolated like the model. Those values become 1,000 keypoints per dimension, with tail slopes over the outer 1%.
- **Report:** `build_report.txt` includes the 8-bit storage error measured on expected accuracies and expected misses (`--bits 16` doubles the size).

**`build_importer_pack.py`:** writes `dist\importer` and checks the NumPy forward pass against PyTorch on random inputs and on real charts. It stops if they differ by more than 1e-3.

**`make_release.py`:**
- Zips the app and the packages, splitting zips over 1.9 GB into parts (GitHub's per-file limit is 2 GiB), and writes `versions.json` and `release_notes.md`.
- Prints the `gh release create ... --latest` command for everything in `dist\release`. The app reads `https://github.com/<repo>/releases/latest/download/versions.json`, or the GitHub API with `OTR_GITHUB_TOKEN` while the repository is private. With `OTR_GITHUB_TOKEN` and `OTR_TEST_RELEASE=<tag>` it reads that release instead, even a draft, so a release can be tested before it's public (`--draft`, see RELEASING.md).
- To publish only a new app version without re-uploading the databases, pass `--previous <old versions.json>` and leave out `--base`/`--importer`. Their entries keep pointing at the older release.

## The app

**Install:** `Install.bat` downloads the embeddable Python 3.12 into `runtime\` and installs numpy / PySide6 / charset-normalizer there (pip without cache). It creates the launcher `osu!taiko recommender.bat` in the same folder: no shortcuts, nothing outside the installation folder. The app keeps everything it writes in `<installation folder>\data` (packages, `user\user.db`, `user\complementary.sqlite`, `user\settings.json`, `error_log.txt`).

**First start:**
- Without the core, the app opens **downloads & updates**.
- Otherwise it asks for the player's taiko pp rank. The rank becomes a quantile: piecewise linear in log10(rank) through rank 1 → 1.0, 10,000 → 0.3 and 100,000 → 0.01, continued beyond 100,000. Each skill dimension starts at that quantile.

**Tabs:**
- **recommendations** (main):
  - **Settings, remembered between sessions:**
    - K, charts to search (default 1,000);
    - S, charts to show (default 10);
    - skill priority ("none (target weakness)", the default: among the charts inside the search ranges, the ones that expose the player's weaknesses come first; or α alpha, β beta, γ gamma, δ delta, ε epsilon);
    - target accuracy (strictly between 0% and 100%, default 97%);
    - mods: the exact combination. None checked = NM; HD + DT = HDDT; EZ/HR and DT/HT exclude each other.
    - **search ranges** (min/max, in %): expected accuracy (default 96–98%), FC probability and SS probability (blank = not used). A target accuracy and at least one bound are required, and the target must be inside the expected-accuracy range (bounds included; a blank bound doesn't limit it, and the target box turns red when it's outside); a problem (min > max, outside 0–100%, nothing set) shows in red under the ranges and blocks the search. Settings from older versions get accuracy target ± 1%.
  - "get recommendations" draws K random charts with that combination from the ranked and imported charts, computes each fit error (`taiko_core/recommend.py`) and shows the S lowest.
  - **Columns:** ★ (osu!'s star rating; HD and FL ignored as in osu!, so HDDT shows DT's; blank for imported charts and combinations without a rating, with a tooltip saying why), neo ★ (the model's estimate of how hard it is to hit 98% of the notes, i.e. miss at most 2%, for a player with a balanced skill set: the chart's q98 on the neo ★ scale; includes HD/FL, works for imported charts), both with 2 decimals; expected accuracy, expected misses (1 decimal), FC probability, SS probability (2 decimals, "<0.01%" below that) and the priority of every skill dimension, α–ε. A value outside its search range is grey. The headers explain each column on hover.
  - **Skill panel:** "show as" next to the "your skill" line switches between neo ★ (default; a dimension at quantile q shows `neo_star(q)`: a player with that skill in every dimension would miss about 2% of the notes on charts of about that neo ★) and percentiles. The choice is remembered; without a star scale (an older or damaged core) it shows percentiles.
  - The player types the accuracy and the number of misses of each chart played (both empty = skipped) and submits. Rows are saved in table order, so the last row becomes the most recent play. The skill is re-estimated and a new list appears.
  - **Accuracy + misses → judgments:** with n notes and m misses, `ok = 2(n − m − accuracy·n)` and `great = n − m − ok`. Possible only for `(n − m)/(2n) ≤ accuracy ≤ (n − m)/n` and a whole number of oks (each ok moves the accuracy by 50/n percentage points). The typed 2-decimal accuracy may be the exact one cut off, as osu! shows it (207 greats + 3 oks of 210 = 99.2857% → 99.28%), or rounded (99.29%): exact accuracies from 0.005 points below to just under 0.01 points above the typed value fit. If two ok counts fit (charts over ~3,300 notes), the one osu!'s cut-off display gives wins. An impossible pair turns both boxes red, with the reason (range, or the nearest possible accuracies) in their tooltip, and blocks submitting.
  - **Fit error:**
    - ha = expected accuracy; hapower = the balanced quantile (same quantile in all dimensions) giving ha.
    - fiterror = softplus(hapower) + 25·10¹² × Σ (distance outside the range)², summed over the ranges used (expected accuracy, FC and SS probability, all as fractions 0..1). So charts inside every range come first, and among them the ones that expose the player's weaknesses (lowest hapower). The skill priorities still use the target accuracy.
    - **FC / SS probability** (notes independent given the skill, the model's assumption; with streaky misses the real FC chance is probably higher): log P(FC) = Σ log σ(x_b), log P(SS) = log P(FC) + Σ log σ(x_a), P = exp(log P). Summed as logs because a product of thousands of probabilities loses precision and underflows long before its log does. With e = exp(−|x|) ≤ 1, σ(x) = 1/(1+e) for x ≥ 0 and e/(1+e) for x < 0, and log σ(x) = −(log1p(e) + max(−x, 0)): one exp and one log1p per note and head, no overflow for any logit.
  - **With a priority k:**
    - Skill paths a(x) = softplus(x) + x/10⁴ for the other dimensions and b(x) = 2·softplus(x) + x/10⁴ for dimension k.
    - x_c is where the all-a path reaches the target; x_p where the path with k at b(x) does.
    - priority_k = softplus(x_c)/softplus(x_p) − 1, and the fit error is divided by priority_k⁵.
    - The powers use softplus rather than a(x), so the priority is always ≥ 0. With a(x), very easy charts could get a negative priority and jump to the top (shown 2026-11-16).
    - The value runs from about 0% (the skill doesn't matter) to about 100% (the only skill that matters).
  - **Safeguards:**
    - The priority is computed as expm1(log softplus(x_c) − log softplus(x_p)), stable for nearly equal values and when softplus underflows.
    - It's floored at 10⁻⁹, so the division stays finite.
    - Roots are bracketed, with Illinois regula falsi plus a bisection fallback.
  - **Timing:** K = 1,000 takes about 1 s without a priority and about 3 s with one (sandbox CPU, average 600 notes).
- **my plays:** list, add (search ranked charts by beatmap ID, imported charts by file hash, or by words; accuracy and misses, checked like above), edit mods / accuracy / misses, delete, recalculate, restart from pp rank. Plays entered before miss counts existed show "no miss count" (grey) and are left out of the skill estimate; editing one to add its misses includes it.
- **details window** (recommendations → "click here!"): two per-note graphs with the current skill, expected accuracy and miss chance (red = the hard parts), and every mod combination's ★, neo ★, expected accuracy, expected misses, FC and SS probability (grey outside the search ranges) and skill priorities.
- **my charts:**
  - Import `.osu`/`.osz` files. All 18 mod combinations without FL are checked by default, and the checkboxes are remembered.
  - Delete charts, recompute after a model change, export your chart database, and import (merge) another one: duplicates by file hash are skipped, and other models are refused.
  - Only native taiko charts are imported. osu!standard charts get "autoconverts are not implemented yet, sorry!" and other modes "this is not a taiko chart". In an `.osz`, these messages appear only if it has no taiko chart.
- **downloads & updates:**
  - A checklist of packages (core, the 36 mod packs with the 8 common ones first, importer; quick "common / all / none" buttons for the mod packs) with installed and available versions and sizes; "check for updates" (only when pressed) fills in what's available. The core is always needed; the summary shows what will be downloaded and removed, and "download / update selected" does it (progress, SHA-256 checks, multi-part joining).
  - Install a package from a local zip (its kind is read from the zip), delete the folders of an older app version's packages, and a link to a newer app version.
  - Before installing a core from a different model, the app warns that imported charts must be imported again or recomputed.
  - **Prefer Unicode metadata** (default off): titles, artists etc. are shown in Unicode where the chart has it. The copied in-game search string stays ASCII.

**Maths** (`app/taiko_core`, NumPy only):
- **`skill.py`:**
  - **Great/ok/miss model:** per note two logits, `x_b = slope_b·s − bias_b` (hit) and `x_a = slope_a·s − bias_a` (great, given a hit), with their own non-negative slopes (5 each) and one bias each. P(great) = σ(x_a)σ(x_b), P(ok) = (1 − σ(x_a))σ(x_b), P(miss) = 1 − σ(x_b). Expected accuracy of a note = σ(x_b)(1 + σ(x_a))/2; chart expected accuracy = the mean, expected misses = Σ(1 − σ(x_b)). The per-note confidence weight isn't used.
  - **Skill estimate:** maximizes `Σ_plays Σ_notes w·[g·x_a − (g+o)·softplus(x_a) + (g+o)·x_b − softplus(x_b)]` (g, o = the play's great and ok fractions; plays without a miss count are left out) with a weight per note, `w = 0.99^((m−1)/650)`, where `m = 1` is the last note of the newest play and `m` counts notes backwards through the plays (newest 1,000 plays), minus `150 · Var(z₁, …, z₅)`, the sample variance of the five normal-equivalent scores `z_k = (s_k − median_k)/σ_k` (`σ_k` = interquartile range / 1.349, from the quantile table; weight `VARIANCE_WEIGHT` in `skill.py`), which pulls the estimate towards a balanced skill profile. `z` is affine in the skill, so the loss is convex and its minimum is global; solved by Newton's method (a few steps, well under a second).
  - **Weak prior:** a very weak Gaussian prior (precision 1) around the previous estimate keeps it finite if every play is 100%.
  - **`quantiles_for_accuracy`:** the quantiles `t·direction` from quantile 0 at which a chart's expected accuracy reaches a target, for example `[1,1,1,1,1]` or `[2,1,1,1,1]`. Bisection, extrapolating below 0 and above 1 when needed.
- **`quantiles.py`:** direct (quantile → value) and reverse (value → quantile) lookups, linear between keypoints. Outside [0, 1], the line continues with the secant slope of the outer 1%, anchored at the end keypoint, so both directions are continuous at 0 and 1. Displayed percentiles can go below 0% or above 100%.
- **`notenet.py`:** the note subnet's forward pass (windowed causal attention, GELU, LayerNorm, softplus), matching PyTorch to about 1e-7. Importer packs of the old accuracy-only model are refused.
- **`importer.py`:** `.osu` → BO values (fixed parser) → congregal features (intended strainers) → normalization → note subnet → 16-bit storage in the user's chart database. The `.osu` file is kept for later recomputation.
- **Not shown in the GUI yet:** `quantiles_needed` in `AppState`.

`app/taiko_core/osu/` holds copies of `osu_reader.py`, `taiko_bo.py`, `beatmap_db.py` and `congregal.py` from `taiko_pipeline` (imports made package-relative), so the app is self-contained. If you change the parser there, copy it here and change `PIPELINE_VERSION` in `importer.py`. That changes the model id, so old imported charts get recomputed.

## Tests

```
python tests\test_all.py
```

Set `TAIKO_TEST_OSU_DIR` to a folder with `3343408.osu` (taiko) and `1159137.osu` (mania) to include the import checks.

- **Without PyTorch:** only the maths and storage checks run.
- **With PyTorch and the `difficulty_nn` / `taiko_pipeline` folders** (found through `code_dir`, see above): also the whole build → release → install → app flow on synthetic data.
- **With PySide6:** also an offscreen GUI run (recommendations, submitting plays, re-estimation). Set `TAIKO_TEST_SHOTS` to a folder to save screenshots of the details window and of a row with an impossible play.
