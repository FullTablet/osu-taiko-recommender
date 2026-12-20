"""The four tabs: recommendations (main), my plays, my charts, downloads & updates."""
from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QTableWidgetSelectionRange,
                               QVBoxLayout, QWidget)

from taiko_core import packages
from taiko_core.app_state import COMP_FILE, RANGE_KEYS, RANGE_NAMES, validate_rec_settings
from taiko_core.chartdb import ChartDB, IncompatibleDatabase
from taiko_core.importer import change_chart_mods, import_files, recompute_all
from taiko_core.mods import DEFAULT_IMPORT_MODS, format_length, mods_label, played_length
from taiko_core.recommend import DIMENSION_NAMES, DIMENSIONS

from taiko_core.skill import ImpossiblePlay

from .widgets import (INVALID_ROLE, MISSES_VALIDATOR, ChartModsDialog, ChartPickerDialog, ChartSearchDialog,
                      EditableCellDelegate, EditPlayDialog, ModCheckRow, ModSelector, SkillPanel, copy_with_tip,
                      link_button, open_url, parse_misses, pct)
from .worker import run_task


def _item(text, editable=False, align=None):
    it = QTableWidgetItem(str(text))
    if not editable:
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if align is not None:
        it.setTextAlignment(align)
    return it


def _table(headers, stretch_col=0):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setSectionResizeMode(stretch_col, QHeaderView.Stretch)
    return t


@contextmanager
def bulk_fill(table: QTableWidget):
    """Fill a table quickly: with 'resize to contents' columns, Qt re-measures every row
    after EACH cell that is set (seconds for a few hundred rows of a visible table).
    Columns are fixed while filling and re-measured once at the end."""
    hdr = table.horizontalHeader()
    modes = [hdr.sectionResizeMode(c) for c in range(table.columnCount())]
    table.setUpdatesEnabled(False)
    for c in range(table.columnCount()):
        hdr.setSectionResizeMode(c, QHeaderView.Interactive)
    try:
        yield table
    finally:
        for c, m in enumerate(modes):
            hdr.setSectionResizeMode(c, m)
        table.setUpdatesEnabled(True)


def parse_percent(text: str):
    """'97.5', '97.5%', '97,5' -> 0.975; '' -> None; raises ValueError otherwise."""
    t = text.strip().replace("%", "").replace(",", ".")
    if not t:
        return None
    v = float(t)
    if not 0.0 <= v <= 100.0:
        raise ValueError("accuracy must be between 0 and 100")
    return v / 100.0


# =============================================================================== recommendations
IMPORTED_LINK_NOTE = ("\n\nthis is one of your imported charts: the beatmap ID comes from its .osu file, "
                      "which may not match the chart on the website (for example if the file was edited, is an "
                      "older or unsubmitted version, or the ID was copied from another difficulty).")


def beatmap_urls(info: dict) -> tuple[str, str] | None:
    """(website URL, osu!direct URL) for a chart with a beatmap ID, else None."""
    try:
        bid = int(info.get("beatmap_id") or 0)
    except (TypeError, ValueError):
        return None
    if bid <= 0:
        return None
    return f"https://osu.ppy.sh/b/{bid}", f"osu://b/{bid}"


def search_text(info: dict) -> str:
    """What the chart button copies for osu!'s song-select search: 'Artist Title Difficulty',
    without square brackets (osu!'s search reads [words] as a difficulty-name filter)."""
    text = " ".join(str(info.get(k) or "").strip() for k in ("artist", "title", "version") if info.get(k))
    return " ".join(text.replace("[", " ").replace("]", " ").split())


def format_expected_misses(x: float) -> str:
    return f"{x:.1f}"


def format_prob(p: float) -> str:
    """FC / SS probability: percent with 2 decimals; below 0.005% shows as '<0.01%'."""
    if p != p:
        return ""
    return "<0.01%" if p * 100 < 0.005 else f"{p * 100:.2f}%"


FC_TIP = ("chance of a full combo (no miss on any note) with your current skill. the model treats notes as "
          "independent, so streaky misses make the real chance somewhat higher than shown")
SS_TIP = ("chance of an SS (every note great, 100% accuracy) with your current skill. the model treats notes "
          "as independent, so the real chance can be somewhat higher than shown")
OUT_OF_RANGE_TIP = "outside your search range for {what}: not enough charts were inside"
STAR_TIP = ("★: osu!'s own star rating for this chart with these mods (the game's difficulty calculation). "
            "like in osu!, HD and FL don't change it: HDDT shows DT's rating")
NEO_STAR_TIP = ("neo ★: the model's estimate of how hard it is to hit 98% of the notes (miss at most 2%) on this "
                "chart with these mods, for a player with a balanced skill set (the same skill level in all five "
                "dimensions), put on a scale matched to osu!'s star ratings (ranked charts sorted by the skill they "
                "need to hit 98% of the notes and by star rating). unlike ★, it counts HD and FL, and imported "
                "charts have one too")
NO_STAR_IMPORTED_TIP = ("no ★: the app's local database only has osu!'s star ratings of ranked charts, not of "
                        "imported ones (neo ★ works for them)")
NO_STAR_TIP = "no ★: there's no osu! star rating stored in the app's local database for this chart with these mods"
NO_NEO_STAR_TIP = ("no neo ★: the installed chart data has no neo ★ scale, or one of an older kind (download "
                   "the core again in 'downloads & updates')")


def format_star(x) -> str:
    """★ / neo ★: 2 decimals, rounded; '' if unknown."""
    return "" if x is None or x != x else f"{x:.2f}"


def star_items(row: dict, imported: bool) -> tuple[QTableWidgetItem, QTableWidgetItem]:
    """The ★ and neo ★ cells of a recommendations or details row (with their tooltips)."""
    star = _item(format_star(row.get("star")), align=Qt.AlignCenter)
    star.setToolTip(STAR_TIP if row.get("star") is not None else (NO_STAR_IMPORTED_TIP if imported else NO_STAR_TIP))
    neo = _item(format_star(row.get("neo_star")), align=Qt.AlignCenter)
    neo.setToolTip(NEO_STAR_TIP if row.get("neo_star") is not None else NO_NEO_STAR_TIP)
    return star, neo


def set_header_tips(table: QTableWidget, tips: dict[int, str]):
    for col, tip in tips.items():
        it = table.horizontalHeaderItem(col)
        if it is not None:
            it.setToolTip(tip)


def mark_range(item: QTableWidgetItem, inside: bool | None, what: str):
    """Grey a value that's outside its search range (None: the range isn't used)."""
    if inside is False:
        item.setForeground(Qt.gray)
        item.setToolTip(OUT_OF_RANGE_TIP.format(what=what))


def parse_optional_percent(text: str):
    """A search-range bound: '' -> None, '96', '96.5', '96.5%' -> 0.965; ValueError otherwise."""
    return parse_percent(text)


class RecommendTab(QWidget):
    COLUMNS = (["URL", "osu!direct", "chart", "mapper", "length", "mods", "★", "neo ★", "expected accuracy",
                "expected misses", "FC probability", "SS probability"] + DIMENSIONS
               + ["details", "your accuracy (%)", "your misses"])
    (COL_URL, COL_DIRECT, COL_CHART, COL_MAPPER, COL_LENGTH, COL_MODS, COL_STAR, COL_NEO_STAR, COL_EXPECTED,
     COL_EXP_MISSES, COL_FC, COL_SS) = range(12)
    COL_PRIORITY = 12
    COL_DETAILS = COL_PRIORITY + len(DIMENSIONS)
    COL_ACC = COL_DETAILS + 1
    COL_MISSES = COL_ACC + 1
    PRIORITY_ITEMS = [("none (target weakness)", None)] + [(f"{g}  {n}", i) for i, (g, n) in enumerate(zip(DIMENSIONS, DIMENSION_NAMES))]

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.state = main.state
        self.recs = []
        lay = QVBoxLayout(self)
        self.skill = SkillPanel(self.state)
        lay.addWidget(self.skill)

        box = QGroupBox("recommendation settings")
        grid = QGridLayout(box)
        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 1_000_000)
        self.k_spin.setSingleStep(100)
        self.s_spin = QSpinBox()
        self.s_spin.setRange(1, 1000)
        self.priority = QComboBox()
        for text, val in self.PRIORITY_ITEMS:
            self.priority.addItem(text, val)
        self.target = QDoubleSpinBox()
        self.target.setDecimals(2)
        self.target.setRange(0.01, 99.99)            # strictly between 0% and 100%
        self.target.setSuffix(" %")
        self.target.setSingleStep(0.5)
        self.target.setToolTip("the accuracy you're aiming for: the skill priorities (α–ε) are computed at it.\n"
                               "it must be inside the expected accuracy range below")
        grid.addWidget(QLabel("charts to search"), 0, 0)
        grid.addWidget(self.k_spin, 0, 1)
        grid.addWidget(QLabel("charts to show"), 0, 2)
        grid.addWidget(self.s_spin, 0, 3)
        grid.addWidget(QLabel("prioritize this skill"), 1, 0)
        grid.addWidget(self.priority, 1, 1)
        grid.addWidget(QLabel("target accuracy"), 1, 2)
        grid.addWidget(self.target, 1, 3)
        # search ranges: a chart fits when its value is inside every range used (blank = no limit)
        self.range_edits = {}
        tips = {"acc": "expected accuracy with your current skill",
                "fc": "chance of a full combo (no miss) with your current skill",
                "ss": "chance of an SS (every note great) with your current skill"}
        ranges = QGridLayout()
        for row, key in enumerate(("acc", "fc", "ss")):
            ranges.addWidget(QLabel(RANGE_NAMES[key]), row, 0)
            for col, (side, setting) in enumerate(zip(("min", "max"), RANGE_KEYS[key])):
                ed = QLineEdit()
                ed.setPlaceholderText("any")
                ed.setMaximumWidth(90)
                ed.setAlignment(Qt.AlignCenter)
                ed.setToolTip(f"{side}imum {tips[key]}, in % (leave empty for no limit)")
                ed.editingFinished.connect(lambda e=ed: self._range_edited(e))
                self.range_edits[setting] = ed
                ranges.addWidget(QLabel(side), row, 1 + 2 * col, alignment=Qt.AlignRight)
                ranges.addWidget(ed, row, 2 + 2 * col)
        ranges.setColumnStretch(5, 1)
        self.ranges_note = QLabel("charts inside every range come first (empty = no limit; set at least one)")
        self.ranges_note.setStyleSheet("color: gray")
        ranges.addWidget(self.ranges_note, 3, 0, 1, 6)
        grid.addWidget(QLabel("search ranges"), 3, 0, alignment=Qt.AlignTop)
        grid.addLayout(ranges, 3, 1, 1, 3)
        mrow = QHBoxLayout()
        self.mod_row = ModCheckRow(0)
        self.mod_boxes = self.mod_row.boxes
        mrow.addWidget(self.mod_row)
        self.mods_info = QLabel("")
        self.mods_info.setStyleSheet("color: gray")
        mrow.addSpacing(12)
        mrow.addWidget(self.mods_info)
        mrow.addStretch()
        grid.addWidget(QLabel("mods"), 2, 0)
        grid.addLayout(mrow, 2, 1, 1, 3)
        lay.addWidget(box)

        row = QHBoxLayout()
        self.get_btn = QPushButton("get recommendations")
        self.add_btn = QPushButton("add a chart…")
        self.add_btn.setToolTip("search a chart and add it at the bottom of the list (with the mods selected above)")
        self.submit_btn = QPushButton("submit plays and update skill")
        self.submit_btn.setEnabled(False)
        row.addWidget(self.get_btn)
        row.addWidget(self.add_btn)
        self.result_info = QLabel("")
        self.result_info.setStyleSheet("color: gray")
        row.addWidget(self.result_info)
        row.addStretch()
        row.addWidget(self.submit_btn)
        lay.addLayout(row)
        hint = QLabel("play the charts, then type the accuracy and the number of misses you got (leave both empty "
                      "if you skipped one); the last row counts as your most recent play. a red box: that accuracy "
                      "isn't possible with that many misses on the chart (hover it to see why). α–ε: how much each "
                      "skill matters for reaching the target accuracy on that chart. a grey value is outside its "
                      "search range (shown only when not enough charts are inside). click a chart's name to "
                      "copy it for osu!'s search.")
        hint.setStyleSheet("color: gray")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.table = _table(self.COLUMNS, stretch_col=self.COL_CHART)
        set_header_tips(self.table, {self.COL_STAR: STAR_TIP, self.COL_NEO_STAR: NEO_STAR_TIP,
                                     self.COL_FC: FC_TIP, self.COL_SS: SS_TIP})
        self.table.setItemDelegateForColumn(self.COL_ACC, EditableCellDelegate(self.table))
        self.table.setItemDelegateForColumn(self.COL_MISSES, EditableCellDelegate(
            self.table, formatter=lambda t: t.strip(), validator=MISSES_VALIDATOR))
        self.table.itemChanged.connect(self._cell_changed)
        self.table.setEditTriggers(QAbstractItemView.AllEditTriggers)      # one click starts typing
        self.table.verticalHeader().setDefaultSectionSize(30)
        lay.addWidget(self.table)

        self.load_settings()
        self.get_btn.clicked.connect(lambda _c=False: self.get_recommendations())
        self.add_btn.clicked.connect(self.add_chart)
        self.submit_btn.clicked.connect(lambda _c=False: self.submit())
        for w in (self.k_spin, self.s_spin):
            w.valueChanged.connect(lambda _v: self.save_settings())
        self.target.valueChanged.connect(lambda _v: self.save_settings())
        self.priority.currentIndexChanged.connect(lambda _i: self.save_settings())
        self.mod_row.changed.connect(self.save_settings)

    # ---- settings
    def selected_mods(self) -> int:
        return self.mod_row.value()

    def load_settings(self):
        st = self.state.recommendation_settings()
        widgets = [self.k_spin, self.s_spin, self.target, self.priority]
        for w in widgets:
            w.blockSignals(True)
        self.k_spin.setValue(st["K"])
        self.s_spin.setValue(st["S"])
        self.target.setValue(round(st["target"] * 100, 2))
        self.priority.setCurrentIndex(max(0, self.priority.findData(st["priority"])))
        self.mod_row.set_value(st["mods"])
        for setting, ed in self.range_edits.items():
            v = st.get(setting)
            ed.setText("" if v is None else f"{v * 100:.2f}")
            self._mark_edit(ed, None)
        for w in widgets:
            w.blockSignals(False)
        self.update_mods_info()

    def current_settings(self) -> dict:
        """The settings as typed; range boxes that can't be read are left out (see settings_problem)."""
        d = {"K": self.k_spin.value(), "S": self.s_spin.value(), "priority": self.priority.currentData(),
             "target": self.target.value() / 100.0, "mods": self.selected_mods()}
        for setting, ed in self.range_edits.items():
            try:
                d[setting] = parse_optional_percent(ed.text())
            except ValueError:
                d[setting] = None
        return d

    def settings_problem(self) -> str | None:
        """Why the settings can't be used for a search (None: fine)."""
        for setting, ed in self.range_edits.items():
            try:
                parse_optional_percent(ed.text())
            except ValueError:
                return f"'{ed.text()}' isn't a percentage between 0 and 100"
        try:
            validate_rec_settings(self.current_settings())
        except ValueError as e:
            return str(e)
        return None

    def _mark_edit(self, ed: QLineEdit, problem: str | None):
        ed.setStyleSheet("QLineEdit { background: rgb(255, 200, 200); }" if problem else "")
        if problem:
            ed.setToolTip(problem)

    def _range_edited(self, ed: QLineEdit):
        try:
            v = parse_optional_percent(ed.text())
        except ValueError:
            self._mark_edit(ed, "use a percentage between 0 and 100, or leave it empty")
            return
        ed.blockSignals(True)
        ed.setText("" if v is None else f"{v * 100:.2f}")
        ed.blockSignals(False)
        self._mark_edit(ed, None)
        self.save_settings()

    def save_settings(self):
        problem = self.settings_problem()
        self.ranges_note.setText(problem or "charts inside every range come first (empty = no limit; set at least one)")
        self.ranges_note.setStyleSheet("color: rgb(200, 30, 30)" if problem else "color: gray")
        target_problem = problem is not None and problem.startswith("the target accuracy")
        self.target.setStyleSheet("QDoubleSpinBox { background: rgb(255, 200, 200); }" if target_problem else "")
        if problem is None:
            self.state.save_recommendation_settings(self.current_settings())
        self.update_mods_info()

    def update_mods_info(self):
        mods = self.selected_mods()
        n = self.state.count_variants(mods) if self.state.has_base else 0
        missing = (self.state.has_base and mods in packages.MOD_KINDS.values()
                   and mods not in self.state.installed_base_mods)
        self.mods_info.setText(f"→ {mods_label(mods)}: {n:,} charts available"
                               + (f" (download the {mods_label(mods)} charts in 'downloads & updates')"
                                  if missing else ""))

    def refresh(self):
        self.skill.refresh()
        ok = self.state.has_base and self.state.current_skill() is not None
        self.get_btn.setEnabled(ok)
        self.add_btn.setEnabled(ok)
        if self.state.has_base:
            self.update_mods_info()

    # ---- actions
    def _text(self, i: int, col: int) -> str:
        it = self.table.item(i, col)
        return it.text() if it is not None else ""

    def typed_rows(self) -> int:
        """Rows with an accuracy or a miss count typed in."""
        return sum(1 for i in range(len(self.recs))
                   if self._text(i, self.COL_ACC).strip() or self._text(i, self.COL_MISSES).strip())

    def row_problem(self, i: int) -> str | None:
        """Why row i can't be submitted (None: fine, or nothing typed)."""
        acc_t, mis_t = self._text(i, self.COL_ACC).strip(), self._text(i, self.COL_MISSES).strip()
        if not acc_t and not mis_t:
            return None
        try:
            acc = parse_percent(acc_t)
        except ValueError:
            return "the accuracy isn't valid (use a number from 0 to 100, like 97.25)"
        try:
            misses = parse_misses(mis_t)
        except ValueError as e:
            return str(e)
        if acc is None:
            return "type the accuracy too"
        if misses is None:
            return "type the number of misses too (0 if you missed none)"
        try:
            self.state.check_play(self.recs[i]["ref"], acc, misses)
        except ImpossiblePlay as e:
            return str(e)
        return None

    def mark_row(self, i: int) -> str | None:
        """Colour the row's accuracy and misses boxes red (with the reason as tooltip) if
        they can't be submitted as they are. Only complete entries are judged (a box still
        waiting for its partner isn't an error yet)."""
        problem = None
        if self._text(i, self.COL_ACC).strip() and self._text(i, self.COL_MISSES).strip():
            problem = self.row_problem(i)
        self.table.blockSignals(True)
        try:
            for col in (self.COL_ACC, self.COL_MISSES):
                it = self.table.item(i, col)
                if it is not None:
                    it.setData(INVALID_ROLE, bool(problem))
                    it.setToolTip(problem or "")
        finally:
            self.table.blockSignals(False)
        self.table.viewport().update()
        return problem

    def _cell_changed(self, item):
        if item.column() in (self.COL_ACC, self.COL_MISSES) and item.row() < len(self.recs):
            self.mark_row(item.row())

    def ask_unsubmitted(self, n: int) -> str:
        """'submit', 'discard' or 'cancel'."""
        box = QMessageBox(self)
        box.setWindowTitle("unsubmitted plays")
        box.setIcon(QMessageBox.Warning)
        box.setText(f"you typed the accuracy of {n} chart{'s' if n != 1 else ''} but haven't submitted "
                    f"{'them' if n != 1 else 'it'}. new recommendations replace the list.")
        submit = box.addButton("submit them and get recommendations", QMessageBox.AcceptRole)
        discard = box.addButton("discard them and get recommendations", QMessageBox.DestructiveRole)
        cancel = box.addButton("cancel", QMessageBox.RejectRole)
        box.setDefaultButton(submit)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        return "submit" if clicked is submit else "discard" if clicked is discard else "cancel"

    def get_recommendations(self, confirm: bool = True):
        if confirm:
            n = self.typed_rows()
            if n:
                choice = self.ask_unsubmitted(n)
                if choice == "cancel":
                    return
                if choice == "submit":
                    self.submit(searching=True)      # new recommendations follow the skill update;
                    return                           # nothing at all if an entry is invalid
        problem = self.settings_problem()
        if problem:
            QMessageBox.warning(self, "search settings", problem)
            return
        settings = self.current_settings()
        if self.state.count_variants(settings["mods"]) == 0:
            QMessageBox.information(self, "no charts", f"there are no charts with {mods_label(settings['mods'])} "
                                    "yet. the ranked charts come in one download per mod combination (NM, HD, HR, "
                                    "DT, HDHR, HDDT, HT, EZ: see 'downloads & updates'); other combinations come "
                                    "from charts you import with that combination checked.")
            return

        def done(res):
            self.recs = res["charts"]
            with bulk_fill(self.table):
                self.table.clearContents()
                self.table.setRowCount(len(self.recs))
                for i, r in enumerate(self.recs):
                    self.fill_row(i, r)
            self.result_info.setText(f"{res['in_window']} of {res['candidates']:,} charts searched are inside "
                                     f"every search range")
            self.submit_btn.setEnabled(bool(self.recs))

        run_task(self, "finding charts for you",
                 lambda p, c: self.state.recommend(settings, progress=p, cancelled=c), done)

    def fill_row(self, i: int, r: dict):
        t = self.table
        info = r.get("info") or {}
        urls = beatmap_urls(info)
        for col in (self.COL_URL, self.COL_DIRECT):
            t.setItem(i, col, _item(""))
        if urls:
            web, direct = urls
            imported = r["ref"].source != "base"
            note = IMPORTED_LINK_NOTE if imported else ""
            t.setCellWidget(i, self.COL_URL, link_button(
                web, "open the chart's page in your browser (download it there)" + note,
                lambda _c=False, u=web: open_url(u), muted=imported))
            t.setCellWidget(i, self.COL_DIRECT, link_button(
                direct, "open the chart in the osu! client (osu!direct)" + note,
                lambda _c=False, u=direct: open_url(u), muted=imported))
        t.setItem(i, self.COL_CHART, _item(""))
        btn = link_button(r["label"], "click to copy 'artist title difficulty' for osu!'s search box", None, align_left=True)
        btn.clicked.connect(lambda _c=False, b=btn, text=search_text(info) or r["label"]: copy_with_tip(b, text))
        t.setCellWidget(i, self.COL_CHART, btn)
        t.setItem(i, self.COL_MAPPER, _item(info.get("creator") or ""))
        length = _item(format_length(played_length(info.get("length_s"), r["mods"])), align=Qt.AlignCenter)
        length.setToolTip("first to last note (breaks included), at the speed of the selected mods")
        t.setItem(i, self.COL_LENGTH, length)
        t.setItem(i, self.COL_MODS, _item(r["mods_label"], align=Qt.AlignCenter))
        star, neo = star_items(r, r["ref"].source != "base")
        t.setItem(i, self.COL_STAR, star)
        t.setItem(i, self.COL_NEO_STAR, neo)
        inside = r.get("in_range", {})
        exp = _item(pct(r["expected"], 2), align=Qt.AlignCenter)
        mark_range(exp, inside.get("acc"), "expected accuracy")
        t.setItem(i, self.COL_EXPECTED, exp)
        em = _item(format_expected_misses(r["expected_misses"]), align=Qt.AlignCenter)
        em.setToolTip(f"expected number of misses with your current skill ({r['n_notes']:,} notes)")
        t.setItem(i, self.COL_EXP_MISSES, em)
        for col, key, tip, what in ((self.COL_FC, "fc", FC_TIP, "FC probability"),
                                    (self.COL_SS, "ss", SS_TIP, "SS probability")):
            it = _item(format_prob(r[key]), align=Qt.AlignCenter)
            it.setToolTip(tip)
            mark_range(it, inside.get(key), what)
            t.setItem(i, col, it)
        for k, p in enumerate(r["priorities"]):
            t.setItem(i, self.COL_PRIORITY + k, _item(pct(p, 1), align=Qt.AlignCenter))
        t.setItem(i, self.COL_DETAILS, _item(""))
        t.setCellWidget(i, self.COL_DETAILS, link_button("click here!", "per-note graph and all mod combinations",
                                                         lambda _c=False, row=r: self.show_details(row)))
        t.blockSignals(True)
        t.setItem(i, self.COL_ACC, _item("", editable=True, align=Qt.AlignCenter))
        t.setItem(i, self.COL_MISSES, _item("", editable=True, align=Qt.AlignCenter))
        t.blockSignals(False)

    def relabel(self):
        """Chart names again (after the Unicode preference changed); typed entries stay."""
        for i, r in enumerate(self.recs):
            r["label"] = self.state.label(r.get("info") or {})
            btn = self.table.cellWidget(i, self.COL_CHART)
            if btn is not None:
                btn.setText(r["label"])

    def add_chart(self):
        settings = self.current_settings()
        dlg = ChartSearchDialog(self.state, settings["mods"], self)
        if not dlg.exec() or dlg.selected_ref() is None:
            return
        self.append_chart(dlg.selected_ref(), settings["mods"])

    def append_chart(self, ref, mods: int) -> bool:
        """Add a chart with these mods at the bottom of the list (target and priority from
        the settings). False if the chart doesn't have that mod combination."""
        settings = dict(self.current_settings(), mods=mods)
        r = self.state.recommendation_row(ref, settings)
        if r is None:
            return False
        self.recs.append(r)
        i = self.table.rowCount()
        with bulk_fill(self.table):
            self.table.setRowCount(i + 1)
            self.fill_row(i, r)
        self.table.scrollToBottom()
        self.submit_btn.setEnabled(True)
        return True

    def show_details(self, r: dict):
        from taiko_core.app_state import criteria_of

        st = self.current_settings()
        target = st["target"]
        try:
            criteria = criteria_of(validate_rec_settings(st))
        except ValueError:
            criteria = None
        if not hasattr(self, "_detail_windows"):
            self._detail_windows = []

        def done(details):
            from .details import ChartDetailsDialog

            dlg = ChartDetailsDialog(details, self, on_add=lambda m, ref=r["ref"]: self.append_chart(ref, m))
            dlg.setAttribute(Qt.WA_DeleteOnClose)          # closing frees it; forget it then
            self._detail_windows.append(dlg)
            dlg.destroyed.connect(lambda _o=None, d=dlg: self._forget_window(d))
            dlg.show()

        run_task(self, "computing chart details",
                 lambda p, c: self.state.chart_details(r["ref"], r["mods"], target, progress=p, criteria=criteria),
                 done)

    def _forget_window(self, dlg):
        self._detail_windows = [w for w in self._detail_windows if w is not dlg]

    def invalid_rows(self) -> list[tuple[int, str]]:
        """(row, reason) for every row that can't be submitted."""
        bad = []
        for i in range(len(self.recs)):
            problem = self.row_problem(i)
            if problem:
                bad.append((i, problem))
        return bad

    def warn_invalid(self, bad: list[tuple[int, str]], searching: bool):
        """Select the rows that can't be submitted and say why; nothing is submitted."""
        self.table.clearSelection()
        for i, _ in bad:
            self.table.setRangeSelected(QTableWidgetSelectionRange(i, 0, i, self.table.columnCount() - 1), True)
            self.mark_row(i)
        self.table.scrollToItem(self.table.item(bad[0][0], self.COL_ACC))
        listing = "\n".join(f"  row {i + 1}: {self.recs[i]['label']}  ('{self._text(i, self.COL_ACC)}', "
                             f"{self._text(i, self.COL_MISSES) or 'no'} misses)\n      {why}"
                             for i, why in bad[:10]) + ("\n  ..." if len(bad) > 10 else "")
        QMessageBox.warning(
            self, "invalid plays",
            f"some of the plays you typed can't be right:\n\n{listing}"
            f"\n\nplease check them (they're selected in the list). nothing was submitted"
            + (" and no new recommendations were searched." if searching else "."))

    def submit(self, searching: bool = False) -> bool:
        """Record the typed accuracies and update the skill (then new recommendations).
        Returns False, without recording anything, if a typed accuracy is invalid."""
        bad = self.invalid_rows()
        if bad:
            self.warn_invalid(bad, searching)
            return False
        rows = []
        for i, r in enumerate(self.recs):
            acc = parse_percent(self._text(i, self.COL_ACC))
            if acc is not None:
                rows.append((r["ref"], r["mods"], acc, parse_misses(self._text(i, self.COL_MISSES))))
        if not rows:
            QMessageBox.information(self, "no plays", "type the accuracy and misses of at least one chart first.")
            return False
        self.state.record_plays(rows)
        self.submit_btn.setEnabled(False)
        self.table.blockSignals(True)
        for i in range(len(self.recs)):              # recorded: nothing is left unsubmitted
            for col in (self.COL_ACC, self.COL_MISSES):
                it = self.table.item(i, col)
                if it is not None:
                    it.setText("")
                    it.setData(INVALID_ROLE, False)
                    it.setToolTip("")
        self.table.blockSignals(False)

        def done(info):
            self.main.refresh_all()
            note = skipped_note(info)
            if note:
                QMessageBox.information(self, "skill updated", note)
            self.get_recommendations(confirm=False)

        run_task(self, "updating your skill", lambda p, c: self.state.update_skill(progress=p), done,
                 cancellable=False)
        return True


def skipped_note(info: dict) -> str:
    """What the skill update left out, for the player ('' if nothing)."""
    parts = []
    if info.get("missing"):
        parts.append(f"{info['missing']} on charts that aren't available (removed or not yet re-imported)")
    if info.get("impossible"):
        parts.append(f"{info['impossible']} whose accuracy and misses don't fit the chart")
    if info.get("no_misses"):
        parts.append(f"{info['no_misses']} entered without a miss count (edit them in 'my plays' to include them)")
    if not parts:
        return ""
    return "some of your plays were left out of the skill estimate: " + "; ".join(parts) + "."


# =============================================================================== my plays
class PlaysTab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.state = main.state
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.add_btn = QPushButton("add play…")
        self.edit_btn = QPushButton("edit play…")
        self.edit_btn.setToolTip("change the mods, accuracy or misses of the selected play (or double-click it)")
        self.del_btn = QPushButton("delete selected")
        self.recalc_btn = QPushButton("recalculate skill")
        self.rank_btn = QPushButton("restart from pp rank…")
        for b in (self.add_btn, self.edit_btn, self.del_btn):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(self.rank_btn)
        row.addWidget(self.recalc_btn)
        lay.addLayout(row)
        self.info = QLabel("")
        self.info.setStyleSheet("color: gray")
        lay.addWidget(self.info)
        self.table = _table(["#", "chart", "mapper", "mods", "accuracy", "misses", "entered"], stretch_col=1)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.table)
        self.add_btn.clicked.connect(self.add_play)
        self.edit_btn.clicked.connect(self.edit_play)
        self.del_btn.clicked.connect(self.delete_plays)
        self.recalc_btn.clicked.connect(self.recalculate)
        self.rank_btn.clicked.connect(lambda: self.main.ask_rank(force=True))
        self.table.doubleClicked.connect(lambda _i: self.edit_play())

    def refresh(self):
        plays = self.state.user.plays(newest_first=True)
        n = len(plays)
        charts = {}                                   # one lookup per chart, not per play
        no_miss = 0
        with bulk_fill(self.table):
            self.table.setRowCount(n)
            for i, p in enumerate(plays):
                self.table.setItem(i, 0, _item(n - i, align=Qt.AlignCenter))
                key = (p["source"], p["beatmap_id"], p["file_md5"])
                if key not in charts:
                    charts[key] = self._chart_of(p)
                info = charts[key]
                # the chart's current metadata (Unicode if preferred), else the label stored with the play
                label = (self.state.label(info) if info else None) or p["label"] or (
                    f"#{p['beatmap_id']}" if p["source"] == "base" else p["file_md5"])
                if p["source"] == "comp":
                    label += "  (imported)"
                it = _item(label)
                it.setData(Qt.UserRole, p["play_id"])
                self.table.setItem(i, 1, it)
                self.table.setItem(i, 2, _item((info or {}).get("creator") or ""))
                self.table.setItem(i, 3, _item(mods_label(p["mods"]), align=Qt.AlignCenter))
                self.table.setItem(i, 4, _item(pct(p["accuracy"], 2), align=Qt.AlignCenter))
                if p.get("misses") is None:
                    miss = _item("no miss count", align=Qt.AlignCenter)
                    miss.setForeground(Qt.gray)
                    miss.setToolTip("entered before miss counts were asked for: not used for your skill. "
                                    "edit the play (double-click it) and type its misses to include it.")
                    no_miss += 1
                else:
                    miss = _item(p["misses"], align=Qt.AlignCenter)
                self.table.setItem(i, 5, miss)
                self.table.setItem(i, 6, _item(p["played_at"] or ""))
        ok = self.state.has_base
        for b in (self.add_btn, self.recalc_btn, self.rank_btn):
            b.setEnabled(ok)
        self.info.setText(f"{n} plays (newest first). your skill comes from the most recent 1,000 with a miss "
                          "count; each note counts 0.99× as much as the note 650 notes after it (the last note of "
                          "your newest play counts most), so older plays fade gradually."
                          + (f" {no_miss} play{'s' if no_miss != 1 else ''} without a miss count "
                             f"{'are' if no_miss != 1 else 'is'} left out (grey): edit them to include them."
                             if no_miss else ""))

    def _chart_of(self, play: dict) -> dict | None:
        try:
            ref = self.state.resolve_play(play)
        except Exception:                                                   # noqa: BLE001
            ref = None
        return self.state.chart_info(ref) if ref is not None else None

    def _mapper(self, play: dict) -> str:
        return (self._chart_of(play) or {}).get("creator") or ""

    def _selected_ids(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 1).data(Qt.UserRole) for r in rows]

    def add_play(self):
        dlg = ChartPickerDialog(self.state, self)
        if dlg.exec() and dlg.selection():
            ref, mods, acc, misses = dlg.selection()
            self.state.record_plays([(ref, mods, acc, misses)])
            self.refresh()

    def edit_play(self):
        ids = self._selected_ids()
        if len(ids) != 1:
            return
        play = next(p for p in self.state.user.plays() if p["play_id"] == ids[0])
        dlg = EditPlayDialog(self.state, play, self)
        if self.exec_dialog(dlg):
            self.state.user.update_play(ids[0], accuracy=dlg.result_accuracy, mods=dlg.result_mods,
                                        misses=dlg.result_misses)
            self.refresh()

    def exec_dialog(self, dlg) -> bool:            # (tests replace this)
        return bool(dlg.exec())

    def delete_plays(self):
        ids = self._selected_ids()
        if ids and QMessageBox.question(self, "delete plays", f"delete {len(ids)} play(s)?") == QMessageBox.Yes:
            self.state.user.delete_plays(ids)
            self.refresh()

    def recalculate(self):
        def done(info):
            self.main.refresh_all()
            msg = f"skill re-estimated from {info['plays']} plays."
            note = skipped_note(info)
            QMessageBox.information(self, "skill updated", msg + (" " + note if note else ""))

        run_task(self, "updating your skill", lambda p, c: self.state.update_skill(progress=p), done,
                 cancellable=False)


# =============================================================================== my charts
IMPORT_SUFFIXES = (".osu", ".osz")


def dropped_chart_files(mime) -> list[str]:
    """Local .osu / .osz files in drag-and-drop data; a dropped folder adds the ones inside it
    (subfolders too). Other files are ignored."""
    if mime is None or not mime.hasUrls():
        return []
    out = []
    for url in mime.urls():
        if not url.isLocalFile():
            continue
        path = Path(url.toLocalFile())
        if path.is_dir():
            out += sorted(str(f) for f in path.rglob("*") if f.is_file() and f.suffix.lower() in IMPORT_SUFFIXES)
        elif path.is_file() and path.suffix.lower() in IMPORT_SUFFIXES:
            out.append(str(path))
    return list(dict.fromkeys(out))                 # each file once, in order


class ChartsTab(QWidget):
    """Imported charts. .osu / .osz files (or folders with them) can also be dropped onto the tab."""

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.state = main.state
        self.setAcceptDrops(True)
        lay = QVBoxLayout(self)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        box = QGroupBox("mod combinations to compute when importing")
        bl = QVBoxLayout(box)
        self.mods = ModSelector(self.state.user.get("import_mods", DEFAULT_IMPORT_MODS))
        bl.addWidget(self.mods)
        lay.addWidget(box)
        row = QHBoxLayout()
        self.import_btn = QPushButton("import .osu / .osz files…")
        self.delete_btn = QPushButton("delete selected")
        self.recompute_btn = QPushButton("recompute for the installed model")
        self.export_btn = QPushButton("export database…")
        self.merge_btn = QPushButton("import database…")
        for b in (self.import_btn, self.delete_btn, self.recompute_btn):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(self.export_btn)
        row.addWidget(self.merge_btn)
        lay.addLayout(row)
        srow = QHBoxLayout()
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("filter by file hash or words")
        srow.addWidget(QLabel("search"))
        srow.addWidget(self.filter)
        lay.addLayout(srow)
        self.table = _table(["chart", "mapper", "notes", "mods", "file hash", "added"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.table)
        self.import_btn.clicked.connect(lambda _c=False: self.import_charts())
        self.delete_btn.clicked.connect(self.delete_charts)
        self.recompute_btn.clicked.connect(self.recompute)
        self.export_btn.clicked.connect(self.export_db)
        self.merge_btn.clicked.connect(self.merge_db)
        self.filter.textChanged.connect(lambda _t: self.refresh_table())
        self.table.doubleClicked.connect(lambda index: self.edit_mods(index.row()))
        self.table.setToolTip("double-click a chart to add or remove its mod combinations")
        for cb in self.mods.boxes.values():
            cb.toggled.connect(lambda _c: self.state.user.set("import_mods", self.mods.selected()))

    def refresh(self):
        s = self.state
        if not s.importer_manifest:
            msg = "the importer pack isn't installed: download it in the 'downloads & updates' tab to import charts."
        elif s.importer_mismatch:
            msg = "the importer pack belongs to a different model than the ranked charts: download the matching one."
        else:
            msg = ("imported charts are stored in your own chart database and used together with the ranked charts. "
                   "you can also drop .osu / .osz files (or folders with them) here to import them.")
        if s.comp is not None and not s.comp_valid and s.has_base:
            msg += ("\nyour imported charts were computed with a different model and can't be used until they are "
                    "recomputed" + (" (button below)." if s.has_importer else " (needs the matching importer pack)."))
        self.status.setText(msg)
        outdated = s.comp is not None and s.comp.outdated      # stored for the old accuracy-only model
        if outdated:
            msg += "\n(they were stored for the old accuracy-only model; new charts can be imported after recomputing.)"
            self.status.setText(msg)
        self.import_btn.setEnabled(s.has_importer and not outdated)
        self.recompute_btn.setEnabled(s.has_importer and s.comp is not None and not s.comp_valid)
        self.export_btn.setEnabled(s.comp is not None)
        self.merge_btn.setEnabled((s.has_base or s.has_importer) and not outdated)
        self.refresh_table()

    def refresh_table(self):
        db = self.state.comp
        rows = db.search(self.filter.text(), limit=5000) if db else []
        with bulk_fill(self.table):
            self.table.setRowCount(len(rows))
            for i, r in enumerate(rows):
                it = _item(self.state.label(r))
                it.setData(Qt.UserRole, r["chart_id"])
                self.table.setItem(i, 0, it)
                self.table.setItem(i, 1, _item(r.get("creator") or ""))
                self.table.setItem(i, 2, _item(r["n_notes"], align=Qt.AlignCenter))
                self.table.setItem(i, 3, _item(len(db.mods_of(r["chart_id"])), align=Qt.AlignCenter))
                self.table.setItem(i, 4, _item(r["file_md5"]))
                self.table.setItem(i, 5, _item(r["added_at"] or ""))

    # ---- drag and drop
    def dragEnterEvent(self, event):
        if dropped_chart_files(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        files = dropped_chart_files(event.mimeData())
        if not files:
            event.ignore()
            return
        event.acceptProposedAction()
        if not self.import_btn.isEnabled():
            QMessageBox.information(self, "import", self.status.text().split("\n")[0])
            return
        self.import_charts(files)

    def import_charts(self, files: list[str] | None = None):
        """Import charts: from the file dialog, or the given files (drag and drop)."""
        if files is None:
            files, _ = QFileDialog.getOpenFileNames(self, "import charts", "", "osu! charts (*.osu *.osz)")
        if not files:
            return
        mods = self.mods.selected()
        if not mods:
            QMessageBox.warning(self, "import", "select at least one mod combination.")
            return
        db = self.state.ensure_comp()
        model = self.state.model()

        def done(summary):
            self.main.refresh_all()
            lines = [f"{summary.added} chart(s) imported."]
            for r in summary.results:
                if r.status != "added":
                    lines.append(f"{r.source}: {r.message}")
            QMessageBox.information(self, "import", "\n".join(lines[:40]) + ("\n…" if len(lines) > 40 else ""))

        run_task(self, "importing charts",
                 lambda p, c: import_files(files, db, model, mods, progress=p, cancelled=c), done)

    def _selected_ids(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 0).data(Qt.UserRole) for r in rows]

    def exec_dialog(self, dlg) -> bool:            # (tests replace this)
        return bool(dlg.exec())

    def edit_mods(self, row: int):
        item = self.table.item(row, 0)
        db = self.state.comp
        if item is None or db is None:
            return
        cid = item.data(Qt.UserRole)
        info = db.chart(cid) or {}
        can_compute = self.state.has_importer and self.state.comp_valid
        dlg = ChartModsDialog(self.state.label(info), db.mods_of(cid), can_compute, self)
        if not self.exec_dialog(dlg):
            return
        add, remove = dlg.to_add(), dlg.to_remove()
        model = self.state.model() if add else None

        def done(res):
            self.main.refresh_all()

        run_task(self, "updating the chart's mod combinations",
                 lambda p, c: change_chart_mods(db, model, cid, add, remove, progress=p), done,
                 cancellable=False)

    def delete_charts(self):
        ids = self._selected_ids()
        if ids and QMessageBox.question(self, "delete charts", f"delete {len(ids)} chart(s) from your database?\n"
                                        "plays on them stay in your list but are ignored.") == QMessageBox.Yes:
            self.state.comp.delete_charts(ids)
            self.main.refresh_all()

    def recompute(self):
        def done(res):
            ok, failed = res
            self.main.refresh_all()
            QMessageBox.information(self, "recompute", f"{ok} chart(s) recomputed, {failed} failed.")

        run_task(self, "recomputing your charts",
                 lambda p, c: recompute_all(self.state.comp, self.state.model(), progress=p, cancelled=c), done)

    def export_db(self):
        path, _ = QFileDialog.getSaveFileName(self, "export chart database", "my_taiko_charts.sqlite",
                                              "chart database (*.sqlite)")
        if path:
            self.state.comp.commit()
            shutil.copyfile(self.state.comp.path, path)
            QMessageBox.information(self, "export", f"saved {Path(path).name}")

    def merge_db(self):
        path, _ = QFileDialog.getOpenFileName(self, "import chart database", "", "chart database (*.sqlite)")
        if not path:
            return
        db = self.state.ensure_comp()

        def work(p, c):
            return db.merge_from(path, progress=lambda f: p(f, ""))

        def done(res):
            self.main.refresh_all()
            QMessageBox.information(self, "import database", f"{res[0]} chart(s) added, {res[1]} already present.")

        def failed(msg):
            QMessageBox.warning(self, "import database", f"can't import that database: {msg}")

        run_task(self, "importing chart database", work, done, failed, cancellable=False)


# =============================================================================== downloads & updates
class UpdatesTab(QWidget):
    """Installed packages and downloads: a checklist of the core (always needed), one pack per
    mod combination (36; the 8 common ones ticked by default, with quick "common / all / none"
    buttons) and the importer pack (unticked by default).
    "apply" downloads the ticked packs that are missing or outdated and removes the unticked
    ones that are installed."""
    COLS = ["", "package", "installed", "available", "size"]

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.state = main.state
        self.remote = None                       # versions.json of the latest release, after "check"
        lay = QVBoxLayout(self)
        self.installed = QLabel("")
        self.installed.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.installed)
        row = QHBoxLayout()
        self.check_btn = QPushButton("check for updates")
        self.app_btn = QPushButton("open the new app version's page")
        self.app_btn.setEnabled(False)
        row.addWidget(self.check_btn)
        row.addWidget(self.app_btn)
        row.addStretch()
        lay.addLayout(row)
        self.remote_label = QLabel("")
        self.remote_label.setWordWrap(True)
        lay.addWidget(self.remote_label)
        quick = QHBoxLayout()
        quick.addWidget(QLabel("tick mod combinations:"))
        self.common_btn = QPushButton(f"common ({len(packages.COMMON_KINDS)})")
        self.common_btn.setToolTip("NM, HD, HR, DT, HDHR, HDDT, HT and EZ: the most played combinations")
        self.all_btn = QPushButton(f"all ({len(packages.MOD_KINDS)})")
        self.none_btn = QPushButton("none")
        for b in (self.common_btn, self.all_btn, self.none_btn):
            quick.addWidget(b)
        quick.addStretch()
        lay.addLayout(quick)
        self.table = _table(self.COLS, stretch_col=1)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        lay.addWidget(self.table)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        row2 = QHBoxLayout()
        self.apply_btn = QPushButton("download / update selected")
        self.file_btn = QPushButton("install a package from a file…")
        self.old_btn = QPushButton("")
        row2.addWidget(self.apply_btn)
        row2.addWidget(self.file_btn)
        row2.addStretch()
        row2.addWidget(self.old_btn)
        lay.addLayout(row2)
        self.unicode_box = QCheckBox("show titles and artists in their original (Unicode) spelling when a chart has one")
        self.unicode_box.setToolTip("only changes what the app shows; the text copied for osu!'s search box stays in "
                                    "the romanized (ASCII) spelling, which osu!'s search always finds")
        lay.addWidget(self.unicode_box)
        self.check_btn.clicked.connect(self.check)
        self.app_btn.clicked.connect(lambda: packages.open_url(self.remote["app"]["url"]))
        self.apply_btn.clicked.connect(self.apply)
        self.file_btn.clicked.connect(self.install_file)
        self.old_btn.clicked.connect(self.delete_old)
        self.unicode_box.toggled.connect(self.set_unicode)
        self.common_btn.clicked.connect(lambda: self.tick_mods(set(packages.COMMON_KINDS)))
        self.all_btn.clicked.connect(lambda: self.tick_mods(set(packages.MOD_KINDS)))
        self.none_btn.clicked.connect(lambda: self.tick_mods(set()))
        self.table.itemChanged.connect(lambda _it: self.update_summary())
        self._ticks: dict[str, bool] = {}       # the player's choices this session

    # ---- table
    def remote_entries(self) -> dict:
        return packages.remote_packages(self.remote) if self.remote else {}

    def default_tick(self, kind: str) -> bool:
        if kind == packages.CORE:
            return True
        installed = self.state.installed_version(kind) is not None
        if kind == packages.IMPORTER:
            return installed
        # mod packs: the common ones on a fresh install; afterwards, what's installed
        return installed or (self.state.installed_version(packages.CORE) is None and kind in packages.COMMON_KINDS)

    def tick_mods(self, kinds: set):
        """Tick exactly these mod packs (the core and the importer pack keep their ticks)."""
        self.table.blockSignals(True)
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None and it.data(Qt.UserRole) in packages.MOD_KINDS:
                it.setCheckState(Qt.Checked if it.data(Qt.UserRole) in kinds else Qt.Unchecked)
        self.table.blockSignals(False)
        self.update_summary()

    def ticked(self) -> list[str]:
        out = []
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None and it.checkState() == Qt.Checked:
                out.append(it.data(Qt.UserRole))
        return out

    def needs_download(self, kind: str) -> bool:
        ent = self.remote_entries().get(kind)
        if ent is None:
            return False
        mine = self.state.installed_version(kind)
        return (mine is None or mine.get("version") != ent.get("version")
                or mine.get("model_id") != ent.get("model_id") or kind in self.state.unusable_mod_packs
                or (kind == packages.CORE and self.state.star_scale_outdated))

    def installed_text(self, kind: str) -> str:
        mine = self.state.installed_version(kind)
        if mine is None:
            return "not installed"
        if kind in self.state.unusable_mod_packs:
            return f"{mine.get('version')} (doesn't match the core: update it)"
        if kind == packages.IMPORTER and self.state.importer_mismatch:
            return f"{mine.get('version')} (doesn't match the core: update it)"
        if kind == packages.CORE and self.state.star_scale_outdated:
            return f"{mine.get('version')} (older neo ★ scale: download it again)"
        return str(mine.get("version"))

    def fill_table(self):
        remote = self.remote_entries()
        kinds = packages.all_kinds()
        self.table.blockSignals(True)
        self.table.setRowCount(len(kinds))
        for i, kind in enumerate(kinds):
            tick = QTableWidgetItem()
            tick.setData(Qt.UserRole, kind)
            flags = Qt.ItemIsEnabled | Qt.ItemIsUserCheckable
            if kind == packages.CORE:
                flags = Qt.ItemIsUserCheckable                  # always needed: shown ticked, can't untick
                tick.setToolTip("always needed: the list of ranked charts and the skill table")
            tick.setFlags(flags)
            tick.setCheckState(Qt.Checked if self._ticks.get(kind, self.default_tick(kind)) else Qt.Unchecked)
            self.table.setItem(i, 0, tick)
            title = packages.package_title(kind) + ("   · common" if kind in packages.COMMON_KINDS else "")
            self.table.setItem(i, 1, _item(title))
            self.table.setItem(i, 2, _item(self.installed_text(kind)))
            ent = remote.get(kind)
            self.table.setItem(i, 3, _item(ent["version"] if ent else ("-" if self.remote is None else "not offered")))
            self.table.setItem(i, 4, _item(f"{ent['size'] / 2**20:,.0f} MB" if ent else "",
                                           align=Qt.AlignRight | Qt.AlignVCenter))
        self.table.blockSignals(False)
        self.update_summary()

    def plan(self) -> tuple[list[str], list[str]]:
        """(kinds to download, kinds to remove) for the current ticks."""
        ticked = set(self.ticked())
        get = [k for k in packages.all_kinds() if k in ticked and self.needs_download(k)]
        if get and packages.CORE not in get and self.needs_download(packages.CORE):
            get.insert(0, packages.CORE)
        remove = [k for k in packages.all_kinds() if k not in ticked and k != packages.CORE
                  and self.state.installed_version(k) is not None]
        return get, remove

    def update_summary(self):
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None:
                self._ticks[it.data(Qt.UserRole)] = it.checkState() == Qt.Checked
        get, remove = self.plan()
        size = sum(self.remote_entries()[k]["size"] for k in get)
        parts = []
        if get:
            parts.append(f"to download: {len(get)} package{'s' if len(get) != 1 else ''}, {size / 2**20:,.0f} MB")
        if remove:
            parts.append("to remove: " + (", ".join(packages.package_title(k) for k in remove) if len(remove) <= 6
                                          else f"{len(remove)} packages"))
        if not parts:
            parts.append("nothing to change" + ("" if self.remote else " (press 'check for updates' to see what "
                                                                     "can be downloaded)"))
        self.summary.setText("; ".join(parts))
        self.apply_btn.setEnabled(bool(get or remove))

    # ---- refresh / check
    @staticmethod
    def mods_summary(installed: list[int]) -> str:
        if not installed:
            return "none yet"
        if len(installed) == len(packages.MOD_KINDS):
            return f"all {len(installed)}"
        if len(installed) <= 10:
            return ", ".join(mods_label(m) for m in installed)
        return f"{len(installed)} of {len(packages.MOD_KINDS)}"

    def refresh(self):
        s = self.state
        cfg = packages.app_config()
        core = s.core_manifest
        lines = [f"app version: {cfg.get('app_version', '?')}",
                 f"ranked charts: {core['version'] + ' (model ' + core['model_id'] + ')' if core else 'not installed'}"
                 + (f", mod combinations: {self.mods_summary(s.installed_base_mods)}" if core else "")]
        if s.comp is not None:
            lines.append(f"your imported charts: {s.comp.count()} (model {s.comp.model_id or '?'}"
                         f"{'' if s.comp_valid or not s.has_base else ', needs recomputing'})")
        lines.append(f"data folder: {packages.data_dir()}")
        if packages._token():
            tag = packages.test_release()
            lines.append("developer mode: downloading through the GitHub API with OTR_GITHUB_TOKEN"
                         + (f", from test release {tag} (OTR_TEST_RELEASE; drafts too) instead of the latest one"
                            if tag else ""))
        elif packages.test_release_ignored():
            lines.append("OTR_TEST_RELEASE is ignored: it needs OTR_GITHUB_TOKEN too")
        lines.append("")
        lines.append(packages.ATTRIBUTION)
        self.installed.setText("\n".join(lines))
        old = packages.obsolete_packages()
        self.old_btn.setVisible(bool(old))
        if old:
            self.old_btn.setText(f"delete packages of the previous app version "
                                 f"({sum(sz for _, sz in old) / 2**20:,.0f} MB)")
        self.unicode_box.blockSignals(True)
        self.unicode_box.setChecked(s.prefer_unicode)
        self.unicode_box.blockSignals(False)
        self.fill_table()

    def check(self):
        def done(remote):
            self.remote = remote
            app_v = remote.get("app", {}).get("version")
            cur_v = packages.app_config().get("app_version", "0")
            newer_app = app_v and packages.version_tuple(app_v) > packages.version_tuple(cur_v)
            text = f"app: latest {app_v}" + (" (newer than yours)" if newer_app else " (you're up to date)")
            if not self.remote_entries():
                text += "\nthe latest release has no packages for this app version"
            self.remote_label.setText(text)
            self.app_btn.setEnabled(bool(newer_app))
            self.fill_table()

        run_task(self, "checking for updates", lambda p, c: packages.fetch_versions(), done, cancellable=False)

    # ---- actions
    def _confirm_core(self, new_model_id: str | None) -> bool:
        s = self.state
        if s.comp is None or s.comp.count() == 0:
            return True
        if new_model_id is not None and new_model_id == (s.comp.model_id or ""):
            return True
        return QMessageBox.question(
            self, "new model",
            "these ranked charts come from a different model version, so your imported charts will have to be "
            "recomputed with the matching importer pack ('my charts' tab). continue?") == QMessageBox.Yes

    def confirm_remove(self, kinds: list[str]) -> bool:
        names = "\n".join("  " + packages.package_title(k) for k in kinds)
        return QMessageBox.question(self, "remove packages", f"remove these packages from this computer?\n\n{names}"
                                    "\n\nyou can download them again later.") == QMessageBox.Yes

    def apply(self):
        get, remove = self.plan()
        if remove and not self.confirm_remove(remove):
            return
        remote = self.remote_entries()
        if packages.CORE in get and not self._confirm_core(remote[packages.CORE].get("model_id")):
            return
        self.state.release_packages()                # the installed files must be closed to replace them
        for k in remove:
            packages.uninstall(k)
        if not get:
            self._package_done(None)
            return
        items = [(k, remote[k]) for k in get]
        run_task(self, "downloading", lambda p, c: packages.download_packages(items, progress=p, cancelled=c),
                 self._package_done, lambda msg: self._package_failed("downloading", msg))

    def download(self, kind: str):
        """Download one package (offered by the last check)."""
        ent = self.remote_entries()[kind]
        if kind == packages.CORE and not self._confirm_core(ent.get("model_id")):
            return
        self.state.release_packages()
        run_task(self, f"downloading {packages.package_title(kind)}",
                 lambda p, c: packages.download_package(ent, kind, progress=p, cancelled=c),
                 self._package_done, lambda msg: self._package_failed("downloading", msg))

    def install_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "install package", "", "package (*.zip)")
        if not path:
            return
        try:
            kind = packages.zip_kind(path)
        except packages.PackageError as e:
            QMessageBox.warning(self, "install package", str(e))
            return
        if kind == packages.CORE and not self._confirm_core(None):
            return
        self.state.release_packages()
        run_task(self, "installing", lambda p, c: packages.install_zip(path, kind, progress=lambda f: p(f, "")),
                 self._package_done, lambda msg: self._package_failed("installing", msg), cancellable=False)

    def delete_old(self):
        old = packages.obsolete_packages()
        if not old or QMessageBox.question(
                self, "old packages", "delete the packages of the previous app version? this version doesn't use "
                "them.") != QMessageBox.Yes:
            return
        packages.delete_obsolete()
        self.refresh()

    def set_unicode(self, on: bool):
        self.state.set_prefer_unicode(on)
        self.main.refresh_all()
        self.main.recommend.relabel()

    def _package_done(self, _result):
        self.state.reload()
        self.main.refresh_all()
        self.main.after_package_change()

    def _package_failed(self, title, msg):
        self.state.reload()                           # what was installed before is still there
        self.main.refresh_all()
        QMessageBox.warning(self, title, msg)


__all__ = ["RecommendTab", "PlaysTab", "ChartsTab", "UpdatesTab", "COMP_FILE", "ChartDB", "IncompatibleDatabase"]
