"""Validation GUI for systematic human validation of classified tracks.

Source:   https://github.com/maxsitt/insect-detect-post
License:  GNU AGPLv3 (https://choosealicense.com/licenses/agpl-3.0/)
Author:   Maximilian Sittinger (https://github.com/maxsitt)
AI use:   Developed with AI coding assistance, reviewed by the author
Docs:     https://maxsitt.github.io/insect-detect-docs/

Two pages: setup (run, validator, track selection, subsample, sessions) and validation (track
list, crops, track info, verdict form). Changes are saved automatically. A statistics dialog
summarizes the session and exports the tables.

Classes:
    RunLoadWorker: Loads a run (and optionally the taxonomy index) in a background thread.
    SetupPage: First page: pick the run and validator, select and subsample the tracks, start a session.
    MultiExportDialog: Order of several sessions and conflict rule for their validated CSV.
    TrackInfoPanel: Header above the crops: the current track's metadata, prediction and candidate taxa.
    VerdictPanel: Form for the verdict on the current track: one-click actions, flags, taxon per rank, tags, notes.
    ValidationPage: Second page, where tracks are validated: track list, crops, info and verdict panel.
    StatsDialog: Dialog with the session's verdicts, model agreement and accuracy, with CSV export.
    ValidationWindow: Standalone or opened from the processing GUI; switches between both pages.

Functions:
    main(): Standalone entry point ('uv run --no-sync validate').
"""

from __future__ import annotations

import bisect
import html
import logging
import re
import sys
import time
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import polars as pl
import qt_themes
from PySide6.QtCharts import QBarCategoryAxis, QBarSet, QChart, QChartView, QPercentBarSeries, QValueAxis
from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QPoint,
    QSettings,
    QStringListModel,
    Qt,
    QThread,
    QTimer,
    Signal,
    SignalInstance,
    Slot,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QFont,
    QHelpEvent,
    QIcon,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPalette,
    QResizeEvent,
    QShortcut,
    QShowEvent,
    QTextDocumentFragment,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpacerItem,
    QSplitter,
    QStackedWidget,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)
from qt_parameters import (
    BoolParameter,
    ComboParameter,
    FloatParameter,
    MultiComboParameter,
    ParameterForm,
    PathParameter,
    StringParameter,
)

from insectdetect_post.config import FilterTrackingConfig, get_field_constraints
from insectdetect_post.constants import (
    BASE_PATH,
    COLOR_BTN_CANCEL,
    COLOR_BTN_HELP,
    COLOR_BTN_RESET,
    COLOR_BTN_RUN,
    COLOR_BTN_SAVE,
    COLOR_BTN_UPDATE,
    COLOR_BTN_VALIDATE,
    COLOR_ERROR_TEXT_DARK,
    COLOR_ERROR_TEXT_LIGHT,
    COLOR_FLAG_LOW_QUALITY,
    COLOR_FLAG_MULTIPLE_INDIVIDUALS,
    COLOR_FLAG_SAME_INDIVIDUAL,
    COLOR_FLAG_TAG,
    COLOR_GROUP_CLASSIFICATION,
    COLOR_GROUP_METADATA,
    COLOR_GROUP_PROCESSING,
    COLOR_GROUP_VALIDATION,
    COLOR_VERDICT,
    MARK_FLAG_MULTIPLE_INDIVIDUALS,
    SETTING_COLUMN,
    SETTINGS_APP,
    SETTINGS_ORG,
    TRACK_KEY_COLUMNS,
    VALIDATION_MAX_PER_STRATUM_DEFAULT,
    VALIDATION_MIN_PER_STRATUM_DEFAULT,
    VALIDATION_MORPHOSPECIES_MAX_CHARS,
    VALIDATION_NOTES_MAX_CHARS,
    VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS,
    VALIDATION_PLAYBACK_INTERVALS_MS,
    VALIDATION_PROB_BIN_EDGES_DEFAULT,
    VALIDATION_SAME_INDIVIDUAL_OVERLAP_S,
    VALIDATION_SAME_INDIVIDUAL_WINDOW_S,
    VALIDATION_SEED_DEFAULT,
    VALIDATION_SMALL_SAMPLE_TRACKS,
    VALIDATION_TAG_MAX_CHARS,
)
from insectdetect_post.exceptions import RunSearchCancelled, ValidationRunError
from insectdetect_post.gui_utils import (
    active_theme,
    close_on_ctrl_c,
    create_groupbox,
    create_num_param,
    load_theme,
    save_theme,
)
from insectdetect_post.log_utils import close_log_file, configure_logging, open_log_file
from insectdetect_post.pipeline_setup import resolve_and_validate_path
from insectdetect_post.styled_button import StyledButton
from insectdetect_post.update_button import UpdateButton
from insectdetect_post.validation_frames import FrameLocator, open_full_frame
from insectdetect_post.validation_multi import (
    CONFLICT_RULE_COMMON_ANCESTOR,
    CONFLICT_RULE_PRIORITY,
    DIFFERENT_DEPTH,
    DIFFERENT_TAXA,
    FALSE_POSITIVE_DISPUTED,
    VALIDATION_CONFLICTS,
    VerdictSelection,
    add_tracks,
    export_validated_sessions,
    linked_tracks,
    prefill_counts,
    prefill_session,
    prefill_sources,
    select_verdicts,
)
from insectdetect_post.validation_run import TrackKey, ValidationRun
from insectdetect_post.validation_sampling import (
    NONE_LABEL,
    assign_strata,
    available_strata_ranks,
    filter_duration,
    filter_periods,
    filter_prob,
    filter_settings,
    filter_taxa,
    parse_prob_edges,
    period_counts,
    sample_strata,
    setting_counts,
    setting_strata_available,
    small_strata,
    stratum_summary,
)
from insectdetect_post.validation_session import (
    DIFFERENT_TAXA_IN_TRACK,
    DIFFERENT_TAXA_TYPES,
    ID_QUALIFIER_AGG,
    ID_QUALIFIER_INC,
    IMAGE_QUALITY_REASONS,
    MORPHOSPECIES_KEY,
    MULTIPLE_INDIVIDUALS_TYPES,
    VERDICT_TYPES,
    SamplingConfig,
    ValidationSession,
    Verdict,
    allowed_qualifier,
    anchor_of,
    apply_morphospecies_rule,
    delete_session,
    derive_verdict,
    has_qualifier,
    morphospecies_label,
    morphospecies_name,
    normalize_morphospecies,
    normalize_tag,
    parse_links,
    qualifier_mark,
    same_determination,
    same_validator,
    session_files,
    sort_tracks_chronologically,
    source_csv_changed,
    with_link,
    with_qualifier,
    with_tag,
)
from insectdetect_post.validation_stats import (
    INCLUDE_DEFAULT,
    INCLUDE_DIFFERENT_TAXA,
    INCLUDE_LOW_QUALITY,
    INCLUDE_UNCERTAIN,
    agreement_by_rank,
    column_description,
    compare_sessions,
    confusion_pairs,
    effort_summary,
    export_stats,
    is_stratified,
    linked_track_conflicts,
    n_by_other_validators,
    n_different_taxa_in_crops,
    n_different_taxa_in_track,
    n_excludable,
    n_individuals,
    n_low_quality,
    n_uncertain,
    per_taxon_table,
    progress_by_stratum,
    reliability_by_prob_bin,
    sampled_tracks,
    unvalidated_strata,
    validated_in_queue_order,
    verdict_distribution,
    verdict_table,
)
from insectdetect_post.validation_taxonomy import (
    INDET_LABEL,
    VALIDATION_RANKS,
    Lineage,
    TaxonomyIndex,
    rank_index,
    ranks_below,
    ranks_up_to,
)
from insectdetect_post.validation_widgets import (
    FIT,
    GRID_ZOOM_STEPS,
    LINK_GLYPH_NEXT,
    MULTIPLE_INDIVIDUALS_LABELS,
    SINGLE_ZOOM_STEPS,
    VERDICT_LABELS,
    CompactButton,
    CropGridModel,
    CropGridView,
    ElidedLabel,
    GridZoom,
    RowStatus,
    SingleImageView,
    TaxonCombo,
    ThumbnailCache,
    TrackListModel,
    TrackRowDelegate,
    grid_rows_by_track,
)

# Create module-level logger
logger = logging.getLogger(__name__)

# QSettings keys
_SETTINGS_KEY_VALIDATOR = "validation/validator"
_SETTINGS_KEY_LAST_RUN = "validation/last_run_root"
_SETTINGS_KEY_ZOOM = "validation/grid_zoom"  # 'px:<cell>' (reduced to a cell size) or 'x:<k>' (k x pixels)
_SETTINGS_KEY_SINGLE_ZOOM = "validation/single_zoom"  # 'fit' or a factor of SINGLE_ZOOM_STEPS
_SETTINGS_KEY_AUTO_ADVANCE = "validation/auto_advance"
_SETTINGS_KEY_PLAYBACK_MS = "validation/playback_ms"
_SETTINGS_KEY_COMPARE = "validation/compare_strip"
_SETTINGS_KEY_SHOW_ALL = "validation/show_all_tracks"  # show the crops of all tracks of the shown track's individual
_SETTINGS_KEY_SORT = "validation/list_sort"
_SETTINGS_KEY_SORT_REVERSE = "validation/list_sort_reverse"  # sort direction reversed (reset by a sort change)
_SETTINGS_KEY_TAXON_SOURCE = "validation/list_taxon_source"  # TrackListModel.TAXON_SOURCES
_SETTINGS_KEY_TAGS = "validation/tags"  # tag list of the last opened session, ';'-separated in shortcut order

# Window title on the setup page (an open session shows its run, validator and ID instead)
_WINDOW_TITLE = "Insect Detect Post-Processing - Validation"

# Labels of the ranks (capitalized)
_RANK_LABELS = {rank: rank.capitalize() for rank in VALIDATION_RANKS}

# Setup page: delay of the subsample preview after the last parameter change
_PREVIEW_DELAY_MS = 150

# Setup page: start values of the duration filter for runs without their own (the processing defaults)
_TRACK_FILTER_DEFAULTS = FilterTrackingConfig()

# Setup page: start time at the end of a session's file stem (see new_validation_session_id())
_STEM_TIME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})(-\d+)?$")

# Setup page: how the verdicts of a track validated in several sessions differ (multi-session export)
_CONFLICT_LABELS = {DIFFERENT_DEPTH: "different depth", DIFFERENT_TAXA: "different taxa",
                    FALSE_POSITIVE_DISPUTED: "'not an arthropod' disputed"}

# Verdict panel: gap between its three sections
_SECTION_GAP = 12

# Verdict panel: styles of the verdict buttons and of the flag buttons next to their dropdowns
_ACTION_BTN_STYLE = "QPushButton { font-weight: bold; padding: 6px; }"
_FLAG_BTN_STYLE = "QPushButton { font-weight: bold; padding: 3px 6px; }"

# Verdict panel: style of the recent-identification chips
_CHIP_STYLE = "QToolButton { border: 1px solid palette(mid); border-radius: 8px; padding: 3px 8px; }"

# Verdict panel: style of the tag chips (filled while the shown track carries the tag)
_TAG_CHIP_STYLE = (_CHIP_STYLE + f"QToolButton:checked {{ background-color: {COLOR_FLAG_TAG}; "
                   f"border-color: {COLOR_FLAG_TAG}; color: #F5F5F5; }}")

# Verdict panel: tags with a shortcut (Alt+1 ... Alt+9, in tag list order)
_TAG_SHORTCUTS = 9

# Verdict panel: labels of the flag reasons and of the sex buttons
_IMAGE_QUALITY_REASON_LABELS = {
    "blurry": "Blurry", "too_small": "Too small", "partially_visible": "Partially visible",
    "occluded": "Occluded", "other": "Other",
}
_SEX_LABELS = {"female": "♀ female", "male": "♂ male"}

# Verdict panel: button tooltips
_AGREE_TOOLTIP = "The model prediction is correct down to its classification rank"
_BLIND_AGREE_TOOLTIP = ("Not available in blind sessions: it would adopt the model prediction instead of your "
                        "determination")
_LINK_BTN_TOOLTIP = ("This track continues an earlier track of the same individual that the tracker lost and gave a "
                     "new ID. L links the nearest earlier track of your queue, pressing it again removes the track "
                     "from its individual.")
_LINK_NO_CANDIDATE_TOOLTIP = (f"Disabled · no earlier track of your queue ended up to "
                              f"{VALIDATION_SAME_INDIVIDUAL_WINDOW_S:g} s before this one or overlaps it by up to "
                              f"{VALIDATION_SAME_INDIVIDUAL_OVERLAP_S:g} s - select tracks and press L to link them")
# 'Same individual' button (text next to it and tooltip) with several tracks selected
_LINK_BATCH_TEXTS = {
    "link": ("link all selected tracks", "Link the selected tracks in time order as one individual"),
    "unlink": ("remove all selected tracks from their individual(s)",
               "Remove the selected tracks from their individuals; the tracks before and after them stay linked"),
    "none": ("nothing to link", ("Disabled · links need two selected tracks of the same device and recording "
                                 "session (tracks marked 'not an arthropod' don't count)")),
}

# Verdict panel: more children of a parent than this are offered by type-ahead only, not as a dropdown list
_MAX_LISTED_CHILDREN = 3000

# Verdict panel: tooltip of the morphospecies field
_MORPHOSPECIES_TOOLTIP = ("Type a new morphospecies or pick one that was already added for the genus, clear the field "
                          "to remove it. Needs a determined genus, sets the species to 'indet.' and removes "
                          "'inc.' and 'agg.'.")

# Verdict panel: tooltip of a taxon field holding a name that is not in the taxa list
_FREE_TEXT_TOOLTIP = "Not in the taxa list (typed as free text)"

# Track list: labels and tooltips of the filters (TrackListModel.FILTERS)
_FILTER_LABELS = {
    "all": "All", "todo": "To do", "done": "Validated",
    "agree": "Agree", "partial": "Partial", "corrected": "Corrected", "uncertain": "Uncertain (inc.)",
    "indeterminate": "Not determinable", "false_positive": "Not an arthropod",
    "linked": "Same individual", "link_candidates": "Link candidates",
    "multiple": "Multiple individuals", "low_quality": "Low image quality",
    "tagged": "Tagged", "notes": "With notes", "prefilled": "Pre-filled", "added": "Added with individual",
}
_FILTER_TOOLTIPS = {
    "indeterminate": "Not determinable or not assessable tracks",
    "uncertain": "Tracks whose determination is marked as uncertain (inc.), whatever their verdict",
    "linked": "Tracks linked to another track as the same individual",
    "link_candidates": (f"Tracks that could be linked to another track (up to "
                        f"{VALIDATION_SAME_INDIVIDUAL_WINDOW_S:g} s apart or overlapping by up to "
                        f"{VALIDATION_SAME_INDIVIDUAL_OVERLAP_S:g} s)"),
    "multiple": "Tracks flagged as showing more than one individual",
    "tagged": "Tracks with at least one tag; search a tag to find its tracks",
    "notes": "Tracks with notes; search a word to find a note",
    "prefilled": "Tracks whose validation was pre-filled from an earlier session",
    "added": ("Tracks added after the sample because a linked individual was cut by it; "
              "the statistics leave them out"),
}
# Track list: first filter of each group after the first, separated by a line in the drop-down
_FILTER_GROUP_STARTS = frozenset({"agree", "linked", "multiple", "tagged"})

# Track list: labels and tooltips of the sort modes (TrackListModel.SORTS)
_SORT_LABELS = {
    "chrono": "Chronological (per device)", "setting": "Camera setting (chronological)",
    "taxonomy": "Taxonomy (class to species)",
    "prob": "Weighted probability", "det_conf": "Mean detection confidence", "duration": "Track duration",
    "queue": "Sampling order (shuffled)",
}
_SORT_TOOLTIPS = {
    "chrono": "All tracks of one camera in time order, then the next camera",
    "setting": "Grouped by camera setting (A-Z), chronological per device within each setting",
    "taxonomy": "Related taxa grouped from class to species, highest probability first within a taxon",
    "prob": "Weighted prediction probability of the track",
    "det_conf": "Mean detection confidence of the track's crops",
    "duration": "Time from the first to the last detection/crop of the track",
    "queue": ("The random order of the sample. Validating in this order keeps the estimates unbiased while the "
              "session is incomplete"),
}

# Track list: order of each sort mode in its natural and its reversed direction (None = not reversible)
_SORT_DIRECTIONS: dict[str, tuple[str, str | None]] = {
    "chrono": ("earliest first", "latest first"),
    "setting": ("settings A-Z, earliest first", "settings Z-A, latest first"),
    "taxonomy": ("A-Z, highest probability first", "Z-A, lowest probability first"),
    **dict.fromkeys(TrackListModel.NUMERIC_SORTS, ("highest first", "lowest first")),
    "queue": ("sampling order", None),
}

# Track list: row fields of the numeric sorts that come from a column of the final CSV
_SORT_COLUMNS = {"det_conf": "det_conf_mean", "duration": "duration_s"}

# Crops of the next track decoded in advance
_PREFETCH_NEXT_CROPS = 60

# Comparison strip: cell side (px)
_COMPARE_CELL = 96

# Comparison strip: tracks of the same predicted taxon (most confident first)
_COMPARE_SAME_TAXON_MAX = 10

# Crop grid with 'Show all tracks': alpha of the link color tinting the shown track's crops
_SHOWN_TRACK_TINT_ALPHA = 60

# Delay before a changed verdict is written to disk
_AUTOSAVE_DELAY_MS = 500

# Default display duration (ms) for an action message
_MESSAGE_DURATION_MS_DEFAULT = 6000

# Delay of the auto-advance after a one-click verdict, so the verdict is seen
_AUTO_ADVANCE_DELAY_MS = 120

# Delay of the guidelines on a session's first start, so the page is shown first
_GUIDELINES_DELAY_MS = 300

# Batches larger than this ask for confirmation (validated tracks a batch would change are listed whatever its size)
_BATCH_CONFIRM_THRESHOLD = 25

# Batch confirmations: number of entries listed by name, the rest counted ('... and n more')
_BATCH_CONFIRM_LISTED = 10

# One-click batch actions that set a determination: changing the one of a validated track asks first
_DETERMINING_BATCH_ACTIONS = frozenset({"agree_down_to", "apply_lineage", "indet", "false_positive"})

# Help: block margins (QTextDocument supports only a CSS subset), guidelines and shortcuts
_HELP_CSS = """
h2 { font-size: 13pt; margin-top: 22px; margin-bottom: 2px; }
h3 { font-size: 11pt; margin-top: 18px; margin-bottom: 2px; }
p { margin-top: 2px; margin-bottom: 10px; line-height: 130%; }
li { margin-bottom: 7px; line-height: 130%; }
td { padding-bottom: 6px; }
"""

_GUIDELINES_HTML = f"""
<h2>How to validate</h2>
<p>A <b>track</b> is one individual followed over several images. You judge the whole track at once: look at its
crops, then confirm or correct the model&rsquo;s prediction. The prediction is never overwritten - your validation
is stored next to it. Everything is saved automatically: close the window at any time and
resume the session from the setup page.</p>

<h3>The window</h3>
<ul>
<li><b>Left: the track list.</b> Each row shows the status, device (D1 &hellip;), recording session (S &hellip;),
track ID and the prediction with its weighted probability. Status: &#9675; to do, &#10003; agree, &#9680; partial,
&#9998; corrected, &#10005; not an arthropod, ? not determinable (not assessable if &#9662; or &#8258; for different
taxa follows).
After it, &#8258; marks multiple individuals and &#9662; low image quality. After the ID, &#8625;&times;n marks
the first track of an individual with n tracks and &#8627;140 a track continuing the individual that starts with
ID 140.</li>
<li><b>Center: the track.</b> Track info and the <i>Model prediction</i> shown above the crops viewer. The name
of the predicted taxon (and candidates) is the raw BioCLIP 2 output, the lineage below it and the determination
dropdowns use the accepted GBIF species name (Catalogue of Life), so a synonym predicted by the model counts as
its accepted species. Your determination is compared with this name.
The weighted probability is the mean probability, lowered when only some of the crops were predicted as this taxon.
<i>1st choice in n / m crops</i> says how often it was the model&rsquo;s best guess (top-1). The candidates below
list the alternatives. Click a crop to show its own prediction at the bottom, double-click it for single view.
<i>Compare with similar tracks</i> shows one crop of each related track, including the same linked individual,
earlier tracks that could be linked, and tracks of your queue with the same prediction.</li>
<li><b>Right: your validation</b> - quick verdicts, the determination per rank, sex, qualifiers, flags, tags and
notes.</li>
<li><b>Top:</b> progress, <i>Statistics</i>, <i>Export validated CSV</i>, this help and <i>Back to setup</i>.</li>
</ul>

<h3>For every track</h3>
<ol>
<li><b>Look at the crops</b> - double-click one for the large view, <b>Space</b> plays the track.</li>
<li><b>Give a verdict:</b> agree (down to a rank), correct the taxon, or mark the track as not an arthropod
or not determinable.</li>
<li><b>Add sex, qualifiers, flags, tags or a note</b> where they apply (details below).</li>
<li><b>Move on</b> with <b>Enter</b> (next track without a verdict) or <b>PgDn</b>.</li>
</ol>

<h3>Verdicts</h3>
<p>Your <b>validation</b> of a track is everything you record for it; a track counts as validated once it has a
verdict. Its <b>determination</b> is the taxon you enter per rank, with sex and qualifiers. Your <b>verdict</b>
follows from what you enter: <i>agree</i>, <i>partial</i> (agree, determined to a higher rank only),
<i>corrected</i> (a taxon differs from the prediction), <i>not an arthropod</i>, <i>not determinable</i> or
<i>not assessable</i> (not determinable because of low image quality or different taxa).</p>
<table cellpadding="4" cellspacing="0" width="100%">
<tr><td width="26%"><b>Agree (A)</b></td>
<td>The prediction is correct down to the rank this run was classified to. <i>Agree</i> and the rank buttons
below it are disabled in blind sessions.</td></tr>
<tr><td><b>Agree down to a rank (1 - 4)</b></td>
<td>The small buttons below <i>Agree</i>: correct down to this rank, the ranks below become <i>indet.</i> (not
determinable from the images) - e.g. &ldquo;certainly Syrphidae, genus unclear&rdquo;.</td></tr>
<tr><td><b>Correct a rank</b></td>
<td>Pick or type the taxon: higher ranks are filled in, lower ranks are reset. With the genus set, the species
field accepts the epithet alone (&ldquo;balteatus&rdquo;). Taxa missing from the list can be typed in. The
<b>?</b> next to a rank sets it and all lower ranks to <i>indet.</i>, click it again to restore the model&rsquo;s
name. <i>Recent</i> applies a taxon you used before with one click, <b>D</b> the leftmost one.</td></tr>
<tr><td><b>Morphospecies</b></td>
<td>A species you can tell apart in the images but cannot name, e.g. a color form of <i>Bombus</i> sp. With the
genus determined, type a new morphospecies name (e.g. &ldquo;red-tailed&rdquo;) or pick an existing one of this
genus: the species becomes <i>indet.</i> and the track reads &ldquo;<i>Bombus</i> sp. red-tailed&rdquo;.
Clear the field to remove it from the track. <b>&#10000;</b> lists every morphospecies of this session with its
tracks: rename one on all of them (an existing name of the genus merges both) or delete it from the list and its
tracks (genus is kept, species stays <i>indet.</i>). A new session of the run starts with the
morphospecies of its most recently changed session, and pre-filling adds those of the source sessions: if
several validators work on a run, agree on the names.</td></tr>
<tr><td><b>Not an arthropod (F)</b></td>
<td>A false detection: background, plant part, shadow. Press again to take it back.</td></tr>
<tr><td><b>Not determinable (U)</b></td>
<td>An arthropod, but no rank can be determined. Press again to take it back.</td></tr>
<tr><td><b>Reset (Ctrl+R)</b></td>
<td>Discard the whole validation of the track - verdict, determination (with sex and qualifiers), links,
flags, tags and notes - and start again from the prediction. The track leaves its individual while the tracks before and
after it stay linked.</td></tr>
</table>

<h3>Sex, qualifiers, flags, tags and notes</h3>
<p>These describe the determination or the track. On their own they do not validate a track:
it stays <i>To do</i> until you give a verdict.</p>
<table cellpadding="4" cellspacing="0" width="100%">
<tr><td><b>&#9792; female / &#9794; male</b></td>
<td>Optionally record the sex when it is clearly visible.</td></tr>
<tr><td width="26%"><b>inc. - uncertain (I)</b></td>
<td>The characteristic features are visible, but you are not certain of the name (written &ldquo;<i>Eristalis
tenax</i> sp. inc.&rdquo;). The statistics can leave uncertain determinations out. If the features of a rank are
not visible at all, set it to <i>indet.</i> with its <b>?</b> instead.</td></tr>
<tr><td><b>agg. - aggregate (G)</b></td>
<td>A group of closely related species that images cannot separate: enter the species the aggregate is named
after and set <i>agg.</i> (written &ldquo;<i>Bombus lucorum</i> agg.&rdquo;). Only with a species entered; the
species is then not compared with the model, the ranks above it are.</td></tr>
<tr><td><b>Same individual (L)</b></td>
<td>The track continues an earlier track of the same individual that the tracker lost and gave a new ID.
<b>L</b> links it to the nearest earlier track of your queue that ended up to
{VALIDATION_SAME_INDIVIDUAL_WINDOW_S:g} s before it or overlaps it by up to {VALIDATION_SAME_INDIVIDUAL_OVERLAP_S:g} s.
The button is filled while the track belongs to an individual, and <b>L</b> then removes it from the individual:
the tracks before and after it stay linked. To link several tracks at once or tracks further apart, select them
and press <b>L</b> (see <i>Batch</i> below). Tracks marked as <i>Not an arthropod</i> cannot be linked.</td></tr>
<tr><td><b>Linked tracks</b></td>
<td>Linked tracks share an <i>individual_id</i> in the export. Their determinations are not copied automatically:
<i>Copy determination</i> below <i>Same individual</i> writes taxon, sex and qualifiers of the shown track to the
other tracks of its individual. <i>Show all tracks</i> next to it shows the crops of every track of the
individual, each track in its own rows, to check the links. <i>Recent</i> first shows the taxa of the individual&rsquo;s
other tracks (&larr; ID n). In chronological order, tracks that could be linked
to the shown track are highlighted in blue; the tracks of its individual are marked with a blue bar on the
left.</td></tr>
<tr><td><b>Multiple individuals (M)</b></td>
<td>More than one arthropod. <i>In crops</i>: several individuals inside the single crops; <i>in track</i>:
one individual per crop, but the crops of the track show different taxa (a tracking error). <i>Same taxon in
crops</i>: determine as usual. <i>Different taxa in crops</i> or <i>in track</i>: determine the majority or set
<i>indet.</i>. The model had no single target, so tracks with different taxa are left out of the accuracy and precision
statistics by default.</td></tr>
<tr><td><b>Low image quality (Q)</b></td>
<td>Blurry, too small, partially visible or occluded (choose the main reason next to it). Determine what you can see,
but such tracks are left out of the accuracy and precision statistics by default.</td></tr>
<tr><td><b>Tags (Alt+1 - {_TAG_SHORTCUTS})</b></td>
<td>Your own labels for what you mark often, e.g. &ldquo;on flower&rdquo;.
<b>+</b> adds a tag (at most {VALIDATION_TAG_MAX_CHARS} characters) to the list, a click on a tag sets or removes
it on the track, <b>Alt+1</b> to <b>Alt+{_TAG_SHORTCUTS}</b> toggle the first {_TAG_SHORTCUTS} tags. Right-click a
tag to move it (this changes its number) or to delete it. The tags belong to the session: a new session of the run
starts with the tags of its most recently changed session, so everyone validating it uses the same ones.
Pre-filling adds only the tags of pre-filled tracks. Tracks marked as <i>Not an arthropod</i> keep their
tags.</td></tr>
<tr><td><b>Notes</b></td>
<td>One short line (at most {VALIDATION_NOTES_MAX_CHARS} characters) for what the fields do not cover,
e.g. &ldquo;mating pair&rdquo; or &ldquo;pollen on the legs&rdquo;.</td></tr>
</table>

<h3>Working through many tracks</h3>
<ul>
<li><b>Filter and sort</b> the list, e.g. only <i>To do</i> or <i>Low image quality</i> tracks, sorted by predicted
taxon, probability or camera setting. The default chronological order keeps neighboring tracks of a device
together, which helps to spot the same individual. <i>Link candidates</i> shows only tracks that could be
linked to another track. <i>Determination</i> (above the list) shows, sorts and searches the validated tracks
by your determination instead of the prediction.</li>
<li><b>Search</b> for what a row shows: <i>ID 140</i>, <i>S3</i>, <i>D1</i> or part of a taxon name at any rank
(<i>Syrphidae</i> finds all predicted hoverflies), a tag or a note. IDs match as a whole (<i>S1</i> does not
find S12), a track ID also finds the tracks of the individual starting with it, and all terms must match
(<i>D1 S3</i>).</li>
<li><b>Batch:</b> select several tracks in the list with Ctrl / Shift + click or all with Ctrl+A.
The buttons and their shortcuts then apply to each of them: <i>Agree</i> and the rank buttons (each
track&rsquo;s own prediction is confirmed), <i>Recent</i>, <i>Not an arthropod</i>, <i>Not determinable</i>, the
flags, the tags and <i>Reset</i>. What you type or pick in the determination fields, sex, qualifiers and notes only
changes the shown track: <i>Copy determination</i> below the qualifiers writes its taxon, sex and qualifiers to the
other selected tracks, which keep their own flags, tags, notes and links. If a batch would change the determination
of a track you already validated, it lists these tracks first: apply it to all or only to the others. Select tracks
and press <b>L</b> to link them in time order as one individual. If tracks are more than
{VALIDATION_SAME_INDIVIDUAL_WINDOW_S:g} s apart or overlap by more than {VALIDATION_SAME_INDIVIDUAL_OVERLAP_S:g} s,
you are asked whether to link all of them or only those within this window. Once they are one individual,
<b>L</b> removes the selected tracks from their individuals.</li>
<li><b>Auto-advance</b>: jump to the next track without a verdict right after a one-click verdict.</li>
</ul>

<h3>Results</h3>
<p><i>Statistics</i> compares the model&rsquo;s predictions with your determinations - accuracy per rank and per
probability range, precision per predicted taxon - and exports the tables as CSV files. Its <i>Data checks</i>
tab lists individuals whose linked tracks have different determinations: check them before you export.
<i>Export validated CSV</i> writes one CSV with every track of the run, your validations, and one combined taxon
per track for further analysis: your determination for a validated track, none for a track marked as not an
arthropod, otherwise the model prediction. Tracks added with
their individual (filter <i>Added with individual</i>) are exported, but the statistics leave them out: they are
not part of the sample. A determination
pre-filled from another validator stays theirs until you change it (notes, tags, flags and links don&rsquo;t
count). A track pre-filled without a verdict becomes yours with your first verdict. The comparison with other
sessions only counts your own determinations and leaves out tracks whose validation you took over from the other session
by pre-filling, also once changed.</p>
"""

_SHORTCUTS_HTML = f"""
<h2>Keyboard shortcuts</h2>
<p><b>PgDn</b> and <b>PgUp</b> move between tracks, <b>Enter</b> jumps to the next unvalidated one. The arrow
keys stay inside the current track: they move between its crops.</p>

<h3>Tracks</h3>
<table cellpadding="4" cellspacing="0" width="100%">
<tr><td width="26%"><b>PgDn / PgUp</b></td>
<td>Next / previous track (also <b>Ctrl+Right / Ctrl+Left</b>, except while typing in a text field)</td></tr>
<tr><td><b>Enter</b></td>
<td>Next track without a verdict (in a taxon field it first confirms a changed name)</td></tr>
<tr><td><b>Ctrl+A</b> in the track list</td>
<td>Select all shown tracks (batch); Ctrl / Shift + click select single tracks or a range</td></tr>
<tr><td><b>Ctrl+F</b></td><td>Search the track list by ID, taxon, tag or note</td></tr>
<tr><td><b>Ctrl+L</b></td><td>Collapse / restore the track list</td></tr>
</table>

<h3>Validation</h3>
<table cellpadding="4" cellspacing="0" width="100%">
<tr><td width="26%"><b>A</b></td><td>Agree with the model prediction</td></tr>
<tr><td><b>1 - 4</b></td><td>Agree down to class / order / family / genus</td></tr>
<tr><td><b>D</b></td><td>Apply the leftmost <i>Recent</i> taxon</td></tr>
<tr><td><b>F</b> / <b>U</b></td><td>Toggle not an arthropod / not determinable</td></tr>
<tr><td><b>I</b> / <b>G</b></td><td>Toggle uncertain (inc.) / aggregate (agg.)</td></tr>
<tr><td><b>L</b></td><td>Link to the nearest earlier track (on a linked track: remove it from its individual)</td></tr>
<tr><td><b>M</b> / <b>Q</b></td><td>Toggle multiple individuals / low image quality</td></tr>
<tr><td><b>Alt+1 - {_TAG_SHORTCUTS}</b></td><td>Toggle the first {_TAG_SHORTCUTS} tags</td></tr>
<tr><td><b>Ctrl+R</b></td><td>Discard everything recorded for the track and start again from the prediction</td></tr>
<tr><td><b>Esc</b> in a taxon field</td><td>Undo the typing</td></tr>
<tr><td><b>Ctrl+S</b></td><td>Save now (saving is automatic as well)</td></tr>
</table>

<h3>Crops of the current track</h3>
<table cellpadding="4" cellspacing="0" width="100%">
<tr><td width="26%"><b>Double-click</b> a crop</td>
<td>Open the large single view; <b>Esc</b> returns to the grid (or use the <i>Grid</i> / <i>Single</i>
buttons)</td></tr>
<tr><td><b>Left / Right</b>, wheel</td>
<td>Previous / next crop in the single view; drag to move a magnified crop</td></tr>
<tr><td><b>+ / -</b>, <b>Ctrl+wheel</b></td>
<td>Zoom the grid or the single view (crops are enlarged in whole pixel steps)</td></tr>
<tr><td><b>Ctrl+0</b> / <b>Ctrl+9</b></td>
<td>Single view at 1:1 (one image pixel per screen pixel) / as large as fits</td></tr>
<tr><td><b>Space</b></td><td>Play / pause the crops of the track (switches to the single view)</td></tr>
<tr><td><b>O</b></td>
<td>Full frame of the selected crop (the run's overlay if saved, otherwise the original source image), its
bounding box drawn thicker;
<b>Left / Right</b> or the wheel step through the crops, <b>Ctrl+wheel</b> or <b>+ / -</b> zoom (kept while
stepping), drag to move, double-click or <b>Ctrl+0</b> / <b>Ctrl+9</b> for 1:1 / fit, <b>Space</b> plays the
frames, <b>Esc</b> or <b>O</b> close</td></tr>
</table>

<h3>Window</h3>
<table cellpadding="4" cellspacing="0" width="100%">
<tr><td width="26%"><b>F1</b></td><td>This help</td></tr>
</table>
"""

# Statistics dialog: labels of the verdict distribution's categories (verdict types and flags, see verdict_table())
_CATEGORY_LABELS = {
    **VERDICT_LABELS, "uncertain": "Uncertain (inc.)", "aggregate": "Aggregate (agg.)",
    "linked": "Linked as the same individual", **MULTIPLE_INDIVIDUALS_LABELS,
    DIFFERENT_TAXA_IN_TRACK: f"{MULTIPLE_INDIVIDUALS_LABELS[DIFFERENT_TAXA_IN_TRACK]} (tracking error)",
    "low_quality": "Low image quality",
}

# Statistics dialog: items of the 'Include' selection (value -> label, tooltip)
_STATS_INCLUDE_ITEMS = {
    INCLUDE_UNCERTAIN: ("Uncertain (inc.)", ("Determinations marked as uncertain (inc.). Left out, they drop only "
                                             "their deepest determined rank, the ranks above still count.")),
    INCLUDE_LOW_QUALITY: ("Low image quality", "Determinations of tracks flagged as low image quality"),
    INCLUDE_DIFFERENT_TAXA: ("Different taxa", ("Determinations of tracks flagged as showing different taxa, in the "
                                                "crops or along the track (multiple individuals of the same taxon "
                                                "always count)")),
}

# Statistics dialog: the exported table each table shows (its header tooltips, see column_description())
_STATS_TABLE_EXPORTS = {
    "strata": "progress_by_stratum", "verdicts": "verdict_distribution", "agreement": "agreement_by_rank",
    "reliability": "reliability_by_prob_bin", "taxa": "per_taxon", "confusions": "confusion_pairs",
    "linked": "linked_track_conflicts", "validators": "other_sessions",
}

# Statistics dialog: header tooltips of the dialog's own columns, by table
_STATS_TABLE_TIPS = {
    "strata": {"n_agree": "Validated tracks of this stratum the validator confirmed",
               "n_partial": "Tracks confirmed only down to a rank above the one the run was classified to",
               "n_corrected": "Tracks the validator determined as another taxon",
               "share_agree": "Share of the validated tracks of this stratum the validator confirmed"},
    "verdicts": {"category": "Verdict type or flag; a track has one verdict type and any number of flags",
                 "share": "Share of the validated tracks"},
}


class RunLoadWorker(QObject):
    """Loads a run (and optionally the taxonomy index) in a background thread.

    Signals:
        status(str): Step without measurable progress.
        download_progress(int, str): Taxonomy file download, percent and status text.
        finished(object): '(ValidationRun, TaxonomyIndex | None)'.
        error(str): Error message.
    """
    status = Signal(str)
    download_progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, run_root: Path, load_taxonomy: bool, allow_download: bool) -> None:
        """Initialize the worker.

        Args:
            run_root: Run directory (or a directory above a single run).
            load_taxonomy: Also build the taxonomy index.
            allow_download: Download the taxonomy file if it is missing.
        """
        super().__init__()
        self._run_root = run_root
        self._load_taxonomy = load_taxonomy
        self._allow_download = allow_download
        self._cancelled = False

    def cancel(self) -> None:
        """Stop the search for the run."""
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        try:
            run = ValidationRun.open(self._run_root, should_stop=lambda: self._cancelled)
            taxonomy: TaxonomyIndex | None = None
            if self._load_taxonomy:
                if TaxonomyIndex.mapping_file_available() or self._allow_download:
                    TaxonomyIndex.ensure_mapping_file(
                        lambda current, total, message: self.download_progress.emit(
                            int(100 * current / max(total, 1)), message)
                    )
                    self.status.emit("Loading taxonomy list...")
                    taxonomy = TaxonomyIndex.from_species_mapping()
                else:
                    taxonomy = TaxonomyIndex()
            self.finished.emit((run, taxonomy))
        except RunSearchCancelled:
            logger.debug("Search for a run in '%s' cancelled", self._run_root)
        except ValidationRunError as e:
            self.error.emit(str(e))
        except Exception as e:
            logger.exception("Loading run failed")
            self.error.emit(f"Loading failed: {e}")


class SetupPage(QWidget):
    """First page: pick the run and validator, select and subsample the tracks, then start or resume a session.

    Signals:
        session_ready(object): New or resumed 'ValidationSession'.
        session_deleted(object): 'Path' of the deleted session's CSV.
        theme_changed(str): Selected theme.
    """
    session_ready = Signal(object)
    session_deleted = Signal(object)
    theme_changed = Signal(str)

    def __init__(self, standalone: bool = False, parent: QWidget | None = None) -> None:
        """Initialize the setup page.

        Args:
            standalone: Started on its own, not from the processing GUI (shows the update button).
            parent: Parent widget.
        """
        super().__init__(parent)
        self.standalone = standalone
        self.update_btn: UpdateButton | None = None
        self.run: ValidationRun | None = None
        self.taxonomy: TaxonomyIndex | None = None
        self._setting_counts = setting_counts(pl.DataFrame())
        self._sessions: dict[int, dict[str, Any]] = {}
        self._prefill_loaded: dict[str, ValidationSession] = {}
        self._prefill_selection: tuple[tuple[str, ...], VerdictSelection] | None = None
        self._preview_keys: list[TrackKey] = []
        self._start_problem = ""
        self._install_locked = False
        self._summary_error: str | None = None
        self._thread: QThread | None = None
        self._worker: RunLoadWorker | None = None
        self._updating = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(_PREVIEW_DELAY_MS)
        self._preview_timer.timeout.connect(self._update_preview)
        self._create_ui()
        self._restore_settings()
        self._update_start_state()

    def _create_ui(self) -> None:
        """Build the boxes of the setup page and connect their signals."""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll, 1)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Data
        self.data_form = ParameterForm("data")
        self.data_form.set_flat(True)
        self.run_param = PathParameter("run_root")
        self.run_param.set_label("Run Directory:")
        self.run_param.set_method(PathParameter.Method.EXISTING_DIR)
        self.run_param.setToolTip("Output directory of a post-processing run "
                                  "(data_processed/<timestamp>_<source>_processed)")
        self.data_form.add_parameter(self.run_param)
        self.validator_param = StringParameter("validator")
        self.validator_param.set_label("Validator:")
        self.validator_param.set_placeholder("Your name or initials (used for the result files)")
        self.data_form.add_parameter(self.validator_param)
        self.blind_param = BoolParameter("blind")
        self.blind_param.set_label("Blind determination:")
        self.blind_param.setToolTip("Hide the model prediction until you have entered a determination for a track; "
                                    "Agree and the rank buttons stay disabled")
        self.data_form.add_parameter(self.blind_param)
        self.summary_label = QLabel("Select a run directory.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        self.data_form.add_widget(self.summary_label, column=1, column_span=2)
        taxonomy_row = QHBoxLayout()
        self.download_btn = StyledButton("Download taxonomy list", COLOR_BTN_UPDATE)
        self.download_btn.setToolTip("All arthropod species of the BioCLIP Tree of Life, mapped to GBIF names, for "
                                     "the taxon dropdowns. Without it, only taxa predicted in this run are listed.")
        self.download_btn.setVisible(False)
        self.download_btn.clicked.connect(self._download_taxonomy)
        taxonomy_row.addWidget(self.download_btn, 0)
        self.taxonomy_label = QLabel("")
        self.taxonomy_label.setWordWrap(True)
        taxonomy_row.addWidget(self.taxonomy_label, 1)
        self.data_form.add_layout(taxonomy_row, column=1, column_span=2)
        self.load_progress = QProgressBar()
        self.load_progress.setVisible(False)
        self.data_form.add_widget(self.load_progress, column=1, column_span=2)
        layout.addWidget(create_groupbox("Processed data", COLOR_GROUP_PROCESSING, self.data_form))

        # Sessions
        sessions_widget = QWidget()
        sessions_layout = QVBoxLayout(sessions_widget)
        sessions_layout.setContentsMargins(6, 6, 6, 6)
        self.sessions_table = QTableWidget(0, 7)
        self.sessions_table.setHorizontalHeaderLabels(
            ["Validator", "Started", "Last update", "Validated / tracks", "Selection", "Subsample", "Pre-filled from"]
        )
        for col in (0, 1, 2, 3, 6):
            self.sessions_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        for col in (4, 5):  # the Selection and Subsample columns share the remaining width
            self.sessions_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
            _header_item(self.sessions_table, col).setTextAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.sessions_table.verticalHeader().setVisible(False)
        self.sessions_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        # Several sessions for deleting and the validated CSV, resume and the settings need exactly one
        self.sessions_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.sessions_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sessions_table.setMaximumHeight(140)
        self.sessions_table.itemDoubleClicked.connect(lambda _: self._resume_selected())
        sessions_layout.addWidget(self.sessions_table)
        sessions_buttons = QHBoxLayout()
        self.resume_btn = StyledButton("Resume session", COLOR_BTN_VALIDATE)
        self.resume_btn.clicked.connect(self._resume_selected)
        sessions_buttons.addWidget(self.resume_btn)
        self.copy_settings_btn = StyledButton("Copy settings", COLOR_BTN_UPDATE)
        self.copy_settings_btn.setToolTip("Copy the selection, subsample and blind mode of the selected session "
                                          "into the boxes below, to start a new session with the same settings")
        self.copy_settings_btn.clicked.connect(self._copy_settings)
        sessions_buttons.addWidget(self.copy_settings_btn)
        self.export_sessions_btn = StyledButton("Export validated CSV", COLOR_BTN_RUN)
        self.export_sessions_btn.setToolTip(
            "Write the validated CSV of the selected session (as on the validation page), or one validated CSV of "
            "several sessions (select them with Ctrl- or Shift-click). For tracks validated in several sessions "
            "you choose the rule (priority by session order, or lowest common ancestor)")
        self.export_sessions_btn.clicked.connect(self._export_sessions)
        self.export_sessions_btn.setEnabled(False)
        sessions_buttons.addWidget(self.export_sessions_btn)
        self.delete_btn = StyledButton("Delete selected sessions", COLOR_BTN_CANCEL)
        self.delete_btn.setToolTip("Remove the selected sessions with their validations, history and exported "
                                   "statistics (validated exports in the metadata directory are kept)")
        self.delete_btn.clicked.connect(self._delete_selected)
        sessions_buttons.addWidget(self.delete_btn)
        sessions_buttons.addStretch()
        self.sessions_hint = QLabel("No sessions yet for this run.")
        sessions_buttons.addWidget(self.sessions_hint)
        sessions_layout.addLayout(sessions_buttons)
        self.session_buttons = (self.resume_btn, self.copy_settings_btn)  # exactly one session
        for button in (*self.session_buttons, self.delete_btn):
            button.setEnabled(False)
        self.sessions_table.itemSelectionChanged.connect(self._update_session_buttons)
        self.sessions_box = create_groupbox(
            "Existing sessions", COLOR_GROUP_METADATA, sessions_widget  # type: ignore[arg-type]
        )
        layout.addWidget(self.sessions_box)

        # Track selection
        self.filter_form = ParameterForm("filter")
        self.filter_form.set_flat(True)
        lo, hi = _duration_constraints("min_dur_s")
        self.min_duration_param = cast(FloatParameter, create_num_param(
            "min_duration_s", "Min. duration (s)", lo, hi, _TRACK_FILTER_DEFAULTS.min_dur_s,
            param_type="float", slider_max=60, decimals=1))
        self.filter_form.add_parameter(self.min_duration_param, checkable=True)
        self.min_duration_check = self.filter_form.widgets()["min_duration_s_enabled"]
        lo, hi = _duration_constraints("max_dur_s")
        self.max_duration_param = cast(FloatParameter, create_num_param(
            "max_duration_s", "Max. duration (s)", lo, hi, _TRACK_FILTER_DEFAULTS.max_dur_s,
            param_type="float", slider_max=6000, decimals=1))
        self.filter_form.add_parameter(self.max_duration_param, checkable=True)
        self.max_duration_check = self.filter_form.widgets()["max_duration_s_enabled"]
        self.min_prob_param = cast(FloatParameter, create_num_param(
            "min_prob_weighted", "Min. probability", 0, 1, _TRACK_FILTER_DEFAULTS.min_pred_prob_weighted,
            param_type="float", decimals=2))
        self.filter_form.add_parameter(self.min_prob_param, checkable=True)
        self.min_prob_check = self.filter_form.widgets()["min_prob_weighted_enabled"]
        self.max_prob_param = cast(FloatParameter, create_num_param(
            "max_prob_weighted", "Max. probability", 0, 1, 1.0, param_type="float", decimals=2))
        self.filter_form.add_parameter(self.max_prob_param, checkable=True)
        self.max_prob_check = self.filter_form.widgets()["max_prob_weighted_enabled"]
        range_params = (self.min_duration_param, self.max_duration_param, self.min_prob_param, self.max_prob_param)
        field_width = max(p.line.sizeHint().width() for p in range_params)
        for number_param in range_params:
            number_param.line.setFixedWidth(field_width)
        self._set_range_tooltips(None)
        self.settings_values_param = MultiComboParameter[str]("setting_values")
        self.settings_values_param.combo.set_maximum_display_items(0)  # show every selected entry
        self.settings_values_param.set_label("Filter camera settings")
        self.settings_values_param.set_placeholder("Select camera settings...")
        self.settings_values_param.setToolTip("Only validate tracks of recording sessions with one of these camera "
                                              f"settings; {NONE_LABEL} = recording sessions without a setting")
        self.filter_form.add_parameter(self.settings_values_param, checkable=True)
        self.settings_filter_check = self.filter_form.widgets()["setting_values_enabled"]
        self.settings_filter_check.setToolTip(self.settings_values_param.toolTip())
        self.period_granularity_param = ComboParameter("period_granularity")
        self.period_granularity_param.set_label("Filter periods by")
        self.period_granularity_param.set_items([("Year", "year"), ("Month", "month"), ("Day", "day")])
        self.period_granularity_param.setToolTip("Only validate tracks that started in one of the periods "
                                                 "selected below")
        self.filter_form.add_parameter(self.period_granularity_param, checkable=True)
        self.period_values_param = MultiComboParameter[str]("period_values")
        self.period_values_param.combo.set_maximum_display_items(0)  # show every selected entry
        self.period_values_param.set_label("Periods")
        self.period_values_param.set_placeholder("Select periods...")
        self.filter_form.add_parameter(self.period_values_param)
        self.period_filter_check = self.filter_form.widgets()["period_granularity_enabled"]
        self.period_filter_check.setToolTip(self.period_granularity_param.toolTip())
        self.period_values_param.setEnabled(self.period_filter_check.value())
        self.period_filter_check.value_changed.connect(self.period_values_param.setEnabled)
        self.taxa_rank_param = ComboParameter("taxa_rank")
        self.taxa_rank_param.set_label("Filter taxa at rank")
        self.taxa_rank_param.setToolTip("Only validate tracks whose prediction at this rank is selected below")
        self.filter_form.add_parameter(self.taxa_rank_param, checkable=True)
        self.taxa_values_param = MultiComboParameter[str]("taxa_values")
        self.taxa_values_param.combo.set_maximum_display_items(0)  # show every selected entry
        self.taxa_values_param.set_label("Taxa")
        self.taxa_values_param.set_placeholder("Select taxa...")
        self.filter_form.add_parameter(self.taxa_values_param)
        taxa_check = self.filter_form.widgets()["taxa_rank_enabled"]
        self.taxa_values_param.setEnabled(taxa_check.value())
        taxa_check.value_changed.connect(self.taxa_values_param.setEnabled)
        self.selection_label = QLabel("")
        self.selection_label.setWordWrap(True)
        self.filter_form.add_widget(self.selection_label, column=1, column_span=2)
        self.selection_box = create_groupbox("Track selection", COLOR_GROUP_CLASSIFICATION, self.filter_form)
        layout.addWidget(self.selection_box)

        # Stratified subsample
        self.sampling_form = ParameterForm("sampling")
        self.sampling_form.set_flat(True)
        self.stratum_rank_param = ComboParameter("stratum_rank")
        self.stratum_rank_param.set_label("Strata by taxon rank")
        self.stratum_rank_param.setToolTip("Sample separately per predicted taxon at this rank")
        self.sampling_form.add_parameter(self.stratum_rank_param, checkable=True)
        self.prob_edges_param = StringParameter("prob_edges")
        self.prob_edges_param.set_label("Strata by probability bins")
        self.prob_edges_param.set_default(", ".join(f"{e:g}" for e in VALIDATION_PROB_BIN_EDGES_DEFAULT))
        self.prob_edges_param.set_value(self.prob_edges_param.default())
        self.prob_edges_param.setToolTip("Bin edges of the weighted prediction probability from 0 to 1, "
                                         "e.g. 0, 0.2, 0.4, 0.6, 0.8, 1 (a bin includes its lower edge)")
        self.sampling_form.add_parameter(self.prob_edges_param, checkable=True)
        self.setting_param = StringParameter("stratum_setting")
        self.setting_param.set_label("Strata by camera setting")
        self.setting_param.text.setReadOnly(True)  # lists the run's settings
        self.setting_param.text.setFrame(False)  # type: ignore[union-attr]
        self.sampling_form.add_parameter(self.setting_param, checkable=True)
        self.setting_check = self.sampling_form.widgets()["stratum_setting_enabled"]
        setting_tip = ("Sample separately per camera setting (the platform or flower species recorded for each "
                       "recording session); needs at least two settings in the run")
        self.setting_param.setToolTip(setting_tip)
        self.setting_check.setToolTip(setting_tip)
        self.min_param = create_num_param(
            "min_per_stratum", "Min. tracks per stratum", 1, 5000, VALIDATION_MIN_PER_STRATUM_DEFAULT,
            tooltip="Strata with fewer tracks are excluded from the validation sample (shown grayed out in "
                    "the table). Weighted results then refer to the remaining strata.",
            slider_max=100
        )
        self.sampling_form.add_parameter(self.min_param, checkable=True)
        self.n_param = create_num_param(
            "max_per_stratum", "Max. tracks per stratum", 1, 5000, VALIDATION_MAX_PER_STRATUM_DEFAULT,
            tooltip="Random sample size per stratum (all tracks of a stratum if it is smaller). "
                    "Unchecked: validate every track.",
            slider_max=500
        )
        self.sampling_form.add_parameter(self.n_param, checkable=True)
        self.seed_param = create_num_param(
            "seed", "Random seed", 0, 99999, VALIDATION_SEED_DEFAULT,
            tooltip="Seed of the random sample: the same seed reproduces the same subsample"
        )
        self.seed_param.set_slider_visible(False)
        self.sampling_form.add_parameter(self.seed_param)
        # Same width for all number fields
        field_width = max(p.line.sizeHint().width() for p in (self.min_param, self.n_param, self.seed_param))
        for number_param in (self.min_param, self.n_param, self.seed_param):
            number_param.line.setFixedWidth(field_width)
        # Keep the seed field left-aligned
        self.seed_param.layout().addStretch(1)  # type: ignore[union-attr]
        self.preview_table = QTableWidget(0, 5)
        self.preview_table.setHorizontalHeaderLabels(["Camera setting", "Stratum taxon", "Probability bin",
                                                      "Tracks in run", "Sampled"])
        # Content-width columns
        self.preview_table.horizontalHeader().setStretchLastSection(False)
        for col in range(5):
            self.preview_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.preview_table.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.preview_table.setColumnHidden(0, True)  # shown for runs with several settings
        _header_item(self.preview_table, 3).setToolTip(
            "Selected tracks in this stratum (its population for the weighted statistics)")
        _header_item(self.preview_table, 4).setToolTip("Tracks drawn from this stratum for validation")
        for col in (0, 1, 2):  # left-aligned over the data
            _header_item(self.preview_table, col).setTextAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for col in (3, 4):
            _header_item(self.preview_table, col).setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.preview_table.verticalHeader().setVisible(False)
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.preview_table.setMinimumHeight(160)
        self.preview_table.setMaximumHeight(260)
        preview_row = QHBoxLayout()  # spare width outside the table
        preview_row.addWidget(self.preview_table)
        preview_row.addStretch(1)
        self.sampling_form.add_layout(preview_row, column=1, column_span=2)
        self.preview_label = QLabel("")
        self.preview_label.setWordWrap(True)
        self.sampling_form.add_widget(self.preview_label, column=1, column_span=2)
        self.sampling_box = create_groupbox("Stratified subsample", COLOR_GROUP_VALIDATION, self.sampling_form)
        layout.addWidget(self.sampling_box)
        layout.addStretch(1)

        # Pre-fill from earlier sessions of any validator (shown when there are some)
        self.prefill_widget = QWidget()
        prefill_row = QHBoxLayout(self.prefill_widget)
        prefill_row.setContentsMargins(6, 0, 6, 0)
        prefill_tooltip = ("Start the new session with the validations of the selected earlier sessions on the "
                           "tracks it samples; a track validated in several of them gets "
                           "the latest session's. A determination keeps its validator until you change it. "
                           "The other tracks of a linked individual the sample cuts are added after it (left out "
                           "of the statistics). A blind session can only be pre-filled from blind sessions.")
        prefill_title = QLabel("Pre-fill new session from:")
        prefill_title.setToolTip(prefill_tooltip)
        prefill_row.addWidget(prefill_title)
        self.prefill_sources_param = MultiComboParameter[str]("prefill_sources")
        self.prefill_sources_param.combo.set_maximum_display_items(0)  # show every selected session
        self.prefill_sources_param.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.prefill_sources_param.set_placeholder("No pre-fill sessions selected")
        self.prefill_sources_param.setToolTip(prefill_tooltip)
        self.prefill_sources_param.value_changed.connect(lambda _: self._update_prefill_count())
        prefill_row.addWidget(self.prefill_sources_param)
        self.prefill_count_label = QLabel("")
        self.prefill_count_label.setWordWrap(True)
        prefill_row.addWidget(self.prefill_count_label, 1)
        self.prefill_widget.setVisible(False)
        outer.addWidget(self.prefill_widget)

        # Start
        buttons = QHBoxLayout()
        buttons.setContentsMargins(6, 0, 6, 0)
        self.start_btn = StyledButton("Start new validation session", COLOR_BTN_VALIDATE, font_size=10)
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._start_new)
        buttons.addWidget(self.start_btn)
        self.start_hint = QLabel("")
        self.start_hint.setWordWrap(True)
        buttons.addWidget(self.start_hint, 1)
        if self.standalone:
            self.update_btn = UpdateButton(self._restart_args)
            self.update_btn.install_started.connect(self._on_install_start)
            self.update_btn.install_finished.connect(self._on_install_finish)
            buttons.addWidget(self.update_btn)
            self.update_btn.start_check()

        # Theme selector (right-aligned)
        self.theme_select = QComboBox()
        self.theme_select.addItems(sorted(qt_themes.get_themes()))
        self.theme_select.setCurrentText(load_theme())
        self.theme_select.setToolTip("Select the color theme of the application")
        self.theme_select.setFixedWidth(150)
        self.theme_select.currentTextChanged.connect(self.theme_changed.emit)
        buttons.addWidget(QLabel("Theme:"))
        buttons.addWidget(self.theme_select)
        outer.addLayout(buttons)

        self.run_param.value_changed.connect(self._on_run_path_change)
        # React per keystroke (value_changed fires only when editing is finished)
        self.validator_param.text.textChanged.connect(lambda _: self._update_start_state())
        self.blind_param.value_changed.connect(lambda _: self._refresh_prefill_sources())
        self.filter_form.parameter_changed.connect(lambda _: self._preview_timer.start())
        self.sampling_form.parameter_changed.connect(lambda _: self._preview_timer.start())
        # The counts of each filter list follow the other filters
        for widget in (self.taxa_rank_param, self.taxa_values_param, self.filter_form.widgets()["taxa_rank_enabled"],
                       self.period_granularity_param, self.period_values_param, self.period_filter_check,
                       self.settings_values_param, self.settings_filter_check,
                       self.min_duration_param, self.min_duration_check,
                       self.max_duration_param, self.max_duration_check,
                       self.min_prob_param, self.min_prob_check, self.max_prob_param, self.max_prob_check):
            widget.value_changed.connect(lambda _: self._refresh_filter_lists())
        self._set_options_enabled(False)

    def _restore_settings(self) -> None:
        """Restore the last validator name."""
        settings = _settings()
        validator = settings.value(_SETTINGS_KEY_VALIDATOR, "")
        if isinstance(validator, str):
            self.validator_param.set_value(validator)

    def _set_options_enabled(self, enabled: bool) -> None:
        """Enable the selection and subsample boxes (only with a loaded run)."""
        self.selection_box.setEnabled(enabled)
        self.sampling_box.setEnabled(enabled)
        if not enabled:
            # Drop the previous run's counts
            self.selection_label.clear()
            self.preview_label.clear()
            self.preview_table.setRowCount(0)

    def set_run_root(self, run_root: Path | str) -> None:
        """Select a run directory and load it."""
        if self.run_param.value() == str(run_root):
            self._on_run_path_change(str(run_root))
        else:
            self.run_param.set_value(str(run_root))  # emits value_changed -> _on_run_path_change

    def _on_run_path_change(self, text: str) -> None:
        """Load the run of a changed directory, or show why it cannot be used."""
        path = resolve_and_validate_path(text)
        self.run = None
        self._setting_counts = setting_counts(pl.DataFrame())
        self.sessions_table.setRowCount(0)
        self._update_start_state()
        self._set_options_enabled(False)
        if path is None:
            self._cleanup_thread()  # stop a search for the previous directory
            self._update_start_state()
            self.load_progress.setVisible(False)
            if not text.strip():
                self._set_summary("Select a run directory.")
            else:
                self._set_summary("Directory not found.", error=True)
            return
        self._start_loading(path, allow_download=False)

    def _start_loading(self, path: Path, allow_download: bool) -> None:
        """Start loading a run (and the taxonomy index) in the loader thread."""
        self._cleanup_thread()
        self.load_progress.setRange(0, 0)  # busy until a download reports progress
        self.load_progress.setVisible(True)
        self.summary_label.setText(f"Loading <i>{path.name}</i> ...")
        self.download_btn.setEnabled(False)
        if self.update_btn is not None:  # no update while loading
            self.update_btn.set_busy(True)
        self._thread = QThread()
        # A download replaces the taxonomy index, which stays usable until the new one is loaded
        self._worker = RunLoadWorker(path, load_taxonomy=allow_download or self.taxonomy is None,
                                     allow_download=allow_download)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.status.connect(self._on_load_status)
        self._worker.download_progress.connect(self._on_download_progress)
        self._worker.finished.connect(self._on_loaded)
        self._worker.error.connect(self._on_load_error)
        self._thread.start()
        self._update_start_state()

    def _cleanup_thread(self) -> None:
        """Stop the loader thread and release it and its worker."""
        if self._worker is not None:
            self._worker.cancel()  # ends the walk at the next directory
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()  # never delete a running thread
            self._thread.deleteLater()
            self._thread = None
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self.update_btn is not None:
            self.update_btn.set_busy(False)

    @Slot(str)
    def _on_load_status(self, message: str) -> None:
        """Show a loading step without measurable progress (busy bar)."""
        self.load_progress.setRange(0, 0)
        self.summary_label.setText(message)

    @Slot(int, str)
    def _on_download_progress(self, percent: int, message: str) -> None:
        """Show the progress of the taxonomy download."""
        self.load_progress.setRange(0, 100)
        self.load_progress.setValue(percent)
        self.summary_label.setText(message)

    @Slot(object)
    def _on_loaded(self, payload: tuple[ValidationRun, TaxonomyIndex | None]) -> None:
        """Take over a loaded run: summary, options, sessions and preview."""
        if self.sender() is not self._worker:
            return  # a load superseded by another directory: its queued result is not wanted
        self._cleanup_thread()
        run, taxonomy = payload
        self.run = run
        self._setting_counts = setting_counts(run.tracks)
        if taxonomy is not None:
            self.taxonomy = taxonomy
        if self.taxonomy is None:
            self.taxonomy = TaxonomyIndex()
        # Make every predicted taxon selectable
        lineages = [
            self.taxonomy.canonical_lineage(run.model_lineage(row), row.get("gbif_species"))
            for row in run.tracks.unique(subset=[f"bioclip_{r}" for r in run.active_ranks], maintain_order=True)
            .to_dicts()
        ]
        self.taxonomy.add_lineages(lineages, "model")
        self.load_progress.setVisible(False)
        self.download_btn.setEnabled(True)
        _settings().setValue(_SETTINGS_KEY_LAST_RUN, str(run.root))
        self._show_summary()
        self._populate_sampling_options()
        self._refresh_sessions()
        self._set_options_enabled(True)
        self._update_preview()
        self._update_start_state()

    @Slot(str)
    def _on_load_error(self, message: str) -> None:
        """Show why the run could not be loaded."""
        if self.sender() is not self._worker:
            return  # a load superseded by another directory: its queued result is not wanted
        self._cleanup_thread()
        self.load_progress.setVisible(False)
        self.download_btn.setEnabled(True)
        self._set_summary(message, error=True)
        logger.error(message)
        self._update_start_state()  # a failed download keeps the run and its previous taxonomy

    def _download_taxonomy(self) -> None:
        """Reload the run with the taxonomy file downloaded."""
        if self.run is not None:
            self._start_loading(self.run.root, allow_download=True)

    def _set_summary(self, html: str, error: bool = False) -> None:
        """Show 'html' in the summary line (errors are re-colored on a theme change)."""
        self._summary_error = html if error else None
        self.summary_label.setText(f"<span style='color:{_error_color()}'>{html}</span>" if error else html)

    def _show_summary(self) -> None:
        """Show the run summary and the status of the taxonomy list."""
        assert self.run is not None and self.taxonomy is not None
        info = self.run.summary()
        plural = {"class": "classes", "order": "orders", "family": "families", "genus": "genera", "species": "species"}
        taxa = " · ".join(f"{n} {plural[r] if n != 1 else r}" for r, n in info["taxa_per_rank"].items())
        quantiles = info["prob_quantiles"]
        prob_text = (f"median {quantiles.get(0.5)} (10 % of the tracks below {quantiles.get(0.1)}, "
                     f"90 % below {quantiles.get(0.9)})") if quantiles else "-"
        tracks_text, filter_text = self._filter_texts(info)
        self._set_summary("<br>".join([
            f"<b>{info['run_name']}</b>",
            f"{tracks_text} · {info['n_crops']} crop{'' if info['n_crops'] == 1 else 's'} · classified to "
            f"<b>{info['model_rank']}</b> level · "
            + ("size estimates available" if info["has_size_estimate"] else "no size estimates"),
            f"Predicted taxa: {taxa or '-'}",
            f"Weighted probability: {prob_text}",
            filter_text,
            f"Camera settings: {self._settings_text(self._setting_counts) or 'none recorded'}",
        ]))
        if self.taxonomy.uses_species_mapping:
            self.taxonomy_label.setText(
                f"Taxonomy list: BioCLIP Tree of Life matched against GBIF, {self.taxonomy.n_species:,} species "
                "(dropdowns + type-ahead, free text allowed)."
            )
            self.download_btn.setVisible(False)
        else:
            self.taxonomy_label.setText(
                f"<span style='color:{_error_color()}'>Taxonomy list not available</span> - dropdowns only list "
                "taxa predicted in this run (free text is always possible)."
            )
            self.download_btn.setVisible(True)

    @classmethod
    def _filter_texts(cls, info: dict[str, Any]) -> tuple[str, str]:
        """Return '(track count, run filters line)' of the run summary."""
        kept, classified = info["n_tracks"], info["n_tracks_classified"]
        missing = max(classified - kept, 0)
        tracks_text = (f"<b>{kept}</b> of {classified} tracks" if missing
                       else f"<b>{kept}</b> track{'' if kept == 1 else 's'}")
        filters = info["filters"]
        gap = (f"{missing} of {classified} classified tracks are not in the results" if missing
               else "all classified tracks are in the results")
        if filters is None:
            return tracks_text, f"Run filters: unknown (the run has no config snapshot) - {gap}"
        crop_conditions, track_conditions = cls._filter_conditions(filters)
        kept_groups = [f"{what} with {' · '.join(conditions)}"
                       for what, conditions in (("crops", crop_conditions), ("tracks", track_conditions)) if conditions]
        if not kept_groups:
            return tracks_text, f"Run filters: none - {gap}"
        outcome = f"{missing} of {classified} classified tracks removed" if missing else "no track removed"
        return tracks_text, f"Run filters: kept {' and '.join(kept_groups)} - {outcome}"

    @staticmethod
    def _filter_conditions(filters: dict[str, float]) -> tuple[list[str], list[str]]:
        """Return the run's '(crop, track)' filters as conditions (see ValidationRun.run_filters())."""
        crop_conditions = []
        if "min_det_conf" in filters:
            crop_conditions.append(f"detection confidence ≥ {filters['min_det_conf']:g}")
        if "min_pred_prob" in filters:
            crop_conditions.append(f"prediction probability ≥ {filters['min_pred_prob']:g}")
        track_conditions = []
        if duration := _fmt_range("duration", filters.get("min_dur_s"), filters.get("max_dur_s"), " s"):
            track_conditions.append(duration)
        if "min_det_conf_mean" in filters:
            track_conditions.append(f"mean detection confidence ≥ {filters['min_det_conf_mean']:g}")
        if "min_pred_prob_weighted" in filters:
            track_conditions.append(f"weighted probability ≥ {filters['min_pred_prob_weighted']:g}")
        return crop_conditions, track_conditions

    @staticmethod
    def _settings_text(counts: pl.DataFrame, limit: int = 8) -> str:
        """Return the camera settings of 'counts' (see setting_counts()) with their track counts (empty if none)."""
        rows = counts.to_dicts()
        listed = " · ".join(f"{row[SETTING_COLUMN]} ({row['n_tracks']})" for row in rows[:limit])
        return listed + (f" · +{len(rows) - limit} more" if len(rows) > limit else "")

    def refresh_sessions(self) -> None:
        """Re-read the session list."""
        if self.run is not None:
            self._refresh_sessions()

    def _refresh_sessions(self) -> None:
        """Fill the sessions table with the stored sessions of the run."""
        assert self.run is not None
        sessions = ValidationSession.list_sessions(self.run.root)
        self.sessions_table.setRowCount(len(sessions))
        self._sessions = dict(enumerate(sessions))
        for i, info in enumerate(sessions):
            sampling = info["sampling"]
            stale = source_csv_changed(info, self.run.final_provenance)
            cells = [
                str(info["validator"]) + ("   (blind)" if info["blind"] else ""),
                ("⚠ " if stale else "") + _fmt_time(info["started"]),
                _fmt_time(info["updated"]),
                f"{info['n_validated']} / {_n_tracks(info)}",
                _fmt_selection(sampling),
                _fmt_subsample(sampling),
                _fmt_prefilled_from(info["prefilled_from_sessions"]),
            ]
            tooltip = _session_tooltip(info)
            if stale:
                tooltip += (f"\n\nWarning: '{self.run.final_path.name}' has changed since this session was "
                            "started, so its tracks may no longer match.")
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(tooltip)
                if stale:
                    item.setForeground(QColor(COLOR_BTN_UPDATE))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, str(info["csv_path"]))
                self.sessions_table.setItem(i, col, item)
        self.sessions_hint.setText(
            "No sessions yet for this run." if not sessions else
            "A resumed session keeps its own selection and subsample."
        )
        self._update_session_buttons()
        # Sessions may have changed since they were loaded
        self._prefill_loaded, self._prefill_selection = {}, None
        self._refresh_prefill_sources()

    def _update_session_buttons(self) -> None:
        """Enable resume and the settings for one selected session, delete and the validated CSV also for several."""
        n_selected = len(self._selected_rows())
        for button in self.session_buttons:
            button.setEnabled(n_selected == 1)
        self.delete_btn.setEnabled(n_selected >= 1)
        self.export_sessions_btn.setEnabled(n_selected >= 1)

    def _selected_rows(self) -> list[int]:
        """Return the selected rows of the sessions table, top first."""
        return sorted({item.row() for item in self.sessions_table.selectedItems()})

    def _selected_session(self) -> dict[str, Any] | None:
        """Return the listing entry of the selected row, None unless exactly one row is selected."""
        rows = self._selected_rows()
        return self._sessions.get(rows[0]) if len(rows) == 1 else None

    def _copy_settings(self) -> None:
        """Put the selection, subsample and blind mode of the selected session into the form."""
        info = self._selected_session()
        if info is None:
            return
        sampling = SamplingConfig.from_dict(info["sampling"])
        self._updating = True
        self.taxa_rank_param.set_value(sampling.taxon_filter_rank or self.taxa_rank_param.value())
        self.period_granularity_param.set_value(sampling.period_filter_granularity
                                                or self.period_granularity_param.value())
        self.settings_filter_check.set_value(bool(sampling.setting_filter_values)
                                             and self.settings_filter_check.isEnabled())
        self.settings_values_param.set_value(list(sampling.setting_filter_values))
        for check, param, value in ((self.min_duration_check, self.min_duration_param, sampling.min_duration_s),
                                    (self.max_duration_check, self.max_duration_param, sampling.max_duration_s),
                                    (self.min_prob_check, self.min_prob_param, sampling.min_prob_weighted),
                                    (self.max_prob_check, self.max_prob_param, sampling.max_prob_weighted)):
            check.set_value(value is not None)
            if value is not None:
                param.set_value(float(value))
        self._updating = False
        self._refresh_filter_lists()  # list the session's taxa and periods before checking them
        self._updating = True
        filter_params, sampling_params = self.filter_form.widgets(), self.sampling_form.widgets()
        filter_params["taxa_rank_enabled"].set_value(bool(sampling.taxon_filter_rank))
        self.taxa_values_param.set_value(list(sampling.taxon_filter_values))
        self.period_filter_check.set_value(bool(sampling.period_filter_granularity)
                                           and self.period_filter_check.isEnabled())
        self.period_values_param.set_value(list(sampling.period_filter_values))
        sampling_params["stratum_rank_enabled"].set_value(bool(sampling.stratum_rank))
        if sampling.stratum_rank:
            self.stratum_rank_param.set_value(sampling.stratum_rank)
        sampling_params["prob_edges_enabled"].set_value(bool(sampling.prob_edges))
        if sampling.prob_edges:
            self.prob_edges_param.set_value(", ".join(f"{edge:g}" for edge in sampling.prob_edges))
        self.setting_check.set_value(bool(sampling.stratum_setting) and self.setting_check.isEnabled())
        sampling_params["max_per_stratum_enabled"].set_value(sampling.max_per_stratum is not None)
        if sampling.max_per_stratum is not None:
            sampling_params["max_per_stratum"].set_value(int(sampling.max_per_stratum))
        sampling_params["min_per_stratum_enabled"].set_value(sampling.min_per_stratum is not None)
        if sampling.min_per_stratum is not None:
            sampling_params["min_per_stratum"].set_value(int(sampling.min_per_stratum))
        sampling_params["seed"].set_value(int(sampling.seed))
        self.blind_param.set_value(bool(info["blind"]))
        self._updating = False
        self._refresh_filter_lists()  # recount for the session's taxa
        self._update_start_state()
        self.sessions_hint.setText("Settings copied below - 'Start new validation session' creates a new session "
                                   "with them.")

    def _delete_selected(self) -> None:
        """Delete the selected sessions with their files after confirmation (see session_files())."""
        infos = [self._sessions[row] for row in self._selected_rows() if row in self._sessions]
        if not infos:
            return
        title = "Delete sessions" if len(infos) > 1 else "Delete session"
        try:
            files = {Path(info["csv_path"]): session_files(Path(info["csv_path"])) for info in infos}
        except ValueError as e:
            QMessageBox.critical(self, title, str(e))
            return
        if len(infos) == 1:
            info, paths = infos[0], next(iter(files.values()))
            listed = "\n".join(f"  {path.name}" for path in paths) or "  (no files left)"
            question = (f"Delete the session of '{info['validator']}' started {_fmt_time(info['started'])}?\n\n"
                        f"{info['n_validated']} of {_n_tracks(info)} tracks are validated in it. "
                        f"These files are removed permanently:\n{listed}\n\n"
                        "The validated export in the metadata directory is kept.")
        else:
            listed = "\n".join(f"  {info['validator']}  ·  started {_fmt_time(info['started'])}  ·  "
                               f"{info['n_validated']} / {_n_tracks(info)} validated" for info in infos)
            question = (f"Delete these {len(infos)} sessions?\n\n{listed}\n\n"
                        f"Their {sum(len(paths) for paths in files.values())} files (validations, history, log and "
                        "exported statistics) are removed permanently. Validated exports in the metadata "
                        "directory are kept, also those of several sessions with their session copies.")
        reply = QMessageBox.question(
            self, title, question,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        n_removed, failed = 0, []
        for csv_path in files:
            self.session_deleted.emit(csv_path)  # closes its log file first
            try:
                n_removed += len(delete_session(csv_path))
            except OSError as e:
                failed.append(str(e))  # names the file in use
        self._refresh_sessions()
        n_deleted = len(files) - len(failed)
        if failed:
            QMessageBox.critical(self, title, f"Could not delete {len(failed)} of {len(files)} sessions:\n\n"
                                 + "\n".join(failed))
        deleted = "Session deleted" if n_deleted == 1 else f"{n_deleted} sessions deleted"
        self.sessions_hint.setText(f"{deleted} ({n_removed} files).")

    def _resume_selected(self) -> None:
        """Resume the selected session (after a warning if the run has changed)."""
        info = self._selected_session()
        if self.run is None or info is None:
            return
        csv_path = info["csv_path"]
        if source_csv_changed(info, self.run.final_provenance) and QMessageBox.warning(
            self, "Run has changed",
            f"'{self.run.final_path.name}' has changed since this session was started "
            f"({_fmt_time(info['started'])}).\n\n"
            "The sampled tracks may no longer be the ones the session refers to, and its statistics can be "
            "misleading. Resume anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            session = ValidationSession.load(Path(csv_path))
        except (OSError, ValueError) as e:
            _show_load_failed(self, e)
            return
        if self.taxonomy is not None:
            for entry in session.meta["custom_taxa"]:
                self.taxonomy.add_lineages([{r: entry.get(r) for r in VALIDATION_RANKS}], "free_text")
        _settings().setValue(_SETTINGS_KEY_VALIDATOR, session.validator)
        self.validator_param.set_value(session.validator)
        self.session_ready.emit(session)

    def _export_sessions(self) -> None:
        """Write the validated CSV of the selected session, or of several in the order and rule of a dialog."""
        infos = [self._sessions[row] for row in self._selected_rows() if row in self._sessions]
        if self.run is None or not infos:
            return
        if len(infos) == 1:
            self._export_session(infos[0])
            return
        dialog = MultiExportDialog(self.run, infos, self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        paths, rule = dialog.ordered_paths(), dialog.rule()
        dialog.deleteLater()
        if not accepted:
            return
        try:
            result = export_validated_sessions(self.run, paths, self.taxonomy, rule)
        except (OSError, ValueError) as e:
            _show_export_failed(self, e)
            return
        counts = result.counts
        several = counts["n_validated_in_several_sessions"]
        QMessageBox.information(
            self, "Export written",
            f"Validated CSV of {len(paths)} sessions written to:\n{result.csv_path}\n\n"
            f"{counts['n_validated']} of {counts['n_tracks']} tracks are validated, "
            f"{several} of them in several sessions{f' ({_fmt_conflict_counts(counts)})' if several else ''}. "
            "Unvalidated tracks keep the model prediction (combined_source = model).\n\nThe folder also holds "
            "validation_conflicts.csv (the validations of the tracks validated in several sessions), "
            "provenance.json and copies of the session files.",
        )
        self.sessions_hint.setText(f"Validated CSV of {len(paths)} sessions written.")

    def _export_session(self, info: dict[str, Any]) -> None:
        """Write the validated export of one session, as on the validation page (asks first if the run changed)."""
        assert self.run is not None
        if source_csv_changed(info, self.run.final_provenance) and QMessageBox.warning(
            self, "Run has changed",
            f"'{self.run.final_path.name}' has changed since this session was started "
            f"({_fmt_time(info['started'])}).\n\n"
            "The tracks of the session may no longer match the run's tracks. Export anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            session = ValidationSession.load(Path(info["csv_path"]))
        except (OSError, ValueError) as e:
            _show_load_failed(self, e)
            return
        if _export_validated(self, session, self.run, self.taxonomy):
            self.sessions_hint.setText("Validated CSV of the session written.")

    def _populate_sampling_options(self) -> None:
        """Fill the selection and subsample options for the loaded run."""
        assert self.run is not None
        self._updating = True
        rank_items = [(_RANK_LABELS[r], r) for r in self.run.active_ranks if r != "class"] or [("Class", "class")]
        self.taxa_rank_param.set_items(rank_items)
        default_rank = "family" if "family" in self.run.active_ranks else self.run.active_ranks[-1]
        self.taxa_rank_param.set_value(default_rank)
        strata_ranks = available_strata_ranks(self.run.active_ranks, self.run.model_rank)
        self.stratum_rank_param.set_items([(_RANK_LABELS[r], r) for r in strata_ranks] or [("Order", "order")])
        # Explicit: set_items() keeps the previous value when the ranks equal the previous run's
        default_rank = "family" if "family" in strata_ranks else self.stratum_rank_param.items()[0][1]
        self.stratum_rank_param.set_value(default_rank)
        # Setting filter and strata need at least two setting groups
        settings_available = setting_strata_available(self.run.tracks)
        self.settings_filter_check.set_value(False)
        self.settings_filter_check.setEnabled(settings_available)
        self.settings_values_param.set_items({f"{row[SETTING_COLUMN]} ({row['n_tracks']})": row[SETTING_COLUMN]
                                              for row in self._setting_counts.to_dicts()})
        self.settings_values_param.set_value([])
        n_settings = self._setting_counts.height
        self.settings_values_param.set_placeholder(
            "Select camera settings..." if settings_available else
            "only one camera setting in this run" if n_settings else "no camera setting recorded in this run")
        self.setting_check.set_value(False)
        self._sync_setting_strata()
        # Period filter: needs tracks of at least two days
        days = period_counts(self.run.tracks, "day")
        periods_available = days.filter(pl.col("period") != NONE_LABEL).height >= 2
        self.period_filter_check.set_value(False)
        self.period_filter_check.setEnabled(periods_available)
        self.period_granularity_param.set_value("month")
        self.period_values_param.set_value([])
        self.period_values_param.set_placeholder(
            "Select periods..." if periods_available else
            "all tracks started on one day" if days.height else "no track start times in this run")
        # Duration and probability filters: start from the run's own bounds, else the processing defaults
        run_filters = self.run.run_filters() or {}
        self._set_range_tooltips(run_filters)
        for check, param, key in ((self.min_duration_check, self.min_duration_param, "min_dur_s"),
                                  (self.max_duration_check, self.max_duration_param, "max_dur_s")):
            check.set_value(False)
            lo, hi = _duration_constraints(key)
            run_value = run_filters.get(key)
            start = getattr(_TRACK_FILTER_DEFAULTS, key) if run_value is None else run_value
            param.set_value(min(max(round(float(start), 1), lo), hi))
        self.min_prob_check.set_value(False)
        self.min_prob_param.set_value(run_filters.get("min_pred_prob_weighted",
                                                      _TRACK_FILTER_DEFAULTS.min_pred_prob_weighted))
        self.max_prob_check.set_value(False)
        self.max_prob_param.set_value(1.0)
        self.preview_table.setColumnHidden(0, not settings_available)
        self._updating = False
        self._refresh_filter_lists()

    def _refresh_filter_lists(self) -> None:
        """Recount the taxa, period and setting lists, each for the tracks the other filters select.

        Every entry stays listed (possibly with 0), so checked entries survive.
        """
        if self.run is None or self._updating:
            return
        self._updating = True  # no re-entry from the lists' own signals
        try:
            by_range = self._range_filtered()
            by_taxa = filter_taxa(by_range, *self._taxa_filter())
            period_filter = self._period_filter()
            selected_settings = self._setting_filter() or None
            rank = self.taxa_rank_param.value()
            counts = self.run.taxon_counts(rank) if rank else None
            if not rank or counts is None or counts.is_empty():
                self.taxa_values_param.set_items([])
            else:
                selected = filter_settings(filter_periods(by_range, *period_filter), selected_settings)
                n_taxon = dict(self.run.taxon_counts(rank, selected).iter_rows())
                taxa = sorted(counts["taxon"].to_list(), key=lambda taxon: (-n_taxon.get(taxon, 0), taxon))
                self.taxa_values_param.set_items({f"{taxon} ({n_taxon.get(taxon, 0)})": taxon for taxon in taxa})
            # Periods in time order
            granularity = self.period_granularity_param.value()
            assert granularity is not None  # fixed items, one always selected
            n_period = dict(period_counts(filter_settings(by_taxa, selected_settings), granularity).iter_rows())
            periods = period_counts(self.run.tracks, granularity)["period"].to_list()
            self.period_values_param.set_items({f"{p} ({n_period.get(p, 0)})": p for p in periods})
            n_setting = dict(setting_counts(filter_periods(by_taxa, *period_filter)).iter_rows())
            settings = sorted(self._setting_counts[SETTING_COLUMN].to_list(),
                              key=lambda setting: (-n_setting.get(setting, 0), setting))
            self.settings_values_param.set_items({f"{s} ({n_setting.get(s, 0)})": s for s in settings})
            # After the lists: a granularity change drops the periods selected before
            self._sync_setting_strata()
        finally:
            self._updating = False
        self._update_preview()

    def _taxa_filter(self) -> tuple[str | None, list[str] | None]:
        """Return '(rank, taxa)' of the taxa filter, '(None, None)' if off."""
        if not self.filter_form.widgets()["taxa_rank_enabled"].value():
            return None, None
        return self.taxa_rank_param.value(), list(self.taxa_values_param.value()) or None

    def _period_filter(self) -> tuple[str | None, list[str] | None]:
        """Return '(granularity, periods)' of the period filter, '(None, None)' if off."""
        if not self.period_filter_check.value():
            return None, None
        return self.period_granularity_param.value(), list(self.period_values_param.value()) or None

    def _setting_filter(self) -> list[str]:
        """Return the selected camera settings (empty if the filter is off)."""
        return list(self.settings_values_param.value()) if self.settings_filter_check.value() else []

    def _duration_filter(self) -> tuple[float | None, float | None]:
        """Return '(min, max)' of the duration filter in seconds (one decimal place), None for a bound that is off."""
        return (round(self.min_duration_param.value(), 1) if self.min_duration_check.value() else None,
                round(self.max_duration_param.value(), 1) if self.max_duration_check.value() else None)

    def _prob_filter(self) -> tuple[float | None, float | None]:
        """Return '(min, max)' of the probability filter (two decimal places), None for a bound that is off."""
        return (round(self.min_prob_param.value(), 2) if self.min_prob_check.value() else None,
                round(self.max_prob_param.value(), 2) if self.max_prob_check.value() else None)

    def _range_filtered(self) -> pl.DataFrame:
        """Return the run's tracks within the duration and probability ranges."""
        assert self.run is not None
        return filter_prob(filter_duration(self.run.tracks, *self._duration_filter()), *self._prob_filter())

    def _set_range_tooltips(self, run_filters: dict[str, float] | None) -> None:
        """Explain the duration and probability bounds, with the run's own track filter if it applied one."""
        low, high = (run_filters or {}).get("min_dur_s"), (run_filters or {}).get("max_dur_s")
        if low is not None and high is not None:
            run_note = f" The run already kept only tracks of {low:g}-{high:g} s."
        elif low is not None:
            run_note = f" The run already kept only tracks of ≥ {low:g} s."
        elif high is not None:
            run_note = f" The run already kept only tracks of ≤ {high:g} s."
        else:
            run_note = ""
        common = " (from the first to the last kept crop); tracks without a duration are excluded."
        for check, param, text in (
            (self.min_duration_check, self.min_duration_param,
             "Only validate tracks with at least this duration in seconds"),
            (self.max_duration_check, self.max_duration_param,
             "Only validate tracks with at most this duration in seconds ('0': tracks with a single crop)"),
        ):
            param.setToolTip(text + common + run_note)
            check.setToolTip(param.toolTip())
        low_prob = (run_filters or {}).get("min_pred_prob_weighted")
        run_note = f" The run already kept only tracks with ≥ {low_prob:g}." if low_prob is not None else ""
        common = "; tracks without one are excluded. The statistics then describe only this probability range."
        for check, param, text in (
            (self.min_prob_check, self.min_prob_param, "Only validate tracks with at least this weighted probability"),
            (self.max_prob_check, self.max_prob_param, "Only validate tracks with at most this weighted probability"),
        ):
            param.setToolTip(text + common + run_note)
            check.setToolTip(param.toolTip())

    def _sync_setting_strata(self) -> None:
        """Offer setting strata only while the selected tracks fall into at least two setting groups."""
        assert self.run is not None
        selected = filter_periods(filter_taxa(self._range_filtered(), *self._taxa_filter()), *self._period_filter())
        counts = setting_counts(filter_settings(selected, self._setting_filter() or None))
        available = counts.height >= 2
        self.setting_check.setEnabled(available)
        if not available and self.setting_check.value():
            self.setting_check.set_value(False)
        n_settings = self._setting_counts.height
        self.setting_param.set_value(
            self._settings_text(counts) if available else
            "only one camera setting among the selected tracks" if n_settings >= 2 else
            "only one camera setting in this run" if n_settings else "no camera setting recorded in this run"
        )

    def _sampling_config(self) -> SamplingConfig | None:
        """Return the sampling parameters from the form. None if invalid, with the reason in '_start_problem'."""
        self._start_problem = ""
        values = {**self.filter_form.values(), **self.sampling_form.values()}
        cfg = SamplingConfig(seed=int(values.get("seed", VALIDATION_SEED_DEFAULT)))
        if values.get("taxa_rank_enabled"):
            cfg.taxon_filter_rank = values.get("taxa_rank")
            cfg.taxon_filter_values = list(values.get("taxa_values") or ())
        if values.get("period_granularity_enabled"):
            cfg.period_filter_granularity = values.get("period_granularity")
            cfg.period_filter_values = list(values.get("period_values") or ())
        if values.get("setting_values_enabled"):
            cfg.setting_filter_values = list(values.get("setting_values") or ())
        cfg.min_duration_s, cfg.max_duration_s = self._duration_filter()
        cfg.min_prob_weighted, cfg.max_prob_weighted = self._prob_filter()
        for low, high, name in ((cfg.min_duration_s, cfg.max_duration_s, "track duration"),
                                (cfg.min_prob_weighted, cfg.max_prob_weighted, "weighted probability")):
            if low is not None and high is not None and low > high:
                self._start_problem = f"The min. {name} must not be greater than the max. {name}."
                return None
        if values.get("stratum_rank_enabled"):
            cfg.stratum_rank = values.get("stratum_rank")
        cfg.stratum_setting = bool(values.get("stratum_setting_enabled"))
        if values.get("prob_edges_enabled"):
            try:
                cfg.prob_edges = parse_prob_edges(str(values.get("prob_edges", "")))
            except ValueError as e:
                self._start_problem = f"{e}."
                return None
        if values.get("max_per_stratum_enabled"):
            cfg.max_per_stratum = int(values.get("max_per_stratum", VALIDATION_MAX_PER_STRATUM_DEFAULT))
        if values.get("min_per_stratum_enabled"):
            cfg.min_per_stratum = int(values.get("min_per_stratum", VALIDATION_MIN_PER_STRATUM_DEFAULT))
        return cfg

    def _sample(self, cfg: SamplingConfig) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Return '(sampled tracks, stratum summary)' of a sampling config."""
        assert self.run is not None
        with_strata = assign_strata(cfg.select_tracks(self.run.tracks), cfg.stratum_rank, cfg.prob_edges,
                                    by_setting=cfg.stratum_setting)
        summary = stratum_summary(with_strata)
        sampled = sample_strata(with_strata, cfg.max_per_stratum, cfg.seed, cfg.min_per_stratum)
        return sampled, summary

    def _update_preview(self) -> None:
        """Recompute the subsample preview table and its summary line."""
        if self.run is None or self._updating:
            return
        cfg = self._sampling_config()
        if cfg is None:
            self.preview_table.setRowCount(0)
            self.preview_label.setText("No preview: the settings are invalid.")
            self._update_start_state()
            return
        sampled, summary = self._sample(cfg)
        sampled_counts = dict(sampled.group_by("stratum_id").len().iter_rows()) if not sampled.is_empty() else {}
        excluded = set(small_strata(summary, cfg.min_per_stratum))
        grayed = self.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText)
        self.preview_table.setRowCount(summary.height + 1)
        for i, row in enumerate(summary.to_dicts()):
            is_excluded = row["stratum_id"] in excluded
            n_sampled = sampled_counts.get(row["stratum_id"], 0)
            cells = [row["stratum_setting"] or "(all)", row["stratum_taxon"] or "(all)",
                     row["stratum_prob_bin"] or "(all)", str(row["n_population"]),
                     "excluded" if is_excluded else str(n_sampled)]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if j >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if is_excluded:
                    item.setForeground(grayed)
                    item.setToolTip(f"Fewer than {cfg.min_per_stratum} tracks: not validated")
                self.preview_table.setItem(i, j, item)
        total_row = summary.height
        bold = QFont()
        bold.setBold(True)
        for j, text in enumerate(["Total", "", "", str(int(summary["n_population"].sum()) if summary.height else 0),
                                  str(sampled.height)]):
            item = QTableWidgetItem(text)
            item.setFont(bold)
            if j >= 3:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.preview_table.setItem(total_row, j, item)
        n_run = self.run.tracks.height
        n_selected = int(summary["n_population"].sum()) if summary.height else 0
        self.selection_label.setText(
            f"All <b>{n_run}</b> tracks of the run are selected." if n_selected == n_run else
            f"<b>{n_selected}</b> of the {n_run} tracks of the run are selected."
        )
        n_used = summary.height - len(excluded)
        strata_note = (f", drawn from {n_used} of {summary.height} strata" if excluded else
                       f", drawn from {summary.height} strata" if summary.height > 1 else "")
        if excluded:
            n_dropped = int(summary.filter(pl.col("stratum_id").is_in(list(excluded)))["n_population"].sum())
            excluded_note = (f" {len(excluded)} strata with fewer than {cfg.min_per_stratum} tracks "
                             f"({n_dropped} tracks) are excluded.")
        else:
            excluded_note = ""
        if not sampled.height:
            self.preview_label.setText(f"<b>0</b> of the {n_selected} selected tracks will be validated."
                                       + excluded_note)
            self._start_problem = (f"No stratum reaches the minimum of {cfg.min_per_stratum} tracks - "
                                   "nothing to validate." if excluded else "The current selection contains no tracks.")
        else:
            self.preview_label.setText(
                (f"No subsample: all <b>{n_selected}</b> selected tracks will be validated."
                 if sampled.height == n_selected else
                 f"<b>{sampled.height}</b> of the {n_selected} selected tracks will be validated{strata_note}.")
                + excluded_note
            )
        self._preview_keys = [tuple(row) for row in sampled.select(TRACK_KEY_COLUMNS).iter_rows()]
        self._update_prefill_count()
        self._update_start_state()

    def _validator_name(self) -> str:
        """Return the validator name as typed (value() only updates when editing finishes)."""
        return self.validator_param.text.text().strip()  # type: ignore[union-attr]

    def _update_start_state(self) -> None:
        """Enable the start button when a session can be started, else say why next to it."""
        if self._install_locked:
            hint = "Installing the update ..."
        elif self._thread is not None:
            hint = "Loading ..."
        elif self.run is None:
            hint = "Select a processed run to start."
        elif self._start_problem:
            hint = f"<span style='color:{_error_color()}'>{html.escape(self._start_problem)}</span>"
        elif not self._validator_name():
            hint = "Enter a validator name to start."
        else:
            hint = ""
        self.start_btn.setEnabled(not hint)
        self.start_hint.setText(hint)

    def _refresh_prefill_sources(self) -> None:
        """List the sessions the new session can be pre-filled from; hide the row without any."""
        if self.run is None:
            return
        eligible = prefill_sources(list(self._sessions.values()), bool(self.blind_param.value()),
                                   self.run.final_provenance)
        items = {_fmt_prefill_source(info): str(info["csv_path"]) for info in eligible}
        if list(items.values()) != [value for _, value in self.prefill_sources_param.items()]:
            self.prefill_sources_param.set_items(items)
            self.prefill_sources_param.set_value([])
            # The popup is as wide as the combo, which fits the longest text but not the check box in front
            combo = self.prefill_sources_param.combo
            style = combo.style()
            combo.setMinimumWidth(combo.sizeHint().width() + style.pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth)
                                  + style.pixelMetric(QStyle.PixelMetric.PM_CheckBoxLabelSpacing))
        self.prefill_widget.setVisible(bool(items))
        self._update_prefill_count()

    def _prefill_sessions(self) -> list[ValidationSession]:
        """Return the ticked sessions to pre-fill the new session from, latest start first (loaded once each)."""
        if self.prefill_widget.isHidden():
            return []
        ticked = set(self.prefill_sources_param.value())
        listed = [path for _, path in self.prefill_sources_param.items()]  # latest start first
        sessions = []
        for path in listed:
            if path not in ticked:
                continue
            if path not in self._prefill_loaded:
                try:
                    self._prefill_loaded[path] = ValidationSession.load(Path(path))
                except (OSError, ValueError) as e:
                    logger.warning("Session not used for pre-filling: %s", e)
                    continue
            sessions.append(self._prefill_loaded[path])
        return sessions

    def _update_prefill_count(self) -> None:
        """Show how many of the sampled tracks the ticked sessions pre-fill."""
        sources = self._prefill_sessions()
        if not sources:
            self.prefill_count_label.setText("")
            return
        paths = tuple(str(source.csv_path) for source in sources)
        if self._prefill_selection is None or self._prefill_selection[0] != paths:
            self._prefill_selection = (paths, select_verdicts(sources))
        counts = prefill_counts(self._prefill_selection[1], self._preview_keys)
        individuals = linked_tracks(self._prefill_selection[1], self.run, self._preview_keys) if self.run else []
        n_added = sum(len(tracks) for tracks in individuals)
        self.prefill_count_label.setText(
            f"Pre-fills {counts.n_validated} of the {len(self._preview_keys)} sampled tracks with a verdict"
            + (f" and {counts.n_pending} with links, flags, tags or notes only" if counts.n_pending else "") + "."
            + (f" {counts.n_conflicting} of them {'has' if counts.n_conflicting == 1 else 'have'} different "
               "determinations in the selected sessions: the latest session's is used." if counts.n_conflicting
               else "")
            + (f" + {n_added} linked {'track' if n_added == 1 else 'tracks'} ({len(individuals)} "
               f"{'individual' if len(individuals) == 1 else 'individuals'}) added, so that no individual is cut "
               "(not in the statistics)." if n_added else ""))

    def _starting_tags(self) -> list[str]:
        """Return the tag list of a new session: the run's last updated session's, else the last one used."""
        if self.run is not None and (sessions := ValidationSession.list_sessions(self.run.root)):
            return list(sessions[0]["tags"])
        stored = str(_settings().value(_SETTINGS_KEY_TAGS, "") or "")
        return [tag for tag in stored.split(";") if tag]

    def _starting_morphospecies(self) -> list[dict[str, str]]:
        """Return the morphospecies list of a new session: the run's last updated session's (none without one)."""
        if self.run is not None and (sessions := ValidationSession.list_sessions(self.run.root)):
            return list(sessions[0]["morphospecies"])
        return []

    def _start_new(self) -> None:
        """Create, save and open a new session with the current settings."""
        if self.run is None or self.taxonomy is None:
            return
        validator = self._validator_name()
        if not validator:
            QMessageBox.warning(self, "Validator missing", "Please enter a validator name.")
            return
        cfg = self._sampling_config()
        if cfg is None:
            return
        sampled, _ = self._sample(cfg)
        if sampled.is_empty():
            QMessageBox.warning(self, "No tracks", "The current selection contains no tracks.")
            return
        # Pre-fill: the tracks of the linked individuals the sample cuts are added after it (no stratum)
        sources = self._prefill_sessions()
        if sources:
            keys = [tuple(row) for row in sampled.select(TRACK_KEY_COLUMNS).iter_rows()]
            individuals = linked_tracks(select_verdicts(sources), self.run, keys)
            sampled = add_tracks(sampled, self.run, [key for tracks in individuals for key in tracks])
        # Every session gets its own id and files
        session = ValidationSession.create(self.run, validator, sampled, cfg, self.taxonomy,
                                           blind=bool(self.blind_param.value()), tags=self._starting_tags(),
                                           morphospecies=self._starting_morphospecies())
        if sources:
            prefill_session(session, sources, self.run)
            for entry in session.meta["custom_taxa"]:
                self.taxonomy.add_lineages([{r: entry.get(r) for r in VALIDATION_RANKS}], "free_text")
        _settings().setValue(_SETTINGS_KEY_VALIDATOR, validator)
        try:
            session.save()
        except OSError as e:
            QMessageBox.critical(self, "Save error", f"Could not create the session files:\n\n{e}")
            return
        self.session_ready.emit(session)

    def set_theme_name(self, theme_name: str) -> None:
        """Show 'theme_name' in the selector without emitting theme_changed."""
        if self.theme_select.currentText() != theme_name:
            self.theme_select.blockSignals(True)
            self.theme_select.setCurrentText(theme_name)
            self.theme_select.blockSignals(False)

    def refresh_theme(self) -> None:
        """Re-render texts and items with theme colors."""
        if self._summary_error is not None:
            self._set_summary(self._summary_error, error=True)
        elif self.run is not None and self.taxonomy is not None:
            self._show_summary()
        if self.run is not None:
            self._refresh_sessions()  # the stale-run marker is an item color
            self._update_preview()  # the excluded strata use the disabled palette color

    @property
    def update_installing(self) -> bool:
        """Whether an update is being installed."""
        return self.update_btn is not None and self.update_btn.is_installing

    def _restart_args(self) -> list[str]:
        """Return the arguments that relaunch the validation window on the current run."""
        args = ["-m", "insectdetect_post.validation_gui"]
        run_root = self.run_param.value()
        return [*args, run_root] if run_root and Path(run_root).is_dir() else args

    @Slot()
    def _on_install_start(self) -> None:
        """Freeze the setup while the update is installed."""
        self.load_progress.setRange(0, 0)  # no progress reported
        self.load_progress.setVisible(True)
        self.summary_label.setText("Installing update ...")
        self._set_install_lock(True)

    @Slot(str)
    def _on_install_finish(self, status: str) -> None:
        """Release the setup after the update finished or failed."""
        self.load_progress.setVisible(False)
        self._set_install_lock(False)
        if self.run is not None:
            self._show_summary()
        else:
            self.summary_label.setText(status)

    def _set_install_lock(self, locked: bool) -> None:
        """Enable or disable everything that reads the installation."""
        self.data_form.setEnabled(not locked)
        self.sessions_box.setEnabled(not locked)
        self.selection_box.setEnabled(not locked)
        self.sampling_box.setEnabled(not locked)
        self._install_locked = locked
        self._update_start_state()

    def shutdown(self) -> None:
        """Stop the loader thread and the update button (when the window closes)."""
        self._cleanup_thread()
        if self.update_btn is not None:
            self.update_btn.shutdown()


class MultiExportDialog(QDialog):
    """Dialog of the validated CSV of several sessions: their priority order, the conflict rule and the checks."""

    def __init__(self, run: ValidationRun, infos: Sequence[dict[str, Any]], parent: QWidget | None = None) -> None:
        """Initialize the dialog.

        Args:
            run: Opened run.
            infos: list_sessions() entries of the selected sessions.
            parent: Parent widget.
        """
        super().__init__(parent)
        self.run = run
        # Latest start first: a later session usually corrects an earlier one
        self._infos = sorted(infos, key=lambda info: str(info["started"]), reverse=True)
        self._sessions: dict[str, ValidationSession] = {}
        self._load_errors: list[str] = []
        for info in self._infos:
            try:
                self._sessions[str(info["csv_path"])] = ValidationSession.load(Path(info["csv_path"]))
            except (OSError, ValueError) as e:
                self._load_errors.append(f"{Path(info['csv_path']).name}: {e}")
        self.setWindowTitle("Export validated CSV of several sessions")
        self.resize(760, 460)
        self._create_ui()
        self._refresh()

    def _create_ui(self) -> None:
        """Build the session list, its order buttons, the rule, the checks and the buttons."""
        layout = QVBoxLayout(self)
        intro = QLabel("Sessions higher in this list take precedence for tracks validated in several of them. "
                       "Move a session up to let its validations win. With lowest common ancestor, the order "
                       "only decides links, flags, tags and notes.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        row = QHBoxLayout()
        self.session_list = QListWidget()
        for info in self._infos:
            item = QListWidgetItem(_fmt_session_line(info))
            item.setData(Qt.ItemDataRole.UserRole, str(info["csv_path"]))
            item.setToolTip(_session_tooltip(info))
            self.session_list.addItem(item)
        self.session_list.setCurrentRow(0)
        self.session_list.currentRowChanged.connect(self._update_move_buttons)
        row.addWidget(self.session_list, 1)
        moves = QVBoxLayout()
        self.up_btn = StyledButton("Move up", COLOR_BTN_RESET)
        self.up_btn.clicked.connect(lambda: self._move(-1))
        self.down_btn = StyledButton("Move down", COLOR_BTN_RESET)
        self.down_btn.clicked.connect(lambda: self._move(1))
        moves.addWidget(self.up_btn)
        moves.addWidget(self.down_btn)
        moves.addStretch()
        row.addLayout(moves)
        layout.addLayout(row, 1)

        rule_row = QHBoxLayout()
        rule_row.addWidget(QLabel("A track validated in several sessions gets:"))
        self.rule_combo = QComboBox()
        self.rule_combo.addItem("the validation of the highest session (priority)", CONFLICT_RULE_PRIORITY)
        self.rule_combo.addItem("the deepest taxon all its sessions agree on (lowest common ancestor)",
                                CONFLICT_RULE_COMMON_ANCESTOR)
        self.rule_combo.setToolTip(
            "Priority: the validation of the highest session in the list.\n"
            "Lowest common ancestor: from class downwards, the ranks on which every session's determination agrees; "
            "the ranks below are indet.\nA track marked as not an arthropod in one session and determined in "
            "another becomes not determinable (indet. at every rank).\nWhichever rule you choose, links, flags, "
            "tags and notes come from the highest session that validated the track.")
        self.rule_combo.currentIndexChanged.connect(self._refresh)
        rule_row.addWidget(self.rule_combo, 1)
        layout.addLayout(rule_row)

        self.checks_label = QLabel()
        self.checks_label.setWordWrap(True)
        self.checks_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.checks_label)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.export_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.export_btn.setText("Export")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._update_move_buttons()

    def ordered_paths(self) -> list[Path]:
        """Return the session CSVs in the order of the list (highest priority first)."""
        return [Path(self.session_list.item(i).data(Qt.ItemDataRole.UserRole))
                for i in range(self.session_list.count())]

    def rule(self) -> str:
        """Return the chosen conflict rule."""
        return str(self.rule_combo.currentData())

    def _move(self, step: int) -> None:
        """Move the current session up (-1) or down (+1)."""
        row = self.session_list.currentRow()
        target = row + step
        if row < 0 or not 0 <= target < self.session_list.count():
            return
        item = self.session_list.takeItem(row)
        self.session_list.insertItem(target, item)
        self.session_list.setCurrentRow(target)
        self._refresh()

    def _update_move_buttons(self) -> None:
        """Enable the move buttons where the current session can move."""
        row = self.session_list.currentRow()
        self.up_btn.setEnabled(row > 0)
        self.down_btn.setEnabled(0 <= row < self.session_list.count() - 1)

    def _refresh(self) -> None:
        """Check the sessions and preview the tracks validated in several of them."""
        errors = list(self._load_errors)
        infos = {str(info["csv_path"]): info for info in self._infos}
        stale = [f"{info['validator']} ({_fmt_time(info['started'])})" for info in infos.values()
                 if source_csv_changed(info, self.run.final_provenance)]
        if stale:
            errors.append(f"'{self.run.final_path.name}' has changed since these sessions were started, so their "
                          f"tracks may no longer match: {', '.join(stale)}. Leave them out of the selection.")
        lines = [f"<span style='color:{_error_color()}'>{html.escape(e)}</span>" for e in errors]
        sessions = [self._sessions[str(p)] for p in self.ordered_paths() if str(p) in self._sessions]
        if not errors and sessions:
            if len({(s.meta["taxonomy"] or {}).get("sha256") for s in sessions}) > 1:
                lines.append("The sessions were started with different versions of the taxonomy list: a species "
                             "may appear under two names.")
            selection = select_verdicts(sessions, self.rule())
            several = [sel for sel in selection.verdicts.values() if len(sel.candidates) > 1]
            counts = {conflict: sum(1 for sel in several if sel.conflict == conflict)
                      for conflict in VALIDATION_CONFLICTS}
            if several:
                n = len(several)
                lines.append(f"{n} {'track is' if n == 1 else 'tracks are'} validated in several sessions "
                             f"({_fmt_conflict_counts(counts, n)}); validation_conflicts.csv lists their validations.")
            else:
                lines.append("No track is validated in more than one of these sessions.")
            if selection.moved_links:
                moved, dropped = selection.n_links_moved, selection.n_links_dropped
                lines.append("Same-individual links to a track whose verdict is 'not an arthropod': "
                             + (f"{moved} moved to the tracks it was linked to, as within a session" if moved else "")
                             + ("; " if moved and dropped else "")
                             + (f"{dropped} left out (it was linked to no track)" if dropped else "")
                             + " (listed in provenance.json).")
        self.checks_label.setText("<br>".join(lines))
        self.export_btn.setEnabled(not errors and bool(sessions))
        self._update_move_buttons()


class TrackInfoPanel(QWidget):
    """Header above the crops: the current track's metadata, the model's prediction and its candidate taxa."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the track info panel.

        Args:
            parent: Parent widget.
        """
        super().__init__(parent)
        self._shown: tuple[ValidationRun, TrackKey, dict[str, Any], Lineage] | None = None  # for refresh_theme()
        self._create_ui()

    def _create_ui(self) -> None:
        """Build the title, the metadata line, the blind-mode note and the model prediction box."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.title_label = QLabel("No track")
        font = self.title_label.font()
        font.setPointSize(font.pointSize() + 2)
        font.setBold(True)
        self.title_label.setFont(font)
        self.title_label.setMinimumWidth(1)
        layout.addWidget(self.title_label)
        self.meta_label = QLabel("")
        self.meta_label.setWordWrap(True)
        layout.addWidget(self.meta_label)

        pred_inner = QWidget()
        pred_layout = QVBoxLayout(pred_inner)
        pred_layout.setContentsMargins(6, 2, 6, 6)
        # Only the predicted name is selectable, so it can be copied (e.g. for a web search)
        self.pred_name_label = _TaxonNameLabel("-")
        name_font = self.pred_name_label.font()
        self._base_pt = name_font.pointSize() if name_font.pointSize() > 0 else 9
        name_font.setPointSize(self._base_pt + 3)
        name_font.setBold(True)
        self.pred_name_label.setFont(name_font)
        self.pred_details_label = QLabel("")
        self.pred_details_label.setWordWrap(True)
        self.pred_details_label.setTextFormat(Qt.TextFormat.RichText)
        details_font = self.pred_details_label.font()
        details_font.setPointSize(self._base_pt + 1)
        self.pred_details_label.setFont(details_font)
        pred_layout.addWidget(self.pred_name_label, 0, Qt.AlignmentFlag.AlignLeft)
        pred_layout.addWidget(self.pred_details_label)
        self.pred_lineage_label = QLabel("")
        self.pred_lineage_label.setWordWrap(True)
        pred_layout.addWidget(self.pred_lineage_label)
        self.candidates_table = QTableWidget(0, 4)
        self.candidates_table.setHorizontalHeaderLabels(["Candidate", "Weighted probability", "Mean probability",
                                                         "Crops (1st/2nd)"])
        for col, tip in enumerate((
            "Taxon that was among the model's two best guesses in at least one crop of this track",
            ("Mean probability × crops (1st/2nd) / all crops of the track: what the candidates are ranked by, "
             "so a taxon seen in few crops of the track ends up low"),
            "Mean of the model's probability for this taxon over those crops only, not over all crops of the track",
            "Crops of the track in which this taxon was the model's first or second choice",
        )):
            _header_item(self.candidates_table, col).setToolTip(tip)
        self.candidates_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            self.candidates_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.candidates_table.verticalHeader().setVisible(False)
        self.candidates_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.candidates_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        # Show only two rows, the rest needs scrolling
        self.candidates_table.horizontalScrollBar().rangeChanged.connect(lambda *_: self._cap_candidates())
        self._cap_candidates()
        self.candidates_table.setToolTip("Alternative predictions for this track, ranked by weighted probability"
                                         "; scroll for further candidates")
        pred_layout.addWidget(self.candidates_table)
        self.pred_box = create_groupbox(
            "Model prediction", COLOR_GROUP_CLASSIFICATION, pred_inner)  # type: ignore[arg-type]
        self.blind_label = QLabel("Blind determination: the model prediction is shown after your determination.")
        self.blind_label.setWordWrap(True)
        self.blind_label.setVisible(False)
        layout.addWidget(self.blind_label)
        layout.addWidget(self.pred_box)

    def set_prediction_visible(self, visible: bool) -> None:
        """Show the model prediction, or the blind-mode note instead."""
        self.pred_box.setVisible(visible)
        self.blind_label.setVisible(not visible)

    def show_track(self, run: ValidationRun, key: TrackKey, row: dict[str, Any], model: Lineage) -> None:
        """Show the metadata, prediction and candidates of a track."""
        self._shown = (run, key, row, model)
        device_id, session_id, track_id = key
        device = _device_name(device_id, run.device_numbers)
        self.title_label.setText(f"Track ID {track_id}   ·   {device}   ·   recording session {session_id}")
        self.title_label.setToolTip(self.title_label.text())
        parts = [
            f"{_fmt_time(row.get('start_time'))} - {_fmt_time(row.get('end_time'))[11:] or '-'}",
            f"{_fmt(row.get('duration_s'), 1)} s",
            f"{row.get('track_imgs', '-')} crops",
            f"mean detection confidence {_fmt(row.get('det_conf_mean'))}",
        ]
        if row.get("bbox_length_mm_mean") is not None:
            parts.append(f"mean size ≈ {_fmt(row.get('bbox_length_mm_mean'), 1)} × "
                         f"{_fmt(row.get('bbox_width_mm_mean'), 1)} mm")
        if row.get(SETTING_COLUMN):
            parts.append(f"camera setting: {row[SETTING_COLUMN]}")
        self.meta_label.setText("   ·   ".join(parts))
        self.meta_label.setToolTip(
            "Sizes are estimated from the detection box and the frame size in mm of the run: the longer "
            "× the shorter side, averaged over the crops of the track" if row.get("bbox_length_mm_mean")
            is not None else ""
        )

        lineage = " › ".join(str(model[r]) for r in VALIDATION_RANKS if model.get(r))
        candidates = run.candidates_for(key)
        self.pred_name_label.setText(row.get("pred") or "-")
        self.pred_details_label.setText(
            f"weighted probability <b>{_fmt(row.get('pred_prob_weighted'))}</b>"
            f" · mean probability {_fmt(row.get('pred_prob_mean'))}"
            f" · {self._crops_text(candidates, row)}"
        )
        self.pred_lineage_label.setText(lineage)
        self.pred_lineage_label.setStyleSheet(f"color: {active_theme().subtext0.name()}")
        self.candidates_table.setRowCount(candidates.height)
        for i, cand in enumerate(candidates.to_dicts()):
            values = [str(cand.get("candidate", "-")), _fmt(cand.get("candidate_prob_weighted"), 3),
                      _fmt(cand.get("candidate_prob_mean"), 3), str(cand.get("candidate_imgs", "-"))]
            for j, text in enumerate(values):
                item = QTableWidgetItem(text)
                if j > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.candidates_table.setItem(i, j, item)

    def refresh_theme(self) -> None:
        """Re-render the shown track with the theme colors."""
        if self._shown is not None:
            self.show_track(*self._shown)

    @staticmethod
    def _crops_text(candidates: pl.DataFrame, row: dict[str, Any]) -> str:
        """Return the crops with the prediction as 1st choice ('top1_imgs'), else 'pred_imgs'."""
        track_imgs = row.get("track_imgs", "-")
        if not candidates.is_empty() and "top1_imgs" in candidates.columns:
            match = candidates.filter(pl.col("candidate") == row.get("pred"))
            best = match if not match.is_empty() else candidates.head(1)
            return f"1st choice in {best['top1_imgs'][0]} / {track_imgs} crops"
        return f"{row.get('pred_imgs', '-')} / {track_imgs} crops (1st/2nd)"

    def _cap_candidates(self) -> None:
        """Cap the candidates table at two rows, plus the scrollbar if shown."""
        table = self.candidates_table
        scrollbar = table.horizontalScrollBar()
        scrolls = scrollbar.maximum() > scrollbar.minimum()
        table.setMaximumHeight(
            table.horizontalHeader().sizeHint().height()
            + 2 * table.verticalHeader().defaultSectionSize()
            + (scrollbar.sizeHint().height() if scrolls else 0)
            + 2 * table.frameWidth()
        )


class _TaxonNameLabel(QLabel):
    """Selectable taxon name: double-click selects the whole name, not one word."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setToolTip("Double-click to select the name, then copy it with Ctrl+C")

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.setSelection(0, len(self.text()))
        event.accept()


class _HScrollRow(QScrollArea):
    """Row of widgets that scrolls horizontally instead of wrapping.

    The height is the content height plus the scrollbar: either always ('reserve_scrollbar'), so the
    widgets below do not move when the content starts to overflow, or only while the scrollbar is shown.
    """

    def __init__(self, layout: QHBoxLayout, content_height: int | None = None,
                 reserve_scrollbar: bool = False) -> None:
        """Initialize the row.

        Args:
            layout: Layout with the widgets of the row.
            content_height: Fixed height (px) of the content (default: the content's size hint).
            reserve_scrollbar: Always reserve the scrollbar height.
        """
        super().__init__()
        self._content_height = content_height
        self._reserve_scrollbar = reserve_scrollbar
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.viewport().setAutoFillBackground(False)
        self._inner = QWidget()
        self._inner.setAutoFillBackground(False)
        self._inner.setLayout(layout)
        self.setWidget(self._inner)
        self.horizontalScrollBar().rangeChanged.connect(self._update_height)
        self._update_height()

    def _update_height(self) -> None:
        """Fit the height to the content, plus the scrollbar if reserved or shown."""
        content_height = self._content_height
        if content_height is None:
            content_height = self._inner.sizeHint().height()
        if self._reserve_scrollbar or self.horizontalScrollBar().maximum() > 0:
            content_height += self.style().pixelMetric(self.style().PixelMetric.PM_ScrollBarExtent)
        self.setFixedHeight(content_height)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Scroll the row horizontally with the vertical mouse wheel."""
        bar = self.horizontalScrollBar()
        delta = event.angleDelta().y()
        if bar.maximum() > 0 and delta and not event.angleDelta().x():
            bar.setValue(bar.value() - delta * bar.singleStep() * 3 // 120)
            event.accept()
        else:
            super().wheelEvent(event)


class _ChipRow(_HScrollRow):
    """Row of the verdict panel that holds chips ('add_widget' / 'clear') or one rich-text label.

    The height always includes the scrollbar, so the verdict panel does not move between tracks.
    """

    # Padding, so chips do not touch the row edges
    _PAD = 3

    def __init__(self, content_height: int) -> None:
        """Initialize the row.

        Args:
            content_height: Height (px) of a chip or label.
        """
        layout = QHBoxLayout()
        layout.setContentsMargins(0, self._PAD, 0, self._PAD)
        layout.setSpacing(6)
        layout.addStretch(1)
        super().__init__(layout, content_height=content_height + 2 * self._PAD + 2, reserve_scrollbar=True)
        self._layout = layout

    def add_widget(self, widget: QWidget) -> None:
        """Append a widget before the trailing stretch."""
        self._layout.insertWidget(self._layout.count() - 1, widget)

    def clear(self) -> None:
        """Remove every widget and scroll back to the start."""
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self.horizontalScrollBar().setValue(0)

    def count(self) -> int:
        """Return the number of widgets in the row."""
        return self._layout.count() - 1

    def widget_at(self, index: int) -> QWidget | None:
        """Return the widget at 'index', or None."""
        item = self._layout.itemAt(index)
        return item.widget() if item is not None else None


class VerdictPanel(QWidget):
    """Form for the validator's verdict on the current track: one-click actions, flags, taxon per rank, tags, notes.

    Signals:
        verdict_changed(object): The edited 'Verdict' after a user action.
        reset_requested(): The 'Reset' button was pressed.
        action_done(): A one-click verdict was applied.
        custom_taxon_added(str, object): '(rank, lineage)' typed as free text.
        batch_action(str, object): A one-click action for the selected tracks.
        apply_to_selection_requested(): 'Copy determination to selection' was pressed.
        apply_to_linked_requested(): 'Copy determination' (to the linked tracks) was pressed.
        link_requested(): 'Same individual' was pressed for the shown track alone.
        notes_changed(str): The notes text after a keystroke.
        tag_added(str): A new tag entered with the '+' chip.
        tag_moved(str, int): '(tag, index)' to move the tag to in the tag list.
        tag_removal_requested(str): 'Delete' was chosen for a tag.
        morphospecies_overview_requested(): The button next to the morphospecies field was pressed.
        jump_requested(str): Track ID of the same device and session to show.
        show_all_toggled(bool): 'Show all tracks' (of the individual in the crop view) was toggled.
    """
    verdict_changed = Signal(object)
    notes_changed = Signal(str)
    tag_added = Signal(str)
    tag_moved = Signal(str, int)
    tag_removal_requested = Signal(str)
    morphospecies_overview_requested = Signal()
    reset_requested = Signal()
    action_done = Signal()
    custom_taxon_added = Signal(str, object)
    batch_action = Signal(str, object)
    apply_to_selection_requested = Signal()
    link_requested = Signal()
    apply_to_linked_requested = Signal()
    jump_requested = Signal(str)
    show_all_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the verdict panel.

        Args:
            parent: Parent widget.
        """
        super().__init__(parent)
        self._taxonomy = TaxonomyIndex()
        self._model: Lineage = dict.fromkeys(VALIDATION_RANKS)
        self._model_rank = "species"
        self._verdict = Verdict()
        self._batch_counts = (0, 0)  # selected tracks, of them other than the shown one (set_batch_count())
        self._loading = False
        self._blind = False
        self._full_models: dict[str, QStringListModel] = {}
        self._link_candidates: list[dict[str, Any]] = []  # earlier tracks offered for 'same individual'
        self._link_group: list[dict[str, Any]] = []  # all tracks of the individual (incl. this one)
        self._member_tooltips: dict[str, str] = {}  # member track ID -> its tooltip in the member list
        self._hovered_member = ""  # member under the mouse in the member list
        self._link_order_hint = False  # list not in chronological order
        self._recent: list[Lineage] = []
        self._chip_lineages: list[Lineage] = []  # lineages of the shown recent chips, left to right
        self._tags: list[str] = []  # tag list of the session, see set_tags()
        self._morphospecies_names: Callable[[str], list[str]] = lambda _genus: []  # morphospecies of a genus
        self._prefill_note = ""  # where the shown track's entry was pre-filled from, see set_prefill_note()
        self._author: str | None = None  # who determined it if not the session's validator, see set_prefill_note()
        self._batch_link: tuple[bool, str] | None = None  # link button for a selection, see set_batch_link()
        self._create_ui()

    def _create_ui(self) -> None:
        """Build the panel top to bottom: quick verdicts, determination, flags, tags, notes, status and batch banner."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)
        small_font = self.font()
        small_font.setPointSize(max(self.font().pointSize() - 1, 7))

        def toggle_button(text: str, tooltip: str, color: str, small: bool = True) -> QPushButton:
            """Return a checkable button filled with 'color' while checked (small: a compact secondary control)."""
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setToolTip(tooltip)
            btn.setStyleSheet((_FLAG_BTN_STYLE if small else _ACTION_BTN_STYLE)
                              + f"QPushButton:checked {{ background-color: {color}; color: #F5F5F5; }}")
            if small:
                btn.setFont(small_font)
                btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            return btn

        # Quick verdicts: Agree, agree down to a rank, not an arthropod, not determinable
        actions = QGridLayout()
        actions.setSpacing(6)
        self.agree_btn = StyledButton("Agree  (A)", COLOR_VERDICT["agree"], font_size=10)
        self.agree_btn.setToolTip(_AGREE_TOOLTIP)
        self.agree_btn.clicked.connect(self._on_agree)
        actions.addWidget(self.agree_btn, 0, 0, 1, 2)
        chips = QHBoxLayout()
        chips.setSpacing(4)
        self.chip_buttons: dict[str, StyledButton] = {}
        for i, rank in enumerate(VALIDATION_RANKS, start=1):
            chip = StyledButton(f"{_RANK_LABELS[rank]}  ({i})", COLOR_VERDICT["partial"], font_size=8)
            chip.clicked.connect(lambda _=False, r=rank: self.agree_down_to(r))
            chip.setMinimumWidth(40)
            chip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            chips.addWidget(chip)
            self.chip_buttons[rank] = chip
        actions.addLayout(chips, 1, 0, 1, 2)
        self.fp_btn = toggle_button("Not an arthropod  (F)",
                                    "False positive detection: background, plant, shadow, etc.",
                                    COLOR_VERDICT["false_positive"], small=False)
        self.fp_btn.toggled.connect(self._on_fp_toggled)
        self.all_indet_btn = toggle_button("Not determinable  (U)",
                                           "An arthropod, but no rank can be determined (all ranks indet.)",
                                           COLOR_VERDICT["indeterminate"], small=False)
        self.all_indet_btn.clicked.connect(self._on_all_indet_clicked)
        # Buttons may shrink below their text width (elided)
        for btn in (self.agree_btn, self.fp_btn, self.all_indet_btn):
            btn.setMinimumWidth(60)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        actions.addWidget(self.fp_btn, 2, 0)
        actions.addWidget(self.all_indet_btn, 2, 1)
        layout.addLayout(actions)
        layout.addSpacing(_SECTION_GAP)

        # Recent identifications
        self.recent_label = QLabel("Recent  (D):")
        layout.addWidget(self.recent_label)
        probe = QToolButton()  # reserves the row height when no chips are shown
        probe.setText("ID 0")
        probe.setStyleSheet(_CHIP_STYLE)
        self.recent_row = _ChipRow(probe.sizeHint().height())
        layout.addWidget(self.recent_row)
        layout.addSpacing(_SECTION_GAP)

        # Determination: one taxon combo per rank, with its indet. button and the model's name
        combos = QFormLayout()
        combos.setContentsMargins(0, 4, 0, 0)
        combos.setSpacing(4)
        combos.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.combos: dict[str, TaxonCombo] = {}
        self.indet_buttons: dict[str, QToolButton] = {}
        self.model_labels: dict[str, QLabel] = {}
        for rank in VALIDATION_RANKS:
            combo = TaxonCombo(rank)
            combo.committed.connect(lambda text, r=rank: self._on_taxon_committed(r, text))
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            row_layout.addWidget(combo, 1)
            indet_btn = QToolButton()
            indet_btn.setText("?")
            indet_btn.setCheckable(True)
            indet_btn.setFixedWidth(26)
            indet_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            indet_btn.setStyleSheet(
                f"QToolButton {{ font-weight: bold; }}"
                f"QToolButton:checked {{ background-color: {COLOR_VERDICT['indeterminate']}; color: #F5F5F5; }}"
            )
            indet_btn.clicked.connect(lambda checked=False, r=rank: self._on_indet_clicked(r, checked))
            row_layout.addWidget(indet_btn, 0)
            model_label = QLabel("")
            model_label.setFixedWidth(20)
            model_label.setToolTip("Model prediction at this rank")
            row_layout.addWidget(model_label, 0)
            combos.addRow(f"{_RANK_LABELS[rank]}:", row_widget)
            self.combos[rank] = combo
            self.indet_buttons[rank] = indet_btn
            self.model_labels[rank] = model_label

        # Morphospecies row below the species, its overview button in the column of the indet. buttons
        self.morph_combo = TaxonCombo(MORPHOSPECIES_KEY, leading_item=None,
                                      placeholder="e.g. 'red-tailed' or 'green-metallic'")
        self.morph_combo.setToolTip(_MORPHOSPECIES_TOOLTIP)
        if (edit := self.morph_combo.lineEdit()) is not None:
            edit.setMaxLength(VALIDATION_MORPHOSPECIES_MAX_CHARS + len("sp. "))  # a leading 'sp.' is dropped
        self.morph_combo.committed.connect(self._on_morphospecies_committed)
        self.morph_edit_btn = QToolButton()
        self.morph_edit_btn.setText("\u2710")  # a pencil without an emoji form (U+270F is drawn as one)
        self.morph_edit_btn.setFixedWidth(26)
        self.morph_edit_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.morph_edit_btn.setToolTip("Morphospecies of this session: overview, rename, delete")
        self.morph_edit_btn.clicked.connect(lambda: self.morphospecies_overview_requested.emit())
        morph_widget = QWidget()
        morph_layout = QHBoxLayout(morph_widget)
        morph_layout.setContentsMargins(0, 0, 0, 0)
        morph_layout.setSpacing(4)
        morph_layout.addWidget(self.morph_combo, 1)
        morph_layout.addWidget(self.morph_edit_btn, 0)
        morph_layout.addSpacing(24)  # under the model marks (20 px plus the layout spacing)
        combos.addItem(QSpacerItem(0, 2))  # a little apart from the ranks: an alternative to the species, no rank
        combos.addRow("Morphosp.:", morph_widget)
        layout.addLayout(combos)

        # Sex and qualifiers of the determination in one row
        self.sex_buttons: dict[str, QPushButton] = {}
        for sex, label in _SEX_LABELS.items():
            btn = toggle_button(label, f"Sex of the individual: {sex}, if clearly visible (optional)",
                                COLOR_VERDICT["partial"])
            btn.clicked.connect(lambda checked=False, s=sex: self._on_sex_clicked(s, checked))
            self.sex_buttons[sex] = btn
        self.inc_btn = toggle_button(
            "inc.  uncertain", "Uncertain determination (inc.): the characteristic features are visible, but you are "
            "not certain of the taxon - written after its rank, e.g. Syrphidae fam. inc. (I)",
            COLOR_VERDICT["partial"])
        self.inc_btn.toggled.connect(self._on_inc_toggled)
        self.agg_btn = toggle_button(
            "agg.  aggregate", "Aggregate determination (agg.): a group of closely related species that cannot be "
            "separated on images, named after the entered species, e.g. Bombus lucorum agg. (G)",
            COLOR_VERDICT["partial"])
        self.agg_btn.toggled.connect(self._on_agg_toggled)
        qualifiers = QHBoxLayout()
        qualifiers.setContentsMargins(0, 4, 0, 0)
        qualifiers.setSpacing(6)
        for btn in (*self.sex_buttons.values(), self.inc_btn, self.agg_btn):
            qualifiers.addWidget(btn)
        qualifiers.addStretch(1)
        layout.addLayout(qualifiers)

        # Copy the determination to the selection, in its own row (enabled when several tracks are selected)
        self.apply_selection_btn = StyledButton("", COLOR_BTN_VALIDATE, font_size=8)
        self.apply_selection_btn.setToolTip("Copies taxon, sex and qualifiers of the shown track to the other "
                                            "selected tracks; the shown track is confirmed too if it is still to do")
        self.apply_selection_btn.setMinimumWidth(60)  # may shrink below its text width
        self.apply_selection_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.apply_selection_btn.clicked.connect(self.apply_to_selection_requested.emit)
        copy_row = QHBoxLayout()
        copy_row.setContentsMargins(0, 4, 0, 0)
        copy_row.addWidget(self.apply_selection_btn)
        layout.addLayout(copy_row)
        self.set_batch_count(0)
        layout.addSpacing(_SECTION_GAP)

        # Flags: each button labels the dropdown or text next to it
        # All track-linking rows sit in a tinted box
        self.link_box = QFrame()
        self.link_box.setObjectName("linkBox")
        link_rows = QGridLayout(self.link_box)
        margin = 4  # inside the box
        link_rows.setContentsMargins(margin, margin, margin, margin)
        inset = margin + 1  # margin plus the 1 px border
        flags = QGridLayout()
        flags.setContentsMargins(inset, 0, inset, 0)
        for grid in (link_rows, flags):
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(4)
            grid.setColumnStretch(1, 1)
        self.link_btn = toggle_button("Same individual  (L)", _LINK_BTN_TOOLTIP, COLOR_FLAG_SAME_INDIVIDUAL)
        self.link_btn.toggled.connect(self._on_link_toggled)
        self._apply_link_style()
        # What L does on the shown track or the selection (see _render_links()), cut off in a narrow panel
        self.link_text = ElidedLabel()
        self.link_text.setFont(small_font)
        link_rows.addWidget(self.link_btn, 0, 0)
        link_rows.addWidget(self.link_text, 0, 1)
        # The individual's actions in the button column, the member list below them over the full width
        self.apply_linked_btn = QPushButton("Copy determination")
        self.apply_linked_btn.setStyleSheet(_FLAG_BTN_STYLE)
        self.apply_linked_btn.setFont(small_font)
        self.apply_linked_btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.apply_linked_btn.clicked.connect(self.apply_to_linked_requested.emit)
        link_rows.addWidget(self.apply_linked_btn, 1, 0)
        self.show_all_btn = CompactButton("Show all tracks")
        self.show_all_btn.setCheckable(True)
        self.show_all_btn.setFont(small_font)
        self.show_all_btn.toggled.connect(self.show_all_toggled.emit)
        link_rows.addWidget(self.show_all_btn, 1, 1, Qt.AlignmentFlag.AlignLeft)
        self.individual_row = _ChipRow(self.fontMetrics().lineSpacing())
        self.individual_label = QLabel("")
        self.individual_label.setTextFormat(Qt.TextFormat.RichText)
        self.individual_label.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.individual_label.linkActivated.connect(lambda href: self.jump_requested.emit(str(href)))
        self.individual_label.linkHovered.connect(self._on_member_hovered)
        self.individual_label.installEventFilter(self)
        self.individual_row.add_widget(self.individual_label)
        self.individual_row.viewport().setStyleSheet("background: transparent;")
        link_rows.addWidget(self.individual_row, 2, 0, 1, 2)
        self.multiple_btn = toggle_button("Multiple individuals  (M)",
                                          "More than one individual in the crop or track (choose the type next "
                                          "to it); with different taxa, left out of the accuracy and precision "
                                          "statistics by default",
                                          COLOR_FLAG_MULTIPLE_INDIVIDUALS)
        self.multiple_btn.toggled.connect(self._on_multiple_toggled)
        self.multiple_type = QComboBox()
        for kind in MULTIPLE_INDIVIDUALS_TYPES:
            self.multiple_type.addItem(MULTIPLE_INDIVIDUALS_LABELS.get(kind, kind), kind)
        self.multiple_type.currentIndexChanged.connect(self._on_multiple_type_changed)
        self.multiple_type.setEnabled(False)
        flags.addWidget(self.multiple_btn, 0, 0)
        flags.addWidget(self.multiple_type, 0, 1)
        self.quality_btn = toggle_button(
            "Low image quality  (Q)", "Blurry, too small, partially visible or occluded (choose the reason next to "
            "it); left out of the accuracy and precision statistics by default",
            COLOR_FLAG_LOW_QUALITY)
        self.quality_btn.toggled.connect(self._on_quality_toggled)
        self.quality_reason = QComboBox()
        for reason in IMAGE_QUALITY_REASONS:
            self.quality_reason.addItem(_IMAGE_QUALITY_REASON_LABELS.get(reason, reason), reason)
        self.quality_reason.currentIndexChanged.connect(self._on_quality_reason_changed)
        self.quality_reason.setEnabled(False)
        flags.addWidget(self.quality_btn, 1, 0)
        flags.addWidget(self.quality_reason, 1, 1)
        for combo in (self.quality_reason, self.multiple_type):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            combo.setMinimumContentsLength(8)
        self.apply_linked_btn.setText(_apply_linked_label(99))
        width = max(btn.sizeHint().width()
                    for btn in (self.link_btn, self.apply_linked_btn, self.multiple_btn, self.quality_btn))
        self.apply_linked_btn.setText(_apply_linked_label(0))
        for grid in (link_rows, flags):
            grid.setColumnMinimumWidth(0, width)
        layout.addWidget(self.link_box)
        layout.addLayout(flags)
        layout.addSpacing(_SECTION_GAP)

        # Tags: one chip per tag of the session, filled while the shown track carries it
        tags_label = QLabel(f"Tags  (Alt+1-{_TAG_SHORTCUTS}):")
        tags_label.setToolTip(f"Your own labels for what tracks have in common; Alt+1 ... Alt+{_TAG_SHORTCUTS} "
                              f"toggle the first {_TAG_SHORTCUTS} tags; right-click a tag to move or delete it")
        layout.addWidget(tags_label)
        self.tag_row = _ChipRow(probe.sizeHint().height())
        self.tag_chips: dict[str, QToolButton] = {}
        layout.addWidget(self.tag_row)
        self._render_tags()

        # Notes: one line with a length limit
        layout.addWidget(QLabel("Notes:"))
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("Optional short note, e.g. on unclear taxonomy ...")
        self.notes_edit.setMaxLength(VALIDATION_NOTES_MAX_CHARS)
        self.notes_edit.textChanged.connect(self._on_notes_edited)
        layout.addWidget(self.notes_edit)

        # Status label that shows the current verdict (full line as tooltip)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.status_label.setFixedHeight(self.fontMetrics().lineSpacing() * 2 + 2)
        self.status_label.setMinimumWidth(1)
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.status_label)

        # Reset button
        self.reset_btn = QPushButton("Reset  (Ctrl+R)")
        self.reset_btn.setToolTip("Discard everything recorded for this track, including its links (with "
                                  "a selection: for all selected tracks), and start again")
        self.reset_btn.setStyleSheet(_FLAG_BTN_STYLE)
        self.reset_btn.setFont(small_font)
        self.reset_btn.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.reset_btn.clicked.connect(self.reset_requested.emit)
        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        reset_row.addWidget(self.reset_btn)
        layout.addLayout(reset_row)

    def set_taxonomy(self, taxonomy: TaxonomyIndex) -> None:
        """Use a taxonomy index for the combos (the type-ahead models are rebuilt)."""
        self._taxonomy = taxonomy
        self._full_models = {}

    def set_blind(self, blind: bool) -> None:
        """Set blind mode: prefill indet. and hide the model until a determination is entered."""
        self._blind = blind

    @property
    def blind_hidden(self) -> bool:
        """Whether the model prediction is hidden (blind, not yet determined)."""
        return self._blind and not self._verdict.validated

    def set_tags(self, tags: list[str]) -> None:
        """Show the session's tag list as chips, in shortcut order."""
        self._tags = list(tags)
        self._render_tags()

    def set_morphospecies_source(self, names: Callable[[str], list[str]]) -> None:
        """Set where the morphospecies come from: 'names' returns the listed names of a genus."""
        self._morphospecies_names = names

    def refresh_morphospecies(self) -> None:
        """Update the morphospecies row after the session stored a change (a new name is listed by then)."""
        was_loading = self._loading
        self._loading = True
        self._sync_morphospecies(not self._verdict.false_positive)
        self._loading = was_loading

    def set_batch_count(self, count: int, copy_targets: int = 0) -> None:
        """Update the button that copies the determination to the selection.

        Args:
            count: Selected tracks.
            copy_targets: Selected tracks other than the shown one (0 disables the button).
        """
        self._batch_counts = (count, copy_targets)
        self._render_apply_selection()

    def _render_apply_selection(self) -> None:
        """Enable 'Copy determination' for the selection, not for a shown track marked as not an arthropod."""
        count, copy_targets = self._batch_counts
        false_positive = self._verdict.false_positive
        self.apply_selection_btn.setEnabled(copy_targets > 0 and not false_positive)
        if count > 1 and false_positive:
            text = "Copy determination (shown track not an arthropod)"
        elif copy_targets:
            text = f"Copy determination to {copy_targets} selected track{'s' if copy_targets > 1 else ''}"
        elif count > 1:
            text = "Copy determination (shown track not selected)"
        else:
            text = "Copy determination (select several tracks)"
        self.apply_selection_btn.setText(text)

    def load(self, model: Lineage, verdict: Verdict | None, model_rank: str, recent: list[Lineage]) -> None:
        """Show a track, prefilled from the stored verdict or the model."""
        self._loading = True
        self._model = dict(model)
        self._model_rank = model_rank
        pending = verdict if verdict is not None and not verdict.validated else None
        if verdict is not None and verdict.validated:
            self._verdict = verdict.copy()
        elif self._blind:
            self._verdict = Verdict(val=dict.fromkeys(VALIDATION_RANKS, INDET_LABEL), val_source="taxonomy_list")
        else:
            self._verdict = Verdict(val=self._model_prefill(), val_source="model")
        if pending is not None:
            # Keep pending links, flags, tags, notes and attributes
            self._verdict.notes = pending.notes
            self._verdict.image_quality, self._verdict.image_quality_reason = (
                pending.image_quality, pending.image_quality_reason)
            self._verdict.multiple_individuals = pending.multiple_individuals
            self._verdict.same_individual_as = pending.same_individual_as
            self._verdict.qualifier, self._verdict.sex = pending.qualifier, pending.sex
            self._verdict.tags = pending.tags
        for rank in VALIDATION_RANKS:
            chip = self.chip_buttons[rank]
            if chip.isVisibleTo(self) != (rank_index(rank) < rank_index(model_rank)):
                chip.setVisible(rank_index(rank) < rank_index(model_rank))
            chip.setEnabled(rank_index(rank) <= rank_index(model_rank) and bool(model.get(rank)))
            self.model_labels[rank].setText("")
        self._recent = list(recent)
        self._sync_widgets()
        self._loading = False

    def current_verdict(self) -> Verdict:
        """Return a copy of the verdict shown in the form."""
        return self._verdict.copy()

    @staticmethod
    def prefill_for(model: Lineage, model_rank: str) -> dict[str, str | None]:
        """Return the model lineage down to 'model_rank', indet. below."""
        val: dict[str, str | None] = {}
        for rank in VALIDATION_RANKS:
            if rank_index(rank) <= rank_index(model_rank) and model.get(rank):
                val[rank] = model[rank]
            else:
                val[rank] = INDET_LABEL
        return val

    def apply_lineage(self, lineage: Lineage) -> None:
        """Apply a full/partial lineage (recent identification chip), also to the selected tracks."""
        new_val: Lineage = {r: (lineage.get(r) or INDET_LABEL) for r in VALIDATION_RANKS}
        if label := lineage.get(MORPHOSPECIES_KEY):
            new_val[MORPHOSPECIES_KEY] = label
        self._store_val(new_val, one_click=True)
        self.batch_action.emit("apply_lineage", new_val)

    def apply_first_recent(self) -> None:
        """Apply the lineage of the leftmost recent identification chip (shortcut)."""
        if self._chip_lineages:
            self.apply_lineage(self._chip_lineages[0])

    def focus_rank(self, rank: str) -> None:
        """Focus the combo of a rank with its text selected."""
        self.combos[rank].setFocus()
        if (edit := self.combos[rank].lineEdit()) is not None:
            edit.selectAll()

    def confirm_current(self) -> Verdict:
        """Validate the shown track with the form's determination and return it (batch copy)."""
        self._commit()
        return self._verdict.copy()

    def batch_verdict(self, action: str, payload: Any, model: Lineage, existing: Verdict | None) -> Verdict | None:
        """Return the verdict a one-click action produces for another selected track, None to leave it unchanged.

        A flag or tag on a track without a determination stays pending. Withdrawing 'Not an arthropod' or
        'Not determinable' only affects tracks with that verdict.
        """
        fresh = existing is None or not existing.validated
        if action in ("false_positive", "indet") and not payload["checked"]:
            if existing is None or fresh:
                return None
            matches = (existing.false_positive if action == "false_positive"
                       else not existing.false_positive and not existing.determinate_ranks())
            if not matches:
                return None  # another verdict: nothing to withdraw
            withdrawn = existing.copy()
            withdrawn.false_positive, withdrawn.val, withdrawn.val_source = False, self._fresh_val(model), (
                "taxonomy_list" if self._blind else "model")
            withdrawn.validated, withdrawn.validated_at = False, None
            return withdrawn
        if existing is not None and not fresh:
            base = existing.copy()
        else:
            base = Verdict(val=self._fresh_val(model))
            if existing is not None:
                # Keep pending links, flags, tags, notes and attributes
                base.notes = existing.notes
                base.image_quality, base.image_quality_reason = existing.image_quality, existing.image_quality_reason
                base.multiple_individuals = existing.multiple_individuals
                base.same_individual_as = existing.same_individual_as
                base.qualifier, base.sex = existing.qualifier, existing.sex
                base.tags = existing.tags
        base.validated = True
        if action == "agree_down_to":
            base.val = {r: ((model.get(r) or INDET_LABEL) if rank_index(r) <= rank_index(payload) else INDET_LABEL)
                        for r in VALIDATION_RANKS}
            base.false_positive, base.val_source = False, "model"
        elif action == "indet":
            base.val = dict.fromkeys(VALIDATION_RANKS, INDET_LABEL)
            base.false_positive, base.val_source = False, "taxonomy_list"
        elif action == "false_positive":
            base.false_positive = True
        elif action in ("low_quality", "multiple_individuals", "tag"):
            if action == "low_quality":
                base.image_quality = "low" if payload["checked"] else "ok"
                base.image_quality_reason = payload["reason"] if payload["checked"] else None
            elif action == "multiple_individuals":
                base.multiple_individuals = payload["kind"] if payload["checked"] else None
            else:
                base.tags = with_tag(base.tags, payload["tag"], payload["checked"])
            if fresh:
                base.validated = False  # a flag or tag alone stays pending
        elif action == "apply_lineage":
            base.val = dict(payload)
            base.false_positive, base.val_source = False, self._compute_source(base.val, model)
        elif action == "apply_determination":
            # Only the determination is copied
            current: Verdict = payload
            base.val = dict(current.val)
            base.false_positive = current.false_positive
            base.qualifier, base.sex = current.qualifier, current.sex
            base.val_source = "free_text" if current.val_source == "free_text" else "taxonomy_list"
        # Morphospecies and qualifier rules of the form (see _commit())
        apply_morphospecies_rule(base)
        determined = base.determinate_ranks()
        base.qualifier = allowed_qualifier(base.qualifier, determined[-1] if determined else None)
        return base

    def set_batch_link(self, state: tuple[bool, str] | None) -> None:
        """Let the 'Same individual' button act on the selection.

        Args:
            state: '(checked, kind)' of the button for the selected tracks (kind: a _LINK_BATCH_TEXTS key, 'none'
                disables it), None for the shown track only.
        """
        self._batch_link = state
        self._render_links()

    def set_link_context(self, candidates: list[dict[str, Any]], group: list[dict[str, Any]],
                         order_hint: bool = False) -> None:
        """Set the 'same individual' context of the shown track (before load() and after changes).

        Args:
            candidates: Earlier tracks of the queue to link, nearest first (ValidationRun.previous_tracks() rows plus
                'human').
            group: Tracks of the individual in time order, dicts with 'track_id', 'is_current',
                'in_queue', 'human', 'determined' (for the tooltip), 'pred' (None when blind), 'start_time',
                'end_time', 'warning' (false positive), 'note' and 'gap_s' (ValidationRun.link_gap() before the shown
                track, None for later tracks).
            order_hint: Show the hint that the list is not chronological.
        """
        self._link_candidates = list(candidates)
        self._link_group = list(group)
        self._link_order_hint = order_hint
        if not self._loading:
            self._render_links()

    def set_show_all(self, checked: bool, n_tracks: int) -> None:
        """Show the state of 'Show all tracks' for an individual of 'n_tracks' tracks in the queue.

        Enabled from 2 tracks; a disabled button shows off, while the setting itself stays on.
        """
        self.show_all_btn.blockSignals(True)  # a shown state, not a toggle
        self.show_all_btn.setChecked(checked and n_tracks > 1)
        self.show_all_btn.blockSignals(False)
        self.show_all_btn.setEnabled(n_tracks > 1)
        self.show_all_btn.setToolTip(
            f"Show the crops of all {n_tracks} tracks of this individual, each track in its own rows; "
            "your validation applies to the shown track only" if n_tracks > 1
            else "Disabled · this track has no linked tracks in your queue")

    def refresh_theme(self) -> None:
        """Recompute the mixed colors and re-render colored rich texts."""
        self._apply_link_style()
        self._render_links()
        self._render_status()
        self._render_recent(self._recent)

    def agree_down_to(self, rank: str) -> None:
        """Agree with the model lineage down to 'rank' (deeper ranks indet.), keeping sex and qualifiers."""
        if not self.chip_buttons[rank].isEnabled():
            return
        new_val = dict.fromkeys(VALIDATION_RANKS)
        for r in ranks_up_to(rank):
            new_val[r] = self._model.get(r) or INDET_LABEL
        for r in ranks_below(rank):
            new_val[r] = INDET_LABEL
        self._verdict.val = new_val
        self._verdict.false_positive = False
        self._verdict.val_source = "model"
        self._commit(one_click=True)
        self.batch_action.emit("agree_down_to", rank)

    def toggle_false_positive(self) -> None:
        """Toggle 'Not an arthropod' (shortcut)."""
        self.fp_btn.toggle()

    def toggle_indeterminate(self) -> None:
        """Toggle 'Not determinable' (shortcut)."""
        self._on_all_indet_clicked(not self._is_all_indet())

    def toggle_uncertain(self) -> None:
        """Toggle 'inc.' if a rank is determined (shortcut)."""
        if self.inc_btn.isEnabled():
            self.inc_btn.toggle()

    def toggle_aggregate(self) -> None:
        """Toggle 'agg.' if a species is determined (shortcut)."""
        if self.agg_btn.isEnabled():
            self.agg_btn.toggle()

    def toggle_low_quality(self) -> None:
        """Toggle 'Low image quality' (shortcut)."""
        self.quality_btn.toggle()

    def toggle_link(self) -> None:
        """Press 'Same individual' if it is enabled (shortcut)."""
        if self.link_btn.isEnabled():
            self.link_btn.toggle()

    def toggle_multiple(self) -> None:
        """Toggle 'Multiple individuals' unless the track is a false positive (shortcut)."""
        if self.multiple_btn.isEnabled():
            self.multiple_btn.toggle()

    def toggle_tag(self, index: int) -> None:
        """Toggle the tag at 'index' of the tag list (shortcut)."""
        if 0 <= index < len(self._tags):
            self.tag_chips[self._tags[index]].toggle()

    def set_all_indet(self) -> None:
        """Mark every rank as indet. (nothing determinable)."""
        self._verdict.val = dict.fromkeys(VALIDATION_RANKS, INDET_LABEL)
        self._verdict.false_positive = False
        self._verdict.val_source = "taxonomy_list"
        self._commit(one_click=True)  # _commit() drops the qualifier
        self.batch_action.emit("indet", {"checked": True})

    def set_indet(self, rank: str) -> None:
        """Mark a rank and the ranks below as indet."""
        if self.combos[rank].isEnabled():
            self._on_taxon_committed(rank, INDET_LABEL)

    def _model_prefill(self) -> dict[str, str | None]:
        """Return the model lineage down to the model rank, indet. below."""
        return self.prefill_for(self._model, self._model_rank)

    def _full_model(self, rank: str) -> QStringListModel:
        """Return the type-ahead model over all names of a rank (built once)."""
        model = self._full_models.get(rank)
        if model is None:
            model = QStringListModel(self._taxonomy.names(rank), self)
            self._full_models[rank] = model
        return model

    def _fresh_val(self, model: Lineage) -> dict[str, str | None]:
        """Return the initial determination: the model prefill, or indet. when blind."""
        if self._blind:
            return dict.fromkeys(VALIDATION_RANKS, INDET_LABEL)
        return self.prefill_for(model, self._model_rank)

    def _store_val(self, val: dict[str, str | None], one_click: bool = False) -> None:
        """Record an edited determination (clears false positive, recomputes the source)."""
        self._verdict.val = val
        self._verdict.false_positive = False
        self._verdict.val_source = self._compute_source(val, self._model)
        self._commit(one_click=one_click)

    def _compute_source(self, val: dict[str, str | None], model: Lineage) -> str:
        """Return 'model' if 'val' equals the prefill of 'model', else 'free_text' / 'taxonomy_list'."""
        prefill = self.prefill_for(model, self._model_rank)
        if all((val.get(r) or INDET_LABEL) == (prefill.get(r) or INDET_LABEL) for r in VALIDATION_RANKS):
            return "model"
        for rank in VALIDATION_RANKS:
            name = val.get(rank)
            if name and name != INDET_LABEL and self._taxonomy.source_of(rank, name) == "free_text":
                return "free_text"
        return "taxonomy_list"

    def _commit(self, one_click: bool = False, validate: bool = True) -> None:
        """Apply the morphospecies and qualifier rules, update the widgets and emit the edited verdict.

        Args:
            one_click: Also emit action_done (auto-advance after a one-click verdict).
            validate: Mark the track validated, False keeps a pending entry pending.
        """
        if self._loading:
            return
        apply_morphospecies_rule(self._verdict)
        determined = self._verdict.determinate_ranks()
        self._verdict.qualifier = allowed_qualifier(self._verdict.qualifier, determined[-1] if determined else None)
        if validate:
            self._verdict.validated = True
        self._sync_widgets()
        self.verdict_changed.emit(self._verdict.copy())
        if one_click:
            self.action_done.emit()

    def _is_all_indet(self) -> bool:
        """Return whether the verdict is 'not determinable'."""
        return self._verdict.validated and not self._verdict.false_positive and not self._verdict.determinate_ranks()

    def _withdraw_verdict(self) -> None:
        """Withdraw the verdict of the shown track (to do again).

        Pending links, flags, tags, notes and attributes are kept.
        """
        self._verdict.false_positive = False
        self._verdict.val = self._fresh_val(self._model)
        self._verdict.val_source = "taxonomy_list" if self._blind else "model"
        self._verdict.validated = False
        self._verdict.validated_at = None
        self._commit(validate=False)

    def _restorable_model_name(self, rank: str) -> str | None:
        """Return the model name to restore at an indet. rank if the ranks above still match."""
        model_name = self._model.get(rank)
        if not model_name or self._blind or rank_index(rank) > rank_index(self._model_rank):
            return None
        if any(self._verdict.val.get(r) != self._model.get(r) for r in ranks_up_to(rank)[:-1]):
            return None
        return model_name

    @staticmethod
    def _display_name(rank: str, name: str, parent_name: str | None) -> str:
        """Return a species as its epithet when the genus is known, other ranks unchanged."""
        if rank == "species" and parent_name and name.startswith(parent_name + " "):
            return name[len(parent_name) + 1:]
        return name

    def _full_name(self, rank: str, text: str) -> str:
        """Prefix a typed epithet with the current genus."""
        if rank != "species" or not text or text == INDET_LABEL or " " in text:
            return text
        genus = self._verdict.val.get("genus")
        if genus and genus != INDET_LABEL:
            return f"{genus} {text}"
        return text

    def _sync_widgets(self) -> None:
        """Reflect the verdict in all widgets without triggering handlers."""
        was_loading = self._loading
        self._loading = True
        verdict = self._verdict
        self.fp_btn.setChecked(verdict.false_positive)
        self._render_apply_selection()
        low = verdict.image_quality == "low"
        self.quality_btn.setChecked(low)
        self.quality_reason.setEnabled(low)
        idx = self.quality_reason.findData(verdict.image_quality_reason or IMAGE_QUALITY_REASONS[0])
        self.quality_reason.setCurrentIndex(max(idx, 0))
        multiple = verdict.multiple_individuals is not None and not verdict.false_positive
        self.multiple_btn.setEnabled(not verdict.false_positive)
        self.multiple_btn.setChecked(multiple)
        self.multiple_type.setEnabled(multiple)
        idx = self.multiple_type.findData(verdict.multiple_individuals or MULTIPLE_INDIVIDUALS_TYPES[0])
        self.multiple_type.setCurrentIndex(max(idx, 0))
        self._render_links()
        self._render_recent(self._recent)
        for tag, chip in self.tag_chips.items():
            chip.setChecked(tag in verdict.tags)

        taxa_enabled = not verdict.false_positive
        has_taxon = bool(verdict.determinate_ranks())
        hidden = self.blind_hidden
        self.all_indet_btn.setChecked(self._is_all_indet())
        morphospecies = verdict.morphospecies()
        self.inc_btn.setEnabled(taxa_enabled and has_taxon and morphospecies is None)
        self.inc_btn.setChecked(has_qualifier(verdict.qualifier, ID_QUALIFIER_INC) and taxa_enabled and has_taxon)
        has_species = "species" in verdict.determinate_ranks()  # agg. stands after a species name
        self.agg_btn.setEnabled(taxa_enabled and has_species)
        self.agg_btn.setChecked(has_qualifier(verdict.qualifier, ID_QUALIFIER_AGG) and taxa_enabled and has_species)
        for sex, btn in self.sex_buttons.items():
            btn.setEnabled(taxa_enabled)
            btn.setChecked(taxa_enabled and verdict.sex == sex)
        self.agree_btn.setEnabled(taxa_enabled and not self._blind and bool(self._model.get(self._model_rank)))
        self.agree_btn.setToolTip(_BLIND_AGREE_TOOLTIP if self._blind else _AGREE_TOOLTIP)
        for rank in VALIDATION_RANKS:
            combo = self.combos[rank]
            combo.setEnabled(taxa_enabled)
            is_indet = verdict.val.get(rank) in (None, "", INDET_LABEL)
            restorable = self._restorable_model_name(rank) if is_indet else None
            indet_btn = self.indet_buttons[rank]
            indet_btn.setChecked(is_indet)
            indet_btn.setEnabled(taxa_enabled and (not is_indet or restorable is not None))
            indet_btn.setToolTip(f"Back to the model prediction ({restorable})" if restorable
                                 else f"Set {rank} (and the ranks below) to indet.")
            parent_rank = VALIDATION_RANKS[rank_index(rank) - 1] if rank_index(rank) > 0 else None
            parent_name = verdict.val.get(parent_rank) if parent_rank else None
            if parent_name in (None, "", INDET_LABEL):
                parent_name = None
            children = self._taxonomy.children(rank, parent_name) if (parent_name or parent_rank is None) else []
            if parent_rank is not None and parent_name is None:
                # Parent unknown: type-ahead over all names of this rank
                combo.set_choices([], self._full_model(rank))
            elif len(children) > _MAX_LISTED_CHILDREN:
                combo.set_choices([], self._full_model(rank))
            else:
                # Species as epithets once the genus is known
                combo.set_choices([self._display_name(rank, c, parent_name) for c in children], None)
            combo.set_text(self._display_name(rank, verdict.val.get(rank) or INDET_LABEL, parent_name))
            model_name = self._model.get(rank)
            human_name = verdict.val.get(rank)
            free_text = (human_name not in (None, "", INDET_LABEL)
                         and self._taxonomy.source_of(rank, human_name) == "free_text")
            combo.setToolTip(_FREE_TEXT_TOOLTIP if free_text else "")
            if verdict.false_positive or not model_name or hidden:
                mark, color = "", None
            elif human_name == model_name:
                mark, color = "✓", COLOR_VERDICT["agree"]
            elif human_name in (None, "", INDET_LABEL):
                mark, color = "?", COLOR_VERDICT["indeterminate"]
            else:
                mark, color = "✎", COLOR_VERDICT["corrected"]
            self.model_labels[rank].setText(mark)
            self.model_labels[rank].setStyleSheet(f"color: {color}; font-weight: bold;" if color else "")
            self.model_labels[rank].setToolTip("Model: hidden (blind)" if hidden else
                                               f"Model: {model_name}" if model_name else "Model: not predicted")
        self._sync_morphospecies(taxa_enabled)
        for rank, btn in self.chip_buttons.items():
            btn.setEnabled(taxa_enabled and not self._blind and rank_index(rank) <= rank_index(self._model_rank)
                           and bool(self._model.get(rank)))
            btn.setToolTip(_BLIND_AGREE_TOOLTIP if self._blind else f"Model prediction correct down to {rank}; "
                           "deeper ranks become indet.")
        self.notes_edit.blockSignals(True)
        if self.notes_edit.text() != verdict.notes:
            self.notes_edit.setText(verdict.notes)
        self.notes_edit.blockSignals(False)
        self.notes_edit.setToolTip(verdict.notes)
        self._render_status()
        self._loading = was_loading

    def _genus(self) -> str | None:
        """Return the determined genus of the shown verdict, None if not determined."""
        genus = self._verdict.val.get("genus")
        return None if genus in (None, "", INDET_LABEL) else genus

    def _sync_morphospecies(self, taxa_enabled: bool) -> None:
        """Reflect the morphospecies: only with a determined genus (entering one drops 'inc.' and 'agg.')."""
        genus = self._genus()
        name = morphospecies_name(self._verdict.morphospecies(), genus)
        names = self._morphospecies_names(genus) if genus else []
        self.morph_combo.setEnabled(taxa_enabled and genus is not None)
        self.morph_combo.set_choices(names, None)
        self.morph_combo.set_text(name or "")

    def set_prefill_note(self, note: str, author: str | None = None) -> None:
        """Show where the shown track's entry was pre-filled from (empty: not pre-filled) and who determined it
        (None: the session's validator)."""
        self._prefill_note, self._author = note, author
        self._render_status()

    def _render_status(self) -> None:
        """Show what the buttons and fields do not: verdict type, agreement, qualifier mark, author, link conflict,
        pre-fill."""
        verdict_type, agree_rank, lowest = derive_verdict(self._model, self._verdict, self._model_rank)
        prefill = f" · <i>{self._prefill_note}</i>" if self._prefill_note else ""
        if not self._verdict.validated:
            self.status_label.setText(f"<span style='color:{active_theme().subtext0.name()}'>To do</span>"
                                      + prefill)
            self.status_label.setToolTip(self._prefill_note)
            return
        color = COLOR_VERDICT.get(verdict_type or "", "#9E9E9E")
        text = f"<b style='color:{color}'>{VERDICT_LABELS.get(verdict_type or '', verdict_type)}</b>"
        if agree_rank and verdict_type in ("partial", "corrected"):
            text += f" · agrees down to {agree_rank}"
        if lowest and verdict_type in ("agree", "partial", "corrected"):
            text += f" · determined to {lowest}"
            # Qualifier mark of the rank it applies to
            if mark := qualifier_mark(self._verdict.qualifier, lowest):
                text += f" (<b>{mark}</b>)"
        if self._author:
            text += f" · determined by {html.escape(self._author)}"
        conflict = self._link_conflict() if self._link_allowed() else None
        if conflict:
            text += (f" · <b style='color:{COLOR_VERDICT['corrected']}'>⚠ {conflict[0]} determined as "
                     f"{conflict[3]} ({conflict[1]})</b>")
        text += prefill
        self.status_label.setText(text)
        self.status_label.setToolTip(QTextDocumentFragment.fromHtml(text).toPlainText())

    def _render_recent(self, recent: list[Lineage]) -> None:
        """Show chips of the individual's other determinations and of recent lineages."""
        self.recent_row.clear()
        self._chip_lineages = []
        entries: list[tuple[str, Lineage]] = []
        if self._link_allowed():
            # Lineages of the individual's other tracks
            seen_lineages: list[Lineage] = []
            for member in self._group_others():
                human = member.get("human")
                if human and human not in seen_lineages:
                    seen_lineages.append(human)
                    entries.append((f"← ID {member['track_id']}: ", human))
        entries.extend(("", lineage) for lineage in recent)
        if not entries:
            self.recent_row.add_widget(QLabel(f"<span style='color:{active_theme().subtext0.name()}'>-</span>"))
        for prefix, lineage in entries:
            deepest = lineage.get(MORPHOSPECIES_KEY) or next(
                (lineage[r] for r in reversed(VALIDATION_RANKS) if lineage.get(r) and lineage[r] != INDET_LABEL), None)
            if not deepest:
                continue
            btn = QToolButton()
            btn.setText(prefix + deepest)
            path = [str(lineage[r]) for r in (*VALIDATION_RANKS, MORPHOSPECIES_KEY) if lineage.get(r)]
            btn.setToolTip(" › ".join(path) + (" (D)" if not self._chip_lineages else ""))
            self._chip_lineages.append(dict(lineage))
            btn.setAutoRaise(True)
            btn.setStyleSheet(_CHIP_STYLE)
            btn.clicked.connect(lambda _=False, lin=dict(lineage): self.apply_lineage(lin))
            self.recent_row.add_widget(btn)

    def _render_tags(self) -> None:
        """Show a chip per tag of the session (checked if the shown track carries it), then the '+' chip."""
        self.tag_row.clear()
        self.tag_chips = {}
        for i, tag in enumerate(self._tags, start=1):
            chip = QToolButton()
            chip.setText(tag)
            chip.setCheckable(True)
            chip.setChecked(tag in self._verdict.tags)
            chip.setToolTip("Right-click to move or delete" + (f" (Alt+{i})" if i <= _TAG_SHORTCUTS else ""))
            chip.setAutoRaise(True)
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            chip.setStyleSheet(_TAG_CHIP_STYLE)
            chip.toggled.connect(lambda checked, t=tag: self._on_tag_toggled(t, checked))
            chip.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            chip.customContextMenuRequested.connect(
                lambda pos, t=tag, c=chip: self._show_tag_menu(t, c.mapToGlobal(pos)))
            self.tag_row.add_widget(chip)
            self.tag_chips[tag] = chip
        add_chip = QToolButton()
        add_chip.setText("+")
        add_chip.setToolTip("Add a tag to the list; click it to set it on a track")
        add_chip.setAutoRaise(True)
        add_chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        add_chip.setStyleSheet(_CHIP_STYLE)
        add_chip.clicked.connect(self._ask_new_tag)
        self.tag_row.add_widget(add_chip)

    def _link_allowed(self) -> bool:
        """Return whether the track can be linked (not a false positive)."""
        return not self._verdict.false_positive

    def _group_others(self) -> list[dict[str, Any]]:
        """Return the other tracks of the individual, else the linked candidates."""
        others = [m for m in self._link_group if not m.get("is_current")]
        if others:
            return others
        links = parse_links(self._verdict.same_individual_as)
        return [c for c in self._link_candidates if str(c["track_id"]) in links]

    def _link_conflict(self) -> tuple[str, str, str, str] | None:
        """Return '(track, rank, own name, other name)' of the first contradicting group member (as
        validation_stats.linked_track_conflicts()): 'track' is 'ID 5', or 'ID 5 (different taxa in track)' for a
        track that may show the other taxon, which comes last."""
        own_aggregate = has_qualifier(self._verdict.qualifier, ID_QUALIFIER_AGG)
        for member in sorted(self._group_others(), key=lambda m: bool(m.get("note"))):
            other = member.get("human")
            if not other:
                continue
            for rank in (*VALIDATION_RANKS, MORPHOSPECIES_KEY):
                # An aggregate names a group of species, not the species it is named after
                if rank == "species" and (own_aggregate or member.get("aggregate")):
                    continue
                a, b = self._verdict.val.get(rank), other.get(rank)
                if a and b and a != INDET_LABEL and b != INDET_LABEL and a != b:
                    note = f" ({member['note']})" if member.get("note") else ""
                    return f"ID {member['track_id']}{note}", rank, a, b
        return None

    def _render_links(self) -> None:
        """Rebuild the 'Same individual' button, the text of what L does and the member list."""
        link_ok = self._link_allowed()
        others = [m for m in self._link_group if not m.get("is_current")] if link_ok else []
        nearest = self._link_candidates[0] if self._link_candidates else None
        self.link_btn.blockSignals(True)  # a shown state, not an edit
        if self._batch_link is not None:
            checked, kind = self._batch_link
            text, tooltip = _LINK_BATCH_TEXTS[kind]
            self.link_btn.setChecked(checked)
            self.link_btn.setEnabled(kind != "none")
        else:
            # The button shows membership: pressed on a member, L removes the track from its individual
            self.link_btn.setChecked(bool(others))
            self.link_btn.setEnabled(link_ok and (bool(others) or nearest is not None))
            tooltip = _LINK_BTN_TOOLTIP
            if not link_ok:
                text, tooltip = ("not an arthropod - cannot be linked",
                                 "Disabled · a track marked 'not an arthropod' cannot be linked")
            elif others:
                text = "remove from the individual"
            elif nearest is not None:
                text = f"link to ID {nearest['track_id']} · {_fmt_gap(nearest['gap_s'])}"
            else:
                text = f"no earlier track within {VALIDATION_SAME_INDIVIDUAL_WINDOW_S:g} s"
                tooltip = _LINK_NO_CANDIDATE_TOOLTIP
        self.link_btn.blockSignals(False)
        self.link_btn.setToolTip(tooltip)
        self.link_text.set_full_text(text, active_theme().subtext0.name())  # '…' in a narrow panel
        self._render_members(others, link_ok)
        self._render_apply_linked(others)

    def _render_members(self, others: list[dict[str, Any]], link_ok: bool) -> None:
        """Rebuild the member list of the individual ('others': its other tracks), each ID with a tooltip."""
        muted = active_theme().subtext0.name()
        self._member_tooltips = {}
        if not others:
            text = "not linked · select multiple tracks in the list to link them together" if link_ok else "-"
            self.individual_label.setText(f"<span style='color:{muted}'>{text}</span>")
            return
        parts = []
        for m in self._link_group:
            tid = str(m["track_id"])
            if m.get("is_current"):
                parts.append(f"<b>[ID {tid}]</b>")
            else:
                color = COLOR_FLAG_SAME_INDIVIDUAL if m.get("in_queue") else muted
                parts.append(f"<a href='{tid}' style='color:{color}'>ID {tid}</a>")
                tip = f"ID {tid} · " + (m["warning"] or _member_taxon(m.get("determined"), m.get("pred")))
                if m.get("note"):
                    tip += f" ({m['note']})"
                if not m.get("in_queue"):
                    tip += " · not in your queue"
                self._member_tooltips[tid] = tip
            if m.get("warning"):
                parts[-1] += f" <span style='color:{COLOR_VERDICT['corrected']}'>⚠ {m['warning']}</span>"
            elif m.get("note"):  # different taxa in track, written out in the member tooltip
                parts[-1] += f" <span style='color:{muted}'>{MARK_FLAG_MULTIPLE_INDIVIDUALS}</span>"
        first = next((m for m in self._link_group if m.get("start_time")), None)
        last = next((m for m in reversed(self._link_group) if m.get("end_time")), None)
        span = (f" · {_fmt_time(first['start_time'])[11:]}–{_fmt_time(last['end_time'])[11:]}"
                if first and last else "")
        text = " → ".join(parts) + f" · {len(self._link_group)} tracks{span}"
        notes = []
        if any(not m.get("in_queue") for m in others):
            notes.append("grayed IDs are not in your queue - their crops are shown in the comparison strip")
        if self._link_order_hint:
            notes.append("sort chronologically to step through neighboring tracks")
        if notes:
            text += f" · <span style='color:{muted}'>{'; '.join(notes)}</span>"
        self.individual_label.setText(text)

    def _on_member_hovered(self, href: str) -> None:
        """Remember the member ID under the mouse in the member list (empty when leaving it)."""
        self._hovered_member = href

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Show the hovered member's determination as the tooltip of the member list."""
        if watched is self.individual_label and event.type() == QEvent.Type.ToolTip:
            text = self._member_tooltips.get(self._hovered_member)
            if text:
                QToolTip.showText(cast(QHelpEvent, event).globalPos(), text, self.individual_label)
            else:
                QToolTip.hideText()
            return True
        return super().eventFilter(watched, event)

    def _render_apply_linked(self, others: list[dict[str, Any]]) -> None:
        """Enable 'Copy determination' for the other tracks of the individual in the queue ('others')."""
        targets = sum(1 for m in others if m.get("in_queue"))
        determined = self._verdict.validated or bool(self._verdict.determinate_ranks())
        self.apply_linked_btn.setEnabled(bool(targets) and determined)
        self.apply_linked_btn.setText(_apply_linked_label(targets))
        if self._verdict.false_positive:
            tip = "Disabled · a track marked 'not an arthropod' cannot be linked"
        elif not targets:
            # Grayed IDs in the member list: the individual has tracks, but none in the queue
            tip = "Disabled · no linked tracks in your queue" if others else "Disabled · no linked tracks"
        elif not determined:
            tip = "Disabled · no determination yet"
        else:
            tip = (f"Copies taxon, sex and qualifiers of the shown track to its {targets} linked track"
                   f"{'s' if targets > 1 else ''}, which keep their flags, tags and notes.")
        self.apply_linked_btn.setToolTip(tip)

    def _apply_link_style(self) -> None:
        """Style the 'Same individual' button and the box of the linking rows (tints computed, no rgba blending)."""
        link = QColor(COLOR_FLAG_SAME_INDIVIDUAL)

        def mix(back: QColor, share: float) -> str:
            """Return 'share' of the link color mixed into 'back' as a hex color."""
            return QColor(*(round(a * share + b * (1 - share)) for a, b in
                            ((link.red(), back.red()), (link.green(), back.green()),
                             (link.blue(), back.blue())))).name()

        window = QApplication.palette().color(QPalette.ColorRole.Window)
        # A light tint of the link color, with a stronger border
        self.link_box.setStyleSheet(
            f"QFrame#linkBox {{ background-color: {mix(window, 0.10)}; "
            f"border: 1px solid {mix(window, 0.45)}; border-radius: 4px; }}")
        self.link_btn.setStyleSheet(
            _FLAG_BTN_STYLE
            + f"QPushButton:checked {{ background-color: {COLOR_FLAG_SAME_INDIVIDUAL}; color: #F5F5F5; }}"
        )

    def _on_agree(self) -> None:
        """Agree down to the model rank."""
        self.agree_down_to(self._model_rank)

    def _on_fp_toggled(self, checked: bool) -> None:
        """Mark the track as not an arthropod, or withdraw that verdict (also for the batch)."""
        if self._loading:
            return
        if checked:
            self._verdict.false_positive = True
            self._commit(one_click=True)
        else:
            self._withdraw_verdict()
        self.batch_action.emit("false_positive", {"checked": checked})

    def _on_all_indet_clicked(self, checked: bool) -> None:
        """Set every rank to indet., or withdraw that verdict (also for the batch)."""
        if checked:
            self.set_all_indet()
        else:
            self._withdraw_verdict()
            self.batch_action.emit("indet", {"checked": False})

    def _on_indet_clicked(self, rank: str, checked: bool) -> None:
        """Set a rank (and below) to indet. with its '?' button, or restore the model name."""
        if checked:
            self.set_indet(rank)
            return
        model_name = self._restorable_model_name(rank)
        if model_name is None:
            self._sync_widgets()
            return
        val = dict(self._verdict.val)
        val[rank] = model_name
        self._store_val(val)

    def _on_taxon_committed(self, rank: str, text: str) -> None:
        """Store a name entered at a rank (listed or free text) and move to the next rank."""
        if self._loading:
            return
        text = self._full_name(rank, text.strip())
        val = dict(self._verdict.val)
        if not text or text == INDET_LABEL:
            for r in [rank, *ranks_below(rank)]:
                val[r] = INDET_LABEL
        else:
            lineage = self._taxonomy.lineage_for(rank, text, context=val)
            if lineage is None:
                # Free text: keep the higher ranks, remember the lineage
                new_lineage = {r: (val.get(r) if val.get(r) not in (None, INDET_LABEL) else None)
                               for r in ranks_up_to(rank)}
                new_lineage[rank] = text
                self._taxonomy.add_lineages([new_lineage], "free_text")
                self._full_models.pop(rank, None)
                self.custom_taxon_added.emit(rank, new_lineage)
                lineage = new_lineage
            text = lineage.get(rank) or text  # the listed spelling of a name typed in another case
            changed = val.get(rank) != text
            for r in ranks_up_to(rank):
                if lineage.get(r):
                    val[r] = lineage[r]
            val[rank] = text
            if changed:
                for r in ranks_below(rank):
                    val[r] = INDET_LABEL
        self._store_val(val)
        # Move on to the next deeper rank for fast typing
        deeper = ranks_below(rank)
        if deeper and text and text != INDET_LABEL:
            QTimer.singleShot(0, lambda: self.focus_rank(deeper[0]))

    def _on_morphospecies_committed(self, text: str) -> None:
        """Set the morphospecies (the species becomes 'indet.') or remove it (empty field)."""
        genus = self._genus()
        if self._loading or genus is None:
            return
        name = normalize_morphospecies(text)
        val = dict(self._verdict.val)
        if not name:
            if MORPHOSPECIES_KEY not in val:
                return
            val.pop(MORPHOSPECIES_KEY)
        else:
            # The listed spelling of a name typed in another case
            listed = next((n for n in self._morphospecies_names(genus) if n.casefold() == name.casefold()), name)
            val[MORPHOSPECIES_KEY] = morphospecies_label(genus, listed)
            val["species"] = INDET_LABEL
        self._store_val(val)

    def _on_sex_clicked(self, sex: str, checked: bool) -> None:
        """Set the sex, or clear it when the set button is clicked again."""
        if self._loading:
            return
        self._verdict.sex = sex if checked else None  # sex is mutually exclusive
        self._commit(validate=self._verdict.validated)

    def _on_inc_toggled(self, checked: bool) -> None:
        """Add or remove 'inc.' qualifier."""
        if self._loading:
            return
        self._verdict.qualifier = with_qualifier(self._verdict.qualifier, ID_QUALIFIER_INC, checked)
        self._commit(validate=self._verdict.validated)

    def _on_agg_toggled(self, checked: bool) -> None:
        """Add or remove 'agg.' qualifier."""
        if self._loading:
            return
        self._verdict.qualifier = with_qualifier(self._verdict.qualifier, ID_QUALIFIER_AGG, checked)
        self._commit(validate=self._verdict.validated)

    def _on_quality_toggled(self, checked: bool) -> None:
        """Set or clear the low image quality flag (also for the batch)."""
        if self._loading:
            return
        self._verdict.image_quality = "low" if checked else "ok"
        reason = self.quality_reason.currentData() or IMAGE_QUALITY_REASONS[0]
        self._verdict.image_quality_reason = reason if checked else None
        self._commit(validate=self._verdict.validated)
        self.batch_action.emit("low_quality", {"checked": checked, "reason": self._verdict.image_quality_reason})

    def _on_link_toggled(self, checked: bool) -> None:
        """Let the page link or unlink the shown track, or the selection (it changes other tracks as well)."""
        if self._loading:
            return
        if self._batch_link is not None:
            self.batch_action.emit("same_individual", {"checked": checked})  # the page links the selected tracks
        else:
            self.link_requested.emit()
        self._render_links()  # the stored state, also if nothing changed

    def _on_multiple_toggled(self, checked: bool) -> None:
        """Set or clear the multiple individuals flag (also for the batch)."""
        if self._loading:
            return
        kind = (self.multiple_type.currentData() or MULTIPLE_INDIVIDUALS_TYPES[0]) if checked else None
        self._verdict.multiple_individuals = kind
        self._commit(validate=self._verdict.validated)
        self.batch_action.emit("multiple_individuals", {"checked": checked, "kind": kind})

    def _on_quality_reason_changed(self, _index: int) -> None:
        """Store a changed reason of the low image quality flag (also for the batch)."""
        if self._loading or self._verdict.image_quality != "low":
            return
        self._verdict.image_quality_reason = self.quality_reason.currentData() or IMAGE_QUALITY_REASONS[0]
        self._commit(validate=self._verdict.validated)
        self.batch_action.emit("low_quality", {"checked": True, "reason": self._verdict.image_quality_reason})

    def _on_multiple_type_changed(self, _index: int) -> None:
        """Store a changed type of the multiple individuals flag (also for the batch)."""
        if self._loading or self._verdict.multiple_individuals is None:
            return
        kind = self.multiple_type.currentData() or MULTIPLE_INDIVIDUALS_TYPES[0]
        self._verdict.multiple_individuals = kind
        self._commit(validate=self._verdict.validated)
        self.batch_action.emit("multiple_individuals", {"checked": True, "kind": kind})

    def _on_tag_toggled(self, tag: str, checked: bool) -> None:
        """Set or remove a tag on the shown track (also for the batch)."""
        if self._loading:
            return
        # A tag leaves the determination alone: keep what is being typed in a taxon field (not committed yet)
        focus = QApplication.focusWidget()
        typing = next((edit for combo in (*self.combos.values(), self.morph_combo)
                       if (edit := combo.lineEdit()) is not None and focus in (combo, edit)), None)
        typed = typing.text() if typing is not None else ""
        self._verdict.tags = with_tag(self._verdict.tags, tag, checked)
        self._commit(validate=self._verdict.validated)
        if typing is not None and typing.text() != typed:
            typing.setText(typed)
        self.batch_action.emit("tag", {"tag": tag, "checked": checked})

    def _show_tag_menu(self, tag: str, pos: QPoint) -> None:
        """Offer to move a tag in the tag list (shortcut order) or to delete it."""
        index = self._tags.index(tag)
        last = len(self._tags) - 1
        menu = QMenu(self)
        for text, target, enabled in (("Move to front", 0, index > 0), ("Move left", index - 1, index > 0),
                                      ("Move right", index + 1, index < last), ("Move to end", last, index < last)):
            action = menu.addAction(text)
            action.setEnabled(enabled)
            action.triggered.connect(lambda _=False, i=target: self.tag_moved.emit(tag, i))
        menu.addSeparator()
        menu.addAction("Delete tag ...").triggered.connect(lambda: self.tag_removal_requested.emit(tag))
        menu.exec(pos)

    def _ask_new_tag(self) -> None:
        """Ask for a new tag (see tag_added)."""
        dialog = QInputDialog(self)
        dialog.setWindowTitle("New tag")
        dialog.setLabelText(f"New tag (at most {VALIDATION_TAG_MAX_CHARS} characters):")
        dialog.setTextValue("")
        if (edit := dialog.findChild(QLineEdit)) is not None:
            edit.setMaxLength(VALIDATION_TAG_MAX_CHARS)
        if dialog.exec() and (tag := normalize_tag(dialog.textValue())):
            self.tag_added.emit(tag)

    def _on_notes_edited(self, _text: str = "") -> None:
        """Store the typed note and show it in the tooltip."""
        self.notes_edit.setToolTip(self.notes_edit.text())  # full note in the tooltip
        if self._loading:
            return
        self._verdict.notes = self.notes_edit.text()
        self.notes_changed.emit(self._verdict.notes)
        self._render_status()


class _ZoomSlider(QSlider):
    """Slider that moves one step per wheel notch."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta:
            self.setValue(self.value() + (1 if delta > 0 else -1))
        event.accept()


class ValidationPage(QWidget):
    """Second page, where tracks are validated: track list, crops, info and verdict panel; saves automatically.

    Signals:
        back_requested(): Return to the setup page.
    """
    back_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the validation page.

        Args:
            parent: Parent widget.
        """
        super().__init__(parent)
        self.run: ValidationRun | None = None
        self.session: ValidationSession | None = None
        self._session_log: logging.Handler | None = None
        self.taxonomy: TaxonomyIndex = TaxonomyIndex()
        self._keys: list[TrackKey] = []
        self._key_set: set[TrackKey] = set()
        self._key_pos: dict[TrackKey, int] = {}
        self._link_partners: dict[TrackKey, dict[TrackKey, float]] = {}
        self._current: TrackKey | None = None
        self._image_rows: list[dict[str, Any]] = []
        self._single_index = 0
        self._show_all = bool(_settings().value(_SETTINGS_KEY_SHOW_ALL, False, type=bool))
        self._frame_locator: FrameLocator | None = None
        self._grid_tracks: list[TrackKey] = []
        self._crops_by_track: list[list[dict[str, Any]]] = []
        self._grid_positions: list[int] = []
        self._view_mode = "grid"
        self._grid_zoom: GridZoom = ("px", GRID_ZOOM_STEPS[2])
        self._single_zoom: int | str = FIT
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(_AUTOSAVE_DELAY_MS)
        self._save_timer.timeout.connect(self.save_now)
        self._message_timer = QTimer(self)
        self._message_timer.setSingleShot(True)
        self._shown_relinked: dict[TrackKey, list[str]] = {}  # see _relink_around(), for a following batch message
        # Auto-advance after a one-click verdict (waits until the batch is written, cancellation keeps the shown track)
        self._advance_timer = QTimer(self)
        self._advance_timer.setSingleShot(True)
        self._advance_timer.setInterval(_AUTO_ADVANCE_DELAY_MS)
        self._advance_timer.timeout.connect(self._auto_advance)
        self._batch_running = False
        self._advance_after_batch = False
        self._syncing_list = False
        self._shown_at: float | None = None
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._play_step)
        self._crops_hidden: bool | None = None
        self._show_dropped = False  # crops dropped by the run's crop filter, off for every session
        self._cache = ThumbnailCache(parent=self)
        self._create_ui()
        self._create_shortcuts()

    def _create_ui(self) -> None:
        """Build the top bar, track list, crop views, comparison strip and verdict pane."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Top bar
        top = QHBoxLayout()
        top.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat("%v / %m validated (%p%)")
        self.progress_bar.setMinimumWidth(220)
        top.addWidget(self.progress_bar, 2)
        self.summary_label = QLabel("")
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        top.addWidget(self.summary_label, 3)
        self.auto_advance_cb = QCheckBox("Auto-advance")
        self.auto_advance_cb.setToolTip("Jump to the next unvalidated track after a one-click verdict (Agree, a "
                                        "rank button, a Recent chip, Not an arthropod, Not determinable)")
        self.auto_advance_cb.setChecked(bool(_settings().value(_SETTINGS_KEY_AUTO_ADVANCE, False, type=bool)))
        self.auto_advance_cb.toggled.connect(lambda v: _settings().setValue(_SETTINGS_KEY_AUTO_ADVANCE, v))
        top.addWidget(self.auto_advance_cb)
        self.stats_btn = StyledButton("Statistics", COLOR_BTN_SAVE)
        self.stats_btn.clicked.connect(self.show_stats)
        top.addWidget(self.stats_btn)
        self.export_btn = StyledButton("Export validated CSV", COLOR_BTN_RUN)
        self.export_btn.setToolTip("Save the final CSV with your validations added "
                                   "(<final CSV>_validated_<validator>_<started>.csv, next to the run's final CSV)")
        self.export_btn.clicked.connect(self.export_validated)
        top.addWidget(self.export_btn)
        self.help_btn = StyledButton("Help", COLOR_BTN_HELP)
        self.help_btn.clicked.connect(self.show_help)
        top.addWidget(self.help_btn)
        self.back_btn = StyledButton("Back to setup", COLOR_BTN_RESET)
        self.back_btn.clicked.connect(self.leave_session)
        top.addWidget(self.back_btn)
        layout.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)

        # Left: track list
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)
        filter_row = QHBoxLayout()
        self.filter_combo = QComboBox()
        for mode in TrackListModel.FILTERS:
            if mode in _FILTER_GROUP_STARTS:
                self.filter_combo.insertSeparator(self.filter_combo.count())
            self.filter_combo.addItem(_FILTER_LABELS[mode], mode)
            if mode in _FILTER_TOOLTIPS:
                self.filter_combo.setItemData(self.filter_combo.count() - 1, _FILTER_TOOLTIPS[mode],
                                              Qt.ItemDataRole.ToolTipRole)
        self.filter_combo.setToolTip("Show only the tracks with this status, verdict or flag. "
                                     "Combines with the search.")
        self.filter_combo.currentIndexChanged.connect(self._apply_list_filter)
        filter_row.addWidget(self.filter_combo, 1)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search ...")
        self.search_edit.setToolTip("Type what a row shows (ID 140, S3, D1), part of a taxon name at any rank, a tag "
                                    "or a word of a note (Ctrl+F)")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_list_filter)
        filter_row.addWidget(self.search_edit, 1)
        left_layout.addLayout(filter_row)
        sort_row = QHBoxLayout()
        sort_row.addWidget(QLabel("Sort by:"))
        self.sort_combo = QComboBox()
        for mode in TrackListModel.SORTS:
            self.sort_combo.addItem(_SORT_LABELS[mode], mode)
            self.sort_combo.setItemData(self.sort_combo.count() - 1, _SORT_TOOLTIPS[mode], Qt.ItemDataRole.ToolTipRole)
        self.sort_combo.setToolTip("Order of the track list. The arrow next to it reverses the order.")
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        sort_row.addWidget(self.sort_combo, 1)
        self.sort_reverse_btn = QToolButton()
        self.sort_reverse_btn.setCheckable(True)
        self.sort_reverse_btn.toggled.connect(self._on_sort_reverse_toggled)
        self._set_sort_reverse_button(False)
        sort_row.addWidget(self.sort_reverse_btn)
        left_layout.addLayout(sort_row)
        source_row = QHBoxLayout()
        self.pred_source_btn = CompactButton("Prediction")
        self.pred_source_btn.setToolTip("Show, sort and search the tracks by the model prediction")
        self.det_source_btn = CompactButton("Determination")
        self.det_source_btn.setToolTip("Show, sort and search the validated tracks by their determination (tracks "
                                       "still to do keep their prediction). With the 'Validated' filter, no row "
                                       "shows a prediction")
        source_group = QButtonGroup(self)
        source_group.setExclusive(True)
        for source, btn in (("pred", self.pred_source_btn), ("det", self.det_source_btn)):
            btn.setCheckable(True)
            source_group.addButton(btn)
            btn.clicked.connect(lambda _checked, s=source: self._set_taxon_source(s))
            source_row.addWidget(btn, 1)
        left_layout.addLayout(source_row)
        self.track_model = TrackListModel(self)
        self.track_model.set_status_provider(self._status_of)
        self.track_view = QListView()
        self.track_view.setModel(self.track_model)
        self.track_view.setItemDelegate(TrackRowDelegate(self.track_view))
        self.track_view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.track_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.track_view.setUniformItemSizes(True)
        self.track_view.setToolTip("Click: show track · Ctrl/Shift-click or Ctrl+A: select several tracks "
                                   "for batch actions")
        self.track_view.selectionModel().currentChanged.connect(self._on_list_current_changed)
        self.track_view.selectionModel().selectionChanged.connect(self._on_list_selection_changed)
        left_layout.addWidget(self.track_view, 1)
        self.list_count_label = QLabel("")
        left_layout.addWidget(self.list_count_label)
        splitter.addWidget(left)

        # Center: track info + crop viewer + comparison strip
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(4)
        self.info_panel = TrackInfoPanel()
        center_layout.addWidget(self.info_panel, 0)
        zoom_row = QHBoxLayout()
        zoom_row.setContentsMargins(0, 0, 0, 0)
        self.grid_mode_btn = CompactButton("Grid")
        self.grid_mode_btn.setCheckable(True)
        self.grid_mode_btn.setToolTip("All crops of the track (Esc)")
        self.single_mode_btn = CompactButton("Single")
        self.single_mode_btn.setCheckable(True)
        self.single_mode_btn.setToolTip("One crop, magnified without smoothing (double-click a crop)")
        mode_group = QButtonGroup(self)
        mode_group.setExclusive(True)
        mode_group.addButton(self.grid_mode_btn)
        mode_group.addButton(self.single_mode_btn)
        self.grid_mode_btn.clicked.connect(lambda: self._set_view_mode("grid"))
        self.single_mode_btn.clicked.connect(lambda: self._set_view_mode("single"))
        self.full_frame_btn = CompactButton("Full frame")
        self.full_frame_btn.setToolTip("Show the full frame of the selected crop with its bounding box (O)")
        self.full_frame_btn.setEnabled(False)
        self.full_frame_btn.clicked.connect(self.show_full_frame)
        zoom_row.addWidget(self.grid_mode_btn)
        zoom_row.addWidget(self.single_mode_btn)
        zoom_row.addWidget(self.full_frame_btn)
        zoom_row.addSpacing(8)
        zoom_row.addWidget(QLabel("Zoom:"))
        self.zoom_slider = _ZoomSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(0, len(GRID_ZOOM_STEPS) - 1)
        self.zoom_slider.setToolTip("Zoom (Ctrl+wheel or +/-): in the grid from smaller cells up to 1x, 2x, 3x ... "
                                    "screen pixels per image pixel; in the single view from 1:1 to 10x")
        self.zoom_slider.valueChanged.connect(self._on_zoom_slider)
        self.zoom_slider.setMinimumWidth(80)
        zoom_row.addWidget(self.zoom_slider, 1)
        self.zoom_label = QLabel("")
        self.zoom_label.setMinimumWidth(self.fontMetrics().horizontalAdvance("Crop · fit 10×  "))
        zoom_row.addWidget(self.zoom_label)
        self.fit_btn = CompactButton("Fit")
        self.fit_btn.setCheckable(True)
        self.fit_btn.setToolTip("Single crop at the largest supported magnification that fits the view (Ctrl+9)")
        self.fit_btn.clicked.connect(lambda: self._open_single(self._single_index, zoom=FIT))
        zoom_row.addWidget(self.fit_btn)
        self.original_btn = CompactButton("1:1")
        self.original_btn.setCheckable(True)
        self.original_btn.setToolTip("Single crop with one image pixel per screen pixel (Ctrl+0)")
        self.original_btn.clicked.connect(lambda: self._open_single(self._single_index, zoom=1))
        zoom_row.addWidget(self.original_btn)
        self.dropped_btn = CompactButton("Dropped (0)")
        self.dropped_btn.setCheckable(True)
        self.dropped_btn.setToolTip("Also show the crops the run's crop filter dropped - "
                                    "they do not count for the track's aggregated values")
        self.dropped_btn.toggled.connect(self._on_dropped_toggled)
        zoom_row.addWidget(self.dropped_btn)
        self.play_btn = CompactButton("▶ Play", "❚❚ Pause")
        self.play_btn.setCheckable(True)
        self.play_btn.setToolTip("Play the crops of the track once at the selected interval (Space)")
        self.play_btn.toggled.connect(self._on_play_toggled)
        zoom_row.addWidget(self.play_btn)
        self.play_interval = QComboBox()
        for ms in VALIDATION_PLAYBACK_INTERVALS_MS:
            self.play_interval.addItem(f"{ms / 1000:g} s", ms)
        stored_ms = _settings().value(_SETTINGS_KEY_PLAYBACK_MS, VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS, type=int)
        self.play_interval.setCurrentIndex(max(self.play_interval.findData(stored_ms), 0))
        self.play_interval.setToolTip("Time between crops during playback")
        self.play_interval.currentIndexChanged.connect(self._on_play_interval_changed)
        zoom_row.addWidget(self.play_interval)
        # Scrolls horizontally when the center pane is too narrow for the row
        center_layout.addWidget(_HScrollRow(zoom_row), 0)
        self.image_stack = QStackedWidget()
        self.grid_model = CropGridModel(self._cache, self)
        self.grid_model.max_side_changed.connect(self._on_grid_max_side)
        self.grid_view = CropGridView()
        self.grid_view.setModel(self.grid_model)
        self.grid_view.zoom_requested.connect(self._zoom_by)
        self.grid_view.open_requested.connect(lambda row: self._open_single(self._crop_at(row)))
        self.grid_view.selectionModel().currentChanged.connect(self._on_grid_current_changed)
        self.grid_view.columns_changed.connect(self._on_grid_columns_changed)
        self.image_stack.addWidget(self.grid_view)
        self.single_view = SingleImageView()
        self.single_view.zoom_requested.connect(self._zoom_by)
        self.single_view.zoom_resolved.connect(self._on_single_zoom_resolved)
        self.single_view.navigate.connect(self._single_navigate)
        self.single_view.closed.connect(self._close_single)
        self.single_view.play_toggled.connect(self.toggle_playback)
        self.image_stack.addWidget(self.single_view)
        center_layout.addWidget(self.image_stack, 1)
        self.image_info_label = QLabel("")
        self.image_info_label.setWordWrap(True)
        center_layout.addWidget(self.image_info_label, 0)
        # Comparison strip: one crop per similar track
        compare_header = QHBoxLayout()
        self.compare_toggle = QToolButton()
        self.compare_toggle.setCheckable(True)
        self.compare_toggle.setChecked(bool(_settings().value(_SETTINGS_KEY_COMPARE, True, type=bool)))
        self.compare_toggle.setArrowType(Qt.ArrowType.DownArrow)
        self.compare_toggle.setAutoRaise(True)
        self.compare_toggle.setText("Compare with similar tracks")
        self.compare_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.compare_toggle.toggled.connect(self._on_compare_toggled)
        compare_header.addWidget(self.compare_toggle)
        self.compare_label = QLabel("")
        # Clipped when the pane is narrow, never widens it (the tooltip holds the full line)
        self.compare_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        compare_header.addWidget(self.compare_label, 1)
        center_layout.addLayout(compare_header)
        self.compare_model = CropGridModel(self._cache, self)
        self.compare_view = CropGridView()
        self.compare_view.setModel(self.compare_model)
        self.compare_view.setWrapping(False)
        self.compare_view.set_icon_side(_COMPARE_CELL)
        self.compare_view.setFixedHeight(_COMPARE_CELL + 26 + 22)  # cell, label row and horizontal scrollbar
        self.compare_view.setToolTip(
            "One crop per similar track: the other tracks of this individual, the earlier tracks offered as a "
            "link, then the tracks of your queue the model predicted as the same taxon, most confident first"
        )
        self.compare_view.open_requested.connect(self._on_compare_open)
        center_layout.addWidget(self.compare_view, 0)
        self._compare_keys: list[TrackKey | None] = []
        self._link_candidates: list[dict[str, Any]] = []
        self._link_group: list[dict[str, Any]] = []
        self.compare_toggle.setArrowType(Qt.ArrowType.DownArrow if self.compare_toggle.isChecked()
                                         else Qt.ArrowType.RightArrow)
        self.compare_view.setVisible(self.compare_toggle.isChecked())
        splitter.addWidget(center)

        # Right: verdict
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self.verdict_panel = VerdictPanel()
        self.verdict_panel.verdict_changed.connect(self._on_verdict_changed)
        self.verdict_panel.notes_changed.connect(self._on_notes_changed)
        self.verdict_panel.tag_added.connect(self._on_tag_added)
        self.verdict_panel.tag_moved.connect(self._on_tag_moved)
        self.verdict_panel.tag_removal_requested.connect(self._on_tag_removal)
        self.verdict_panel.set_morphospecies_source(
            lambda genus: self.session.morphospecies(genus) if self.session else [])
        self.verdict_panel.morphospecies_overview_requested.connect(self._open_morphospecies_dialog)
        self.verdict_panel.reset_requested.connect(self._reset_current)
        self.verdict_panel.action_done.connect(self._after_one_click)
        self.verdict_panel.custom_taxon_added.connect(self._on_custom_taxon)
        self.verdict_panel.batch_action.connect(self._on_batch_action)
        self.verdict_panel.apply_to_selection_requested.connect(self._apply_determination_to_selection)
        self.verdict_panel.apply_to_linked_requested.connect(self._apply_determination_to_linked)
        self.verdict_panel.link_requested.connect(self._toggle_link)
        self.verdict_panel.jump_requested.connect(self._on_link_jump)
        self.verdict_panel.show_all_toggled.connect(self._on_show_all_toggled)
        right_layout.addWidget(
            create_groupbox("Your validation", COLOR_GROUP_VALIDATION, self.verdict_panel)  # type: ignore[arg-type]
        )
        nav = QHBoxLayout()
        self.prev_btn = QPushButton("Previous  (PgUp)")
        self.prev_btn.setToolTip("Previous track (PgUp or Ctrl+Left); the arrow keys move between crops")
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        self.next_btn = QPushButton("Next  (PgDn)")
        self.next_btn.setToolTip("Next track (PgDn or Ctrl+Right); the arrow keys move between crops")
        self.next_btn.clicked.connect(lambda: self._step(1))
        self.next_todo_btn = StyledButton("Next unvalidated  (Enter)", COLOR_BTN_VALIDATE)
        self.next_todo_btn.setToolTip("Next track without a verdict")
        self.next_todo_btn.clicked.connect(self.next_unvalidated)
        for btn in (self.prev_btn, self.next_btn, self.next_todo_btn):
            btn.setMinimumWidth(60)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        nav.addWidget(self.next_todo_btn)
        right_layout.addLayout(nav)
        self.save_label = QLabel("")
        self.save_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        right_layout.addWidget(self.save_label)
        self.message_label = QLabel("")
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.message_label.setWordWrap(True)
        self._message_timer.timeout.connect(self.message_label.clear)
        right_layout.addWidget(self.message_label)
        right_layout.addStretch(1)
        right_scroll.setWidget(right)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        splitter.addWidget(right_scroll)
        # Panes must not collapse (except the track list)
        splitter.setChildrenCollapsible(False)
        splitter.setCollapsible(0, True)
        left.setMinimumWidth(200)
        center.setMinimumWidth(420)
        # The right pane is at least as wide as the verdict panel
        right.adjustSize()
        right_min = max(380, right.minimumSizeHint().width() + 12)
        right_scroll.setMinimumWidth(right_min)
        # Extra space goes to the center pane (crops viewer)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 10)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([260, 1200, right_min])
        self.splitter = splitter
        self._track_list_width = 260

    def _create_shortcuts(self) -> None:
        """Create the window-wide keyboard shortcuts."""
        def shortcut(keys: str, handler: Callable[[], None]) -> None:
            sc = QShortcut(QKeySequence(keys), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(handler)

        shortcut("Ctrl+0", lambda: self._open_single(self._single_index, zoom=1))
        shortcut("Ctrl+9", lambda: self._open_single(self._single_index, zoom=FIT))
        shortcut("O", self.show_full_frame)
        shortcut("A", lambda: self.verdict_panel.agree_down_to(self.session.model_rank) if self.session else None)
        shortcut("F", self.verdict_panel.toggle_false_positive)
        shortcut("U", self.verdict_panel.toggle_indeterminate)
        shortcut("I", self.verdict_panel.toggle_uncertain)
        shortcut("G", self.verdict_panel.toggle_aggregate)
        shortcut("Q", self.verdict_panel.toggle_low_quality)
        shortcut("M", self.verdict_panel.toggle_multiple)
        shortcut("L", self.verdict_panel.toggle_link)
        shortcut("D", self.verdict_panel.apply_first_recent)
        shortcut("Ctrl+R", self._reset_current)
        shortcut("Space", self.toggle_playback)
        for i, rank in enumerate(VALIDATION_RANKS[:-1], start=1):
            shortcut(str(i), lambda r=rank: self.verdict_panel.agree_down_to(r))
        for i in range(1, _TAG_SHORTCUTS + 1):
            shortcut(f"Alt+{i}", lambda n=i - 1: self.verdict_panel.toggle_tag(n))
        shortcut("PgDown", lambda: self._step(1))
        shortcut("PgUp", lambda: self._step(-1))
        shortcut("Ctrl+Right", lambda: self._step(1))
        shortcut("Ctrl+Left", lambda: self._step(-1))
        shortcut("Return", self._on_return_key)
        shortcut("Enter", self._on_return_key)
        shortcut("Ctrl+S", self.save_now)
        shortcut("Ctrl+L", self.toggle_track_list)
        shortcut("Ctrl+F", self.focus_search)
        shortcut("F1", self.show_help)

    def load_session(self, run: ValidationRun, session: ValidationSession, taxonomy: TaxonomyIndex) -> None:
        """Open a session: log file, track list, sort options, zoom and the start track."""
        self._advance_timer.stop()  # a pending auto-advance belongs to the previous session
        self.save_now()
        self._close_session_log()  # one log per open session
        self._session_log = open_log_file(session.log_path, mode="a")
        logger.info("=" * 60)
        logger.info("Validation session %s of '%s' opened by '%s'", session.validation_session_id, run.root.name,
                    session.validator)
        self.run = run
        self.session = session
        self.taxonomy = taxonomy
        frame_dir = session.meta["ui"].get("frame_dir")
        self._frame_locator = FrameLocator(run, Path(frame_dir) if frame_dir else None)
        self.save_label.clear()
        self._show_dropped = False
        self.dropped_btn.blockSignals(True)
        self.dropped_btn.setChecked(False)
        self.dropped_btn.blockSignals(False)
        self.dropped_btn.setVisible(bool(run.crop_filter) and not session.blind)
        self._show_message("")
        self.verdict_panel.set_taxonomy(taxonomy)
        self.verdict_panel.set_blind(session.blind)
        self._show_tags()
        self.track_model.set_blind(session.blind, apply=False)
        source = str(_settings().value(_SETTINGS_KEY_TAXON_SOURCE, "pred"))
        self.track_model.set_taxon_source(source, apply=False)
        self.det_source_btn.setChecked(self.track_model.taxon_source == "det")
        self.pred_source_btn.setChecked(self.track_model.taxon_source == "pred")
        self.sort_combo.blockSignals(True)
        requested_sort = str(_settings().value(_SETTINGS_KEY_SORT, TrackListModel.DEFAULT_SORT))
        stored_sort = requested_sort if requested_sort in TrackListModel.SORTS else TrackListModel.DEFAULT_SORT
        if not self._update_taxonomy_sort() and stored_sort == "taxonomy":
            stored_sort = TrackListModel.DEFAULT_SORT
        # Setting sort: at least two setting groups among the session's tracks
        session_tracks = run.tracks.join(
            pl.DataFrame(session.keys(), schema=dict.fromkeys(TRACK_KEY_COLUMNS, pl.String), orient="row"),
            on=TRACK_KEY_COLUMNS, how="semi")
        setting_item = self.sort_combo.model().item(self.sort_combo.findData("setting"))  # type: ignore[union-attr]
        setting_item.setEnabled(setting_strata_available(session_tracks))
        if not setting_item.isEnabled() and stored_sort == "setting":
            stored_sort = TrackListModel.DEFAULT_SORT
        for mode, field in TrackListModel.NUMERIC_SORTS.items():
            available = field not in _SORT_COLUMNS or _SORT_COLUMNS[field] in run.tracks.columns
            item = self.sort_combo.model().item(self.sort_combo.findData(mode))  # type: ignore[union-attr]
            item.setEnabled(available)
            if not available and stored_sort == mode:
                stored_sort = TrackListModel.DEFAULT_SORT
        self.sort_combo.setCurrentIndex(max(self.sort_combo.findData(stored_sort), 0))
        self.sort_combo.blockSignals(False)
        # The direction belongs to the remembered sort, a fallback starts in its natural direction
        reverse = (stored_sort == requested_sort
                   and bool(_settings().value(_SETTINGS_KEY_SORT_REVERSE, False, type=bool)))
        self._set_sort_reverse_button(reverse)
        self.track_model.set_sort(self.sort_combo.currentData(), self.sort_reverse_btn.isChecked(), apply=False)
        self._keys = session.keys()
        self._key_set = set(self._keys)
        self._key_pos = {key: i for i, key in enumerate(self._keys)}
        self._link_partners = run.link_partners(self._key_set)
        extra_cols = [c for c in ("start_time", *_SORT_COLUMNS.values(), SETTING_COLUMN)
                      if c in run.tracks.columns]
        extras: dict[TrackKey, dict[str, Any]] = {
            tuple(row[:3]): dict(zip(extra_cols, row[3:], strict=True))
            for row in run.tracks.select([*TRACK_KEY_COLUMNS, *extra_cols]).iter_rows()
        } if extra_cols else {}
        rows = []
        for key in self._keys:
            base = session.base_row(key) or {}
            extra = extras.get(key, {})
            rows.append({
                "key": key, "device_id": key[0], "session_id": key[1], "track_id": key[2],
                "device_no": run.device_numbers.get(key[0]), "setting": extra.get(SETTING_COLUMN),
                "pred": base.get("pred"), "prob": base.get("pred_prob_weighted"),
                **{f"pred_{rank}": base.get(f"pred_{rank}") for rank in VALIDATION_RANKS},
                "start_time": extra.get("start_time"),
                **{field: extra.get(column) for field, column in _SORT_COLUMNS.items()},
                "added": bool(base) and base.get("stratum_id") is None,
            })
        self.track_model.set_rows(rows)
        self.progress_bar.setMaximum(max(len(self._keys), 1))
        self._grid_zoom = _parse_grid_zoom(str(_settings().value(_SETTINGS_KEY_ZOOM, "")))
        self._single_zoom = _parse_single_zoom(str(_settings().value(_SETTINGS_KEY_SINGLE_ZOOM, FIT)))
        self._view_mode = "grid"
        self._apply_zoom()
        self._update_progress()
        last_key = session.meta["ui"].get("last_track")
        start_key = tuple(last_key) if isinstance(last_key, list) and len(last_key) == 3 else None
        if start_key not in self._keys:
            validated = set(session.validated_keys())
            listed = self._visible_keys() or self._keys
            start_key = next((k for k in listed if k not in validated), listed[0] if listed else None)
        if start_key is not None:
            self._show_track(start_key)
        if not session.meta["ui"].get("guidelines_shown"):
            session.set_ui("guidelines_shown", True)
            QTimer.singleShot(_GUIDELINES_DELAY_MS, self.show_help)

    def save_now(self) -> None:
        """Save the session if it has unsaved changes (autosave, Ctrl+S, before leaving)."""
        self._flush_time()
        if self.session is None or not self.session.unsaved:
            return
        try:
            self.session.save()
            self.save_label.setText(f"Saved ✓ {self.session.meta['updated'][11:19]}")
        except OSError as e:
            logger.exception("Saving the validation session failed")
            self.save_label.setText(f"<span style='color:{_error_color()}'>Save failed: {e}</span>")

    def _show_message(self, text: str, duration_ms: int = _MESSAGE_DURATION_MS_DEFAULT) -> None:
        """Show an action message below the save state, replacing the previous one.

        Args:
            text: The message; empty clears the line.
            duration_ms: Time until the message is cleared; 0 keeps it until the next message.
        """
        self._message_timer.stop()
        self.message_label.setText(text)
        if text and duration_ms > 0:
            self._message_timer.start(duration_ms)

    @Slot(object)
    def forget_session(self, csv_path: Path) -> None:
        """Close the session of 'csv_path' if it is loaded (before deletion)."""
        if self.session is not None and self.session.csv_path == Path(csv_path):
            self._save_timer.stop()
            self._close_session_log()
            self.session = None
            self.save_label.setText("Session deleted")
            self._show_message("")

    def _update_progress(self) -> None:
        """Update the progress bar, the verdict summary of the top bar and the panel's morphospecies row."""
        if self.session is None:
            return
        self.verdict_panel.refresh_morphospecies()  # lists a name the session stored after the panel's sync
        validated, total = self.session.progress()
        self.progress_bar.setMaximum(max(total, 1))
        self.progress_bar.setValue(validated)
        counts: dict[str, int] = {}
        low = linked = 0
        several_taxa = dict.fromkeys(DIFFERENT_TAXA_TYPES, 0)
        for key in self.session.validated_keys():
            verdict_type, _, _ = self.session.derived(key)
            counts[verdict_type or ""] = counts.get(verdict_type or "", 0) + 1
            entry = self.session.verdicts[key]
            if entry.image_quality == "low":
                low += 1
            if entry.multiple_individuals in several_taxa and not entry.false_positive:
                several_taxa[entry.multiple_individuals] += 1
            if entry.same_individual_as and not entry.false_positive:
                linked += 1
        parts = []
        for verdict_type in VERDICT_TYPES:
            n = counts.get(verdict_type, 0)
            if n:
                pct = 100 * n / max(validated, 1)
                parts.append(f"<span style='color:{COLOR_VERDICT[verdict_type]}'>"
                             f"{VERDICT_LABELS[verdict_type]} {pct:.0f} %</span>")
        if linked:
            parts.append(f"<span style='color:{COLOR_FLAG_SAME_INDIVIDUAL}'>linked {linked}</span>")
        for kind, n in several_taxa.items():
            if n:
                parts.append(f"<span style='color:{COLOR_FLAG_MULTIPLE_INDIVIDUALS}'>"
                             f"{MULTIPLE_INDIVIDUALS_LABELS[kind].lower()} {n}</span>")
        if low:
            parts.append(f"<span style='color:{COLOR_FLAG_LOW_QUALITY}'>low image quality {low}</span>")
        self.summary_label.setText(" · ".join(parts))

    def _flush_time(self) -> None:
        """Add the time spent on the current track to its effort."""
        if self.session is not None and self._current is not None and self._shown_at is not None:
            self.session.add_seconds(self._current, time.monotonic() - self._shown_at)
        self._shown_at = time.monotonic() if self._current is not None else None

    def refresh_theme(self) -> None:
        """Re-render texts with theme colors."""
        self.info_panel.refresh_theme()
        self.verdict_panel.refresh_theme()

    @Slot()
    def show_help(self) -> None:
        """Show the guidelines and keyboard shortcuts."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Validation help")
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(False)
        browser.document().setDocumentMargin(14)
        browser.document().setIndentWidth(16)
        browser.document().setDefaultStyleSheet(_HELP_CSS)
        browser.setHtml(_GUIDELINES_HTML + _SHORTCUTS_HTML)
        layout.addWidget(browser, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        # Fit the content, at most the screen size
        screen = (self.screen() or QApplication.primaryScreen()).availableGeometry()
        width = min(760, int(screen.width() * 0.9))
        browser.document().setTextWidth(width - 40)
        content_height = int(browser.document().size().height()) + buttons.sizeHint().height() + 60
        dialog.resize(width, min(content_height, int(screen.height() * 0.85)))
        dialog.exec()
        dialog.deleteLater()  # not kept as a child of the page

    @Slot()
    def show_stats(self) -> None:
        """Save and open the statistics window."""
        if self.session is None:
            return
        self.save_now()
        dialog = StatsDialog(self.session, self)
        dialog.exec()
        dialog.deleteLater()  # tables, charts and the other sessions are not kept

    @Slot()
    def export_validated(self) -> None:
        """Save and write the validated export of the session."""
        if self.session is None or self.run is None:
            return
        self.save_now()
        _export_validated(self, self.session, self.run, self.taxonomy)

    def leave_session(self) -> None:
        """Save, close the session log and return to the setup page ('Back' button)."""
        self._advance_timer.stop()  # a pending auto-advance belongs to the session left
        self.save_now()
        self._close_session_log()
        self.back_requested.emit()

    def _show_prefill_note(self, key: TrackKey) -> None:
        """Tell the verdict panel where the track's entry was pre-filled from and who determined it (kept by the
        session, not the panel)."""
        entry = self.session.verdict(key) if self.session is not None else None
        note = ""
        if entry is not None and entry.prefill_source:
            note = f"pre-filled from {entry.prefill_source}" + (" (edited)" if entry.prefill_edited else "")
        self.verdict_panel.set_prefill_note(note, self._other_author(entry) if entry is not None else None)

    def _other_author(self, entry: Verdict) -> str | None:
        """Return the validator who made a validated entry's determination, if not the session's validator."""
        if self.session is None or not entry.validated or same_validator(entry.author, self.session.validator):
            return None
        return entry.author

    def _status_of(self, key: TrackKey) -> RowStatus:
        """Return the RowStatus of a track for the track list."""
        if self.session is None or self.run is None:
            return RowStatus()
        group = self.session.group_of(key)
        individual = anchor_of(group, self.run.track_start_times) if len(group) > 1 else None
        n_individual = len(group) if individual else 0
        candidate = not self._link_excluded(key) and any(
            not self._link_excluded(other) for other in self._link_partners.get(key, ()))
        verdict = self.session.verdict(key)
        if verdict is None:
            return RowStatus(individual=individual, n_individual=n_individual, link_candidate=candidate)
        if not verdict.validated:
            return RowStatus(None, verdict.image_quality == "low",
                             has_qualifier(verdict.qualifier, ID_QUALIFIER_INC),
                             verdict.multiple_individuals, individual, n_individual, candidate,
                             verdict.prefill_source, verdict.prefill_edited, verdict.tags, verdict.notes.strip())
        verdict_type, _, lowest = self.session.derived(key)
        determination, lineage = None, ()
        if lowest:  # not for false positives or nothing determined
            determinate = verdict.determinate_ranks()
            morphospecies = verdict.morphospecies()
            lineage = (*[verdict.val.get(rank) if rank in determinate else None for rank in VALIDATION_RANKS],
                       morphospecies)
            mark = qualifier_mark(verdict.qualifier, lowest)
            determination = morphospecies or (f"{verdict.val[lowest]} {mark}" if mark else verdict.val[lowest])
        return RowStatus(verdict_type, verdict.image_quality == "low",
                         bool(has_qualifier(verdict.qualifier, ID_QUALIFIER_INC) and lowest),
                         verdict.multiple_individuals if not verdict.false_positive else None,
                         individual, n_individual, candidate,
                         verdict.prefill_source, verdict.prefill_edited, verdict.tags, verdict.notes.strip(),
                         determination, lineage, self._other_author(verdict))

    def _apply_list_filter(self, *_args: Any) -> None:
        """Apply the list filter and search, keeping the shown track selected."""
        self.track_model.set_filter(self.filter_combo.currentData(), self.search_edit.text())
        self.list_count_label.setText(f"{self.track_model.rowCount()} of {len(self._keys)} tracks shown")
        if self._current is not None:
            list_row = self.track_model.row_of_key(self._current)
            if list_row >= 0:
                self._select_list_row(self.track_model.index(list_row))

    def _on_sort_changed(self, _index: int) -> None:
        """Re-sort the track list in the natural direction of the new mode, remember it and scroll to the top."""
        mode = self.sort_combo.currentData()
        _settings().setValue(_SETTINGS_KEY_SORT, mode)
        _settings().setValue(_SETTINGS_KEY_SORT_REVERSE, False)
        self._set_sort_reverse_button(False)
        self._resort()

    def _update_taxonomy_sort(self) -> bool:
        """Enable the taxonomy sort where it is offered and return whether it is.

        It needs a predicted rank; a blind session sorts only the determinations by taxon, not the prediction.
        """
        blind = self.session is not None and self.session.blind
        available = (self.run is not None and bool(self.run.active_ranks)
                     and not (blind and self.track_model.taxon_source == "pred"))
        item = self.sort_combo.model().item(self.sort_combo.findData("taxonomy"))  # type: ignore[union-attr]
        item.setEnabled(available)
        return available

    def _set_taxon_source(self, source: str) -> None:
        """Show, sort and search the track list by prediction or determination, keeping the shown track selected."""
        if source == self.track_model.taxon_source:
            return
        _settings().setValue(_SETTINGS_KEY_TAXON_SOURCE, source)
        self.track_model.set_taxon_source(source, apply=False)
        if not self._update_taxonomy_sort() and self.sort_combo.currentData() == "taxonomy":
            # Blind session back to the prediction: its taxonomy order would reveal the hidden predictions
            self.sort_combo.setCurrentIndex(self.sort_combo.findData(TrackListModel.DEFAULT_SORT))
            return
        self._apply_list_filter()

    def _on_sort_reverse_toggled(self, reverse: bool) -> None:
        """Reverse the direction of the sort, remember it and scroll to the top."""
        _settings().setValue(_SETTINGS_KEY_SORT_REVERSE, reverse)
        self._set_sort_reverse_button(reverse)
        self._resort()

    def _set_sort_reverse_button(self, reverse: bool) -> None:
        """Show the direction of the current sort on its button (disabled if the sort is not reversible)."""
        natural, reversed_order = _SORT_DIRECTIONS[self.sort_combo.currentData()]
        reverse = reverse and reversed_order is not None
        self.sort_reverse_btn.blockSignals(True)
        self.sort_reverse_btn.setChecked(reverse)
        self.sort_reverse_btn.blockSignals(False)
        self.sort_reverse_btn.setEnabled(reversed_order is not None)
        # ↑ ascending (A-Z, earliest, lowest first), ↓ descending
        descending = (self.sort_combo.currentData() in TrackListModel.NUMERIC_SORTS) != reverse
        self.sort_reverse_btn.setText("↓" if descending else "↑")
        self.sort_reverse_btn.setToolTip(
            f"Order: {reversed_order if reverse else natural}" + (
                f" · click for {natural if reverse else reversed_order}" if reversed_order is not None
                else " (cannot be reversed)"))

    def _resort(self) -> None:
        """Re-sort the track list by the current mode and direction and scroll to the top."""
        self.track_model.set_sort(self.sort_combo.currentData(), self.sort_reverse_btn.isChecked())
        self._apply_list_filter()
        self.track_view.scrollToTop()

    def _visible_keys(self) -> list[TrackKey]:
        """Return the keys of the tracks shown in the list, in list order."""
        return [k for k in (self.track_model.key_at(i) for i in range(self.track_model.rowCount())) if k is not None]

    def _select_list_row(self, index: QModelIndex) -> None:
        """Make 'index' the current and only selected row (also with Ctrl held)."""
        self._syncing_list = True
        self.track_view.selectionModel().setCurrentIndex(
            index, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
        self._syncing_list = False

    def _on_list_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        """Show the track that became current in the list."""
        if self._syncing_list:
            return
        key = self.track_model.key_at(current.row())
        if key is not None and key != self._current:
            self._show_track(key)

    def _on_list_selection_changed(self, *_args: Any) -> None:
        """Update the batch banner for the selected tracks."""
        self._sync_batch()

    def _sync_batch(self) -> None:
        """Update the batch banner and the 'Same individual' button for the selected tracks."""
        self.verdict_panel.set_batch_count(len(self._selected_keys()), len(self._batch_targets()))
        self.verdict_panel.set_batch_link(self._batch_link_state())

    def _selected_keys(self) -> list[TrackKey]:
        """Return the keys of the selected tracks."""
        keys = [self.track_model.key_at(idx.row()) for idx in self.track_view.selectionModel().selectedIndexes()]
        return [k for k in keys if k is not None]

    @Slot()
    def toggle_track_list(self) -> None:
        """Collapse or restore the track list pane."""
        sizes = self.splitter.sizes()
        if sizes[0] > 0:
            self._track_list_width = sizes[0]
            self.splitter.setSizes([0, sizes[1] + sizes[0], sizes[2]])
        else:
            width = max(self._track_list_width, 200)
            self.splitter.setSizes([width, max(sizes[1] - width, 420), sizes[2]])

    @Slot()
    def focus_search(self) -> None:
        """Focus the track list search with its text selected (restores a collapsed track list)."""
        if self.splitter.sizes()[0] == 0:
            self.toggle_track_list()
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    def _show_track(self, key: TrackKey) -> None:
        """Show a track (info, verdict form, comparison, crops) and prefetch the next one."""
        if self.run is None or self.session is None:
            return
        self._flush_time()
        self._stop_playback()
        self._cache.cancel_pending()
        self._current = key
        self._shown_at = time.monotonic()
        row = self.run.track_row(key) or {}
        model = self.session.model_lineage(key)
        self.info_panel.show_track(self.run, key, row, model)
        self._link_candidates, self._link_group = self._link_context(key)
        self.verdict_panel.set_link_context(self._link_candidates, self._link_group,
                                            order_hint=self.sort_combo.currentData() not in TrackListModel.CHRONO_SORTS)
        self._after_link_context()
        self._update_link_highlight()
        self.verdict_panel.load(model, self.session.verdict(key), self.session.model_rank,
                                self.session.recent_lineages())
        self._show_prefill_note(key)
        self._sync_blind_visibility()
        self._populate_comparison(key, row)
        self._load_crops(key)
        focus = QApplication.focusWidget()
        view = self.image_stack.currentWidget()
        if isinstance(focus, (QLineEdit, TaxonCombo)) and self.verdict_panel.isAncestorOf(focus) and view is not None:
            view.setFocus()
        # Keep the list selection in sync
        list_row = self.track_model.row_of_key(key)
        if list_row >= 0:
            idx = self.track_model.index(list_row)
            if self.track_view.currentIndex() != idx:
                self._select_list_row(idx)
                self.track_view.scrollTo(idx)
        self.session.set_ui("last_track", list(key))
        # Prefetch the next track's thumbnails
        next_key = self.track_model.key_at(list_row + 1) if list_row >= 0 else None
        if next_key is None:
            pos = self._key_pos.get(key, -1)
            next_key = self._keys[pos + 1] if 0 <= pos < len(self._keys) - 1 else None
        if next_key is not None:
            next_images = self.run.images_for(next_key)
            paths = [str(p) for p in (self.run.crop_abs_path(c)
                                      for c in next_images["crop_path"].to_list()[:_PREFETCH_NEXT_CROPS]) if p]
            self._cache.prefetch(paths)

    def _crop_tracks(self, key: TrackKey) -> list[TrackKey]:
        """Return the tracks whose crops the grid shows for 'key': with 'Show all tracks' every track of its
        individual in the queue (in time order), else 'key' alone."""
        members = [m["key"] for m in self._link_group if m.get("in_queue")] if self._current == key else []
        return members if self._show_all and len(members) > 1 and key in members else [key]

    def _load_crops(self, key: TrackKey, keep: int | None = None) -> None:
        """Show the crops of a track in the grid and single view, including dropped ones if shown.

        With 'Show all tracks' the crops of every track of its individual in the queue (see _crop_tracks()), each
        track starting a new grid row, the shown track tinted; the single view and playback run through all.

        Args:
            key: Track.
            keep: Crop to stay on (index into the shown crops: by its track and timestamp, else the nearest crop
                still shown); None starts at the first crop of 'key'.
        """
        if self.run is None:
            return
        tracks = self._crop_tracks(key)
        several = len(tracks) > 1
        self._grid_tracks = tracks
        n_dropped = sum(self.run.n_dropped(track) for track in tracks)
        self.dropped_btn.setText(f"Dropped ({n_dropped})")
        self.dropped_btn.setEnabled(n_dropped > 0)
        previous = self._image_rows
        tint = QColor(COLOR_FLAG_SAME_INDIVIDUAL)
        tint.setAlpha(_SHOWN_TRACK_TINT_ALPHA)
        self._crops_by_track = []
        for track in tracks:
            crops: list[dict[str, Any]] = []
            for img in self.run.images_for(track, dropped=self._show_dropped).to_dicts():
                path = self.run.crop_abs_path(img.get("crop_path"))
                dropped = img.get("drop_reason") is not None
                time_text = _fmt_time(img.get("timestamp"))[11:19]
                crops.append({
                    "key": track, "path": str(path) if path else "",
                    # The first crop of each track names it
                    "label": ("✕ " if dropped else "") + (f"ID {track[2]} · {time_text}" if several and not crops
                                                          else time_text),
                    "tooltip": self._crop_tooltip(img, track), "data": img,
                    **({"background": tint.name(QColor.NameFormat.HexArgb)} if several and track == key else {}),
                    **({"foreground": _error_color(), "dropped": True} if dropped else {}),
                })
            self._crops_by_track.append(crops)
        self._image_rows = [crop for crops in self._crops_by_track for crop in crops]
        self.full_frame_btn.setEnabled(bool(self._image_rows))
        self._set_grid_rows()
        if self._view_mode == "grid":
            self._apply_zoom()
        self.image_info_label.clear()  # the current crop below fills it
        # The first crop of the shown track, else the kept crop or the nearest one still shown (the later one on a tie)
        row = next((i for i, r in enumerate(self._image_rows) if r["key"] == key), 0)
        if keep is not None and 0 <= keep < len(previous):
            rows_by_crop = {(r["key"], r["data"].get("timestamp")): i for i, r in enumerate(self._image_rows)}
            for i in sorted(range(len(previous)), key=lambda i: (abs(i - keep), i < keep)):
                if (crop := (previous[i].get("key"), previous[i]["data"].get("timestamp"))) in rows_by_crop:
                    row = rows_by_crop[crop]
                    break
        if self._image_rows:
            index = self.grid_model.index(self._grid_positions[row])
            self.grid_view.setCurrentIndex(index)
            if keep is None and not several:
                self.grid_view.scrollToTop()
            else:
                self.grid_view.scrollTo(index, QAbstractItemView.ScrollHint.PositionAtTop if keep is None
                                        else QAbstractItemView.ScrollHint.EnsureVisible)
        if self.image_stack.currentWidget() is self.single_view:
            self._single_index = row
            self._show_single()

    def _set_grid_rows(self) -> None:
        """Fill the grid with the shown crops, each track of several starting a new grid row."""
        several = len(self._crops_by_track) > 1
        # Several tracks: a fixed scrollbar keeps the cells per row, and so the row breaks, stable
        self.grid_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn if several
                                                  else Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        rows, self._grid_positions = grid_rows_by_track(self._crops_by_track, self.grid_view.columns())
        self.grid_model.set_images(rows)

    def _crop_at(self, grid_row: int) -> int:
        """Return the index of the crop in a grid row (the nearest earlier crop for an empty cell)."""
        return max(0, bisect.bisect_right(self._grid_positions, grid_row) - 1)

    def _on_grid_columns_changed(self, _columns: int) -> None:
        """Move the row breaks between the tracks after the width or the zoom of the grid changed."""
        if len(self._crops_by_track) > 1:
            self._set_grid_rows()
            if self._image_rows:
                crop = min(self._single_index, len(self._image_rows) - 1)
                self.grid_view.setCurrentIndex(self.grid_model.index(self._grid_positions[crop]))

    def _on_show_all_toggled(self, checked: bool) -> None:
        """Show the crops of all tracks of the individual, or of the shown track only (remembered)."""
        self._show_all = checked
        _settings().setValue(_SETTINGS_KEY_SHOW_ALL, checked)
        if self._current is not None:
            self._stop_playback()
            self._load_crops(self._current)

    def _after_link_context(self) -> None:
        """Update 'Show all tracks' and the crops after the individual of the shown track changed."""
        if self._current is None:
            return
        n_tracks = sum(1 for m in self._link_group if m.get("in_queue"))
        self.verdict_panel.set_show_all(self._show_all, n_tracks if len(self._link_group) > 1 else 1)
        # Only for the track the grid shows: a newly shown track loads its crops next (_show_track())
        if self._current in self._grid_tracks and self._crop_tracks(self._current) != self._grid_tracks:
            self._load_crops(self._current, keep=self._single_index)

    def _on_dropped_toggled(self, checked: bool) -> None:
        """Show or hide the crops the run's crop filter dropped, staying on the shown crop."""
        self._stop_playback()
        self._show_dropped = checked
        if self._current is not None:
            self._load_crops(self._current, keep=self._single_index)

    def _drop_reason(self, img: dict[str, Any]) -> str:
        """Return why the run's crop filter dropped a crop (empty if kept)."""
        setting = img.get("drop_reason")
        if setting is None or self.run is None:
            return ""
        threshold = self.run.crop_filter.get(setting)
        if setting == "min_det_conf":
            return f"detection confidence {img.get('confidence'):g} < {threshold:g}"
        return f"prediction probability {img.get('bioclip_top1_prob'):g} < {threshold:g}"

    def _model_hidden(self, track: TrackKey | None) -> bool:
        """Return whether the model's choices on a track's crops are hidden (blind): while the shown track is not
        determined, and for another track of the individual not validated yet."""
        if self.verdict_panel.blind_hidden:
            return True
        if self.session is None or not self.session.blind or track is None or track == self._current:
            return False
        entry = self.session.verdict(track)
        return entry is None or not entry.validated

    def _crop_tooltip(self, img: dict[str, Any], track: TrackKey | None = None) -> str:
        """Return the crop tooltip: drop reason, track (of several), file, time, the model's 1st choice (not when
        blind) and size."""
        parts = [Path(img.get("crop_path") or "").name, _fmt_time(img.get("timestamp"))]
        if track is not None and len(self._grid_tracks) > 1:
            parts.insert(0, f"Track {track[2]}")
        if reason := self._drop_reason(img):
            parts.insert(0, f"Dropped by the crop filter: {reason}")
        top1 = next((img[c] for c in img if c.startswith("bioclip_top1_") and not c.endswith("_prob") and img[c]),
                    None)
        if top1 and not self._model_hidden(track):
            parts.append(f"1st choice: {top1} ({_fmt(img.get('bioclip_top1_prob'))})")
        if img.get("bbox_length_mm") is not None:
            parts.append(f"size ≈ {_fmt(img.get('bbox_length_mm'), 1)} × {_fmt(img.get('bbox_width_mm'), 1)} mm")
        return "\n".join(parts)

    def _sync_blind_visibility(self) -> None:
        """Hide the model's information while a blind track is undetermined."""
        hidden = self.verdict_panel.blind_hidden
        self.info_panel.set_prediction_visible(not hidden)
        self.compare_view.setVisible(self.compare_toggle.isChecked() and not hidden)
        self.compare_label.setVisible(not hidden)
        if hidden:
            self.compare_model.set_images([])
            self._compare_keys = []
        if hidden != self._crops_hidden:
            # Crop texts name the model's choices: shown once determined
            self._crops_hidden = hidden
            for row in self._image_rows:
                row["tooltip"] = self._crop_tooltip(row["data"], row.get("key"))
            self.grid_model.refresh_rows()
            if self._image_rows:
                if self.image_stack.currentWidget() is self.single_view:
                    self._show_single()
                else:
                    self._show_image_info(self._image_rows[min(self._single_index, len(self._image_rows) - 1)])

    def _link_context(self, key: TrackKey) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return '(link candidates, individual)' of a track; the candidates are earlier tracks of the queue."""
        if self.run is None or self.session is None:
            return [], []
        candidates = []
        for cand in self.run.previous_tracks(key):
            if cand["key"] not in self._key_set or self._link_excluded(cand["key"]):
                continue  # only tracks of the queue are linked (the validator sees them)
            cand["human"] = self._human_lineage(cand["key"])
            candidates.append(cand)
        group = []
        members = self.session.group_of(key)
        if len(members) > 1:
            queue = self._key_set
            for member in sort_tracks_chronologically(members, self.run.track_start_times):
                row = self.run.track_row(member) or {}
                entry = self.session.verdict(member)
                false_positive = self._link_excluded(member)
                # Different taxa in track: the individual may be one of them, so its determination can differ
                in_track = (entry is not None and not entry.false_positive
                            and entry.multiple_individuals == DIFFERENT_TAXA_IN_TRACK)
                group.append({
                    "key": member, "track_id": member[2], "is_current": member == key, "in_queue": member in queue,
                    "human": self._human_lineage(member), "start_time": row.get("start_time"),
                    "determined": self._determination_with_rank(member),
                    "pred": None if self.session.blind else self.session.model_lineage(member),
                    "end_time": row.get("end_time"), "warning": "not an arthropod" if false_positive else None,
                    "note": MULTIPLE_INDIVIDUALS_LABELS[DIFFERENT_TAXA_IN_TRACK].lower() if in_track else None,
                    "aggregate": entry is not None and has_qualifier(entry.qualifier, ID_QUALIFIER_AGG),
                    "gap_s": self.run.link_gap(member, key),
                })
        return candidates, group

    def _determination_with_rank(self, key: TrackKey) -> str | None:
        """Return the determination of a track as its list row shows it, with its rank, e.g. 'Syrphidae (family)',
        'Episyrphus balteatus agg. (species)' or 'sp. A (morphospecies)'; None if not determined.
        """
        status = self._status_of(key)
        if not status.determination or self.session is None:
            return None
        rank = MORPHOSPECIES_KEY if status.lineage and status.lineage[-1] else self.session.derived(key)[2]
        return f"{status.determination} ({rank})"

    def _human_lineage(self, key: TrackKey) -> Lineage | None:
        """Return the validator's lineage of a track, None if not validated or a false positive."""
        other = self.session.verdict(key) if self.session else None
        if other is None or not other.validated or other.false_positive:
            return None
        return {r: v for r, v in other.val.items() if v and v != INDET_LABEL} or None

    @property
    def _single_mode(self) -> bool:
        """Whether the single-image view is active."""
        return self._view_mode == "single"

    def _set_view_mode(self, mode: str) -> None:
        """Switch between the grid and the single-image view."""
        if mode == "single":
            self._open_single(self._single_index)
        else:
            self._close_single()

    def _grid_ladder(self) -> list[GridZoom]:
        """Return the grid zoom steps of the track: cell sizes below the largest crop, then 1x, 2x, ..."""
        max_side = self.grid_model.max_side
        dpr = self.grid_view.devicePixelRatioF()  # cell sizes are logical, crop sizes physical pixels
        ladder: list[GridZoom] = [("px", s) for s in GRID_ZOOM_STEPS if not max_side or s * dpr < max_side]
        k = 1
        while len(ladder) < len(GRID_ZOOM_STEPS):
            ladder.append(("x", k))
            k += 1
        return ladder

    def _grid_step_for(self, zoom: GridZoom) -> int:
        """Return the slider position of a grid zoom (nearest step)."""
        ladder = self._grid_ladder()
        if zoom in ladder:
            return ladder.index(zoom)
        mode, value = zoom
        if mode == "px":
            smaller = [i for i, (m, v) in enumerate(ladder) if m == "px" and v <= value]
            return smaller[-1] if smaller else ladder.index(("x", 1))
        magnified = [i for i, (m, v) in enumerate(ladder) if m == "x" and v <= value]
        return magnified[-1] if magnified else len(ladder) - 1

    def _apply_zoom(self) -> None:
        """Show the active view with its remembered zoom."""
        self.zoom_slider.blockSignals(True)
        if self._single_mode:
            self.image_stack.setCurrentWidget(self.single_view)
            self.zoom_slider.setRange(0, len(SINGLE_ZOOM_STEPS) - 1)
            self.single_view.set_zoom(self._single_zoom)
            self._show_single()
            self._sync_single_readout(self.single_view.effective_zoom)
            self.single_view.setFocus()
            _settings().setValue(_SETTINGS_KEY_SINGLE_ZOOM, str(self._single_zoom))
        else:
            self.image_stack.setCurrentWidget(self.grid_view)
            self.zoom_slider.setRange(0, len(GRID_ZOOM_STEPS) - 1)
            ladder = self._grid_ladder()
            step = self._grid_step_for(self._grid_zoom)
            resolved = ladder[step]
            self.grid_view.set_zoom(resolved)
            mode, value = resolved
            self.zoom_slider.setValue(step)
            magnified = "1:1" if value == 1 else f"{value}×"
            self.zoom_label.setText(f"Grid · {value} px" if mode == "px" else f"Grid · {magnified}")
            # Keep the requested zoom, not the fallback
            mode, value = self._grid_zoom
            _settings().setValue(_SETTINGS_KEY_ZOOM, f"{mode}:{value}")
        self.zoom_slider.blockSignals(False)
        self.grid_mode_btn.setChecked(not self._single_mode)
        self.single_mode_btn.setChecked(self._single_mode)
        self.fit_btn.setChecked(self._single_mode and self._single_zoom == FIT)
        self.original_btn.setChecked(self._single_mode and self._single_zoom == 1)

    def _on_zoom_slider(self, value: int) -> None:
        """Apply the zoom step of the slider to the active view."""
        if self._single_mode:
            self._single_zoom = SINGLE_ZOOM_STEPS[max(0, min(value, len(SINGLE_ZOOM_STEPS) - 1))]
        else:
            self._grid_zoom = self._grid_ladder()[max(0, min(value, len(GRID_ZOOM_STEPS) - 1))]
        self._apply_zoom()

    def _zoom_by(self, delta: int) -> None:
        """Zoom the active view by one step."""
        if self._single_mode:
            current = self.single_view.effective_zoom
            pos = SINGLE_ZOOM_STEPS.index(current) if current in SINGLE_ZOOM_STEPS else 0
            self._single_zoom = SINGLE_ZOOM_STEPS[max(0, min(pos + delta, len(SINGLE_ZOOM_STEPS) - 1))]
        else:
            step = self._grid_step_for(self._grid_zoom)
            self._grid_zoom = self._grid_ladder()[max(0, min(step + delta, len(GRID_ZOOM_STEPS) - 1))]
        self._apply_zoom()

    def _on_grid_max_side(self, _side: int) -> None:
        """Resize magnified cells after a larger crop was decoded."""
        if not self._single_mode:
            self._apply_zoom()

    def _open_single(self, row: int, zoom: int | str | None = None) -> None:
        """Show a crop in the single view at 'zoom' or the remembered one."""
        self._single_index = max(0, min(row, max(len(self._image_rows) - 1, 0)))
        if zoom is not None:
            self._single_zoom = zoom
        self._view_mode = "single"
        self._apply_zoom()

    @staticmethod
    def _full_frame_caption(row: dict[str, Any]) -> str:
        """Caption details of a crop in the full frame dialog: its tooltip without the crop file name.

        The dialog names the frame it shows instead.
        """
        crop_name = Path(row["data"].get("crop_path") or "").name
        return "   ·   ".join(part for part in row["tooltip"].split("\n") if part != crop_name)

    def show_full_frame(self) -> None:
        """Show the full frame of the current crop with its bounding boxes; afterwards stay on the crop shown last."""
        locator = self._frame_locator
        if locator is None or self.session is None or not self._image_rows:
            return
        self._stop_playback()
        # The dialog plays the frames at the crop playback's interval; a change there applies here too (and is saved)
        shown = open_full_frame(
            locator, self._image_rows, self._single_index, self._full_frame_caption, self,
            play_interval_ms=int(self.play_interval.currentData() or VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS),
            on_play_interval=lambda ms: self.play_interval.setCurrentIndex(max(self.play_interval.findData(ms), 0)),
        )
        if locator.custom_dir is not None:
            self.session.set_ui("frame_dir", str(locator.custom_dir))
        if shown is None or shown == self._single_index:
            return
        self._single_index = shown
        if self._view_mode == "single":
            self._show_single()
        elif self._grid_positions:
            self.grid_view.setCurrentIndex(self.grid_model.index(self._grid_positions[shown]))
            self.grid_view.scrollTo(self.grid_model.index(self._grid_positions[shown]))

    def _close_single(self) -> None:
        """Return to the grid at the crop shown last."""
        self._stop_playback()
        self._view_mode = "grid"
        self._apply_zoom()
        if self._grid_positions:
            crop = min(self._single_index, len(self._grid_positions) - 1)
            self.grid_view.setCurrentIndex(self.grid_model.index(self._grid_positions[crop]))
        self.grid_view.setFocus()

    def _show_single(self) -> None:
        """Show the current crop in the single-image view."""
        if not self._image_rows:
            self.single_view.set_image(None, "")
            return
        self._single_index = max(0, min(self._single_index, len(self._image_rows) - 1))
        row = self._image_rows[self._single_index]
        self.single_view.set_image(row["path"] or None,
                                   f"{self._single_index + 1} / {len(self._image_rows)}   ·   "
                                   + row["tooltip"].replace("\n", "   ·   "))
        self._show_image_info(row)

    def _single_navigate(self, delta: int) -> None:
        """Show the next or previous crop in the single-image view."""
        if not self._image_rows:
            return
        self._single_index = max(0, min(self._single_index + delta, len(self._image_rows) - 1))
        self._show_single()

    def _sync_single_readout(self, effective: int) -> None:
        """Show the effective single-image magnification on the slider and label."""
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(SINGLE_ZOOM_STEPS.index(effective) if effective in SINGLE_ZOOM_STEPS else 0)
        self.zoom_slider.blockSignals(False)
        text = "1:1" if effective == 1 else f"{effective}×"
        self.zoom_label.setText(f"Crop · fit {text}" if self._single_zoom == FIT else f"Crop · {text}")

    def _on_single_zoom_resolved(self, effective: int) -> None:
        """Update the readout after the single view resolved its magnification."""
        if self._single_mode:
            self._sync_single_readout(effective)

    def _on_grid_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        """Show the details of the crop that became current in the grid."""
        row = self.grid_model.row(current.row())
        if row is not None and not row.get("pad"):
            self._single_index = self._crop_at(current.row())
            self._show_image_info(row)

    def _show_image_info(self, row: dict[str, Any]) -> None:
        """Show the details of a crop (choices, confidence, size) below the views."""
        img = row["data"]
        n_dropped = sum(1 for r in self._image_rows if r.get("dropped"))
        parts = [f"crop {self._single_index + 1} / {len(self._image_rows)}"
                 + (f" (incl. {n_dropped} dropped)" if n_dropped else ""), _fmt_time(img.get("timestamp"))]
        if len(self._grid_tracks) > 1 and row.get("key") is not None:
            parts.insert(1, f"track {row['key'][2]}")
        slots = () if self._model_hidden(row.get("key")) else (("top1", "1st choice"), ("top2", "2nd choice"))
        for slot, label in slots:
            name = next((img[c] for c in img
                         if c.startswith(f"bioclip_{slot}_") and not c.endswith("_prob") and img[c]), None)
            if name:
                parts.append(f"{label}: {name} ({_fmt(img.get(f'bioclip_{slot}_prob'))})")
        if img.get("confidence") is not None:
            parts.append(f"detection confidence {_fmt(img.get('confidence'))}")
        if img.get("bbox_length_mm") is not None:
            parts.append(f"size ≈ {_fmt(img.get('bbox_length_mm'), 1)} × {_fmt(img.get('bbox_width_mm'), 1)} mm")
        text = "   ·   ".join(parts)
        if reason := self._drop_reason(img):
            text = (f"<span style='color:{_error_color()}'>Dropped by the crop filter ({html.escape(reason)})</span>"
                    f"   ·   {html.escape(text)}")
        self.image_info_label.setText(text)

    @Slot()
    def toggle_playback(self) -> None:
        """Start or pause the playback of the track's crops (shortcut)."""
        self.play_btn.toggle()

    def _on_play_toggled(self, checked: bool) -> None:
        """Start the playback in the single view, or stop it."""
        if checked:
            if len(self._image_rows) < 2:
                self.play_btn.setChecked(False)
                return
            if self.image_stack.currentWidget() is not self.single_view:
                self._open_single(self._single_index)
            if self._single_index >= len(self._image_rows) - 1:
                # On the last crop: play from the beginning
                self._single_index = 0
                self._show_single()
            self._play_timer.start(int(self.play_interval.currentData() or VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS))
            self.play_btn.setText("❚❚ Pause")
        else:
            self._play_timer.stop()
            self.play_btn.setText("▶ Play")

    def _stop_playback(self) -> None:
        """Stop the playback."""
        if self.play_btn.isChecked():
            self.play_btn.setChecked(False)

    def _play_step(self) -> None:
        """Show the next crop and stop at the end of the track."""
        if not self._image_rows or self.image_stack.currentWidget() is not self.single_view:
            self._stop_playback()
            return
        if self._single_index + 1 >= len(self._image_rows):
            # One pass only: rewind to the first crop and stop
            self._single_index = 0
            self._show_single()
            self._stop_playback()
            return
        self._single_index += 1
        self._show_single()

    def _on_play_interval_changed(self, _index: int) -> None:
        """Apply and remember a changed playback interval."""
        ms = int(self.play_interval.currentData() or VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS)
        _settings().setValue(_SETTINGS_KEY_PLAYBACK_MS, ms)
        if self._play_timer.isActive():
            self._play_timer.start(ms)

    def _on_compare_toggled(self, checked: bool) -> None:
        """Show or hide the comparison strip."""
        _settings().setValue(_SETTINGS_KEY_COMPARE, checked)
        self.compare_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.compare_view.setVisible(checked and not self.verdict_panel.blind_hidden)
        if checked and self._current is not None and self.run is not None:
            self._populate_comparison(self._current, self.run.track_row(self._current) or {})

    def _populate_comparison(self, key: TrackKey, row: dict[str, Any]) -> None:
        """Fill the comparison strip with one crop per similar track."""
        self._compare_keys = []
        if (
            self.run is None
            or self.session is None
            or not self.compare_toggle.isChecked()
            or self.verdict_panel.blind_hidden
        ):
            self.compare_model.set_images([])
            return
        run, session = self.run, self.session
        rank = run.model_rank
        col = f"bioclip_{rank}"
        queue = self._key_set
        items: list[dict[str, Any]] = []
        shown: set[TrackKey] = {key}

        def comparable(other_key: TrackKey) -> bool:
            """A track of the queue; blind: its prediction stays hidden until it is determined."""
            if other_key not in queue:
                return False
            if not session.blind:
                return True
            entry = session.verdict(other_key)
            return entry is not None and entry.validated

        def add_same_taxon(taxon: str | None) -> int:
            """Tracks of the queue predicted as 'taxon' with the highest probability."""
            if not taxon:
                return 0
            added = 0
            for other_key, prob in run.tracks_predicted_as(rank, taxon):
                if other_key in shown or not comparable(other_key):
                    continue
                path = run.best_crop(other_key, taxon)
                if path is None:
                    continue
                shown.add(other_key)
                items.append({
                    "path": str(path), "label": f"ID {other_key[2]}",
                    "tooltip": f"{taxon}\nTrack {other_key[2]} · {_device_name(other_key[0], run.device_numbers)} · "
                               f"recording session {other_key[1]}\n"
                               f"weighted probability {_fmt(prob)}",
                    "data": {},
                })
                self._compare_keys.append(other_key)
                added += 1
                if added >= _COMPARE_SAME_TAXON_MAX:
                    break
            return added

        # Show the individual's other tracks first, then link candidates
        strip_rows: list[tuple[TrackKey, str, str, str]] = []
        for member in self._link_group:
            if member.get("is_current"):
                continue
            span = f"{_fmt_time(member.get('start_time'))[11:]}–{_fmt_time(member.get('end_time'))[11:]}"
            strip_rows.append((member["key"], f"{LINK_GLYPH_NEXT} ID {member['track_id']}",
                               f"Same individual (track {member['track_id']}, {span})", "individual"))
        group_ids = {str(m["track_id"]) for m in self._link_group}
        for cand in self._link_candidates:
            if str(cand["track_id"]) in group_ids:
                continue
            when = "overlap" if cand["gap_s"] < 0 else "before"
            strip_rows.append((cand["key"], f"{LINK_GLYPH_NEXT}? ID {cand['track_id']}",
                               f"Earlier track ({abs(cand['gap_s']):.1f} s {when}) - same individual candidate",
                               "candidate"))
        counts = {"individual": 0, "candidate": 0}
        for other_key, label, headline, kind in strip_rows:
            if other_key in shown:
                continue
            images = run.images_for(other_key)
            path = run.best_crop(other_key)
            if path is None:
                continue
            shown.add(other_key)
            in_queue = other_key in queue
            items.append({
                "path": str(path), "label": label,
                "tooltip": f"{headline}\nTrack {other_key[2]} · {_device_name(other_key[0], run.device_numbers)} · "
                           f"recording session {other_key[1]} · "
                           f"{images.height} crops" + ("" if in_queue else "\n(not in your validation queue)"),
                "data": {},
            })
            self._compare_keys.append(other_key if in_queue else None)
            counts[kind] += 1

        # Show other tracks with this prediction
        taxon = row.get(col)
        available = sum(1 for other_key, _ in run.tracks_predicted_as(rank, taxon)
                        if other_key not in shown and comparable(other_key)) if taxon else 0
        n_same = add_same_taxon(taxon)
        self.compare_model.set_images(items)
        parts = []
        if counts["individual"]:
            parts.append(f"{counts['individual']} of this individual")
        if counts["candidate"]:
            parts.append(f"{counts['candidate']} link candidate{'' if counts['candidate'] == 1 else 's'}")
        if n_same:
            parts.append(f"{n_same} most confident of {available} tracks predicted as <i>{taxon}</i>"
                         if n_same < available else
                         f"all {n_same} other track{'' if n_same == 1 else 's'} predicted as <i>{taxon}</i>")
        text = " · ".join(parts) if parts else "no similar tracks in your queue"
        self.compare_label.setText(text)
        self.compare_label.setToolTip(text)

    def _on_compare_open(self, index: int) -> None:
        """Show the track of a double-clicked comparison crop (if in the queue)."""
        if 0 <= index < len(self._compare_keys):
            key = self._compare_keys[index]
            if key is not None:
                self._show_track(key)

    def _after_one_click(self) -> None:
        """Go to the next unvalidated track after a one-click verdict (auto-advance)."""
        if self.auto_advance_cb.isChecked():
            self._advance_timer.start()

    def _auto_advance(self) -> None:
        """Show the next unvalidated track, or after the batch of the one-click verdict once it is written."""
        if self._batch_running:
            self._advance_after_batch = True
        else:
            self.next_unvalidated()

    def _on_verdict_changed(self, verdict: Verdict) -> None:
        """Store an edited verdict or pending entry. Refresh links, strip and progress."""
        if self.session is None or self._current is None:
            return
        self._flush_time()
        linked_before = self.session.group_of(self._current)
        if verdict.validated:
            self.session.set_verdict(self._current, verdict)
        else:
            existing = self.session.verdict(self._current)
            if existing is not None and existing.validated:
                self.session.reset(self._current)  # verdict withdrawn, only notes/flags remain
            self.session.set_pending(self._current, verdict)
        self._show_prefill_note(self._current)
        relinked = self._relink_around(self._current)
        self._shown_relinked = relinked
        if notes := self._relink_notes(relinked):
            self._show_message(f"Relinked {notes}", 12000)
        self._refresh_individual(self._current, linked_before)
        self._link_candidates, self._link_group = self._link_context(self._current)
        self.verdict_panel.set_link_context(self._link_candidates, self._link_group,
                                            order_hint=self.sort_combo.currentData() not in TrackListModel.CHRONO_SORTS)
        self._after_link_context()
        if self.run is not None:
            self._populate_comparison(self._current, self.run.track_row(self._current) or {})
        self._sync_blind_visibility()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()

    def _on_notes_changed(self, notes: str) -> None:
        """Store the note of the shown track."""
        if self.session is None or self._current is None:
            return
        self.session.set_note(self._current, notes)
        self._save_timer.start()

    def _on_tag_added(self, text: str) -> None:
        """Add a tag to the session's tag list (set on tracks only by its chip or shortcut)."""
        if self.session is None or self.session.add_tag(text) is None:
            return
        self._show_tags()
        self._save_timer.start()

    def _on_tag_moved(self, tag: str, index: int) -> None:
        """Move a tag in the session's tag list (shortcut order)."""
        if self.session is None:
            return
        self.session.move_tag(tag, index)
        self._show_tags()
        self._save_timer.start()

    def _on_tag_removal(self, tag: str) -> None:
        """Delete a tag from the session's tag list and, after asking, from every track that carries it."""
        if self.session is None:
            return
        if n_tagged := len(self.session.tagged_keys(tag)):
            reply = QMessageBox.question(
                self, "Delete tag", f"'{tag}' is set on {n_tagged} track{'' if n_tagged == 1 else 's'}. "
                "Delete the tag and remove it from them?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
            if reply != QMessageBox.StandardButton.Yes:
                return
        for key in self.session.remove_tag(tag):
            self.track_model.refresh_key(key)
        self._show_tags()
        self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        self._show_message(f"Deleted tag '{tag}'"
                           + (f" from {n_tagged} track{'' if n_tagged == 1 else 's'}" if n_tagged else ""))

    def _show_tags(self) -> None:
        """Show the session's tag list in the verdict panel and remember it for the next new session."""
        if self.session is None:
            return
        self.verdict_panel.set_tags(self.session.tags)
        _settings().setValue(_SETTINGS_KEY_TAGS, ";".join(self.session.tags))

    def _open_morphospecies_dialog(self) -> None:
        """Show every morphospecies of the session with its tracks, to rename or delete it."""
        if self.session is None:
            return
        dialog = MorphospeciesDialog(self.session.morphospecies_overview, self)
        dialog.rename_requested.connect(lambda genus, name: self._on_morphospecies_rename(genus, name, dialog))
        dialog.delete_requested.connect(lambda genus, name: self._on_morphospecies_delete(genus, name, dialog))
        dialog.exec()

    def _on_morphospecies_rename(self, genus: str, name: str, parent: QWidget | None = None) -> None:
        """Rename a morphospecies on every track of the session, or merge it into another one of the genus.

        Args:
            genus: Genus of the morphospecies.
            name: Morphospecies name.
            parent: Widget the questions open over (default: the window).
        """
        if self.session is None:
            return
        owner = parent or self
        old_label = morphospecies_label(genus, name)
        dialog = QInputDialog(owner)
        dialog.setWindowTitle("Rename morphospecies")
        dialog.setLabelText(f"New name of '{old_label}' in this session (an existing name merges both):")
        dialog.setTextValue(name)
        if (edit := dialog.findChild(QLineEdit)) is not None:
            edit.setMaxLength(VALIDATION_MORPHOSPECIES_MAX_CHARS)
        if not dialog.exec() or not (new := normalize_morphospecies(dialog.textValue())) or new == name:
            return
        n_tracks = len(self.session.morphospecies_keys(genus, name))
        target = next((n for n in self.session.morphospecies(genus)
                       if n != name and n.casefold() == new.casefold()), None)
        if target is not None:
            reply = QMessageBox.question(
                owner, "Merge morphospecies",
                f"'{morphospecies_label(genus, target)}' exists already. Merge '{old_label}' into it? "
                f"{n_tracks} track{'' if n_tracks == 1 else 's'} of this session will be changed.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
            if reply != QMessageBox.StandardButton.Yes:
                return
        keys = self.session.rename_morphospecies(genus, name, new)
        for key in keys:
            self.track_model.refresh_key(key)
        self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        new_label = morphospecies_label(genus, target or new)
        self._show_message(f"{'Merged' if target else 'Renamed'} '{old_label}' {'into' if target else 'to'} "
                           f"'{new_label}' on {len(keys)} track{'' if len(keys) == 1 else 's'}")

    def _on_morphospecies_delete(self, genus: str, name: str, parent: QWidget | None = None) -> None:
        """Delete a morphospecies from the session's list and from every track that carries it (asks first if any).

        Args:
            genus: Genus of the morphospecies.
            name: Morphospecies name.
            parent: Widget the question opens over (default: the window).
        """
        if self.session is None:
            return
        label = morphospecies_label(genus, name)
        if n_tracks := len(self.session.morphospecies_keys(genus, name)):
            if n_tracks == 1:
                question = (f"'{label}' is set on 1 track of this session. Delete it from the list and remove it "
                            "from this track? It keeps its genus, species stays 'indet.'.")
            else:
                question = (f"'{label}' is set on {n_tracks} tracks of this session. Delete it from the list and "
                            "remove it from them? They keep their genus, species stays 'indet.'.")
            reply = QMessageBox.question(
                parent or self, "Delete morphospecies", question,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
            if reply != QMessageBox.StandardButton.Yes:
                return
        keys = self.session.delete_morphospecies(genus, name)
        for key in keys:
            self.track_model.refresh_key(key)
        self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        self._show_message(f"Deleted '{label}'" + (f" from {len(keys)} track{'' if len(keys) == 1 else 's'}"
                                                   if keys else " from the list"))

    def _on_custom_taxon(self, rank: str, lineage: Lineage) -> None:
        """Remember a free-text lineage in the session."""
        if self.session is not None:
            self.session.add_custom_taxon(rank, lineage)

    def _on_link_jump(self, track_id: str) -> None:
        """Show a track of the individual (link in the individual line)."""
        if self._current is None:
            return
        key: TrackKey = (self._current[0], self._current[1], track_id)
        if key in self._key_set:
            self._show_track(key)

    def _reset_current(self) -> None:
        """Discard the verdict of the shown track, or of all selected tracks.

        With a selection, the validated tracks are listed in a confirmation first.
        """
        if self.session is None or self._current is None:
            return
        keys = self._selected_keys()
        targets = keys if len(keys) > 1 and self._current in keys else [self._current]
        if len(targets) > 1:
            validated = [(key, [self._determined_as(key)]) for key in targets
                         if (entry := self.session.verdict(key)) is not None and entry.validated]
            if validated:
                targets = self._confirm_overwrites(targets, validated, "Reset", "selected track",
                                                   "Discard the validation of {it} as well?",
                                                   ("Reset all {n}", "Reset"))
                if not targets:
                    return
            elif not self._confirm_batch(len(targets), "'Reset'"):
                return
        changed = 0
        relinked: dict[TrackKey, list[str]] = {}
        for key in targets:
            if self.session.verdict(key) is None and len(self.session.group_of(key)) < 2:
                continue  # nothing recorded (a track without an entry can still be linked by a later one)
            # Reset discards the link too: the tracks before and after it stay one individual
            for later, before in self._relink(key, "reset").items():
                relinked.setdefault(later, before)
            changed += 1
        self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        notes = self._relink_notes(relinked)
        if not changed and targets != [self._current]:
            self._show_message("Nothing to reset")
        elif len(targets) > 1 or targets != [self._current] or notes:
            self._show_message((f"Reset {changed} track{'s' if changed != 1 else ''}" if len(targets) > 1
                                else f"Reset ID {targets[0][2]}")
                               + (f" · relinked {notes}" if notes else ""),
                               12000 if notes else _MESSAGE_DURATION_MS_DEFAULT)

    def _refresh_shown_track(self) -> None:
        """Reload the form, links and comparison strip of the shown track after a change to the selection.

        Unlike _show_track(), crops, view and playback stay as they are.
        """
        if self.run is None or self.session is None or self._current is None:
            return
        key = self._current
        self._link_candidates, self._link_group = self._link_context(key)
        self.verdict_panel.set_link_context(self._link_candidates, self._link_group,
                                            order_hint=self.sort_combo.currentData() not in TrackListModel.CHRONO_SORTS)
        self._after_link_context()
        self.verdict_panel.load(self.session.model_lineage(key), self.session.verdict(key), self.session.model_rank,
                                self.session.recent_lineages())
        self._show_prefill_note(key)
        self._sync_blind_visibility()
        self._populate_comparison(key, self.run.track_row(key) or {})

    def _refresh_individual(self, key: TrackKey, before: list[TrackKey]) -> None:
        """Repaint the rows of a track and its individual."""
        for other in dict.fromkeys([key, *before, *self.session.group_of(key)] if self.session else [key]):
            self.track_model.refresh_key(other)
        self._update_link_highlight()  # links and false positives change the candidates

    def _update_link_highlight(self) -> None:
        """Pass the shown track's individual and link candidates (not linked to it, no false positive) to the list."""
        key = self._current
        if self.session is None or key is None or self._link_excluded(key):
            self.track_model.set_link_highlight({})
            return
        group = set(self.session.group_of(key))
        highlight = {member: ("linked", "") for member in group} if len(group) > 1 else {}
        for other, gap in self._link_partners.get(key, {}).items():
            if other in group or self._link_excluded(other):
                continue
            when = f"{gap:g} s gap" if gap >= 0 else f"{-gap:g} s overlap"
            highlight[other] = ("candidate", (f"Link candidate of the shown track ID {key[2]} ({when}) - "
                                              "select both to link them"))
        self.track_model.set_link_highlight(highlight)

    def _batch_targets(self) -> list[TrackKey]:
        """Return the selected tracks other than the current one."""
        keys = self._selected_keys()
        if len(keys) < 2 or self._current not in keys:
            return []
        return [k for k in keys if k != self._current]

    def _confirm_batch(self, n: int, what: str, others: bool = False, remove: bool = False) -> bool:
        """Return whether 'what' may be applied to (or removed from) 'n' tracks (asks for large batches).

        Args:
            n: Tracks to change.
            what: What is applied, e.g. "'Not an arthropod'" or "the tag 'pollen'".
            others: The shown track already has it, 'n' counts the other selected tracks.
            remove: 'what' is switched off or withdrawn, not applied.
        """
        if n + others <= _BATCH_CONFIRM_THRESHOLD:
            return True
        if remove:
            question = (f"Also remove {what} from the other {n} selected tracks?" if others
                        else f"Remove {what} from all {n} selected tracks?")
        else:
            question = (f"Also apply {what} to the other {n} selected tracks?" if others
                        else f"Apply {what} to all {n} selected tracks?")
        reply = QMessageBox.question(self, "Batch action", question,
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return reply == QMessageBox.StandardButton.Yes

    def _batch_action_text(self, action: str, payload: Any) -> tuple[str, bool]:
        """Return how a one-click batch action is named in its confirmation and whether it removes something.

        Args:
            action: Action of the verdict form (see VerdictPanel.batch_verdict()).
            payload: Its payload: the rank, the lineage, or a dict with 'checked' and the details.

        Returns:
            '(what, remove)', e.g. ("'Not an arthropod'", False) or ("the tag 'pollen'", True).
        """
        if action == "agree_down_to":
            model_rank = self.session.model_rank if self.session is not None else None
            return ("'Agree'" if payload == model_rank else f"'Agree down to {payload}'"), False
        if action == "apply_lineage":
            deepest = payload.get(MORPHOSPECIES_KEY) or next(
                (payload[r] for r in reversed(VALIDATION_RANKS) if payload.get(r) and payload[r] != INDET_LABEL), None)
            return (f"the taxon '{deepest}'" if deepest else "the taxon"), False
        if action == "tag":
            what = f"the tag '{payload['tag']}'"
        elif action == "low_quality":
            reason = _IMAGE_QUALITY_REASON_LABELS.get(payload["reason"], payload["reason"])
            what = f"'Low image quality ({reason})'" if payload["checked"] and reason else "'Low image quality'"
        elif action == "multiple_individuals":
            kind = MULTIPLE_INDIVIDUALS_LABELS.get(payload["kind"]) if payload["checked"] else None
            what = f"'Multiple individuals ({kind})'" if kind else "'Multiple individuals'"
        else:
            what = {"false_positive": "'Not an arthropod'", "indet": "'Not determinable'"}.get(action, f"'{action}'")
        return what, not payload["checked"]

    def _on_batch_action(self, action: str, payload: Any) -> None:
        """Apply a one-click action to the other selected tracks, then auto-advance if it was due meanwhile.

        A cancelled batch keeps the shown track (no auto-advance), which the action has changed already.
        """
        shown_relinked = self._shown_relinked
        self._batch_running = True
        applied = advance = False
        try:
            applied = self._apply_batch_action(action, payload)
        finally:
            self._batch_running = False
            advance, self._advance_after_batch = self._advance_after_batch, False
        if not applied:
            self._advance_timer.stop()
            notes = self._relink_notes(shown_relinked)
            self._show_message("Batch cancelled · only the shown track was changed"
                               + (f" · relinked {notes}" if notes else ""),
                               12000 if notes else _MESSAGE_DURATION_MS_DEFAULT)
        elif advance:
            self.next_unvalidated()

    def _apply_batch_action(self, action: str, payload: Any) -> bool:
        """Apply a one-click action of the verdict form to the other selected tracks.

        Validated tracks whose determination it would change are listed in a confirmation first.

        Returns:
            False if the confirmation was cancelled.
        """
        relinked, self._shown_relinked = self._shown_relinked, {}  # the shown track was changed just before
        targets = self._batch_targets()
        shown_key = self._current
        if not targets or self.session is None or shown_key is None:
            return True
        if action == "same_individual":
            self._batch_link([*targets, shown_key], bool(payload["checked"]))
            return True
        what, remove = self._batch_action_text(action, payload)
        overwritten = (self._overwritten(targets, action, payload)
                       if action in _DETERMINING_BATCH_ACTIONS and not remove else [])
        if overwritten:
            targets = self._confirm_overwrites(targets, overwritten, "Batch action", "selected track",
                                               f"Apply {what} to {{it}} as well?", ("Apply to all {n}", "Apply"))
            if not targets:
                return False
        elif not self._confirm_batch(len(targets), what, others=True, remove=remove):
            return False
        changed = 1  # the shown track
        for key in targets:
            existing = self.session.verdict(key)
            verdict = self.verdict_panel.batch_verdict(action, payload, self.session.model_lineage(key), existing)
            if verdict is None:
                continue
            changed += 1
            linked_before = self.session.group_of(key)  # a false positive leaves its individual
            if verdict.validated:
                self.session.set_verdict(key, verdict)
            else:
                if existing is not None and existing.validated:
                    self.session.reset(key)
                self.session.set_pending(key, verdict)
            for later, before in self._relink_around(key).items():
                relinked.setdefault(later, before)
            self._refresh_individual(key, linked_before)
        if relinked:
            self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        notes = self._relink_notes(relinked)
        self._show_message(f"{'Removed from' if remove else 'Applied to'} {changed} track{'s' if changed != 1 else ''}"
                           + (f" · relinked {notes}" if notes else ""),
                           12000 if notes else _MESSAGE_DURATION_MS_DEFAULT)
        return True

    def _toggle_link(self) -> None:
        """L on the shown track alone: remove it from its individual, else link the nearest earlier track."""
        if self.session is None or self._current is None or self._link_excluded(self._current):
            return
        session, key = self.session, self._current
        self._flush_time()
        if len(session.group_of(key)) > 1:
            notes = self._relink_notes(self._leave_individual(key))
            message = f"ID {key[2]} removed from its individual" + (f" · relinked {notes}" if notes else "")
        elif self._link_candidates:
            earlier = self._link_candidates[0]["key"]
            self._set_links(key, with_link(self._stored_links(key), earlier[2], True))
            message = f"ID {key[2]} linked to ID {earlier[2]}"
        else:
            return
        self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        self._show_message(message, 12000 if "relinked" in message else _MESSAGE_DURATION_MS_DEFAULT)

    def _stored_links(self, key: TrackKey) -> str | None:
        """Return the stored 'same_individual_as' value of a track."""
        entry = self.session.verdict(key) if self.session is not None else None
        return entry.same_individual_as if entry is not None else None

    def _set_links(self, key: TrackKey, value: str | None) -> None:
        """Store the links of a track (a pending entry without a verdict) and repaint its individual."""
        if self.session is None:
            return
        session = self.session
        existing = session.verdict(key)
        linked_before = session.group_of(key)
        base = existing.copy() if existing is not None else Verdict(validated=False)
        base.same_individual_as = value
        if base.validated:
            session.set_verdict(key, base)
        else:
            session.set_pending(key, base)
        self._refresh_individual(key, linked_before)

    def _batch_link(self, keys: list[TrackKey], link: bool) -> None:
        """Link the selected tracks as one individual per device/session, or remove them from their individuals."""
        if self.session is None or self.run is None:
            return
        pairs = self._confirm_batch_link(keys) if link else []
        if pairs is None or (not link and not self._confirm_batch(len(keys), "'Same individual'", remove=True)):
            self._sync_batch()  # the button shows the selection's state again
            return
        session = self.session
        if link:
            changed: set[TrackKey] = set()
            for later, earlier in pairs:
                if earlier not in session.group_of(later):  # already joined by an earlier pair of the batch
                    self._set_links(later, with_link(self._stored_links(later), earlier[2], True))
                    changed.update((later, earlier))
            message = f"Linked {len(changed)} tracks"
        else:
            members = [key for key in keys if not self._link_excluded(key) and len(session.group_of(key)) > 1]
            relinked: dict[TrackKey, list[str]] = {}
            for key in members:
                for later, before in self._leave_individual(key).items():
                    relinked.setdefault(later, before)
            notes = self._relink_notes({k: v for k, v in relinked.items() if k not in members})
            message = (f"Removed {len(members)} tracks from their individuals"
                       + (f" · relinked {notes}" if notes else ""))
        self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        self._show_message(message, 12000 if "relinked" in message else _MESSAGE_DURATION_MS_DEFAULT)

    def _confirm_batch_link(self, keys: list[TrackKey]) -> list[tuple[TrackKey, TrackKey]] | None:
        """Return the '(later, earlier)' links of a batch to set (see _batch_link_pairs()), None if cancelled.

        Links outside the window of the link candidates (see ValidationRun.is_link_candidate()) are only set after
        asking: the dialog names them and offers to link all tracks or only those within the window. Without such
        links, large batches are confirmed as for the other batch actions.
        """
        if self.run is None:
            return None
        run = self.run
        pairs = self._batch_link_pairs(keys)
        outside = [(later, earlier) for later, earlier in pairs if not run.is_link_candidate(earlier, later)]
        if not outside:
            return pairs if self._confirm_batch(len(keys), "'Same individual'") else None
        lines = []
        for later, earlier in outside[:_BATCH_CONFIRM_LISTED]:
            gap = run.link_gap(earlier, later)
            lines.append(f"ID {later[2]} → ID {earlier[2]}" + (f" ({_fmt_gap(gap)})" if gap is not None else ""))
        if len(outside) > _BATCH_CONFIRM_LISTED:
            lines.append(f"... and {len(outside) - _BATCH_CONFIRM_LISTED} more")
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle("Same individual")
        if len(outside) < len(pairs):
            count = f"{len(outside)} of {len(pairs)} links are"
        else:
            count = "The link is" if len(pairs) == 1 else f"All {len(pairs)} links are"
        msg.setText(
            f"{count} outside the window of link candidates (more than "
            f"{VALIDATION_SAME_INDIVIDUAL_WINDOW_S:g} s apart or overlapping by more than "
            f"{VALIDATION_SAME_INDIVIDUAL_OVERLAP_S:g} s):\n\n" + "\n".join(lines)
            + "\n\nLink tracks this far apart only if they clearly show the same individual."
        )
        all_btn = msg.addButton("Link all", QMessageBox.ButtonRole.AcceptRole)
        within_btn = (msg.addButton("Only within the window", QMessageBox.ButtonRole.ActionRole)
                      if len(outside) < len(pairs) else None)
        msg.addButton(QMessageBox.StandardButton.Cancel)
        msg.exec()
        clicked = msg.clickedButton()
        if clicked is all_btn:
            return pairs
        if within_btn is not None and clicked is within_btn:
            return [pair for pair in pairs if pair not in outside]
        return None

    def _batch_link_pairs(self, keys: list[TrackKey]) -> list[tuple[TrackKey, TrackKey]]:
        """Return the '(later, earlier)' links of a batch: consecutive selected tracks of a device/session in time
        order, whatever their gap (see _confirm_batch_link()), unless both already belong to one individual.

        False positives are left out, so the chain bridges them.
        """
        if self.run is None or self.session is None:
            return []
        run, session = self.run, self.session
        groups: dict[tuple[str, str], list[TrackKey]] = {}
        for key in keys:
            if not self._link_excluded(key):
                groups.setdefault((key[0], key[1]), []).append(key)
        pairs = []
        for members in groups.values():
            ordered = sort_tracks_chronologically(members, run.track_start_times)
            pairs += [(later, earlier) for earlier, later in pairwise(ordered)
                      if earlier not in session.group_of(later)]
        return pairs

    def _batch_link_state(self) -> tuple[bool, str] | None:
        """Return '(checked, kind)' of the 'Same individual' button for the selection (see set_batch_link()), None
        without one.

        It links while two consecutive selected tracks are not one individual yet; once they all are, it is checked
        and removes the selected tracks from their individuals.
        """
        if self.session is None or not self._batch_targets():
            return None
        keys = self._selected_keys()
        if self._batch_link_pairs(keys):
            return False, "link"
        if any(not self._link_excluded(key) and len(self.session.group_of(key)) > 1 for key in keys):
            return True, "unlink"
        return False, "none"

    def _link_excluded(self, key: TrackKey) -> bool:
        """Return whether a track cannot be linked (a false positive)."""
        entry = self.session.verdict(key) if self.session is not None else None
        return entry is not None and entry.false_positive

    def _relink_around(self, key: TrackKey) -> dict[TrackKey, list[str]]:
        """Move the links to a false positive onto its earlier tracks (see ValidationSession.relink_around()).

        Returns:
            The earlier track IDs each changed track linked to before, for _relink_notes().
        """
        return self._relink(key, "around")

    def _leave_individual(self, key: TrackKey) -> dict[TrackKey, list[str]]:
        """Take a track out of its individual (see ValidationSession.leave_individual()).

        Returns:
            As _relink_around().
        """
        return self._relink(key, "leave")

    def _relink(self, key: TrackKey, how: str) -> dict[TrackKey, list[str]]:
        """Relink the tracks linking to 'key' around it and repaint the rows (see _relink_around()).

        Args:
            key: The track.
            how: 'around' (a false positive), 'leave' (leave the individual) or 'reset' (reset the track).
        """
        if self.session is None:
            return {}
        session = self.session
        before = {(key[0], key[1], tid): session.predecessors_of((key[0], key[1], tid))
                  for tid in session.successors_of(key)}
        linked_before = session.group_of(key)
        relinked = {"around": session.relink_around, "leave": session.leave_individual,
                    "reset": lambda k: session.reset(k, leave_individual=True)}[how](key)
        for later, _earlier in relinked:
            self._refresh_individual(later, linked_before)
        if how != "around":
            self._refresh_individual(key, linked_before)
        return {later: before[later] for later, _earlier in relinked}

    def _relink_notes(self, relinked: dict[TrackKey, list[str]]) -> str:
        """Return the notes 'ID 12 → ID 10' (or 'ID 12 unlinked from ID 11') of the relinked tracks.

        A note compares a track's links before the action with its links now, so a batch that relinks a track twice
        reports only the result. Tracks that are false positives now or kept their links are left out.
        """
        if self.session is None:
            return ""
        notes = []
        for later, before in relinked.items():
            entry = self.session.verdict(later)
            if entry is not None and entry.false_positive:
                continue
            now = parse_links(entry.same_individual_as) if entry is not None else []
            if now == before:
                continue
            notes.append(f"ID {later[2]} → " + ", ".join(f"ID {tid}" for tid in now) if now
                         else f"ID {later[2]} unlinked from " + ", ".join(f"ID {tid}" for tid in before))
        return ", ".join(notes)

    def _apply_determination_to_selection(self) -> None:
        """Copy the shown track's determination to the other selected tracks.

        Validated tracks determined differently are listed in a confirmation first.
        """
        targets = self._batch_targets()
        shown_key = self._current
        if not targets or self.session is None or shown_key is None:
            return
        current = self.verdict_panel.current_verdict()
        if current.false_positive:
            return
        if not current.validated and not current.determinate_ranks():
            QMessageBox.information(self, "Copy determination",
                                    "Determine the shown track first, then copy it to the selection.")
            return
        overwritten = self._overwritten(targets, "apply_determination", current)
        if overwritten:
            shown = self._track_name(shown_key, len({key[:2] for key in [*targets, shown_key]}) > 1)
            targets = self._confirm_overwrites(targets, overwritten, "Copy determination", "selected track",
                                               f"Copy the determination of the shown track {shown} to {{it}} as well?",
                                               ("Copy to all {n}", "Copy"))
            if not targets:
                return
        elif not self._confirm_batch(len(targets), "'Copy determination'"):
            return
        confirmed = not current.validated
        changed, relinked = self._copy_determination(targets)
        if relinked:
            self._refresh_shown_track()
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        notes = self._relink_notes(relinked)
        self._show_message(f"Determination copied to {changed} tracks"
                           + (" (shown track confirmed)" if confirmed else "")
                           + (f" · relinked {notes}" if notes else ""),
                           12000 if notes else _MESSAGE_DURATION_MS_DEFAULT)

    def _apply_determination_to_linked(self) -> None:
        """Copy the shown track's determination to the other tracks of its individual in the queue.

        Tracks determined differently and tracks with different taxa in track are listed in a confirmation first.
        Tracks outside the queue never get a verdict.
        """
        if self.session is None or self._current is None:
            return
        current = self.verdict_panel.current_verdict()
        if current.false_positive:
            return  # cannot be linked
        if not current.validated and not current.determinate_ranks():
            QMessageBox.information(self, "Copy determination",
                                    "Determine the shown track first, then copy it to the linked tracks.")
            return
        members = [m["key"] for m in self._link_group if not m.get("is_current") and m.get("in_queue")]
        targets: list[TrackKey] = []
        conflicts: list[tuple[TrackKey, list[str]]] = []
        unchanged = 0
        for key in members:
            existing = self.session.verdict(key)
            new = self.verdict_panel.batch_verdict("apply_determination", current, self.session.model_lineage(key),
                                                   existing)
            if new is None:
                continue
            reasons = []
            if existing is not None and existing.validated:
                if same_determination(existing, new):
                    unchanged += 1
                    continue
                reasons.append(self._determined_as(key))
            if (existing is not None and not existing.false_positive
                    and existing.multiple_individuals == DIFFERENT_TAXA_IN_TRACK):
                reasons.append(MULTIPLE_INDIVIDUALS_LABELS[DIFFERENT_TAXA_IN_TRACK].lower())
            targets.append(key)
            if reasons:
                conflicts.append((key, reasons))
        if not targets:
            self._show_message("The linked tracks already have this determination" if unchanged
                               else "No linked track of your queue to copy it to")
            return
        if conflicts:
            targets = self._confirm_overwrites(
                targets, conflicts, "Copy determination", "linked track",
                f"Copy the determination of the shown track ID {self._current[2]} to {{it}} as well?",
                ("Copy to all {n}", "Copy"))
            if not targets:
                return
        confirmed = not current.validated
        changed, relinked = self._copy_determination(targets)
        self._refresh_shown_track()  # the individual line and the Recent chips show the members' determinations
        self._sync_batch()
        self._update_progress()
        self._save_timer.start()
        notes = self._relink_notes(relinked)
        self._show_message(f"Determination copied to {changed} linked track{'s' if changed != 1 else ''}"
                           + (" (shown track confirmed)" if confirmed else "")
                           + (f" · {unchanged} already had it" if unchanged else "")
                           + (f" · relinked {notes}" if notes else ""),
                           12000 if notes else _MESSAGE_DURATION_MS_DEFAULT)

    def _overwritten(self, keys: list[TrackKey], action: str, payload: Any) -> list[tuple[TrackKey, list[str]]]:
        """Return the validated tracks among 'keys' whose determination a batch action would change.

        Only compares: the verdicts are written by the caller's loop, which builds each one from the track's entry
        at that moment (a false positive relinks the other tracks while the loop runs).

        Args:
            keys: Tracks the action would write to.
            action: Action of the verdict form (see VerdictPanel.batch_verdict()).
            payload: Its payload.

        Returns:
            '(track, [how it is determined now])' per track whose taxon, sex, qualifiers or false positive change.
        """
        if self.session is None:
            return []
        overwritten = []
        for key in keys:
            existing = self.session.verdict(key)
            if existing is None or not existing.validated:
                continue
            new = self.verdict_panel.batch_verdict(action, payload, self.session.model_lineage(key), existing)
            if new is not None and not same_determination(existing, new):
                overwritten.append((key, [self._determined_as(key)]))
        return overwritten

    def _determined_as(self, key: TrackKey) -> str:
        """Return how a validated track is determined, as its list row shows it ('determined as ...')."""
        status = self._status_of(key)
        return (f"determined as {status.determination}" if status.determination
                else VERDICT_LABELS.get(status.verdict or "", "-").lower())

    def _track_name(self, key: TrackKey, with_session: bool) -> str:
        """Return 'ID n', or 'D1 · S3 · ID n' as in the track list if tracks of several sessions are named."""
        if not with_session or self.run is None:
            return f"ID {key[2]}"
        number = self.run.device_numbers.get(key[0])
        return f"{f'D{number}' if number else key[0]} · S{key[1]} · ID {key[2]}"

    def _confirm_overwrites(self, targets: list[TrackKey], conflicts: list[tuple[TrackKey, list[str]]], title: str,
                            noun: str, question: str, buttons: tuple[str, str]) -> list[TrackKey]:
        """Ask before a batch action overwrites or discards what is listed in 'conflicts' (track, reasons).

        Args:
            targets: All tracks the action would write to.
            conflicts: The tracks to check first, each with its reasons (e.g. a different determination).
            title: Window title.
            noun: What the tracks are, e.g. 'linked track'.
            question: The question after the list, with '{it}' for 'it' or 'them'.
            buttons: Label of the button that writes to all targets, with '{n}' for their number, and its label
                for a single target, e.g. ('Copy to all {n}', 'Copy').

        Returns:
            The tracks to write: all 'targets', only those without a conflict, or none (cancelled).
        """
        with_session = len({key[:2] for key in [*targets, self._current] if key is not None}) > 1
        lines = [f"{self._track_name(key, with_session)}: {', '.join(reasons)}"
                 for key, reasons in conflicts[:_BATCH_CONFIRM_LISTED]]
        if len(conflicts) > _BATCH_CONFIRM_LISTED:
            lines.append(f"... and {len(conflicts) - _BATCH_CONFIRM_LISTED} more")
        conflicting = {key for key, _reasons in conflicts}
        others = [key for key in targets if key not in conflicting]
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle(title)
        msg.setText(f"Check {f'this {noun}' if len(conflicts) == 1 else f'these {noun}s'} first:\n\n"
                    + "\n".join(lines)
                    + "\n\n" + question.format(it="it" if len(conflicts) == 1 else "them"))
        all_btn = msg.addButton(buttons[0].format(n=len(targets)) if len(targets) > 1 else buttons[1],
                                QMessageBox.ButtonRole.AcceptRole)
        others_btn = (msg.addButton(f"Only the other {len(others)}", QMessageBox.ButtonRole.ActionRole)
                      if others else None)
        msg.addButton(QMessageBox.StandardButton.Cancel)
        msg.exec()
        clicked = msg.clickedButton()
        if clicked is all_btn:
            return targets
        if others_btn is not None and clicked is others_btn:
            return others
        return []

    def _copy_determination(self, targets: list[TrackKey]) -> tuple[int, dict[TrackKey, list[str]]]:
        """Confirm the shown track if it is still to do and write its determination to 'targets'.

        The targets keep their own flags, tags, notes and links (see VerdictPanel.batch_verdict()).

        Returns:
            '(changed tracks, relinked)', see _relink_around() for 'relinked'.
        """
        session = self.session
        if session is None:
            return 0, {}
        current = self.verdict_panel.current_verdict()
        self._shown_relinked = {}
        if not current.validated:
            current = self.verdict_panel.confirm_current()
        relinked, self._shown_relinked = self._shown_relinked, {}
        changed = 0
        for key in targets:
            verdict = self.verdict_panel.batch_verdict("apply_determination", current, session.model_lineage(key),
                                                       session.verdict(key))
            if verdict is None:
                continue
            changed += 1
            linked_before = session.group_of(key)  # a copied false positive leaves its individual
            session.set_verdict(key, verdict)
            for later, before in self._relink_around(key).items():
                relinked.setdefault(later, before)
            self._refresh_individual(key, linked_before)
        return changed, relinked

    def _step(self, delta: int) -> None:
        """Show the next or previous track of the list."""
        keys = self._visible_keys() or self._keys
        if not keys:
            return
        if self._current in keys:
            pos = keys.index(self._current) + delta
        else:
            pos = 0
        pos = max(0, min(pos, len(keys) - 1))
        self._show_track(keys[pos])

    @Slot()
    def next_unvalidated(self) -> None:
        """Show the next track without a verdict, from the shown one on."""
        if self.session is None:
            return
        keys = self._visible_keys() or self._keys
        if not keys:
            return
        start = keys.index(self._current) + 1 if self._current in keys else 0
        order = keys[start:] + keys[:start]
        for key in order:
            verdict = self.session.verdict(key)
            if verdict is None or not verdict.validated:
                self._show_track(key)
                return
        self._show_message("All tracks validated ✓", 0)

    def _on_return_key(self) -> None:
        """Commit a changed entry on Enter, else go to the next track."""
        focus = QApplication.focusWidget()
        # An editable combo box holds the focus for its line edit
        combo = focus if isinstance(focus, TaxonCombo) else focus.parent() if isinstance(focus, QLineEdit) else None
        if isinstance(combo, TaxonCombo):
            if not combo.commit_current():
                self.next_unvalidated()
            return
        if isinstance(focus, QLineEdit) and focus is not self.verdict_panel.notes_edit:
            focus.editingFinished.emit()
            return
        self.next_unvalidated()

    def shutdown(self) -> None:
        """Stop playback and thumbnails, save and close the session log (window closes)."""
        self._stop_playback()
        self._save_timer.stop()
        self.save_now()
        self._cache.cancel_pending()
        self._close_session_log()

    def _close_session_log(self) -> None:
        """Log the end of the sitting and detach the session's log file."""
        if self._session_log is None:
            return
        if self.session is not None:
            validated, total = self.session.progress()
            logger.info("Validation session %s closed: %d/%d tracks validated", self.session.validation_session_id,
                        validated, total)
        close_log_file(self._session_log)
        self._session_log = None


class MorphospeciesDialog(QDialog):
    """Every morphospecies of a session by genus and name with its tracks, renamed or deleted per row.

    Signals:
        rename_requested(str, str): '(genus, name)' to rename (the window asks for the new name).
        delete_requested(str, str): '(genus, name)' to delete (the window asks if tracks carry it).
    """
    rename_requested = Signal(str, str)
    delete_requested = Signal(str, str)

    def __init__(self, entries: Callable[[], list[tuple[str, str, int]]], parent: QWidget | None = None) -> None:
        """Initialize the dialog showing the morphospecies of this session.

        Args:
            entries: Returns the session's morphospecies as '(genus, name, tracks)', sorted by genus then name.
            parent: Parent widget.
        """
        super().__init__(parent)
        self._entries = entries
        self.setWindowTitle("Morphospecies of this session")
        self.resize(560, 420)
        layout = QVBoxLayout(self)
        self.empty_label = QLabel("No morphospecies in this session yet.")
        layout.addWidget(self.empty_label)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Genus", "Morphospecies", "Tracks", "", ""])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # no highlighted current cell in a table without selection
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the table from the session's current list."""
        entries = self._entries()
        self.empty_label.setVisible(not entries)
        self.table.setVisible(bool(entries))
        self.table.setRowCount(len(entries))
        for row, (genus, name, n_tracks) in enumerate(entries):
            label = morphospecies_label(genus, name)
            genus_item = QTableWidgetItem(genus)
            tracks_item = QTableWidgetItem(str(n_tracks))
            tracks_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            for col, item in enumerate((genus_item, QTableWidgetItem(name), tracks_item)):
                self.table.setItem(row, col, item)
            rename_tip = f"Rename '{label}' on every track of this session (an existing name of the genus merges both)"
            delete_tip = f"Delete '{label}' from the list and from every track of this session"
            for col, (text, tooltip, signal) in enumerate((("\u2710", rename_tip, self.rename_requested),
                                                           ("\u2715", delete_tip, self.delete_requested)), start=3):
                btn = QToolButton()
                btn.setText(text)
                btn.setToolTip(tooltip)
                btn.clicked.connect(lambda _=False, g=genus, n=name, s=signal: self._request(s, g, n))
                self.table.setCellWidget(row, col, btn)

    def _request(self, signal: SignalInstance, genus: str, name: str) -> None:
        """Pass a rename or delete on, then show the changed list (rebuilt after the click, not during it)."""
        signal.emit(genus, name)
        QTimer.singleShot(0, self.refresh)


class StatsDialog(QDialog):
    """Dialog with the session's verdicts, model agreement and accuracy as tables and charts, with CSV export."""

    def __init__(self, session: ValidationSession, parent: QWidget | None = None) -> None:
        """Initialize the statistics window.

        Args:
            session: Session to evaluate.
            parent: Parent widget.
        """
        super().__init__(parent)
        self.session = session
        # The statistics use the sample; the contradictions of linked tracks (a data check) every track
        self.session_frame = session.to_frame()
        self.frame = sampled_tracks(self.session_frame)  # without the tracks added with their individual
        self.model_rank = session.model_rank
        self.tables: dict[str, QTableWidget] = {}
        self._tab_tables: dict[QWidget, list[str]] = {}
        self._column_widths: dict[str, list[int]] = {}
        self._caveat_text = ""
        self.stratified = is_stratified(self.frame)
        self.other_sessions = [info for info in ValidationSession.list_sessions(session.run_root)
                               if Path(info["csv_path"]) != session.csv_path]
        others = []
        for info in self.other_sessions:
            try:
                other = ValidationSession.load(Path(info["csv_path"]))
            except (OSError, ValueError):
                continue
            others.append((other.validator, other.stem, sampled_tracks(other.to_frame())))
        self.session_comparison = compare_sessions(self.frame, session.validator, others, self.model_rank,
                                                   stem=session.stem)
        sampling = session.meta["sampling"]
        self.prob_edges = list(sampling.get("prob_edges") or VALIDATION_PROB_BIN_EDGES_DEFAULT)
        self.setWindowTitle(f"Validation statistics - {session.validator} ({session.validation_session_id})")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1000, 700)
        self._create_ui()
        self._refresh()

    def _create_ui(self) -> None:
        """Build the header controls, the tabs and the buttons."""
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.header_label = QLabel("")
        self.header_label.setWordWrap(True)
        header.addWidget(self.header_label, 1)
        # Rank and 'Include' below each other, so the header text keeps the width
        controls = QGridLayout()
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        controls.addWidget(QLabel("Rank:"), 0, 0, right)
        self.rank_combo = QComboBox()
        for rank in ranks_up_to(self.model_rank):
            self.rank_combo.addItem(_RANK_LABELS[rank], rank)
        default_rank = "family" if "family" in ranks_up_to(self.model_rank) else self.model_rank
        self.rank_combo.setCurrentIndex(max(self.rank_combo.findData(default_rank), 0))
        self.rank_combo.setToolTip("Rank of the probability-bin, per-taxon and confusion tables "
                                   "(and of the exported effort table and confusion matrix)")
        self.rank_combo.currentIndexChanged.connect(lambda _: self._refresh())
        controls.addWidget(self.rank_combo, 0, 1, Qt.AlignmentFlag.AlignLeft)
        controls.addWidget(QLabel("Include:"), 1, 0, right)
        self.include_param = MultiComboParameter[str]("include")
        self.include_param.set_items([(label, value) for value, (label, _) in _STATS_INCLUDE_ITEMS.items()])
        combo = self.include_param.combo
        # Per-item tooltips (qt-parameters has none; set_items() would rebuild the items without them)
        for row, (_, tooltip) in enumerate(_STATS_INCLUDE_ITEMS.values()):
            combo.setItemData(row, tooltip, Qt.ItemDataRole.ToolTipRole)
        self.include_param.set_placeholder("None")
        combo.set_maximum_display_items(0)  # show every selected entry
        self.include_param.set_default(INCLUDE_DEFAULT)
        self.include_param.setToolTip("Determinations counted in accuracy and precision (also in the exported tables). "
                                      "A track with low image quality and different taxa counts only if both are "
                                      "included.")
        # Wide enough to show all items when all are included
        all_items = ", ".join(label for label, _ in _STATS_INCLUDE_ITEMS.values())
        combo.setMinimumWidth(combo.fontMetrics().horizontalAdvance(all_items) + 40)
        self.include_param.value_changed.connect(lambda _: self._refresh())
        controls.addWidget(self.include_param, 1, 1)
        controls.setRowStretch(2, 1)  # keep both at the top of a taller header text
        header.addLayout(controls)
        layout.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(lambda _: self._fit_current())
        layout.addWidget(self.tabs, 1)
        self.chart_container = QWidget()
        self._chart_layout = QVBoxLayout(self.chart_container)
        self._chart_layout.setContentsMargins(0, 0, 0, 0)
        # The chart views stay, a refresh replaces their charts and the notes below them
        charts_row = QHBoxLayout()
        self._chart_views = [QChartView(), QChartView()]
        for view in self._chart_views:
            view.setRenderHint(QPainter.RenderHint.Antialiasing)
            charts_row.addWidget(view, 1)
        self._chart_layout.addLayout(charts_row)
        self.tabs.addTab(self.chart_container, "Overview")
        self._add_tab("Verdicts", ["verdicts"])
        if self.stratified:
            self._add_tab("Sample", ["strata"])
        self._add_tab("Accuracy by rank", ["agreement"], caveats=True)
        self._add_tab("Accuracy by probability bin", ["reliability"])
        self._add_tab("Per predicted taxon", ["taxa"])
        self._add_tab("Confusions", ["confusions"])
        self._add_tab("Data checks", ["linked"])
        if self.other_sessions:
            self._add_tab("Other sessions", ["validators"])
        self.tabs.setCurrentIndex(0)

        buttons = QDialogButtonBox()
        self.export_btn = buttons.addButton("Export statistics (CSV)", QDialogButtonBox.ButtonRole.ActionRole)
        self.export_btn.clicked.connect(self._export)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _add_tab(self, title: str, names: list[str], headings: dict[str, str] | None = None,
                 caveats: bool = False) -> None:
        """Add a tab holding one table per name, each optionally under a heading."""
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        if caveats:
            self.caveats_label = QLabel("")
            self.caveats_label.setWordWrap(True)
            page_layout.addWidget(self.caveats_label)
        for name in names:
            if headings and name in headings:
                page_layout.addWidget(QLabel(f"<b>{headings[name]}</b>"))
            table = QTableWidget()
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setAlternatingRowColors(True)
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            table.horizontalHeader().setStretchLastSection(False)
            self.tables[name] = table
            page_layout.addWidget(table, 1)
        self._tab_tables[page] = names
        self.tabs.addTab(page, title)

    def _refresh(self) -> None:
        """Recompute every table, the header, the caveats and the charts for the current settings."""
        include = self.include_param.value()
        rank = self.rank_combo.currentData() or self.model_rank
        frame = self.frame
        validated, total = int(frame["validated"].fill_null(False).sum()), frame.height  # the sample only
        low = n_low_quality(frame)
        in_track = n_different_taxa_in_track(frame)
        in_crops = n_different_taxa_in_crops(frame)
        n_inc = n_uncertain(frame)
        n_ind = n_individuals(frame)
        n_detected = self._n_detected()
        effort = effort_summary(frame).to_dicts()[0]
        median = effort["median_seconds"]
        prefilled = frame.filter(pl.col("validated") & pl.col("prefilled_from").is_not_null())
        n_edited = prefilled.filter(pl.col("prefill_edited")).height
        n_others = n_by_other_validators(frame, self.session.validator)
        self.header_label.setText(
            f"<b>{validated}</b> of {total} sampled tracks validated"
            + (f" ({prefilled.height} pre-filled from earlier sessions, {n_edited} of them edited"
               + (f", {n_others} determinations by other validators" if n_others else "") + ")"
               if prefilled.height else "")
            + (f" ({n_detected} arthropod tracks of {n_ind} individuals)" if n_ind != n_detected else "")
            + (f" · {n_added} {'track' if n_added == 1 else 'tracks'} added with {'its' if n_added == 1 else 'their'} "
               "individual left out (filter <i>Added with individual</i>)"
               if (n_added := int(self.session.meta["n_added_linked"])) else "")
            + f" · {n_inc} uncertain (inc.){self._excluded_mark(INCLUDE_UNCERTAIN)}"
            f" · different taxa: {in_crops} in crops, {in_track} in track{self._excluded_mark(INCLUDE_DIFFERENT_TAXA)}"
            f" · {low} low image quality{self._excluded_mark(INCLUDE_LOW_QUALITY)}"
            f" · {self._population_text()}"
            f" · model rank <b>{self.model_rank}</b>"
            + (" · <b>blind</b> session" if self.session.blind else "")
            + f" · effort {effort['total_minutes']} min"
            + (f" (incl. {effort['prefilled_minutes']} min on pre-filled tracks in earlier sessions)"
               if effort["prefilled_minutes"] else "")
            + (f" (median {median:.0f} s per track)" if median is not None else "")
        )
        agreement = agreement_by_rank(frame, self.model_rank, include)
        self._fill("agreement", agreement)
        self.tables["agreement"].setToolTip(
            "Accuracy: share of tracks where the validator confirmed the model's taxon at that rank"
        )
        self._caveat_text = " ".join(f"⚠ {note}" for note in self._caveats(validated, agreement))
        self.caveats_label.setText(self._caveat_text)
        self.caveats_label.setVisible(bool(self._caveat_text))
        self._fill("verdicts", self._verdict_rows())
        if self.stratified:
            self._fill("strata", self._sample_rows())
        conflicts = linked_track_conflicts(self.session_frame)
        n_linked = int(self.session_frame.filter(pl.col("validated"))["same_individual_as"].is_not_null().sum())
        self._fill("linked", conflicts, empty_text=(
            "No contradictions: the linked tracks of every individual are determined consistently." if n_linked
            else "No validated track is linked as the same individual as another one ('Same individual', L)."
        ))
        self.tables["linked"].setToolTip(
            f"{conflicts.height} individual{'s' if conflicts.height != 1 else ''} whose tracks were determined "
            f"differently (all tracks of the session, also those added with their individual) · "
            f"{MARK_FLAG_MULTIPLE_INDIVIDUALS} different taxa in track: the track may show the other taxon"
        )
        self._fill("reliability", reliability_by_prob_bin(frame, rank, self.prob_edges, include))
        taxa_cols = ["taxon", "n_validated", "n_correct", "n_wrong", "n_individuals", "n_false_positive", "precision",
                     "precision_ci_low", "precision_ci_high"]
        taxa_cols += (["precision_weighted", "precision_weighted_ci_low", "precision_weighted_ci_high"]
                      if self.stratified else ["recall", "f1"])
        self._fill("taxa", per_taxon_table(frame, rank, include).select(taxa_cols),
                   empty_text="No validated tracks yet.")
        n_comparable = agreement.filter(pl.col("rank") == rank)["n_comparable"].sum()
        self._fill("confusions", confusion_pairs(frame, rank, include), empty_text=(
            f"No disagreements: the validator confirmed the model's {rank} on all {n_comparable} comparable tracks."
            if n_comparable else f"No comparable tracks at {rank} rank yet (see 'Accuracy by rank')."
        ))
        if self.other_sessions:
            self._fill_validators()
        self._render_overview_charts(agreement)

    def _excluded_mark(self, option: str) -> str:
        """Return the header mark of tracks the 'Include' selection leaves out of accuracy and precision."""
        excluded = option not in self.include_param.value() and n_excludable(self.frame, option)
        return " (excluded)" if excluded else ""

    def _population_text(self) -> str:
        """Return the population the weighted results refer to (the sampled strata of the selection)."""
        meta = self.session.meta
        total = meta["n_population_total"]
        notes = [] if (selection := _fmt_selection(meta["sampling"])) == "all tracks of the run" else [selection]
        if excluded := meta["strata_excluded"]:
            notes.append(f"without {len(excluded)} strata below the minimum")
        n_population = sum(meta["strata_population"].values())
        if not notes:
            return f"population {total} tracks"
        return f"population {n_population} of {total} tracks ({'; '.join(notes)})"

    def _caveats(self, validated: int, agreement: pl.DataFrame) -> list[str]:
        """Return the caveats of the session's accuracies."""
        notes = []
        individuals, detected = n_individuals(self.frame), self._n_detected()
        if individuals and individuals != detected:
            notes.append(f"{detected} validated arthropod tracks are {individuals} individuals: linked tracks are "
                         "not independent, so the confidence intervals are too narrow, most of all for taxa with "
                         "few individuals (see n_individuals in 'Per predicted taxon').")
        if self.stratified:
            notes.append("Stratified sample: the plain shares describe the sample, the '_weighted' columns "
                         "estimate all tracks of the sampled strata, and recall is not estimable.")
            unvalidated = unvalidated_strata(self.frame)
            if validated and unvalidated.height:
                n_strata = self.frame["stratum_id"].n_unique()
                notes.append(f"{unvalidated.height} of {n_strata} sampled strata "
                             f"({int(unvalidated['n_population'].sum())} tracks) have no validated track yet: "
                             "the weighted estimates cover only the other strata.")
        if validated < self.frame.height and not validated_in_queue_order(self.frame):
            notes.append(f"Tracks were not validated in sampling order (sort '{_SORT_LABELS['queue']}'): until "
                         "every sampled track is validated, the estimates assume that the validated tracks are a "
                         "random part of the sample.")
        comparable = [n for n in agreement["n_comparable"].to_list() if n]
        if comparable and max(comparable) < VALIDATION_SMALL_SAMPLE_TRACKS:
            notes.append(f"Fewer than {VALIDATION_SMALL_SAMPLE_TRACKS} comparable tracks at every rank: "
                         "every share still moves a lot with each verdict.")
        return notes

    def _n_detected(self) -> int:
        """Return the number of validated tracks that are not false positives."""
        return self.frame.filter(pl.col("validated") & (pl.col("verdict") != "false_positive")).height

    def _verdict_rows(self) -> pl.DataFrame:
        """Return the verdict distribution with one labeled row per category, the validated tracks first."""
        table = verdict_table(self.frame)
        if self.stratified and "share_weighted" not in table.columns:  # no validated track yet
            table = table.with_columns(pl.lit(None, pl.Float64).alias("share_weighted"))
        validated = pl.DataFrame({"category": ["Validated tracks"], "n_tracks": [table["n_validated"][0]]},
                                 schema={"category": pl.String, "n_tracks": pl.Int64})
        rows = table.drop("n_validated").with_columns(pl.col("category").replace_strict(_CATEGORY_LABELS))
        return pl.concat([validated, rows], how="diagonal")

    def _sample_rows(self) -> pl.DataFrame:
        """Return the population, sample and verdicts per stratum."""
        progress = progress_by_stratum(self.frame)
        verdicts = verdict_distribution(self.frame, by_stratum=True)
        keep = [c for c in ("stratum_id", "n_agree", "n_partial", "n_corrected", "n_false_positive",
                            "share_agree") if c in verdicts.columns]
        return progress.join(verdicts.select(keep), on="stratum_id", how="left", maintain_order="left")

    def _fill(self, name: str, df: pl.DataFrame, digits: int = 3, empty_text: str = "") -> None:
        """Fill a table from a frame (header tooltips from _STATS_TABLE_TIPS, else column_description()).

        Args:
            name: Key of the table.
            df: Rows to show.
            digits: Decimals of the float values.
            empty_text: Shown across the columns when 'df' has no rows.
        """
        table = self.tables[name]
        self._column_widths.pop(name, None)
        table.clear()
        table.clearSpans()
        table.setRowCount(df.height)
        table.setColumnCount(df.width)
        table.setHorizontalHeaderLabels(df.columns)
        overrides = _STATS_TABLE_TIPS.get(name, {})
        for j, column in enumerate(df.columns):
            tip = overrides.get(column) or column_description(_STATS_TABLE_EXPORTS.get(name, name), column)
            if tip:
                _header_item(table, j).setToolTip(tip)
        for i, row in enumerate(df.iter_rows()):
            for j, value in enumerate(row):
                if isinstance(value, float):
                    text = f"{value:.{digits}f}"
                elif value is None:
                    text = "-"
                else:
                    text = str(value)
                item = QTableWidgetItem(text)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(i, j, item)
        if df.is_empty() and empty_text:
            table.setRowCount(1)
            table.setItem(0, 0, QTableWidgetItem(empty_text))
            table.setVerticalHeaderItem(0, QTableWidgetItem(""))  # a message, not row 1
            if df.width > 1:
                table.setSpan(0, 0, 1, df.width)
        self._fit_columns(name)

    def _fill_validators(self) -> None:
        """Fill the comparison with the other sessions."""
        df = self.session_comparison
        if df.is_empty():
            df = pl.DataFrame({"info": ["The other sessions of this run could not be read."]})
        self._fill("validators", df)
        self.tables["validators"].setToolTip(
            "Agreement with the other sessions of this run on the tracks both determined independently: each "
            "session counts only its validator's own determinations, and tracks where one session's validation came "
            "from the other's by pre-filling are left out, also once changed. A session of the same validator is "
            "a test-retest comparison (their own consistency), not inter-rater agreement."
        )

    def _render_overview_charts(self, agreement: pl.DataFrame) -> None:
        """Draw the overview charts of accuracy per rank and verdicts (weighted when stratified)."""
        layout = self._chart_layout
        while layout.count() > 1:  # the notes below the charts row
            item = layout.takeAt(1)
            if item is not None and (widget := item.widget()) is not None:
                widget.hide()  # deleted on return to the event loop, not painted until then
                widget.deleteLater()
        text_color = QColor(active_theme().text)
        weighted = self.stratified

        # Accuracy per rank: the stratum-weighted one for a stratified sample
        rank_rows = [r for r in agreement.to_dicts() if r["n_comparable"]]
        if weighted:
            rank_rows = [r for r in rank_rows if r["accuracy_weighted"] is not None]
        accuracy_title = "Stratum-weighted accuracy per rank" if weighted else "Accuracy per rank (human = model)"
        agree_bars = QBarSet("agree")
        agree_bars.setColor(QColor(COLOR_VERDICT["agree"]))
        disagree_bars = QBarSet("disagree")
        disagree_bars.setColor(QColor(COLOR_VERDICT["corrected"]))
        ranks = []
        details = []
        for r in rank_rows:
            if weighted:  # shares of 1000, the series shows percentages
                agree_bars.append(round(1000 * r["accuracy_weighted"]))
                disagree_bars.append(1000 - round(1000 * r["accuracy_weighted"]))
            else:
                agree_bars.append(r["n_agree"])
                disagree_bars.append(r["n_comparable"] - r["n_agree"])
            ci = (f" [{r['accuracy_ci_low']:.2f}-{r['accuracy_ci_high']:.2f}]"
                  if r["accuracy_ci_low"] is not None else "")
            ranks.append(r["rank"])
            details.append(f"<b>{r['rank']}</b> {r['accuracy']:.2f}{ci} n={r['n_comparable']}")

        # Verdict distribution: the stratum-weighted shares for a stratified sample
        distribution = verdict_distribution(self.frame).to_dicts()
        verdict_bars = []
        for verdict_type in VERDICT_TYPES:
            bars = QBarSet(VERDICT_LABELS[verdict_type])
            bars.setColor(QColor(COLOR_VERDICT[verdict_type]))
            if distribution and weighted:  # shares of 1000, the series shows percentages
                bars.append(round(1000 * (distribution[0].get(f"share_{verdict_type}_weighted") or 0)))
            else:
                bars.append(distribution[0][f"n_{verdict_type}"] if distribution else 0)
            verdict_bars.append(bars)
        n_validated = distribution[0]["n_validated"] if distribution else 0

        charts = (
            _percent_bar_chart(accuracy_title, [agree_bars, disagree_bars], ranks or ["-"], text_color),
            _percent_bar_chart("Verdicts (stratum-weighted)" if weighted else "Verdicts", verdict_bars,
                               [f"validated n={n_validated}"], text_color),
        )
        for view, chart in zip(self._chart_views, charts, strict=True):
            previous = view.chart()
            view.setChart(chart)  # releases the previous chart without deleting it
            previous.deleteLater()
        details_label = QLabel(("Sample accuracy" if self.stratified else "Accuracy") + " [Wilson 95 % CI]: "
                               + " · ".join(details) if details else "No comparable tracks yet.")
        details_label.setWordWrap(True)
        layout.addWidget(details_label)

        weighted_rows = [r for r in agreement.to_dicts() if r.get("accuracy_weighted") is not None]
        if weighted_rows and self.stratified:
            note = " · ".join(
                f"{r['rank']}: {r['accuracy_weighted']:.2f}"
                + (f" [{r['accuracy_weighted_ci_low']:.2f}-{r['accuracy_weighted_ci_high']:.2f}]"
                   if r["accuracy_weighted_ci_low"] is not None else "")
                for r in weighted_rows
            )
            n_weighted = int(sum(self.session.meta["strata_population"].values()))
            n_run = int(self.session.meta["n_population_total"])
            n_selected = int(self.session.meta["n_population_selected"])
            why = ("the selected tracks" if n_weighted == n_selected else
                   "the sampled strata" if n_selected == n_run else "the sampled strata of the selection")
            scope = (f" over {n_weighted} of the {n_run} tracks of the run ({why})"
                     if n_run and n_weighted != n_run else "")
            layout.insertWidget(layout.indexOf(details_label),
                                QLabel(f"Stratum-weighted accuracy [95 % CI]{scope}: {note}"))
        if self._caveat_text:
            caveats = QLabel(self._caveat_text)
            caveats.setWordWrap(True)
            layout.addWidget(caveats)

    def _fit_columns(self, name: str) -> None:
        """Size columns to their content (measured once per fill) and share the spare width."""
        if not self.isVisible():
            return  # fitted in showEvent
        table = self.tables[name]
        header = table.horizontalHeader()
        if not header.count():
            return
        widths = self._column_widths.get(name)
        if widths is None or len(widths) != header.count():
            table.resizeColumnsToContents()
            widths = [header.sectionSize(i) for i in range(header.count())]
            self._column_widths[name] = widths
        extra = max(0, table.viewport().width() - sum(widths)) // header.count()
        for i, width in enumerate(widths):
            header.resizeSection(i, width + extra)

    def _fit_current(self) -> None:
        """Fit the columns of the visible tab's tables."""
        if not self.tables:
            return
        try:
            for name in self._tab_tables.get(self.tabs.currentWidget(), []):
                self._fit_columns(name)
        except RuntimeError:
            self.tables = {}

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._fit_current()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.isVisible():  # settled by showEvent
            self._fit_current()

    def _export(self) -> None:
        """Write the statistics CSVs with the dialog's settings."""
        out_dir = self.session.stats_dir
        try:
            meta = self.session.meta
            info = {
                **{key: meta[key] for key in ("validator", "validation_session_id", "app_version", "blind", "run_name",
                                              "model_rank", "n_tracks_classified", "run_filters",
                                              "n_population_total")},
                "selection": _fmt_selection(meta["sampling"], full=True),
                "subsample": _fmt_subsample(meta["sampling"], full=True),
                **{key: meta[key] for key in ("sampling", "n_population_selected", "strata_excluded",
                                              "strata_population", "n_added_linked", "prefilled_from_sessions")},
                # The population the weighted estimates refer to
                "n_population_sampled_strata": sum(meta["strata_population"].values()),
            }
            paths = export_stats(self.frame, out_dir, self.model_rank, self.prob_edges,
                                 include=self.include_param.value(),
                                 taxon_rank=self.rank_combo.currentData(),
                                 info=info, other_sessions=self.session_comparison,
                                 session_frame=self.session_frame)
        except OSError as e:
            _show_export_failed(self, e, "the statistics")
            return
        QMessageBox.information(self, "Statistics exported",
                                f"{len(paths) - 1} tables (CSV) and summary.json written to:\n{out_dir}")


class ValidationWindow(QMainWindow):
    """Validation window, standalone or opened from the processing GUI. Switches between setup and validation page.

    Signals:
        theme_changed(str): A theme was selected here.
    """
    theme_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None, standalone: bool = False) -> None:
        """Initialize the validation window.

        Args:
            parent: Parent widget.
            standalone: Started with the 'validate' entry point (offers updates).
        """
        super().__init__(parent)
        self.setWindowTitle(_WINDOW_TITLE)
        # Size when restored from maximized (the window opens maximized)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.8), int(screen.height() * 0.85))
        icon_path = BASE_PATH / "resources" / "icon.ico"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.setup_page = SetupPage(standalone=standalone)
        self.validation_page = ValidationPage()
        self.stack.addWidget(self.setup_page)
        self.stack.addWidget(self.validation_page)
        self.setup_page.session_ready.connect(self._on_session_ready)
        self.setup_page.session_deleted.connect(self.validation_page.forget_session)
        self.validation_page.back_requested.connect(self._on_back_requested)
        self.setup_page.theme_changed.connect(self._on_theme_change)

    def open_run(self, run_root: Path | str | None) -> None:
        """Show the setup page for a run directory (default: the last one), or keep an open session of that run."""
        if self.stack.currentWidget() is self.validation_page:
            open_run = self.validation_page.run
            if run_root is None or (open_run is not None and Path(run_root).resolve() == open_run.root.resolve()):
                return
            self.validation_page.leave_session()  # saves, closes the session log and refreshes the setup page
        self.stack.setCurrentWidget(self.setup_page)
        if run_root is None:
            last = _settings().value(_SETTINGS_KEY_LAST_RUN, "")
            run_root = last if isinstance(last, str) and last and Path(last).is_dir() else None
        if run_root is not None and (str(run_root) != self.setup_page.run_param.value() or self.setup_page.run is None):
            self.setup_page.set_run_root(run_root)

    @Slot(object)
    def _on_session_ready(self, session: ValidationSession) -> None:
        """Open a created or resumed session on the validation page."""
        run, taxonomy = self.setup_page.run, self.setup_page.taxonomy
        if run is None or taxonomy is None:
            return
        self.validation_page.load_session(run, session, taxonomy)
        self.stack.setCurrentWidget(self.validation_page)
        self.setWindowTitle(f"Validation - {run.root.name} - {session.validator} ({session.validation_session_id})")

    @Slot()
    def _on_back_requested(self) -> None:
        """Return to the setup page with a refreshed session list."""
        self.setup_page.refresh_sessions()
        self.stack.setCurrentWidget(self.setup_page)
        self.setWindowTitle(_WINDOW_TITLE)

    @Slot(str)
    def _on_theme_change(self, theme_name: str) -> None:
        """Apply and store a theme selected in the setup page."""
        qt_themes.set_theme(theme_name, style=None)
        self.repolish()
        save_theme(theme_name)
        self.theme_changed.emit(theme_name)

    def set_theme_name(self, theme_name: str) -> None:
        """Follow a theme change made elsewhere."""
        self.setup_page.set_theme_name(theme_name)
        self.repolish()

    def repolish(self) -> None:
        """Re-apply stylesheets and theme colors."""
        self.setup_page.refresh_theme()
        self.validation_page.refresh_theme()
        for widget in self.findChildren(QWidget):
            if widget.styleSheet():
                widget.setStyleSheet(widget.styleSheet())

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.setup_page.update_installing:
            QMessageBox.information(self, "Update Running",
                                    "The update is still being installed. Please wait until it is finished.")
            event.ignore()
            return

        self.validation_page.shutdown()
        self.setup_page.shutdown()
        event.accept()


def _settings() -> QSettings:
    """Return the QSettings store of the application."""
    return QSettings(SETTINGS_ORG, SETTINGS_APP)


def _fmt(value: Any, digits: int = 2) -> str:
    """Format numbers compactly, '-' for missing values."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _device_name(device_id: str, numbers: dict[str, int]) -> str:
    """Return a device as 'D<n> <device_id>' (as numbered in the run), else its id."""
    number = numbers.get(device_id)
    return f"D{number} {device_id}" if number else device_id


def _fmt_time(value: Any) -> str:
    """Return an ISO timestamp as 'YYYY-MM-DD HH:MM:SS', '-' if missing."""
    if not value:
        return "-"
    text = str(value)
    return text.replace("T", " ")[:19]


def _apply_linked_label(targets: int) -> str:
    """Return the label of 'Copy determination' with the number of linked tracks it writes to (none: no count).

    The count follows a middle dot: parentheses in the verdict form name shortcuts.
    """
    return f"Copy determination · {targets}" if targets else "Copy determination"


def _header_item(table: QTableWidget, col: int) -> QTableWidgetItem:
    """Return the header item of a column labeled with setHorizontalHeaderLabels."""
    item = table.horizontalHeaderItem(col)
    assert item is not None, col
    return item


def _error_color() -> str:
    """Return the error text color for the active theme."""
    return COLOR_ERROR_TEXT_DARK if active_theme().is_dark_theme() else COLOR_ERROR_TEXT_LIGHT


def _fmt_selection(sampling: dict[str, Any], full: bool = False) -> str:
    """Return the track selection of a session (duration, probability, setting, period and taxa filters)."""
    def listed(values: Sequence[str]) -> str:
        return ", ".join(values) if full or len(values) <= 4 else f"{', '.join(values[:4])}, +{len(values) - 4} more"

    rank, taxa = sampling["taxon_filter_rank"], sampling["taxon_filter_values"]
    granularity, periods = sampling["period_filter_granularity"], sampling["period_filter_values"]
    settings = sampling["setting_filter_values"]
    ranges = (_fmt_range("duration", sampling["min_duration_s"], sampling["max_duration_s"], " s"),
              _fmt_range("weighted probability", sampling["min_prob_weighted"], sampling["max_prob_weighted"]))
    parts = [text for text in ranges if text]
    if settings:
        parts.append(f"settings: {listed(settings)}")
    if granularity and periods:
        parts.append(f"{granularity}: {listed(periods)}")
    if rank and taxa:
        parts.append(f"{rank}: {listed(taxa)}")
    return "; ".join(parts) or "all tracks of the run"


def _fmt_gap(gap_s: float) -> str:
    """Return the gap of an earlier track, e.g. '8.4 s before', '3 min 5 s before', '2.0 s overlap'."""
    seconds = round(abs(gap_s), 1)
    if seconds < 60:
        text = f"{seconds:.1f} s"
    elif seconds < 3600:
        text = f"{int(seconds // 60)} min {int(seconds % 60)} s"
    else:
        minutes = int(seconds // 60)
        text = f"{minutes // 60} h {minutes % 60} min"
    return f"{text} {'overlap' if gap_s < 0 else 'before'}"


def _member_taxon(determined: str | None, pred: Lineage | None) -> str:
    """Return a member's determination (see ValidationPage._determination_with_rank()), else its lowest predicted
    taxon ('pred' None when blind).
    """
    if determined:
        return determined
    rank = next((r for r in reversed(VALIDATION_RANKS) if pred and pred.get(r) and pred[r] != INDET_LABEL), None)
    return f"{pred[rank]} (prediction)" if pred and rank else "not determined yet"


def _fmt_range(name: str, low: float | None, high: float | None, unit: str = "") -> str:
    """Return a range as a condition, e.g. 'duration 2-3600 s' (empty without bounds)."""
    if low is not None and low == high:
        return f"{name} {low:g}{unit}"
    if low is not None and high is not None:
        return f"{name} {low:g}-{high:g}{unit}"
    if low is not None:
        return f"{name} ≥ {low:g}{unit}"
    if high is not None:
        return f"{name} ≤ {high:g}{unit}"
    return ""


def _duration_constraints(key: str) -> tuple[int, int]:
    """Return the '(min, max)' allowed for a duration bound of the processing track filter."""
    constraints = get_field_constraints(FilterTrackingConfig, key)
    return int(constraints["min"] or 0), int(constraints["max"] or 0)


def _fmt_subsample(sampling: dict[str, Any], full: bool = False) -> str:
    """Return the subsample of a session (strata, tracks per stratum, min/max, seed)."""
    edges = sampling["prob_edges"]
    strata = [name for name, active in ((str(sampling["stratum_rank"]), sampling["stratum_rank"]),
                                        ("probability bins" + (f" ({', '.join(f'{e:g}' for e in edges)})"
                                                               if full and edges else ""), edges),
                                        ("camera setting", sampling["stratum_setting"])) if active]
    if not strata and not sampling["min_per_stratum"] and not sampling["max_per_stratum"]:
        return "all selected tracks"
    parts = ["strata by " + " + ".join(strata)] if strata else ["one stratum"]
    if sampling["min_per_stratum"]:
        parts.append(f"min {sampling['min_per_stratum']}")
    parts.append(f"{sampling['max_per_stratum']} per stratum" if sampling["max_per_stratum"] else "all tracks kept")
    parts.append(f"seed {sampling['seed']}")
    return "; ".join(parts)


def _fmt_session_line(info: dict[str, Any]) -> str:
    """Return a session as one line: validator, start, progress and selection."""
    blind = "  (blind)" if info["blind"] else ""
    return (f"{info['validator']}{blind}  ·  started {_fmt_time(info['started'])}  ·  "
            f"{info['n_validated']} / {_n_tracks(info)} validated  ·  {_fmt_selection(info['sampling'])}")


def _n_tracks(info: dict[str, Any]) -> int:
    """Return the tracks of a session: the sample and the tracks added with their individuals."""
    return int(info["n_sampled"]) + int(info["n_added_linked"])


def _session_tooltip(info: dict[str, Any]) -> str:
    """Return the tooltip of a sessions table row."""
    sampling = info["sampling"]
    return "\n".join([
        f"Validator: {info['validator']}" + ("   (blind determination)" if info["blind"] else ""),
        f"Validation session ID: {info['validation_session_id']}",
        f"Started: {_fmt_time(info['started'])}   ·   last update: {_fmt_time(info['updated'])}",
        f"Progress: {info['n_validated']} of {_n_tracks(info)} tracks validated"
        + (f" ({info['n_sampled']} sampled, {added} added with their individuals)"
           if (added := info["n_added_linked"]) else ""),
        f"Selection: {_fmt_selection(sampling, full=True)}",
        f"Subsample: {_fmt_subsample(sampling, full=True)}",
        *([f"Pre-filled from: {', '.join(sources)}"] if (sources := info["prefilled_from_sessions"]) else []),
        f"File: {Path(info['csv_path']).name}",
    ])


def _fmt_prefill_source(info: dict[str, Any]) -> str:
    """Return a session offered for pre-filling by its validator and start time, as in the sessions table."""
    return f"{info['validator']} · {_fmt_time(info['started'])}" + (" (blind)" if info["blind"] else "")


def _fmt_stem_time(stem: str) -> str:
    """Return the start time in a session's file stem ('<validator>_<started>'), as in the table, else the stem."""
    match = _STEM_TIME_RE.search(stem)
    return f"{match[1]} {match[2]}:{match[3]}:{match[4]}{match[5] or ''}" if match else stem


def _fmt_prefilled_from(stems: Sequence[str]) -> str:
    """Return the sources of a pre-filled session for its table cell: the latest one, then '+N more'.

    The full list is in the row tooltip (see _session_tooltip()), like the full selection.
    """
    if not stems:
        return ""
    return _fmt_stem_time(stems[0]) + (f" +{len(stems) - 1} more" if len(stems) > 1 else "")


def _export_validated(parent: QWidget, session: ValidationSession, run: ValidationRun,
                      taxonomy: TaxonomyIndex | None) -> bool:
    """Write the validated export of a session and report it (setup and validation page).

    Returns:
        Whether the CSV was written.
    """
    try:
        out_path = session.export_validated(run, taxonomy)
    except (OSError, ValueError) as e:
        _show_export_failed(parent, e)
        return False
    validated, total = session.progress()
    QMessageBox.information(
        parent, "Export written",
        f"Validated CSV written to:\n{out_path}\n\n{validated} of {total} tracks are validated; "
        "unvalidated tracks keep the model prediction (combined_source = model).",
    )
    return True


def _show_export_failed(parent: QWidget, error: Exception, what: str = "the validated CSV") -> None:
    """Log and show why an export ('what') could not be written (call it while handling the error)."""
    logger.exception("Writing %s failed", what)
    QMessageBox.critical(parent, "Export failed", f"Could not write {what}:\n\n{error}")


def _show_load_failed(parent: QWidget, error: Exception) -> None:
    """Log and show why a session file could not be loaded (call it while handling the error)."""
    logger.exception("Loading the session failed")
    QMessageBox.critical(parent, "Load error", f"Could not load the session:\n\n{error}")


def _fmt_conflict_counts(counts: dict[str, int], n_several: int | None = None) -> str:
    """Return how the verdicts of tracks validated in several sessions differ, e.g. 'agree: 9, different depth: 2'."""
    total = counts.get("n_validated_in_several_sessions", 0) if n_several is None else n_several
    agree = total - sum(counts.get(c, 0) for c in VALIDATION_CONFLICTS)
    parts = [f"agree: {agree}"] if agree else []
    parts.extend(f"{_CONFLICT_LABELS[c]}: {counts.get(c, 0)}" for c in VALIDATION_CONFLICTS if counts.get(c))
    return ", ".join(parts)


def _parse_grid_zoom(text: str) -> GridZoom:
    """Return the grid zoom of its settings string ('px:<cell>' / 'x:<k>'), else the default."""
    mode, _, value = text.partition(":")
    if mode == "px" and value.isdigit() and int(value) in GRID_ZOOM_STEPS:
        return ("px", int(value))
    if mode == "x" and value.isdigit() and int(value) >= 1:
        return ("x", int(value))
    return ("px", GRID_ZOOM_STEPS[2])


def _parse_single_zoom(text: str) -> int | str:
    """Return the single-view zoom of its settings string (SINGLE_ZOOM_STEPS or FIT, the default)."""
    return int(text) if text.isdigit() and int(text) in SINGLE_ZOOM_STEPS else FIT


def _percent_bar_chart(title: str, bar_sets: list[QBarSet], categories: list[str], text_color: QColor) -> QChart:
    """Return a chart of bars stacked to 100 % (one bar per category, one segment per bar set)."""
    chart = QChart()
    chart.setTitle(title)
    chart.setBackgroundVisible(False)
    chart.setTitleBrush(text_color)
    series = QPercentBarSeries()
    for bar_set in bar_sets:
        series.append(bar_set)
    chart.addSeries(series)
    axis_x = QBarCategoryAxis()
    axis_x.append(categories)
    axis_x.setLabelsBrush(text_color)
    chart.addAxis(axis_x, Qt.AlignmentFlag.AlignBottom)
    series.attachAxis(axis_x)
    axis_y = QValueAxis()
    axis_y.setRange(0, 100)
    axis_y.setLabelFormat("%d %%")
    axis_y.setLabelsBrush(text_color)
    chart.addAxis(axis_y, Qt.AlignmentFlag.AlignLeft)
    series.attachAxis(axis_y)
    chart.legend().setLabelBrush(text_color)
    return chart


def main() -> None:
    """Start the validation window on its own (entry point 'validate')."""
    # Configure log levels and console output
    configure_logging()

    # Start Qt application
    app = QApplication(sys.argv)
    qt_themes.set_theme(load_theme())
    window = ValidationWindow(standalone=True)  # standalone mode offers updates
    window.showMaximized()
    window.open_run(sys.argv[1] if len(sys.argv) > 1 else None)
    close_on_ctrl_c(window)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
