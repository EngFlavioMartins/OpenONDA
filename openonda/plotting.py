"""Shared figure style for OpenONDA plots: palette, sizes, line styles and export."""

from collections.abc import Iterable
from pathlib import Path
import shutil
from typing import Any

from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter
from matplotlib.transforms import Bbox
import numpy as np

# Figures are written to files. The non-interactive backend keeps a long series of
# figures from accumulating window-system memory after each figure is closed.
plt.switch_backend("Agg")

CM = 1 / 2.54  # in
BODY_FONT_SIZE_PT = 10.95  # \normalsize of an 11 pt LaTeX document class
FONT_SIZE_PT = BODY_FONT_SIZE_PT
DEFAULT_DPI = 400
EXPORT_FORMATS = ("png", "pdf")
FORMAT_CHOICES = (*EXPORT_FORMATS, "both")
MAX_FIGURE_WIDTH_CM = 12.5
MIN_TEXT_CANVAS_PADDING_PT = 2.0
MIN_LINE_WIDTH_PT = 0.6
FONT_PATH = Path(__file__).parent / "_resources" / "DejaVuSerif.ttf"

FIGURE_SIZES_CM = {
    "single": (MAX_FIGURE_WIDTH_CM, 7.0),
    "single_short": (MAX_FIGURE_WIDTH_CM, 6.2),
    "single_tall": (MAX_FIGURE_WIDTH_CM, 8.0),
    "trajectory": (MAX_FIGURE_WIDTH_CM, 7.5),
    "stacked": (MAX_FIGURE_WIDTH_CM, 12.5),
    "stacked_tall": (MAX_FIGURE_WIDTH_CM, 12.5),
    "wide": (MAX_FIGURE_WIDTH_CM, 9.0),
    "wide_short": (MAX_FIGURE_WIDTH_CM, 8.0),
    "wide_stacked": (MAX_FIGURE_WIDTH_CM, 12.5),
}

LINE_WIDTH = 1.0
MARKER_SIZE = 3.0
MARKER_EDGE_WIDTH = MIN_LINE_WIDTH_PT

PALETTE = {
    "dark": "#0D3D45",
    "teal": "#156074",
    "blue": "#41A6C4",
    "amber": "#EF9C1F",
    "green": "#629B42",
    "red": "#BF2326",
    "gray": "#60686C",
    "text": "#28353A",
    "light_gray": "#C0C0C0",
    "strong_gray": "#8B8B8B",
    "white": "#ffffff",
    "black": "#000000",
}
COLOR_CYCLE = tuple(
    PALETTE[name] for name in ("teal", "blue", "amber", "red", "green", "gray", "dark")
)
BACKGROUND_LIGHT = PALETTE["light_gray"]
BACKGROUND_STRONG = PALETTE["strong_gray"]

COLORS = {
    **PALETTE,
    "background_light": BACKGROUND_LIGHT,
    "background_strong": BACKGROUND_STRONG,
    "reference": PALETTE["gray"],
    "reference_fill": BACKGROUND_LIGHT,
    "vpm": PALETTE["blue"],
    "hybrid": PALETTE["amber"],
    "fvm": PALETTE["teal"],
    "dvh": PALETTE["green"],
    "dvhr": PALETTE["teal"],
    "dns": PALETTE["dark"],
}

# Sequential maps for magnitudes; a zero-centred diverging map for signed fields.
for _name, _stops in {
    "openonda_blue": ["#0D3D45", "#156074", "#41A6C4", "#C8EDF5"],
    "openonda_amber": ["#6B3019", "#B45D1E", "#EF9C1F", "#FFF0CA"],
    "openonda_signed": ["#156074", "#F5F6F5", "#BF2326"],
}.items():
    if _name not in colormaps:
        colormaps.register(LinearSegmentedColormap.from_list(_name, _stops, N=256))
    # The names that figure scripts outside the package use
    _alias = _name.replace("openonda_", "thesis_")
    if _alias not in colormaps:
        colormaps.register(LinearSegmentedColormap.from_list(_alias, _stops, N=256))

COLORMAPS = dict.fromkeys(
    (
        "field_speed",
        "field_vorticity",
        "vorticity_magnitude",
        "velocity",
        "error",
        "vortex_speed",
        "vortex_vorticity",
    ),
    "openonda_blue",
)
COLORMAPS.update(
    vorticity="openonda_signed", error_diverging="openonda_signed", streamlines="openonda_amber"
)

REFERENCE_STYLE = {
    "color": COLORS["reference"],
    "linestyle": "--",
    "linewidth": 1.0,
}


def get_colormap(name: str) -> str:
    """Return the colormap of a quantity, a key of :data:`COLORMAPS`."""
    return COLORMAPS[name]


def figure_path(path: str | Path, figure_format: str = "png") -> Path:
    """Return a figure path with the suffix of an export format."""
    if figure_format not in EXPORT_FORMATS:
        raise ValueError(f"Unsupported figure format: {figure_format!r}")
    return Path(path).with_suffix(f".{figure_format}")


def figure_size(name: str = "single") -> tuple[float, float]:
    """Return the size in inches of a preset in :data:`FIGURE_SIZES_CM`."""
    width_cm, height_cm = FIGURE_SIZES_CM[name]
    return width_cm * CM, height_cm * CM


def centered_subplots_adjust(fig: Figure, *, outer: float, **kwargs: float) -> None:
    """Give the axes equal left and right margins ``outer``, a fraction of the figure width.

    The other keywords are those of :meth:`matplotlib.figure.Figure.subplots_adjust`.
    """
    if not 0.0 < outer < 0.5:
        raise ValueError("outer must lie between 0 and 0.5")
    with plt.rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False}):
        fig.set_layout_engine(None)
    fig.subplots_adjust(left=outer, right=1.0 - outer, **kwargs)


def figure_renderer(fig: Figure) -> RendererAgg:
    """Draw the figure off-screen and return the renderer, to measure its text."""
    renderer = RendererAgg(fig.bbox.width, fig.bbox.height, fig.dpi)
    fig.draw(renderer)
    return renderer


def _y_label_margin(fig: Figure, axes: tuple[Axes, ...]) -> float:
    """Return the margin, a fraction of the width, that keeps the outer y labels inside."""
    renderer = figure_renderer(fig)
    left = min(axis.get_position().x0 for axis in axes)
    text_left = float("inf")
    for axis in axes:
        if abs(axis.get_position().x0 - left) > 1e-6:
            continue
        labels = [axis.yaxis.label, axis.yaxis.get_offset_text()]
        lower, upper = sorted(axis.get_ylim())
        labels += [
            tick.label1 for tick in axis.yaxis.get_major_ticks() if lower <= tick.get_loc() <= upper
        ]
        for label in labels:
            if label.get_visible() and label.get_text().strip():
                text_left = min(text_left, label.get_window_extent(renderer).x0)
    if not np.isfinite(text_left):
        return left
    # Half a point covers the difference in text size between PNG and PDF.
    padding = (MIN_TEXT_CANVAS_PADDING_PT + 0.5) * fig.dpi / 72.0
    return left + (fig.bbox.x0 + padding - text_left) / fig.bbox.width


def fit_y_label_margins(fig: Figure, axes: Iterable[Axes] | Axes) -> None:
    """Set the smallest equal left and right margins that hold the y labels."""
    axes = (axes,) if isinstance(axes, Axes) else tuple(axes)
    for _ in range(3):
        _separate_corner_tick_labels(fig, axes)
        _separate_title_from_y_ticks(fig, axes)
        outer = _y_label_margin(fig, axes)
        centered_subplots_adjust(fig, outer=outer)


def _separate_corner_tick_labels(fig: Figure, axes: tuple[Axes, ...]) -> None:
    """Move y tick labels away from the x tick labels that they overlap."""
    renderer = figure_renderer(fig)
    gap = fig.dpi / 72.0
    for axis in axes:
        xlow, xhigh = sorted(axis.get_xlim())
        ylow, yhigh = sorted(axis.get_ylim())
        for major in (True, False):
            x_ticks = axis.xaxis.get_major_ticks() if major else axis.xaxis.get_minor_ticks()
            y_ticks = axis.yaxis.get_major_ticks() if major else axis.yaxis.get_minor_ticks()
            x_labels = [
                tick.label1.get_window_extent(renderer)
                for tick in x_ticks
                if xlow <= tick.get_loc() <= xhigh
                and tick.label1.get_visible()
                and tick.label1.get_text().strip()
            ]
            needed = 0.0
            for tick in y_ticks:
                label = tick.label1
                if not (
                    ylow <= tick.get_loc() <= yhigh
                    and label.get_visible()
                    and label.get_text().strip()
                ):
                    continue
                bounds = label.get_window_extent(renderer)
                for x_bounds in x_labels:
                    if bounds.overlaps(x_bounds):
                        needed = max(needed, bounds.x1 - x_bounds.x0 + gap)
            if needed > 0.0 and y_ticks:
                axis.yaxis.set_tick_params(
                    which="major" if major else "minor",
                    pad=y_ticks[0].get_pad() + needed * 72.0 / fig.dpi,
                )


def _separate_title_from_y_ticks(fig: Figure, axes: tuple[Axes, ...]) -> None:
    """Raise a title that overlaps a y tick label."""
    renderer = figure_renderer(fig)
    gap = fig.dpi / 72.0
    for axis in axes:
        title = axis.title
        if not title.get_visible() or not title.get_text().strip():
            continue
        title_bounds = title.get_window_extent(renderer)
        lower, upper = sorted(axis.get_ylim())
        needed = 0.0
        for tick in (*axis.yaxis.get_major_ticks(), *axis.yaxis.get_minor_ticks()):
            if not lower <= tick.get_loc() <= upper:
                continue
            for label in (tick.label1, tick.label2):
                if not label.get_visible() or not label.get_text().strip():
                    continue
                bounds = label.get_window_extent(renderer)
                if bounds.overlaps(title_bounds):
                    needed = max(needed, bounds.y1 - title_bounds.y0 + gap)
        if needed > 0.0:
            _, y = title.get_position()
            axis.set_title(
                title.get_text(),
                loc="center",
                y=y + needed / axis.bbox.height,
                fontproperties=title.get_fontproperties(),
                color=title.get_color(),
            )


class _TwoSignificantDigitsFormatter(ScalarFormatter):
    """Tick labels with two significant digits and a common factor or offset."""

    def _set_format(self) -> None:
        """Set the label format; matplotlib calls this for every new axis range."""
        template = r"$\mathdefault{%1.2g}$" if self._usetex or self._useMathText else "%1.2g"
        if hasattr(self, "_format"):
            self._format = template
        else:
            self.format = template


def prepare_figure(fig: Figure) -> None:
    """Round the tick labels to two digits and thicken lines below the printable width.

    Lines of zero width, tick positions, axis limits and text labels stay as they are.
    """
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            formatter = axis.get_major_formatter()
            if isinstance(formatter, ScalarFormatter) and not isinstance(
                formatter, _TwoSignificantDigitsFormatter
            ):
                new = _TwoSignificantDigitsFormatter(useMathText=True)
                new.set_powerlimits(
                    formatter.get_powerlimits()
                    if hasattr(formatter, "get_powerlimits")
                    else (-3, 2)
                )
                lo, hi = sorted(axis.get_view_interval())
                # An offset keeps two digits enough on a narrow range, such as 0.996 to 1.000.
                if lo * hi > 0 and hi - lo < 0.1 * min(abs(lo), abs(hi)):
                    new.set_useOffset(float(format((lo + hi) / 2, ".2g")))
                axis.set_major_formatter(new)
            elif isinstance(formatter, FormatStrFormatter):
                axis.set_major_formatter(FormatStrFormatter("%.2g"))
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                tick.tick1line.set_markeredgewidth(MIN_LINE_WIDTH_PT)
                tick.tick2line.set_markeredgewidth(MIN_LINE_WIDTH_PT)
        for spine in ax.spines.values():
            spine.set_linewidth(max(MIN_LINE_WIDTH_PT, spine.get_linewidth()))
    for artist in fig.findobj():
        if not artist.get_visible():
            continue
        if hasattr(artist, "get_linewidth") and hasattr(artist, "set_linewidth"):
            width = np.asarray(artist.get_linewidth(), dtype=float)
            if width.size:
                adjusted = np.where(width > 0, np.maximum(width, MIN_LINE_WIDTH_PT), width)
                artist.set_linewidth(float(adjusted) if adjusted.ndim == 0 else adjusted)
        if isinstance(artist, Line2D) and artist.get_marker() not in (None, "None", "", " "):
            artist.set_markeredgewidth(max(MIN_LINE_WIDTH_PT, artist.get_markeredgewidth()))


def _tick_labels_out_of_range(fig: Figure) -> set[Text]:
    """Return the tick labels outside the axis limits, which matplotlib does not draw."""
    hidden = set()
    for axes in fig.axes:
        for axis, limits in ((axes.xaxis, axes.get_xlim()), (axes.yaxis, axes.get_ylim())):
            lower, upper = sorted(limits)
            scale = max(abs(lower), abs(upper), abs(upper - lower), np.finfo(float).tiny)
            tolerance = 16 * np.finfo(float).eps * scale
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                if not lower - tolerance <= tick.get_loc() <= upper + tolerance:
                    hidden.update((tick.label1, tick.label2))
    return hidden


def _check_text(fig: Figure) -> None:
    """Raise if a text has another font size, lies too close to the edge or overlaps another."""
    renderer = figure_renderer(fig)
    canvas = fig.bbox
    points = 72.0 / fig.dpi
    hidden = _tick_labels_out_of_range(fig)
    drawn: list[tuple[Text, Bbox]] = []
    for item in fig.findobj(match=Text):
        if not item.get_visible() or not item.get_text().strip() or item in hidden:
            continue
        if abs(float(item.get_fontsize()) - BODY_FONT_SIZE_PT) > 1e-6:
            raise RuntimeError(
                f"text {item.get_text()!r} uses {item.get_fontsize():g} pt; "
                f"expected {BODY_FONT_SIZE_PT:g} pt"
            )
        bounds = item.get_window_extent(renderer=renderer)
        if not (
            bounds.x1 > canvas.x0
            and bounds.y1 > canvas.y0
            and bounds.x0 < canvas.x1
            and bounds.y0 < canvas.y1
        ):
            continue
        clearance = min(
            bounds.x0 - canvas.x0,
            canvas.x1 - bounds.x1,
            bounds.y0 - canvas.y0,
            canvas.y1 - bounds.y1,
        )
        if clearance * points < MIN_TEXT_CANVAS_PADDING_PT:
            raise RuntimeError(
                f"text {item.get_text()!r} is {clearance * points:.2f} pt from the edge of the "
                f"figure; expected at least {MIN_TEXT_CANVAS_PADDING_PT:g} pt"
            )
        for other, other_bounds in drawn:
            overlap = Bbox.intersection(bounds, other_bounds)
            if overlap is not None and overlap.width > 1.0 and overlap.height > 1.0:
                raise RuntimeError(
                    f"text overlap between {other.get_text()!r} and {item.get_text()!r}"
                )
        drawn.append((item, bounds))


def validate_figure(fig: Figure, axes: Iterable[Axes] | Axes) -> None:
    """Prepare a figure for print and check its size, margins and text.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure with its final layout; :func:`prepare_figure` is applied to it.
    axes : matplotlib.axes.Axes or iterable of them
        Axes that must be centred on the page.

    Raises
    ------
    RuntimeError
        If the figure is wider than the text, the margins differ, or a text has another
        font size, touches the edge or overlaps another text.
    """
    prepare_figure(fig)
    axes = (axes,) if isinstance(axes, Axes) else tuple(axes)
    if not axes:
        raise ValueError("at least one plotting axis is required")

    width_cm = fig.get_figwidth() / CM
    # A canvas of whole pixels can turn the width of 12.5 cm into 12.4968 cm.
    if abs(width_cm - MAX_FIGURE_WIDTH_CM) < 0.01:
        fig.set_size_inches(MAX_FIGURE_WIDTH_CM * CM, fig.get_figheight(), forward=False)
        width_cm = fig.get_figwidth() / CM
    if width_cm > MAX_FIGURE_WIDTH_CM + 1e-3:
        raise RuntimeError(
            f"figure width is {width_cm:.3f} cm; limit is {MAX_FIGURE_WIDTH_CM:g} cm"
        )
    left = min(axis.get_position().x0 for axis in axes)
    right = 1.0 - max(axis.get_position().x1 for axis in axes)
    if abs(left - right) > 1e-6:
        raise RuntimeError(
            f"plotting area is not centred: left margin={left:.6f}, right margin={right:.6f}"
        )
    _check_text(fig)


def _requested_formats(figure_format: str) -> tuple[str, ...]:
    """Return the export formats that a format choice stands for."""
    if figure_format == "both":
        return ("pdf", "png")
    if figure_format not in EXPORT_FORMATS:
        raise ValueError(f"Unsupported figure format: {figure_format!r}")
    return (figure_format,)


def export_figure(
    fig: Figure,
    path: str | Path,
    *,
    figure_format: str | None = None,
    dpi: float | None = None,
    close: bool = True,
) -> tuple[Path, ...]:
    """Check a figure and write it at its own size, without cropping.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure with its final layout.
    path : str or pathlib.Path
        File, with or without the suffix of a format.
    figure_format : {'png', 'pdf', 'both'}, optional
        Format; by default that of the suffix, else PNG.
    dpi : float, optional
        Resolution of the PNG in dots per inch, by default :data:`DEFAULT_DPI`.
    close : bool, default=True
        Close the figure afterwards.

    Returns
    -------
    tuple of pathlib.Path
        The files.
    """
    validate_figure(fig, fig.axes)
    path = Path(path)
    suffix_format = path.suffix.lstrip(".")
    formats = _requested_formats(
        figure_format or (suffix_format if suffix_format in FORMAT_CHOICES else "png")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fmt in formats:
        output = (
            path.with_suffix(f".{fmt}")
            if suffix_format in FORMAT_CHOICES
            else Path(f"{path}.{fmt}")
        )
        fig.savefig(output, dpi=DEFAULT_DPI if dpi is None else dpi, bbox_inches=None)
        outputs.append(output)
        print(f"Saved: {output}")
    if close:
        plt.close(fig)
    return tuple(outputs)


def save_fig(
    fig: Figure, path: str | Path, figure_format: str = "png", dpi: float | None = None
) -> tuple[Path, ...]:
    """Check a figure, write it with :func:`export_figure` and close it."""
    return export_figure(fig, path, figure_format=figure_format, dpi=dpi)


_LATEX_PREAMBLE = (
    r"\usepackage[T1]{fontenc}\usepackage{newpxtext}\usepackage{amsmath}\usepackage{newpxmath}"
    r"\newcommand{\vect}[1]{\boldsymbol{#1}}\newcommand{\dd}{\mathrm{d}}"
    r"\newcommand{\zetaeps}{\zeta_{\sigma}}\newcommand{\Reyn}{\mathrm{Re}}"
)
# Serif fonts close to Palatino for figures without LaTeX. Matplotlib ships the last one.
_PALATINO_LIKE_FONTS = ["TeX Gyre Pagella", "Palatino Linotype", "URW Palladio L", "DejaVu Serif"]


def set_publication_style(*, use_tex: bool | None = None) -> None:
    """Set the fonts, line widths and colours of all figures that follow.

    The text has the size of the body text of an 11 pt document, in Palatino.

    Parameters
    ----------
    use_tex : bool, optional
        Whether LaTeX sets the text; by default if ``latex`` and ``dvipng`` are installed.
        Without LaTeX a similar serif font gives figures of the same size and layout.
    """
    if use_tex is None:
        use_tex = all(shutil.which(tool) for tool in ("latex", "dvipng"))
    if FONT_PATH.exists():
        from matplotlib import font_manager

        font_manager.fontManager.addfont(str(FONT_PATH))

    plt.rcParams.update(
        {
            "text.usetex": use_tex,
            "text.latex.preamble": _LATEX_PREAMBLE if use_tex else "",
            "mathtext.fontset": "custom",
            "mathtext.rm": "serif",
            "mathtext.it": "serif:italic",
            "mathtext.bf": "serif:bold",
            "font.family": "serif",
            "font.serif": ["Palatino"] if use_tex else _PALATINO_LIKE_FONTS,
            "font.size": BODY_FONT_SIZE_PT,
            "axes.labelsize": BODY_FONT_SIZE_PT,
            "axes.titlesize": BODY_FONT_SIZE_PT,
            "figure.titlesize": BODY_FONT_SIZE_PT,
            "figure.labelsize": BODY_FONT_SIZE_PT,
            "legend.fontsize": BODY_FONT_SIZE_PT,
            "legend.title_fontsize": BODY_FONT_SIZE_PT,
            "xtick.labelsize": BODY_FONT_SIZE_PT,
            "ytick.labelsize": BODY_FONT_SIZE_PT,
            "figure.dpi": DEFAULT_DPI,
            "savefig.dpi": DEFAULT_DPI,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "xtick.minor.size": 4,
            "ytick.minor.size": 4,
            "xtick.major.width": MIN_LINE_WIDTH_PT,
            "ytick.major.width": MIN_LINE_WIDTH_PT,
            "xtick.minor.width": MIN_LINE_WIDTH_PT,
            "ytick.minor.width": MIN_LINE_WIDTH_PT,
            "axes.grid": False,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.3,
            "axes.grid.which": "both",
            "axes.prop_cycle": plt.cycler(color=COLOR_CYCLE),
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.top": True,
            "ytick.right": True,
            "axes.edgecolor": "black",
            "axes.linewidth": MIN_LINE_WIDTH_PT,
            "lines.linewidth": LINE_WIDTH,
            "lines.markersize": MARKER_SIZE,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "savefig.bbox": "standard",
            "savefig.pad_inches": 0.0,
        }
    )


def validation_subplots(
    nrows: int,
    *,
    height_cm: float | None = None,
    sharex: bool = False,
    outer: float = 0.17,
    top_padding_cm: float = 0.65,
    bottom_padding_cm: float = 1.35,
) -> tuple[Figure, np.ndarray]:
    """Return a figure of stacked panels at the text width, in the publication style.

    Parameters
    ----------
    nrows : int
        Number of panels.
    height_cm : float, optional
        Figure height, at most the default of ``2 + 3.6 * nrows``.
    sharex : bool, default=False
        Whether the panels share the x axis.
    outer : float, default=0.17
        Left and right margin, a fraction of the figure width.
    top_padding_cm, bottom_padding_cm : float
        Margins above and below the panels.
    """
    set_publication_style()
    height = min(height_cm or (2 + 3.6 * nrows), 2 + 3.6 * nrows)
    fig, axes = plt.subplots(
        nrows, 1, squeeze=False, sharex=sharex, figsize=(MAX_FIGURE_WIDTH_CM * CM, height * CM)
    )
    centered_subplots_adjust(
        fig,
        outer=outer,
        bottom=bottom_padding_cm / height,
        top=1 - top_padding_cm / height,
        hspace=0.12 if sharex else 0.48,
    )
    return fig, axes[:, 0]


def validation_legend(fig: Figure, axis: Axes, *, ncol: int = 2) -> Legend:
    """Add a compact legend inside a panel; ``fig`` is not used."""
    return axis.legend(
        loc="best",
        ncol=ncol,
        frameon=True,
        framealpha=0.9,
        edgecolor="0.8",
        fancybox=True,
        facecolor="white",
        handlelength=1.5,
        columnspacing=0.8,
        handletextpad=0.4,
    )


def save_validation_figure(
    fig: Figure, path: str | Path, *, figure_format: str = "png", dpi: float | None = None
) -> tuple[Path, ...]:
    """Check a figure, write it with :func:`export_figure` and close it."""
    return export_figure(fig, path, figure_format=figure_format, dpi=dpi)


# Aliases for figure scripts outside the package
set_thesis_style = set_publication_style
fit_thesis_y_label_margins = fit_y_label_margins
validate_thesis_figure = validate_figure
THESIS_FONT_SIZE_PT = BODY_FONT_SIZE_PT

_VIDEO_NAMES = frozenset(
    (
        "PRESENTATION_DIR",
        "PRESENTATION_FPS",
        "PRESENTATION_SECONDS",
        "PRESENTATION_SIZE",
        "PRESENTATION_TEXT_SCALE",
        "RIFE",
        "RIFE_MODEL",
        "VORTICITY_POINTS",
        "read_vorticity_points",
        "vorticity_discs",
        "vorticity_point_states",
        "vorticity_points",
        "write_presentation_video",
        "write_vorticity_points",
    )
)


def __getattr__(name: str) -> Any:
    """Forward the names of :mod:`openonda.video` that scripts import from this module."""
    if name not in _VIDEO_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from openonda import video

    return getattr(video, name)
