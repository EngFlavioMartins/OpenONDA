"""Tables, run status and figure styles shared by the plots of this case."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from openonda import plotting

CASE_DIR = Path(__file__).resolve().parents[1]
FLOWS = ("collision", "leapfrog")
FLOW_TITLES = {"collision": "Head-on collision", "leapfrog": "Leapfrogging"}
MODEL_STYLES = {
    "dns": {
        "label": "No closure",
        "color": plotting.COLORS["dark"],
        "linestyle": "--",
        "marker": "o",
    },
    "les_cusp": {
        "label": "Spectral cusp closure",
        "color": plotting.COLORS["blue"],
        "linestyle": "-",
        "marker": "D",
    },
}


def read_table(case, name):
    """One CSV table of ``samples/<case>``; a leading ``# time = t`` line is skipped."""
    path = CASE_DIR / "samples" / case / f"{name}.csv"
    with path.open(encoding="utf-8") as stream:
        skip = int(stream.readline().startswith("#"))
    return pd.read_csv(path, skiprows=skip)


def metadata(case):
    """The metadata the solver wrote for one run: its configuration and how it ended."""
    return json.loads((CASE_DIR / "solution" / case / "vpm_metadata.json").read_text())


def particle_spacing(case):
    return metadata(case)["configuration"]["numerics"]["viscous"]["particle_spacing"]


def cases(flow):
    """``(name, model)`` of the runs of one flow with the solenoidal projection, finest spacing first."""
    found = []
    for path in (CASE_DIR / "solution").glob(f"{flow}_*/vpm_metadata.json"):
        name = path.parent.name
        viscous = metadata(name)["configuration"]["numerics"]["viscous"]
        for model in MODEL_STYLES:
            if name.startswith(f"{flow}_{model}") and viscous["gbd_solenoidal_projection"]:
                found.append((viscous["particle_spacing"], model, name))
    return [(name, model) for _, model, name in sorted(found)]


def figure_size(height_cm):
    return (plotting.MAX_FIGURE_WIDTH_CM * plotting.CM, height_cm * plotting.CM)


def panel_label(axis, index, *, right=False):
    axis.text(
        0.96 if right else 0.04,
        0.94,
        f"({chr(97 + index)})",
        transform=axis.transAxes,
        ha="right" if right else "left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2, "alpha": 0.8},
        zorder=5,
    )


def shared_legend(fig, handles, labels, *, bottom=0.02, ncol=2):
    return fig.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        bbox_to_anchor=(0.5, bottom),
        ncol=ncol,
        frameon=True,
        fancybox=True,
        borderaxespad=0,
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.0,
        labelspacing=0.25,
    )


def save(fig, name):
    path = CASE_DIR / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plotting.export_figure(fig, path, figure_format="png")
