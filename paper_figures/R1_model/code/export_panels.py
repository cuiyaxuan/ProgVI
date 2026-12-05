"""Export every panel of the main figures (Fig 1-7) as a separate file.

Each main-figure script is run unchanged; the finished figure is kept in memory and,
for each panel, only that panel's axes (and the figure-level text that belongs to it)
are left visible before saving with a tight bounding box. Panels therefore look exactly
as in the main figure, but are no longer cut or overlapped by their neighbours.
Panel letters are not included, so the panels can be lettered again after re-layout.

Usage (from R1_model/code):  python export_panels.py          -> writes ../../<Rx>/figures/panels/
       or:                   python export_panels.py <paper folder>
Re-run after changing any make_figN.py; edit FIGS below if a figure gains or loses axes.
"""
import importlib.util
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", ".."))

# folder, script, function, figure number, panels {letter: axes indices}, figure-level texts {text: letter}
FIGS = [
    ("R1_model", "make_fig1.py", "fig1", 1, {"a": [0], "b": [1, 2], "c": [3]}, {}),
    ("R2_tau", "make_fig2.py", "fig2", 2, {"a": [0], "b": [1], "c": [2], "d": [3]}, {}),
    ("R3_atlas", "make_fig3.py", "fig3", 3, {"a": [0], "b": [2, 3], "c": [1]}, {}),
    ("R4_axes", "make_fig4.py", "fig4", 4, {"a": [0], "b": [1], "c": [2]}, {"Two-axis donor-level test": "a"}),
    ("R5_spatial", "make_fig5.py", "fig5", 5, {"a": [0], "b": [1], "c": [2], "d": [3]}, {}),
    ("R6_rosmap", "make_fig6.py", "fig6", 6, {"a": [0], "b": [1], "c": [2], "d": [3, 4, 5]}, {}),
    ("R7_benchmark", "make_fig7.py", "fig7", 7, {"a": [0], "b": [1], "c": [2], "d": [3]}, {}),
]

_savefig, _close = Figure.savefig, plt.close


def build(path, fn):
    """Run the original script's figure function, keeping the figure instead of saving it."""
    Figure.savefig = lambda self, *a, **k: None
    plt.close = lambda *a, **k: None
    try:
        spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        before = set(plt.get_fignums())
        getattr(mod, fn)()
        new = [n for n in plt.get_fignums() if n not in before]
        return plt.figure(new[-1] if new else plt.get_fignums()[-1])
    finally:
        Figure.savefig, plt.close = _savefig, _close


def is_letter(t):
    s = t.get_text().strip()
    return len(s) == 1 and s.isalpha() and s.islower()


def save(fig, base):
    for ext in ("pdf", "svg", "png"):
        _savefig(fig, f"{base}.{ext}", dpi=450, bbox_inches="tight", pad_inches=0.03, facecolor="white")


def main():
    for folder, script, fn, num, panels, texts in FIGS:
        fig = build(os.path.join(ROOT, folder, "code", script), fn)
        out = os.path.join(ROOT, folder, "figures", "panels")
        os.makedirs(out, exist_ok=True)
        axes = list(fig.axes)
        assigned = {i for v in panels.values() for i in v}
        if assigned != set(range(len(axes))):
            raise SystemExit(f"Fig{num}: axes {sorted(set(range(len(axes))) - assigned)} not assigned to a panel")
        ftexts = list(fig.texts)
        legends = list(fig.legends)
        for letter, idx in panels.items():
            for i, ax in enumerate(axes):
                ax.set_visible(i in idx)
            for t in ftexts:
                t.set_visible(not is_letter(t) and texts.get(t.get_text()) == letter)
            for lg in legends:
                lg.set_visible(False)
            save(fig, os.path.join(out, f"Fig{num}_{letter}"))
            print(f"Fig{num}_{letter}")
        if legends:  # shared figure legend, exported on its own
            for ax in axes:
                ax.set_visible(False)
            for t in ftexts:
                t.set_visible(False)
            for lg in legends:
                lg.set_visible(True)
            save(fig, os.path.join(out, f"Fig{num}_legend"))
            print(f"Fig{num}_legend")
        _close(fig)


if __name__ == "__main__":
    main()
