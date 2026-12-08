"""Draw the model diagram: media/model_diagram.png and .svg.

Needs only matplotlib and the files fetch_examples.py wrote into media/examples/.
Everything is placed by hand in inches (1 unit on the axes = 1 inch of figure), so moving a
column means changing one number in the "layout" block.

  python media/draw_model_diagram.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "examples")

# ---------------------------------------------------------------- colours and text styles
INK, INK2 = "#191919", "#666666"            # main text, secondary text
LINE, HAIR, PANEL = "#8a8a8a", "#c2c2c2", "#f4f4f4"
PLANE_COLOUR = {"Sagittal": "#257de0", "Coronal": "#f47230", "Axial": "#00b894"}


def tint(hex_colour, amount):
    """Mix a colour toward white. amount = 0 keeps it, 1 gives white."""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * amount) for c in (r, g, b))


plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"       # keep text as text in the SVG

# ---------------------------------------------------------------- layout (inches)
H = 10.8                                    # the width W follows from the columns, see below
TILE, TILE_GAP, N_TILES = 0.86, 0.05, 5
ROW_PITCH, GROUP_GAP = 1.12, 0.20           # distance between rows; extra space between planes
ROWS_TOP = H - 2.45                         # top edge of the first row of images

X_IMG = 1.95
X_IMG_END = X_IMG + N_TILES * TILE + (N_TILES - 1) * TILE_GAP
X_ENC = (X_IMG_END + 0.55, X_IMG_END + 0.55 + 1.45)       # slice encoder panel
X_LSTM = (X_ENC[1] + 0.85, X_ENC[1] + 0.85 + 1.60)        # LSTM panel
X_ATT = (X_LSTM[1] + 0.85, X_LSTM[1] + 0.85 + 2.10)       # attention panel
X_CAT = (X_ATT[1] + 1.25, X_ATT[1] + 1.25 + 0.46)         # concatenated vector
X_HEAD = (X_CAT[1] + 1.00, X_CAT[1] + 1.00 + 1.30)        # linear layer
X_OUT = X_HEAD[1] + 0.60                                  # left edge of the outputs
W = X_OUT + 3.10                                        # room for the twelve labelled bars
SEG_H = 0.56                                              # height of one slot in the concatenated vector


def main():
    with open(os.path.join(EX, "examples.json")) as f:
        meta = json.load(f)
    series = meta["series"]

    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])

    def text(x, y, s, size=9, colour=INK, weight="normal", ha="center", va="center", **kw):
        return ax.text(x, y, s, fontsize=size, color=colour, fontweight=weight, ha=ha, va=va, **kw)

    def arrow(p, q, colour=LINE, width=1.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=width, color=colour,
                                     shrinkA=0, shrinkB=0, zorder=3))

    def panel(x0, x1, y0, y1):
        """Grey box behind a module that is shared by all series."""
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.10",
                                    fc=PANEL, ec=HAIR, lw=0.8, zorder=1))

    def header(x, number, title, lines):
        """Numbered column heading with one or two lines of explanation under it."""
        text(x, H - 1.42, f"{number}  {title}", size=11.5, weight="bold")
        text(x, H - 1.69, lines, size=8.6, colour=INK2, va="top", linespacing=1.35)

    # row centres, top to bottom; a little extra space where the plane changes
    y_rows, y = [], ROWS_TOP - TILE / 2
    for i, s in enumerate(series):
        if i and s["plane"] != series[i - 1]["plane"]:
            y -= GROUP_GAP
        y_rows.append(y)
        y -= ROW_PITCH
    y_top, y_bot = y_rows[0] + TILE / 2 + 0.14, y_rows[-1] - TILE / 2 - 0.14
    y_mid = (y_top + y_bot) / 2

    # ------------------------------------------------------------ title
    text(0.35, H - 0.45, "Study model: six MRI series in, twelve findings out", size=17, weight="bold", ha="left")
    text(0.35, H - 0.80, "RSNA knee MRI, the submitted 384 px model (leaderboard 0.924 public, 0.914 private). "
         "Example: one training study, a right knee.", size=10, colour=INK2, ha="left")

    # ------------------------------------------------------------ headers
    header((X_IMG + X_IMG_END) / 2, "1", "Series of slices",
           "up to 30 slices per series, 384 × 384 px\n(5 of them shown, with their slice number)")
    header(sum(X_ENC) / 2, "2", "Slice encoder", "ConvNeXt-Tiny, fine-tuned\nslice + 2 neighbours → 768")
    header(sum(X_LSTM) / 2, "3", "Bidirectional LSTM", "reads the slices in order\n256 units each way → 512")
    header(sum(X_ATT) / 2, "4", "Attention pooling", "score per slice → softmax\n→ weighted sum of the LSTM outputs")
    header(sum(X_CAT) / 2, "5", "Concatenation", "six slots,\nfixed order")
    header(sum(X_HEAD) / 2, "6", "Linear layer", "one layer for\nall 12 findings")
    header(X_OUT + 1.45, "7", "Twelve findings", "probability for this study\n(mean of the 5 fold models)")

    # ------------------------------------------------------------ shared modules (grey panels)
    for x0, x1 in (X_ENC, X_LSTM, X_ATT):
        panel(x0, x1, y_bot, y_top)

    att_max = max(max(s["attention"]) for s in series)     # one scale for all rows, so rows can be compared
    cat_top = y_mid + 3 * SEG_H                            # the six slots are stacked around the middle

    for i, (s, yc) in enumerate(zip(series, y_rows)):
        full = PLANE_COLOUR[s["plane"]]
        # fluid-sensitive series get the plane's colour, the other series of the plane a lighter version
        colour = full if s["fluid_sensitive"] else tint(full, 0.50)
        soft = tint(full, 0.78)

        # --- row label
        text(X_IMG - 0.22, yc + 0.20, s["plane"], size=11, weight="bold", ha="right")
        text(X_IMG - 0.22, yc - 0.03, "fluid-sensitive" if s["fluid_sensitive"] else "not fluid-sensitive",
             size=8.6, colour=INK2, ha="right")
        text(X_IMG - 0.22, yc - 0.24, f"{s['n_valid']} slices", size=8.6, colour=INK2, ha="right")
        ax.add_patch(Rectangle((X_IMG - 0.12, yc - TILE / 2), 0.055, TILE, fc=colour, ec="none"))

        # --- 1. the slices
        for k, idx in enumerate(s["shown"][:N_TILES]):
            x0 = X_IMG + k * (TILE + TILE_GAP)
            img = mpimg.imread(os.path.join(EX, f"{s['type']}_{idx:02d}.png"))
            im = ax.imshow(img, extent=(x0, x0 + TILE, yc - TILE / 2, yc + TILE / 2), cmap="gray", vmin=0, vmax=1,
                           interpolation="lanczos", zorder=2)
            clip = FancyBboxPatch((x0, yc - TILE / 2), TILE, TILE, boxstyle="round,pad=0,rounding_size=0.05",
                                  transform=ax.transData, fc="none", ec="none")
            ax.add_patch(clip)
            im.set_clip_path(clip)
            text(x0 + 0.05, yc - TILE / 2 + 0.045, str(idx + 1), size=6.5, colour="white", ha="left", va="bottom",
                 zorder=4, bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
        arrow((X_IMG_END + 0.08, yc), (X_ENC[0], yc))

        # --- 2. encoder: a funnel, many pixels in, 768 numbers out
        a, b = X_ENC[0] + 0.30, X_ENC[1] - 0.30
        ax.add_patch(Polygon([(a, yc + 0.33), (b, yc + 0.13), (b, yc - 0.13), (a, yc - 0.33)], closed=True,
                             fc=soft, ec=full, lw=1.0, zorder=2, joinstyle="round"))
        arrow((X_ENC[1], yc), (X_LSTM[0], yc))

        # --- 3. LSTM: a chain of cells that pass information in both directions
        n_cells, cell = 5, 0.17
        xs = [X_LSTM[0] + 0.28 + j * (X_LSTM[1] - X_LSTM[0] - 0.56 - cell) / (n_cells - 1) for j in range(n_cells)]
        for j, xc in enumerate(xs):
            ax.add_patch(FancyBboxPatch((xc, yc - cell / 2), cell, cell, boxstyle="round,pad=0,rounding_size=0.035",
                                        fc=soft, ec=full, lw=1.0, zorder=2))
            if j:
                ax.add_patch(FancyArrowPatch((xs[j - 1] + cell + 0.015, yc), (xc - 0.015, yc), arrowstyle="<|-|>",
                                             mutation_scale=4.5, lw=0.7, color=full, shrinkA=0, shrinkB=0, zorder=2))
        arrow((X_LSTM[1], yc), (X_ATT[0], yc))

        # --- 4. attention: the weight every slice got from the submitted model
        bx0, bw, bh = X_ATT[0] + 0.22, X_ATT[1] - X_ATT[0] - 0.44, 0.62
        slot = bw / 30
        base = yc - bh / 2
        ax.plot([bx0, bx0 + bw], [base, base], color=HAIR, lw=0.8, zorder=2)
        for j, wgt in enumerate(s["attention"]):
            ax.add_patch(Rectangle((bx0 + j * slot + slot * 0.14, base), slot * 0.72, bh * wgt / att_max,
                                   fc=full, ec="none", zorder=3))
        top = max(range(len(s["attention"])), key=lambda j: s["attention"][j])
        text(bx0 + (top + 0.5) * slot, base + bh * s["attention"][top] / att_max + 0.035,
             f"{s['attention'][top]:.2f}", size=6.8, colour=INK2, va="bottom")
        if s["n_valid"] < 30:      # shorter series: the empty positions are padding and get weight 0
            text(bx0 + (s["n_valid"] + 30) / 2 * slot, base + 0.09, "padding: 0", size=6.8, colour=INK2)

        # --- 5. the pooled vector goes into this series type's slot
        seg_y = cat_top - (i + 1) * SEG_H
        arrow((X_ATT[1], yc), (X_CAT[0] - 0.05, seg_y + SEG_H / 2))
        ax.add_patch(Rectangle((X_CAT[0], seg_y), X_CAT[1] - X_CAT[0], SEG_H, fc=colour, ec="white", lw=1.5, zorder=2))
        text(sum(X_CAT) / 2, seg_y + SEG_H / 2, "512", size=8, weight="bold",
             colour="white" if s["fluid_sensitive"] else INK, zorder=3)

    # sizes of what flows along the arrows, written once above the first row
    for x, label in ((X_ENC[1] + X_LSTM[0], "30 × 768"), (X_LSTM[1] + X_ATT[0], "30 × 512")):
        text(x / 2, y_rows[0] + 0.13, label, size=8, colour=INK2)
    text(X_ATT[1] + 0.33, y_rows[0] + 0.13, "512", size=8, colour=INK2)
    text(sum(X_CAT) / 2, cat_top - 6 * SEG_H - 0.20, "6 × 512 = 3,072", size=8.6, colour=INK2)

    # ------------------------------------------------------------ 6. linear layer
    hy0, hy1 = y_mid - 1.05, y_mid + 1.05
    arrow((X_CAT[1] + 0.06, y_mid), (X_HEAD[0], y_mid))
    panel(X_HEAD[0], X_HEAD[1], hy0, hy1)
    hx = sum(X_HEAD) / 2
    text(hx, y_mid + 0.66, "dropout 0.3", size=9, colour=INK2)
    text(hx, y_mid + 0.22, "Linear", size=12, weight="bold")
    text(hx, y_mid - 0.10, "3,072 → 12", size=9.5)
    text(hx, y_mid - 0.66, "sigmoid", size=9, colour=INK2)
    arrow((X_HEAD[1], y_mid), (X_OUT - 0.10, y_mid))

    # ------------------------------------------------------------ 7. the twelve outputs
    pitch, bar_w, bar_h = 0.40, 1.15, 0.15
    lab_x = X_OUT + 1.22                                   # labels end here, bars start just after
    for j, (name, p) in enumerate(zip(meta["labels"], meta["probabilities"])):
        yy = y_mid + (5.5 - j) * pitch
        text(lab_x, yy, name, size=9, ha="right")
        ax.add_patch(FancyBboxPatch((lab_x + 0.12, yy - bar_h / 2), bar_w, bar_h, fc="#ececec", ec="none",
                                    boxstyle="round,pad=0,rounding_size=0.03", zorder=2))
        ax.add_patch(FancyBboxPatch((lab_x + 0.12, yy - bar_h / 2), max(bar_w * p, 0.06), bar_h, fc="#3d3d3d", ec="none",
                                    boxstyle="round,pad=0,rounding_size=0.03", zorder=3))
        text(lab_x + 0.12 + bar_w + 0.08, yy, f"{p:.2f}", size=8.6, colour=INK2, ha="left")

    # ------------------------------------------------------------ notes
    notes = [
        "Grey boxes are shared modules: the same encoder, LSTM and attention weights process every series, one series at a time.",
        "Step 4 shows the weight each slice received (bars sum to 1 per series; same scale in every row; highest value labelled).",
        "Step 5: a study without one of the six series types gets a learned placeholder vector in that slot; "
        "two series of the same type are averaged.",
    ]
    for k, line in enumerate(notes):
        text(0.35, 0.98 - k * 0.27, line, size=8.8, colour=INK2, ha="left")

    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    for ext, kw in (("png", dict(dpi=200)), ("svg", dict(dpi=200))):
        fig.savefig(os.path.join(HERE, f"model_diagram.{ext}"), facecolor="white", **kw)
    print("wrote", os.path.join(HERE, "model_diagram.png"), "and .svg")


if __name__ == "__main__":
    main()
