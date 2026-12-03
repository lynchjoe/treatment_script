"""In vitro setup figure: (a) annotated photograph, (b) side-view schematic with the array frame
and the motions of the three experiments.

The schematic is drawn from nominal dimensions (focal length 14.2 cm, phantom 6 cm thick along
the acoustic axis and 19 cm tall); the phantom's distance from the array is illustrative.
Photo: $VPETS_PAPER_RAW/photos/setup_IMG_6998.jpg (phone picture, EXIF-rotated on load).
"""
import os

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Polygon, Rectangle
from PIL import Image, ImageOps

import paper_style as ps

PHOTO = os.path.join(ps.RAW_DIR, "photos", "setup_IMG_6998.jpg")
CROP = (0.00, 0.045, 0.93, 0.745)          # left, top, right, bottom as fractions of the upright photo

C_WATER = "#DCEBF5"
C_PHANTOM = "#9DB7CF"
C_ARRAY = "#1A1A1A"
C_METAL = "#B9BEC4"
C_EXP = ("#0072B2", "#D55E00", "#009E73")  # experiments 1, 2, 3

# (label, text position, pointed-at position), fractions of the cropped photo, origin top-left
PHOTO_LABELS = (
    ("Robotic arm (UR5)",  (0.66, 0.085), (0.415, 0.10)),
    ("Mounting rod",       (0.62, 0.300), (0.372, 0.365)),
    ("Imaging probe",      (0.80, 0.415), (0.555, 0.640)),
    ("Histotripsy array",  (0.72, 0.930), (0.640, 0.760)),
    ("Gel phantom",        (0.17, 0.900), (0.370, 0.740)),
    ("Degassed water",     (0.15, 0.560), None),
)


def draw_photo(ax):
    img = ImageOps.exif_transpose(Image.open(PHOTO))
    w, h = img.size
    img = img.crop((int(CROP[0] * w), int(CROP[1] * h), int(CROP[2] * w), int(CROP[3] * h)))
    img.thumbnail((2200, 2200))
    ax.imshow(np.asarray(img), extent=(0, 1, 1, 0), aspect=img.size[1] / img.size[0])
    ax.set_axis_off()
    box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9)
    for text, xy_text, xy in PHOTO_LABELS:
        if xy is None:
            ax.text(*xy_text, text, fontsize=ps.TICK_PT, ha="center", va="center", bbox=box)
        else:
            ax.annotate(text, xy=xy, xytext=xy_text, fontsize=ps.TICK_PT, ha="center", va="center", bbox=box,
                        arrowprops=dict(arrowstyle="-", color="white", lw=1.0, shrinkA=0, shrinkB=0,
                                        path_effects=[pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()]))
            ax.plot(*xy, "o", ms=3, mfc="white", mec="black", mew=0.6)


def arrow(ax, p0, p1, color, style="<|-|>", lw=1.0, rad=0.0, scale=7):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=scale, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=6))


def draw_schematic(ax):
    """Side view, cm, array focus at the origin, acoustic axis horizontal, array on the right."""
    R = 14.2                                   # cm, focal length
    half = np.deg2rad(52.0)                    # half-angle of the aperture as drawn
    water_top, tank = 13.5, (-15.5, 21.0, -15.5, 16.5)   # y of the surface; x0, x1, y0, y1

    ax.add_patch(Rectangle((tank[0], tank[2]), tank[1] - tank[0], water_top - tank[2], fc=C_WATER, ec="none"))
    ax.plot([tank[0], tank[0], tank[1], tank[1]], [tank[3], tank[2], tank[2], tank[3]], color="#666666", lw=1.2)
    ax.plot([tank[0], tank[1]], [water_top, water_top], color="#7FA8C9", lw=0.8)

    # acoustic field (aperture edges to the focus)
    th = np.linspace(-half, half, 60)
    ax.add_patch(Polygon(np.c_[np.r_[0, R * np.cos(th)], np.r_[0, R * np.sin(th)]], fc="#F2C744", ec="none", alpha=0.22))

    # array bowl, its mount and the coaxial imaging probe
    ax.add_patch(Arc((0, 0), 2 * R + 1.2, 2 * R + 1.2, theta1=-np.rad2deg(half), theta2=np.rad2deg(half),
                     lw=5.5, color=C_ARRAY, capstyle="butt"))
    ax.add_patch(Rectangle((R + 1.2, -1.6), 2.2, 3.2, fc=C_METAL, ec="none"))
    ax.add_patch(Rectangle((R - 1.0, -1.3), 2.6, 2.6, fc="white", ec="#444444", lw=0.6, zorder=5))

    # phantom, rod and the arm's flange
    px0, px1, py0, py1 = -2.7, 3.3, -9.5, 9.5
    ax.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0, fc=C_PHANTOM, ec="#5B7690", lw=0.8, alpha=0.9))
    rod_x = 0.3
    ax.plot([rod_x, rod_x], [py1, 19.0], color="#777777", lw=2.0, solid_capstyle="butt")
    ax.add_patch(Rectangle((rod_x - 3.2, 19.0), 6.4, 1.0, fc="#F4F4F4", ec="#555555", lw=0.6))
    ax.add_patch(Polygon([(rod_x - 2.0, 20.0), (rod_x + 2.0, 20.0), (rod_x - 3.0, 24.5), (rod_x - 7.0, 24.5)],
                         fc=C_METAL, ec="#555555", lw=0.6))

    # focus = fiducial
    ax.add_patch(Circle((0, 0), 0.45, fc="white", ec="black", lw=0.8, zorder=7))
    ax.plot(0, 0, "+", color="black", ms=4, mew=0.7, zorder=8)

    t = dict(fontsize=ps.TICK_PT, va="center")
    ax.text(R + 3.9, 7.0, "Array", ha="center", **t)
    ax.annotate("Imaging\nprobe", xy=(R + 0.6, -1.3), xytext=(R + 3.9, -6.6), fontsize=ps.TICK_PT, ha="center",
                va="center", linespacing=0.95, arrowprops=dict(arrowstyle="-", lw=0.5, color="black", shrinkA=1, shrinkB=0))
    ax.text(-1.4, -4.9, "Gel phantom", ha="center", rotation=90, **t)

    # three rib-proxy rods in the upper part of the phantom, seen end-on (assumed: perpendicular
    # to the page, between the array-facing surface and the focus, 3 cm apart)
    for y in (7.5, 4.5, 1.5):
        ax.add_patch(Circle((px1 - 1.1, y), 0.38, fc="white", ec="#333333", lw=0.7, zorder=6))
    ax.annotate("Rib-proxy\nrods", xy=(px1 - 0.75, 4.5), xytext=(7.9, 6.9), fontsize=ps.TICK_PT, ha="center",
                va="center", linespacing=0.95, arrowprops=dict(arrowstyle="-", lw=0.5, color="black", shrinkA=1, shrinkB=0))
    ax.text(-8.6, 22.3, "Robotic\narm (UR5)", ha="center", linespacing=0.95, **t)
    ax.text(3.4, 16.0, "Rod", ha="left", **t)
    ax.text(15.5, -13.3, "Degassed water", ha="center", color="#3D6E94", **t)
    ax.annotate("Focus and\nfiducial", xy=(0.35, -0.35), xytext=(7.4, -5.2), fontsize=ps.TICK_PT, ha="center",
                va="center", linespacing=0.95, arrowprops=dict(arrowstyle="-", lw=0.5, color="black", shrinkA=1, shrinkB=1))

    # experiment 1: sweeps through home along the axes, and rotation about the acoustic axis
    c1, c2, c3 = C_EXP
    arrow(ax, (-9.9, 3.2), (-4.3, 3.2), c1)
    arrow(ax, (-7.1, 0.4), (-7.1, 6.0), c1)
    ax.text(-7.1, 7.3, "1", color=c1, fontweight="bold", ha="center", **t)
    ax.add_patch(Arc((-10.4, -4.2), 2.6, 4.6, theta1=35, theta2=325, color=c1, lw=1.0))
    arrow(ax, (-9.42, -5.42), (-9.25, -5.05), c1, style="-|>", lw=0.8)
    ax.plot([-12.6, -6.6], [-4.2, -4.2], color=c1, lw=0.6, ls=(0, (3, 2)))
    ax.text(-13.4, -2.2, "1", color=c1, fontweight="bold", ha="center", **t)

    # experiment 2: breathing loop of the fiducial (exaggerated)
    th2 = np.linspace(0, 2 * np.pi, 200)
    lx, ly = 1.15 * np.sin(th2 - 0.5) * 0.9, 3.6 * (1 - np.cos(th2)) / 2
    ax.plot(lx - lx[0], ly, color=c2, lw=1.1, zorder=6)
    arrow(ax, (lx[45] - lx[0], ly[45]), (lx[52] - lx[0], ly[52]), c2, style="-|>", lw=0.8)
    ax.text(-1.5, 4.4, "2", color=c2, fontweight="bold", ha="center", **t)

    # experiment 3: tilt of the rod about the focus
    for sgn in (-1, 1):
        ang = np.deg2rad(90 + sgn * 9)
        ax.plot([0, 18.6 * np.cos(ang)], [0, 18.6 * np.sin(ang)], color=c3, lw=0.7, ls=(0, (3, 2)), zorder=4)
    ax.add_patch(Arc((0, 0), 30.5, 30.5, theta1=81, theta2=99, color=c3, lw=1.0))
    arrow(ax, (-2.25, 15.08), (-2.42, 15.05), c3, style="-|>", lw=0.8)
    arrow(ax, (2.25, 15.08), (2.42, 15.05), c3, style="-|>", lw=0.8)
    ax.text(-3.6, 15.4, "3", color=c3, fontweight="bold", ha="center", **t)

    # frames. Array: z along the acoustic axis away from the array, y along the rod, x out of the page.
    # Robot base (session calibration, after the lateral-axis correction): array z = base y,
    # array y = base z, array x = -base x, so base x points into the page.
    L = 2.6
    it = dict(fontsize=ps.LABEL_PT, style="italic", ha="center", va="center")

    def triad(ox, oy, horiz, vert, normal, out_of_page, title):
        arrow(ax, (ox, oy), (ox - L, oy), "black", style="-|>", lw=0.9)
        arrow(ax, (ox, oy), (ox, oy + L), "black", style="-|>", lw=0.9)
        ax.add_patch(Circle((ox, oy), 0.5, fc="white", ec="black", lw=0.8, zorder=7))
        if out_of_page:
            ax.add_patch(Circle((ox, oy), 0.14, fc="black", ec="none", zorder=8))
        else:
            ax.plot(ox, oy, "x", color="black", ms=3.2, mew=0.8, zorder=8)
        ax.text(ox - L - 0.8, oy, horiz, **it)
        ax.text(ox, oy + L + 0.8, vert, **it)
        ax.text(ox + 1.2, oy - 0.8, normal, **it)
        ax.text(ox - 0.4, oy - 2.3, title, fontsize=ps.TICK_PT, ha="center", va="center")

    triad(-10.9, -11.4, "y", "z", "x", False, "Robot base")
    triad(-4.4, -11.4, "z", "y", "x", True, "Array")

    # key to the motions
    kx, ky = 9.0, 23.2
    for i, (c, label) in enumerate(zip(C_EXP, ("Sweeps and rotation", "Breathing loop", "Tilt about the focus"))):
        ax.text(kx, ky - 2.1 * i, str(i + 1), color=c, fontweight="bold", ha="center", **t)
        ax.text(kx + 1.2, ky - 2.1 * i, label, ha="left", **t)

    ax.set_xlim(tank[0] - 1.0, tank[1] + 1.0)
    ax.set_ylim(tank[2] - 1.0, 25.0)
    ax.set_aspect("equal")
    ax.set_axis_off()


def main():
    ps.apply()
    fig = plt.figure(figsize=(ps.DOUBLE_W_IN, 3.55))
    ax_a = fig.add_axes((0.005, 0.01, 0.475, 0.92))
    ax_b = fig.add_axes((0.515, 0.01, 0.48, 0.92))
    draw_photo(ax_a)
    draw_schematic(ax_b)
    fig.text(0.005, 0.955, "(a)", fontsize=ps.LABEL_PT, fontweight="bold")
    fig.text(0.515, 0.955, "(b)", fontsize=ps.LABEL_PT, fontweight="bold")
    os.makedirs(ps.FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ps.FIG_DIR, f"setup_in_vitro.{ext}"), dpi=ps.PNG_DPI)
    print("saved", os.path.join(ps.FIG_DIR, "setup_in_vitro.png"))


if __name__ == "__main__":
    main()
