"""Lesions from the pre / post sweep: align the two clips, then the damage map, the volumes, a
figure and an interactive page (funcs/lesions.py).

Edit the parameters, comment out the steps not wanted, and run. Both clips must be linked to their
sweep runs first (tools/link_clips.py). Nothing is written over an existing file.

    ~/.venvs/vpets_in_vitro/bin/python tools/lesion_volume.py

The pre and post clips are found from their sweep runs' ``clip`` attr (arm.lesion_sweep). The
commented block redoes 2026-12-06 into a separate folder.
"""

import glob
import os
import sys

import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from funcs import imaging, lesions, targets  # noqa: E402

DAY         = "/Volumes/T7/VPETS_motion/10Dec26"    # the day's folder (run_motion.py SAVE_ROOT/<ddMonyy>)
PRE         = os.path.join(DAY, "sweep_site2_pre_a000_*.h5")    # the pre sweep's run file (glob, one match) or its clip's .mp4
POST        = os.path.join(DAY, "sweep_site2_post_a000_*.h5")   # the post sweep's, likewise
LINK_DIR    = None                                    # where the clips' link files are; None: next to each clip
OUT_DIR     = os.path.join(DAY, "lesions")
ROI         = None                                    # (x0, y0, x1, y1) px correlated for the shift, away from the lesions; None: whole frame
THR         = 15.0                                    # grey levels, damage threshold
LESIONS     = [                                       # probe lateral (mm, image right +), name, label
  (-30.0, "Uncompensated",                 "119 s"),
  (0.0,   "Compensated\n(thresholded)",    "253 s"),
  (30.0,  "Gated",                         "684 s"),
  (60.0,  "Compensated\n(always nearest)", "114 s"),
]
BREATH_RUNS = sorted(glob.glob(os.path.join(DAY, "image_*.h5")))   # imaging runs: the breath on the page; [] hides it

# 2026-12-06 check (pre2 vs post: shift -0.024 mm; 1.53, 1.39, 1.23, 1.34 cm^3 at 15), uncomment:
# DAY         = "/Volumes/T7/VPETS_motion/06Dec26"
# PRE         = os.path.join(DAY, "ge_scanpre2", "000_scanpre2.mp4")
# POST        = os.path.join(DAY, "ge_scanpost", "000_scanpost.mp4")
# LINK_DIR    = os.path.join(DAY, "migration_check")
# OUT_DIR     = os.path.join(DAY, "migration_check")
# BREATH_RUNS = sorted(glob.glob(os.path.join(DAY, "s2_site1_a*_resp-r1-9bc80b16_armonly_*.h5")))

ALIGNED     = os.path.join(OUT_DIR, "pre__post.aligned.npz")
DAMAGE      = os.path.join(OUT_DIR, "damage_pre_post.npz")


def clip_of(spec: str) -> str:
    """The clip mp4 itself, or the clip named by the one run file matching a glob."""
    if spec.endswith(".mp4"):
        return spec
    hits = glob.glob(spec)
    if len(hits) != 1:
        raise FileNotFoundError(f"{spec}: {len(hits)} run files match")
    return imaging.run_clip_mp4(hits[0])

if __name__ == "__main__":
    # 1. slice positions of both clips and the pre / post alignment
    pre, post = clip_of(PRE), clip_of(POST)
    al = lesions.align(pre, post, ALIGNED, ROI, LINK_DIR)
    for name, tab in (("pre", al["tab_pre"]), ("post", al["tab_post"])):
        lesions.write_scan_table(tab, os.path.join(OUT_DIR, f"{name}.scan.csv"))
        print(f"{name}: {tab['in_sweep'].sum()} frames in the sweep, {tab['slice_spacing_mm']:.3f} mm apart, position "
              f"uncertain by up to {tab['position_uncertainty_mm']:.2f} mm (clock offset {tab['offset_s']:+.3f} s)")
    print(f"post shifted {al['shift_mm']:+.3f} mm (NCC {al['ncc_zero']:.3f} -> {al['ncc_opt']:.3f}"
          f"{', AT THE SEARCH EDGE' if al['at_edge'] else ''}); {al['n_slices']} slices; wrote {ALIGNED}")

    # 2. damage map from the aligned stack, cached (or load an earlier cache instead)
    vol = lesions.damage_volume(ALIGNED, imaging.read_clip(post)["geometry"])
    lesions.save_damage(vol, DAMAGE)
    # vol = lesions.load_damage(DAMAGE)

    # 3. volumes, figure, page
    found = []
    for lat, name, label in LESIONS:
        L = {**lesions.find_lesion(vol, lat, THR), "lat_mm": lat, "name": name, "label": label}
        e = L["extent_mm"]
        print(f"{name.replace(chr(10), ' '):32s} {L['volume_cm3']:.2f} cm^3; y {e['y'][0]:+.1f} .. {e['y'][1]:+.1f} mm, "
              f"z {e['z'][0]:+.1f} .. {e['z'][1]:+.1f} mm")
        found.append(L)
    fig = lesions.lesion_figure(vol, found, "Lesions from the pre / post B-mode sweep")
    fig.savefig(open(os.path.join(OUT_DIR, "lesions.png"), "xb"), format="png", dpi=130, facecolor=fig.get_facecolor())
    breath = targets.arm_displacement(BREATH_RUNS)["d_mm"] if BREATH_RUNS else None
    print("wrote", lesions.write_viewer(vol, found, os.path.join(OUT_DIR, "lesions_viewer.html"),
                                        "Lesions from the pre / post B-mode sweep", THR, breath))
    plt.show()
