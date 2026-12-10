"""Build a site's compensation targets from pigMotion exports and check them against the arm.

Edit the parameters and run. The clips the exports used must be linked first (tools/link_clips.py).
Writes ``<SITE>_targets.json`` (the file the compensated runs read), ``<SITE>_arm_check.json`` and
``<SITE>_arm_check.png`` into OUT_DIR; never over an existing file. The probe geometry is stated in
funcs/targets.py (X_POSITIVE, FLIP_Y, FOCUS_DEPTH_MM).

    ~/.venvs/vpets_in_vitro/bin/python tools/make_targets.py

The commented block rebuilds the midpoint targets of 2026-12-06 for comparison with
DAY/targets_midpoint/site2_targets.json and arm_check_midpoint/.
"""

import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from funcs import targets  # noqa: E402

DAY      = "/Volumes/T7/VPETS_motion/10Dec26"       # the day's folder (run_motion.py SAVE_ROOT/<ddMonyy>)
SITE     = "site2"                                    # the targets are site-independent: home is the focus
CSVS     = [os.path.join(DAY, "imager_loop.csv")]     # pigMotion exports of the same clips; several = their midpoint
LINK_DIR = None                                       # where the clips' link files are; None: next to each clip
OUT_DIR  = DAY

# 2026-12-06 check (used: 1.594 mm RMS, 3.021 mm max), uncomment:
# DAY      = "/Volumes/T7/VPETS_motion/06Dec26"
# CSVS     = [os.path.join(DAY, "06Dec26_imager_loop_yflip.csv"), os.path.join(DAY, "06Dec26_imager_loop_2.csv")]
# LINK_DIR = os.path.join(DAY, "migration_check")
# OUT_DIR  = os.path.join(DAY, "migration_check")

if __name__ == "__main__":
    tg = targets.build_targets(SITE, CSVS, LINK_DIR)
    print(f"targets: {len(tg['phase'])} phases, peak {abs(tg['target_A_m']).max(0) * 1e3} mm per axis, "
          f"segmentations differ by {tg['spread_rms_mm']:.3f} mm RMS")
    print("wrote", targets.write_json(tg, os.path.join(OUT_DIR, f"{SITE}_targets.json")))

    chk = targets.arm_check(tg)
    print(f"as used against the arm ({chk['n_breaths']} breaths): {chk['rms_mm']:.3f} mm RMS, max {chk['max_mm']:.3f} mm, "
          f"per axis {chk['rms_axis_mm'].round(3)} mm")
    for e in chk["exports"]:
        print(f"  {os.path.basename(e['csv'])} alone: {e['rms_mm']:.3f} mm RMS, max {e['max_mm']:.3f} mm")
    for w in chk["warnings"]:
        print("WARNING", w)
    print("wrote", targets.write_json(chk, os.path.join(OUT_DIR, f"{SITE}_arm_check.json")))
    fig = targets.arm_check_figure(chk)
    fig.savefig(open(os.path.join(OUT_DIR, f"{SITE}_arm_check.png"), "xb"), format="png", dpi=110)
    plt.show()
