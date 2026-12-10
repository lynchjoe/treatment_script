"""Link GE clips to the arm runs they were recorded during.

Edit the parameters and run. Each (clip, run) pair writes ``<stem>.link.json`` into OUT_DIR
(funcs/imaging.py, link_clip); a refused pair is printed and the rest go on. Every imaging and sweep
run of the day (arm.image_breath ``image_<site>_a<angle>_<HHMMSS>.h5``, arm.lesion_sweep
``sweep_<site>_<label>_a<angle>_<HHMMSS>.h5``) names its own clip in its ``clip`` attr, so the pairs
are found from the run files. Each run names the clock-offset files measured around its clip; a run
without them (2026-12-06) uses every ``clock_offset_*.json`` in its folder, interpolated in time.

    ~/.venvs/vpets_in_vitro/bin/python tools/link_clips.py
"""

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from funcs import imaging  # noqa: E402

DAY     = "/Volumes/T7/VPETS_motion/10Dec26"         # the day's folder (run_motion.py SAVE_ROOT/<ddMonyy>)
OUT_DIR = None                                       # None: each link file next to its clip
RUNS    = sorted(glob.glob(os.path.join(DAY, "image_*.h5")) + glob.glob(os.path.join(DAY, "sweep_*.h5")))
PAIRS   = None                                       # (clip mp4, run) pairs; None: from each run's clip attr

# 2026-12-06 check (VPETS_motion_comp files have no clip attr: pairs by hand), uncomment:
# DAY     = "/Volumes/T7/VPETS_motion/06Dec26"
# OUT_DIR = os.path.join(DAY, "migration_check")
# PAIRS   = [(os.path.join(DAY, c), glob.glob(os.path.join(DAY, r))[0]) for c, r in (
#   ("ge_site1/000_site1.mp4",       "s2_site1_a000_resp-r1-9bc80b16_armonly_*.h5"),
#   ("ge_site1/045_site1.mp4",       "s2_site1_a045_resp-r1-9bc80b16_armonly_*.h5"),
#   ("ge_site1/090_site1.mp4",       "s2_site1_a090_resp-r1-9bc80b16_armonly_*.h5"),
#   ("ge_site1/135_site1.mp4",       "s2_site1_a135_resp-r1-9bc80b16_armonly_*.h5"),
#   ("ge_scanpre2/000_scanpre2.mp4", "scan_site2_pre2_a000_*_154857.h5"),
#   ("ge_scanpost/000_scanpost.mp4", "scan_site2_post_a000_*_170125.h5"))]


if __name__ == "__main__":
    if PAIRS is None:
        PAIRS = []
        for run in RUNS:
            try:
                PAIRS.append((imaging.run_clip_mp4(run), run))
            except (ValueError, FileNotFoundError) as exc:
                print(f"NO CLIP {os.path.basename(run)}: {exc}")
    for clip, run in PAIRS:
        try:
            rec = imaging.link_clip(clip, run, OUT_DIR)
        except (ValueError, FileExistsError, FileNotFoundError) as exc:
            print(f"REFUSED {os.path.basename(clip)}: {exc}")
            continue
        print(f"{os.path.basename(clip)} -> {rec['arm_run']}: offset {rec['clock']['offset_s']:+.3f} s, "
              f"{rec['arm_link']['placement']}")
