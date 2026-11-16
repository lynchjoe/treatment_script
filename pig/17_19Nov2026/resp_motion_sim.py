"""Simulated respiratory motion on the Velmex stage, for bench-testing gating.

Cycles one stage axis between its starting position and a fixed offset from it:
out by STROKE, hold, back to the start, hold, repeat until Ctrl-C. Run it in its
own terminal alongside the treatment script; it does not talk to the array.

The VXM is open loop (labModules/motor/velmex.py:76), so positions are step
counts, and each stroke takes STROKE / SPEED seconds on top of the holds.
"""

import time

import numpy as np

from labModules.motor import Velmex, connect

AXIS          = 'z'     # stage axis that is "up" on this rig
STROKE        = 10.0    # mm, signed displacement from the start position
SPEED         = 15.0    # mm/s, traverse speed (Velmex.DEFAULT_SPEED; ceiling 38.1)

HOLD_OUT      = 2.0     # s, pause at start + STROKE
HOLD_START    = 0.1     # s, pause back at the start position

LIMIT_MARGIN  = 0.5     # mm, slack on the soft envelope around the stroke


def run_cycles(motor: Velmex, start: np.ndarray, out: np.ndarray) -> None:
    """Move between `start` and `out` forever, holding at each end.

    Targets are absolute, so step rounding does not accumulate over cycles.
    Returns only by exception; Ctrl-C mid-move is halted by the driver
    (velmex.py:228) before the KeyboardInterrupt propagates.

    :param motor: connected stage
    :param start: position to return to
    :type start: (3,) float, mm, work coordinates
    :param out: far end of the stroke
    :type out: (3,) float, mm, work coordinates
    :returns: never
    """
    n_cycle = 0
    while True:
        motor.mabs(*out)
        time.sleep(HOLD_OUT)
        motor.mabs(*start)
        time.sleep(HOLD_START)
        n_cycle += 1
        print(f"cycle {n_cycle}", end="\r")


def main() -> None:
    """Connect, bound the travel to the stroke, and cycle until Ctrl-C.

    The soft envelope is set from the starting position before the first move,
    so a wrong sign or axis is refused beyond STROKE rather than run to a switch.
    On Ctrl-C the stage stops where it is; it is not driven back to the start.
    """
    axis_idx = 'xyz'.index(AXIS)
    with connect(prefer=Velmex, speed=SPEED) as motor:
        start = motor.getPos()  # (3,) mm
        out = start.copy()      # (3,) mm
        out[axis_idx] += STROKE

        lo, hi = sorted((0.0, STROKE))
        motor.setTravelLimits(AXIS, lo - LIMIT_MARGIN, hi + LIMIT_MARGIN, frame='current')

        t_cycle = 2 * abs(STROKE) / SPEED + HOLD_OUT + HOLD_START  # s
        print(f"start {start} mm -> out {out} mm, ~{t_cycle:.1f} s per cycle. Ctrl-C to stop.")
        try:
            run_cycles(motor, start, out)
        except KeyboardInterrupt:
            print(f"\nstopped at {motor.getPos()} mm (start was {start} mm)")


if __name__ == "__main__":
    main()
