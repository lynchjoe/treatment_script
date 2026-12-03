"""Event lists per acquisition mode (decisions REVISION 2).

- live: the VPETS interrogation pulse alone (the boards compute the norms).
- raw: the interrogation pulse plus the speckle-tracking events (common/speckle_events.py).

``full_event_list`` (interrogation + speckle unless RECORD_SPECKLE_EVENTS is False) is kept
for the experiment scripts written before the modes existed.
"""
import warnings

from common import array_io
from common import config as C

RECORD_SPECKLE_EVENTS = True   # False: interrogation pulse only (full_event_list and raw mode)
from common import settings as _settings  # noqa: E402  (run_vpets.py overrides)
_settings.apply(globals(), "common.events")



def full_event_list(prf_hz, speckle=None):
    """Ordered events of one iteration at this PRF. speckle=None -> RECORD_SPECKLE_EVENTS."""
    events = [array_io.interrogation_event()]
    if RECORD_SPECKLE_EVENTS if speckle is None else speckle:
        try:
            from common import speckle_events
        except ImportError:
            warnings.warn("common/speckle_events.py missing: recording the interrogation pulse only")
        else:
            events += speckle_events.build(prf_hz)
    return events


def event_list(prf_hz: float, mode: str, speckle: bool | None = None) -> list:
    """Events of one iteration for an acquisition mode.

    :param prf_hz: iteration rate, Hz
    :type prf_hz: float
    :param mode: "live" (interrogation only) or "raw" (interrogation + speckle events)
    :type mode: str
    :param speckle: raw mode only: override RECORD_SPECKLE_EVENTS
    :type speckle: bool or None
    :returns: events
    :rtype: list of array_io.EventSpec
    """
    if mode == C.MODE_LIVE:
        return [array_io.interrogation_event()]
    if mode == C.MODE_RAW:
        return full_event_list(prf_hz, speckle)
    raise ValueError(f"mode {mode!r} not in {C.MODES}")


def rates(mode: str) -> tuple:
    """:param mode: "live" or "raw"
    :type mode: str
    :returns: config.LIVE_PRFS_HZ or config.RAW_PRFS_HZ
    :rtype: tuple of float
    """
    return {C.MODE_LIVE: C.LIVE_PRFS_HZ, C.MODE_RAW: C.RAW_PRFS_HZ}[mode]
