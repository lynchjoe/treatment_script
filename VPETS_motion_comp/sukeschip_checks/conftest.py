"""Run these checks against a sukesChip checkout: $SUKESCHIP, default ~/research/sukesChip.

Puts $SUKESCHIP (for ``histotripsy`` and ``tests.fakeboard``) and $SUKESCHIP/tests (for
``_fakelink``, ``golden_util``, ``test_hil_fakeboard``) first on sys.path, then loads
sukesChip's tests/conftest.py into this module, so its environment settings, hooks and
autouse fixtures apply here exactly as they do in sukesChip's own suite.
"""
import importlib.util
import os
import pathlib
import sys

SUKESCHIP = pathlib.Path(os.environ.get("SUKESCHIP", "~/research/sukesChip")).expanduser().resolve()
os.environ["SUKESCHIP"] = str(SUKESCHIP)
sys.path[:0] = [str(SUKESCHIP), str(SUKESCHIP / "tests")]

_spec = importlib.util.spec_from_file_location("_sukeschip_tests_conftest", SUKESCHIP / "tests" / "conftest.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})
