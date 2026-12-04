"""common.config locates sukesChip and armctl through the packages this interpreter imports."""

import os

import histotripsy

from common import config as C


def test_element_table_is_the_imported_histotripsy():
    pkg = os.path.dirname(os.path.realpath(histotripsy.__file__))
    assert C.HISTOTRIPSY_DIR == pkg and os.path.isfile(C.LIVER_CONFIG_CSV)
    assert os.path.commonpath([C.LIVER_CONFIG_CSV, pkg]) == pkg
    assert os.path.commonpath([pkg, C.SUKESCHIP_REPO]) == C.SUKESCHIP_REPO


def test_checkout_of_and_missing_package(tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "repo" / "src" / "pkg").mkdir(parents=True)
    assert C.checkout_of(str(tmp_path / "repo" / "src" / "pkg")) == str(tmp_path / "repo")
    assert C.package_dir("no_such_package_vpets") is None


def test_placeholder_path_is_not_walked_up(tmp_path, monkeypatch):
    """A package that cannot be imported must not inherit the git record of the working directory."""
    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    assert C.checkout_of("<armctl not importable>") == "<armctl not importable>"
