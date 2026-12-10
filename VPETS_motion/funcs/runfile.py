"""One HDF5 file per run, created exclusively, and the helpers that never overwrite a file.

The layout is written down in README.md ("Run-file layout"); this module is the only writer.

A record survives every way a run can end. The file is created with ``aborted = True`` and
``abort_reason = NOT_CLOSED_REASON``, so a process killed outright (``kill -9``, power) leaves a
file that says it was not closed. A clean ``close()`` writes ``aborted = False`` and
``closed_utc``. Every other ending goes through ``Session.close`` (funcs/session.py), which is
registered with ``atexit`` and so also runs when sukesChip ends the process from inside a Qt
slot (``terminateProgram`` -> ``sys.exit(1)``; a SystemExit raised in a PySide6 slot exits from
C++ and skips every ``finally`` in the script, but not ``atexit``) and when its Ctrl-C handler
exits through ``os._exit`` (it runs the ``atexit`` hooks first, sukesChip
server/arrayServer.py ``__runExitHooks``). That path closes the file with the reason.

Nothing here replaces a file: ``h5py.File(path, "x")`` for run files, and ``write_exclusive``
(temp name, then a hard link, which refuses an existing name) for figures and JSON. ExFAT (the T7
data drive) has no hard links; there the fallback checks the name is free, then renames.
"""

import datetime
import errno
import json
import os
import subprocess
import sys
import time

import h5py
import numpy as np

SCHEMA            = "VPETS_motion/run/1"
NOT_CLOSED_REASON = "not closed (process ended before RunFile.close)"
FRAME_CHUNK_ROWS  = 256                      # rows per HDF5 chunk of an appended table
_NO_HARD_LINKS    = (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM)   # os.link on exFAT: macOS ENOTSUP, Linux EPERM
EXP_DIR           = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def day_dir(save_root: str, when: datetime.datetime | None = None) -> str:
    """The day's data folder, created if missing.

    :param save_root: root of this experiment's data
    :type save_root: str, absolute path
    :param when: date to name it by; None is now
    :type when: datetime.datetime or None
    :returns: ``<save_root>/<ddMonyy>`` (e.g. 10Dec26)
    :rtype: str
    """
    d = os.path.join(save_root, (when or datetime.datetime.now()).strftime("%d%b%y"))
    os.makedirs(d, exist_ok=True)
    return d


def new_path(directory: str, stem: str, ext: str = ".h5") -> str:
    """A file name that does not exist yet: ``<stem>_<HHMMSS><ext>``, then ``_1``, ``_2``...

    :param directory: folder
    :type directory: str
    :param stem: name without time or extension; no "/" or spaces
    :type stem: str
    :param ext: extension with its dot
    :type ext: str
    :returns: path
    :rtype: str
    """
    if any(c in stem for c in "/ "):
        raise ValueError(f"file stem {stem!r} contains '/' or a space")
    base = os.path.join(directory, f"{stem}_{datetime.datetime.now().strftime('%H%M%S')}")
    p, k = base + ext, 1
    while os.path.lexists(p):
        p, k = f"{base}_{k}{ext}", k + 1
    return p


def write_exclusive(path: str, write, binary: bool = True) -> str:
    """Write through ``write(fileobj)`` to a hidden temp name, then give it ``path`` without ever
    replacing an existing file. The final name appears only complete.

    :param path: final name
    :type path: str
    :param write: callable taking the open file object
    :type write: callable
    :param binary: open the temp file "xb" (else "x", text)
    :type binary: bool
    :returns: path
    :rtype: str
    :raises FileExistsError: ``path`` exists
    """
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), f".{os.path.basename(path)}.{os.getpid()}.tmp")
    try:
        with open(tmp, "xb" if binary else "x") as f:
            write(f)
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise
        except OSError as e:
            if e.errno not in _NO_HARD_LINKS:
                raise
            if os.path.lexists(path):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), path) from None
            os.rename(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def save_figure(fig, path: str) -> str:
    """Save a matplotlib figure as PNG, never over an existing file.

    :param fig: figure
    :type fig: matplotlib.figure.Figure
    :param path: .png path
    :type path: str
    :returns: path
    :rtype: str
    """
    return write_exclusive(path, lambda f: fig.savefig(f, format="png", dpi=110))


def save_json(obj: dict, path: str) -> str:
    """Write a JSON record, never over an existing file.

    :param obj: JSON-able dict (numpy values allowed)
    :type obj: dict
    :param path: .json path
    :type path: str
    :returns: path
    :rtype: str
    """
    return write_exclusive(path, lambda f: f.write(json.dumps(obj, indent=1, default=json_default)), binary=False)


def json_default(o: object) -> object:
    """json.dumps fallback for numpy values; anything else becomes its str."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def git_info(repo: str) -> dict:
    """:param repo: repository path
    :type repo: str
    :returns: {"path", "commit", "dirty"}; commit None if git is unavailable (read-only calls)
    :rtype: dict
    """
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain")
    return {"path": repo, "commit": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def _repo_of(module_name: str) -> str:
    """Directory holding a top-level package as this interpreter imports it (sukesChip, armctl)."""
    import importlib.util
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        return ""
    if spec is None or not spec.submodule_search_locations:
        return ""
    return os.path.dirname(os.path.realpath(list(spec.submodule_search_locations)[0]))


def _append(grp: h5py.Group, name: str, data: np.ndarray) -> None:
    """Append rows to a resizable dataset, creating it on first use."""
    data = np.asarray(data)
    if name not in grp:
        grp.create_dataset(name, data=data, maxshape=(None,) + data.shape[1:],
                           chunks=(FRAME_CHUNK_ROWS,) + data.shape[1:])
        return
    ds = grp[name]
    n = ds.shape[0]
    ds.resize(n + len(data), axis=0)
    ds[n:] = data


class RunFile:
    """One run's HDF5 file (layout: README.md). Created exclusively; ``close`` is idempotent.

    :param path: new file path
    :type path: str
    :param kind: "treat", "refs" or "arm"
    :type kind: str
    :param params: run parameters, stored as JSON under ``{kind_key: params}``
    :type params: dict
    :param calibration: calibration dict as used
    :type calibration: dict
    :param channels: stored receive channels (element, xyz_m, board); None for an arm-only run
    :type channels: dict or None
    """

    def __init__(self, path: str, kind: str, params: dict, calibration: dict, channels: dict | None = None) -> None:
        self.path = path
        self.f = h5py.File(path, "x")
        a = self.f.attrs
        a["schema"] = SCHEMA
        a["kind"] = kind
        a["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        a["aborted"] = True
        a["abort_reason"] = NOT_CLOSED_REASON
        a["script"] = os.path.abspath(sys.argv[0])
        a["params"] = json.dumps(params, default=json_default)
        a["git"] = json.dumps({"treatment_script": git_info(os.path.dirname(EXP_DIR)),
                               "sukesChip": git_info(_repo_of("histotripsy")),
                               "armctl": git_info(_repo_of("armctl"))})
        self.f.create_group("calibration").attrs["json"] = json.dumps(calibration)
        if channels is not None:
            g = self.f.create_group("channels")
            for key in ("element", "xyz_m", "board"):
                g[key] = np.asarray(channels[key])
        self.f.create_group("phases", track_order=True)
        self.f.flush()

    @property
    def closed(self) -> bool:
        """:returns: close() has run
        :rtype: bool
        """
        return self.f is None

    def set_json(self, key: str, value) -> None:
        """Root attribute ``key`` = JSON of ``value``.

        :param key: attribute name
        :type key: str
        :param value: JSON-able value (numpy allowed)
        :type value: object
        """
        self.f.attrs[key] = json.dumps(value, default=json_default)
        self.f.flush()

    def phase(self, name: str, role: str, trajectory=None, tcp: np.ndarray | None = None,
              settle: dict | None = None) -> h5py.Group:
        """Create ``phases/<name>`` with its commanded path.

        :param name: phase name
        :type name: str
        :param role: e.g. "capture", "treat", "breath", "sweep"
        :type role: str
        :param trajectory: commanded path (funcs.arm.Trajectory) or None
        :type trajectory: object or None
        :param tcp: the commanded TCP poses, (n, 6)
        :type tcp: ndarray or None
        :param settle: the still wait at home before the phase, {"settle_s", "t0", "t1"} (host s)
        :type settle: dict or None
        :returns: the group
        :rtype: h5py.Group
        """
        g = self.f["phases"].create_group(name)
        g.attrs["role"] = role
        g.attrs["trajectory_meta"] = json.dumps(trajectory.meta if trajectory is not None else {}, default=json_default)
        g.attrs["settle"] = json.dumps(settle or {}, default=json_default)
        g.attrs["stream_result"] = "{}"
        if trajectory is not None:
            t = g.create_group("trajectory")
            t["p_m"], t["rotvec"], t["mark"] = trajectory.p, trajectory.rotvec, trajectory.mark
            t.attrs["rate_hz"] = trajectory.rate_hz
            if tcp is not None:
                t["tcp"] = np.asarray(tcp, float)
        self.f.flush()
        return g

    def set_phase_json(self, name: str, key: str, value) -> None:
        """``phases/<name>`` attribute ``key`` = JSON of ``value`` (e.g. stream_result, settle).

        :param name: phase name
        :type name: str
        :param key: attribute
        :type key: str
        :param value: JSON-able value
        :type value: object
        """
        self.f["phases"][name].attrs[key] = json.dumps(value, default=json_default)
        self.f.flush()

    def write(self, where: str, arrays: dict, attrs: dict | None = None) -> None:
        """Write whole arrays into group ``where`` (created if missing); attrs as JSON when not scalar.

        :param where: group path, e.g. "phases/capture/references"
        :type where: str
        :param arrays: name -> array
        :type arrays: dict
        :param attrs: name -> value
        :type attrs: dict or None
        """
        g = self.f.require_group(where)
        for k, v in arrays.items():
            if k in g:
                del g[k]
            g[k] = np.asarray(v)
        for k, v in (attrs or {}).items():
            g.attrs[k] = v if isinstance(v, (int, float, str, bool, np.number)) else json.dumps(v, default=json_default)
        self.f.flush()

    def n_rows(self, where: str) -> int:
        """:param where: group path of an appended table
        :type where: str
        :returns: rows committed (every column written); 0 if the table does not exist
        :rtype: int
        """
        return int(self.f[where].attrs.get("n_rows", 0)) if where in self.f else 0

    def append_rows(self, where: str, rows: dict) -> int:
        """Append table rows under group ``where`` as one block: every column is first cut back to the
        committed row count (a block interrupted between columns is dropped, not misaligned), the
        block is written, and only then the group's ``n_rows`` attribute advances. Flushes the file.

        :param where: group path, e.g. "phases/treat/frames"
        :type where: str
        :param rows: column -> (n, ...) array, all the same n
        :type rows: dict
        :returns: rows committed after this block
        :rtype: int
        """
        g = self.f.require_group(where)
        n0 = int(g.attrs.get("n_rows", 0))
        for k in g.keys():
            if g[k].shape[0] != n0:
                g[k].resize(n0, axis=0)
        n = len(next(iter(rows.values())))
        for k, v in rows.items():
            _append(g, k, np.asarray(v))
        g.attrs["n_rows"] = n0 + n
        self.f.flush()
        return n0 + n

    def replace_column(self, where: str, name: str, values: np.ndarray) -> None:
        """Rewrite a whole appended column (the controller marks a row suspect after it was written).

        :param where: group path
        :type where: str
        :param name: column
        :type name: str
        :param values: (n,) array, same length as the column
        :type values: ndarray
        """
        ds = self.f[where][name]
        v = np.asarray(values)
        if ds.shape[0] == len(v):
            ds[:] = v.astype(ds.dtype)
            self.f.flush()

    def write_arm_log(self, log, frames=None, report: dict | None = None) -> None:
        """``/arm_log`` from a funcs.arm.PoseLog (layout: README.md).

        :param log: pose log over this run
        :type log: funcs.arm.PoseLog
        :param frames: calibration frames for p_m / rotvec (None skips them)
        :type frames: funcs.arm.Frames or None
        :param report: packet statistics
        :type report: dict or None
        """
        g = self.f.require_group("arm_log")
        cols = {"host_t": log.host_t, "ctrl_t": log.ctrl_t, "seq": log.seq, "actual_tcp": log.actual,
                "commanded_tcp": log.commanded, "qd": log.qd}
        if frames is not None and len(log.host_t):
            from funcs.arm import R_to_rotvec
            p, R = frames.array_from_tcp(log.actual)
            cols.update(p_m=p, rotvec=R_to_rotvec(R))
        for k, v in cols.items():
            if k in g:
                del g[k]
            g[k] = np.asarray(v)
        g.attrs["packet_report"] = json.dumps(report or {}, default=json_default)
        g.attrs["written_perf_counter"] = time.perf_counter()          # with written_utc: host_t <-> UTC, exact
        g.attrs["written_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.f.flush()

    def close(self, aborted: bool = False, reason: str = "") -> None:
        """Mark the file and close it; a second call does nothing.

        :param aborted: the run did not finish as planned
        :type aborted: bool
        :param reason: why (stored as abort_reason)
        :type reason: str
        """
        if self.f is None:
            return
        try:
            self.f.attrs["aborted"] = bool(aborted)
            self.f.attrs["abort_reason"] = reason
            self.f.attrs["closed_perf_counter"] = time.perf_counter()     # the arm log's clock at closed_utc
            self.f.attrs["closed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        finally:
            self.f.close()
            self.f = None


def read_frames(path: str) -> dict:
    """The treatment frame table of a run file, this experiment's or VPETS_motion_comp's (both keep
    it at ``phases/treat/frames``). Read-only.

    :param path: run file
    :type path: str
    :returns: column -> array; {} when the file has no treatment frames
    :rtype: dict
    """
    with h5py.File(path, "r") as f:
        if "phases" not in f or "treat" not in f["phases"] or "frames" not in f["phases"]["treat"]:
            return {}
        g = f["phases"]["treat"]["frames"]
        return {k: g[k][()] for k in g.keys()}
