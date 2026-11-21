import math
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator

import matplotlib.pyplot as plt

from labModules.maizepy import FPGA
from labModules.robotarm import MotionParams, Pose, connect_arm

UR_HOST = "192.168.1.12"
SPIRAL_RADIUS = 0.005  # metres
SPIRAL_PITCH = 0.001  # radial spacing between turns, metres
SPIRAL_SPEED_MM_S = 2.0
SPIRAL_RATE_HZ = 125
Z_STEP = 0.001  # metres
Z_SPAN = 0.005  # metres above the starting plane

arm_motion = MotionParams(
    velocity=0.005,
    acceleration=0.02,
    blend_radius=0,
)

# Setpoints per plot redraw (1 Hz). Each redraw stalls the stream ~30-50 ms,
# and on the UR a late setpoint is lost time: redrawing every 10th setpoint
# stretched the scan ~23 %.
PLOT_UPDATE_EVERY = SPIRAL_RATE_HZ

# FPGA pulse loop period; the loop below waits this long between bursts.
# The fire/trigger instructions add a few microseconds, so the true PRF is a
# hair lower than 1 / PULSE_PERIOD_S.
PULSE_PERIOD_S = 2e-3
PRF_HZ = 1 / PULSE_PERIOD_S

# Dose log for the dose repo (C:\pymodules\dose, visualize_robot_exposure.py).
DOSE_LOG_DIR = Path(__file__).resolve().parent / "dose_logs"
# Cavitation cloud FULL extent (x, y, z), metres -- the dose repo's
# BubbleSize_*. 0.58 mm is the dose repo's lab default (0.29 mm radius);
# replace with the measured cloud size for this transducer.
CLOUD_SIZE_M = (0.58e-3, 0.58e-3, 0.58e-3)
# Pulses a voxel must receive to count as treated (the dose repo's
# pulses_per_location / threshold_ppl).
DOSE_THRESHOLD_PPL = 50
# Acceleration floor used to model each servo tick as a near-constant-velocity
# trapezoid in the dose repo's SetPointMotion (the ramp ends v/a, ~tens of us,
# of each tick).
_DOSE_LOG_ACCEL = 100.0  # m/s^2


class LiveSpiralPlot:
    """Plot the commanded TCP path relative to the starting pose."""

    def __init__(self, center: Pose) -> None:
        self.center = center
        self.x_points: list[float] = []
        self.y_points: list[float] = []
        self.z_points: list[float] = []
        self.closed = False
        self.figure = plt.figure("UR spiral scan")
        self.figure.canvas.mpl_connect("close_event", self._on_close)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.axes = self.figure.add_subplot(111, projection="3d")
        self.path, = self.axes.plot([], [], [], color="tab:blue", linewidth=1)
        self.current, = self.axes.plot([], [], [], "ro", markersize=5)
        self.axes.set(
            xlabel="X from start (mm)",
            ylabel="Y from start (mm)",
            zlabel="Z above start (mm)",
            xlim=(-SPIRAL_RADIUS * 1300, SPIRAL_RADIUS * 1300),
            ylim=(-SPIRAL_RADIUS * 1300, SPIRAL_RADIUS * 1300),
            zlim=(-0.5, Z_SPAN * 1000 + 0.5),
            title="Commanded UR spiral path",
        )
        plt.show(block=False)
        plt.pause(0.1)

    def _on_close(self, _event) -> None:
        self.closed = True

    def _on_key_press(self, event) -> None:
        if event.key in ("x", "escape", "q"):
            self.closed = True
            plt.close(self.figure)

    def update(self, pose: Pose, redraw: bool = True) -> None:
        if self.closed:
            return
        self.x_points.append((pose.x - self.center.x) * 1000)
        self.y_points.append((pose.y - self.center.y) * 1000)
        self.z_points.append((pose.z - self.center.z) * 1000)
        if redraw:
            self.path.set_data(self.x_points, self.y_points)
            self.path.set_3d_properties(self.z_points)
            self.current.set_data([self.x_points[-1]], [self.y_points[-1]])
            self.current.set_3d_properties([self.z_points[-1]])
            self.figure.canvas.draw_idle()
            # GUI events (close, key press) are only serviced on redraw ticks
            plt.pause(0.001)

    def show_until_closed(self) -> None:
        while not self.closed and plt.fignum_exists(self.figure.number):
            plt.pause(0.1)


def plot_streamed_poses(poses: Iterator[Pose],
                        plot: LiveSpiralPlot) -> Iterator[Pose]:
    """Update the plot after each setpoint is sent; redraw at a modest rate."""
    for index, pose in enumerate(poses):
        if plot.closed:
            return
        yield pose
        plot.update(pose, redraw=index % PLOT_UPDATE_EVERY == 0)


def _spiral_arc_length(scale: float, angle: float) -> float:
    return 0.5 * scale * (
        angle * math.sqrt(angle * angle + 1) + math.asinh(angle)
    )


def _angle_for_arc_length(distance: float, scale: float,
                          max_angle: float) -> float:
    low, high = 0.0, max_angle
    for _ in range(36):
        angle = (low + high) / 2
        if _spiral_arc_length(scale, angle) < distance:
            low = angle
        else:
            high = angle
    return (low + high) / 2


def spiral(center: Pose, radius: float, pitch: float, speed_mm_s: float,
           rate_hz: float, inward: bool = False) -> Iterator[Pose]:
    """Yield an Archimedean XY spiral, holding Z and tool orientation fixed."""
    if radius <= 0 or pitch <= 0 or speed_mm_s <= 0 or rate_hz <= 0:
        raise ValueError("radius, pitch, speed, and rate must all be positive")
    scale = pitch / (2 * math.pi)
    max_angle = 2 * math.pi * radius / pitch
    total_length = _spiral_arc_length(scale, max_angle)
    speed_m_s = speed_mm_s / 1000
    point_count = max(2, math.ceil(total_length * rate_hz / speed_m_s) + 1)

    for index in range(point_count):
        distance = total_length * index / (point_count - 1)
        if inward:
            angle = max_angle - _angle_for_arc_length(
                total_length - distance, scale, max_angle
            )
            current_radius = radius - scale * angle
        else:
            angle = _angle_for_arc_length(
                distance, scale, max_angle
            )
            current_radius = scale * angle
        yield Pose(
            x=center.x + current_radius * math.cos(angle),
            y=center.y + current_radius * math.sin(angle),
            z=center.z,
            rx=center.rx,
            ry=center.ry,
            rz=center.rz,
        )


def _bridge(start: Pose, end: Pose, step: float) -> Iterator[Pose]:
    """Yield the points strictly between start and end on a straight line,
    spaced no farther apart than step (metres). Neither endpoint is yielded,
    so chaining spiral -> bridge -> spiral never repeats a setpoint (a repeat
    would be a one-tick stop)."""
    dx, dy, dz = end.x - start.x, end.y - start.y, end.z - start.z
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    segments = math.ceil(length / step)
    for k in range(1, segments):
        f = k / segments
        yield Pose(
            x=start.x + f * dx,
            y=start.y + f * dy,
            z=start.z + f * dz,
            rx=start.rx,
            ry=start.ry,
            rz=start.rz,
        )


def layered_spiral(center: Pose, radius: float, pitch: float, z_step: float,
                   plane_count: int, speed_mm_s: float,
                   rate_hz: float) -> Iterator[Pose]:
    """Yield every plane's spiral (alternating outward/inward) as one
    continuous stream, joining the end of one plane to the start of the next
    with a straight segment sampled at the same path speed, so the servo
    setpoints never jump."""
    step = speed_mm_s / 1000 / rate_hz  # path length per setpoint, metres
    last: Pose | None = None
    for plane in range(plane_count):
        inward = plane % 2 == 1
        plane_center = Pose(
            x=center.x,
            y=center.y,
            z=center.z + plane * z_step,
            rx=center.rx,
            ry=center.ry,
            rz=center.rz,
        )
        points = spiral(plane_center, radius, pitch, speed_mm_s, rate_hz,
                        inward=inward)
        first = next(points)
        if last is not None:
            yield from _bridge(last, first, step)
        direction = "inward" if inward else "outward"
        print(f"Running {direction} spiral at plane {plane + 1}/{plane_count}.")
        yield first
        last = first
        for last in points:
            yield last


class SetpointRecorder:
    """Timestamp each setpoint as it is handed to the servo loop. Wrap the
    OUTERMOST iterator given to stream_poses so the time is the send time."""

    def __init__(self) -> None:
        self.samples: list[tuple[float, Pose]] = []

    def wrap(self, poses: Iterator[Pose]) -> Iterator[Pose]:
        for pose in poses:
            self.samples.append((time.perf_counter(), pose))
            yield pose


def _tick_move(previous: Pose, pose: Pose, move_time: float,
               tick_s: float, origin: Pose) -> dict:
    """One dose-repo move: travel previous -> pose at constant speed in
    min(move_time, tick_s), then hold for the rest of move_time.

    The dose repo models every move as a trapezoid (accelerate, cruise,
    decelerate) and holds at the pose for whatever is left of move_time. With
    a large acceleration and v_max chosen so that d/v + v/a equals the ramp
    time exactly, the trapezoid is constant speed apart from ~v/a at each end,
    and the reconstructed timeline matches the measured one."""
    d = math.dist((previous.x, previous.y, previous.z), (pose.x, pose.y, pose.z))
    ramp_s = min(move_time, tick_s)
    if d > 0 and ramp_s > 0:
        accel = max(_DOSE_LOG_ACCEL, 4.4 * d / ramp_s ** 2)
        v_max = (accel * ramp_s
                 - math.sqrt((accel * ramp_s) ** 2 - 4 * accel * d)) / 2
    else:
        # no travel: ramp is zero-length, the whole move_time is a hold
        accel, v_max = _DOSE_LOG_ACCEL, SPIRAL_SPEED_MM_S / 1000
    return {
        "pose": [pose.x - origin.x, pose.y - origin.y, pose.z - origin.z,
                 pose.rx - origin.rx, pose.ry - origin.ry, pose.rz - origin.rz],
        "v_max": float(v_max),
        "acceleration": float(accel),
        "dwell_time": 0.0,
        "move_time": float(move_time),
        "cooling": 0.0,
        "voltage": 0.0,
        # the FPGA free-runs through the whole scan
        "therapy_state_before_move": True,
        "therapy_state_after_move": True,
    }


def write_dose_log(path: Path, volume_center: Pose, start_pose: Pose,
                   samples: list[tuple[float, Pose]], fire_start: float,
                   fire_stop: float, completed: bool) -> dict:
    """Write the delivered treatment as a dose-repo pattern pickle (the format
    of dose/src/private/dump_pattern.py, read by visualize_robot_exposure.py
    and robotic_steering.load_pattern_pickle).

    Frame: metres relative to `volume_center`, so the prescribed ellipsoid
    (diameters_in_mm) sits at the dose repo's default target_center (0, 0, 0).

    Timeline, covering every pulse the FPGA fired (fire_start..fire_stop):
      move 0      hold at `start_pose` until the first setpoint was sent
      move i      the i-th streamed setpoint, lasting until the next one was
                  sent; the last lasts until firing stopped (the settle after
                  streaming, any plot-close or Ctrl+C delay)

    Analyse it with start_pose=None in the dose repo: move 0 is already at the
    arm's real starting position, so there is no approach ramp to add.
    """
    tick_s = 1 / SPIRAL_RATE_HZ
    times = [fire_start] + [t for t, _ in samples] + [fire_stop]
    poses = [start_pose] + [p for _, p in samples]
    moves = []
    previous = start_pose
    for i, pose in enumerate(poses):
        move_time = max(times[i + 1] - times[i], 0.0)
        moves.append(_tick_move(previous, pose, move_time, tick_s, volume_center))
        previous = pose

    payload = {
        "diameters_in_mm": [SPIRAL_RADIUS * 2000, SPIRAL_RADIUS * 2000,
                            Z_SPAN * 1000],
        "config": {
            "PRF": float(PRF_HZ),
            "pulses_per_location": DOSE_THRESHOLD_PPL,
            "BubbleSize_X": float(CLOUD_SIZE_M[0]),
            "BubbleSize_Y": float(CLOUD_SIZE_M[1]),
            "BubbleSize_Z": float(CLOUD_SIZE_M[2]),
            "PointDistance_X": float(SPIRAL_PITCH),
            "PointDistance_Y": float(SPIRAL_PITCH),
            "PointDistance_Z": float(Z_STEP),
            "v_max": SPIRAL_SPEED_MM_S / 1000,
            "inter_ring_acceleration": 0.0,
            "buffer_time": 0.0,
        },
        "moves": moves,
        # provenance; the dose repo ignores these keys
        "source": {
            "script": Path(__file__).name,
            "written": datetime.now().isoformat(timespec="seconds"),
            "completed": bool(completed),
            "frame_origin_base_pose": [volume_center.x, volume_center.y,
                                       volume_center.z, volume_center.rx,
                                       volume_center.ry, volume_center.rz],
            "dose_start_pose": None,
            "servo_rate_hz": float(SPIRAL_RATE_HZ),
            "spiral_speed_mm_s": float(SPIRAL_SPEED_MM_S),
            "firing_duration_s": float(fire_stop - fire_start),
            "setpoints_streamed": len(samples),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(payload, fh)
    return payload


fpga = FPGA()

frequency = 1.5e6
waveperiod = 1e8 / frequency # 20: 200 ns (5 MHz)
waveduty = waveperiod * .5 # 50 % duty for full power
burstlength = 3 # length of burst

fpga.b_set_imem_wloc(0)
fpga.a_set_period(waveperiod)
fpga.a_set_duty(waveduty)
fpga.a_set_burst_length(burstlength)

fpga.a_load_patmem(1)
fpga.a_set_phase()

fpga.a_start_loop(1, 1e6)
fpga.a_set_burst_length(burstlength)
fpga.a_fire()
fpga.a_set_trig_time(1, 5e-6) # set trigger 1 (scope) high for 1 usec
fpga.a_waitsec(PULSE_PERIOD_S) # pause between bursts -> PRF_HZ

# fpga.a_set_burst_length(1)
# fpga.a_fire()
# fpga.a_waitsec(500e-6)
# fpga.a_fire()
# fpga.a_waitsec(500e-6)
# fpga.a_fire()
# fpga.a_waitsec(500e-6)

fpga.a_end_loop(1) # end loop
fpga.a_halt()
fpga.b_execute_program(0)
fire_started_at = time.perf_counter()  # the array fires from here on
_fire_stopped_at: float | None = None


def stop_firing() -> float:
    """Stop the FPGA pulse loop; return when it first stopped."""
    global _fire_stopped_at
    fpga.b_stop_execution()
    if _fire_stopped_at is None:
        _fire_stopped_at = time.perf_counter()
    return _fire_stopped_at


def run_arm_scan() -> None:
    with connect_arm("ur", host=UR_HOST) as arm:
        center = arm.get_pose()
        volume_center = Pose(
            x=center.x,
            y=center.y,
            z=center.z + Z_SPAN / 2,
            rx=center.rx,
            ry=center.ry,
            rz=center.rz,
        )
        recorder = SetpointRecorder()
        scan_completed = False
        try:
            scan_completed = _run_scan(arm, center, volume_center, recorder)
        finally:
            # the log must cover every pulse, so stop firing before writing it
            fire_stop = stop_firing()
            log_path = DOSE_LOG_DIR / (
                f"spiral_{datetime.now():%Y%m%d_%H%M%S}.pkl")
            try:
                write_dose_log(log_path, volume_center, center,
                               recorder.samples, fire_started_at, fire_stop,
                               scan_completed)
                print(f"Dose log written: {log_path}")
            except Exception as error:  # don't mask the scan's own exception
                print(f"Dose log NOT written ({error!r})")


def _run_scan(arm, center: Pose, volume_center: Pose,
              recorder: SetpointRecorder) -> bool:
    """Run the scan; return True if it finished, False if it was cut short."""
    plane_count = int(round(Z_SPAN / Z_STEP)) + 1
    print(f"UR starting pose: {center}")
    print(
        f"Planned motion: {plane_count} alternating inward/outward spirals, "
        f"{SPIRAL_RADIUS * 1000:.1f} mm radius, "
        f"{SPIRAL_PITCH * 1000:.1f} mm turn spacing, "
        f"{SPIRAL_SPEED_MM_S:.1f} mm/s path speed, "
        f"Z from current height to +{Z_SPAN * 1000:.1f} mm "
        f"in {Z_STEP * 1000:.1f} mm steps."
    )
    if input("Clear the workspace and type 'y' to move the arm: ").strip().lower() != "y":
        return False

    live_plot = LiveSpiralPlot(center)
    # One stream for the whole volume: stream_poses leaves servo mode and
    # settles when its iterator ends, so streaming plane by plane would
    # stop the arm at every layer change.
    arm.stream_poses(
        recorder.wrap(
            plot_streamed_poses(
                layered_spiral(
                    center, SPIRAL_RADIUS, SPIRAL_PITCH, Z_STEP, plane_count,
                    SPIRAL_SPEED_MM_S, SPIRAL_RATE_HZ,
                ),
                live_plot,
            )
        ),
        rate_hz=SPIRAL_RATE_HZ,
    )
    # stop the array as soon as the path ends, finished or not
    stop_firing()
    scan_completed = not live_plot.closed
    if scan_completed:
        print(f"Scan complete; moving arm to volume center: {volume_center}")
        arm.move_pose(volume_center, arm_motion)
        live_plot.update(volume_center)
    else:
        arm.stop()
        print("Plot closed; stopping the remaining scan.")
    live_plot.show_until_closed()
    return scan_completed

# fpga.waitForExecution()

try:
    run_arm_scan()
except KeyboardInterrupt:
    fpga.b_stop_execution()
    plt.close("all")
    print("\nCtrl+C received; FPGA stopped and UR shutdown requested.")
finally:
    pass
    fpga.b_stop_execution()
