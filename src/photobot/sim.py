"""Pinhole simulator: test the controller, state machine and safety gate without a robot (guide 6.4).

Role in the pipeline: replaces the camera + MediaPipe + robot. A 2-D floor (seen from above) holds the robot
(x, y, heading) and a standing person. Every step:
  1. a 3-D stick person (33 MediaPipe-style points) is projected through a pinhole camera mounted like ours
     (0.34 m high, tilted up 18 deg; config `sim`) -> synthetic Landmarks, with pixel noise and dropped frames;
  2. the REAL pipeline runs: measure -> smoothing -> state machine (framing + controller) -> safety gate;
  3. the robot moves with the safe command (unicycle model):
         x += v cos(theta) dt,   y += v sin(theta) dt,   theta += w dt
It is deliberately simple: no wheel slip, no acceleration limits, the person stands still and turns to face
the robot (a cooperative subject). Commands act `sim.latency_steps` steps late, like the real robot reacting to a
frame that is already ~0.1 s old (a high gain plus delay could overshoot; the simulator must show that). Its job
is to check SIGNS and LOGIC, not to predict exact timings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from photobot import types as T
from photobot.measure import Smoother, measure
from photobot.safety import SafetyGate
from photobot.state_machine import State, StateMachine
from photobot.types import Command, Landmarks

# Stick person, 1.70 m tall: landmark -> (height above the floor, sideways to the PERSON's left, forwards), metres.
# Rough adult proportions; scaled for other heights. Unlisted face/hand points sit next to their neighbours.
_BODY = {
    T.NOSE: (1.57, 0.0, 0.10),
    1: (1.60, 0.02, 0.08), T.LEFT_EYE: (1.60, 0.03, 0.08), 3: (1.60, 0.045, 0.07),
    4: (1.60, -0.02, 0.08), T.RIGHT_EYE: (1.60, -0.03, 0.08), 6: (1.60, -0.045, 0.07),
    T.LEFT_EAR: (1.58, 0.075, 0.0), T.RIGHT_EAR: (1.58, -0.075, 0.0),
    9: (1.53, 0.025, 0.09), 10: (1.53, -0.025, 0.09),
    T.LEFT_SHOULDER: (1.42, 0.19, 0.0), T.RIGHT_SHOULDER: (1.42, -0.19, 0.0),
    T.LEFT_ELBOW: (1.12, 0.21, 0.0), T.RIGHT_ELBOW: (1.12, -0.21, 0.0),
    T.LEFT_WRIST: (0.85, 0.22, 0.02), T.RIGHT_WRIST: (0.85, -0.22, 0.02),
    17: (0.80, 0.23, 0.03), 18: (0.80, -0.23, 0.03), 19: (0.79, 0.22, 0.04), 20: (0.79, -0.22, 0.04),
    21: (0.82, 0.21, 0.05), 22: (0.82, -0.21, 0.05),
    T.LEFT_HIP: (0.92, 0.10, 0.0), T.RIGHT_HIP: (0.92, -0.10, 0.0),
    T.LEFT_KNEE: (0.50, 0.10, 0.02), T.RIGHT_KNEE: (0.50, -0.10, 0.02),
    T.LEFT_ANKLE: (0.08, 0.10, 0.0), T.RIGHT_ANKLE: (0.08, -0.10, 0.0),
    T.LEFT_HEEL: (0.03, 0.10, -0.05), T.RIGHT_HEEL: (0.03, -0.10, -0.05),
    T.LEFT_FOOT_INDEX: (0.02, 0.11, 0.15), T.RIGHT_FOOT_INDEX: (0.02, -0.11, 0.15),
}
assert len(_BODY) == T.N_LANDMARKS


@dataclass
class Pose:
    x: float
    y: float
    theta: float          # heading, rad, counter-clockwise from the x axis


@dataclass
class Step:
    """One simulated control loop, for plots and checks."""

    t: float
    pose: Pose
    state: str
    detected: bool
    score: float
    h: float
    x_c: float
    cmd: Command
    fired: list[str]


@dataclass
class SimResult:
    success: bool                    # reached DONE (photo taken)
    time_s: float                    # simulated time when the run ended
    final_state: str
    steps: list[Step] = field(default_factory=list)


class PinholeCamera:
    """Camera on the robot, `height` m above the floor, pitched UP by `pitch` rad, square pixels."""

    def __init__(self, focal_px: float, width: int, height: int, cam_height_m: float, pitch_rad: float,
                 cx: Optional[float] = None, cy: Optional[float] = None) -> None:
        self.f, self.W, self.H = focal_px, width, height
        self.cx = width / 2 if cx is None else cx
        self.cy = height / 2 if cy is None else cy
        self.cam_h, self.pitch = cam_height_m, pitch_rad

    def project(self, pose: Pose, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N x 3: x, y, z) -> normalised image coordinates (N x 2) and in-front flags (N)."""
        fwd = np.array([math.cos(pose.theta), math.sin(pose.theta), 0.0])
        left = np.array([-math.sin(pose.theta), math.cos(pose.theta), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        z_axis = c * fwd + s * up          # optical axis, tilted up
        y_axis = s * fwd - c * up          # image "down"
        x_axis = -left                     # image "right"
        d = points - np.array([pose.x, pose.y, self.cam_h])
        Xc, Yc, Zc = d @ x_axis, d @ y_axis, d @ z_axis
        in_front = Zc > 0.1
        Zs = np.where(in_front, Zc, 0.1)
        u = (self.f * Xc / Zs + self.cx) / self.W
        v = (self.f * Yc / Zs + self.cy) / self.H
        return np.column_stack([u, v]), in_front


class Simulation:
    def __init__(self, cfg, start: Pose, person_xy: tuple[float, float] = (0.0, 0.0), seed: int = 0,
                 person_gone_at: Optional[float] = None, noise: bool = True, calib=None) -> None:
        """cfg: the whole Config (the robot one: default.yaml + robot.yaml). person_gone_at: the person walks
        out of the world at this simulated time (to test the lost-person stop). calib: a Calibration (Phase 10):
        its fy and optical centre replace the datasheet focal length and the image centre."""
        sc = cfg.sim
        self.cfg, self.pose, self.t = cfg, Pose(start.x, start.y, start.theta), 0.0
        self.person = np.array(person_xy, dtype=float)
        self.person_gone_at = person_gone_at
        self.rng = np.random.default_rng(seed)
        self.noise_px = sc.noise_px if noise else 0.0
        self.drop_rate = sc.drop_rate if noise else 0.0
        focal, cx, cy = sc.focal_px, None, None
        if calib is not None:
            focal, cx, cy = calib.fy, float(calib.K[0][2]), float(calib.K[1][2])
        self.camera = PinholeCamera(focal, cfg.camera.width, cfg.camera.height, sc.camera_height_m,
                                    math.radians(sc.camera_pitch_deg), cx, cy)
        scale = sc.person_height_m / 1.70
        self.body = np.array([_BODY[i] for i in range(T.N_LANDMARKS)]) * np.array([scale, scale, scale])
        self.smoother = Smoother(cfg.framing.smoothing_alpha)
        self.sm = StateMachine(cfg)
        self.gate = SafetyGate(cfg.safety, cfg.control)
        self.pending = [Command.stop("start")] * sc.latency_steps   # commands decided but not yet acting

    def person_points(self) -> np.ndarray:
        """3-D points of the person, who turns to face the robot (cooperative subject)."""
        to_robot = np.array([self.pose.x, self.pose.y]) - self.person
        facing = to_robot / (np.linalg.norm(to_robot) or 1.0)
        left = np.array([-facing[1], facing[0]])
        z, side, front = self.body[:, 0], self.body[:, 1], self.body[:, 2]
        xy = self.person + np.outer(side, left) + np.outer(front, facing)
        return np.column_stack([xy, z])

    def observe(self) -> Landmarks:
        """What 'MediaPipe' would report this frame."""
        if self.person_gone_at is not None and self.t >= self.person_gone_at:
            return Landmarks.none()
        uv, in_front = self.camera.project(self.pose, self.person_points())
        inside = in_front & (uv[:, 0] >= 0) & (uv[:, 0] <= 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= 1)
        torso = [T.LEFT_SHOULDER, T.RIGHT_SHOULDER, T.LEFT_HIP, T.RIGHT_HIP]
        size_px = (uv[T.LEFT_ANKLE, 1] - uv[T.NOSE, 1]) * self.camera.H
        if not inside[torso].all() or size_px < self.cfg.sim.min_detect_h_px or self.rng.random() < self.drop_rate:
            return Landmarks.none()
        noise = self.rng.normal(0, self.noise_px, uv.shape) / np.array([self.camera.W, self.camera.H])
        pts = np.zeros((T.N_LANDMARKS, 4), dtype=np.float32)
        pts[:, :2] = uv + noise
        pts[:, 3] = np.where(inside, 0.95, 0.1)
        return Landmarks(points=pts, detected=True)

    def wheels(self, cmd: Command) -> tuple[float, float]:
        """The motion the real wheels make for a command: each wheel reaches gain * commanded - deadzone
        (measured with kobuki_check --speed-test), so very small commands do not move the robot at all."""
        sc, b = self.cfg.sim, self.cfg.kobuki.wheelbase_m

        def wheel(speed: float) -> float:   # m/s
            real_mm = sc.wheel_gain * abs(speed) * 1000.0 - sc.wheel_deadzone_mm_s
            return math.copysign(max(0.0, real_mm) / 1000.0, speed)

        left = wheel(cmd.linear - cmd.angular * b / 2)
        right = wheel(cmd.linear + cmd.angular * b / 2)
        return (left + right) / 2, (right - left) / b

    def step(self) -> Step:
        cfg, dt = self.cfg, self.cfg.sim.dt_s
        aspect = cfg.camera.width / cfg.camera.height
        m = self.smoother.update(measure(self.observe(), cfg.framing, aspect))
        d = self.sm.update(m, self.t)
        safe, fired = self.gate.filter(d.command, d.info.state, frame_age_s=0.0, missing_s=self.sm.missing_s(self.t))
        self.pending.append(safe)
        acting = self.pending.pop(0)          # with latency, an older command moves the robot this step
        v, w = self.wheels(acting)
        p = self.pose
        p.x += v * math.cos(p.theta) * dt
        p.y += v * math.sin(p.theta) * dt
        p.theta += w * dt
        step = Step(self.t, Pose(p.x, p.y, p.theta), d.info.state, m.detected, d.framing.score, m.h, m.x_c,
                    safe, fired)
        self.t += dt
        return step

    def run(self) -> SimResult:
        steps = []
        while self.t < self.cfg.sim.max_time_s:
            s = self.step()
            steps.append(s)
            if s.state in (State.DONE.value, State.FAIL.value):
                break
        final = steps[-1]
        return SimResult(final.state == State.DONE.value, final.t, final.state, steps)


def start_facing(distance: float, bearing_deg: float, heading_offset_deg: float,
                 person_xy: tuple[float, float] = (0.0, 0.0)) -> Pose:
    """Robot `distance` m from the person, in direction `bearing_deg` (seen from the person), turned
    `heading_offset_deg` away from looking straight at them (+ = looking to the LEFT of the person)."""
    b = math.radians(bearing_deg)
    x, y = person_xy[0] + distance * math.cos(b), person_xy[1] + distance * math.sin(b)
    towards = math.atan2(person_xy[1] - y, person_xy[0] - x)
    return Pose(x, y, towards + math.radians(heading_offset_deg))


# Ten start positions used by tests/test_sim.py and scripts/simulate.py: (distance m, bearing deg, heading offset deg).
STARTS = [
    (3.6, 0, 0), (5.0, 20, 15), (2.0, -10, 0), (4.0, 45, -20), (3.0, -30, 25),
    (1.6, 0, 10), (4.5, -60, -30), (2.5, 90, 40), (3.0, 180, -50), (5.5, 10, 5),
]
