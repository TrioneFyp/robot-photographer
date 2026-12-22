"""Overlay: all drawing on the debug view (skeleton coloured by visibility, status text).

Role in the pipeline: shows the humans what the program sees. Drawing never changes any decision; it only
draws on a copy of the image. Later phases add the target box, thirds lines, state and advice here.
"""

from __future__ import annotations

import cv2
import numpy as np

from photobot import types as T
from photobot.framing import target_height
from photobot.types import Command, FramingResult, Landmarks, Measurement

# Lines of the stick figure (pairs of landmark indices). Face: only eyes-nose-ears, to keep it readable.
SKELETON = [
    (T.LEFT_EAR, T.LEFT_EYE), (T.LEFT_EYE, T.NOSE), (T.NOSE, T.RIGHT_EYE), (T.RIGHT_EYE, T.RIGHT_EAR),
    (T.LEFT_SHOULDER, T.RIGHT_SHOULDER), (T.LEFT_HIP, T.RIGHT_HIP),
    (T.LEFT_SHOULDER, T.LEFT_HIP), (T.RIGHT_SHOULDER, T.RIGHT_HIP),
    (T.LEFT_SHOULDER, T.LEFT_ELBOW), (T.LEFT_ELBOW, T.LEFT_WRIST),
    (T.RIGHT_SHOULDER, T.RIGHT_ELBOW), (T.RIGHT_ELBOW, T.RIGHT_WRIST),
    (T.LEFT_HIP, T.LEFT_KNEE), (T.LEFT_KNEE, T.LEFT_ANKLE),
    (T.RIGHT_HIP, T.RIGHT_KNEE), (T.RIGHT_KNEE, T.RIGHT_ANKLE),
    (T.LEFT_ANKLE, T.LEFT_HEEL), (T.LEFT_HEEL, T.LEFT_FOOT_INDEX), (T.LEFT_ANKLE, T.LEFT_FOOT_INDEX),
    (T.RIGHT_ANKLE, T.RIGHT_HEEL), (T.RIGHT_HEEL, T.RIGHT_FOOT_INDEX), (T.RIGHT_ANKLE, T.RIGHT_FOOT_INDEX),
]
KEY_POINTS = sorted({i for pair in SKELETON for i in pair})


def visibility_colour(v: float) -> tuple[int, int, int]:
    """Red (v = 0) -> yellow (0.5) -> green (1), in BGR."""
    v = float(np.clip(v, 0.0, 1.0))
    return (0, int(255 * min(1.0, 2 * v)), int(255 * min(1.0, 2 * (1 - v))))


def draw_skeleton(image: np.ndarray, landmarks: Landmarks) -> None:
    """Draw the stick figure in place. Points outside the image are simply not visible (OpenCV clips)."""
    if not landmarks.detected:
        return
    h, w = image.shape[:2]
    px = [(int(round(x * w)), int(round(y * h))) for x, y in landmarks.points[:, :2]]
    vis = landmarks.points[:, 3]
    for a, b in SKELETON:
        cv2.line(image, px[a], px[b], visibility_colour(min(vis[a], vis[b])), 2, cv2.LINE_AA)
    for i in KEY_POINTS:
        cv2.circle(image, px[i], 4, visibility_colour(vis[i]), -1, cv2.LINE_AA)
        cv2.circle(image, px[i], 4, (0, 0, 0), 1, cv2.LINE_AA)


def draw_label(image: np.ndarray, text: str, org: tuple[int, int], colour=(255, 255, 255),
               scale: float = 0.6, thickness: int = 1) -> None:
    """Text on a solid black box, readable on any background.

    Why a box and not a thick black outline: in OpenCV 5 a thicker stroke also makes the letters WIDER, so a
    thick black copy under thin white text no longer lines up and the text looks doubled.
    """
    if not text:
        return
    (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(image, (x - 4, y - h - 4), (x + w + 4, y + baseline + 2), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def draw_status(image: np.ndarray, lines: list[str]) -> None:
    """Status lines in the top-left corner."""
    for i, text in enumerate(lines):
        draw_label(image, text, (10, 25 + 28 * i))


RED = (0, 0, 255)
CYAN = (255, 255, 0)
MAGENTA = (255, 0, 255)


def draw_measurement(image: np.ndarray, m: Measurement) -> None:
    """Phase 3 view: head-top line (cyan), feet / hip line (magenta), body centre x_c (vertical, yellow),
    and the cut-off parts listed in red at the bottom-left. A dashed feet line means h is unreliable.

    A line outside the picture is simply not drawn (OpenCV clips it), which is itself a clue: a missing
    head-top line means the estimated head top is above the picture.
    """
    h, w = image.shape[:2]
    if not m.detected:
        if m.reject_reason:
            draw_label(image, f"REJECTED: {m.reject_reason}", (10, h - 60), RED)
        return
    y_top, y_bot, x_c = int(round(m.y_top * h)), int(round(m.y_bottom * h)), int(round(m.x_c * w))
    cv2.line(image, (0, y_top), (w, y_top), CYAN, 2, cv2.LINE_AA)
    if m.h_reliable:
        cv2.line(image, (0, y_bot), (w, y_bot), MAGENTA, 2, cv2.LINE_AA)
    else:  # dashed: only a guess
        for x in range(0, w, 20):
            cv2.line(image, (x, y_bot), (x + 10, y_bot), MAGENTA, 2, cv2.LINE_AA)
    cv2.line(image, (x_c, 0), (x_c, h), (0, 255, 255), 1, cv2.LINE_AA)
    for i, part in enumerate(m.cut_parts):
        draw_label(image, f"CUT: {part}", (10, h - 60 - 28 * i), RED)   # above the advice line


GREY = (160, 160, 160)
GREEN = (0, 200, 0)
ORANGE = (0, 165, 255)


def draw_framing(image: np.ndarray, m: Measurement, r: FramingResult, framing_cfg) -> None:
    """Phase 4 view: the two third lines (grey), the target box (where the body should end up: green when the
    framing is good, orange otherwise), and the advice in large text at the bottom-right.

    The target box is centred on the target x, as tall as the target
    height and placed at the person's current height in the picture (the robot cannot move people up or
    down); its width is only a guide (about 0.3 x the height, like a standing body).
    """
    H, W = image.shape[:2]
    for third in (1 / 3, 2 / 3):
        x = int(round(third * W))
        cv2.line(image, (x, 0), (x, H), GREY, 1, cv2.LINE_AA)
    if m.detected and not np.isnan(r.x_target):
        h_t = target_height(framing_cfg)
        mid_y = (m.y_top + m.y_bottom) / 2
        half_w = 0.15 * h_t * H / W                   # half of 0.3 x height, in fractions of the width
        p1 = (int(round((r.x_target - half_w) * W)), int(round((mid_y - h_t / 2) * H)))
        p2 = (int(round((r.x_target + half_w) * W)), int(round((mid_y + h_t / 2) * H)))
        cv2.rectangle(image, p1, p2, GREEN if r.good else ORANGE, 2, cv2.LINE_AA)

    scale = 0.9                                       # shrink long advice until it fits the width
    while scale > 0.4 and cv2.getTextSize(r.advice, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > W - 30:
        scale -= 0.1
    (tw, _), _ = cv2.getTextSize(r.advice, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    draw_label(image, r.advice, (W - tw - 15, H - 20), GREEN if r.good else (255, 255, 255),
               scale=scale, thickness=2)



# --------------------------------------------------------------- Phase 6/7: state, command arrow, run view

STATE_COLOURS = {"SEARCH": (200, 200, 200), "SERVO": (255, 200, 0), "HOLD": (0, 220, 0), "CAPTURE": (0, 255, 0),
                 "DONE": (0, 255, 0), "LOST_STOP": (0, 0, 255), "FAIL": (0, 0, 255)}


def describe_command(cmd: Command) -> str:
    from photobot.sinks import describe
    return describe(cmd)


def draw_command(image: np.ndarray, cmd: Command, max_lin: float, max_ang: float) -> None:
    """A big arrow in the bottom centre: up = forward, down = back, sideways = turn. Red dot = STOP."""
    h, w = image.shape[:2]
    cx, cy, r = w // 2, h - 90, 70
    cv2.circle(image, (cx, cy), r, (60, 60, 60), 2)
    if cmd.linear == 0 and cmd.angular == 0:
        cv2.circle(image, (cx, cy), 18, (0, 0, 255), -1)
    else:
        def part(value: float, limit: float) -> int:   # value as a fraction of its limit, in pixels (-r..r)
            if limit <= 0:                             # e.g. --rotate-only sets max_lin = 0 (crashed on 2026-12-22)
                return 0
            return int(max(-1.0, min(1.0, value / limit)) * r)
        dx = -part(cmd.angular, max_ang)               # + angular = turn LEFT = arrow to the left
        dy = -part(cmd.linear, max_lin)                # + linear = forward = arrow up
        cv2.arrowedLine(image, (cx, cy), (cx + dx, cy + dy), (0, 255, 255), 6, tipLength=0.3)
    text = describe_command(cmd)
    draw_label(image, text, (cx - 7 * len(text) // 2 - 10, h - 8))


def draw_state_border(image: np.ndarray, state: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1), STATE_COLOURS.get(state, (255, 255, 255)), 6)


def draw_banner(image: np.ndarray, text: str, colour=(0, 200, 0)) -> None:
    """A wide bar across the middle, e.g. "PHOTO TAKEN - press n for the next run"."""
    h, w = image.shape[:2]
    scale = 0.8
    while scale > 0.4 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > w - 30:
        scale -= 0.1
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    y = h // 2
    cv2.rectangle(image, (0, y - th - 14), (w, y + 14), colour, -1)
    cv2.putText(image, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
