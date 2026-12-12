"""在手动复查中用监督模型跟踪双球和前方轨道。"""

from collections import deque
import math

import cv2
import numpy as np
import torch

from config import select_device
from train_vision import HEIGHT, KEYS, MOTION_SECONDS, WIDTH, VisionKeypoints, decode_heatmaps
from vision_perception import Geometry, angle, wrap_angle


def rail_patch(gray, origin, target, spacing):
    height, width = gray.shape
    pad = 1.05 * spacing
    left, top = np.maximum(0, np.floor(np.minimum(origin, target) - pad).astype(int))
    right, bottom = np.minimum([width, height], np.ceil(np.maximum(origin, target) + pad).astype(int))
    return gray[top:bottom, left:right], np.array([left, top])


def rail_axes(patch, spacing):
    if patch.size == 0:
        return ()
    blurred = cv2.GaussianBlur(patch, (5, 5), 0)
    low, high = np.percentile(blurred, (25, 82))
    if high - low < 38:
        return ()
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    for outline in (otsu, np.greater(blurred, low + 0.45*(high-low)).astype(np.uint8) * 255,
                    np.greater(blurred, low + 0.74*(high-low)).astype(np.uint8) * 255):
        edges = cv2.Canny(outline, 25, 60)
        lines = cv2.HoughLinesP(edges, 1, math.pi / 180, max(15, round(0.27 * spacing)),
                                minLineLength=round(0.67 * spacing), maxLineGap=round(0.10 * spacing))
        if lines is None:
            continue
        lines = lines.reshape(-1, 4)
        vectors = lines[:, 2:] - lines[:, :2]
        weights = (vectors**2).sum(axis=1)
        if not weights.sum():
            continue
        directions = np.arctan2(vectors[:, 1], vectors[:, 0])
        # 平行和正交的轮廓共用一组轨道方向，随镜头旋转。
        orientation = np.sum(weights * np.exp(4j * directions)) / weights.sum()
        if abs(orientation) >= 0.80:
            rotation = float(np.angle(orientation)) / 4
            u = np.array([math.cos(rotation), math.sin(rotation)])
            return u, np.array([-u[1], u[0]])
    return ()


def corner_tiles(gray, origin, target, spacing):
    """仅在画面支持两段相邻轨道时，补回模型跳过的拐角格。"""
    delta = target - origin
    if min(np.abs(delta)) < 0.32 * spacing and np.linalg.norm(delta) < 1.20 * spacing:
        return ()
    patch, offset = rail_patch(gray, origin, target, spacing)
    axes = rail_axes(patch, spacing)
    if not axes:
        return ()
    u, v = axes
    along, across = float(delta @ u), float(delta @ v)
    if not all(0.52 * spacing <= abs(step) <= 1.45 * spacing for step in (along, across)):
        return ()

    floor = cv2.GaussianBlur(patch, (0, 0), max(2.0, 0.065 * spacing))
    low, high = np.percentile(floor, (25, 82))
    if high - low < 38:
        return ()

    def segment_support(start, end):
        probes = np.rint(start - offset + np.linspace(0.22, 0.92, 8)[:, None] * (end - start)).astype(int)
        x, y = probes.T
        if (x < 0).any() or (y < 0).any() or (x >= floor.shape[1]).any() or (y >= floor.shape[0]).any():
            return 0.0
        return float(np.percentile(floor[y, x], 20))

    def elbow_tone(point):
        x, y = np.rint(point - offset).astype(int)
        radius = max(2, round(0.18 * spacing))
        local = floor[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
        return float(np.median(local)) if local.size else 0.0

    step_u, step_v = math.copysign(spacing, along) * u, math.copysign(spacing, across) * v
    end = origin + step_u + step_v
    elbows = (origin + step_u, origin + step_v)
    supports = [min(segment_support(origin, elbow), segment_support(elbow, end)) for elbow in elbows]
    tones = [elbow_tone(elbow) for elbow in elbows]
    continuation = [segment_support(end, end + step_v), segment_support(end, end + step_u)]
    continues_on_rail = (max(continuation) >= low + 0.48 * (high - low)
                         and abs(continuation[0] - continuation[1]) >= 45)
    best = int(np.argmax(continuation if continues_on_rail
                         else 0.7 * np.array(supports) + 0.3 * np.array(tones)))
    straight = segment_support(origin, target)
    # 光晕可能抬高斜线的亮度。只有明显跨了两格且另一条折线不在轨面上时，
    # 才允许在这种情况下改回有边缘证据的转角。
    spans_two_tiles = (np.linalg.norm(delta) >= 1.14 * spacing
                       and min(abs(along), abs(across)) >= 0.68 * spacing
                       and (continues_on_rail or (tones[best] >= tones[1 - best] + 38
                                                  and straight < low + 0.72 * (high - low))))
    visible_fraction = 0.14 if continues_on_rail and spans_two_tiles else 0.33
    if supports[best] < low + visible_fraction * (high - low) or (supports[best] < straight + 24 and not spans_two_tiles):
        return ()
    return elbows[best], end


def avoid_mover_as_tile(gray, origin, target, mover, spacing):
    """球接近模型落点时，用砖面的两侧确认落点，避免箭头跟着旋转球。"""
    if np.linalg.norm(target - mover) > 0.38 * spacing:
        return target
    patch, offset = rail_patch(gray, origin, target, spacing)
    if patch.size == 0:
        return target
    floor = cv2.GaussianBlur(patch, (0, 0), max(2.0, 0.055 * spacing))
    low, high = np.percentile(floor, (25, 82))
    if high - low < 40:
        return target
    limit = low + 0.50 * (high - low)

    def support(point):
        step = point - origin
        normal = np.array([-step[1], step[0]]) / np.linalg.norm(step)
        forward = origin - offset + np.linspace(0.52, 0.96, 6)[:, None] * step
        sides = np.array([-0.35, -0.26, 0.26, 0.35]) * spacing
        probes = np.rint(forward[:, None, :] + sides[None, :, None] * normal).astype(int)
        x, y = probes[..., 0], probes[..., 1]
        if (x < 0).any() or (y < 0).any() or (x >= floor.shape[1]).any() or (y >= floor.shape[0]).any():
            return 0.0
        values = floor[y, x]
        return float(min(np.median(values[:, :2]), np.median(values[:, 2:])))

    current = support(target)
    if current >= limit:
        return target
    for axis in sorted(rail_axes(patch, spacing), key=lambda a: -abs((target - origin) @ a)):
        along = float((target - origin) @ axis)
        if abs(along) < 0.50 * spacing:
            continue
        proposed = origin + math.copysign(spacing, along) * axis
        middle = np.rint(origin - offset + np.linspace(0.53, 0.94, 7)[:, None] * (proposed - origin)).astype(int)
        x, y = middle.T
        inside = (x >= 0) & (y >= 0) & (x < floor.shape[1]) & (y < floor.shape[0])
        if not inside.all():
            continue
        center_tone = float(np.median(floor[y, x]))
        track_support = 0.65 * support(proposed) + 0.35 * center_tone
        if track_support >= max(limit, current + 24):
            return proposed
    return None


class KeypointReviewTracker:
    def __init__(self, orbit, tick_hz, checkpoint):
        self.device = select_device()
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data.get("size") != [WIDTH, HEIGHT] or data.get("landmarks") not in (list(KEYS[:4]), list(KEYS)):
            raise ValueError("Use a compatible keypoint checkpoint from train_vision.py.")
        self.model = VisionKeypoints(len(data["landmarks"])).to(self.device, memory_format=torch.channels_last).eval()
        self.model.load_state_dict(data["weights"])
        if self.device.type == "cuda":
            # 先完成首轮 CUDA 初始化，再进入切回游戏的倒计时。
            with torch.inference_mode():
                warmup = torch.empty((1, 4, HEIGHT, WIDTH), device=self.device,
                                     memory_format=torch.channels_last).zero_()
                self.model(warmup)
            torch.cuda.synchronize(self.device)
        self.tick_hz = tick_hz
        self.orbit_radius = float(orbit["distance"])
        self.history = deque()
        self.reset()

    def reset(self):
        self.history.clear()
        self.previous = None
        self.previous_time = None
        self.orbit_scale = self.orbit_radius

    def _input(self, frame, timestamp):
        small = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.history and timestamp - self.history[-1][0] > 0.25:
            self.reset()
        self.history.append((timestamp, gray))
        reference_time = timestamp - MOTION_SECONDS
        while (len(self.history) > 1
               and abs(self.history[1][0] - reference_time) <= abs(self.history[0][0] - reference_time)):
            self.history.popleft()
        motion = cv2.absdiff(gray, self.history[0][1])
        features = torch.from_numpy(np.dstack((small, motion))).permute(2, 0, 1).unsqueeze(0)
        return features.to(self.device, memory_format=torch.channels_last).float() / 255

    @torch.inference_mode()
    def update(self, frame, gray, timestamp, may_advance=False):
        heatmaps = self.model(self._input(frame, timestamp))[0].cpu().numpy()
        height, width = frame.shape[:2]
        points, concentration = decode_heatmaps(heatmaps, width, height)
        center, mover = points[:2]
        gap = float(np.linalg.norm(mover - center))
        # 热图过散或距离明显不合理时，标为 UNKNOWN 供人工检查。
        if min(concentration[:2]) < 0.15 or not 0.52 * self.orbit_radius <= gap <= 1.75 * self.orbit_radius:
            self.previous = None
            return None
        targets = []
        origin = center
        for point, quality in zip(points[2:], concentration[2:]):
            distance = np.linalg.norm(point - origin)
            if quality < 0.15 or not 0.44 * gap <= distance <= 1.70 * gap:
                break
            corner = corner_tiles(gray, origin, point, gap)
            if corner:
                targets.extend(corner[:len(points) - 2 - len(targets)])
                break
            point = avoid_mover_as_tile(gray, origin, point, mover, gap)
            if point is None:
                break
            targets.append(point)
            origin = point
        theta = angle(mover - center)
        omega = alpha = 0.0
        advanced = False
        if self.previous is not None:
            elapsed = (timestamp - self.previous_time) * self.tick_hz
            shifted = np.linalg.norm(center - self.previous.center)
            if may_advance and self.previous.targets and shifted > 0.5 * gap:
                advanced = np.linalg.norm(center - self.previous.targets[0]) < 0.55 * gap
            if 0.5 <= elapsed <= 6 and shifted <= 1.7 * gap:
                omega = wrap_angle(theta - self.previous.theta - math.pi * advanced) / elapsed
                alpha = (omega - self.previous.omega) / elapsed
        self.orbit_scale = 0.90 * self.orbit_scale + 0.10 * gap
        self.previous = Geometry(center, mover, tuple(targets), theta, omega, alpha, 0.0,
                                 float(min(concentration[:2])), advanced)
        self.previous_time = timestamp
        return self.previous
