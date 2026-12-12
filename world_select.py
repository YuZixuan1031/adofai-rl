"""同关重进。只在通关后的选关画面等球，不在地图上寻路。"""

import cv2
import numpy as np


def _patch(frame, center, side):
    x, y = np.rint(center).astype(int)
    if x < side or y < side or x + side >= frame.shape[1] or y + side >= frame.shape[0]:
        return None
    return frame[y-side:y+side+1, x-side:x+side+1]


def _square(patch):
    # 方砖四角都有亮砖面，八角传送格的四角露出暗背景。
    if patch is None:
        return False
    n = max(2, len(patch) // 9)
    return all(np.median(part.max(axis=2)) > 120 for part in
               (patch[:n, :n], patch[:n, -n:], patch[-n:, :n], patch[-n:, -n:]))


def _distances(frame):
    # 用实心高饱和区域的内切圆，排除细尾迹和虚线，不指定红蓝球角色。
    b, g, r = cv2.split(frame)
    chroma = cv2.subtract(cv2.max(b, cv2.max(g, r)), cv2.min(b, cv2.min(g, r)))
    return cv2.distanceTransform((chroma > 140).astype(np.uint8), cv2.DIST_L2, 5)


def _centered(patch, radius, tolerance):
    if not _square(patch):
        return False
    dist = _distances(patch)
    _, size, _, loc = cv2.minMaxLoc(dist)
    return (.80 * radius <= size <= 1.22 * radius
            and np.linalg.norm(np.array(loc) - len(patch)//2) <= tolerance * radius)


class PortalSelector:
    def __init__(self, mode):
        # 屏幕坐标向下为正。官方第 6～12 章入口在下方，自制入口在左侧。
        self.direction = np.array({"official": (0, -1), "official_down": (0, 1), "custom": (-1, 0)}[mode])
        self.clear_lock()

    def clear_lock(self):
        self.pivot = None

    def _locate(self, frame, now):
        # 先确认支点及未被球遮挡的亮白入口。两张图中格距约为球半径的 2.94 倍。
        small = cv2.resize(frame, (960, round(frame.shape[0] * 960 / frame.shape[1])))
        dist = _distances(small)
        peaks = (dist >= 12) & (dist <= 27) & (dist == cv2.dilate(dist, np.ones((9, 9), np.uint8)))
        scale = frame.shape[1] / 960
        for y, x in np.argwhere(peaks):
            radius = float(dist[y, x]) * scale
            pivot = np.array([x, y]) * scale
            target = pivot + self.direction * (2.94 * radius)
            side = round(1.34 * radius)
            tile = _patch(frame, target, side)
            if not _square(_patch(frame, pivot, side)) or not _square(tile):
                continue
            core = _patch(frame, target, round(.38 * radius))
            if np.mean(core.min(axis=2) > 205) < .72:
                continue
            # 光球外围有高饱和光圈，排除结算画面上的大块白色背景。
            yy, xx = np.ogrid[-side:side+1, -side:side+1]
            ring = np.hypot(yy, xx) / radius
            if np.median(np.ptp(tile, axis=2)[(ring > .88) & (ring < 1.15)]) < 70:
                continue
            self.pivot, self.target = pivot, target
            self.radius, self.side, self.since = radius, side, now
            return

    def aligned(self, frame, now):
        if self.pivot is None:
            self._locate(frame, now)
            return False
        if not _centered(_patch(frame, self.pivot, self.side), self.radius, .18):
            self.clear_lock()
            return False
        # 支点必须稳定至少 150 ms，动球中心距入口不超过约 0.16 格。
        return (now - self.since >= .15
                and _centered(_patch(frame, self.target, self.side), self.radius, .46))
