"""MSS 采集、双星和轨道几何、HUD 进度估计、可校准画面状态。"""

from dataclasses import dataclass
import math
from time import perf_counter

import cv2
import numpy as np

from config import LOOKAHEAD, OBS_SIZE, ROOT


def wrap_angle(delta):
    return math.atan2(math.sin(delta), math.cos(delta))


def angle(vector):
    return math.atan2(vector[1], vector[0])


def crop(frame, box):
    x, y, w, h = box
    return frame[y:y+h, x:x+w]


def read_image(relative_path):
    return cv2.imdecode(np.fromfile(ROOT / relative_path, dtype=np.uint8), cv2.IMREAD_COLOR)


def glyphs(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if np.count_nonzero(mask) > mask.size / 2:
        mask = cv2.bitwise_not(mask)
    # 去掉星点一类的小噪声，同时保留百分比中的小数点。
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    minimum_area = max(2, round(mask.shape[0] * 0.12))
    kept = stats[:, cv2.CC_STAT_AREA] >= minimum_area
    kept[0] = False
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    glyph_height = np.max(heights[kept], initial=0)
    if not glyph_height:
        return []
    tops = stats[:, cv2.CC_STAT_TOP]
    tall = kept & (heights >= 0.65 * glyph_height)
    top, bottom = np.median(tops[tall]), np.median((tops + heights)[tall])
    kept &= (tops + heights >= top + 1) & (tops < bottom + 1)
    # 框边上被截断的 HUD 分隔竖线不属于数字。
    kept &= ~((stats[:, cv2.CC_STAT_LEFT] == 0) & (stats[:, cv2.CC_STAT_WIDTH] <= 2))
    mask[~kept[components]] = 0
    columns = np.any(mask, axis=0).astype(np.int8)
    edges = np.diff(np.pad(columns, 1))
    samples = []
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        section = mask[:, left:right]
        rows = np.flatnonzero(np.any(section, axis=1))
        symbol = section[rows[0]:rows[-1]+1]
        height, width = symbol.shape
        scale = 20 / max(height, width)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        canvas = np.zeros((24, 24), dtype=np.uint8)
        x, y = (24 - w) // 2, (24 - h) // 2
        canvas[y:y+h, x:x+w] = cv2.resize(symbol, (w, h), interpolation=cv2.INTER_NEAREST)
        samples.append(canvas)
    return samples


class ProgressReader:
    def __init__(self, profile, direction):
        self.box = profile["progress"]
        self.digit_box = profile.get("digit_roi", self.box)
        self.direction = direction
        self.bar = profile.get("bar_colors")
        self.samples = [
            (char, np.asarray(bitmap, dtype=np.uint8))
            for char, bitmaps in profile.get("digit_samples", {}).items()
            for bitmap in bitmaps
        ]
        glyphs_ready = set(profile.get("digit_samples", {})) >= set("0123456789%")
        if self.samples and (glyphs_ready or self.bar is None):
            self.source = "numeric_hud"
        elif self.bar is not None:
            self.source = "bar_hud"
        else:
            self.source = "verified_hits"

    def read(self, frame):
        if self.source == "bar_hud":
            image = crop(frame, self.box)
            # 以颜色样本区分已填充与空轨，按有效列数估计填充长度。
            colors = np.median(image, axis=0)
            fill = np.linalg.norm(colors - self.bar["fill"], axis=1)
            empty = np.linalg.norm(colors - self.bar["empty"], axis=1)
            if np.mean(np.minimum(fill, empty) < 45) < 0.85:
                return None
            filled = (fill < empty) if self.direction == "ltr" else (fill < empty)[::-1]
            width = filled.size
            first_gap = np.flatnonzero(~filled)
            length = int(first_gap[0]) if first_gap.size else width
            # 若填充不是连续的左到右（或右到左），拒绝把遮挡当作进度。
            if np.count_nonzero(filled[length:]) > max(2, width * 0.04):
                return None
            return 100.0 * length / width
        if self.source != "numeric_hud":
            return None
        chars = []
        for bitmap in glyphs(crop(frame, self.digit_box)):
            scores = {}
            for label, sample in self.samples:
                error = np.mean(bitmap != sample)
                scores[label] = min(scores.get(label, 1.0), error)
            ranked = sorted((error, char) for char, error in scores.items())
            error, char = ranked[0]
            if error > 0.13 or (len(ranked) > 1 and ranked[1][0] - error < 0.015):
                return None
            chars.append(char)
        text = "".join(chars)
        if not text.endswith("%"):
            return None
        number = text[:-1].replace(",", ".")
        if not number.replace(".", "", 1).isdigit():
            return None
        value = float(number)
        return value if 0 <= value <= 100 else None


class StatusDetector:
    def __init__(self, profile, config):
        self.config = config
        self.templates = {}
        for label, sample in profile.get("templates", {}).items():
            data = read_image(sample["path"])
            if data is None:
                raise ValueError(f"Cannot read {label} template: {sample['path']}")
            image = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)
            self.templates[label] = (sample["box"], image)
        self.reset()

    def reset(self):
        self.candidate = None
        self.frames = 0

    def detect(self, gray):
        best_label, best_score = None, self.config.template_threshold
        for label, ((x, y, w, h), template) in self.templates.items():
            patch = gray[max(0, y-4):y+h+4, max(0, x-4):x+w+4]
            score = float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max())
            if score >= best_score:
                best_label, best_score = label, score
        self.frames = self.frames + 1 if best_label == self.candidate else 1
        self.candidate = best_label
        if best_label is None:
            return None
        return best_label if self.frames >= self.config.terminal_frames else "transition"


@dataclass
class Geometry:
    center: np.ndarray
    mover: np.ndarray
    targets: tuple
    theta: float
    omega: float
    alpha: float
    reverse_hint: float
    confidence: float
    advanced: bool


class OrbitTracker:
    def __init__(self, orbit, tick_hz):
        self.anchor_seed = np.array(orbit["center"], dtype=float)
        self.orbit_radius = float(orbit["distance"])
        self.ball_radius = float(orbit["radius"])
        self.tick_hz = tick_hz
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_time = None
        self.came_from = None
        self.missing = 0
        self.anchor = self.anchor_seed.copy()
        self.orbit_scale = self.orbit_radius
        self.last_tile_color = None
        self.targets_seen_at = None

    def _contours(self, frame, gray):
        radius = self.orbit_scale
        x, y = self.anchor
        reach = max(80, 3.2 * radius)
        if self.missing >= 6:
            x, y = self.anchor_seed
            reach = max(reach, (6 + 0.8 * self.missing) * radius)
        height, width = gray.shape
        x0, y0 = max(0, int(x-reach)), max(0, int(y-reach))
        x1, y1 = min(width, int(x+reach)), min(height, int(y+reach))
        gray_patch = gray[y0:y1, x0:x1]
        color = frame[y0:y1, x0:x1]
        if radius >= 70:
            # 高分辨率下减小纹理带来的轮廓数，输出仍以原始像素表示。
            color = cv2.resize(color, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        luminance = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY) if radius >= 70 else gray_patch
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        edges = cv2.bitwise_or(cv2.Canny(luminance, 35, 95), cv2.Canny(hsv[:, :, 1], 40, 100))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if radius >= 70:
            contours = [contour * 2 for contour in contours]
        return contours, gray_patch, np.array([x0, y0])

    def _arc_candidates(self, gray_patch, offset, radius):
        # 拖尾可能让球的轮廓不闭合。Hough 投票只需可见圆弧。
        reduced = cv2.resize(gray_patch, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(reduced, (5, 5), 0)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, 1, max(3, 0.6 * radius),
            param1=65, param2=15, minRadius=max(2, round(0.32 * radius)),
            maxRadius=max(4, round(0.71 * radius)),
        )
        if circles is None:
            return []
        return [(circle[:2] * 2 + offset, 0.80 - 0.25 * abs(circle[2] * 2 / radius - 1))
                for circle in circles[0, :24]]

    def _near_anchor(self, gray_patch, offset, reach):
        x, y = self.anchor - offset
        h, w = gray_patch.shape
        left, top = max(0, int(x - reach)), max(0, int(y - reach))
        return (gray_patch[top:min(h, int(y + reach)), left:min(w, int(x + reach))],
                offset + np.array([left, top]))

    def _seam_tiles(self, gray_patch, offset):
        # 相邻砖常连成一条轮廓。用长度、间隔和方向相符的砖缝推定砖中心。
        scale = self.orbit_scale
        if scale < 18:
            return []
        edges = cv2.Canny(cv2.GaussianBlur(gray_patch, (5, 5), 0), 25, 60)
        lines = cv2.HoughLinesP(edges, 1, math.pi / 180, max(12, round(0.17 * scale)),
                               minLineLength=round(0.28 * scale), maxLineGap=round(0.095 * scale))
        if lines is None:
            return []
        endpoints = lines.reshape(-1, 2, 2).astype(np.float32)
        vectors = endpoints[:, 1] - endpoints[:, 0]
        lengths = np.linalg.norm(vectors, axis=1)
        chosen = np.flatnonzero((lengths >= 0.28 * scale) & (lengths <= 1.25 * scale))
        chosen = chosen[np.argsort(-lengths[chosen])[:64]]
        lengths = lengths[chosen]
        directions = vectors[chosen] / lengths[:, None]
        centers = endpoints[chosen].mean(axis=1) + offset
        offsets = centers[None, :, :] - centers[:, None, :]
        along = np.einsum("ijk,ik->ij", offsets, directions)
        across = np.linalg.norm(offsets - along[:, :, None] * directions[:, None, :], axis=2)
        pairs = np.triu(
            (np.abs(directions @ directions.T) >= 0.97) & (np.abs(along) < 0.32 * scale)
            & (across >= 0.73 * scale) & (across <= 1.24 * scale)
            & (lengths[:, None] >= 0.55 * scale),
            k=1,
        )
        tiles = []
        for first, second in np.argwhere(pairs):
            # 两缝部分遮挡时，以较长一缝的中点确定砖在缝方向上的坐标。
            point = centers[first] + (offsets[first, second] - along[first, second] * directions[first]) / 2
            if all(np.linalg.norm(point - tile) > 0.22 * scale for tile in tiles):
                tiles.append(point)
        return tiles

    def _candidates(self, frame, gray):
        contours, gray_patch, offset = self._contours(frame, gray)
        balls, tiles = [], []
        radius = self.ball_radius * self.orbit_scale / self.orbit_radius
        scale = self.orbit_scale
        visible_radii = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < max(9.0, radius**2 * 0.32):
                continue
            perimeter = cv2.arcLength(contour, True)
            center, size = cv2.minEnclosingCircle(contour)
            shape = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
            point = np.array(center) + offset
            circularity = 4 * math.pi * area / max(perimeter**2, 1.0)
            if len(shape) >= 5 and 0.52 * radius <= size <= 1.75 * radius and circularity >= 0.59:
                balls.append((point, circularity - 0.25 * abs(size / radius - 1)))
                if np.linalg.norm(point - self.anchor) <= 1.35 * scale:
                    visible_radii.append(size)
            if len(shape) == 4 and cv2.isContourConvex(shape) and 0.23 * self.orbit_scale <= size <= 0.96 * self.orbit_scale:
                _, (w, h), _ = cv2.minAreaRect(contour)
                if min(w, h) >= 0.38 * max(w, h) and area >= 0.65 * w * h:
                    tiles.append(point)
        if not any(min(np.linalg.norm(a - self.anchor), np.linalg.norm(b - self.anchor)) < 1.15 * scale
                   and 0.65 * scale <= np.linalg.norm(a - b) <= 1.40 * scale
                   for i, (a, _) in enumerate(balls) for b, _ in balls[i+1:]):
            local, local_offset = self._near_anchor(gray_patch, offset, 2.45 * scale)
            arc_radius = float(np.median(visible_radii)) if visible_radii else radius
            balls.extend(self._arc_candidates(local, local_offset, arc_radius))
        if sum(np.linalg.norm(tile - self.anchor) < 2.7 * scale for tile in tiles) < 2:
            local, local_offset = self._near_anchor(gray_patch, offset, 2.95 * scale)
            tiles.extend(self._seam_tiles(local, local_offset))
        balls.sort(key=lambda item: item[1], reverse=True)
        distinct = []
        for point, merit in balls:
            if all(np.linalg.norm(point - old) > 0.7 * radius for old, _ in distinct):
                distinct.append((point, merit))
            if len(distinct) == 24:
                break
        return distinct, tiles

    def _pair(self, balls, tiles, timestamp, may_advance):
        scale = self.orbit_scale
        previous = self.previous
        references = [self.anchor]
        if previous is not None and may_advance and previous.targets:
            references.append(previous.targets[0])
        surface = list(tiles)
        if previous is None:
            # 初次辨别角色时，允许一颗球挡住本格。用相邻砖外推一个轨面位置，
            # 只用于判断哪个球在轨面上，后续路径仍来自实际识别出的砖。
            for i, origin in enumerate(tiles):
                for neighbor in tiles[i+1:]:
                    delta = neighbor - origin
                    if 0.80 * scale <= np.linalg.norm(delta) <= 1.20 * scale:
                        surface.extend((origin - delta, neighbor + delta))
        best = None
        for center, center_merit in balls:
            reference_error = min(np.linalg.norm(center - ref) for ref in references) / scale
            if reference_error > (1.4 if self.missing else 1.10 if previous is None else 0.84):
                continue
            tile_error = min((np.linalg.norm(center - tile) for tile in surface), default=scale) / scale
            for mover, mover_merit in balls:
                vector = mover - center
                gap = np.linalg.norm(vector)
                if not 0.55 * scale <= gap <= 1.53 * scale:
                    continue
                anchor_weight = 1.2 if previous is None else 2.1
                merit = center_merit + mover_merit - anchor_weight * reference_error - 2 * abs(gap / scale - 1)
                merit -= (1.75 if previous is None and surface else 0.28) * min(tile_error, 1)
                if previous is not None:
                    # 连续帧角度可区分固定球和运动球，踩下一格后允许两球交换角色。
                    elapsed = min(3.0, (timestamp - self.previous_time) * self.tick_hz)
                    flip = math.pi if np.linalg.norm(center - self.anchor) > 0.55 * scale else 0.0
                    expected = previous.theta + elapsed * previous.omega + flip
                    merit -= 0.22 * abs(wrap_angle(angle(vector) - expected))
                if best is None or merit > best[0]:
                    best = merit, center, mover, gap
        return best

    def _next_tile(self, origin, tiles, excluded, heading=None):
        scale = self.orbit_scale
        candidates = []
        for point in tiles:
            distance = np.linalg.norm(point - origin)
            if not 0.60 * scale <= distance <= 1.40 * scale:
                continue
            if any(np.linalg.norm(point - old) < 0.50 * scale for old in excluded):
                continue
            score = abs(distance / scale - 1.0)
            if heading is not None:
                score += 0.23 * abs(wrap_angle(angle(point - origin) - heading))
            candidates.append((score, point))
        return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None

    def update(self, frame, gray, timestamp, may_advance=False):
        balls, tiles = self._candidates(frame, gray)
        pair = self._pair(balls, tiles, timestamp, may_advance)
        if pair is None or pair[0] < 0.18:
            self.missing += 1
            return None
        merit, center, mover, gap = pair
        previous = self.previous
        shift = center - self.anchor
        advanced = bool(
            may_advance and not self.missing and previous is not None and previous.targets
            and np.linalg.norm(shift) > 0.54 * self.orbit_scale
            and np.linalg.norm(center - previous.targets[0]) < 0.40 * self.orbit_scale
        )
        if advanced:
            self.came_from = self.anchor
        elif self.came_from is not None:
            self.came_from += shift
        excluded = [] if self.came_from is None else [self.came_from]
        heading = None
        if previous is not None and previous.targets:
            prior_target = previous.targets[1] if advanced and len(previous.targets) > 1 else previous.targets[0]
            heading = angle(prior_target - (center if advanced else self.anchor))
        target = self._next_tile(center, tiles, excluded, heading)
        targets = ()
        reverse_hint = 0.0
        confidence = float(np.clip(merit / 1.5, 0, 1))
        if target is not None:
            self.targets_seen_at = timestamp
            targets = (target,)
            following = self._next_tile(target, tiles, [center, *excluded], angle(target - center))
            if following is not None:
                targets = (target, following)
            x, y = np.round(target).astype(int)
            patch = frame[max(0, y-4):y+5, max(0, x-4):x+5]
            color = np.median(patch, axis=(0, 1))
            if self.last_tile_color is not None:
                reverse_hint = min(1.0, np.linalg.norm(color - self.last_tile_color) / 180)
            self.last_tile_color = color
        elif (not advanced and previous is not None and previous.targets
              and self.targets_seen_at is not None and timestamp - self.targets_seen_at <= 0.09):
            # 球接近落脚点时会暂时遮住砖缝。短时间沿球心位移补偿镜头移动。
            targets = tuple(point + shift for point in previous.targets)
            confidence *= 0.65
        theta = angle(mover - center)
        omega = alpha = 0.0
        if previous is not None and not self.missing:
            frames = max(0.5, (timestamp - self.previous_time) * self.tick_hz)
            # 球交换角色会翻转观测向量 π，扣除翻转后再估计角速度。
            omega = wrap_angle(theta - previous.theta - math.pi * advanced) / frames
            alpha = (omega - previous.omega) / frames
        self.orbit_scale = 0.90 * self.orbit_scale + 0.10 * gap
        self.anchor, self.previous_time, self.missing = center, timestamp, 0
        self.previous = Geometry(center, mover, targets, theta, omega, alpha,
                                 reverse_hint, confidence, advanced)
        return self.previous


@dataclass
class VisualSample:
    state: np.ndarray
    status: str
    progress: float | None
    geometry: Geometry | None
    captured_at: float
    frame: np.ndarray


def observation(geometry, scale, elapsed, cooldown):
    """保留原 11 项的顺序，附加第 3~5 格转角和可见深度，区分直道与缺失。"""
    state = np.zeros(OBS_SIZE, dtype=np.float32)
    if geometry is None:
        return state
    dx, dy = (geometry.mover - geometry.center) / scale
    turns = np.zeros(LOOKAHEAD, dtype=np.float32)
    point, heading = geometry.center, geometry.theta
    for i, target in enumerate(geometry.targets[:LOOKAHEAD]):
        ahead = angle(target - point)
        turns[i] = wrap_angle(ahead - heading) / math.pi
        point, heading = target, ahead
    depth = len(geometry.targets)
    state[:11] = (dx, dy, math.sin(geometry.theta), math.cos(geometry.theta),
                  geometry.omega / math.pi, geometry.alpha / math.pi,
                  turns[0], turns[1], min(1, elapsed / (4 * cooldown)),
                  geometry.reverse_hint, geometry.confidence * min(depth, 2) / 2)
    state[11:-1] = turns[2:]
    state[-1] = depth / LOOKAHEAD
    return np.clip(state, -1, 1, out=state)


class VisionPerception:
    def __init__(self, profile, config, tracker=None):
        from mss import MSS

        self.region = profile["main"]
        self.tracker = tracker if tracker is not None else OrbitTracker(profile["orbit"], config.tick_hz)
        self.status = StatusDetector(profile, config)
        self.progress = ProgressReader(profile, config.progress_direction)
        self.cooldown = config.cooldown_ms / 1000
        self.capture = MSS()

    def reset(self, keep_status=False):
        self.tracker.reset()
        if not keep_status:
            self.status.reset()

    def read(self, last_press=None, pending=False):
        shot = self.capture.grab(self.region)
        captured_at = perf_counter()
        frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        status = self.status.detect(gray)
        geometry = self.tracker.update(frame, gray, captured_at, pending) if status is None else None
        if geometry is not None:
            status = "running"
        elapsed = captured_at - last_press if last_press is not None else math.inf
        state = observation(geometry, self.tracker.orbit_scale, elapsed, self.cooldown)
        progress = self.progress.read(frame)
        if status == "clear":
            progress = 100.0
        return VisualSample(state, status or "unknown", progress, geometry, captured_at, frame)

    def close(self):
        self.capture.close()


def telemetry_overlay(sample, detail):
    """在独立小图中显示逻辑轨迹。坐标系与真实镜头的缩放、旋转相互独立。"""
    frame = sample.frame.copy()
    height, width = frame.shape[:2]
    scale = min(width/1280, height/720)
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = round(182*scale)
    x, y = round(16*scale), height-round(52*scale)-size
    if size < 50:
        return frame
    dark, cyan, white = (42, 29, 18), (229, 215, 66), (245, 249, 252)
    cv2.rectangle(frame, (x, y), (x+size, y+size), dark, -1)
    cv2.putText(frame, "LOCAL TRACK", (x+8, y+round(18*scale)), font, .44*scale, white, 1, cv2.LINE_AA)
    g = sample.geometry
    if g is not None:
        points = np.array([g.center, g.mover, *g.targets])
        mid = (points.max(0)+points.min(0))*.5
        factor = size*.74 / max(2, float(np.ptp(points, axis=0).max()))
        coords = ((points-mid)*factor+[x+size*.5, y+size*.54]).round().astype(int)
        pivot, moving, *path = map(tuple, coords)
        start = pivot
        for end in path:
            cv2.arrowedLine(frame, start, end, cyan, 2, cv2.LINE_AA, tipLength=.24)
            start = end
        cv2.line(frame, pivot, moving, white, 1, cv2.LINE_AA)
        cv2.circle(frame, pivot, max(3,round(6*scale)), (70, 106, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, moving, max(3,round(6*scale)), (255, 156, 62), -1, cv2.LINE_AA)
    percent = "--" if sample.progress is None else f"{sample.progress:.2f}%"
    caption = f"{sample.status.upper()}   {percent}     {detail}"
    bottom = height - round(8*scale)
    cv2.rectangle(frame, (x, y+size), (width-x, bottom), dark, -1)
    cv2.putText(frame, caption, (x+8, bottom-round(15*scale)), font, .62*scale, white, 1, cv2.LINE_AA)
    return frame


def draw_overlay(sample, detail="", text_at_bottom=False):
    frame = sample.frame.copy()
    geometry = sample.geometry
    if geometry is not None:
        center, mover = (tuple(np.round(point).astype(int)) for point in (geometry.center, geometry.mover))
        cv2.circle(frame, center, 9, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, mover, 9, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.line(frame, center, mover, (0, 150, 255), 2, cv2.LINE_AA)
        start = center
        for target in geometry.targets:
            end = tuple(np.round(target).astype(int))
            cv2.arrowedLine(frame, start, end, (255, 220, 30), 2, cv2.LINE_AA, tipLength=0.23)
            start = end
    progress = "--" if sample.progress is None else f"{sample.progress:.2f}%"
    quality = f"conf={geometry.confidence:.2f}  omega={geometry.omega:+.3f}" if geometry else ""
    scale = max(0.55, frame.shape[1] / 1100)
    margin, line_height = round(9 * scale), round(32 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, round(scale * 1.4))
    lines = [f"{sample.status.upper()}  progress={progress}  {quality}"]
    if detail:
        lines.append(detail)
    top = max(0, frame.shape[0] - (len(lines) + 1) * line_height) if text_at_bottom else 0
    for index, line in enumerate(lines):
        (width, height), baseline = cv2.getTextSize(line, font, scale, thickness)
        x, y = margin * 2, top + margin + height + line_height * index
        cv2.rectangle(frame, (margin, y - height - margin // 2),
                      (x + width + margin, y + baseline), (18, 18, 18), cv2.FILLED)
        cv2.putText(frame, line, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame
