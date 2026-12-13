"""工坊练习辅助。按转角和曲速计算有效拍距，再用成功换格的实际时间校相。"""
from collections import defaultdict, deque
import json
import math
import re
from statistics import median
from time import perf_counter

from config import WORKSHOP


def read_chart(text):
    angles = re.search(r'"angleData"\s*:\s*(\[[^\]]*\])', text)
    song = re.search(r'"bpm"\s*:\s*([\d.]+)', text)
    if not song:
        return [], 0, {}
    if angles:
        path = json.loads(re.sub(r",\s*]", "]", angles[1]))
    else:
        # 旧格式中只使用明确可解码的方向，未知字符附近停用排拍。
        raw = re.search(r'"pathData"\s*:\s*"([^"]*)"', text)
        compass = dict(zip("REUQLZDC", range(0, 360, 45)))
        compass.update(J=30, H=150, T=60, G=120, M=330, N=210, B=300, F=240)
        path = [compass.get(c, 999) for c in raw[1]] if raw else []
    events = defaultdict(list)
    for obj in re.findall(r'\{[^{}]*"eventType"\s*:\s*"(?:Twirl|SetSpeed|Pause|Hold|FreeRoam|MultiPlanet|SetPlanetRotation)"[^{}]*\}', text):
        try:
            event = json.loads(obj, strict=False)
            events[int(event["floor"])].append(event)
        except (ValueError, TypeError, KeyError):
            # 无法解析时不使用可能错误的速度或旋向。
            return [], 0, {}
    return path, float(song[1]), events


class ChartHints:
    def __init__(self, item=None, *, text=None):
        if text is None:
            text = (WORKSHOP / str(item) / "main.adofai").read_text(encoding="utf-8-sig")
        path, bpm, events = read_chart(text)
        self.chords = set()
        self.sections = []
        self.durations = [None] * len(path)
        self.rates = [None] * len(path)
        self.short = set()
        self.logical = {}
        self.before_midspin = {f-1 for f, angle in enumerate(path) if f and angle == 999}
        self.controls = {}
        self.reset()
        ccw = False
        changes = set()
        for f, angle in enumerate(path):
            skip = False
            for e in events.get(f, []):
                kind = e["eventType"]
                if kind in ("MultiPlanet", "FreeRoam"):
                    # 不在双星模型适用范围内。
                    self.chords.clear()
                    return
                if kind == "Twirl":
                    ccw = not ccw
                    changes.add(f)
                elif kind == "SetSpeed":
                    if e.get("speedType") == "Bpm" or "bpmMultiplier" not in e:
                        bpm = float(e.get("beatsPerMinute", 0))
                    else:
                        bpm *= float(e["bpmMultiplier"])
                    changes.add(f)
                else:
                    skip = True
            if skip or not f or 999 in (angle, path[f-1]) or not 0 < bpm < math.inf:
                continue
            arc = (180 + (angle-path[f-1]) * (1 if ccw else -1)) % 360 or 360
            duration = arc / 180 * 60 / bpm
            self.durations[f] = duration
            self.rates[f] = bpm * 3
            self.logical[f] = math.radians(-angle)
            if arc <= 15.01 and duration <= .024:
                self.chords.add(f-1)
            elif arc <= 45.01 and duration <= .065:
                self.short.add(f)
            elif arc == 360:
                self.controls[f] = "steady_loop"
        self._find_patterns(changes)

    def _find_patterns(self, changes):
        """变速和反转很密集、但有效拍距稳定，即使作者没写 BPM 也能定位。"""
        n = len(self.durations)
        start = 0
        while start < n:
            period = self.durations[start]
            end = start + 1
            if period and .065 <= period <= .6:
                while (end < n and self.durations[end] and
                       abs(self.durations[end] - period) < .001 * period):
                    end += 1
                events = sum(i in changes for i in range(start, end))
                linked = bool(self.sections and self.sections[-1][1] == start)
                if end-start >= 12 and (events >= 4 or linked):
                    rate = round(60 / period, 3)
                    self.sections.append((start, end, rate))
                    for f in range(start, end):
                        self.controls[f] = f"steady_{rate:g}"
                    # 极慢展示格判定窗很宽。起拍必须回溯至展示格之前，不能沿用早按的时间。
                    prev = self.durations[start-1] if start else None
                    if prev and prev > 3 * period and not linked:
                        self.controls[start-1] = "steady_lead"
            start = end

    def reset(self):
        self.last_floor = self.due = self.sent_floor = None
        self.chord_at = None
        self.history = deque(maxlen=8)
        self.scale = 1.0

    def _predict(self, floor):
        # 历史时间均来自换格成功的按键，不使用画面首次可见的时刻作为拍点。
        estimates, ratios = [], []
        for source, pressed in self.history:
            spans = self.durations[source:floor+1]
            if spans and all(spans):
                estimates.append((pressed, sum(spans)))
        if len(estimates) < 3:
            return None
        # 用跨多拍的时间比识别实际播放倍速，避免将单帧抖动解释为变速。
        t, distance = estimates[-1]
        for prev, total in estimates[:-1]:
            if total-distance > .5:
                ratios.append((t-prev)/(total-distance))
        if len(ratios) >= 3:
            ratio = median(ratios)
            if .5 <= ratio <= 2 and abs(ratio-1) > .045 and max(ratios)-min(ratios) < .06:
                self.scale = ratio
        times = [p + d*self.scale for p, d in estimates]
        center = median(times)
        return center if median(abs(v-center) for v in times) <= .025 else None

    def choose(self, floor, sample, action, last_press, tick, *, now=None, correction=0.):
        if sample.status != "running" or floor is None:
            return 0, None
        if floor == self.sent_floor:
            return 0, "pending"
        now = perf_counter() if now is None else now
        if floor != self.last_floor:
            self.chord_at = None
            consecutive = self.last_floor == floor-1
            if not consecutive:
                self.history.clear()
                self.due = None
            elif last_press is not None and -.03 <= sample.captured_at-last_press <= .10:
                self.history.append((floor, last_press))
            self.last_floor = floor
            if floor in self.controls:
                if self.due is not None and consecutive:
                    self.due += self.durations[floor] * self.scale
                else:
                    self.due = self._predict(floor)
                if self.due is None and self.controls[floor] != "steady_lead" and self.history:
                    self.due = self.history[-1][1] + self.durations[floor]*self.scale
            else:
                self.due = None
        if self.due is not None:
            if (self.controls[floor] not in ("steady_lead", "steady_loop")
                    and now >= self.due - tick and hasattr(sample, "state")):
                # 帧卡顿会让游戏时钟短暂落后。只在预定到点、遥测仍差一大段时延后。
                gap = float(sample.state[6]) * (-180 if sample.state[9] else 180)
                remaining = gap * self.scale / self.rates[floor]
                estimate = sample.captured_at + remaining
                if .026 < estimate-self.due <= self.durations[floor]*self.scale and gap > 0:
                    self.due = estimate
            # 超时或格序错位时交还实时策略，禁止补发积压按键。
            if now - self.due <= max(.045, 2*tick):
                return int(now >= self.due + correction - tick*.5), self.controls[floor]
            self.due = None
            self.history.clear()
        if floor in self.chords and (action or self.chord_at is not None):
            # 以两次理论到点的中间位置为双押中心。等待一帧也不丢弃原策略的动作。
            if self.chord_at is None:
                gap = float(sample.state[6]) * (-180 if sample.state[9] else 180)
                spin = self.rates[floor]
                first = gap*self.scale/spin if spin and abs(gap) < 45 else 0.
                target = first + self.durations[floor+1]*self.scale/2 + correction
                self.chord_at = sample.captured_at + min(.04, target)
            return int(now >= self.chord_at - tick*.5), "chord"
        if floor in self.short and last_press is not None:
            # 短弧可能在第一帧就已对齐，不能沿用 360° 重叠格的离开后再按规则。
            dt = self.durations[floor]*self.scale
            if now-last_press <= dt+.045:
                return int(now-last_press >= dt+correction-tick*.5), "steady_short"
        return action, None
