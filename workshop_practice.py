"""按谱面和格号学习局部踩点时机。只在局末更新，不读取谱面动作序列。"""

import json
from collections import deque

EARLY = {"TooEarly", "VeryEarly", "EarlyPerfect"}
LATE = {"TooLate", "VeryLate", "LatePerfect"}
GOOD = {"PerfectMinus", "XPerfect", "PerfectPlus"}


class BeatTracker:
    """从真实换格估计拍距。仅在有新鲜几何观测时补救漏按。"""
    def __init__(self):
        self.times = deque(maxlen=8)
        self.floor = self.speed = self.due = self.sent_floor = None
        self.period = None

    def track(self, floor, sample, speed):
        if sample.status != "running" or floor is None:
            return
        now = sample.captured_at
        if floor == self.floor:
            return
        if (self.floor is None or floor != self.floor + 1 or self.sent_floor != self.floor
                or not speed or not self.speed or not .65 < speed / self.speed < 1.55):
            self.times.clear()
        self.floor, self.speed = floor, speed
        self.due = self.period = None
        self.times.append(now)
        if len(self.times) < 6:
            return
        # 用多拍拟合抑制单帧抖动，每次换格重新锁相，避免长段累计漂移。
        n = len(self.times)
        mid = (n - 1) / 2
        period = sum((i-mid)*(t-now) for i,t in enumerate(self.times)) * 12 / (n*(n*n-1))
        center = sum(self.times) / n
        if not .065 <= period <= .32:
            return
        if max(abs(t-center-(i-mid)*period) for i,t in enumerate(self.times)) > min(.034, period*.27):
            return
        self.period = period
        self.due = center + (mid+1)*period

    def assist(self, floor, sample, action, tick):
        if action or self.due is None or sample.status != "running" or floor == self.sent_floor:
            return action
        # 到点时若旋转球还远离目标，说明节奏可能变化，不能按旧速盲打。
        remaining = self.due - sample.captured_at
        if not -tick <= remaining <= 1.45*tick:
            return action
        state = sample.state
        gap = float(state[6]) * (-1 if state[9] else 1)
        rate = abs(float(state[4]))
        return int(rate > .008 and -.025 <= gap <= min(.18, 1.35*rate))


class TimingMemory:
    # base 沿用原策略。其他动作表示在距离重合还有多少个控制周期时尝试按键。
    arms = ("base", "1.0", "1.5", "0.5", "2.0", "0.0")

    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.begin()

    def begin(self):
        self.beats = BeatTracker()
        self.active = {}
        self.pending = deque()
        self.feedback = {}
        self.tail = deque(maxlen=120)
        self.current = None
        self.wait_for_arc = False
        self.arm = "base"
        self.scheduled = set()
        self.paired = {}
        self.previous_gap = None

    def correction(self, floor):
        """谱面辅助使用独立的有界毫秒修正，不能把双押错误记到神经网络动作上。"""
        value = self.data.get(str(floor), {}).get("scheduled", {}).get("offset_ms", 0)
        return max(-12, min(12, value)) / 1000

    def choose(self, floor, sample, base):
        if sample.status != "running" or floor is None:
            return base
        key = str(floor)
        if key != self.current:
            self.current = key
            self.previous_gap = None
            # 折返重合时，刚换格就对齐不代表本拍已结束。先离开，再等下一次接近。
            self.wait_for_arc = abs(float(sample.state[6])) < .065 and sample.state[8] < .65
            stats = self.data.get(key, {}).get("scores", {})
            # 上下文老虎机。未试过的时机价值为 0，已成功的优先，失败后探索。
            order = list(self.arms)
            hint = self.data.get(key, {}).get("next")
            if hint in order:
                order.insert(0, order.pop(order.index(hint)))
            self.arm = max(order, key=lambda a: (sum(stats.get(a, [])) / max(1, len(stats.get(a, []))),
                                                 -len(stats.get(a, []))))
            if stats:
                self.active[key] = False
        if self.wait_for_arc:
            if abs(float(sample.state[6])) < .16:
                return 0
            self.wait_for_arc = False
        state = sample.state
        gap = float(state[6]) * (-1 if state[9] else 1)
        speed = abs(float(state[4]))
        previous, self.previous_gap = self.previous_gap, gap
        if self.arm == "base":
            # 高速过弯时可能在两次采样间越过目标。仅救回连续逼近且未发送的这一拍。
            if (not base and previous is not None and self.beats.sent_floor != floor
                    and .035 < speed < .24 and 0 < previous <= .32 and gap < previous
                    and -.08 <= gap <= min(.055, .7*speed)):
                return 1
            return base
        if self.active[key]:
            return 0
        if speed < .001:
            return base
        # 只在目标附近探索，禁止跨越半圈时把远处目标误判为已经到达。
        return int(-.10 <= gap <= min(.20, float(self.arm) * speed))

    def observe(self, floor, status, sent, result, now, press_at, judgments, control="base"):
        key = str(floor)
        matched = None
        self.tail.append((key, status, result))
        if sent:
            self.beats.sent_floor = floor
            if control.startswith("steady_") or control == "chord":
                self.scheduled.add(key)
            self.pending.append((key, press_at, control if key in self.scheduled else self.arm))
        while self.pending and now - self.pending[0][1] > .12:
            self.pending.popleft()
        # 太快可能不换格。按发送时间匹配，多个候选或丢包只记日志，不猜测归属。
        events = [j for j in judgments if j in EARLY | LATE | GOOD]
        if events or "Overflow" in judgments:
            if (len(events) == 2 and len(self.pending) == 1 and self.pending[0][2] == "chord"
                    and "Overflow" not in judgments):
                # 只将两条判定归到一组已发出的双押。不猜测哪个物理按键对应哪条评价。
                matched = self.pending[0][0]
                self.paired[matched] = tuple(events)
            elif len(events) == len(self.pending) == 1 and "Overflow" not in judgments:
                origin, _, arm = self.pending[0]
                matched = origin
                if events[0] not in GOOD or origin not in self.feedback:
                    self.feedback[origin] = (arm, events[0])
            self.pending.clear()
        if key in self.active and sent:
            self.active[key] = True
        if matched == key and events[0] == "TooEarly":
            self.wait_for_arc = True
            if key in self.active:
                self.active[key] = False
        return matched

    def finish(self, outcome, failed_floor):
        if outcome not in ("failed", "clear"):
            return ""
        notes = []
        def record(key, arm, reward):
            scores = self.data[key].setdefault("scores", {})
            history = scores.setdefault(arm, [])
            history.append(reward)
            del history[:-8]
            notes.append(f"floor={key} arm={arm} reward={reward:+d}")

        def learn_offset(key, control, events):
            misses = [j for j in events if j in EARLY | LATE]
            if not misses:
                return
            sc = self.data.setdefault(key, {}).setdefault("scheduled", {})
            for j in misses:
                sc[j] = sc.get(j, 0) + 1
            direction = int(any(j in EARLY for j in misses))-int(any(j in LATE for j in misses))
            sc["offset_ms"] = max(-12, min(12, sc.get("offset_ms", 0) + 4*direction))
            notes.append(f"floor={key} {control} {'/'.join(misses)} -> {sc['offset_ms']:+d} ms")

        for key, events in self.paired.items():
            learn_offset(key, "chord", events)
        for key, (arm, judgment) in self.feedback.items():
            if key in self.scheduled:
                learn_offset(key, arm, (judgment,))
                continue
            if judgment in GOOD and key not in self.data:
                continue
            entry = self.data.setdefault(key, {})
            entry[judgment] = entry.get(judgment, 0) + 1
            if judgment in GOOD:
                record(key, arm, 1)
                entry["next"] = arm
            else:
                record(key, arm, -1)
                # 提前量越小越晚按。以一帧为初始参考，每次试探半帧。
                offset = 1.0 if arm == "base" else float(arm)
                offset += -.5 if judgment in EARLY else .5
                entry["next"] = str(min(2., max(0., offset)))
                notes.append(f"{judgment} -> {entry['next']} ticks")
        if outcome == "failed" and failed_floor is not None:
            key = str(failed_floor)
            entry = self.data.setdefault(key, {})
            rows = [(s, r) for k, s, r in self.tail if k == key]
            # 传感器断流或按键未发出不能作为策略时机错误的证据。
            if not rows or not any(s == "running" for s, _ in rows) or (
                    len(rows) >= 4 and all(s == "unknown" for s, _ in rows[-4:])):
                cause = "missing_observation"
            elif any(r in ("stale", "pulse_blocked", "cooldown", "focus_lost") for _, r in rows):
                cause = "blocked_input"
            elif key in self.scheduled:
                cause = "schedule_error"
            elif key in self.feedback:
                cause = "judged"
            else:
                cause = "timing"
                record(key, self.arm if key == self.current else "base", -1)
            entry[cause] = entry.get(cause, 0) + 1
            notes.append(f"floor={key} {cause} x{entry[cause]}")
        if notes:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            temp.replace(self.path)
        return " | ".join(notes)
