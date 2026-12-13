"""本机 UMM 只读观测。单独运行只检查数据，不监听按键、不发按键、不录视频。"""

import argparse
import csv
import ctypes
from datetime import datetime
import math
import re
from functools import lru_cache
import socket
import struct
import time

import numpy as np

from config import GameConfig, LOGS, LOOKAHEAD
from vision_perception import Geometry, VisualSample, angle, observation, wrap_angle

ADDRESS = ("127.0.0.1", 39681)
PACKET = struct.Struct(f"<4s6i{4 + 2 * LOOKAHEAD}f")
STATUS = ("unknown", "ready", "running", "failed", "clear")
HITS = struct.Struct("<4sii8B")
MARGINS = ("TooEarly", "VeryEarly", "EarlyPerfect", "PerfectMinus", "XPerfect",
           "PerfectPlus", "LatePerfect", "VeryLate", "TooLate", "Multipress",
           "FailMiss", "FailOverload", "Auto", "OverPress", "Midspin", "FailedFloor")


def foreground_pid():
    user = ctypes.windll.user32
    user.GetForegroundWindow.restype = ctypes.c_void_p
    process = ctypes.c_ulong()
    user.GetWindowThreadProcessId(ctypes.c_void_p(user.GetForegroundWindow()), ctypes.byref(process))
    return process.value


@lru_cache(maxsize=64)
def level_label(extra):
    # BinaryWriter 写入一个布尔值和两个带 7 位长度前缀的 UTF-8 字符串。
    if not extra:
        return None
    pos = 1
    names = []
    for _ in range(2):
        size = 0
        for shift in range(0, 35, 7):
            if pos >= len(extra):
                return None
            b = extra[pos]
            pos += 1
            size |= (b & 127) << shift
            if b < 128:
                break
        if pos + size > len(extra):
            return None
        names.append(extra[pos:pos+size].decode("utf8", errors="replace"))
        pos += size
    for name in names:
        match = re.fullmatch(r"(?:scn)?(?:level|world)?\s*(\d+)[-_](\d+|X)", name.strip(), re.I)
        if match:
            chapter, part = match.groups()
            return f"{int(chapter)}-{'X' if extra[0] or part.upper() == 'X' else int(part)}"
    return " / ".join(names)


def decode(data, pid, tick):
    if len(data) < PACKET.size:
        return None
    magic, sender, sent, code, floor, count, ccw, *values = PACKET.unpack_from(data)
    age = ((tick - sent) & 0xffffffff) / 1000
    if (magic != b"ARL1" or sender != pid or age > 0.045 or not 0 <= code < len(STATUS)
            or count < 2 or not 0 <= floor < count or ccw not in (0, 1)
            or not all(math.isfinite(v) for v in values)):
        return None
    return STATUS[code], floor, count, ccw, values, age


class Telemetry:
    source = "game_floor"

    def __init__(self, config, region=None):
        self.config = config
        self.visual_offsets = {}
        self.logical_headings = {}
        self.progress = self
        self.region = region
        self.capture = None
        if region:
            from mss import MSS
            self.capture = MSS()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(ADDRESS)
            self.sock.setblocking(False)
        except OSError:
            self.close()
            raise
        self.reset()

    def reset(self, keep_status=False):
        self.previous = None
        self.floor = None
        self.count = None
        self.level = None
        self.hit_count = self.window = None
        self.judgments = ()
        self.click = None
        self.speed = None
        self.last_at = None

    def read_extra(self, extra):
        if len(extra) >= HITS.size and extra[-HITS.size:][:4] == b"HITS":
            _, count, mode, *tail = HITS.unpack_from(extra, len(extra) - HITS.size)
            extra = extra[:-HITS.size]
            self.window = ("Lenient", "Normal", "Strict")[mode] if 0 <= mode <= 2 else None
            if count >= 0 and self.hit_count is not None and count > self.hit_count:
                n = count - self.hit_count
                self.judgments = tuple(MARGINS[i] if i < len(MARGINS) else "Unknown"
                                       for i in tail[-n:]) if n <= 8 else ("Overflow",)
            self.hit_count = count if count >= 0 else None
        self.level = level_label(extra)

    def latest(self):
        # 只读最新包。切窗、掉线、超时或前台进程不匹配时均不给出可按键状态。
        pid = foreground_pid()
        latest = None
        self.judgments = ()
        for _ in range(512):
            try:
                data, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            packet = decode(data, pid, ctypes.windll.kernel32.GetTickCount())
            if packet is not None:
                latest = packet
                extra = data[PACKET.size:]
        if latest is not None:
            self.read_extra(extra)
        return latest

    def read(self, last_press=None, pending=False):
        packet = self.latest()
        now = time.perf_counter()
        frame = None
        if self.capture is not None:
            frame = np.asarray(self.capture.grab(self.region))[:, :, :3].copy()
        geometry = None
        status, progress = "unknown", None
        if packet is not None:
            status, floor, count, ccw, values, age = packet
            self.count = count
            now -= age
            self.click, self.speed = values[2:4]
            progress = 100.0 if status == "clear" else min(99.99, 100 * (floor + 1) / count)
            if status == "running":
                geometry = self.geometry(values, floor, ccw, now, pending)
                if geometry is None:
                    status = "unknown"
            else:
                self.previous = None
            self.floor = floor
        elapsed = math.inf if last_press is None else now - last_press
        state = observation(geometry, 1, elapsed, self.config.cooldown_ms / 1000)
        return VisualSample(state, status, progress, geometry, now, frame)

    def geometry(self, values, floor, ccw, now, pending):
        mover = np.array(values[:2], dtype=float)
        radius = np.linalg.norm(mover)
        if radius < 1e-6:
            return None
        mover /= radius
        origin = np.zeros(2)
        targets = []
        point = origin
        for delta in np.reshape(values[4:], (-1, 2)):
            length = np.linalg.norm(delta)
            if not targets and floor in self.visual_offsets:
                logical = delta - self.visual_offsets[floor]
                if floor in self.logical_headings:
                    # 练习模式只对 PositionTrack 改过显示位置的格恢复原始方向。
                    heading = self.logical_headings[floor]
                    delta, length = np.array([math.cos(heading), math.sin(heading)]), 1.
                elif abs(length-1) > .05 and abs(np.linalg.norm(logical)-1) < .02:
                    delta, length = logical, np.linalg.norm(logical)
            if length < 1e-6:
                break
            point = point + delta / length
            targets.append(point)
        if not targets:
            return None
        # 换格由实际格号确认。按下但未推进时，绝不把它计成成功。
        theta = angle(mover)
        advanced = self.floor is not None and floor > self.floor
        omega = alpha = 0.0
        if self.previous is not None:
            frames = (now - self.last_at) * self.config.tick_hz
            if 0.25 <= frames <= 6:
                omega = wrap_angle(theta - self.previous.theta - math.pi * advanced) / frames
                alpha = (omega - self.previous.omega) / frames
            elif frames < 0.25:
                omega = self.previous.omega
        self.previous = Geometry(origin, mover, tuple(targets), theta, omega, alpha,
                                 float(ccw), 1.0, advanced and pending)
        self.last_at = now
        return self.previous

    def close(self):
        self.sock.close()
        if self.capture is not None:
            self.capture.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--log", action="store_true", help="Save state changes only, without any video.")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Use a positive number of seconds.")
    source = Telemetry(GameConfig())
    print("Read-only. Switch to the game and play manually. No keys will be sent.", flush=True)
    until = time.perf_counter() + args.seconds
    previous = None
    seen = playable = advances = 0
    last_floor = None
    changes = []
    try:
        while time.perf_counter() < until:
            sample = source.read()
            if sample.progress is not None:
                seen += 1
                depth = len(sample.geometry.targets) if sample.geometry else 0
                playable += int(depth > 0)
                if last_floor is not None and source.floor > last_floor:
                    advances += 1
                last_floor = source.floor
                current = (sample.status, source.floor, source.click, depth)
                if current != previous:
                    changes.append((round(sample.captured_at - (until - args.seconds), 4),
                                    *current, round(sample.progress, 3), source.speed,
                                    *sample.state[[4, 6, 7, 11, 12, 13]]))
                    print(f"{source.level} {sample.status:8} floor={source.floor} progress={sample.progress:.2f}% "
                          f"ahead={depth} speed={source.speed:.2f} click={source.click:.3f} "
                          f"turns={np.round(sample.state[[6,7,11,12,13]] * 180).astype(int)}", flush=True)
                    previous = current
            time.sleep(0.008)
    finally:
        source.close()
        if changes and args.log:
            LOGS.mkdir(exist_ok=True)
            path = LOGS / f"telemetry_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["seconds", "status", "floor", "click_field", "depth", "progress_pct",
                                 "speed", "omega_pi", "delta1_pi", "turn2_pi", "turn3_pi", "turn4_pi", "turn5_pi"])
                writer.writerows(changes)
            print(f"Saved {path}")
    print(f"Packets={seen} playable={playable} advances={advances}")
    if not playable or not advances:
        print("No verified play sequence. Check mod, game focus and level before training.")


if __name__ == "__main__":
    main()
