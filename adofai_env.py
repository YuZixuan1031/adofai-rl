"""Gymnasium 环境与 Windows 前台安全输入。"""

from collections import deque
from dataclasses import dataclass
import math
import os
import sys
from threading import Event
from time import perf_counter, sleep

import gymnasium as gym
import numpy as np

from config import ACTION_COUNT, OBS_SIZE, enable_dpi_awareness, game_config, load_profile
from vision_perception import VisionPerception, angle, wrap_angle


class EmergencyStop(KeyboardInterrupt):
    """全局热键触发的退出，由训练入口落盘最后一份权重。"""


class DesktopInput:
    def __init__(self, config):
        import ctypes
        import pydirectinput
        import pygetwindow
        from pynput import keyboard

        self.config = config
        self.sender = pydirectinput
        self.windows = pygetwindow
        self.user32 = ctypes.windll.user32
        self.user32.GetForegroundWindow.restype = ctypes.c_void_p
        self.user32.GetForegroundWindow.argtypes = []
        self.stop = Event()
        self.stop_file = os.environ.get("ADOFAI_STOP_FILE")
        self.next_stop_check = 0
        self.handle = None
        hotkey = getattr(keyboard.Key, config.emergency_key.lower())
        self.listener = keyboard.Listener(on_press=lambda key: self.stop.set() if key == hotkey else None)
        self.listener.start()
        self.listener.wait()

    def check(self):
        if self.stop_file and perf_counter() >= self.next_stop_check:
            self.next_stop_check = perf_counter() + .05
            if os.path.exists(self.stop_file):
                self.stop.set()
        if self.stop.is_set():
            raise EmergencyStop()

    def foreground(self, acquire=False):
        window = self.windows.getActiveWindow()
        if window is None or self.config.window_title.casefold() not in window.title.casefold():
            return False
        active = self.user32.GetForegroundWindow()
        if active != window._hWnd:
            return False
        if self.handle is None and acquire:
            self.handle = active
        return self.handle == active

    def client_area(self):
        import ctypes
        from ctypes import wintypes
        hwnd = wintypes.HWND(self.handle)
        rect, point = wintypes.RECT(), wintypes.POINT()
        if not self.user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        if not self.user32.ClientToScreen(hwnd, ctypes.byref(point)) or rect.right <= 0 or rect.bottom <= 0:
            return None
        return dict(left=point.x, top=point.y, width=rect.right, height=rect.bottom)

    def pulse(self, key, second=None):
        self.check()
        if not key or not self.foreground():
            return None
        down = False
        second_down = False
        try:
            self.check()
            if self.user32.GetForegroundWindow() != self.handle:
                return None
            timestamp = perf_counter()
            down = self.sender.keyDown(key, _pause=False)
            if not down:
                raise ValueError(f"Could not send key {key!r}. Check config.py and ROI profile.")
            if second and second != key:
                self.check()
                if self.user32.GetForegroundWindow() == self.handle:
                    second_down = self.sender.keyDown(second, _pause=False)
            sleep(self.config.pulse_ms / 1000)
        finally:
            if down:
                # 即使鼠标碰到 PyDirectInput 急停角，也要释放已经发出的键。
                failsafe = self.sender.FAILSAFE
                self.sender.FAILSAFE = False
                try:
                    try:
                        if second_down:
                            self.sender.keyUp(second, _pause=False)
                    finally:
                        self.sender.keyUp(key, _pause=False)
                finally:
                    self.sender.FAILSAFE = failsafe
        self.check()
        return timestamp

    def close(self):
        self.listener.stop()


@dataclass
class Press:
    time: float
    error: float | None


class AdofaiEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, profile="default", render_mode=None, *, telemetry=False, vision_checkpoint=None, reenter=None):
        super().__init__()
        if sys.platform != "win32":
            raise RuntimeError("The desktop environment requires Windows.")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'.")
        enable_dpi_awareness()
        if telemetry and vision_checkpoint:
            raise ValueError("Choose one observation source.")
        if reenter is not None and (not telemetry or reenter not in ("official", "official_down", "custom")):
            raise ValueError("Portal re-entry requires telemetry and a valid portal mode.")
        self.reenter = reenter
        self.level_length = None
        data = load_profile(profile) if not telemetry or render_mode or profile != "default" else {}
        self.config = game_config(data)
        self.level_tiles = data.get("level_tiles")
        if self.level_tiles is not None and (not isinstance(self.level_tiles, int) or self.level_tiles < 1):
            raise ValueError("level_tiles must be a positive beat/tile count.")
        if not telemetry and (not data.get("orbit") or not {"ready", "failed", "clear"} <= data.get("templates", {}).keys()):
            raise ValueError("Capture the orbit and ready, failed and clear UI samples before starting.")
        if not telemetry and not (data.get("bar_colors") or data.get("digit_samples") or self.level_tiles):
            raise ValueError("Calibrate the progress bar or percentage HUD, or supply level_tiles in the ROI profile.")
        cfg = self.config
        if not cfg.window_title.strip() or not 0 < cfg.pulse_ms <= cfg.cooldown_ms or cfg.tick_hz <= 0:
            raise ValueError("Set a window title and positive pulse, cooldown and tick rate.")
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(ACTION_COUNT)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.telemetry = telemetry
        if telemetry:
            from telemetry import Telemetry
            self.vision = Telemetry(cfg, data["main"] if render_mode else None)
        else:
            tracker = None
            if vision_checkpoint:
                from keypoint_review import KeypointReviewTracker
                tracker = KeypointReviewTracker(data["orbit"], cfg.tick_hz, vision_checkpoint)
            self.vision = VisionPerception(data, cfg, tracker=tracker)
        try:
            self.input = DesktopInput(cfg)
        except BaseException:
            self.vision.close()
            raise
        self.period = 1 / cfg.tick_hz
        self.sample = None
        self.last_press = None
        self.pending = deque()
        self.needs_reset = True
        self.recover_running = False

    def _read(self):
        now = perf_counter()
        # 仅把近期按键与轨道前进配对，避免把相机移动当成数拍。
        while self.pending and now - self.pending[0].time > 0.18:
            self.pending.popleft()
        self.sample = self.vision.read(self.last_press, bool(self.pending))
        return self.sample

    def _reenter_portal(self, deadline):
        """只在通关后进入同一关，选关按键不计为策略动作。"""
        from mss import MSS
        from world_select import PortalSelector

        selector = PortalSelector(self.reenter)
        # 从通关帧计时，保存截图和局间训练已经用掉的时间不再重复等待。
        confirm_at = self.sample.captured_at + self.config.result_confirm_delay
        confirmed = False
        print("Waiting for the result screen or world map...", flush=True)
        with MSS() as capture:
            while perf_counter() < deadline:
                self.input.check()
                if not self.input.foreground(acquire=True):
                    selector.clear_lock()
                    self.input.stop.wait(.05)
                    continue
                sample = self._read()
                if sample.status == "ready":
                    return
                if sample.status == "clear" and not confirmed and sample.captured_at >= confirm_at:
                    # 只在前台且有新鲜通关信号时确认一次。动画期间持续收到 clear 也不连按。
                    if self.input.pulse("space") is not None:
                        confirmed = True
                        print(f"Result confirmed once. Waiting for {self.reenter} portal alignment...", flush=True)
                        self.input.stop.wait(.35)
                if sample.status != "unknown":
                    selector.clear_lock()
                    self.input.stop.wait(.04)
                    continue
                area = self.input.client_area()
                if area is None:
                    self.input.stop.wait(.05)
                    continue
                start = perf_counter()
                frame = np.asarray(capture.grab(area))[:, :, :3]
                if selector.aligned(frame, start) and perf_counter() - start < .05:
                    if self.input.pulse(self.config.action_key) is not None:
                        print("Portal aligned. Entry pressed once. Waiting for ready.", flush=True)
                        return
                self.input.stop.wait(.004 if selector.pivot is not None else .03)
        raise TimeoutError(f"Portal not confirmed. Result key sent={confirmed}. No map key was sent.")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.needs_reset = True
        deadline = perf_counter() + self.config.reset_timeout_seconds
        self.vision.reset()
        self.last_press = None
        self.pending.clear()
        returning = bool(self.reenter and self.sample is not None and self.sample.status == "clear")
        allowed = (options or {}).get("allowed_levels")
        queued = bool((options or {}).get("queued"))
        target_window = (options or {}).get("window")
        windows = ("Lenient", "Normal", "Strict")
        if target_window and (target_window not in windows or not self.telemetry or self.reenter != "custom"):
            raise ValueError("Window selection requires a workshop chart with telemetry.")
        changes = 0
        last_setting = None
        advancing = bool(allowed and self.sample is not None and self.sample.status == "clear")
        previous_level = getattr(self, "active_level", None)
        self.active_level = None
        if advancing:
            self.level_length = None
            confirm_at = self.sample.captured_at + self.config.result_confirm_delay
            confirmed = False
        retrying = self.telemetry and self.sample is not None and self.sample.status == "failed"
        retry_position = None
        if retrying:
            print("Waiting for respawn at the start or checkpoint...", flush=True)
        if returning:
            self._reenter_portal(deadline)
            deadline = perf_counter() + self.config.reset_timeout_seconds
        last_command = 0.0
        previous_label = ""
        armed = False
        ready_since = last_ready = None
        start_attempts = 0
        last_status = "no foreground data"
        print("Waiting for the selected level in the foreground...", flush=True)
        while perf_counter() < deadline:
            self.input.check()
            if not self.input.foreground(acquire=True):
                ready_since = last_ready = None
                self.input.stop.wait(0.04)
                continue
            sample = self._read()
            status = sample.status
            now = sample.captured_at
            if allowed:
                # 只在上一训练关仍处于结算时确认一次。下一关的开始键独立计时。
                if advancing and self.vision.level == previous_level:
                    if status == "clear" and not confirmed and now >= confirm_at:
                        if self.input.pulse(self.config.action_key) is not None:
                            confirmed = True
                            print(f"Lesson {previous_level} confirmed. Waiting for next level.", flush=True)
                    self.input.stop.wait(.012)
                    continue
                if status in ("unknown", "clear"):
                    self.input.stop.wait(.012)
                    continue
                if self.vision.level is None:
                    raise TimeoutError("Missing level ID. Restart the game and verify AdofaiRLObserver 1.1.0 in UMM.")
                if self.vision.level not in allowed:
                    raise TimeoutError(f"Expected {allowed}, received {self.vision.level!r}. Check level and observer.")
                self.active_level = self.vision.level
                if status == "running" and advancing:
                    armed = True
            # 两次轮询之间可能没有新包。真正离开开始界面时，重新计算稳定时长。
            if status != "unknown" or sample.progress is not None:
                last_status = status
                if status != "ready" and not (retrying and status == "failed"):
                    ready_since = None
            if self.telemetry and status == "failed" and not retrying:
                retrying = True
                start_attempts = 0
            # 回档动画期间可能保持 Fail，或先切到 Start。格号变化后重新计时。
            if retrying and status in ("ready", "failed"):
                position = (status, self.vision.floor)
                if position != retry_position:
                    retry_position = position
                    ready_since = None
            if status == "ready" or (retrying and status == "failed"):
                if self.reenter or retrying:
                    if self.level_length is not None and self.level_length != self.vision.count:
                        raise TimeoutError("Level length changed. Stopped before starting a different level.")
                    self.level_length = self.vision.count
                self.recover_running = False
                key = self.config.action_key if retrying else self.config.start_key
                if not key:
                    armed = True
                elif returning or retrying or allowed or queued or target_window:
                    # 模组可能在淡入动画结束前就报告 Start；只在新鲜 ready 包上尝试。
                    if ready_since is None or last_ready is None or now - last_ready > .25:
                        ready_since = now
                    last_ready = now
                    settle = 2.0 if status == "failed" else 1.0
                    if now - ready_since < settle or (start_attempts and now - last_command < 1.5):
                        self.input.stop.wait(.012)
                        continue
                    if target_window and self.vision.window != target_window:
                        from workshop_select import arrow
                        current = self.vision.window
                        if (status != "ready" or current not in windows or changes >= 2
                                or current == last_setting or start_attempts):
                            raise TimeoutError(f"Window not confirmed: {current} -> {target_window}")
                        direction = "right" if windows.index(current) < windows.index(target_window) else "left"
                        print(f"Window: {current} -> {target_window} ({direction})", flush=True)
                        arrow(self, direction)
                        last_setting = current
                        changes += 1
                        ready_since = None
                        continue
                    if target_window and not start_attempts:
                        print(f"Window confirmed: {self.vision.window}", flush=True)
            elif status == "failed":
                key = self.config.retry_key
            elif status == "clear":
                key = self.config.clear_restart_key if not self.reenter else ""
            elif status == "running" and self.recover_running:
                key = self.config.interrupt_restart_key
            elif status == "running" and (armed or retrying):
                if self.telemetry and self.level_length is not None and self.vision.count != self.level_length:
                    raise TimeoutError("Level length changed during respawn.")
                self.episode_started = now
                self.last_valid = now
                self.next_tick = now + self.period
                self.start_floor = self.vision.floor if self.telemetry else None
                self.max_progress = sample.progress if self.start_floor else 0.0
                if retrying:
                    print(f"Resumed at floor {self.start_floor} (start = 0).", flush=True)
                self.progress_window = deque(maxlen=3)
                self.hits = 0
                self.progress_reads = 0
                self.geometry_frames = 0
                self.steps = 0
                self.needs_reset = False
                return sample.state, self._info("running")
            else:
                key = ""
            # 只有开始或回档画面可以重试，结算和地图按键仍只发一次。
            restarting = ((returning or bool(allowed) or queued or bool(target_window)) and status == "ready") or (retrying and status in ("ready", "failed"))
            can_send = start_attempts < 3 if restarting else status != previous_label
            if key and can_send and now - last_command > 0.22:
                if self.input.pulse(key) is not None:
                    previous_label = status
                    last_command = now
                    if status == "ready" or restarting:
                        armed = True
                        start_attempts += 1
                        if restarting:
                            print(f"State={status}. Start key sent ({start_attempts}/3).", flush=True)
                    if status in ("failed", "clear") and (self.telemetry or not self.config.start_key):
                        armed = True
                    self.recover_running = False
                    self.vision.reset(keep_status=True)
            elif status in ("ready", "running", "failed", "clear") and status != previous_label and not key:
                previous_label = status
            self.input.stop.wait(0.012)
        if self.telemetry:
            if returning or retrying:
                raise TimeoutError(f"Re-entry did not start. Last status={last_status}, "
                                   f"ready seen={last_ready is not None}, start keys sent={start_attempts}.")
            raise TimeoutError("No playable level. Verify foreground, mod and reset keys with python telemetry.py.")
        raise TimeoutError("Could not start the selected level. Verify ready/failed/clear templates and reset keys.")

    def _info(self, reason, bootstrap=False, pressed=False):
        return {
            "reason": reason,
            "start_floor": self.start_floor,
            "max_progress_pct": self.max_progress if self.progress_reads else None,
            "progress_source": self.vision.progress.source,
            "progress_reads": self.progress_reads,
            "confirmed_hits": self.hits,
            "vision_fraction": self.geometry_frames / max(1, self.steps),
            "bootstrap": bootstrap,
            "pressed": pressed,
        }

    def _press(self, action):
        sample = self.sample
        now = perf_counter()
        self.input_age_ms = (now - sample.captured_at) * 1000
        if action == 0 or sample.status != "running":
            self.input_result = "wait" if action == 0 else "not_running"
            return False
        if now - sample.captured_at > 3 * self.period:
            self.input_result = "stale"
            return False
        if self.last_press is not None and now - self.last_press < self.config.cooldown_ms / 1000:
            self.input_result = "cooldown"
            return False
        geometry = sample.geometry
        error = None
        if geometry.targets:
            heading = angle(geometry.targets[0] - geometry.center)
            projected_theta = geometry.theta + geometry.omega * (now - sample.captured_at) / self.period
            error = abs(wrap_angle(heading - projected_theta))
        second = ("f" if self.config.action_key != "f" else "j") if getattr(self, "chord", False) else None
        sent = self.input.pulse(self.config.action_key, second)
        if sent is None:
            self.input_result = "pulse_blocked"
            return False
        self.input_result = "sent"
        self.last_press = sent
        self.pending.append(Press(sent, error))
        return True

    def _reward(self, sample, pressed):
        cfg = self.config
        reward = -cfg.press_cost * pressed
        advance = 0.0
        if sample.geometry is not None and sample.geometry.advanced and self.pending:
            eligible = [press for press in self.pending if press.error is not None]
            if eligible:
                press = min(eligible, key=lambda item: item.error)
                self.hits += 1
                while self.pending and self.pending[0].time <= press.time:
                    self.pending.popleft()
                reward += cfg.hit_reward
                reward += cfg.perfect_bonus * max(0.0, 1 - press.error / cfg.perfect_angle_radians)
        use_hud = self.vision.progress.source != "verified_hits"
        progress = None
        if sample.status == "clear":
            progress = 100.0
        elif not use_hud and self.level_tiles:
            progress = min(99.99, 100 * self.hits / self.level_tiles)
        elif self.telemetry and sample.status in ("running", "failed"):
            progress = sample.progress
        elif sample.status in ("running", "unknown") and sample.progress is not None:
            # 一帧的 OCR 跳点不应永久拉高本局最大进度。
            self.progress_window.append(sample.progress)
            if len(self.progress_window) == self.progress_window.maxlen:
                progress = min(self.progress_window)
        else:
            self.progress_window.clear()
        if progress is not None:
            self.progress_reads += 1
            advance = max(0.0, progress - self.max_progress)
            self.max_progress = max(progress, self.max_progress)
        if sample.status == "clear":
            return reward + cfg.clear_reward
        if sample.status == "failed":
            return reward + cfg.fail_reward
        return reward + cfg.progress_reward * advance

    def step(self, action):
        if self.needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        self.input_result, self.input_age_ms = "focus_lost", None
        self.input.check()
        if not self.input.foreground():
            return self._truncate("focus_lost")
        pressed = self._press(action)
        while (remaining := self.next_tick - perf_counter()) > 0:
            sleep(min(0.004, remaining))
            self.input.check()
        self.input.check()
        if not self.input.foreground():
            return self._truncate("focus_lost")
        sample = self._read()
        if self.active_level and sample.progress is not None and self.vision.level != self.active_level:
            return self._truncate("level_changed")
        self.next_tick = max(self.next_tick + self.period, sample.captured_at + self.period * 0.35)
        self.steps += 1
        if sample.status == "running":
            self.geometry_frames += 1
            self.last_valid = sample.captured_at
        reward = self._reward(sample, pressed)
        if sample.status in ("failed", "clear"):
            # Gymnasium 先交付终局转移。下一次 reset 再用对应键重开。
            self.needs_reset = True
            return sample.state, float(reward), True, False, self._info(sample.status, pressed=pressed)
        if sample.captured_at - self.last_valid >= self.config.vision_timeout_seconds:
            return self._truncate("vision_lost")
        if sample.captured_at - self.episode_started >= self.config.max_episode_seconds:
            return self._truncate("time_limit", reward, sample.status == "running", pressed)
        return sample.state, float(reward), False, False, self._info("running", True, pressed)

    def _truncate(self, reason, reward=0.0, bootstrap=False, pressed=False):
        self.needs_reset = self.recover_running = True
        return self.sample.state, float(reward), False, True, self._info(reason, bootstrap, pressed)

    def render(self):
        if self.render_mode == "rgb_array" and self.sample is not None:
            return self.sample.frame[:, :, ::-1].copy()
        return None

    def close(self):
        self.input.close()
        self.vision.close()
