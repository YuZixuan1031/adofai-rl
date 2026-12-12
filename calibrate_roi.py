"""采集主画面、进度 HUD、双星尺度和三种画面状态的校准样本。"""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import re
from threading import Thread
import time

import cv2
import mss
import numpy as np

from config import OBS_SIZE, RESULTS, ROOT, ROI_PATH, enable_dpi_awareness, game_config, load_profile
from vision_perception import VisualSample, VisionPerception, crop, draw_overlay, glyphs


FULL_RECORD_SECONDS = 600


def select_box(title, frame):
    # 大屏幕先缩放预览，返回原始物理像素坐标。
    h, w = frame.shape[:2]
    scale = min(1, 1400 / w, 780 / h)
    shown = cv2.resize(frame, None, fx=scale, fy=scale)
    x, y, width, height = cv2.selectROI(title, shown, False, False)
    cv2.destroyWindow(title)
    if not width or not height:
        raise ValueError("Selection cancelled.")
    x0, y0 = round(x / scale), round(y / scale)
    x1, y1 = min(w, round((x+width) / scale)), min(h, round((y+height) / scale))
    return [x0, y0, x1-x0, y1-y0]


def capture_frame(region, delay):
    print(f"Capturing in {delay:g} s. Switch to the game's target screen.", flush=True)
    time.sleep(delay)
    with mss.MSS() as source:
        if isinstance(region, int):
            region = source.monitors[region]
        frame = cv2.cvtColor(np.asarray(source.grab(region)), cv2.COLOR_BGRA2BGR)
        return frame, region


def set_regions(profile, args):
    frame, monitor = capture_frame(args.monitor, args.delay)
    x, y, w, h = select_box("1. Game render area", frame)
    profile["main"] = dict(left=x+monitor["left"], top=y+monitor["top"], width=w, height=h)
    profile["progress"] = select_box("2. Progress bar or numeric HUD (inside game)", crop(frame, (x, y, w, h)))
    # 新的屏幕坐标使旧像素几何和 HUD 样本失效。
    for key in ("orbit", "templates", "bar_colors", "digit_samples", "digit_roi"):
        profile.pop(key, None)
    client = game_client_region(game_config(profile).window_title)
    if client and all(abs(profile["main"][key] - client[key]) <= 65 for key in client):
        profile["window_client"] = client
    else:
        profile.pop("window_client", None)


def set_orbit(profile, frame):
    fixed = select_box("Fixed planet at the beginning of the level", frame)
    moving = select_box("Orbiting planet (tight box)", frame)
    centers = [np.array([x+w/2, y+h/2]) for x, y, w, h in (fixed, moving)]
    distance = float(np.linalg.norm(centers[1] - centers[0]))
    radius = sum(box[2] + box[3] for box in (fixed, moving)) / 8
    if distance < 8 or radius < 3 or distance < radius * 1.1:
        raise ValueError("Choose two visible, separated planets.")
    profile["orbit"] = {"center": centers[0].tolist(), "distance": distance, "radius": radius}


def set_template(profile, name, label, frame):
    box = select_box(f"{label.upper()} state: select stable text/icon only", frame)
    image = crop(frame, box)
    if min(image.shape[:2]) < 8 or cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std() < 5:
        raise ValueError("Choose an identifiable text or icon patch (at least 8 x 8 px).")
    path = ROOT / "roi_samples" / name / f"{label}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, bitmap = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode template.")
    bitmap.tofile(path)
    profile.setdefault("templates", {})[label] = {"box": box, "path": path.relative_to(ROOT).as_posix()}


def set_bar(profile, frame):
    image = crop(frame, profile["progress"])
    shown = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    colors = {}
    for label in ("fill", "empty"):
        x, y, w, h = select_box(f"Select only {label} progress bar pixels", shown)
        colors[label] = np.median(crop(shown, (x, y, w, h)), axis=(0, 1)).tolist()
    if np.linalg.norm(np.subtract(colors["fill"], colors["empty"])) < 25:
        raise ValueError("Filled and empty portions need distinguishable colors.")
    profile["bar_colors"] = colors
    profile.pop("digit_samples", None)


def read_digit_label(image):
    title = "ADOFAI numeric progress sample"
    enlarged = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    height, width = enlarged.shape[:2]
    panel = np.full((height + 115, max(width + 32, 540), 3), 25, dtype=np.uint8)
    panel[50:50+height, 16:16+width] = enlarged
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, "Type the value below, then press Enter.", (16, 31), font,
                0.6, (245, 245, 245), 1, cv2.LINE_AA)
    typed = ""
    try:
        while True:
            shown = panel.copy()
            cv2.putText(shown, f"Value: {typed}_    (Esc cancels)", (16, height+87), font,
                        0.7, (120, 235, 255), 2, cv2.LINE_AA)
            cv2.imshow(title, shown)
            key = cv2.waitKeyEx(30)
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key in (8, 127):
                typed = typed[:-1]
            elif key in (10, 13) and re.fullmatch(r"\d{1,3}(?:[.,]\d+)?%?", typed, re.ASCII):
                return typed if typed.endswith("%") else typed + "%"
            elif 0 <= key < 128 and chr(key) in "0123456789.,%" and len(typed) < 8:
                typed += chr(key)
    finally:
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow(title)


def set_digits(profile, frame, label, profile_name=None):
    image = crop(frame, profile.get("digit_roi", profile["progress"]))
    if not label and (label := read_digit_label(image)) is None:
        return False
    if not re.fullmatch(r"\d{1,3}(?:[.,]\d+)?%", label, re.ASCII):
        raise ValueError("Use the exact HUD text, e.g. 42.13%.")
    samples = glyphs(image)
    if len(samples) != len(label):
        diagnostic = ""
        if profile_name:
            path = RESULTS / f"{profile_name}_digits_capture.png"
            RESULTS.mkdir(exist_ok=True)
            ok, data = cv2.imencode(".png", image)
            if ok:
                data.tofile(path)
                diagnostic = f" Captured crop saved to {path}."
        raise ValueError(f"Detected {len(samples)} glyphs for {label!r}, expected {len(label)}.{diagnostic}")
    storage = profile.setdefault("digit_samples", {})
    for char, bitmap in zip(label, samples):
        entries = storage.setdefault(char, [])
        entries.append(bitmap.tolist())
        del entries[:-4]
    if "digit_roi" not in profile:
        profile.pop("bar_colors", None)
    missing = "".join(char for char in "0123456789%" if char not in storage)
    print("Calibrated glyphs:", "".join(sorted(storage)))
    if missing:
        print(f"Still needed for automatic numeric HUD selection: {missing}")
    else:
        print("Numeric progress enabled.")
    return True


def game_window_status(title):
    import pygetwindow

    windows = pygetwindow.getWindowsWithTitle(title)
    if not windows:
        return "game_not_found"
    if all(window.isMinimized for window in windows):
        return "game_minimized"
    return None


def game_client_region(title):
    import ctypes
    from ctypes.wintypes import POINT, RECT
    import pygetwindow

    windows = [window for window in pygetwindow.getWindowsWithTitle(title) if not window.isMinimized]
    active = pygetwindow.getActiveWindow()
    window = windows[0] if len(windows) == 1 else next((item for item in windows if item == active), None)
    if window is None:
        return None
    rect, origin = RECT(), POINT()
    user32 = ctypes.windll.user32
    if not (user32.GetClientRect(window._hWnd, ctypes.byref(rect))
            and user32.ClientToScreen(window._hWnd, ctypes.byref(origin))):
        return None
    return dict(left=origin.x, top=origin.y, width=rect.right, height=rect.bottom)


def relocate(profile):
    saved = profile.get("window_client")
    if not saved:
        raise ValueError("This profile has no saved game-window position. Calibrate the full game region first.")
    current = game_client_region(game_config(profile).window_title)
    if current is None:
        raise ValueError("Restore the game window before relocating the ROI.")
    if any(saved[key] != current[key] for key in ("width", "height")):
        raise ValueError("The game was resized. Restore its old size or recalibrate the full game region.")
    main = profile["main"].copy()
    for key in ("left", "top"):
        main[key] += current[key] - saved[key]
    with mss.MSS() as source:
        desktop = source.monitors[0]
    if any(main[key] < desktop[key] or main[key] + main[size] > desktop[key] + desktop[size]
           for key, size in (("left", "width"), ("top", "height"))):
        raise ValueError("Part of the ROI is off screen. Move the game a little away from the screen edge.")
    profile["main"], profile["window_client"] = main, current
    print(f"Game ROI moved to ({main['left']}, {main['top']}); size {main['width']} x {main['height']}.")


def preview_layout(region, monitors):
    left, top = region["left"], region["top"]
    right, bottom = left + region["width"], top + region["height"]
    for limit in (720, 560, 420, 300):
        width = min(limit, region["width"])
        height = min(480, round(width * region["height"] / region["width"]))
        for monitor in monitors:
            x, y = monitor["left"] + 12, monitor["top"] + 12
            max_x = monitor["left"] + monitor["width"] - width - 20
            max_y = monitor["top"] + monitor["height"] - height - 65
            positions = ((max(x, right + 12), y), (x, y), (x, max(y, bottom + 12)))
            for px, py in positions:
                outside_roi = (px + width + 20 <= left or px >= right
                               or py + height + 65 <= top or py >= bottom)
                if px <= max_x and py <= max_y and outside_roi:
                    return width, height, px, py
    return min(720, region["width"]), min(480, region["height"]), None, None


def preview(profile):
    config = game_config(profile)
    vision = VisionPerception(profile, config)
    try:
        region = profile["main"]
        name = "ADOFAI vision"
        width, height, x, y = preview_layout(region, vision.capture.monitors[1:])
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, width, height)
        if x is not None:
            cv2.moveWindow(name, x, y)
        else:
            print("No room for the preview outside the game ROI. Use --review if the windows overlap.", flush=True)
        print("Check the ADOFAI vision window and its title bar. Escape closes the preview.", flush=True)
        print(f"Progress source: {vision.progress.source}", flush=True)
        previous_status = None
        window_status = None
        next_window_check = 0.0
        empty_frame = np.zeros((height, width, 3), dtype=np.uint8)
        while True:
            now = time.perf_counter()
            if now >= next_window_check:
                observed = game_window_status(config.window_title)
                if window_status and not observed:
                    vision.reset()
                window_status = observed
                next_window_check = now + 0.25
            if window_status:
                sample = VisualSample(np.zeros(OBS_SIZE, dtype=np.float32), window_status,
                                      None, None, now, empty_frame)
            else:
                sample = vision.read(pending=True)
            cv2.imshow(name, draw_overlay(sample))
            if sample.status != previous_status:
                cv2.setWindowTitle(name, f"ADOFAI vision | {sample.status.upper()}")
                print(f"Vision status: {sample.status}", flush=True)
                previous_status = sample.status
            if cv2.waitKey(10) & 0xFF == 27 or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        vision.close()
        cv2.destroyAllWindows()


def recording_beep():
    """在后台播放开始提示音，避免阻塞画面采集。"""
    try:
        import winsound
        winsound.Beep(1100, 250)
    except (ImportError, RuntimeError, OSError):
        print("\a", end="", flush=True)


def review(profile, name, delay, duration, raw=False, vision_checkpoint=None, until_result=False):
    import pygetwindow
    from evaluate_and_record import DebugRecorder

    config = game_config(profile)
    tracker = None
    if vision_checkpoint is not None:
        from keypoint_review import KeypointReviewTracker

        tracker = KeypointReviewTracker(profile["orbit"], config.tick_hz, vision_checkpoint)
        print(f"Vision model: {vision_checkpoint.name}; device: {tracker.device}", flush=True)
    source = mss.MSS() if raw else VisionPerception(profile, config, tracker=tracker)
    recorder = None
    counts = Counter()
    arrows = progress_reads = 0
    saw_play = False
    saw_final_approach = False
    complete_since = last_complete = None
    complete_reads = 0
    result = None
    result_at = None
    announced = False
    try:
        print(f"Recording in {delay:g} s for up to {duration:g} s. Switch to ADOFAI and wait for the beep.", flush=True)
        time.sleep(delay)
        started = time.perf_counter()
        next_focus_check = started
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        kind = "raw" if raw else "keypoint_review" if tracker is not None else "review"
        path = RESULTS / f"{name}_{kind}_{stamp}.mp4"
        while (now := time.perf_counter()) - started < duration:
            if now >= next_focus_check:
                active = pygetwindow.getActiveWindow()
                if active is None or config.window_title.casefold() not in active.title.casefold():
                    print("Review stopped because ADOFAI is not in the foreground.", flush=True)
                    break
                next_focus_check = now + 0.25
            if recorder is None:
                RESULTS.mkdir(exist_ok=True)
                recorder = DebugRecorder(path, fps=config.tick_hz if raw else 30, text_at_bottom=True)
            if raw:
                shot = source.grab(profile["main"])
                frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                recorder.add_frame(frame, time.perf_counter())
            else:
                sample = source.read(pending=True)
                if until_result and result_at is None:
                    saw_play |= sample.status == "running"
                    if sample.progress is not None and 98.0 <= sample.progress < 100.0:
                        saw_final_approach = True
                    if last_complete is not None and sample.captured_at - last_complete > 0.5:
                        complete_since, complete_reads = None, 0
                    if sample.progress == 100.0 and source.progress.source == "numeric_hud" and saw_final_approach:
                        if complete_since is None:
                            complete_since = sample.captured_at
                        last_complete = sample.captured_at
                        complete_reads += 1
                    elif sample.progress is not None:
                        complete_since, complete_reads = None, 0
                    if saw_play and sample.status in ("clear", "failed"):
                        result = sample.status
                    elif (saw_play and complete_since is not None and complete_reads >= 4
                          and sample.captured_at - complete_since >= 0.2):
                        result = "clear"
                    if result:
                        result_at = sample.captured_at
                        print(f"Result: {result}. Recording the result screen.", flush=True)
                if result == "clear":
                    sample = replace(sample, status="clear", progress=100.0, geometry=None)
                counts[sample.status] += 1
                arrows += bool(sample.geometry and sample.geometry.targets)
                progress_reads += sample.progress is not None
                detector = "keypoints" if tracker is not None else "opencv"
                recorder.add(sample, f"{detector}   progress source: {source.progress.source}")
                if result_at is not None and sample.captured_at - result_at >= 1.0:
                    break
            if not announced and recorder.written > 0:
                announced = True
                print("Recording started. You can play now.", flush=True)
                Thread(target=recording_beep, daemon=True).start()
            time.sleep(max(0, 1 / config.tick_hz - (time.perf_counter() - now)))
    finally:
        source.close()
        if recorder is not None:
            recorder.close()
    if not raw:
        print(f"Progress source: {source.progress.source}")
        print("Vision frames:", ", ".join(f"{key}={value}" for key, value in sorted(counts.items())) or "none")
        print(f"Frames with track arrows: {arrows}; frames with progress: {progress_reads}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="default")
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--delay", type=float, default=5)
    parser.add_argument("--duration", type=float,
                        help=f"Maximum seconds; default {FULL_RECORD_SECONDS} for --raw or --until_result, otherwise 12.")
    parser.add_argument("--raw", action="store_true", help="Record game frames without vision overlays in --review mode.")
    parser.add_argument("--until_result", action="store_true", help="Stop after a result screen in --review mode.")
    parser.add_argument("--vision_checkpoint", type=Path, help="Use a trained keypoint model for manual review.")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--orbit", action="store_true")
    operation.add_argument("--relocate", action="store_true", help="Update the ROI after moving the game without resizing.")
    operation.add_argument("--sample", choices=("ready", "failed", "clear"))
    operation.add_argument("--bar", action="store_true")
    operation.add_argument("--progress_roi", action="store_true", help="Select the numeric percentage HUD.")
    operation.add_argument("--digits", nargs="?", const="", metavar="42.13%", help="Collect a labeled numeric HUD sample.")
    operation.add_argument("--preview", action="store_true")
    operation.add_argument("--review", action="store_true", help="Record a windowless vision review MP4 while playing manually.")
    operation.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    if args.raw and not args.review:
        parser.error("--raw requires --review.")
    if args.until_result and (not args.review or args.raw):
        parser.error("--until_result requires --review without --raw.")
    if args.duration is None:
        args.duration = FULL_RECORD_SECONDS if args.raw or args.until_result else 12
    if args.vision_checkpoint and (not args.review or args.raw or not args.vision_checkpoint.is_file()):
        parser.error("--vision_checkpoint requires a model file and --review without --raw.")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.profile):
        parser.error("--profile may contain only letters, digits, '_' and '-'")
    if not 0 <= args.delay < float("inf") or not 0 < args.duration < float("inf"):
        parser.error("--delay must be non-negative and --duration must be positive.")
    enable_dpi_awareness()
    if args.preview:
        preview(load_profile(args.profile))
        return
    if args.review:
        review(load_profile(args.profile), args.profile, args.delay, args.duration, raw=args.raw,
               vision_checkpoint=args.vision_checkpoint, until_result=args.until_result)
        return
    if args.snapshot:
        profile = load_profile(args.profile)
        cfg = game_config(profile)
        vision = VisionPerception(profile, cfg)
        try:
            print(f"Capturing in {args.delay:g} s. Switch to the game.", flush=True)
            time.sleep(args.delay)
            if status := game_window_status(cfg.window_title):
                parser.error(f"{status}: restore the game window and retry.")
            for _ in range(6):
                sample = vision.read(pending=True)
                time.sleep(0.015)
            path = ROOT / "results" / f"{args.profile}_vision.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            ok, bitmap = cv2.imencode(".png", draw_overlay(sample))
            if not ok:
                raise RuntimeError("Could not encode screenshot.")
            bitmap.tofile(path)
            print(path)
        finally:
            vision.close()
        return
    config = json.loads(ROI_PATH.read_text(encoding="utf-8")) if ROI_PATH.exists() else {"profiles": {}}
    profile = config["profiles"].setdefault(args.profile, {})
    if args.relocate:
        if "main" not in profile:
            parser.error("Calibrate the game region before relocating it.")
        try:
            relocate(profile)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.orbit or args.sample or args.bar or args.progress_roi or args.digits is not None:
        if "main" not in profile:
            parser.error("Set the main and progress regions first by running with only --profile.")
        frame, _ = capture_frame(profile["main"], args.delay)
        if args.orbit:
            set_orbit(profile, frame)
        elif args.sample:
            set_template(profile, args.profile, args.sample, frame)
        elif args.bar:
            set_bar(profile, frame)
        elif args.progress_roi:
            profile["digit_roi"] = select_box("Numeric progress only (digits and percent sign)", frame)
        else:
            try:
                if not set_digits(profile, frame, args.digits, args.profile):
                    print("Digit sample cancelled.")
                    return
            except ValueError as exc:
                parser.error(str(exc))
    else:
        set_regions(profile, args)
    temp = ROI_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(ROI_PATH)
    print(f"Saved {args.profile} to {ROI_PATH}")


if __name__ == "__main__":
    main()
