"""在原画录像上点选双球及未来五格，可复核独立的候选标记。"""

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path

import cv2
import numpy as np

from config import RESULTS, enable_dpi_awareness


LANDMARKS = (
    ("fixed", "Fixed planet", (80, 255, 255)),
    ("moving", "Moving planet", (50, 180, 255)),
    ("next_1", "Next tile", (255, 235, 60)),
    ("next_2", "Second next tile", (255, 190, 65)),
    ("next_3", "Third next tile", (255, 165, 65)),
    ("next_4", "Fourth next tile", (255, 140, 65)),
    ("next_5", "Fifth next tile", (255, 115, 65)),
)


def load_labels(path, metadata):
    if path.exists():
        labels = json.loads(path.read_text(encoding="utf-8"))
        if any(labels.get(key) != value for key, value in metadata.items()):
            raise ValueError("The labels refer to a different video or video size.")
        return labels
    return {**metadata, "frames": {}}


def save_labels(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def draw_panel(image, size, points, index, total, fps, saved_count, message, step, dense_step,
               event, selected, assisted):
    w, h = size
    panel = np.full((h + 141, max(w, 935), 3), 24, dtype=np.uint8)
    panel[:h, :w] = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    x_scale, y_scale = w / image.shape[1], h / image.shape[0]
    shown = [None if point is None else (round(point[0] * x_scale), round(point[1] * y_scale))
             for point in points]
    route = shown[:1] + shown[2:]
    for start, end in zip(route, route[1:]):
        if start is not None and end is not None:
            cv2.arrowedLine(panel, start, end, LANDMARKS[2][2], 2, cv2.LINE_AA, tipLength=0.20)
    for i, point in enumerate(shown):
        if point is not None:
            color = LANDMARKS[i][2]
            cv2.circle(panel, point, 6, color, 2, cv2.LINE_AA)
            cv2.putText(panel, str(i + 1), (point[0] + 9, point[1] - 6), font, .55, color, 2, cv2.LINE_AA)

    prompt = f"Click {len(points)+1}: {LANDMARKS[len(points)][1]}" if len(points) < len(LANDMARKS) else "Enter or S to save"
    if selected is not None:
        prompt = f"Replace {selected+1}: click or X"
    jump = "next suggestion" if assisted else f"+{step}"
    lines = (
        (f"{index / fps:.2f}s   Frame {index+1}/{total}   Saved {saved_count}   {prompt}", (150, 240, 255)),
        ("1 fixed   2 moving   3-7 future tiles   |   1-7 edit   X invisible   R swap planets   U undo last", (240, 240, 240)),
        (f"Save: Enter {jump} / S +{dense_step} | A/D jump | J/L one frame | Space compare | Q quit", (240, 240, 240)),
        (f"Event: {event}   E cycle (none / advance / reject)   |   Enter confirms points and event", (120, 220, 255)),
        (message, (160, 230, 160)),
    )
    for i, (line, color) in enumerate(lines):
        cv2.putText(panel, line, (12, h + 23 + 25 * i), font, .55, color, 1, cv2.LINE_AA)
    return panel


def compare_frames(capture, index, total, fps, image, size, points):
    """只显示前后约 67 毫秒的原画，返回时不改变待标注帧。"""
    w, h = size
    span = max(1, round(fps / 15))
    height, width = image.shape[:2]
    pivot = points[0] if points and points[0] else (width / 2, height / 2)
    side = min(width, height, round(0.56 * height))
    x, y = (int(np.clip(v - side / 2, 0, bound - side)) for v, bound in zip(pivot, (width, height)))
    tile = min(w // 3, h - 55)
    panel = np.full((h, w, 3), 24, np.uint8)
    for n, j in enumerate((max(0, index-span), index, min(total-1, index+span))):
        if j == index:
            frame = image
        else:
            capture.set(cv2.CAP_PROP_POS_FRAMES, j)
            ok, frame = capture.read()
            if not ok:
                continue
        panel[40:40+tile, n*tile:(n+1)*tile] = cv2.resize(frame[y:y+side, x:x+side], (tile, tile))
        cv2.putText(panel, f"{j/fps:.3f}s", (n*tile+8, 30), 0, .65, (200, 255, 200), 1)
    cv2.putText(panel, "Space: back", (5, 54+tile), 0, .5, (255, 255, 255), 1)
    return panel


def annotate(video, output, start, step, assist=False):
    capture = cv2.VideoCapture(str(video))
    title = "ADOFAI video annotation"
    window_opened = False
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, image = capture.read()
        if not ok or total < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video frames and frame rate from {video}")
        h, w = image.shape[:2]
        scale = min(1, 1400 / w, 760 / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        data = load_labels(output, {"version": 1, "video": str(video), "video_size_bytes": video.stat().st_size,
                                    "fps": fps, "width": w, "height": h})
        labels = data["frames"]
        suggestions = {}
        events = {}
        if assist:
            path = RESULTS / "suggestions" / f"{video.stem}.json"
            if not path.is_file() or output == path.resolve():
                raise ValueError("Use a matching suggestion file and a separate annotation output.")
            proposals = load_labels(path, {k: data[k] for k in ("version", "video", "video_size_bytes", "fps", "width", "height")})
            suggestions = proposals["proposals"]
            events = proposals["events"]
        schedule = sorted(map(int, suggestions))
        drafts = {}
        event_drafts = {}
        selected = None
        comparing = False
        dense_step = max(1, step // 4)
        if start is None:
            start_index = max((int(frame) for frame in labels), default=-step) + step
            if assist:
                start_index = next((i for i in schedule if str(i) not in labels), total)
                if start_index == total:
                    print("All suggestions reviewed. Use --start to revisit a timestamp.")
                    return
            elif data.get("step") == step:
                start_index = data.get("next_frame", start_index)
        else:
            start_index = round(start * fps)
        index = min(total - 1, start_index)
        loaded_index = 0
        needs_repaint = True
        message = "Markers are saved in original video pixels."

        def current_points():
            if index in drafts:
                return drafts[index]
            if str(index) in labels:
                previous = labels[str(index)]
                return [previous[key] for key, _, _ in LANDMARKS if key in previous]
            return list(suggestions.get(str(index), []))

        def edit_points():
            if index not in drafts:
                drafts[index] = current_points()
            return drafts[index]

        def place(point):
            nonlocal needs_repaint, message, selected
            points = edit_points()
            if selected is not None:
                points[selected] = point
                selected = None
            elif len(points) < len(LANDMARKS):
                points.append(point)
            message = ""
            needs_repaint = True

        def click(event, x, y, _flags, _param):
            if not comparing and event == cv2.EVENT_LBUTTONDOWN and 0 <= x < size[0] and 0 <= y < size[1]:
                place([x * w // size[0], y * h // size[1]])

        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        window_opened = True
        cv2.setMouseCallback(title, click)
        movement = {ord("a"): -step, ord("d"): step, ord("j"): -1, ord("l"): 1}
        while True:
            if index != loaded_index:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode video frame {index+1}.")
                loaded_index = index
                needs_repaint = True
            event = event_drafts.get(index, labels.get(str(index), {}).get("event", events.get(str(index), "none")))
            if needs_repaint:
                points = current_points()
                if comparing:
                    panel = compare_frames(capture, index, total, fps, image, size, points)
                else:
                    hint = "Saved" if str(index) in labels else "Unconfirmed proposal" if str(index) in suggestions else "Manual"
                    panel = draw_panel(image, size, points, index, total, fps, len(labels),
                                       f"{hint}   {message}", step, dense_step, event, selected, assist)
                cv2.imshow(title, panel)
                needs_repaint = False
            key = cv2.waitKeyEx(32)
            if ord("A") <= key <= ord("Z"):
                key += ord("a") - ord("A")
            if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                comparing = not comparing
                needs_repaint = True
            elif comparing:
                continue
            elif key in movement:
                selected = None
                index = max(0, min(total - 1, index + movement[key]))
                message = ""
            elif ord("1") <= key <= ord("7"):
                n = key - ord("1")
                selected = n if n < len(current_points()) and selected != n else None
                needs_repaint = True
            elif key == ord("r") and len(current_points()) >= 2:
                points = edit_points()
                points[0], points[1] = points[1], points[0]
                selected = None
                needs_repaint = True
            elif key == ord("e"):
                event_drafts[index] = {"none": "advance", "advance": "reject", "reject": "none"}[event]
                needs_repaint = True
            elif key in (8, ord("u")):
                selected = None
                points = edit_points()
                if points:
                    points.pop()
                needs_repaint = True
            elif key == ord("x"):
                place(None)
            elif key in (10, 13, ord("s")):
                points = edit_points()
                if selected is not None or len(points) != len(LANDMARKS):
                    message = "Click each remaining point, or press X if it is not visible."
                else:
                    labels[str(index)] = {name: point for (name, _, _), point in zip(LANDMARKS, points)}
                    labels[str(index)]["event"] = event
                    event_drafts.pop(index, None)
                    # 直道用 Enter，转弯、换球和减速处用 S 加密，续标时保留这次跳距。
                    jump = dense_step if key == ord("s") else step
                    data["step"] = step
                    data["next_frame"] = min(total - 1, index + jump)
                    if assist and key != ord("s"):
                        after = schedule[bisect_right(schedule, index):]
                        data["next_frame"] = next((j for j in after if str(j) not in labels), total)
                    save_labels(output, data)
                    drafts.pop(index)
                    message = f"Saved frame {index+1}."
                    index = data["next_frame"]
                    if index >= total:
                        print("End of review list. Run again to review skipped frames.")
                        break
                needs_repaint = True
        if drafts:
            print(f"Unsaved drafts: {len(drafts)}. Enter or S saves the current frame.")
        if labels:
            print(f"Saved {len(labels)} frames to {output}")
    finally:
        capture.release()
        if window_opened:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Source MP4; defaults to the newest raw capture.")
    parser.add_argument("--assist", action="store_true", help="Review matching proposals without training on unconfirmed points.")
    parser.add_argument("--output", type=Path, help="JSON label file; defaults to results/annotations.")
    parser.add_argument("--start", type=float, help="Start at this timestamp in seconds.")
    parser.add_argument("--step", type=int, default=5, help="Frame jump with A/D or Enter. S saves with a quarter step.")
    args = parser.parse_args()
    if args.step < 1 or (args.start is not None and not 0 <= args.start < float("inf")):
        parser.error("--step must be positive and --start must be non-negative.")
    video = args.video or max(RESULTS.glob("*_raw_*.mp4"), key=lambda path: path.stat().st_mtime, default=None)
    if video is None or not video.is_file():
        parser.error("Record a raw video or supply a video path with --video.")
    enable_dpi_awareness()
    output = args.output or (RESULTS / "annotations" / f"{video.stem}.json")
    try:
        annotate(video.resolve(), output.resolve(), args.start, args.step, args.assist)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
