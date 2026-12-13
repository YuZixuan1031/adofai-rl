"""横向比较训练日志、测试跨关卡策略、输出带视觉叠加的调试 MP4。"""

import argparse
from collections import Counter
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from queue import Full, Queue
import re
from threading import Thread
from time import perf_counter

from config import CHECKPOINTS, RECORDINGS, RESULTS, WORKSHOP, select_device


def compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    RESULTS.mkdir(exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    figure.suptitle("ADOFAI training comparison", fontsize=16)
    fields = ("episode", "total_reward", "max_progress_pct", "loss")
    for csv_path, label, color, loss_axis in (
        (args.ddqn_csv, "Dueling DDQN", "#0072B2", axes[1, 0]),
        (args.ppo_csv, "PPO", "#D55E00", axes[1, 1]),
    ):
        run = pd.read_csv(csv_path)
        missing = set(fields).difference(run.columns)
        if run.empty or missing:
            raise ValueError(f"{csv_path}: empty CSV or missing columns: {sorted(missing)}")
        for axis, field, ylabel in (
            (axes[0, 0], "total_reward", "Episode reward"),
            (axes[0, 1], "max_progress_pct", "Maximum level progress (%)"),
            (loss_axis, "loss", "Optimization loss"),
        ):
            raw = pd.to_numeric(run[field], errors="coerce")
            if "outcome" in run and field != "loss":
                raw = raw.where(run.outcome.isin(("failed", "clear", "time_limit")))
            points = raw.dropna()
            if points.empty:
                axis.plot([], [], color=color, label=f"{label} (no data)")
            else:
                episodes = run.episode.loc[points.index]
                axis.scatter(episodes, points, s=9, alpha=0.29, color=color, linewidths=0)
                axis.plot(episodes, points.rolling(args.smooth, min_periods=1).mean(),
                          label=label, color=color, linewidth=2)
            axis.set(xlabel="Episode", ylabel=ylabel)
            axis.grid(alpha=0.22)
    axes[0, 1].set_ylim(-2, 102)
    axes[1, 0].set_title("DDQN weighted Huber loss")
    axes[1, 1].set_title("PPO combined objective loss")
    for axis in axes.flat:
        axis.legend(frameon=False)
    base = RESULTS / f"{args.tag}_comparison"
    for extension in (".png", ".pdf"):
        output = base.with_suffix(extension)
        figure.savefig(output, dpi=300, facecolor="white")
        print(output)
    plt.close(figure)


class DebugRecorder:
    """工作线程绘制和编码。队列满时丢帧，按采集时间戳维持视频时间轴。"""

    def __init__(self, path, fps, text_at_bottom=False, desktop=None):
        self.path = path
        self.fps = fps
        self.desktop = desktop
        self.text_at_bottom = text_at_bottom
        self.queue = Queue(maxsize=12)
        self.error = None
        self.dropped = 0
        self.written = 0
        self.thread = Thread(target=self._encode, daemon=True)
        self.thread.start()

    def add(self, sample, text):
        self._enqueue((sample.frame, sample.captured_at, sample, text))

    def add_frame(self, frame, captured_at):
        self._enqueue((frame, captured_at, None, ""))

    def _enqueue(self, item):
        if self.error:
            raise RuntimeError(f"Debug video failed: {self.path}") from self.error
        try:
            self.queue.put_nowait(item)
        except Full:
            self.dropped += 1

    def _encode(self):
        import cv2
        from dataclasses import replace
        from mss import MSS
        import numpy as np
        from vision_perception import draw_overlay, telemetry_overlay

        writer = None
        # 有的 Windows VideoWriter 后端对 Unicode 路径支持不完整。
        # 先写入系统临时目录的 ASCII 文件名，再复制到项目 results。
        from shutil import copyfile
        from tempfile import TemporaryDirectory

        capture = None
        try:
            if self.desktop is not None:
                capture = MSS()
            with TemporaryDirectory(prefix="adofai_video_") as directory:
                output = Path(directory) / "capture.mp4"
                first_time = None
                previous = None
                try:
                    while (item := self.queue.get()) is not None:
                        frame, captured_at, sample, text = item
                        if first_time is not None and int((captured_at-first_time)*self.fps) < self.written:
                            continue
                        if capture is not None:
                            # 遥测录制按需截取游戏客户区，采集和压缩都不占用动作线程。
                            area = self.desktop.client_area()
                            if not area or not self.desktop.foreground():
                                continue
                            frame = np.asarray(capture.grab(area))[:, :, :3]
                            if not self.desktop.foreground():
                                continue
                            if frame.shape[1] > 1280:
                                frame = cv2.resize(frame, (1280, round(frame.shape[0]*1280/frame.shape[1])))
                            sample = replace(sample, frame=frame)
                        if first_time is None:
                            first_time = captured_at
                            height, width = frame.shape[:2]
                            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                                     self.fps, (width - width % 2, height - height % 2))
                            if not writer.isOpened():
                                raise RuntimeError("OpenCV could not open an MP4 VideoWriter.")
                            print(f"Recording started: {self.path.name} ({self.fps:g} fps)", flush=True)
                        index = int((captured_at - first_time) * self.fps)
                        if index < self.written:
                            continue
                        while previous is not None and self.written < index:
                            writer.write(previous)
                            self.written += 1
                        if capture is not None:
                            shown = telemetry_overlay(sample, text)
                        else:
                            shown = draw_overlay(sample, text, self.text_at_bottom) if sample is not None else frame
                        if shown.shape[:2] != (height, width):
                            shown = cv2.resize(shown, (width, height))
                        previous = shown[:height-height % 2, :width-width % 2]
                        writer.write(previous)
                        self.written += 1
                finally:
                    if writer is not None:
                        writer.release()
                if self.written:
                    copyfile(output, self.path)
        except Exception as exc:
            self.error = exc
        finally:
            if capture is not None:
                capture.close()

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except Full:
                continue
        self.thread.join()
        if self.error:
            raise RuntimeError(f"Debug video failed: {self.path}") from self.error
        if self.written:
            print(f"Video {self.path}; queue drops={self.dropped}")


def save_result(env, path, delay):
    """等结算动画展开，只截取前台游戏客户区，不依赖视觉校准位置。"""
    import cv2
    import mss
    import numpy as np

    env.input.stop.wait(delay)
    env.input.check()
    if not env.input.foreground():
        return False
    area = env.input.client_area()
    if area is None:
        return False
    with mss.MSS() as capture:
        shot = capture.grab(area)
    if not env.input.foreground():
        return False
    ok, jpg = cv2.imencode(".jpg", np.asarray(shot)[:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        return False
    path.write_bytes(jpg.tobytes())
    return True


def write_trace(path, rows, algo):
    """局间落盘，避免游戏运行期间频繁写文件。角度均为度。"""
    prefix = "q" if algo == "ddqn" else "prob"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "time_ms", "status", "floor", "progress_pct", "speed", "theta_deg",
                         "omega_deg_per_tick", "ccw", "target_delta_deg", "turn2", "turn3", "turn4", "turn5",
                         prefix+"_wait", prefix+"_press", "action", "sent", "send_delay_ms",
                         "next_floor", "next_status", "reward", "outcome", "policy_ms", "input_age_ms", "input_result",
                         "judgments", "timing_arm", "base_action", "matched_floor", "window"])
        for step, (at, status, floor, progress, speed, theta, state, values, action, sent, delay,
                   next_floor, next_status, reward, reason, policy_ms, age_ms, result, judgments, arm, base,
                   matched, window) in enumerate(rows, 1):
            depth = round(float(state[-1]) * 5)
            angles = [round(float(state[i])*180, 3) for i in (6, 7, 11, 12, 13)][:depth]
            writer.writerow([step, round(at*1000, 2), status, floor, progress, speed,
                             round(math.degrees(theta), 3) if theta is not None else None,
                             round(float(state[4])*180, 3), int(state[9]), *angles, *([None]*(5-depth)),
                             *[round(v, 6) for v in values], action, int(sent),
                             round(delay*1000, 2) if sent else None, next_floor, next_status, round(reward, 5), reason,
                             round(policy_ms, 3), round(age_ms, 3) if age_ms is not None else None, result,
                             "|".join(judgments), arm, base, matched, window])


def portal_mode(mode, level):
    if mode == "official" and re.fullmatch(r"(?:[6-9]|1[0-2])-[Xx]", level or ""):
        return "official_down"
    return mode


def chapter_targets(start, attempts):
    if not attempts:
        return (start,)
    last = attempts[-1]
    level = last["level"]
    if last["reason"] == "failed":
        return (level,)
    if last["reason"] != "clear" or level.endswith("-X"):
        return ()
    chapter, part = level.split("-")
    return (f"{chapter}-{int(part)+1}", f"{chapter}-X")


def workshop_info(item_id):
    # 只取谱面元数据。旧版 .adofai 文件可能有尾逗号，单独解析各字段。
    text = (WORKSHOP / str(item_id) / "main.adofai").read_text(encoding="utf-8-sig")
    def field(key):
        match = re.search(r'"' + key + r'"\s*:\s*("(?:\\.|[^"\\])*"|\d+)', text)
        if not match:
            raise ValueError(f"Missing {key} in workshop item {item_id}")
        return json.loads(match[1])

    def clean(value):
        return " ".join(re.sub(r"<[^>]*>", "", value).split())

    return int(field("difficulty")), clean(field("song")), clean(field("author")), item_id


def workshop_results(path, args, tag, attempts):
    difficulty, song, author, item_id = args.chart
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(["run", "id", "song", "author", "difficulty", "algo", "checkpoint", "test_kind",
                             "episode", "start_floor", "outcome", "max_progress_pct", "confirmed_hits"])
        for n, item in enumerate(attempts, 1):
            # 工坊标题和作者来自外部，避免表格软件将文本当作公式。
            safe = [("'" + s if s.startswith(("=", "+", "-", "@")) else s) for s in (song, author)]
            writer.writerow([tag, item_id, *safe, difficulty, args.algo, args.checkpoint.name, args.test_kind,
                             n, item["start_floor"], item["reason"], item["max_progress_pct"], item["confirmed_hits"]])


def evaluate(args):
    import torch
    from adofai_env import AdofaiEnv, EmergencyStop
    from train import create_agent, load_checkpoint

    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    agent = create_agent(args.algo, device, training=False)
    source = load_checkpoint(args.checkpoint, args.algo, agent, device)
    (agent.online if args.algo == "ddqn" else agent.network).eval()
    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tag = f"{args.tag}_{args.algo}_{stamp}"
    if args.record_debug:
        RECORDINGS.mkdir(exist_ok=True)
    if source["profile"] != "simulation" and bool(source.get("telemetry")) != args.telemetry:
        raise ValueError("Use the same --telemetry setting as the trained policy.")
    # 单关评估在训练关通过后停止，整章评估由 reset 确认结算并等待下一关。
    lesson = args.reenter != "custom" and re.fullmatch(r"\d+-\d+", args.level_tag or "")
    env = AdofaiEnv(args.profile, render_mode="rgb_array" if args.record_debug and not args.telemetry else None,
                    telemetry=args.telemetry, vision_checkpoint=args.vision_checkpoint or source.get("vision_checkpoint"),
                    reenter=portal_mode(args.reenter, args.level_tag))
    attempts = []
    memory = None
    hints = None
    if args.practice and args.chart:
        from chart_hints import ChartHints
        from workshop_select import visual_offsets
        hints = ChartHints(args.item)
        env.vision.visual_offsets = visual_offsets(args.item)
        # 观测模组跨过中旋格。若中旋后的显示格被挪动，受影响的是中旋前的入射方向。
        for floor in hints.before_midspin:
            if floor+1 in env.vision.visual_offsets:
                env.vision.visual_offsets[floor] = env.vision.visual_offsets[floor+1]
        env.vision.logical_headings = hints.logical
        print(f"Tempo sections: {hints.sections}, short folds: {len(hints.chords)}", flush=True)
    interrupted = False
    reset_error = None
    try:
        if getattr(args, "cards", None):
            from workshop_select import select
            select(env, args.item, args.cards)
            env.level_length = args.cards[args.item][1]
        if args.start_delay:
            print(f"Starting in {args.start_delay:g} s. Switch to the game and start recording.", flush=True)
            env.input.stop.wait(args.start_delay)
            env.input.check()
        for episode in range(1, args.episodes + 1):
            recorder = None
            trace = []
            counts = Counter()
            try:
                try:
                    if args.chapter:
                        targets = chapter_targets(args.chapter, attempts)
                        print(f"Waiting for {' or '.join(targets)}", flush=True)
                        observation, _ = env.reset(options={"allowed_levels": targets})
                        print(f"Playing {env.active_level}", flush=True)
                    else:
                        observation, _ = env.reset(options={"queued": bool(getattr(args, "cards", None)),
                                                            "window": getattr(args, "window", None)})
                except TimeoutError as exc:
                    reset_error = str(exc)
                    print(f"Stopped before episode {episode}: {exc}")
                    break
                if args.record_debug:
                    recorder = DebugRecorder(RECORDINGS / f"{tag}_ep{episode:03}.mp4", args.video_fps,
                                             desktop=env.input if args.telemetry else None)
                if args.practice:
                    from workshop_practice import TimingMemory
                    if not env.vision.window:
                        reset_error = "Practice requires Observer 1.3.0. Restart the game."
                        print(reset_error)
                        break
                    path = CHECKPOINTS / "practice" / str(args.item) / (
                        f"{args.algo}_{args.checkpoint.stem}_{env.vision.window}_{env.vision.count}.json")
                    if memory is None or memory.path != path:
                        memory = TimingMemory(path)
                        print(f"Timing memory: {path}", flush=True)
                    memory.begin()
                    if hints:
                        hints.reset()
                while True:
                    if args.trace:
                        before = env.sample
                        floor, speed = env.vision.floor, env.vision.speed
                        started = perf_counter()
                    action, values = agent.select_action(observation, diagnostics=recorder is not None or args.trace)
                    if args.trace:
                        base = action
                        arm = "base"
                        if memory:
                            memory.beats.track(floor, before, speed)
                            action = memory.choose(floor, before, base)
                            arm = memory.arm
                            if arm == "base" and not memory.wait_for_arc and not action:
                                action = memory.beats.assist(floor, before, action, env.period)
                                if action:
                                    arm = "beat"
                            if hints:
                                action, special = hints.choose(floor, before, action, env.last_press, env.period,
                                                               correction=memory.correction(floor))
                                arm = special or arm
                                env.chord = special == "chord"
                        policy_ms = (perf_counter() - started) * 1000
                    if recorder is not None:
                        label = "Q" if args.algo == "ddqn" else "P"
                        detail = f"{label} wait {values[0]:.3f}   press {values[1]:.3f}   action {action}"
                        if args.telemetry:
                            detail = f"{args.algo.upper()}   #{env.vision.floor}   {detail}   {arm if memory else 'fixed'}"
                        recorder.add(env.sample, detail)
                    observation, reward, terminated, truncated, info = env.step(action)
                    if args.trace:
                        sent = info["pressed"]
                        if sent and hints and (arm == "chord" or arm.startswith("steady_")):
                            hints.sent_floor = floor
                        judgments = env.vision.judgments
                        if (hints and hints.sent_floor == env.vision.floor and "TooEarly" in judgments
                                and env.sample.status == "running"):
                            # 太快不一定死亡。只在仍处原格且有明确拒绝判定时允许下一次尝试。
                            hints.sent_floor = hints.due = hints.chord_at = None
                            hints.history.clear()
                        counts.update(judgments)
                        matched = None
                        if memory:
                            matched = memory.observe(floor, before.status, sent, env.input_result,
                                                     env.sample.captured_at, env.last_press, judgments, arm)
                        trace.append((before.captured_at - env.episode_started, before.status, floor, before.progress,
                                      speed, before.geometry.theta if before.geometry else None, before.state, values,
                                      action, sent, env.last_press - before.captured_at if sent else None,
                                      env.vision.floor, env.sample.status, reward, info["reason"],
                                      policy_ms, env.input_age_ms, env.input_result, judgments,
                                      arm, base, matched, env.vision.window))
                    if terminated or truncated:
                        if recorder is not None and info["reason"] != "focus_lost":
                            recorder.add(env.sample, info["reason"])
                            if args.telemetry and info["reason"] == "clear":
                                from dataclasses import replace
                                # 保留结算动画和实际精度，复用等待截图的时间，不再做决策。
                                until = perf_counter() + max(3., args.result_delay if args.save_result else 0.)
                                while perf_counter() < until and env.input.foreground():
                                    env.input.check()
                                    recorder.add(replace(env.sample, captured_at=perf_counter()), "LEVEL COMPLETE")
                                    env.input.stop.wait(1 / args.video_fps)
                        break
                if args.chapter:
                    info["level"] = env.active_level
                if args.trace:
                    info["judgments"] = dict(counts)
                    info["window"] = env.vision.window
                if memory:
                    info["learning"] = memory.finish(info["reason"], env.vision.floor)
                    print(f"Practice: {info['learning'] or 'no eligible adjustment'}", flush=True)
                attempts.append(info)
                print(f"Episode {episode}: {info['reason']} progress={info['max_progress_pct']}")
                if args.chapter and chapter_targets(args.chapter, attempts):
                    continue
                if not args.chapter and lesson and info["reason"] == "clear":
                    print("Lesson cleared. Stopping before the next level.")
                    break
                if args.save_result and info["reason"] == "clear":
                    path = RESULTS / f"{tag}_ep{episode:03}_result.jpg"
                    try:
                        delay = 0 if recorder is not None and args.telemetry else args.result_delay
                        saved = save_result(env, path, delay)
                    except (OSError, RuntimeError) as exc:
                        print(f"Could not capture result: {exc}")
                        saved = False
                    info["screenshot"] = path.name if saved else "未获取"
                    print(f"Result screenshot: {info['screenshot']}", flush=True)
                    if not env.input.foreground():
                        break
                if args.chapter or (args.practice and info["reason"] != "failed"):
                    break
            finally:
                if recorder is not None:
                    recorder.close()
                if trace:
                    suffix = f"_{env.active_level}" if args.chapter else ""
                    path = RESULTS / f"{tag}{suffix}_ep{episode:03}_trace.csv"
                    write_trace(path, trace, args.algo)
                    print(f"Decision trace: {path}", flush=True)
    except (EmergencyStop, KeyboardInterrupt):
        interrupted = True
    finally:
        env.close()
        path = RESULTS / f"{tag}_evaluation.txt"
        valid = [item for item in attempts if item["reason"] in ("failed", "clear", "time_limit")]
        progress = [item["max_progress_pct"] for item in valid if item["max_progress_pct"] is not None]
        clears = sum(item["reason"] == "clear" for item in valid)
        full = [item for item in valid if item["start_floor"] == 0]
        resumed = [item for item in valid if item["start_floor"] is not None and item["start_floor"] > 0]
        lines = [
            f"评估类型 {args.test_kind}",
            f"策略 {args.algo.upper()}（贪心）  设备 {device}",
            f"权重 {args.checkpoint.resolve()}",
            f"权重训练阶段 {source['stage_tag']}  源视觉配置 {source['profile']}",
            f"目标关卡 {args.level_tag or args.profile}  目标视觉配置 {args.profile}",
            f"计划局数 {args.episodes}  已结束 {len(attempts)}  有效 {len(valid)}  急停 {interrupted}",
            f"有效进度样本 {len(progress)} / {len(valid)}",
            f"平均进度 {sum(progress)/len(progress):.2f}%" if progress else "平均进度 无有效观测",
            f"最高进度 {max(progress):.2f}%" if progress else "最高进度 无有效观测",
            f"全部尝试通过率（含续关） {100*clears/len(valid):.2f}% ({clears}/{len(valid)})" if valid else "通关率 无有效局",
            "",
        ]
        if args.telemetry:
            for name, group in (("从起点通关率", full), ("存档点续关通过率", resumed)):
                wins = sum(item["reason"] == "clear" for item in group)
                lines.append(f"{name} {wins/len(group):.2%} ({wins}/{len(group)})" if group else f"{name} 无样本")
        if args.chapter:
            passed = [item["level"] for item in attempts if item["reason"] == "clear"]
            lines.append("已通过关卡 " + (" → ".join(passed) or "无"))
            lines.append("最终关已通过" if passed and passed[-1].endswith("-X") else "最终关尚未通过")
        if reset_error:
            lines.append(f"第 {len(attempts)+1} 局开始前停止，未计为游戏失败。{reset_error}")
        for episode, item in enumerate(attempts, 1):
            start = f"起始格 {item['start_floor']}  " if args.telemetry else ""
            if args.chapter:
                start = f"{item['level']}  {start}"
            lines.append(f"第 {episode} 局  {start}{item['reason']}  进度 {item['max_progress_pct']}  "
                         f"来源 {item['progress_source']}  确认踩点 {item['confirmed_hits']}  "
                         f"有效观测比例 {item['vision_fraction']:.1%}")
            if "screenshot" in item:
                lines.append(f"结算截图 {item['screenshot']}")
            if "judgments" in item:
                lines.append(f"判定窗口 {item['window']}  观测判定 {item['judgments']}")
            if item.get("learning"):
                lines.append(f"局部时机学习 {item['learning']}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(path)
        if args.chart and attempts:
            workshop_results(RESULTS / "workshop_results.csv", args, tag, attempts)
            if not getattr(args, "cards", None):
                from workshop_report import generate
                try:
                    generate(args.item)
                except (OSError, ValueError) as exc:
                    print(f"Raw results saved. Could not refresh plots: {exc}")
    if interrupted or reset_error or not attempts:
        return "stopped"
    return attempts[-1]["reason"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("compare", "eval", "workshop"), required=True)
    parser.add_argument("--item", type=int, help="Workshop ID. Omit in workshop mode to list installed charts.")
    parser.add_argument("--window", choices=("Lenient", "Normal", "Strict"), help="Verify the workshop judgment setting before starting.")
    parser.add_argument("--practice", action="store_true", help="Learn per-floor timing on a workshop chart until clear.")
    parser.add_argument("--tag", default="adofai")
    parser.add_argument("--ddqn_csv", type=Path)
    parser.add_argument("--ppo_csv", type=Path)
    parser.add_argument("--smooth", type=int, default=10)
    parser.add_argument("--algo", choices=("ddqn", "ppo"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--profile", default="default")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--telemetry", action="store_true")
    inputs.add_argument("--vision_checkpoint", type=Path)
    parser.add_argument("--level_tag")
    parser.add_argument("--chapter", help="Play from a lesson such as 11-3 through 11-X. Episodes cap all attempts.")
    parser.add_argument("--reenter", choices=("official", "custom"), help="Official: below for 6-X to 12-X, otherwise above. Custom: left.")
    parser.add_argument("--test_kind", choices=("same_level", "zero_shot", "finetuned"))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record_debug", action="store_true")
    recording.add_argument("--clean_run", action="store_true", help="Windowless inference with no debug encoder (default).")
    parser.add_argument("--video_fps", type=float, default=30)
    parser.add_argument("--start_delay", type=float, help="Seconds before the first episode is started.")
    parser.add_argument("--save_result", action="store_true", help="Save one game screenshot after each clear.")
    parser.add_argument("--trace", action="store_true", help="Log telemetry, decisions and sent keys per episode.")
    parser.add_argument("--result_delay", type=float, default=3, help="Seconds to wait for the result animation.")
    args = parser.parse_args()
    args.chart = None
    workshop = args.mode == "workshop"
    if args.window and not workshop:
        parser.error("--window requires workshop mode")
    if args.practice:
        if not workshop or not args.item or args.test_kind:
            parser.error("Use --practice with --mode workshop --item ID without --test_kind.")
        args.test_kind = "practice"
        args.tag += "_practice"
    if args.episodes is None:
        args.episodes = 1 if workshop else 10
    if args.start_delay is None:
        args.start_delay = 8 if workshop else 0
    args.test_kind = args.test_kind or ("zero_shot" if workshop else "same_level")
    if workshop:
        if args.item is None:
            charts = []
            for path in WORKSHOP.glob("*/main.adofai"):
                try:
                    charts.append(workshop_info(int(path.parent.name)))
                except (OSError, ValueError) as exc:
                    print(exc)
            for difficulty, song, author, item_id in sorted(charts):
                print(f"D{difficulty:02}  {item_id}  {song} / {author}")
            return
        if args.chapter or args.level_tag or args.vision_checkpoint or args.reenter == "official":
            parser.error("Workshop mode requires a manually selected custom chart and telemetry.")
        if args.algo == "ppo" and not args.checkpoint:
            parser.error("Supply a PPO checkpoint with --checkpoint.")
        try:
            args.chart = workshop_info(args.item)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        difficulty, song, author, item_id = args.chart
        args.level_tag = f"{song} / {author} (D{difficulty}, ID {item_id})"
        print(f"Manually select: {args.level_tag}", flush=True)
        args.tag = f"{args.tag}_D{difficulty}_{item_id}"
        args.algo = args.algo or "ddqn"
        args.checkpoint = args.checkpoint or CHECKPOINTS / "ddqn_sim_zigzag_best.pt"
        args.reenter = "custom"
        args.telemetry = args.trace = True
        args.save_result = args.save_result or not args.clean_run
    elif args.item is not None:
        parser.error("--item requires --mode workshop")
    if args.chapter is not None:
        if (args.mode != "eval" or not args.telemetry or args.reenter or args.level_tag
                or not re.fullmatch(r"[1-9]\d*-[1-9]\d*", args.chapter)):
            parser.error("Use --mode eval --telemetry --chapter N-M without --level_tag or --reenter.")
        args.level_tag = args.chapter + " -> " + args.chapter.split("-")[0] + "-X"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.tag):
        parser.error("Use a tag containing only letters, digits, '_' and '-'.")
    if args.mode == "compare":
        if not args.ddqn_csv or not args.ppo_csv or args.smooth < 1:
            parser.error("Compare requires --ddqn_csv, --ppo_csv and a positive --smooth.")
        compare(args)
    else:
        if (args.reenter or args.trace) and not args.telemetry:
            parser.error("--reenter and --trace require --telemetry.")
        if (not args.checkpoint or not args.algo or args.episodes < 1
                or not 0 < args.video_fps <= 120 or not 0 <= args.start_delay < float("inf")
                or not 0 <= args.result_delay < float("inf")):
            parser.error("Eval requires --checkpoint, --algo, positive episodes, FPS in (0, 120] and a non-negative delay.")
        evaluate(args)


if __name__ == "__main__":
    main()
