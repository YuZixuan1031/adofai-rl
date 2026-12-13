"""工坊循环练习。首次发现用难度与总格数交叉核验，已索引的谱面按卡片特征选择。"""
from argparse import ArgumentParser, Namespace
import csv
from itertools import count

from config import CHECKPOINTS, RESULTS
from evaluate_and_record import evaluate, workshop_info
from workshop_select import resolve, return_to_list, select, catalog
from adofai_env import AdofaiEnv, DesktopInput, EmergencyStop
from config import GameConfig


def practice(item, cards, attempts, window="Normal", algo="ddqn", video=False, dense=False, fixed=False):
    chart = workshop_info(item)
    difficulty, title, author, _ = chart
    label = f"{title} / {author} (D{difficulty}, ID {item})"
    print("Fixed policy" if fixed else "Training", label, flush=True)
    model = "ddqn_sim_zigzag_best.pt" if algo == "ddqn" else "ppo_sim_timing_best.pt"
    if dense:
        model = f"{algo}_sim_dense_best.pt"
    return evaluate(Namespace(item=item, cards=cards, chart=chart, algo=algo, window=window,
        checkpoint=CHECKPOINTS/model, device="cpu", profile="default",
        telemetry=True, reenter="custom", practice=not fixed, test_kind="fixed" if fixed else "practice",
        level_tag=label, tag=f"queue_D{difficulty}_{item}", chapter=None,
        trace=True, save_result=True, result_delay=3, start_delay=0,
        vision_checkpoint=None, record_debug=video, video_fps=30, episodes=attempts))


def recent_attempts(item, algo, window, dense=False):
    path = RESULTS / "workshop_results.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["id"] == str(item)
                and row["test_kind"] == "practice" and row["algo"] == algo
                and ("sim_dense" in row["checkpoint"]) == dense
                and row["start_floor"] == "0" and row["outcome"] in ("clear", "failed")]
    recent = []
    for row in reversed(rows):
        report = RESULTS / (row["run"]+"_evaluation.txt")
        if report.is_file() and f"判定窗口 {window} " in report.read_text(encoding="utf-8"):
            recent.append(float(row["max_progress_pct"] or 0))
        if len(recent) == 3:
            break
    return recent


def budget(item, args, rotation):
    """按从起点的表现分配练习次数。失败后续关的进度不能替代从头挑战成绩。"""
    if not args.adaptive or args.fixed:
        return args.attempts
    recent = recent_attempts(item, args.algo, args.window, args.dense)
    if len(recent) == 3 and max(recent) < 50 and max(recent)-min(recent) < 2:
        return 1 if rotation % 3 == 0 else 0
    if len(recent) >= 2 and min(recent[:2]) == 100:
        return int(rotation % 2 == 0)
    return args.attempts


def play_and_exit(item, cards, attempts, args):
    result = practice(item, cards, attempts, args.window, args.algo, args.record_debug, args.dense, args.fixed)
    print("Queue status", result, flush=True)
    if result not in ("clear", "failed"):
        return False
    env = AdofaiEnv(telemetry=True)
    try:
        if not env.input.foreground(acquire=True) or not return_to_list(env, result):
            print("List not confirmed. Queue paused.", flush=True)
            return False
        return True
    finally:
        env.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, nargs="+")
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--window", choices=("Lenient", "Normal", "Strict"), default="Normal")
    parser.add_argument("--algo", choices=("ddqn", "ppo"), default="ddqn")
    parser.add_argument("--dense", action="store_true", help="使用同一算法的高速混合课程权重")
    parser.add_argument("--fixed", action="store_true", help="关闭分谱学习和谱面辅助，固定策略对照")
    parser.add_argument("--rounds", type=int, default=0, help="0 表示持续循环，F12 急停")
    parser.add_argument("--discover", type=int, default=0, help="从列表发现并试跑的未索引谱面数量")
    parser.add_argument("--max_difficulty", type=int, default=5, help="只限制新谱的作者标称难度")
    parser.add_argument("--adaptive", action="store_true", help="减少反复卡住或已经稳定通关的谱面占用")
    parser.add_argument("--start_delay", type=float, default=0)
    parser.add_argument("--record_debug", action="store_true")
    args = parser.parse_args()
    cards = resolve()
    items = list(dict.fromkeys(args.items or ([] if args.discover else cards)))
    if (args.attempts < 1 or min(args.rounds, args.discover) < 0 or not 0 <= args.start_delay <= 60
            or not set(items) <= cards.keys() or not 1 <= args.max_difficulty <= 10):
        parser.error("Check attempts, delay and registered workshop metadata")
    if not items and not args.discover:
        parser.error("No indexed charts. Open the workshop menu and use --discover 1 --rounds 1.")
    if args.record_debug and (not args.rounds or args.rounds > 1):
        parser.error("Use --rounds 1 for a finite debug recording session.")
    if args.start_delay:
        print(f"Switch to the workshop list in {args.start_delay:g} s.", flush=True)
        guard = DesktopInput(GameConfig())
        try:
            for _ in range(round(args.start_delay * 20)):
                guard.stop.wait(.05)
                guard.check()
        finally:
            guard.close()
    discovered = []
    installed = catalog()
    for _ in range(args.discover):
        if not any(i not in cards and isinstance(info[-1], int) and 1 <= info[-1] <= args.max_difficulty
                   for i, (info, _) in installed.items()):
            print("No further eligible local charts.", flush=True)
            break
        env = AdofaiEnv(telemetry=True)
        try:
            item = select(env, None, cards, max_difficulty=args.max_difficulty)
        finally:
            env.close()
        if not play_and_exit(item, cards, args.attempts, args):
            return
        discovered.append(item)
    items = list(dict.fromkeys(items + discovered))
    if not items:
        return
    for rotation in count():
        if args.rounds and rotation >= args.rounds:
            break
        schedule = [(item, budget(item, args, rotation)) for item in items
                    if rotation or item not in discovered]
        if schedule and not any(n for _, n in schedule):
            schedule = [(items[rotation % len(items)], 1)]
        for item, attempts in schedule:
            if attempts and not play_and_exit(item, cards, attempts, args):
                return
    print("Queue finished.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (EmergencyStop, KeyboardInterrupt):
        print("Queue stopped.")
