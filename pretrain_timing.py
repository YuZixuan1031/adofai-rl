"""随机单拍角度控制预训练。无游戏、无键盘、无录像，成绩只代表该仿真任务。"""

import argparse
import csv
from dataclasses import replace
import math

import numpy as np
import torch

from config import CHECKPOINTS, LOGS, OBS_SIZE, RESULTS, select_device
from train import append_rollout, create_agent, load_checkpoint, save_checkpoint


def attempt(agent, rng, training, delay=1, expanded=False):
    # 1 帧 = 1/60 秒。生成与实机一致的角度与角速度特征，不给策略输入按键答案。
    sign = rng.choice([-1, 1])
    omega = sign * rng.uniform(65, 210) / 3600
    heading = rng.choice([0, .5, 1, -.5])
    gap = rng.choice([.5, 1., 1., 1., 1.5]) - rng.random() * abs(omega)
    if expanded:
        # 保留原直道课程，同时采样斜向、锐角与长弧，不使用关卡号或格号。
        heading = rng.integers(-4, 4) / 4 if rng.random() < .8 else rng.uniform(-1, 1)
        gap = rng.choice([.25,.5,.75,.75,1.,1.,1.25,1.5,1.75]) - rng.random() * abs(omega)
    state = np.zeros(OBS_SIZE, dtype=np.float32)
    state[4] = omega
    state[9] = sign < 0
    state[10] = 1
    depth = rng.integers(1, 6)
    state[-1] = depth / 5
    if depth == 1:
        state[10] = .5
    for j in [7, 11, 12, 13][:depth-1]:
        state[j] = rng.choice([0, 0, 0, -.5, .5])
    if expanded and rng.random() < .65:
        depth = 5
        state[10] = state[-1] = 1
        turns = rng.choice([0., .25, -.25, .5, -.5, 2/3, -2/3], 4)
        if rng.random() < .5:
            turns[1:] = rng.choice([.5, -.5])
        state[[7, 11, 12, 13]] = turns
    if expanded in ("zigzag", "dense") and rng.random() < .5:
        # 交替转弯课程，随机旋转、镜像和变速，保留一半原课程样本。
        heading = rng.integers(-12, 12) / 12
        omega = sign * rng.uniform(100, 270) / 3600
        gap = rng.choice([1/3, .5, 1., 1.5, 5/3]) - rng.random() * abs(omega)
        turn = rng.choice([-1, 1]) * rng.choice([1/3, .5, 2/3, 2/3, .75])
        state[4] = omega
        state[10] = state[-1] = 1
        state[[7, 11, 12, 13]] = [turn, -turn, turn, -turn]
    jitter = None
    if expanded == "dense" and rng.random() < .7:
        # 高速课程保留 30% 的原课程。新的样本包含短弧、角速度噪声和帧间隔变化。
        # 在动作前一次性抽取整段扰动，让两个策略在同一测试种子下使用相同的题目。
        omega = sign * rng.uniform(180, 540) / 3600
        heading = rng.integers(-12, 12)/12
        gap = rng.choice([1/6, 1/3, .5, .5, 1., 1., 1.5, 5/3]) - rng.random()*abs(omega)
        jitter = rng.uniform(.75, 1.25, size=(64, 2))
    transitions = []
    previous = omega
    for t in range(128):
        if jitter is not None:
            measured = omega * jitter[t,0]
            state[4], state[5] = measured, measured-previous
            previous = measured
        theta = math.pi * (heading - sign * gap)
        state[0] = state[3] = math.cos(theta)
        state[1] = state[2] = math.sin(theta)
        state[6] = (sign * gap + 1) % 2 - 1
        state[8] = min(1., (t + 2) / 5.76)
        action, policy = agent.select_action(state, training=training)
        # 训练时输入延迟为一帧，测试时可改变延迟。窗外按键与漏按都结束尝试。
        error = abs(gap - delay * abs(omega))
        success = bool(action and error <= .10)
        if action:
            reward = 1.5 - 5 * error if success else -1.
        elif gap < -.08:
            reward = -1.
        else:
            reward = -.001
        done = bool(action or gap < -.08)
        transitions.append((state.copy(), action, reward, None, not done, policy))
        if done:
            break
        gap -= abs(omega) * (jitter[t,1] if jitter is not None else 1.)
    for i, row in enumerate(transitions):
        successor = transitions[i+1][0] if row[4] else np.zeros_like(state)
        transitions[i] = (*row[:3], successor, *row[4:])
    return transitions, success


def evaluate(agent, seed, delay=1, expanded=False):
    rng = np.random.default_rng(seed)
    return sum(attempt(agent, rng, False, delay, expanded)[1] for _ in range(200)) / 200


def plot_comparison(scores, tag="sim_timing"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(top=.76, bottom=.21, left=.075, right=.97, wspace=.23)
    fig.text(.075, .91, "Single-beat control in simulation", fontsize=17, weight="bold")
    fig.text(.075, .84, "200 trials per point   /   60 decisions per second   /   No game footage or player labels", fontsize=10)
    for algo, name, color, marker in (("ddqn", "Dueling DDQN", "#00679b", "o"), ("ppo", "PPO", "#bc5315", "^")):
        with (LOGS / f"{algo}_{tag}.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        axes[0].plot([int(r["episode"]) for r in rows], [100*float(r["selection_hit_rate"]) for r in rows],
                     label=name, color=color, marker=marker, ms=5, lw=2)
        axes[1].plot(range(5), 100*np.asarray(scores[algo]), label=name, color=color, marker=marker, ms=6, lw=2)
    axes[0].set(xlabel="Training attempts", ylabel="Hit rate (%)", title="A    Checkpoint selection")
    axes[1].set(xlabel="Input delay (frames)", title="B    Independent delay test", xticks=range(5))
    for ax in axes:
        ax.set_ylim(-4, 106)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.text(.075, .035, "Success means timing a single press within the simulated angular window. No full levels were tested.", fontsize=9)
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / f"{tag}_comparison.png", dpi=300)
    plt.close(fig)


def compare_transfer(device, seed):
    """同一组未参与选模的题目交叉测试。按种子存行，方便检查高速微调是否损伤基础技能。"""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "sim_transfer.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["algo", "training", "test", "seed", "trials", "hits", "hit_rate"])
        for algo in ("ddqn", "ppo"):
            policy = create_agent(algo, device, training=False)
            for stage in ("sim_timing", "sim_dense"):
                load_checkpoint(CHECKPOINTS / f"{algo}_{stage}_best.pt", algo, policy, device)
                for domain in ("basic", "dense"):
                    hits = []
                    for test_seed in range(seed+100, seed+105):
                        rate = evaluate(policy, test_seed, expanded=False if domain == "basic" else "dense")
                        hits.append(round(rate*200))
                        writer.writerow([algo, stage, domain, test_seed, 200, hits[-1], rate])
                    print(f"{algo} {stage} / {domain} = {sum(hits)}/1000", flush=True)
    print(path)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = select_device(args.device)
    if args.transfer:
        compare_transfer(device, args.seed)
        return
    rng = np.random.default_rng(args.seed)
    agent = create_agent(args.algo, device, args.seed, finetune=bool(args.resume))
    if args.resume:
        load_checkpoint(args.resume, args.algo, agent, device)
    if args.stage_tag is None:
        args.stage_tag = ("sim_dense" if args.dense else "sim_zigzag" if args.zigzag
                          else "sim_angles" if args.resume else "sim_timing")
    curriculum = "dense" if args.dense else "zigzag" if args.zigzag else bool(args.resume)
    if args.algo == "ddqn":
        agent.config = replace(agent.config, epsilon_start=.14, epsilon_decay_steps=18000,
                               epsilon_end=.006, target_interval=100)
    else:
        agent.config = replace(agent.config, epochs=6, entropy_coef=.003)
    CHECKPOINTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    stem = f"{args.algo}_{args.stage_tag}"
    path = CHECKPOINTS / f"{stem}_best.pt"
    if args.compare:
        scores = {}
        for algo in ("ddqn", "ppo"):
            policy = create_agent(algo, device, training=False)
            load_checkpoint(CHECKPOINTS / f"{algo}_{args.stage_tag}_best.pt", algo, policy, device)
            scores[algo] = [evaluate(policy, args.seed + 2, delay, curriculum) for delay in range(5)]
        plot_comparison(scores, args.stage_tag)
        with (RESULTS/f"{args.stage_tag}_delay.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(["algo", "seed", "delay_frames", "trials", "hits", "hit_rate"])
            for algo, rates in scores.items():
                for delay, rate in enumerate(rates):
                    writer.writerow([algo, args.seed+2, delay, 200, round(rate*200), rate])
        return
    if args.test:
        load_checkpoint(path, args.algo, agent, device)
        for delay in (0, 1, 2, 3, 4):
            score = evaluate(agent, args.seed + 2, delay, curriculum)
            print(f"{args.algo} delay={delay} frames: {score:.1%} (200 single beats)")
        return
    if path.exists():
        raise FileExistsError(path)
    rollout = []
    best = -1
    losses = []
    wins = []
    returns = []
    entropies = []
    steps = 0
    with (LOGS / f"{stem}.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "steps_total", "training_hit_rate", "loss", "selection_hit_rate",
                         "mean_episode_reward", "epsilon_or_entropy"])
        for episode in range(args.episodes + 1):
            if episode:
                rows, hit = attempt(agent, rng, True, expanded=curriculum)
                wins.append(hit)
                returns.append(sum(r[2] for r in rows))
                if args.algo == "ddqn":
                    for row in rows:
                        agent.replay.add(*row[:5])
                        steps += 1
                        if steps % 12 == 0:
                            loss = agent.update()
                            if loss is not None:
                                losses.append(loss)
                else:
                    steps += len(rows)
                    append_rollout(agent, rollout, rows)
                    if len(rollout) >= agent.config.rollout_steps or episode == args.episodes:
                        for loss, entropy, _ in agent.update(rollout, lambda: False):
                            losses.append(loss)
                            entropies.append(entropy)
                        rollout.clear()
            if episode % 500 == 0 or episode == args.episodes:
                score = evaluate(agent, args.seed + 1, expanded=curriculum)
                metric = agent.epsilon if args.algo == "ddqn" else np.mean(entropies) if entropies else ""
                writer.writerow([episode, steps, np.mean(wins) if wins else "",
                                 np.mean(losses) if losses else "", score, np.mean(returns) if returns else "", metric])
                f.flush()
                wins.clear()
                losses.clear()
                returns.clear()
                entropies.clear()
                print(f"{stem} episode={episode} sim_selection={score:.1%}", flush=True)
                if score > best:
                    best = score
                    save_checkpoint(path, args, agent, episode, best)
    load_checkpoint(path, args.algo, agent, device)
    print(f"Independent single-beat simulation (200 trials): {evaluate(agent, args.seed + 2, expanded=curriculum):.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("ddqn", "ppo"), default="ddqn")
    parser.add_argument("--compare", action="store_true", help="Compare both existing simulation runs.")
    parser.add_argument("--transfer", action="store_true", help="Cross-test base and dense DDQN/PPO on five held-out seeds.")
    parser.add_argument("--episodes", type=int, default=6000)
    parser.add_argument("--resume", help="Start expanded angle training from a previous policy.")
    parser.add_argument("--zigzag", action="store_true", help="Mix alternating turns into angle training.")
    parser.add_argument("--dense", action="store_true", help="Train or test the mixed high-speed timing curriculum.")
    parser.add_argument("--test", action="store_true", help="Evaluate the existing weights at 0-4 frames of delay.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--stage_tag", help="Use a new label to preserve previously trained weights.")
    parser.set_defaults(profile="simulation", resume=None, telemetry=False, vision_checkpoint=None)
    options = parser.parse_args()
    if options.stage_tag is not None and (not options.stage_tag or not options.stage_tag.replace("_","").replace("-","").isalnum()):
        parser.error("Use a short alphanumeric tag, hyphens or underscores.")
    if options.dense and options.zigzag:
        parser.error("Choose either --dense or --zigzag")
    if options.zigzag and not (options.resume or options.test or options.compare):
        parser.error("--zigzag requires --resume")
    if options.episodes < 1:
        parser.error("Use positive episodes.")
    run(options)
