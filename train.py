"""实时收集 ADOFAI 轨迹，在局间训练 DDQN 或 PPO。"""

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

from adofai_env import AdofaiEnv, EmergencyStop
from agent_ddqn import DDQNAgent
from agent_ppo import PPOAgent, RolloutStep
from config import CHECKPOINTS, DDQNConfig, LOGS, OBS_VERSION, PPOConfig, select_device


FIELDS = (
    "episode", "total_reward", "steps", "max_progress_pct", "loss",
    "epsilon_or_entropy", "outcome", "confirmed_hits", "vision_fraction",
    "progress_source", "progress_reads", "mean_step_ms", "optimizer_updates",
    "item", "window", "start_floor", "device", "seed",
)


def create_agent(algo, device, seed=0, training=True, finetune=False):
    if algo == "ddqn":
        config = DDQNConfig()
        if finetune:
            config = replace(config, epsilon_start=0.25, lr=config.lr / 3)
        return DDQNAgent(device, seed, config, training)
    config = PPOConfig()
    if finetune:
        config = replace(config, lr=config.lr / 3)
    return PPOAgent(device, config, training)


def load_checkpoint(path, algo, agent, device):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["algo"] != algo or data["obs_version"] not in (1, OBS_VERSION):
        raise ValueError("The checkpoint algorithm or observation schema is incompatible.")
    if data["obs_version"] == 1:
        # 原观测仍在前 11 列，新增的远端转角和深度列以零权重开始。
        from config import OBS_SIZE
        first = data["weights"]["encoder.0.weight"]
        data["weights"]["encoder.0.weight"] = torch.nn.functional.pad(first, (0, OBS_SIZE - 11))
    if algo == "ddqn":
        agent.load_weights(data["weights"])
    else:
        agent.network.load_state_dict(data["weights"])
    return data


def save_checkpoint(path, args, agent, episode, best):
    network = agent.online if args.algo == "ddqn" else agent.network
    data = {
        "algo": args.algo, "obs_version": OBS_VERSION, "episode": episode,
        "stage_tag": args.stage_tag, "profile": args.profile, "seed": args.seed,
        "best_score": best, "agent_config": asdict(agent.config),
        "resume_from": str(args.resume) if args.resume else None,
        "telemetry": args.telemetry,
        "vision_checkpoint": str(args.vision_checkpoint) if args.vision_checkpoint else None,
        "item": getattr(args, "item", None), "window": getattr(args, "window", None),
        "weights": network.state_dict(),
    }
    # 同一目录原子替换，避免急停或写盘中断破坏已有 checkpoint。
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def collect_episode(env, agent, algo, observation):
    transitions = []
    total, steps = 0.0, 0
    started = perf_counter()
    while True:
        action, policy = agent.select_action(observation, training=True)
        successor, reward, terminal, truncated, info = env.step(action)
        transitions.append((observation, action, reward, successor, info["bootstrap"], policy))
        total += reward
        steps += 1
        if terminal or truncated:
            break
        observation = successor
    return transitions, total, info, 1000 * (perf_counter() - started) / steps


def update_ddqn(agent, env, transitions):
    for state, action, reward, next_state, bootstrap, _ in transitions:
        agent.replay.add(state, action, reward, next_state, bootstrap)
    cfg = agent.config
    budget = min(cfg.max_updates_per_episode, max(1, len(transitions) // cfg.update_every))
    losses = []
    for _ in range(budget):
        env.input.check()
        loss = agent.update()
        if loss is None:
            break
        losses.append(loss)
    return (float(np.mean(losses)) if losses else None), agent.epsilon, len(losses)


def append_rollout(agent, rollout, transitions):
    for index, (state, action, reward, successor, bootstrap, policy) in enumerate(transitions):
        log_prob, value = policy
        boundary = index == len(transitions) - 1
        if not boundary:
            next_value = transitions[index+1][-1][1]
        else:
            next_value = agent.value(successor) if bootstrap else 0.0
        rollout.append(RolloutStep(state, action, reward, log_prob, value, next_value, boundary))


def update_ppo(agent, env, rollout, transitions, final_episode):
    if transitions:
        append_rollout(agent, rollout, transitions)
    # 只在局间优化。每批数据来自完成这批采样前的同一版策略。
    if not rollout or (len(rollout) < agent.config.rollout_steps and not final_episode):
        return None, None, 0
    metrics = agent.update(rollout, env.input.stop.is_set)
    rollout.clear()
    if not metrics:
        return None, None, 0
    loss, entropy, batch_sizes = np.array(metrics).T
    return float(np.average(loss, weights=batch_sizes)), float(np.average(entropy, weights=batch_sizes)), len(metrics)


def train(args):
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(1)
    agent = create_agent(args.algo, device, args.seed, finetune=args.resume is not None)
    if args.resume:
        source = load_checkpoint(args.resume, args.algo, agent, device)
        if source["profile"] != "simulation" and bool(source.get("telemetry")) != args.telemetry:
            raise ValueError("Match --telemetry to the real-game checkpoint.")
        if args.algo == "ddqn" and args.telemetry:
            # 实机每秒约 60 次决策。沿用从零训练时的探索率会在第一拍前反复乱按。
            agent.config = replace(agent.config, epsilon_start=.012, epsilon_end=.001)
    run = f"{args.algo}_{args.stage_tag}"
    CHECKPOINTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    log = LOGS / f"{run}.csv"
    if log.exists():
        raise FileExistsError(f"{log} already exists. Select a new --stage_tag.")
    best = None
    completed = 0
    rollout = []
    print(f"Device={device}; run={run}; log={log}", flush=True)
    env = AdofaiEnv(args.profile, telemetry=args.telemetry, vision_checkpoint=args.vision_checkpoint, reenter=args.reenter)
    owns_run = False
    try:
        if args.start_delay:
            print(f"Switch to the game in {args.start_delay:g} s.", flush=True)
            for _ in range(round(args.start_delay*20)):
                env.input.stop.wait(.05)
                env.input.check()
        if args.item:
            from workshop_select import resolve, select
            cards = resolve()
            if args.item not in cards:
                raise ValueError("Index the chart with workshop_queue.py --discover before training.")
            select(env, args.item, cards)
            env.level_length = cards[args.item][1]
        with log.open("x", encoding="utf-8", newline="") as stream:
            owns_run = True
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            stream.flush()
            for episode in range(1, args.episodes + 1):
                options = {"queued": True, "window": args.window} if args.item else None
                observation, _ = env.reset(seed=args.seed if episode == 1 else None, options=options)
                transitions, total, info, step_ms = collect_episode(env, agent, args.algo, observation)
                outcome = info["reason"]
                usable = outcome in ("clear", "failed", "time_limit")
                progress = info["max_progress_pct"]
                # 最优 checkpoint 保存采集本局时的策略，避免把表现归给更新后的权重。
                score = (outcome == "clear", progress if progress is not None else -1,
                         info["confirmed_hits"], total)
                if usable and (best is None or score > best):
                    best = score
                    save_checkpoint(CHECKPOINTS / f"{run}_best.pt", args, agent, episode, best)
                if args.algo == "ddqn":
                    loss, metric, updates = (
                        update_ddqn(agent, env, transitions) if usable else (None, agent.epsilon, 0)
                    )
                else:
                    loss, metric, updates = update_ppo(
                        agent, env, rollout, transitions if usable else [], episode == args.episodes
                    )
                completed = episode
                writer.writerow({
                    "episode": episode, "total_reward": total, "steps": len(transitions),
                    "max_progress_pct": progress, "loss": loss, "epsilon_or_entropy": metric,
                    "outcome": outcome, "confirmed_hits": info["confirmed_hits"],
                    "vision_fraction": info["vision_fraction"], "progress_source": info["progress_source"],
                    "progress_reads": info["progress_reads"], "mean_step_ms": step_ms,
                    "optimizer_updates": updates,
                    "item": args.item, "window": env.vision.window if args.telemetry else None,
                    "start_floor": info["start_floor"], "device": str(device), "seed": args.seed,
                })
                stream.flush()
                print(f"{episode:4} {outcome:>12} progress={progress} reward={total:.2f} "
                      f"steps={len(transitions)} loss={loss} ms/step={step_ms:.1f}", flush=True)
                if episode in args.save_at:
                    save_checkpoint(CHECKPOINTS / f"{run}_ep{episode:04d}.pt", args, agent, completed, best)
                env.input.check()
                if args.item and not usable:
                    break
            if args.item and outcome in ("failed", "clear") and env.input.foreground():
                from workshop_select import return_to_list
                if not return_to_list(env, outcome):
                    print("List not confirmed. Stopped.", flush=True)
    except (EmergencyStop, KeyboardInterrupt):
        print("Stopped by operator.", flush=True)
    finally:
        try:
            env.close()
        finally:
            if owns_run:
                path = CHECKPOINTS / f"{run}_last.pt"
                save_checkpoint(path, args, agent, completed, best)
                print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("ddqn", "ppo"), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--stage_tag", default="stage1_pretrain")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--start_delay", type=float, default=0)
    parser.add_argument("--item", type=int, help="Start on an indexed workshop chart using the fixed observation protocol.")
    parser.add_argument("--window", choices=("Lenient", "Normal", "Strict"))
    parser.add_argument("--reenter", choices=("official", "custom"), help="Wait for the same portal after a clear (above or left).")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--telemetry", action="store_true", help="Read the local UMM observer instead of pixels.")
    inputs.add_argument("--vision_checkpoint", type=Path, help="Supervised keypoint weights for screen observations.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save_at", type=int, nargs="*", default=[20, 80])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.item is not None:
        if args.item <= 0 or args.vision_checkpoint or args.reenter == "official":
            parser.error("--item requires a positive workshop ID and telemetry")
        args.telemetry, args.reenter = True, "custom"
        args.window = args.window or "Normal"
    elif args.window:
        parser.error("--window requires --item")
    if args.reenter and not args.telemetry:
        parser.error("--reenter requires --telemetry.")
    if args.episodes < 1 or not 0 <= args.start_delay <= 60 or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.stage_tag):
        parser.error("Use positive episodes and a stage tag containing only letters, digits, '_' and '-'.")
    train(args)


if __name__ == "__main__":
    main()
