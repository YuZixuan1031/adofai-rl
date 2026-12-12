"""项目路径、桌面控制参数和两种算法的超参数。"""

from dataclasses import dataclass, replace
from pathlib import Path
import ctypes
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
ROI_PATH = ROOT / "roi_config.json"
CHECKPOINTS = ROOT / "checkpoints"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
RECORDINGS = RESULTS / "recordings"
def workshop_path():
    if os.getenv("ADOFAI_WORKSHOP"):
        return Path(os.environ["ADOFAI_WORKSHOP"]).expanduser()
    roots = [Path(os.getenv("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Steam"]
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                roots.insert(0, Path(winreg.QueryValueEx(key, "SteamPath")[0]))
        except OSError:
            pass
        import re
        for root in roots[:]:
            try:
                config = (root / "steamapps/libraryfolders.vdf").read_text(encoding="utf-8")
            except OSError:
                continue
            roots.extend(Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', config))
        # 注册表不可用时仅检查本机固定盘上常见的 Steam 库目录。
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            if ctypes.windll.kernel32.GetDriveTypeW(f"{letter}:/") == 3:
                roots.extend(Path(f"{letter}:/{name}") for name in ("Steam", "SteamLibrary"))
    locations = [p / "steamapps/workshop/content/977950" for p in roots]
    return next((p for p in locations if p.is_dir() and any(p.glob("*/main.adofai"))), locations[0])


WORKSHOP = workshop_path()
LOOKAHEAD = 5
OBS_SIZE = 11 + (LOOKAHEAD - 2) + 1
OBS_VERSION = 2
ACTION_COUNT = 2


@dataclass(frozen=True)
class GameConfig:
    window_title: str = "A Dance of Fire and Ice"
    action_key: str = "space"
    start_key: str = "space"
    retry_key: str = "return"
    clear_restart_key: str = "r"
    result_confirm_delay: float = 4.0
    interrupt_restart_key: str = "r"
    emergency_key: str = "F12"
    cooldown_ms: float = 24
    pulse_ms: float = 4
    tick_hz: float = 60
    max_episode_seconds: float = 600
    reset_timeout_seconds: float = 60
    vision_timeout_seconds: float = 2
    template_threshold: float = 0.88
    terminal_frames: int = 3
    progress_direction: str = "ltr"
    hit_reward: float = 1.0
    perfect_bonus: float = 0.35
    clear_reward: float = 20.0
    fail_reward: float = -5.0
    progress_reward: float = 0.03
    press_cost: float = 0.015
    perfect_angle_radians: float = 0.30


@dataclass(frozen=True)
class DDQNConfig:
    lr: float = 3e-4
    gamma: float = 0.995
    batch_size: int = 64
    capacity: int = 80_000
    warmup: int = 192
    target_interval: int = 250
    epsilon_start: float = 0.35
    epsilon_end: float = 0.03
    epsilon_decay_steps: int = 25_000
    update_every: int = 4
    max_updates_per_episode: int = 128


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    epochs: int = 4
    batch_size: int = 128
    rollout_steps: int = 512


def select_device(requested="auto"):
    import torch

    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        try:
            # 实际运行 CUDA kernel，检查驱动和当前 wheel 的 GPU 架构兼容性。
            value = torch.ones(1, device="cuda")
            (value + 1).item()
            return torch.device("cuda")
        except RuntimeError as exc:
            if requested == "cuda":
                raise RuntimeError("CUDA kernel failed; check the PyTorch CUDA wheel.") from exc
            print(f"CUDA kernel failed; using CPU. {exc}", file=sys.stderr)
    elif requested == "cuda":
        raise RuntimeError("CUDA unavailable. Install a CUDA-enabled PyTorch wheel.")
    return torch.device("cpu")


def enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except AttributeError:
        ctypes.windll.user32.SetProcessDPIAware()


def load_profile(name):
    if not ROI_PATH.exists():
        raise FileNotFoundError("Run calibrate_roi.py first (roi_config.json is missing).")
    profiles = json.loads(ROI_PATH.read_text(encoding="utf-8"))["profiles"]
    if name not in profiles:
        raise ValueError(f"Unknown ROI profile {name!r}. Available: {', '.join(profiles)}")
    return profiles[name]


def game_config(profile):
    return replace(GameConfig(), **profile.get("game", {}))
