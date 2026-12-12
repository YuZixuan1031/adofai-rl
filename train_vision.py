"""用人工视频标注训练球心与轨道格的关键点热图，并按录像独立验证。"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from annotate_video import LANDMARKS
from config import CHECKPOINTS, RESULTS, game_config, load_profile, select_device
from vision_perception import OrbitTracker


WIDTH, HEIGHT = 416, 272
MOTION_SECONDS = 0.065
KEYS = tuple(name for name, _, _ in LANDMARKS)


def read_annotations(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1 or not data.get("frames") or "proposals" in data:
        raise ValueError(f"{path}: unsupported or empty annotation file.")
    video = Path(data["video"]).resolve(strict=True)
    if video.stat().st_size != data["video_size_bytes"]:
        raise ValueError(f"{path}: the video changed after annotation.")
    return data, video


def video_samples(data, video, tracker=None):
    labels = {int(index): points for index, points in data["frames"].items()}
    delay = max(1, round(data["fps"] * MOTION_SECONDS))
    required = set(labels) | {max(0, frame - delay) for frame in labels}
    earlier = {}
    inputs, points, baseline = [], [], []
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(max(labels) + 1):
            if not capture.grab():
                raise ValueError(f"{video}: cannot read frame {index}.")
            if index not in required and tracker is None:
                continue
            ok, frame = capture.retrieve()
            if not ok or frame.shape[:2] != (data["height"], data["width"]):
                raise ValueError(f"{video}: invalid video frame {index}.")
            if index in required:
                resized = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                earlier[index] = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            if tracker is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                geometry = tracker.update(frame, gray, index / data["fps"], may_advance=True)
            if index not in labels:
                continue
            motion = cv2.absdiff(earlier[index], earlier[max(0, index - delay)])
            inputs.append(np.dstack((resized, motion)))
            row = labels[index]
            points.append(np.array([row[key] if row.get(key) is not None else (np.nan, np.nan)
                                    for key in KEYS], dtype=np.float32))
            if tracker is not None:
                coords = [] if geometry is None else [geometry.center, geometry.mover, *geometry.targets]
                baseline.append(np.array(coords + [(np.nan, np.nan)] * (len(KEYS) - len(coords))))
            # 只保留下一次运动差分需要的历史。
            for old in list(earlier):
                if old <= index - delay:
                    del earlier[old]
    finally:
        capture.release()
    return np.stack(inputs), np.stack(points), np.asarray(baseline)


class VisionSamples(Dataset):
    def __init__(self, images, points, data, augment=False, seed=42):
        self.images = images
        self.points = points * np.array([WIDTH / data["width"], HEIGHT / data["height"]], dtype=np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, points = self.images[index], self.points[index]
        if self.augment:
            # 平移与旋转改变出现在画面里的位置，色相扰动降低对固定球色的依赖。
            matrix = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2),
                                             self.rng.uniform(-22, 22), self.rng.uniform(0.82, 1.18))
            matrix[:, 2] += [self.rng.uniform(-0.23, 0.23) * WIDTH, self.rng.uniform(-0.20, 0.20) * HEIGHT]
            image = cv2.warpAffine(image, matrix, (WIDTH, HEIGHT), borderValue=(18, 12, 15, 0))
            points = (points @ matrix[:, :2].T + matrix[:, 2]).astype(np.float32)
            if self.rng.random() < 0.30:
                image = cv2.flip(image, 1)
                points[:, 0] = WIDTH - 1 - points[:, 0]
            hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2HSV)
            hue = int(self.rng.integers(-90, 91)) if self.rng.random() < 0.75 else 0
            hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + hue) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * self.rng.uniform(0.45, 1.15), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * self.rng.uniform(0.80, 1.18), 0, 255)
            image[:, :, :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return np.ascontiguousarray(image.transpose(2, 0, 1)), points


def convolution(in_channels, out_channels, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
    )


class VisionKeypoints(nn.Module):
    def __init__(self, outputs=len(KEYS)):
        super().__init__()
        self.high = nn.Sequential(convolution(4, 24, stride=2), convolution(24, 24))
        self.middle = nn.Sequential(convolution(24, 40, stride=2), convolution(40, 40))
        self.low = nn.Sequential(convolution(40, 64, stride=2), convolution(64, 64))
        self.context = nn.Sequential(convolution(64, 96, stride=2),
                                     convolution(96, 96, dilation=2), convolution(96, 96, dilation=3))
        if outputs > 4:
            # 扩大感受野，让远端热图也能看到双球附近的轨道。
            self.context.append(convolution(96, 96, dilation=4))
        self.decode_low = convolution(160, 64)
        self.decode_middle = convolution(104, 40)
        self.decode_high = convolution(64, 32)
        self.heatmaps = nn.Conv2d(32, outputs, 1)

    def forward(self, image):
        high = self.high(image)
        middle = self.middle(high)
        low = self.low(middle)
        context = self.context(low)
        low_decoded = self.decode_low(torch.cat((F.interpolate(context, scale_factor=2, mode="nearest"), low), dim=1))
        middle_decoded = self.decode_middle(torch.cat((F.interpolate(low_decoded, scale_factor=2, mode="nearest"), middle), dim=1))
        decoded = self.decode_high(torch.cat((F.interpolate(middle_decoded, scale_factor=2, mode="nearest"), high), dim=1))
        return self.heatmaps(decoded)


def heatmap_loss(logits, points):
    # 每个可见关键点对应一个高斯分布。不可见和增强后移出画面的点不参与计算。
    visible = (points[..., 0] >= 0) & (points[..., 0] < WIDTH) & (points[..., 1] >= 0) & (points[..., 1] < HEIGHT)
    px, py = ((points.nan_to_num() + 0.5) / 2 - 0.5).unbind(-1)
    h, w = logits.shape[-2:]
    x = torch.arange(w, device=logits.device)
    y = torch.arange(h, device=logits.device)
    dx = x - px[..., None]
    dy = y - py[..., None]
    probability = (-(dy[..., :, None].square() + dx[..., None, :].square()) / (2 * 1.55**2)).flatten(2).softmax(-1)
    cross_entropy = -(probability * logits.float().flatten(2).log_softmax(-1)).sum(-1)
    return (cross_entropy * visible).sum() / visible.sum().clamp_min(1)


def decode_heatmaps(heatmaps, width, height):
    points, concentration = [], []
    for heatmap in heatmaps:
        y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
        ys = np.arange(max(0, y - 1), min(heatmap.shape[0], y + 2))
        xs = np.arange(max(0, x - 1), min(heatmap.shape[1], x + 2))
        intensity = np.exp(heatmap - heatmap[y, x])
        weights = intensity[np.ix_(ys, xs)]
        col = float((weights * xs[None, :]).sum() / weights.sum())
        line = float((weights * ys[:, None]).sum() / weights.sum())
        points.append(((2 * col + 0.5) * width / WIDTH, (2 * line + 0.5) * height / HEIGHT))
        peak = intensity[max(0, y-2):y+3, max(0, x-2):x+3]
        concentration.append(float(peak.sum() / intensity.sum()))
    return np.array(points), np.array(concentration)


@torch.inference_mode()
def infer(model, loader, device, width, height):
    model.eval()
    predictions = []
    for images, _ in loader:
        for heatmaps in model(images.to(device).float() / 255).cpu().numpy():
            points, _ = decode_heatmaps(heatmaps, width, height)
            predictions.append(points)
    return np.array(predictions)


def scores(predicted, expected):
    visible = np.isfinite(expected).all(axis=-1)
    detected = np.isfinite(predicted).all(axis=-1)
    errors = np.linalg.norm(predicted - expected, axis=-1)
    gap = np.linalg.norm(expected[:, 1] - expected[:, 0], axis=-1)
    valid_pair = visible[:, :2].all(axis=1) & (gap > 0)
    planet_limit, tile_limit = 0.125 * gap, 0.20 * gap
    direct = (errors[:, :2] <= planet_limit[:, None]).all(axis=1)
    reversed_errors = np.linalg.norm(predicted[:, [1, 0]] - expected[:, :2], axis=-1)
    unordered = direct | (reversed_errors <= planet_limit[:, None]).all(axis=1)
    tile_hits = errors[:, 2:] <= tile_limit[:, None]
    return {
        "frames": len(expected),
        "both_planets_labeled": int(valid_pair.sum()),
        "no_planet_pair": int((valid_pair & ~detected[:, :2].all(axis=1)).sum()),
        "both_centers_correct": int((valid_pair & unordered).sum()),
        "both_roles_correct": int((valid_pair & direct).sum()),
        "first_tile_labeled": int((valid_pair & visible[:, 2]).sum()),
        "first_tile_correct": int((valid_pair & tile_hits[:, 0]).sum()),
        "two_tiles_labeled": int((valid_pair & visible[:, 2:4].all(axis=1)).sum()),
        "two_tiles_correct": int((valid_pair & tile_hits[:, :2].all(axis=1)).sum()),
        "five_tiles_labeled": int((valid_pair & visible[:, 2:].all(axis=1)).sum()),
        "five_tiles_correct": int((valid_pair & tile_hits.all(axis=1)).sum()),
        "median_errors_px_detected": {
            key: round(float(np.median(errors[:, i][np.isfinite(errors[:, i])])), 2)
            if np.isfinite(errors[:, i]).any() else None for i, key in enumerate(KEYS)
        },
    }


def train(args):
    train_data, train_video = read_annotations(args.train_labels)
    val_data, val_video = read_annotations(args.val_labels)
    if train_video.samefile(val_video):
        raise ValueError("Training and validation must come from different video files.")
    torch.manual_seed(args.seed)
    cv2.setNumThreads(2)
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device}; train={len(train_data['frames'])}; validation={len(val_data['frames'])}", flush=True)
    train_images, train_points, _ = video_samples(train_data, train_video)
    train_loader = DataLoader(VisionSamples(train_images, train_points, train_data, True, args.seed),
                              batch_size=8, shuffle=True)
    outputs = len(KEYS) if np.isfinite(train_points[:, 6]).all(axis=1).any() else 4
    model = VisionKeypoints(outputs).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00015)
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses_in_epoch = []
        for images, points in train_loader:
            images = images.to(device, memory_format=torch.channels_last).float() / 255
            points = points.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = heatmap_loss(model(images), points[:, :outputs])
            loss.backward()
            optimizer.step()
            losses_in_epoch.append(loss.detach())
        scheduler.step()
        losses.append(float(torch.stack(losses_in_epoch).mean()))
        if epoch in (1, args.epochs) or epoch % 10 == 0:
            print(f"Epoch {epoch:3}/{args.epochs}: heatmap loss={losses[-1]:.4f}", flush=True)

    CHECKPOINTS.mkdir(exist_ok=True)
    checkpoint = CHECKPOINTS / f"{args.tag}.pt"
    torch.save({"weights": model.state_dict(), "size": [WIDTH, HEIGHT], "landmarks": list(KEYS[:outputs]),
                "training_video": str(train_video), "epochs": args.epochs}, checkpoint)
    print(f"Checkpoint: {checkpoint}", flush=True)
    profile = load_profile(args.profile)
    tracker = OrbitTracker(profile["orbit"], game_config(profile).tick_hz)
    images, expected, baseline = video_samples(val_data, val_video, tracker)
    loader = DataLoader(VisionSamples(images, expected, val_data), batch_size=8)
    predicted = infer(model, loader, device, val_data["width"], val_data["height"])
    if outputs < len(KEYS):
        predicted = np.pad(predicted, ((0, 0), (0, len(KEYS)-outputs), (0, 0)), constant_values=np.nan)
    report = {
        "training_labels": str(args.train_labels.resolve()), "validation_labels": str(args.val_labels.resolve()),
        "training_frames": len(train_points), "validation_frames": len(expected), "seed": args.seed,
        "device": str(device), "epoch_losses": losses,
        "planet_tolerance_fraction_of_orbit": 0.125, "tile_tolerance_fraction_of_orbit": 0.20,
        "opencv": scores(baseline, expected), "supervised": scores(predicted, expected),
    }
    RESULTS.mkdir(exist_ok=True)
    result = RESULTS / f"{args.tag}_metrics.json"
    result.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("OpenCV:", report["opencv"])
    print("Supervised:", report["supervised"])
    print(f"Metrics: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_labels", type=Path, required=True)
    parser.add_argument("--val_labels", type=Path, required=True)
    parser.add_argument("--profile", default="easy")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="vision_pilot")
    args = parser.parse_args()
    if args.epochs <= 0 or not args.tag or not all(c.isalnum() or c in "_-" for c in args.tag):
        parser.error("Use positive epochs and a tag with letters, digits, underscores or hyphens.")
    train(args)


if __name__ == "__main__":
    main()
