"""只读已有工坊记录，按谱面重建课程展示图。"""

from collections import Counter
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

from config import RESULTS
from workshop_practice import EARLY, LATE, GOOD


def summarize(row, root, hits):
    prefix = row["run"]
    if not re.fullmatch(r"[\w-]+", prefix):
        raise ValueError("Invalid run name")
    ep = f"ep{row['episode']:03}"
    path = root / f"{prefix}_{ep}_trace.csv"
    report = root / f"{prefix}_evaluation.txt"
    if report.exists():
        device = re.search(r"设备\s+(\w+)", report.read_text(encoding="utf-8"))
        if device:
            row["device"] = device[1]
    if not path.exists():
        return
    d = pd.read_csv(path)
    if d.empty:
        return
    row["end_floor"] = d.next_floor.iloc[-1]
    row["unsent"] = int(((d.action == 1) & (d.sent == 0)).sum())
    row["unknown_tail_frames"] = int(d.status.eq("unknown").iloc[::-1].cumprod().sum())
    if "policy_ms" in d:
        row["policy_p99_ms"] = round(d.policy_ms.quantile(.99), 3)
    if "judgments" not in d:
        return
    row["window"] = d.window.dropna().iloc[0] if d.window.notna().any() else None
    counts = Counter()
    for event in d[d.judgments.notna()].itertuples():
        for label in event.judgments.split("|"):
            counts[label] += 1
            hits.append(dict(attempt=row["attempt"], run=prefix, episode=row["episode"],
                             time_ms=event.time_ms, observed_floor=event.floor,
                             matched_floor=event.matched_floor, judgment=label, window=row["window"]))
    if not counts:
        return
    for name, group in [("early", EARLY), ("perfect_band", GOOD), ("late", LATE)]:
        row[name] = sum(counts[k] for k in group)
    row["other"] = sum(counts.values()) - sum(row[k] for k in ("early", "perfect_band", "late"))
    row["too_early"], row["too_late"] = counts["TooEarly"], counts["TooLate"]


def generate(item, root=RESULTS):
    table = pd.read_csv(root / "workshop_results.csv")
    rows = table[table.id == item].to_dict("records")
    if not rows:
        return
    out = root / "workshop" / str(item)
    out.mkdir(parents=True, exist_ok=True)
    hits = []
    for n, row in enumerate(rows, 1):
        row["attempt"] = n
        summarize(row, root, hits)
    df = pd.DataFrame(rows)
    df.to_csv(out / "attempts.csv", index=False, encoding="utf-8-sig")
    if hits:
        pd.DataFrame(hits).to_csv(out / "judgments.csv", index=False, encoding="utf-8-sig")
    title = f"{df.song.iloc[0][:36]}   /   {df.author.iloc[0][:24]}   ·   D{df.difficulty.iloc[0]}"
    with plt.rc_context({"font.family": ["Microsoft YaHei", "Malgun Gothic", "DejaVu Sans"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#cbd5e1",
                         "axes.titleweight": "bold", "text.color": "#15324e"}):
        def save(fig, name):
            fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        valid = df[df.outcome.isin(["failed", "clear"])]
        if valid.empty:
            return
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.6, 1]})
        fig.suptitle(title, fontsize=16, weight="bold")
        for mask, label, color in [(valid.start_floor > 0, "续关", "#886dad"),
                                   (valid.test_kind != "practice", "固定策略", "#246698"),
                                   (valid.test_kind == "practice", "局部练习", "#008774")]:
            part = valid[mask if label == "续关" else mask & (valid.start_floor == 0)]
            if part.empty:
                continue
            bars = ax.bar(part.attempt, part.max_progress_pct, width=.64, color=color, label=label)
            if len(valid) <= 14:
                ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
        ax.set(ylim=(0, 112), xlabel="尝试序号", ylabel="最高进度（%）")
        ax.set_title("每局进度", loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=14))
        ax.legend(loc="upper left", frameon=False, ncol=3)
        failed = valid[valid.outcome == "failed"].dropna(subset=["end_floor"]) if "end_floor" in valid else pd.DataFrame()
        bx.set_title("失败集中位置 · 最多 8 处", loc="left")
        if not failed.empty:
            floors = failed.end_floor.astype(int).value_counts().head(8)
            missing = failed[failed.unknown_tail_frames >= 4].end_floor.value_counts().reindex(floors.index, fill_value=0)
            y = [f"格 {f}" for f in floors.index]
            bx.barh(y, floors - missing, color="#547590", label="其他失败")
            bx.barh(y, missing, left=floors - missing, color="#db7544", label="末尾连续 ≥4 帧未知")
            bx.invert_yaxis()
            bx.xaxis.set_major_locator(MaxNLocator(integer=True))
            bx.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False, fontsize=8, ncol=2)
            bx.set_xlabel("失败次数")
        else:
            bx.text(.5, .5, "没有可定位的失败记录", ha="center")
        for axis, direction in [(ax, "y"), (bx, "x")]:
            axis.set_axisbelow(True)
            axis.grid(axis=direction, color="#e5ebf0")
        save(fig, "progress")
        if hits:
            judged = df.dropna(subset=["early"])
            fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
            fig.suptitle(title + "  /  逐拍判定", fontsize=15, weight="bold")
            bottom = 0
            for key, label, color in [("early", "偏早", "#db7544"), ("perfect_band", "完美区间", "#008774"),
                                      ("late", "偏晚", "#246698"), ("other", "其他", "#a4afba")]:
                ax.bar(judged.attempt, judged[key], bottom=bottom, color=color, label=label)
                bottom = bottom + judged[key]
            ax.set_ylabel("观测到的判定次数")
            ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
            events = pd.DataFrame(hits).dropna(subset=["matched_floor"])
            for group, color, label in [(EARLY, "#db7544", "偏早"), (LATE, "#246698", "偏晚"),
                                        (GOOD, "#008774", "完美区间")]:
                sub = events[events.judgment.isin(group)]
                bx.scatter(sub.attempt, sub.matched_floor, s=6 if group == GOOD else 24,
                           alpha=.28 if group == GOOD else .95, color=color, label=label)
            bx.set(xlabel="尝试序号（仅含有判定数据的局）", ylabel="匹配到的按键格号")
            bx.set_title("练习模式 · 每格判定变化（只显示可匹配的按键）", loc="left")
            for axis in (ax, bx):
                axis.xaxis.set_major_locator(MaxNLocator(integer=True))
                axis.set_xlim(judged.attempt.min() - .6, judged.attempt.max() + .6)
            save(fig, "judgments")
    print(out)


def overview(root=RESULTS):
    """按判定窗口和权重分层。存档续关单独统计，不把最高进度当作通过率。"""
    folder = root / "workshop"
    tables = [pd.read_csv(f) for f in folder.glob("*/attempts.csv")]
    if not tables:
        return
    all_rows = pd.concat(tables, ignore_index=True)
    if "window" not in all_rows:
        all_rows["window"] = "untracked"
    all_rows["window"] = all_rows.window.fillna("untracked")
    all_rows = all_rows[all_rows.outcome.isin(["failed", "clear"])].copy()
    all_rows["start"] = all_rows.start_floor.map(lambda f: "full" if f == 0 else "checkpoint")
    all_rows["success"] = all_rows.outcome.eq("clear").astype(int)
    keys = ["id", "song", "author", "difficulty", "algo", "checkpoint", "test_kind", "window", "start"]
    table = all_rows.groupby(keys, dropna=False).agg(
        attempts=("success", "size"), clears=("success", "sum"), clear_rate=("success", "mean"),
        mean_progress_pct=("max_progress_pct", "mean"), best_progress_pct=("max_progress_pct", "max"))
    table.round(5).to_csv(folder/"summary.csv", encoding="utf-8-sig")
    full = all_rows[(all_rows.start == "full") & (all_rows.test_kind == "practice")
                    & (all_rows.window == "Normal")]
    if full.empty:
        return
    full = full.sort_values(["difficulty", "song", "id"])
    chart = full.groupby(["id", "song", "author", "difficulty"], sort=False).agg(
        attempts=("success", "size"), clears=("success", "sum"),
        best=("max_progress_pct", "max"), mean=("max_progress_pct", "mean")).reset_index()
    chart.to_csv(folder/"standard_practice.csv", index=False, encoding="utf-8-sig")
    with plt.rc_context({"font.family": ["Microsoft YaHei", "Malgun Gothic", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#CEDBE3"}):
        fig, ax = plt.subplots(figsize=(11, max(4, len(chart)*.49 + 1.7)), layout="constrained")
        ax.barh(chart.index, chart.best, height=.55, color="#B6DFDA", label="最高进度")
        ax.scatter(chart["mean"], chart.index, s=42, color="#174467", label="平均进度", zorder=3)
        for row in chart.itertuples():
            ax.text(102, row.Index, f"{row.clears}/{row.attempts}", va="center", color="#174467")
        ax.set_yticks(chart.index, [f"D{r.difficulty}   {str(r.song)[:28]}   /   {str(r.author)[:19]}"
                                     for r in chart.itertuples()])
        ax.invert_yaxis()
        ax.set(xlim=(0, 114), xlabel="从起点出发的最高进度与平均进度（%）", xticks=range(0, 101, 20))
        ax.set_title("工坊练习    标准判定    从起点通关次数 / 尝试次数", loc="left", fontsize=15, pad=15)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.22)
        ax.legend(loc="lower center", bbox_to_anchor=(.52, -.24), ncol=2, frameon=False)
        fig.savefig(folder/"standard_practice.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    for item in pd.read_csv(RESULTS / "workshop_results.csv").id.unique():
        generate(item)
    overview()
