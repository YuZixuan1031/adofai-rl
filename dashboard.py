"""Windows 工坊控制台。界面只调度项目脚本，不直接发送键盘输入。"""
import csv
from datetime import datetime
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk
from uuid import uuid4

from config import ROOT, RESULTS, enable_dpi_awareness
from workshop_select import catalog, resolve

INK, TEAL, LIGHT, BORDER = "#132D41", "#007C73", "#F1F5F8", "#DBE4EB"
MUTED, ORANGE = "#50677D", "#C85F32"
WINDOWS = {"标准": "Normal", "宽松": "Lenient", "严格": "Strict"}
FONT = "Microsoft YaHei UI"


def history():
    path = RESULTS / "workshop_results.csv"
    data = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("outcome") not in ("failed", "clear") or not row.get("max_progress_pct"):
                    continue
                data.setdefault(int(row["id"]), []).append(row)
    return data


def button(parent, name, command, primary=False):
    return tk.Button(parent, text=name, command=command, font=(FONT, 10, "bold"),
                     fg="white" if primary else INK, bg=TEAL if primary else LIGHT,
                     activebackground="#D0EBE6", activeforeground=INK, cursor="hand2",
                     relief="flat", borderwidth=0, padx=13, pady=6)


def label(parent, text, size=10, color=INK, bold=False, **kwargs):
    return tk.Label(parent, text=text, fg=color, bg=parent["bg"], anchor="w",
                    font=(FONT, size, "bold" if bold else "normal"), **kwargs)


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("ADOFAI RL    /    工坊训练台")
        self.unit = root.winfo_fpixels("1i") / 96
        w = min(int(1130*self.unit), root.winfo_screenwidth()-60)
        h = min(int(764*self.unit), root.winfo_screenheight()-95)
        root.geometry(f"{w}x{h}")
        root.minsize(min(w, int(920*self.unit)), min(h, int(640*self.unit)))
        root.configure(bg=LIGHT)
        self.process = self.flag = None
        self.messages = queue.SimpleQueue()
        self.rows, self.names = {}, {}
        self.closing = False
        header = tk.Frame(root, bg=INK, padx=20, pady=12)
        header.pack(fill="x")
        label(header, "ADOFAI  /  RL", 15, "#74E1CD", True).pack(side="left")
        label(header, "     工坊训练台", 14, "white", True).pack(side="left")
        self.state = label(header, "就绪", 10, "white", True)
        self.state.pack(side="right")
        self.status = label(root, "先打开游戏的工坊列表，再启动队列。保持游戏在前台，按 F12 急停。", 10, MUTED)
        self.status.pack(fill="x", padx=20, pady=9)
        main = tk.Frame(root, bg=LIGHT)
        main.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        left = tk.Frame(main, bg="white", padx=14, pady=10)
        left.grid(row=0, column=0, sticky="nsew")
        top = tk.Frame(left, bg="white")
        top.pack(fill="x")
        self.title = label(top, "本机曲库", 12, INK, True)
        self.title.pack(side="left")
        button(top, "刷新", self.refresh).pack(side="right")
        label(top, "按 Ctrl 多选已索引谱面    ", 9, MUTED).pack(side="right")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", font=(FONT, 10), rowheight=round(31*self.unit),
                        background="white", foreground=INK, fieldbackground="white", borderwidth=0)
        style.map("Treeview", background=[("selected", "#CDF1E9")], foreground=[("selected", "#03453F")])
        style.configure("Treeview.Heading", font=(FONT, 9, "bold"), relief="flat",
                        background=LIGHT, foreground=MUTED)
        holder = tk.Frame(left, bg="white")
        holder.pack(fill="both", expand=True, pady=(9, 5))
        columns = ("difficulty", "song", "author", "played", "best", "index")
        self.table = ttk.Treeview(holder, show="headings", columns=columns, height=6, selectmode="extended")
        for column, title, width in zip(columns, ("难度", "谱面", "制谱者", "实测局", "起点最佳", "卡片"),
                                        (53, 180, 118, 65, 82, 68)):
            self.table.heading(column, text=title)
            self.table.column(column, anchor="w" if column in ("song", "author") else "center",
                              width=round(width*self.unit), stretch=column in ("song", "author"))
        bar = ttk.Scrollbar(holder, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        self.table.tag_configure("new", foreground="#778899")
        self.table.bind("<<TreeviewSelect>>", self.draw)
        self.caption = label(left, "", 10, INK, True)
        self.caption.pack(fill="x", pady=(4, 0))
        self.plot = tk.Canvas(left, bg="white", height=round(122*self.unit), highlightthickness=0)
        self.plot.pack(fill="x")
        self.plot.bind("<Configure>", self.draw)
        label(left, "最近 24 局     绿色为起点挑战     橙色为存档续关     含历史策略与不同判定", 9, MUTED).pack(fill="x")

        side = tk.Frame(main, bg="white", padx=14, pady=10)
        side.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        label(side, "练习设置", 12, INK, True).pack(fill="x", pady=(0, 6))
        self.values = {}
        for name, options, default in [
                ("运行方式", ("分谱练习", "固定策略", "实机微调"), "分谱练习"),
                ("基础策略", ("DDQN", "PPO", "DDQN 高速", "PPO 高速"), "DDQN"), ("判定窗口", tuple(WINDOWS), "标准"),
                ("每谱最多", ("1", "2", "3", "5", "10", "20"), "2"), ("循环轮数", ("1", "2", "3", "持续"), "1"),
                ("发现新谱", ("0", "1", "2", "3", "5"), "0"), ("新谱难度上限", ("3", "4", "5", "6"), "5")]:
            line = tk.Frame(side, bg="white")
            line.pack(fill="x", pady=4)
            label(line, name).pack(side="left")
            control = ttk.Combobox(line, width=11, values=options, state="readonly", font=(FONT, 10))
            control.set(default)
            control.pack(side="right", padx=(12, 0))
            self.values[name] = control
        self.adapt, self.video = tk.BooleanVar(value=True), tk.BooleanVar()
        for text, var in [("按近期表现分配练习次数", self.adapt), ("录制调试视频（限一轮）", self.video)]:
            tk.Checkbutton(side, text=text, font=(FONT, 10), variable=var, bg="white", activebackground="white",
                           anchor="w", fg=INK).pack(fill="x", pady=2)
        self.start = button(side, "启动练习    8 秒后选关", self.run, True)
        self.start.pack(fill="x", pady=(8, 5))
        self.stop = button(side, "安全停止    F12", self.cancel)
        self.stop.configure(state="disabled")
        self.stop.pack(fill="x")
        label(side, "实验资料", 11, INK, True).pack(fill="x", pady=(12, 5))
        button(side, "生成工坊成绩与判定图", lambda: self.launch(["workshop_report.py"], False)).pack(fill="x")
        button(side, "生成双算法仿真对比", lambda: self.launch(["pretrain_timing.py", "--compare"], False)).pack(fill="x", pady=4)
        button(side, "打开结果目录", self.open_results).pack(fill="x")
        self.log = tk.Text(root, bg=INK, fg="#DAF2FA", insertbackground="white", font=("Consolas", 10),
                           height=5, padx=12, pady=8, relief="flat", state="disabled", wrap="word")
        self.log.pack(fill="x", padx=18, pady=(0, 12))
        self.write("使用只读模组观测游戏，练习只更新分谱时机记忆。界面不会主动抢占游戏焦点。")
        self.refresh()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(200, self.poll)

    def refresh(self):
        chosen = self.table.selection()
        self.rows = history()
        self.registered = resolve()
        library = catalog()
        self.table.delete(*self.table.get_children())
        for item, (meta, length) in sorted(library.items(), key=lambda p: (
                p[0] not in self.registered, int(p[1][0][3] or 99), p[1][0][0], p[0])):
            title, author, _, difficulty = meta
            rows = self.rows.get(item, [])
            if rows:
                title, author = rows[-1]["song"], rows[-1]["author"]
            self.names[item] = (title, author, length)
            best = [float(v["max_progress_pct"]) for v in rows if v["start_floor"] == "0"]
            indexed = item in self.registered
            self.table.insert("", "end", iid=str(item), values=(
                f"D{difficulty}", title, author, len(rows), f"{max(best):.2f}%" if best else "—",
                "可练习" if indexed else "待索引"), tags=() if indexed else ("new",))
        self.title.configure(text=f"本机曲库   {len(library)} 张   /   已索引 {len(self.registered)}")
        chosen = [s for s in chosen if self.table.exists(s)]
        if chosen:
            self.table.selection_set(chosen)
        elif self.registered:
            self.table.selection_set(self.table.get_children()[0])
        elif not library:
            self.status.configure(text="没有找到工坊曲库。请检查 ADOFAI_WORKSHOP 环境变量。")
        else:
            self.values["发现新谱"].set("1")
        self.draw()

    def draw(self, event=None):
        self.plot.delete("all")
        selected = self.table.selection()
        if not selected:
            self.caption.configure(text="未选择谱面。可设置「发现新谱」自动试跑。")
            return
        item = int(selected[0])
        name, author, length = self.names[item]
        self.caption.configure(text=f"已选 {len(selected)} 张    {name[:24]}    ID {item}    {length} 格")
        data = self.rows.get(item, [])[-24:]
        w, h = self.plot.winfo_width(), self.plot.winfo_height()
        left, top, bottom = 42*self.unit, 15*self.unit, h-12*self.unit
        for v in (100, 50, 0):
            y = bottom-(bottom-top)*v/100
            self.plot.create_text(left-6, y, text=f"{v}%", fill=MUTED, anchor="e", font=(FONT, 8))
            self.plot.create_line(left, y, w, y, fill=BORDER)
        if not data:
            self.plot.create_text(w/2, h/2, text="尚无有效局记录", fill=MUTED, font=(FONT, 10))
            return
        dx = (w-left)/max(6, len(data))
        for i, row in enumerate(data):
            x = left + dx*i
            y = bottom-(bottom-top)*float(row["max_progress_pct"])/100
            self.plot.create_rectangle(x+.16*dx, y, x+.84*dx, bottom, width=0,
                                       fill=TEAL if row["start_floor"] == "0" else ORANGE)

    def run(self):
        conf = {k: v.get() for k, v in self.values.items()}
        selected = self.table.selection()
        if not selected and conf["发现新谱"] == "0":
            return self.write("请选择已索引的谱面，或把「发现新谱」设为 1 以上。")
        if any(int(i) not in self.registered for i in selected):
            return self.write("待索引谱面需先自动发现。请取消选中灰色行，设置新谱数量与难度上限。")
        if self.video.get() and conf["循环轮数"] != "1":
            return self.write("录像仅限一轮，请先调整循环轮数。")
        algo = conf["基础策略"].split()[0].lower()
        dense = "高速" in conf["基础策略"]
        if conf["运行方式"] == "实机微调":
            if len(selected) != 1 or conf["发现新谱"] != "0" or conf["循环轮数"] != "1" or self.video.get():
                return self.write("实机微调会更新网络。请只选一张已索引谱，设为一轮，关闭录像和发现新谱。")
            course = "dense" if dense else ("zigzag" if algo == "ddqn" else "timing")
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return self.launch(["train.py", "--algo", algo, "--item", selected[0],
                "--window", WINDOWS[conf["判定窗口"]], "--episodes", conf["每谱最多"],
                "--resume", f"checkpoints/{algo}_sim_{course}_best.pt", "--stage_tag", f"gui_{selected[0]}_{stamp}",
                "--start_delay", "8"], True)
        args = ["workshop_queue.py", "--algo", algo, "--window", WINDOWS[conf["判定窗口"]],
                "--attempts", conf["每谱最多"], "--rounds", "0" if conf["循环轮数"] == "持续" else conf["循环轮数"],
                "--discover", conf["发现新谱"], "--max_difficulty", conf["新谱难度上限"], "--start_delay", "8"]
        if selected:
            args.extend(["--items", *selected])
        if dense:
            args.append("--dense")
        if conf["运行方式"] == "固定策略":
            args.append("--fixed")
        elif self.adapt.get():
            args.append("--adaptive")
        if self.video.get():
            args.append("--record_debug")
        self.launch(args, True)

    def launch(self, args, live):
        if self.process is not None:
            return self.write("已有任务正在运行。")
        if args[0] == "workshop_report.py" and not self.rows:
            return self.write("还没有可用的工坊记录。")
        RESULTS.mkdir(exist_ok=True)
        self.flag = RESULTS / f"{uuid4().hex}.stop"
        env = dict(os.environ, PYTHONIOENCODING="utf-8", ADOFAI_STOP_FILE=str(self.flag))
        try:
            self.process = subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            return self.write(str(exc))
        self.state.configure(text="练习中" if live else "正在出图")
        self.start.configure(state="disabled")
        self.stop.configure(state="normal" if live else "disabled")
        self.write(" ".join(args))
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()

    def read_output(self, process):
        for line in process.stdout:
            self.messages.put(line.rstrip())
        self.messages.put(process.wait())

    def write(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line+"\n")
        if int(self.log.index("end-1c").split(".")[0]) > 250:
            self.log.delete("1.0", "51.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def poll(self):
        while not self.messages.empty():
            message = self.messages.get_nowait()
            if isinstance(message, str):
                self.write(message)
                if message.startswith("Queue status"):
                    self.refresh()
                continue
            self.process = None
            self.flag.unlink(missing_ok=True)
            self.start.configure(state="normal")
            self.stop.configure(state="disabled")
            self.state.configure(text="已结束" if message == 0 else "运行中断，请查看下方日志")
            self.refresh()
            if self.closing:
                return self.root.destroy()
        self.root.after(200, self.poll)

    def cancel(self):
        if self.process and self.stop["state"] == "normal":
            self.flag.touch()
            self.state.configure(text="正在安全停止")

    def close(self):
        if self.process:
            self.closing = True
            self.cancel()
        else:
            self.root.destroy()

    @staticmethod
    def open_results():
        RESULTS.mkdir(exist_ok=True)
        os.startfile(RESULTS)


if __name__ == "__main__":
    enable_dpi_awareness()
    window = tk.Tk()
    Dashboard(window)
    window.mainloop()
