"""默认只列出录制文件。--select 只处理本次明确选中并确认的录像。"""

import argparse
import ctypes
import json
from pathlib import Path
import re
import sys

from config import RESULTS


def inventory():
    files = sorted(RESULTS.glob("*.mp4"), key=lambda f: f.stat().st_mtime_ns, reverse=True)
    videos = [p for p in files if re.fullmatch(r".+_(?:raw|review)_\d{8}_\d{6}\.mp4", p.name)
              and p.is_file() and not p.is_symlink() and p.resolve().parent == RESULTS.resolve()]
    protected = {}
    for group in ("annotations", "suggestions"):
        for label in (RESULTS / group).glob("*.json"):
            data = json.loads(label.read_text(encoding="utf-8"))
            protected[Path(data["video"]).name.casefold()] = group
    for kind in ("raw", "review"):
        latest = next((p for p in videos if f"_{kind}_" in p.name), None)
        if latest:
            protected.setdefault(latest.name.casefold(), "latest")
    rows = []
    for p in videos:
        stat = p.stat()
        rows.append((p, stat.st_size, stat.st_mtime_ns, protected.get(p.name.casefold())))
    return rows


def recycle(paths):
    # 交给 Windows 外壳处理。保留系统在无法撤销时的警告，不使用永久删除后备。
    if sys.platform != "win32":
        raise RuntimeError("Recycle Bin requires Windows.")

    class Operation(ctypes.Structure):
        _fields_ = [("hwnd", ctypes.c_void_p), ("action", ctypes.c_uint),
                    ("source", ctypes.c_wchar_p), ("target", ctypes.c_wchar_p),
                    ("flags", ctypes.c_ushort), ("aborted", ctypes.c_int),
                    ("mapping", ctypes.c_void_p), ("title", ctypes.c_wchar_p)]

    source = "\0".join(map(str, paths)) + "\0\0"
    operation = Operation(None, 3, source, None, 0x0040 | 0x4000)
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if result or operation.aborted:
        print("Cancelled or incomplete. Run the listing again to check remaining files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true", help="Pick videos to send to the Windows Recycle Bin.")
    args = parser.parse_args()
    rows = inventory()
    eligible = {}
    for i, row in enumerate(rows, 1):
        path, size, _, reason = row
        print(f"{i:3} {size/2**20:7.1f} MiB  {reason or 'available':12}  {path.name}")
        if not reason:
            eligible[str(i)] = row
    if not args.select or not eligible:
        print("Listing only. Use --select to choose available files.")
        return
    selection = input("已确认无用的 available 编号（空格分隔，直接回车取消）> ").split()
    if not selection or not set(selection) <= eligible.keys():
        print("未选择或包含受保护文件，已取消。")
        return
    chosen = [eligible[i] for i in dict.fromkeys(selection)]
    for path, *_ in chosen:
        print(path)
    total = sum(row[1] for row in chosen)
    if input(f"将 {len(chosen)} 个文件（{total/2**20:.1f} MiB）移入回收站，输入 YES 确认 > ") != "YES":
        return
    if not set(chosen) <= set(inventory()):
        raise RuntimeError("录像或引用状态发生变化，取消操作。")
    recycle([row[0] for row in chosen])


if __name__ == "__main__":
    main()
