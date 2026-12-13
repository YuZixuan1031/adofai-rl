"""工坊列表的视觉索引。截图只保留文字、难度标志的二值特征。"""
import json
import hashlib
import re
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from mss import MSS

from config import WORKSHOP

INDEX = Path(__file__).with_name("workshop_cards.npz")
EXTRA = INDEX.with_name("workshop_cards_local.npz")
REGIONS = ((70,150,750,272), (70,310,715,573), (110,655,645,706), (250,588,605,650))


def features(frame):
    # 统一到校准截图的客户区尺寸，避免桌面缩放和窗口边框影响。
    if frame.shape[:2] != (1200,1920):
        frame = cv2.resize(frame,(1920,1200))
    masks = []
    for i,(x,y,r,b) in enumerate(REGIONS):
        crop = frame[y:b,x:r]
        if i == 3:
            mask = (crop.max(2) > 145) & (np.ptp(crop,axis=2) > 52)
        else:
            mask = crop.min(2) > 155
        masks.append(cv2.resize(mask.astype('uint8'),(160,36),interpolation=cv2.INTER_AREA))
    return np.stack(masks)


def clean(s):
    return ' '.join(re.sub('<[^>]*>', '', s).split()).casefold()


def catalog():
    charts = {}
    for path in WORKSHOP.glob("*/main.adofai"):
        text = path.read_text(encoding="utf-8-sig",errors="replace")
        def field(k):
            m = re.search(r'"'+k+r'"\s*:\s*("(?:\\.|[^"\\])*"|\d+)', text)
            return json.loads(m[1],strict=False) if m else ""
        angles = re.search(r'"angleData"\s*:\s*\[([^\]]*)\]', text)
        length = len(angles[1].strip().rstrip(',').split(',')) if angles else len(field("pathData"))
        if path.parent.name.isdigit() and length:
            charts[int(path.parent.name)] = ([clean(field(k)) for k in ("song","author","levelDesc")] +
                                              [field("difficulty")], length+1)
    return charts


def card_key(meta):
    # NPZ 键是 ZIP 文件名。Windows 会把 Unicode 转义的反斜杠改成路径分隔符。
    payload = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "meta_" + hashlib.sha256(payload).hexdigest()


def resolve():
    installed = catalog()
    cards = {}
    for path in (INDEX, EXTRA):
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                if key.startswith("meta_"):
                    fingerprint = key
                else:
                    # 兼容原有截图特征以及旧的非 ASCII 作者名。
                    restored = re.sub(r"/u(?=[0-9a-f]{4})", lambda m: "\\u", key)
                    fingerprint = card_key(json.loads(restored))
                candidates = [i for i,(info,n) in installed.items() if card_key(info) == fingerprint]
                if len(candidates) == 1:
                    item = candidates[0]
                    cards[item] = (data[key],installed[item][1])
    return cards


def card_difficulty(masks):
    """按连续亮色列估算重叠宝石数。图标缺失或卡片仍在淡入时不进入。"""
    title, _, author, badge = masks
    if title.sum() < 25 or author.sum() < 60:
        return None
    columns = np.where(badge.sum(0) >= 6)[0]
    if not len(columns) or not 2 <= columns[0] <= 11:
        return None
    run = np.split(columns, np.flatnonzero(np.diff(columns)>2)+1)[0]
    width = run[-1] - run[0] + 1
    number = round((width-6)/14)
    if 1 <= number <= 10 and abs(width-(6+14*number)) < 5:
        return number
    return None


def register_card(env, masks, cards, limit):
    """开局前以唯一总格数和实测难度交叉核验，再将画面特征绑定到本地元数据。"""
    installed = catalog()
    deadline = perf_counter()+15
    while perf_counter()<deadline:
        env.input.check()
        if not env.input.foreground():
            raise RuntimeError("Focus lost while confirming chart")
        if env._read().status != "ready":
            env.input.stop.wait(.025)
            continue
        entries = [i for i,(_,n) in installed.items() if n == env.vision.count]
        if len(entries) != 1:
            raise TimeoutError(f"Ambiguous or uninstalled chart ({env.vision.count} floors)")
        item = entries[0]
        meta, length = installed[item]
        if meta[3] != card_difficulty(masks) or meta[3] > limit:
            raise TimeoutError(f"Difficulty mismatch on item {item}")
        if sum(info == meta for info, _ in installed.values()) != 1:
            raise TimeoutError("Ambiguous workshop metadata")
        if item not in cards:
            saved = {}
            if EXTRA.exists():
                with np.load(EXTRA, allow_pickle=False) as data:
                    saved.update(data)
            saved[card_key(meta)] = masks
            temp = EXTRA.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **saved)
            temp.replace(EXTRA)
            cards[item] = (masks, length)
            print("Indexed", item, meta[0], meta[1], "D", meta[3], flush=True)
        return item
    raise TimeoutError("No verified ready state for the selected workshop chart")


def visual_offsets(item):
    """只消除相邻格的显示平移，不读取按键时刻、速度或路线答案。"""
    text = (WORKSHOP / str(item) / "main.adofai").read_text(encoding="utf-8-sig")
    offsets = {}
    for match in re.finditer(r'\{[^{}]*"eventType"\s*:\s*"PositionTrack"[^{}]*\}', text):
        try:
            event = json.loads(match[0])
            dx, dy = event["positionOffset"]
            if event.get("editorOnly") == "Disabled" and "relativeTo" not in event:
                offsets[int(event["floor"])-1] = np.array([float(dx), -float(dy)])
        except (TypeError, ValueError, KeyError):
            continue
    return offsets


def similarity(a,b):
    scores = []
    for x,y in zip(a,b):
        if not x.any() or not y.any():
            scores.append(float(not x.any() and not y.any()))
            continue
        scores.append(cv2.minMaxLoc(cv2.matchTemplate(np.pad(x,3),y,cv2.TM_CCORR_NORMED))[1])
    return np.array(scores)


def identify(frame,cards):
    current = features(frame)
    matches = []
    for item,(ref,n) in cards.items():
        score = similarity(current,ref)
        if min(score) > .58 and score.mean() > .77:
            matches.append(item)
    return matches[0] if len(matches)==1 else None


def ball_at(img,x,y):
    b,g,r = img[y-10:y+11,x-10:x+11].astype('int16').mean((0,1))
    return 1 if b-max(r,g)>125 else -1 if r-max(b,g)>125 else 0


def menu(frame):
    img = cv2.resize(frame,(960,600))
    # 竖轨、固定球和左侧白色光球，排除游玩和暂停页面。
    return (ball_at(img,777,300)
            and np.mean(img[291:309,714:732].min(2)>195)>.70)


def boundary(frame):
    # 循环列表的交界处有一格没有入口，光球出现在相邻行。
    img = cv2.resize(frame,(960,600))
    return (ball_at(img,777,300) and
            any(np.mean(img[y-8:y+8,715:731].min(2)>195)>.75 for y in (246,354)))


def arrow(env, direction):
    from pynput.keyboard import Controller, Key
    keyboard = Controller()
    env.input.check()
    if not env.input.foreground():
        raise RuntimeError("Menu key blocked")
    key = getattr(Key, direction)
    keyboard.press(key)
    try:
        env.input.stop.wait(.065)
    finally:
        keyboard.release(key)


def return_to_list(env, outcome):
    """结算时只确认一次；失败时等回档到开始页再退出。"""
    deadline = perf_counter()+18
    pressed = False
    moved = confirmed = False
    ready = None
    with MSS() as capture:
        while perf_counter()<deadline:
            env.input.check()
            if not env.input.foreground():
                return False
            sample = env._read()
            area = env.input.client_area()
            if not area:
                return False
            frame = np.asarray(capture.grab(area))[:,:,:3]
            if menu(frame):
                return True
            if pressed and outcome=="failed" and not confirmed:
                # 暂停页上方标题和底部两侧高亮文字共同确认，左移一次从继续到退出。
                bright = cv2.resize(frame,(960,600)).min(2)>215
                if bright[25:100,405:555].sum()>900:
                    left = bright[367:453,45:135].sum()
                    right = bright[367:453,820:910].sum()
                    if not moved and left>80 and right<40:
                        arrow(env,"left")
                        moved = True
                        env.input.stop.wait(.55)
                    elif moved and right>80 and left<40:
                        confirmed = env.input.pulse("enter") is not None
            if not pressed:
                if outcome == "clear" and sample.status == "clear" and perf_counter()>deadline-16:
                    pressed = env.input.pulse(env.config.action_key) is not None
                elif outcome == "failed" and sample.status in ("ready","failed"):
                    ready = ready or perf_counter()
                    if perf_counter()-ready > (1.5 if sample.status=="ready" else 4):
                        pressed = env.input.pulse("esc") is not None
            env.input.stop.wait(.06)
    return False


def select(env, item, cards, direction="down", limit=60, max_difficulty=5):
    deadline = perf_counter()+limit
    move_limit = max(32, len(catalog()) + 3)
    last = 0
    moves = 0
    prior = None
    stuck = 0
    found = False
    with MSS() as capture:
        while perf_counter()<deadline:
            env.input.check()
            if not env.input.foreground(acquire=True):
                if moves or found:
                    raise RuntimeError("Focus lost during selection")
                env.input.stop.wait(.1)
                continue
            area = env.input.client_area()
            if moves == 0 and not found:
                sample = env._read()
                if item is not None and sample.status == "ready" and env.vision.count == cards[item][1]:
                    if sum(n == env.vision.count for _,n in catalog().values()) == 1:
                        print("Resuming selected chart",item,env.vision.level,flush=True)
                        return item
            if not area:
                continue
            frame = np.asarray(capture.grab(area))[:,:,:3]
            now = perf_counter()
            if found:
                small = cv2.resize(frame,(960,600))
                pivot = ball_at(small,777,300)
                same = (identify(frame,cards) == item if item is not None
                        else similarity(features(frame),prior).mean() > .85)
                if pivot and ball_at(small,723,300)==-pivot and same:
                    if env.input.pulse(env.config.action_key) is not None:
                        print("Entered portal",item,flush=True)
                        return item if item is not None else register_card(env, prior, cards, max_difficulty)
                if now-last > 4:
                    raise TimeoutError("Portal alignment timeout")
                continue
            if now-last < .85 or not (menu(frame) or boundary(frame)):
                env.input.stop.wait(.025)
                continue
            seen = identify(frame,cards) if menu(frame) else None
            current = features(frame)
            stuck = stuck+1 if prior is not None and similarity(current,prior).mean()>.91 else 0
            prior = current
            if stuck >= 3:
                raise TimeoutError("List did not move")
            score = similarity(current,cards[item][0]) if item is not None else np.array([])
            if seen or moves == 0:
                print("Menu",moves,"recognized",seen,"looking for",item,score.round(2),flush=True)
            if item is None and seen is None and menu(frame) and (card_difficulty(current) or 99) <= max_difficulty:
                # 等待卡片文字完全显示，复查以免重复索引一张已知谱。
                env.input.stop.wait(.35)
                if not env.input.foreground():
                    raise RuntimeError("Focus lost during indexing")
                stable = np.asarray(capture.grab(area))[:,:,:3]
                masks = features(stable)
                if (card_difficulty(masks) == card_difficulty(current) and not identify(stable, cards)
                        and similarity(masks,current).mean() > .73):
                    prior = masks
                    found = True
                    last = perf_counter()
                    continue
            if item is not None and seen == item:
                found = True
            else:
                if moves >= move_limit:
                    raise TimeoutError("No matching workshop card after one loop")
                arrow(env,direction)
                moves += 1
            last = now
    raise TimeoutError("Workshop selection not visible")
