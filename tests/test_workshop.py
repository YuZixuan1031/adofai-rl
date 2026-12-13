"""离线回归。只使用合成角度、掩码和时间戳，不接管游戏。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from chart_hints import ChartHints
from workshop_practice import TimingMemory
from workshop_select import card_difficulty, card_key, similarity


def frames(now, status="running", gap=0):
    state = np.zeros(15)
    state[6] = gap / 180
    return SimpleNamespace(captured_at=now, status=status, state=state)


def synthetic_pattern():
    # 前六拍每拍 250 ms，展示格 4 s，随后 16 拍 125 ms，最后 14 拍 250 ms。
    events = [dict(floor=f, eventType="Twirl") for f in range(8, 24)]
    events += [dict(floor=f, eventType="SetSpeed", speedType="Bpm", beatsPerMinute=rate)
               for f, rate in ((7, 15), (8, 480), (24, 240))]
    return ChartHints(text=json.dumps(dict(bpm=240, angleData=[0]*38, actions=events)))


class PatternTest(unittest.TestCase):
    def test_unlabelled_pattern_and_slow_lead(self):
        h = synthetic_pattern()
        self.assertEqual(h.sections, [(8, 24, 480), (24, 38, 240)])
        for f in range(1, 8):
            t = .25*f
            h.choose(f, frames(t+.005), 0, t, 1/60, now=t+.005)
        self.assertAlmostEqual(h.due, 5.75)
        self.assertEqual(h.choose(7, frames(5.56), 1, 1.75, 1/60, now=5.56)[0], 0)
        self.assertEqual(h.choose(7, frames(5.75), 0, 1.75, 1/60, now=5.75)[0], 1)
        h.choose(8, frames(5.76), 0, 5.75, 1/60, now=5.76)
        self.assertAlmostEqual(h.due, 5.875)
        self.assertEqual(h.choose(8, frames(5.875, gap=90), 1, 5.75, 1/60, now=5.875)[0], 0)
        self.assertAlmostEqual(h.due, 5.9375)
        h.sent_floor = 8
        self.assertEqual(h.choose(8, frames(5.94), 1, 5.75, 1/60, now=5.94)[0], 0)
        self.assertEqual(h.choose(9, frames(6, "unknown"), 1, 5.94, 1/60, now=6)[0], 0)
        h.reset()
        self.assertIsNone(h.due)
        self.assertFalse(h.history)

    def test_fold_and_short_arc(self):
        h = ChartHints(text='{"angleData":[0,165,315,999,90],"bpm":360}')
        self.assertIn(0, h.chords)
        self.assertIn(2, h.short)
        self.assertIsNone(h.durations[4])
        self.assertEqual(h.before_midspin, {2})
        self.assertEqual(h.choose(0, frames(1), 1, None, 1/60, now=1), (1, "chord"))
        self.assertEqual(h.choose(2, frames(2.031), 0, 2., 1/60, now=2.031), (1, "steady_short"))

    def test_skip_unknown_and_no_false_tempo(self):
        self.assertEqual(ChartHints(text='{"bpm":240,"pathData":"RRRRRRRRRRRRRRRRRRR"}').sections, [])
        self.assertEqual(ChartHints(text='{}').choose(5, frames(1), 1, 0., 1/60, now=1), (1, None))
        self.assertIsNone(ChartHints(text='{"bpm":240,"pathData":"R!R"}').durations[2])

    def test_shifted_midspin_direction(self):
        from telemetry import Telemetry
        from config import GameConfig
        sensor = Telemetry.__new__(Telemetry)
        sensor.config = GameConfig()
        sensor.reset()
        sensor.visual_offsets = {1: np.array([0., -1.])}
        sensor.logical_headings = {1: 0.}
        # 屏幕上被移到正上方的格，实际需要向右。显示向量长度也可能恰好为 1。
        geo = sensor.geometry([0,1,0,1,0,-1], 1, False, 0., False)
        np.testing.assert_allclose(geo.targets[0], [1,0])

    def test_nonfatal_error_and_unattributed_inputs(self):
        with TemporaryDirectory() as tmp:
            memory = TimingMemory(Path(tmp)/"test.json")
            memory.choose(2, frames(1, gap=30), 1)
            memory.observe(2, "running", True, "sent", 1.01, 1., ["TooEarly"])
            memory.observe(4, "running", True, "sent", 2.01, 2., ["XPerfect", "XPerfect"], "chord")
            memory.observe(5, "running", True, "sent", 2.51, 2.5, ["PerfectMinus", "EarlyPerfect"], "chord")
            memory.observe(6, "running", True, "sent", 3.01, 3., ["TooLate"], "steady_480")
            memory.finish("clear", 8)
            self.assertEqual(memory.data["2"]["next"], "0.5")
            self.assertNotIn("4", memory.data)
            self.assertEqual(memory.correction(5), .004)
            self.assertEqual(memory.correction(6), -.004)
            self.assertEqual(memory.data["6"]["scheduled"]["TooLate"], 1)

    def test_difficulty_and_descriptor(self):
        meta = ["同名曲", "制作者 / 괴다", "a/b", 3]
        self.assertRegex(card_key(meta), r"^meta_[a-f0-9]{64}$")
        self.assertNotEqual(card_key(meta), card_key([*meta[:3], 5]))
        data = np.zeros((4, 36, 160), np.uint8)
        self.assertIsNone(card_difficulty(data))
        data[0:3, 10:30, 12:32] = 1
        for n in (3, 5, 6):
            data[3] = 0
            data[3, 5:30, 6:12+14*n] = 1
            self.assertEqual(card_difficulty(data), n)
            self.assertGreater(similarity(data, data).min(), .99)


if __name__ == "__main__":
    unittest.main()
