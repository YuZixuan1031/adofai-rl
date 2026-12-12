// 只读取 UMM 每帧回调可见的公开状态。没有按键、自动播放或判定修改接口。
using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using UnityEngine;
using UnityModManagerNet;

namespace AdofaiRL {
    public static class Observer {
        static readonly IPEndPoint destination = new IPEndPoint(IPAddress.Loopback, 39681);
        static readonly MemoryStream buffer = new MemoryStream(256);
        static readonly BinaryWriter output = new BinaryWriter(buffer);
        static readonly int pid = System.Diagnostics.Process.GetCurrentProcess().Id;
        static UdpClient client;
        static bool warned;

        public static bool Load(UnityModManager.ModEntry entry) {
            entry.OnToggle = Toggle;
            entry.OnLateUpdate = Update;
            return true;
        }

        static bool Toggle(UnityModManager.ModEntry entry, bool enabled) {
            if (client != null) client.Close();
            client = enabled ? new UdpClient(AddressFamily.InterNetwork) : null;
            warned = false;
            return true;
        }

        static void Update(UnityModManager.ModEntry entry, float dt) {
            if (client == null) return;
            try {
                var ctrl = scrController.instance;
                var level = scrLevelMaker.instance;
                if (ctrl == null || level == null || level.listFloors == null) return;
                var floor = ctrl.currFloor;
                if (floor == null) return;
                string state = ctrl.currentState.ToString();
                // 回到检查点时也需要一次开始按键。暂停、非游戏地图仍由下方保护过滤。
                int status = (state == "Start" || state == "Checkpoint") ? 1 : state == "PlayerControl" ? 2 :
                             (state == "Fail" || state == "Fail2") ? 3 : state == "Won" ? 4 : 0;
                if (ctrl.paused || !ctrl.gameworld || ctrl.isPuzzleRoom) status = 0;
                var a = ctrl.planetRed;
                var b = ctrl.planetBlue;
                Vector3 relative = Vector3.zero;
                if (a != null && b != null) {
                    // 离当前格中心更近的一方是支点，球色不决定角色。
                    var origin = floor.transform.position;
                    var u = a.transform.position - origin;
                    var v = b.transform.position - origin;
                    relative = u.sqrMagnitude <= v.sqrMagnitude ? v - u : u - v;
                }
                if (status == 2 && (floor.numPlanets > 2 || floor.freeroam ||
                    floor.holdLength > 0 || floor.auto || relative.sqrMagnitude < 0.000001f)) status = 0;
                buffer.Position = 0;
                output.Write(0x314C5241); // ARL1，小端
                output.Write(pid);
                output.Write(Environment.TickCount);
                output.Write(status);
                output.Write(floor.seqID);
                output.Write(level.listFloors.Count);
                output.Write(floor.isCCW ? 1 : 0);
                output.Write(relative.x);
                output.Write(-relative.y);
                output.Write(scrController.lastClickTime);
                output.Write(floor.speed);
                var node = floor;
                // 使用初始逻辑几何，避免镜头缩放、轨道动画和粒子特效的干扰。
                for (int i = 0; i < 5; i++) {
                    var next = node == null ? null : node.nextfloor;
                    var immediate = next;
                    if (next != null && next.midSpin) next = next.nextfloor;
                    Vector3 delta = next == null ? Vector3.zero : next.startPos - node.startPos;
                    // 中旋后可能恰好回到原位。此时保留转折点的入射方向，
                    // 仍从中旋后的格子继续前瞻，避免零向量截断整条路径。
                    if (immediate != null && immediate.midSpin && delta.sqrMagnitude < 0.000001f)
                        delta = immediate.startPos - node.startPos;
                    if (next != null && delta.sqrMagnitude < 0.000001f)
                        delta = next.transform.position - node.transform.position;
                    output.Write(delta.x);
                    output.Write(-delta.y);
                    node = next;
                }
                // 关卡身份仅用于切关和统计，不作为网络输入。
                output.Write(ctrl.isbosslevel);
                output.Write(ADOBase.currentLevel ?? "");
                output.Write(ADOBase.sceneName ?? "");
                // 固定长度尾部。保留最近八个判定，Python 跳帧时仍可按序号去重。
                var trackers = scrMistakesManager.marginTrackers;
                var tracker = trackers == null || trackers.Length == 0 ? null : trackers[0];
                var hits = tracker == null ? null : tracker.hitMargins;
                int count = hits == null ? -1 : hits.Count;
                output.Write(0x53544948); // HITS
                output.Write(count);
                output.Write((int)GCS.difficulty);
                for (int i = count - 8; i < count; i++)
                    output.Write(i < 0 ? (byte)255 : (byte)hits[i]);
                client.Send(buffer.GetBuffer(), (int)buffer.Position, destination);
            } catch (Exception ex) {
                if (!warned) entry.Logger.Log("Observer: " + ex.Message);
                warned = true;
            }
        }
    }
}
