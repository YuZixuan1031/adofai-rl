# ADOFAI 跨关卡强化学习

用 Dueling Double DQN 和 PPO 学习双星节奏游戏中的按键时机。单拍仿真可以独立运行。Windows 实机支持屏幕视觉或只读状态观测，能连续挑战官方章节、在工坊选谱练习，并记录逐拍判定和调试录像。

### 快速开始

先按第 1 节安装 Python 环境。仓库提供六份仿真权重与相应训练日志，可以直接复核延迟实验。实机需要自行安装游戏、Unity Mod Manager 和本项目的只读观测模组，或使用第 2 节的纯视觉路径。个人截图、视频、工坊文件、校准信息和游戏程序集均保留在本机。

```powershell
python pretrain_timing.py --compare
python dashboard.py
```

### 工坊训练台

1. 打开已订阅的工坊列表，保持游戏为窗口模式并关闭游戏内自动演示。若没有检测到谱面，将环境变量 `ADOFAI_WORKSHOP` 设为 Steam 库下的 `steamapps\workshop\content\977950` 文件夹。程序读取每个数字目录中的 `main.adofai`。
2. 首次使用时设置「发现新谱」和难度上限，建议先试 1 张 D3。启动后在 8 秒内切回列表。程序按方向键循环选曲，在旋转球和左侧光球对齐时进入。首次用宝石数和唯一总格数交叉核验，保存标题、制谱者、简介、难度的本地二值特征。总格数冲突、身份不确定或失去焦点时停止操作。卡片识别按 16:10 客户区校准，其他比例需重新核验。
3. 刷新后用 Ctrl 多选已索引谱面。选择标准、宽松或严格判定。每次开局从模组读回设置，必要时在开始页用左右键调整。每谱通过即换图，失败可从存档处继续。界面将起点和存档记录分色，自动分配功能会减少反复卡住或已稳定通过的谱面占用。
4. 练习期间保持游戏在前台，不要手动敲击节奏。按 F12 停止，或切回界面点「安全停止」。调试录像限一轮，默认关闭。部分自制谱有强闪光，请留意游戏警告。

```powershell
python evaluate_and_record.py --mode workshop
python workshop_queue.py --discover 2 --max_difficulty 5 --attempts 2 --rounds 1 --start_delay 8
# 仅当对应 ID 已在本机建立卡片索引时使用
python workshop_queue.py --items 2423177134 2930124230 2696299287 --window Normal --adaptive --rounds 1 --start_delay 8
python workshop_report.py
```

训练台有三种运行方式。固定策略只使用网络和实时观测，分谱练习增加时机记忆与谱面辅助，实机微调在单张已索引谱上逐局更新网络。后者生成新权重和 `logs/` 下的独立 CSV，不计入工坊练习柱状图。选「高速」加载混合速度课程的仿真权重。训练台默认的 DDQN 使用交替转角课程，默认的 PPO 使用基础课程。

```powershell
python workshop_queue.py --items 2423177134 --fixed --dense --algo ppo --attempts 1 --rounds 1 --start_delay 8
python train.py --algo ddqn --item 2423177134 --window Normal --episodes 20 --stage_tag live_tiara --resume checkpoints/ddqn_sim_timing_best.pt --device cuda
python train.py --algo ppo --item 2423177134 --window Normal --episodes 20 --stage_tag live_tiara --resume checkpoints/ppo_sim_timing_best.pt --device cuda
python evaluate_and_record.py --mode compare --ddqn_csv logs/ddqn_live_tiara.csv --ppo_csv logs/ppo_live_tiara.csv --smooth 5 --tag live_tiara
```

不用自动选关时，可以先手动进入指定谱面的「按任意键开始」页，再运行下列命令。在同一谱面做零样本评估时，省略 `--practice`。单关模式由使用者核对谱面身份。

```powershell
python evaluate_and_record.py --mode workshop --item 2696299287 --window Normal --practice --episodes 2 --record_debug
python evaluate_and_record.py --mode eval --algo ddqn --telemetry --chapter 11-4 --checkpoint checkpoints/ddqn_sim_zigzag_best.pt --test_kind zero_shot --episodes 30 --tag chapter11 --trace --save_result --start_delay 8
```

**实验边界**　`train.py` 和 `pretrain_timing.py` 进行神经网络梯度更新。工坊练习使用固定网络、分谱分格的时机记忆和谱面辅助，不能将其分数标作纯策略零样本成绩。对重复的提前、滞后和漏按进行局后更新。短弧折叠可用双键，密集变速与反转区由转角和局部 BPM 推出有效拍距，按成功换格时间校准。模拟器不包含完整游戏的计分、背景或判定逻辑。

实机总表位于 `results/workshop_results.csv`，逐局轨迹、评估文本及通关截图位于 `results/`。运行出图脚本后，各谱数据和图表放在 `results/workshop/<ID>/`。其中 `confirmed_hits` 是观测到的换格次数，双押和中旋会使它与结算判定总数不同。逐拍判定应以轨迹和结算为准。记忆保存在 `checkpoints/practice/<ID>/`，不会覆盖网络权重。

## 先验证只读模组

在已有的 `adofai-rl` 环境中，重启游戏，让 Unity Mod Manager 加载 `AdofaiRLObserver`。在 1-X 的等待画面运行下面的命令，切回游戏，手动玩一段。可故意漏一拍以验证失败状态。

```powershell
python telemetry.py --seconds 30 --log
```

这条命令只读本机回环地址 `127.0.0.1:39681`，不会发按键或录制画面。它只接受前台进程匹配且足够新的数据，变化记录保存在 `logs/telemetry_*.csv`。检查等待时的 `ready`、游玩时的 `running`、正常路段的 `ahead=5` 和递增的 `floor`，以及失败时的 `failed`。第一项角度为球到目标的相位差，后四项为轨道转角。进度按格号估计，click_field 为游戏原始字段，尚未标定为物理按键时间。如果没有这些状态，先检查模组开关和日志，再启动训练。

确认读数后关闭游戏自动播放，在关卡等待界面启动短训练，切回游戏窗口即可。F12 急停。每次重跑换一个 `stage_tag`，避免覆盖日志。

```powershell
python train.py --algo ddqn --telemetry --resume checkpoints/ddqn_sim_timing_best.pt --episodes 3 --stage_tag live_check --device cuda
python train.py --algo ppo --telemetry --resume checkpoints/ppo_sim_timing_best.pt --episodes 3 --stage_tag live_check --device cuda
```

短训练用于确认按键、奖励、失败及重开。实机训练时调大局数并另取阶段名。评估同一来源的策略也加 `--telemetry`。普通训练和纯净评估不会录视频。模组读当前格与双球相对位置、旋转方向和最多五段轨道。换格需结合未结算的按键才给命中奖励。原生判定用于练习和统计，实机环境的完美加分仍按角误差估计。先用普通双球关卡，三球、长按、自由移动和自动格未适配。

在 Unity Mod Manager 中安装游戏支持后，关闭游戏，将 `$game` 替换为本机实际安装目录，在项目目录运行以下命令。模组只读观测，可在 Unity Mod Manager 中禁用。脚本使用当前游戏的程序集编译，版本变化时需重新检查。

```powershell
$game = "C:\Program Files (x86)\Steam\steamapps\common\A Dance of Fire and Ice"
.\telemetry_mod\build.ps1 -Game $game
$mod = Join-Path $game "Mods\AdofaiRLObserver"
New-Item -ItemType Directory -Force -Path $mod
Copy-Item -Path .\telemetry_mod\Info.json,.\telemetry_mod\AdofaiRLObserver.dll -Destination $mod
```

### 单拍仿真预训练

离线任务随机采样方向、速度和起始角度，按键窗口为目标两侧各 18 度，训练延迟假设为 1 帧。每次尝试只有一拍。远端转角作为随机干扰项，仿真成绩不能衡量记忆关卡、多拍连续控制或真实通关率。两种策略会分别选择验证命中率最高的权重。已生成权重时只需执行对比命令。

```powershell
python pretrain_timing.py --compare
```

新实验使用独立阶段名，避免覆盖已有权重。默认训练 6000 次，复杂角度、交替转角分别追加 3000 次。对比图默认读取仓库随附的 `sim_timing` 组，每个延迟在独立测试种子上做 200 次尝试，输出 `results/sim_timing_comparison.png` 和 `results/sim_timing_delay.csv`。

```powershell
python pretrain_timing.py --algo ddqn --stage_tag run1
python pretrain_timing.py --algo ppo --stage_tag run1
python pretrain_timing.py --algo ddqn --resume checkpoints/ddqn_run1_best.pt --episodes 3000 --stage_tag run1_angles
python pretrain_timing.py --algo ddqn --resume checkpoints/ddqn_run1_angles_best.pt --zigzag --episodes 3000 --stage_tag run1_zigzag
python pretrain_timing.py --algo ddqn --resume checkpoints/ddqn_run1_best.pt --dense --stage_tag run1_dense
python pretrain_timing.py --algo ppo --resume checkpoints/ppo_run1_best.pt --dense --stage_tag run1_dense
python pretrain_timing.py --compare --dense --stage_tag run1_dense
python -m unittest discover -s tests -v
```

### 高速微调与迁移测试

运行 `python pretrain_timing.py --compare --dense` 可复核随附高速模型的延迟实验。运行 `python pretrain_timing.py --transfer` 会把两个算法的基础模型和高速模型分别放到两类测试分布中，输出 `results/sim_transfer.csv`。默认测试种子为 2126 至 2130，每个种子包含 200 次独立单拍，固定一帧输入延迟。混合分布有 70% 的概率使用 180 至 540 BPM，叠加观测速度和采样间隔扰动，其余保留交替转弯课程。

| 策略 | 基础题命中 | 混合高速题命中 |
| --- | ---: | ---: |
| DDQN 基础 | 1000/1000 | 511/1000 |
| DDQN 高速 | 1000/1000 | 960/1000 |
| PPO 基础 | 1000/1000 | 576/1000 |
| PPO 高速 | 994/1000 | 958/1000 |

这些是固定训练种子 2026 的单拍仿真结果。不同种子用于生成测试题，不能代替多次重新训练的统计。工坊整关需要单独评估。

## 1. 安装

在项目目录打开 PowerShell。使用 Python 3.11（例如 Conda），先装 CUDA wheel，再装其余依赖。RTX 5060 使用支持 Blackwell `sm_120` 的 PyTorch CUDA 12.8 构建。

```powershell
conda create -n adofai-rl python=3.11 -y
conda activate adofai-rl
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "from config import select_device; import torch; print(select_device('cuda'), torch.cuda.get_device_name(0), torch.version.cuda)"
```

PyTorch 的安装选项见 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)。训练或评估使用 `--device cuda` 强制验证 CUDA，也可以用 `--device cpu`。桌面截图、OpenCV 和录制叠加仍由 CPU 处理。

## 2. 校准与视觉验证

把游戏设为窗口化或无边框，保持位置、渲染尺寸和 HUD 设置固定。关闭自动重试和关卡检查点，使用能在原关卡重开的模式。留出主 ROI 之外的桌面位置放校准预览。以下命令各自会倒计时 5 秒后截屏，可用 `--delay 10` 延长。

```powershell
python calibrate_roi.py --profile easy
python calibrate_roi.py --profile easy --orbit
python calibrate_roi.py --profile easy --sample ready
python calibrate_roi.py --profile easy --sample failed
python calibrate_roi.py --profile easy --sample clear
python calibrate_roi.py --profile easy --bar
python calibrate_roi.py --profile easy --preview
```

1. 第一次命令框选整个游戏绘制区域，再在其中框选进度条的**内侧填充槽**或紧凑的百分比文字区域。多屏时用 `--monitor 2` 选屏。
2. `--orbit` 拍摄关卡开头两球分开的画面。第一个框紧贴固定球，第二个框紧贴运动球。
3. 依次在等待开始、失败、通关真实画面上采集三个状态。只框选各自独有、位置固定的提示文字或图标，面积越小越容易避开动画。默认按空格开始，回车重试，通关或中断后按 R 重开。用游戏手动核对这些键，再按需在 `roi_config.json` 对应 profile 中增加 `"game": {"retry_key": "space", "clear_restart_key": "r", "window_title": "A Dance of Fire and Ice"}`。如果重试后直接开跑，可设 `"start_key": ""`，首局在 ready 样本被识别后手动启动。
4. 进度条在部分填充时运行 `--bar`，依次框选实色填充与空轨。已经校准进度条时，可用 `--progress_roi` 单独框选百分比。框内只含数字、小数点和百分号，右边留够 `100.00%` 的宽度。运行 `--digits`，在弹出的截图窗口内直接键入画面中的读数，再按 Enter 确认。可以省略百分号。重复采集，直到 0–9 和百分号齐全，脚本会优先采用数字 HUD。无可用 HUD 时，可在 profile 中设置 `"level_tiles": 48`（填自己的总可踩拍数），此时报告里的进度是视觉确认踩点数除以总拍数的估计。
5. `--preview` 检查两球连线、后续轨道箭头、状态和读到的进度。Esc 关闭预览。单屏可运行 `python calibrate_roi.py --profile easy --review --delay 8 --duration 12`，在倒计时内切回游戏手动玩。脚本在后台将带叠加层的录像保存到 `results/`。也可以用 `--snapshot` 保存单帧。切换目标关卡时，用新名字（例如 `complex`）重复适用的校准命令。

要并排看游戏和预览，先关闭预览，再拖动游戏的标题栏，在一侧留出空位。保持游戏窗口尺寸和 DPI，避免触发 Windows 的贴靠缩放。移动后运行 `python calibrate_roi.py --profile easy --relocate`，然后重开 `--preview`，预览会尝试缩小并放到采集区域外。

### 给视频帧标注两球和轨道

```powershell
python calibrate_roi.py --profile easy --review --raw --delay 8
python annotate_video.py --step 12
```

第一条命令倒计时结束后录制无叠加原画，默认最多 600 秒。提前切回游戏，听到一声短提示音后再按键开始。原画和带标记的复查录像都会在写入第一帧后提示，终端同时显示 `Recording started`。结算后用 Alt+Tab 切出游戏停止录制，等终端打印新视频路径。原画模式不自动判断结算。更长的关卡可以加 `--duration 1200` 录制最多 20 分钟。

第二条命令自动打开最近的原画录像。也可以用 `--video "录像路径.mp4"` 指定视频，或用 `--start 8` 跳到第 8 秒。训练用 `*_raw_*.mp4`，避免把调试箭头和标记引入训练画面。

每帧按顺序点击固定球、旋转球和前方第 1 至 5 格中心。按 `X` 标记当前点不可见，按 `U` 撤销最后一点。用 `J/L` 前后移动一帧辨别两球角色，`A/D` 跨帧跳转。转弯处沿实际行走顺序标出拐角，球接近目标时仍点砖格中心。

已有本次 1-X 原画的独立预标注时，可以直接复核。

```powershell
python annotate_video.py --video results/easy_raw_20261212_131756.mp4 --assist --step 12
```

候选按本次录像的 HUD 变化、双球位置和轨道几何离线推算，使用了本局后续画面，仅供人工复核。空格切换前后帧对照，`R` 交换双球，数字 `1–7` 选点后点击修正或按 `X` 标为不可见。`E` 在无事件、按键推进、按键未推进之间切换。新评价第一次显示算一次按键，残留文字不重复算。按 Enter 确认并前往下一候选，未确认的点保留在 `results/suggestions/`，不会用于训练。重启时回到首个未确认候选。事件仅作为复核记录，视觉热图只学习坐标，实机策略看不到未来评价。

确认后，使用另一次录像作为独立验证集。旧的双格标注可以复用，但只支持前两格评分。未经五格标注验证不能声称五格准确率。原权重 `vision_pilot.pt` 仍只输出两格。使用视觉模型训练和评估时加 `--vision_checkpoint checkpoints/vision_five.pt`，与 `--telemetry` 二选一。

```powershell
python train_vision.py --train_labels results/annotations/easy_raw_20261212_131756.json --val_labels results/annotations/easy_raw_20261211_195829.json --tag vision_five --device cuda
```

运行 `python cleanup_videos.py` 只预览。运行 `python cleanup_videos.py --select` 输入已确认无用的 available 编号，再输入 YES，将选中的文件批量交给 Windows 回收站。工具跳过两类最新录像、标准标注目录和候选目录引用的原画。自定义输出目录不在扫描范围。回收站内的文件仍占用磁盘空间。

使用 `--step 12` 时，直道按 Enter 保存并前进 12 帧，转弯、换球、减速附近连续用 `S` 保存并每次前进 3 帧。需要逐帧标注可以改用 `--step 1`。每次保存都会更新 `results/annotations/` 中的 JSON。保存后按 `Q` 退出，以相同步长打开同一视频即可续标。

监督训练生成关键点权重后，可以指定权重录制手动游玩的连续跟踪效果。

```powershell
python calibrate_roi.py --profile easy --review --vision_checkpoint checkpoints/vision_pilot.pt --delay 8 --duration 18
```

录像保存为 `results/easy_keypoint_review_*.mp4`。观察转弯和镜头移动时两球标记是否跟紧，以及青色箭头是否指向接下来的轨道。

整局复查可以使用 `--until_result`。在 1-X 的等待画面切回游戏，等倒计时结束再开始，检测到结算后脚本会再录一秒。整局复查默认最多录 600 秒，可以用 `--duration` 指定其他上限。

```powershell
python calibrate_roi.py --profile easy --review --vision_checkpoint checkpoints/vision_pilot.pt --delay 5 --until_result
```

观察量为 15 维，原 11 维后增加第 3 至 5 格转角和有效前瞻深度。极角用 `sin/cos` 编码，速度和加速度按采样时间估计，轨道夹角按 π 归一化。默认 OpenCV 模式最多提供两格，五格视觉模式需要相应权重。视觉通关由连续匹配通关 HUD 确认。

## 3. 预训练、零样本测试和微调

### 通关后从地图重进同一关

第一局手动选好关卡，停在「按任意键开始」。保持游戏前台、无遮挡。官方关给训练或评估命令加 `--telemetry --reenter official`，自制关用 `--telemetry --reenter custom`。先试两局。

```powershell
python evaluate_and_record.py --mode eval --algo ddqn --profile easy --telemetry --reenter official --checkpoint checkpoints/ddqn_live_check_best.pt --level_tag 2-X --test_kind zero_shot --episodes 2 --tag reentry_2X --save_result --start_delay 8
```

两局之间，程序先完成可选的结算截图。通关满 4 秒后，若游戏仍在前台且状态为通关，按一次空格确认结算。进入地图后，等固定球和入口位置稳定再匹配旋转球。官方第 1 至 5 章入口在上，第 6 至 12 章入口在下，自制入口在左。对齐后再按一次空格，等待关卡就绪。控制台的 `Result confirmed once` 和 `Portal aligned` 分别表示两次按键已发出。最后一局保留结算画面。超时会保留已完成的评估记录。F12 急停。

每次运行前进入对应关卡的等待开始画面，再把游戏切到前台。F12 急停会保存训练权重到 `*_last.pt`。初期、中期默认存第 20、80 局，使用 `--save_at 1 20 80` 可多留一个第一局样本。同一算法和阶段名只用于一次实验。

```powershell
python train.py --algo ddqn --episodes 100 --stage_tag stage1_pretrain --profile easy --device cuda
python train.py --algo ppo  --episodes 100 --stage_tag stage1_pretrain --profile easy --device cuda
```

切换到复杂关卡后，用预训练权重测试零样本表现，再执行有训练更新的微调。微调保留网络参数，新建优化器和采样缓存，学习率降为预训练的三分之一，DDQN 的探索率也从较低值开始。

```powershell
python evaluate_and_record.py --mode eval --algo ddqn --checkpoint checkpoints/ddqn_stage1_pretrain_best.pt --profile complex --test_kind zero_shot --episodes 10 --tag complex_zero_shot --clean_run
python evaluate_and_record.py --mode eval --algo ppo --checkpoint checkpoints/ppo_stage1_pretrain_best.pt --profile complex --test_kind zero_shot --episodes 10 --tag complex_zero_shot --clean_run
python train.py --algo ddqn --episodes 100 --stage_tag complex_finetune --profile complex --resume checkpoints/ddqn_stage1_pretrain_best.pt --device cuda
python train.py --algo ppo --episodes 100 --stage_tag complex_finetune --profile complex --resume checkpoints/ppo_stage1_pretrain_best.pt --device cuda
```

训练 CSV 保存在 `logs/`，评估文本和图保存在 `results/`。训练过程建议记录关卡、种子、平均观测间隔、视觉有效帧比例、焦点或识别中断。对比两种算法时使用同一关卡、回合预算与 HUD 测量方式。两种 loss 的定义不同，图中各自使用独立面板。空 loss 对应没有执行梯度更新的局。

## 4. 对比图与 NVIDIA 录屏

```powershell
python evaluate_and_record.py --mode compare --ddqn_csv logs/ddqn_stage1_pretrain.csv --ppo_csv logs/ppo_stage1_pretrain.csv --smooth 10 --tag easy
python evaluate_and_record.py --mode compare --ddqn_csv logs/ddqn_complex_finetune.csv --ppo_csv logs/ppo_complex_finetune.csv --smooth 10 --tag complex
python evaluate_and_record.py --mode eval --algo ddqn --checkpoint checkpoints/ddqn_complex_finetune_best.pt --profile complex --test_kind finetuned --episodes 10 --tag complex_final --record_debug
python evaluate_and_record.py --mode eval --algo ppo --checkpoint checkpoints/ppo_complex_finetune_best.pt --profile complex --test_kind finetuned --episodes 10 --tag complex_final --record_debug
```

要录像对比初期、中期和最优模型，分别把 `--checkpoint` 指向 `*_ep0020.pt`、`*_ep0080.pt`、`*_best.pt`，保持目标关卡相同。OpenCV 调试视频逐局写入 `results/recordings/`，带状态、双球、前方轨道、Q 值或按键概率，无声音。

需要带原声的 60 fps 游戏录像时，在 NVIDIA App 的 `Alt+Z` 叠加层设置视频帧率为 60 fps，启用游戏音频。运行下面的命令，在倒计时内切回游戏并按 `Alt+F9` 开始录制。演示结束后再按一次 `Alt+F9`。纯净模式只执行推理所需的视觉采集和控制，录屏文件由 NVIDIA App 保存。[NVIDIA App 录制说明](https://www.nvidia.com/en-eu/geforce/news/nvidia-app-download-and-features/)

```powershell
python evaluate_and_record.py --mode eval --algo ddqn --checkpoint checkpoints/ddqn_complex_finetune_best.pt --profile complex --test_kind finetuned --episodes 1 --clean_run --start_delay 10 --tag shadowplay
```

## 报告代码截图位置

| 文件与位置 | 对应知识点或实验 |
| --- | --- |
| `models.py` 的两个网络 `forward` | Dueling 优势中心化、Actor 和 Critic 共享编码 |
| `replay_buffer.py` 的优先经验采样 | 绝对 TD-error、重要性采样权重 |
| `agent_ddqn.py` 的 `update` | 在线选动作、目标网络估值、Bellman 目标和目标网络同步 |
| `agent_ppo.py` 的 `generalized_advantage` 与 `update` | GAE、概率比裁剪、Critic 回归、熵正则 |
| `vision_perception.py` 的 `OrbitTracker.update` 与 `VisionPerception.read` | 跨帧双球和轨道观测、状态向量 |
| `adofai_env.py` 的 `step` 与 `_reward` | 前台安全保护、进度与踩点奖励、终止和截断 |
| `train.py` 与 `evaluate_and_record.py` | 课程学习、训练过程、横向对比、评估与录制 |
| `workshop_practice.py` 与 `chart_hints.py` | 按格反馈、双押判定归因、短弧和定速图案 |
| `workshop_select.py` 与 `workshop_queue.py` | 卡片辨识、实测难度分配、选关与退出 |
| `dashboard.py` 与 `workshop_report.py` | 操作台、按窗口分层的实机统计、练习图表 |
