# 从动脉压预测和定位重搏切迹

**2026-12-02 更新。** 新增 Jansen 同搏非线性 WKflow、固定二元 WK、Tricarico 图 2 正反算、Physiowise 权重对照、Osman 与 Kissas 作者代码复跑，以及 Anagnostopoulos 八段逆模型。停泵 MGH043 上二元与三元各有 30/32 个 R–R 恰报一点，但在两者均唯一的 28 搏，二元点位中位早 81 ms。独立模拟流量、两幅论文原图、真实压力的参照和发报时间见[逐篇复现报告、波形与运行命令](后续WK复现.md)。

这是 Hoeksel 1997 年检测方法与 Donelli 2002 年搏内预测规则的 Python 研究实现。输入为等间隔采样的动脉压力（mmHg）。同一条估算流量曲线上，下降到本搏峰值的 20% 触发提前标记，转负后的第一个谷底产生 DN 候选。两种事件各自保留特征时间和确认时间。

在本地 MGH/MF IABP 固定窗口中，纯压力分搏经常把一个参考心搏拆成多搏。实时分支输出 DN 候选与提前提示，新增的离线分支还输出模型 SV、CO。绝对 SV、CO 仍缺少同步参考测量。商业 WAVE 的固件细节及球囊控制效果超出这些回放所能验证的范围。[前期文献与公式调研](WAVE与WKflow文献调研.html)

## 当前复现与结果

**20260904 的四个启泵 BIN 仅使用 W84 动脉压力。** 本轮按 1000 Hz 和 1/128 mmHg 从原文件重新解码，并逐样本核对原始及 20 Hz 压力。充放气时机存疑，依赖该时机的 PythonWeb 特征与时序判断已排除。启泵只表示记录所属组。该组没有独立心搏或 DN 标签，因此逐搏漏报率、重复率及真实提前量留空。MGH043 用有停泵、复泵双边界的片段作为主对照，MGH055 单独作为补充。

在 20 Hz 输入、无额外预热的主比较中，MGH043 六个连续 6 秒窗含 32 个两端均在窗内的标注 R–R。下表中的启泵候选来自四段完整压力。

| 方法 | MGH043 无点 / 一点 / 多点的 R–R | 启泵 DN 候选 |
|---|---:|---:|
| 原线性 WK，压力分搏，舒张末流量反馈 | 0 / 12 / 20 | 298 |
| 仅增加 1/3 秒压力起点最短间隔 | 0 / 30 / 2 | 177 |
| 最短间隔 + 固定外周阻力 | 0 / 30 / 2 | 177 |
| 最短间隔 + 上一搏搏末压力匹配 | 4 / 25 / 3 | 175 |
| 最短间隔 + 压力相关顺应性 | 0 / 30 / 2 | 缺年龄、性别 |
| 最短间隔 + 压力相关顺应性和阻抗 | 5 / 25 / 2 | 缺年龄、性别 |
| 已有心搏标注开启搜索 + 原线性 WK | 0 / 32 / 0 | 缺独立心搏参照 |

333.3 ms 为独立工程对照，借用 PythonWeb 180 次/分的间隔尺度，施加在连续已接受的压力起点上。真实快速心搏也可能被拒收，每次拒收都有事件记录。搏末匹配按 Jansen 的舒张零入口流量思路，以上一搏已确认负谷作为舒张起点，线性储血腔正推到下一次上升支的起点，用括区求根估计阻力（0.05–10 mmHg·s/mL），从确认后的下一样本使用。无法括根、无完整收缩舒张或超出 8 秒历史均保留原阻力并记录原因。这些边界、门控及跨搏更新时间属工程选择。非线性对照使用专利示例的成人长度及年龄、性别系数，以储血量守恒反算流量。在两份 MGH 头文件中年龄与性别分别为 66 岁男性和 63 岁女性。所有版本共享 15 Hz 内部因果低通，另保留原输入及外加 20 Hz 输入两组。[各版本汇总](validation/wk_dn_reproduction/summary.csv) · [逐事件及拒判](validation/wk_dn_reproduction/events.csv) · [相对基线的点位移动](validation/wk_dn_reproduction/timing_shifts.csv)

**PythonWeb 和 WK 标在哪。** PythonWeb 无位点分支在 IEM 残差上找收缩峰后的负谷。WK 在反算的流量上找收缩末的负谷，并单独记录流量第一次下降到本搏峰值 20% 的提示。在同一组 20 Hz、无额外预热的 MGH043 窗口，PythonWeb 与加 333.3 ms 间隔的 WK 各标 40 点。其中落入 32 个完整 R–R 的各有 34 点，在同一 R–R 内相距不超过 50 ms 的只有 10 对。WK 的 40 次实际提示均早于本方法随后标出的流量谷，间隔中位 61 ms，范围 47–369 ms。记录中缺少独立 DN 标注，无法由这组间隔推算真实瓣关闭的提前量。[同窗统计](validation/wk_dn_confirmed/windows.csv) · [带点位和发出时刻的事件](validation/wk_dn_confirmed/events.csv) · [同一波形上的标点](validation/wk_dn_confirmed/mgh043.png)

### 三搏离线定位与时间核对

同一段三个完整周期仅对中间周期给点。MGH 两组沿用心搏注释开启压力起点搜索，四个启泵 BIN 仅用压力起点，沿用原线性 WK 的分搏，以便与封存的简化模型逐窗对应。844 个窗口包括原压与 20 Hz、带与不带历史等相同片段的不同输入条件。下表只取 20 Hz、无额外预热。分母均为分搏器产生且满足三搏条件的窗口。[全部逐窗配对](validation/pw_three_beat_controls/paired.csv)

| 数据 | 三搏窗口 | 简化 RC，窗内模型谷且实测压力也有谷 | 三腔闭环，同一条件 | 简化 RC 从实测候选到资料齐备，中位数 |
|---|---:|---:|---:|---:|
| MGH043，停复泵时间明确 | 18 | 10 | 0 | 1.506 秒 |
| MGH055，仅有停泵记载 | 42 | 0 | 0 | 无候选 |
| 四个启泵 BIN，仅 W84 | 289 | 10 | 0 | 0.660 秒 |

**时间修正。** 原 `wk_dn_reproduction/offline.csv` 把第四个压力起点的位置写在 `available`。现表另列 `last_foot` 表示该位置，`available` 表示分搏器确认第四个起点的样本，也就是输入资料齐备时刻，实际运行还要计入拟合耗时。MGH043 两者中位相差 135 ms，启泵组相差 105 ms。844 个三搏窗口的候选坐标与原表逐项一致，实时输出逐文件一致。[修正后的离线点位](validation/wk_dn_confirmed/offline.csv) · [可用时间分布](validation/pw_three_beat_controls/availability.csv)

**论文方法和本项目的取舍。** 两个离线版本均使用三搏、正弦平方脉冲以及 Physiowise 式 12–14 的窗口。`pw_offline.py` 用简化 RC 重建压力，保留原压谷、模型谷、受限模型谷及平滑实测压力在同窗内的首谷。`pw_closed_loop.py` 独立实现图 5 的左心、动脉和动脉后循环，按式 1、3 将附加脉冲的流量从心室移入动脉，式 5 用容积守恒回算房压。第一阶段只有射血，第二阶段用式 10–11 初始化附加脉冲并减半动脉顺应性。[Physiowise 方法](https://doi.org/10.1145/3578556) · [Ursino 心室与瓣膜方程](https://doi.org/10.1152/ajpheart.1998.275.5.H1733)

三腔版本采用下列工程选择，可从代码逐项复核。

- 把图 5 的两个阻力作串联处理，以心室出口压力作为观测压力。当前方程只能辨识两个阻力之和。固定原 Ursino 左房顺应性 19.23 mL/mmHg 作为合并回流腔顺应性。它与论文表 1 初始容积 5300 mL、心室容积 225 mL、出口压力 30 mmHg 一起代入式 5，得到约 263.5 mmHg 的初始房压。这一取值暴露了从完整循环移用参数到合并腔的压力尺度问题。
- 第一阶段估计收缩期占比、动脉顺应性、串联总阻力及总容积，第二阶段只估计附加脉冲的相位、宽度和幅度。采用有界最小二乘、先验偏移惩罚及精确单向阀分段函数。本文版本省略 Mayer 波拟合，平滑窗口约 30 ms。用原采样轴和不大于 0.5 ms 的中点积分步长，重复三搏直到首末压力、容积差分别小于 0.05 mmHg、0.05 mL，最多 13 遍。与原文的平滑阀函数、连续灵敏度和优化器存在差别。[三腔实现](pw_closed_loop.py)
- 第一阶段的压力 RMSE 若达到或超过常数均值预测，就停止。第二阶段要求同时优于第一阶段射血模型及减半顺应性后的零附加脉冲模型，之后才检查模型谷和实测谷。未平移压力基线，也未依据测得的 DN 位置调参。每个未给点的窗口保留原因，包括优化器状态及周期稳态标记。[拒判原因](validation/pw_three_beat_controls/reasons.csv)

三腔版本在这批 844 个窗口均未给出通过条件的 DN。MGH043 的 18 个主比较窗口都在第一阶段停止，其压力 RMSE 中位约 98 mmHg，同窗常数均值预测约 22 mmHg。该失败针对这组参数、回流腔和求解实现。原论文作者的性能结果不能移用到本项目。固定示例取各组 20 Hz、无额外预热的第一个可用三搏窗。[停泵实测与重建](validation/pw_three_beat_controls/mgh043.png) · [启泵实测与重建](validation/pw_three_beat_controls/iabp_frame_20260904_111614.png) · [原始逐搏简化版](validation/wk_dn_reproduction/offline.csv)

研究变体可以从普通 CSV/WFDB 入口运行。复跑比较时使用新的输出目录。指定 BIN 源目录时只向解析器选择 W84。

```powershell
python detect_dn.py pressure.csv --fs 1000 --min-cycle-ms 333.3333333333333 --resistance feedback --events result.csv
python -B replay_wk_research.py --mgh W:/DataSampleBase/mgh_iabp.zip --pump-bins W:/DataSampleBase/assisted_data --parser-dir "C:/Users/Administrator/.codex/skills/iabp-bin-parser/scripts" --protocol "E:/IABP-UI_V2.0/MVVM修改/sdk/v7.0.14/docs/V2.1_202609_IABP报文协议.xlsx" --out validation/my_pressure_replay
python -B replay_pw_closed.py --mgh W:/DataSampleBase/mgh_iabp.zip --comparison validation/my_pressure_replay --out validation/my_three_beat
```

[运行输入与代码指纹](validation/wk_dn_confirmed/run.json) · [闭环与简化模型同窗回放指纹](validation/pw_three_beat_controls/run.json) · [停泵波形](validation/wk_dn_confirmed/mgh043.png) · [只含压力的启泵波形](validation/wk_dn_confirmed/iabp_frame_20260904_111614.png)

## 历史 PythonWeb 对照与输入滤波

本节保留最初试验的记录。其中四个启泵 BIN 的带位点结果已撤回，不参与当前比较。

新增六篇研究的原文方法、适用数据与 DN 对照顺序见[后续 WK 研究分析](WAVE与WKflow文献调研.html#followup)。[基线快照](对照基线/WK3_20261201.zip)保留本轮分析前的检测器、回放代码及结果。[逐项核对记录](对照基线/核对记录.json)包含快照指纹和 16 次等价参数缩放回放结果。

同一条压力先按原采样率做二阶 20 Hz 单向 Butterworth 低通，再分别送入 PythonWeb 和本项目检测器。初始状态取当前输入的第一个压力值。用原始输入另跑一次作对照。所有点位沿用原始样本轴，充放气状态独立从帧内读取。截止频率固定，未按输出结果调整门限或补偿相移。

| 数据 | 判定依据与范围 | PythonWeb DN，原始 → 滤波 | WK DN，原始 → 滤波 |
|---|---|---:|---:|
| MGH043 | 病历记载 22 分钟停泵、23 分钟开泵，取 22:18–22:54 | 40 → 40 | 62 → 61 |
| MGH055，补充观察 | 17 分钟停泵记载，取 17:18–17:54，波形仍可见显著双峰，缺逐帧状态 | 61 → 61 | 120 → 120 |
| assisted_data 四个 BIN | 121,808 帧全部启泵，125 个充气边沿、125 个放气边沿 | 2 → 2 | 299 → 298 |

MGH 两法独立处理同一批 6 秒窗。在停泵与复泵均有病历记载的 MGH043，滤波后 32 个完整 R–R 中，IEM 有 27 个恰报一点、3 个多点、2 个空缺。WK 有 12 个恰报一点、20 个多点。另一次两法共用 12 秒历史的试验单独保存在汇总中。原始输入有一个带历史的窗口在 PythonWeb 的 SQI 内出现空序列异常，逐窗表保留错误。[原始压力逐窗对照](validation/pythonweb/comparison.html) · [滤后压力逐窗对照](validation/pythonweb_lp20/comparison.html)

四个 BIN 逐帧通过帧首尾校验。用 2026 年 9 月 V2.1 协议解读，本批 W84 原始值除以 128 得到 mmHg，各文件压力极值与 W269/W270 整数回读相符。W238 和 W239 的 0→1 分别给出充气和放气，文件起点原有电平不补为边沿。用本地 Django 测试客户端向 `/abp_detect`、`/timing_detect` 同时提供两组采样点，各文件分别从头到尾调用一次。前者的 `flag_bump` 都为真，后者共返回 124 条辅助周期时序判断。无反搏 IEM 取 SYS 后首个达到 0.015 突出度的负残差谷；有反搏 IEM 先用充放气点排除附近峰谷，再在保留的 SYS 到后续 DIA 之间取突出度达到 0.005 的首个残差谷。WK 使用因果的模型流量负谷，单独输出本搏 20% 下降穿越提示。

四个 BIN 经滤波后，30–100 Hz 频带功率保留 6.2%–9.2%。以 ±50 ms 单调一对一配对，298 个 WK DN 和 300 个 WK 提前提示均较原始输入中位推迟 11 ms。PythonWeb 的两个 DN 各推迟 11 和 12 ms。缺少独立 DN 标注，报点数量与位置变化不能给出准确率。[滤波前后局部波形](validation/assisted_lp20/filter_detail.png) · [全部文件波形](validation/assisted_lp20/pressure_and_balloon.png) · [比较明细](validation/assisted_lp20/filter_effect.csv) · [接口返回及协议指纹](validation/assisted_lp20/responses.json)

复跑使用已安装 PythonWeb 依赖的本地环境。原始输入用 `--input-lowpass 0`，滤波用 `--input-lowpass 20`，两次使用不同的输出目录。滤波版每个 BIN 同时导出一个 NPZ，包含原压、滤后压力、采样率与充放气位点。

```powershell
python -B compare_pythonweb.py W:/DataSampleBase/mgh_iabp.zip --pythonweb E:/iabp/PythonWeb --input-lowpass 20 --out validation/pythonweb_lp20
```

## 运行

在本目录执行。已测环境为 Windows、Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、pandas 2.2.3、WFDB 4.3.1、Matplotlib 3.10.0。

```powershell
python -m pip install -r requirements.txt
python detect_dn.py --help
python replay_mgh.py "W:\DataSampleBase\mgh_iabp.zip" --out validation
```

自有 CSV 默认读取 `pressure_mmhg` 列，每行一个样本。输入必须保留采样时间轴；丢失的样本用 NaN 占位。以下命令中的 250 Hz 和通道名需与记录一致。WFDB 输入从头文件读取采样率、物理标定和单位。

```powershell
python detect_dn.py pressure.csv --fs 250 --events events.csv --trace trace.csv
python detect_dn.py pressure.csv --fs 250 --channel abp --cycle-column native_trigger --events gated.csv
python detect_dn.py recording.hea --channel ART --events events.csv
```

`--cycle-column` 用于同时间轴的 0/1 脉冲，1 表示在该样本时刻已收到一个新的原生心搏标记。每次标记后最多接受一次压力上升支。外部标记缺失或延迟会改变结果。研究回放中用已有心搏标注运行这个接口，在线使用时应传入标记实际到达的样本位置。

流式调用示例：

```python
from wave_dn import Config, Detector

detector = Detector(Config(fs=250))
for pressure_mmhg in pressure_stream:  # 按采集顺序逐点提供压力
    for event in detector.step(pressure_mmhg):
        print(event.kind, event.beat, event.sample, event.emitted_sample)
for event in detector.finish():
    print(event)
```

批量调用 `detector.process(array)` 返回滤后压力、估算流量、本样本使用的外周阻力及事件。样本编号从 0 起。逐点接口在收到判定所需的最后一个样本时返回事件。批量接口在整块返回时交付，CSV 的 `emitted_s` 是算法在输入时间轴上的最早可用时间；采集、缓冲和通信延迟需要另外计时。

| 事件 | 如何解释 |
|---|---|
| `upstroke` | `sample` 是压力上升支起点，`emitted_sample` 是见到峰后下降并确认门限的时间。 |
| `prediction` | 估算流量下降穿越当前已见流量峰值的指定比例，表示“DN 将至”。输出该次穿越时间，未假设固定的未来 DN 时间。 |
| `dn` | `sample` 标在负谷底，`emitted_sample` 是看到后续回升的时间。这两个位置也可标回原压力波形。 |
| `no_dn` | 已接受上升支，但序列在确认负谷前遇到新上升支、新心搏、信号中断或记录末端，具体原因在 `reason`。 |
| `rp_update_skipped` | 拟更新的阻力非正或非有限，继续使用上一有效值。该搏的预测和检测仍保留，可按搏号关联审查。 |

## 从论文到代码

- **公开模型。** 线性三元模型采用人体试验的 Z₀ = 0.061 mmHg·s/mL、C = 1.99 mL/mmHg。按三阶 15 Hz Butterworth 单向低通处理压力，用双线性变换递推流量。外周阻力更新采用 Rₚ ← Rₚ + 0.04 q_ED，q_ED 取获认可上升支起点的估算流量。默认相邻局部低点至高点的压力升幅须超过 15 mmHg。[Hoeksel 等，式 1–4](https://pure.tue.nl/ws/files/1517088/Metis123354.pdf)
- **搏内预测。** 流量峰只使用当前已经收到的样本。默认下降穿越比例为 0.20，可用 `--fraction 0.4` 或 `--fraction 0` 对照。配置 `--gate relative` 将压力门限改为上一获认可上升支升幅的 15%，对应研究平台描述的相对脉压门限。上升支获认可前已经错过的穿越不会被回填为预测。[Donelli 等，方法与表 3](https://www.academia.edu/95895035/Performance_of_a_Real_Time_Dicrotic_Notch_Detection_and_Prediction_Algorithm_in_Arrhythmic_Human_Aortic_Pressure_Signals) · [Schreuder 等，方法与表 1](https://www.annalsthoracicsurgery.org/article/S0003497504016418/pdf)
- **工程选择。** 初始 Rₚ 取 1.0 mmHg·s/mL，初始流量取 0，滤波器从首样本对应的稳态启动。新阻力从下一采样步生效。相对门限首搏用 15 mmHg；平台状负谷取首次到达最低值的样本，等后续上升再确认。非有限压力会终止当前候选并重置动态状态。外部标记分搏是单独的对照模式。这些选择对所有窗口一致。

## 核对过的公开代码

检索覆盖不限定语言的 GitHub 仓库与 README、论文关联资料和 PhysioNet。以 Hoeksel、Donelli、WAVE、WKflow、IABP、Windkessel 和 dicrotic notch 等词交叉核对。本次可检查的仓库里，尚未找到同时实现“由压力逆推流量、转负后首谷、本搏下降比例提示”这三个环节的版本。因此检测器按论文独立编写。相关源码的作用如下。

| 项目 | 本项目如何使用该参考 |
|---|---|
| [PulseAnalyse，MATLAB](https://github.com/peterhcharlton/pulse-analyse/blob/master/pulse-analyse_v.1.2beta/PulseAnalyse.m) · [abpwaveforms，R/C++](https://github.com/rwandarwacu1/abpwaveforms) | 核对已有脉搏波特征提取和重搏切迹定位的范围。 |
| [mover-notch-baseline，Python](https://github.com/wilsonwzp17/mover-notch-baseline/blob/main/movernotch/detect.py) | 核对压力二阶导数基线的取点和滤波。其离线滤波及整段峰值搜索不满足本项目的提前发报要求。 |
| [WindkesselIdentification.jl，Julia](https://github.com/hpigot/WindkesselIdentification.jl) | 核对从流量正向模拟压力与模型参数辨识的方向。数值测试采用独立正向模拟产生压力，再检验逆算结果。 |
| [PhysioNet CO 算法集合，MATLAB](https://physionet.org/content/cardiac-output/1.0.0/code/) | 核对压力轮廓法的公开实现范围，所列评价目标为心输出量。 |

## 固定窗口回放

使用本地 `mgh_iabp.zip` 自带的 27 个预选窗口。纳入 15 条记录的 25 个窗口，每窗 6 s，共 150 s、54,000 个有效压力样本，每窗另取紧邻其前的 12 s 单次预热。MGH043 沿用包内绘图程序指定的 `Pressure 3`，头文件以 mmHg 标定。MGH206 的 2 个窗口有四路同名 Pressure，头文件缺少明确压力单位，保留在排除明细中。不同记录的 ART 可来自不同测点。[数据集出处](https://physionet.org/content/mghdb/1.0.0/) · [逐窗口统计](validation/windows.csv) · [逐事件明细](validation/events.csv)

| 全部纳入窗口 | 纯压力分搏 | 已有心搏标注分搏 |
|---|---:|---:|
| 获认可的压力上升支 | 396 | 224 |
| 提前标记 / DN 候选 | 390 / 383 | 221 / 214 |
| 同时产生两种事件 | 383 | 214 |
| 新事件打断、未确认 DN / 窗口末仍未确认 | 6 / 7 | 6 / 4 |
| 跳过的阻力更新 / 尝试更新数 | 342 / 396 | 193 / 224 |
| 完整标注 R–R 区间内，0 / 1 / 多个 DN 候选 | 0 / 67 / 130 | 6 / 191 / 0 |
| 提前标记至同搏模型负谷的中位间隔［四分位区间］ | 66.7［58.3, 86.1］ms | 63.9［55.6, 68.8］ms |

上升支按确认时间落入窗口计数。R–R 统计只取两端标注都在窗口内且压力连续的区间，共 197 个。MGH057 的预选窗口没有可计数的完整标注区间，仍保留压力回放结果。时间差以负谷的特征时间减去提前标记的发报样本时间计算，只统计同搏有配对的事件。

**结果的含义。** 纯压力模式在 130/197 个完整区间内给出多个 DN 候选，显示 IABP 波形中第二个压力上升支足以造成重复分搏。使用标注开启心搏搜索后，算法结构限制了一搏能报的次数；191 个区间恰有一个候选，只能验证报点数量。两种模式均频繁遇到非正的外周阻力更新，不能据此认为辅助状态下阻力已可靠辨识。本次真实窗口没有独立的逐搏 DN 或瓣关闭时刻；真实定位误差、灵敏度、阳性预测值和相对瓣关闭的提前量均待验证。

![MGH014 固定窗口的压力与估算流量，三角形为提前标记，圆点为 DN 候选](validation/mgh014.png)

## 数值与接口测试

```powershell
python -m pip install pytest
python -m pytest -q
```

已通过 13 项测试，覆盖独立双线性滤波器对照、已知输入流量的正向压力模拟、逐点与分块一致性、截断输入的因果性、0%/20%/40% 穿越、失去外部心搏标记、信号缺口、旧 WFDB 212 标定与 CSV 命令行等。合成测试使用固定阻力，给定真实流量谷底在搏内 340 ms。100、250、360 Hz 三种采样率下，稳定周期的 20% 提示分别比给定谷底早 50.0、52.0、51.1 ms，检测谷底分别晚 20.0、20.0、21.1 ms。这检验了数值和时间戳，不能替代真实压力的独立标注。

## 许可

本项目采用 PolyForm Noncommercial 1.0.0（SPDX 标识符：`PolyForm-Noncommercial-1.0.0`）授权。他人可以出于非商业目的查看、使用和修改本项目，但不允许商业使用，也不允许商业分发。完整条款见 [LICENSE](LICENSE)。
