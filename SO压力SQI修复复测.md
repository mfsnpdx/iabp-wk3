# SO 压力 SQI 修复与复测

2026 年 12 月 12 日 · WK3 本地回放 · [原异常定位](SO压力SQI异常定位.md) · [原始对照](WK3压力位点对照.md) · [170 窗逐例结果](validation/pressure_sqi_retest/recovered_170.csv)

**原生端原有 170 个异常窗口全部恢复计算。** 6,400 点的原生端原成功 5,029 窗和 PythonWeb 原成功 5,040 窗，逐窗复核 SQI 四位小数均值和两条路径返回的所有位点，均与修复前一致。建议保留这版最小修复。近乎平直的波形仍可能得到高分，不能凭回放恢复就判定位点有效。

## 修了什么

- [C++ 补丁](sqi_fix/abp_sqi.patch) 和 [Python 补丁](sqi_fix/unified_sqi.patch) 在求谷前先检查精定位后的区间。第一后续峰早于主峰、第二后续峰早于求谷起点，以及备用差分不足两个样本时，该段记 0 分，保留在均值分母里。其余分段继续原评分流程。没有交换峰位、插值造点或捕获全部异常。
- 去重后不足两个分界点时返回零分。Python 端另处理主峰位于第 0 点时的空切片、备用肩峰越界，并以 −1 标记区间错误时缺失的段内位点。该标记只用于 SQI 内部输出。未按 SQI 分段的序号删改 DN。
- Python 模板第 9、10 列权重为零，部分模板标准差也为零。跳过无效除法，积分优先调用可用的 `np.trapezoid`。与增加这两项处理前的修复版本逐行对照，除警告外两路 10,398 行回放结果相同。原有 7 层小波分解的边界效应提示仍在，默认版有 4,391 窗出现该提示。改分解层数会影响评分特征，本次保留原设置。
- 修复在 WK3 的可重建源码副本上实际编译运行。[C++ 实测源码](validation/pressure_sqi_retest/src/SO/components/local_algorithm/native/abp_sqi.cpp) 和 [Python 实测源码](validation/pressure_sqi_retest/src/PythonWeb/unified_sqi.py) 对应 6,400 点。外部 SO、PythonWeb、原始数据库、旧回放结果和 WK3 检测器均未改动。

## 6,400 点同窗回归

对原 5,199 个窗口按 SHA-256 核对输入、模型与基线，按原始文件指纹从 SO 提交 `6c32a48f` 和本机匹配文件重建。Windows x64 MSVC 运行原生 Legacy IEM 与 Analysis 预处理、解码。U-TCN 使用原权重在 CPU 前向推理。PythonWeb 直接调用两条函数路径。每窗 1 kHz、6.4 秒、mmHg × 128，不提供充放气标记。

| 实现 | SQI 异常窗 | 原成功窗评分变化 | 原成功窗任一位点变化 | 恢复窗 SQI ≥ 0.5 | 恢复窗有 Legacy DN | 恢复窗有 Analysis DN |
|---|---:|---:|---:|---:|---:|---:|
| 原生 C++ | 170 → 0 | 0 / 5,029 | 0 / 5,029 | 166 | 168 | 163 |
| PythonWeb | 159 → 0 | 0 / 5,040 | 0 / 5,040 | 155 | 158 | 152 |

窗口数按每种实现去重。原生和 Web 原来有 141 个失败窗重叠。成功计算包括合法的空位点结果。原生端 170 窗中，要求同时有 DN 且均分达到 0.5 时，Legacy 有 164 窗，Analysis 有 160 窗。两路候选仍需各自的后续判断。

[回归测试](test_sqi_repair.py) 在实际 C++ 评分路径逐段检查 170 窗中的 210 个既有异常分段，全部保持原分界、保留分母并得到 0 分。5,199 个均值全部与上次独立诊断的逐段计零结果吻合。原来三类首发异常分别为 93、56、21 窗，均未再次抛错。

[逐组统计](validation/pressure_sqi_retest/sqi_summary.csv) · [两端差异](validation/pressure_sqi_retest/parity_summary.csv) · [逐窗检查](validation/pressure_sqi_retest/window_checks.csv) · [逐搏变化](validation/pressure_sqi_retest/cycle_summary.csv)

### 对上次 WK3 对照的影响

使用原有完整区间和分母，失败窗原来按零个候选统计。表中评估原生端原始候选，未加入额外 SQI 门槛。

| 统计项 | Legacy 修复前 → 后 | Analysis 修复前 → 后 |
|---|---:|---:|
| 模拟 PN，5,030 个完整峰间恰报一点且距参考 ≤ 50 ms | 23 → 32，0.46% → 0.64% | 1,692 → 2,284，33.64% → 45.41% |
| 筛选后 MGH，19,191 个完整 R–R 恰报一点 | 17,166 → 17,214，89.45% → 89.70% | 17,865 → 17,909，93.09% → 93.32% |
| 其中 IABP 相关 3,378 个 R–R 恰报一点 | 2,823 → 2,823，83.57% | 2,766 → 2,766，81.88% |

PN 中有 118 个窗口原先异常，修复后新增输出解释了模拟组提升。原成功窗的位点没有移动。IABP 相关筛选组原有 WK3 单点率为 93.81%，三者在该组的排序保持不变。R–R 单点率无法证明 DN 定位正确。病历中提及 IABP 的记录缺少逐窗泵状态确认。

## 5,000 点当前 SO 工作树复测

当前 SO 工作树采用 100 个 50 点的数据包。用每个原窗口的前 5,000 个协议样本，先单独核对原生 SQI，再按 50 点高频反转检查、625 点有效模型输入补齐至 1,024 点、解码前裁掉补齐部分的流程回放两路。无数据包被替换。新旧回放源码副本之间只有两个 SQI 文件不同，原生端两路均值和错误状态逐窗吻合独立 SQI 结果。

| 实现 | 异常窗 | 原成功窗均值和位点保持一致 | 恢复窗 SQI ≥ 0.5 | 恢复窗有 Legacy DN | 恢复窗有 Analysis DN |
|---|---:|---:|---:|---:|---:|
| 原生 C++ | 132 → 0 | 5,067 / 5,067 | 129 | 131 | 127 |
| PythonWeb | 123 → 0 | 5,076 / 5,076 | 120 | 122 | 119 |

原生端原成功窗的逐段评分数组也完全相同。恢复的 132 窗中有 10 窗全幅小于 1 mmHg，其中 8 窗达到 0.5。恢复后两端 1,474 窗均值有差异，其中仅 `mgh004_79207` 分处 0.5 两侧，原生 0.4706、Web 0.5294，全幅 0.5 mmHg。跨实现 DN 对照中 Analysis 全同，Legacy 有 29 窗不同。

原生端两种窗长的异常有 130 个窗口编号重叠，40 个仅出现在 6,400 点，2 个仅出现在 5,000 点。两组不能相加。5 秒裁剪保留原起点，未按新的窗口步长重切数据库。

[两路复测汇总](validation/pressure_sqi_retest/5000/route_summary.csv) · [原生逐段对比](validation/pressure_sqi_retest/5000/windows.csv) · [两路修复后逐窗结果](validation/pressure_sqi_retest/5000/new/routes.csv) · [当前窗长实测源码](validation/pressure_sqi_retest/5000/new/SO/components/local_algorithm/native/abp_sqi.cpp)

## 残留风险

**默认修复没有变更 SO 质量阈值或选源规则。** 170 个恢复窗中，14 个整窗最大值减最小值小于 1 mmHg，其中 11 个 SQI ≥ 0.5。例 `mgh073_233280` 全幅 0.34375 mmHg，均值 0.5000，Legacy 返回 12 个 DN，Analysis 返回 0 个。全部 5,199 窗中有 264 窗低于该幅度，修复前已有 120 窗达到 0.5，修复后达 131 窗。35 个完全恒值窗均保持零分。

沿用 WK3 原有工程筛选条件，压力第 5 和 95 百分位均在 20–250 mmHg 内、两者相差至少 10 mmHg。170 窗中有 151 个同时通过此筛选与 0.5 的比较，再要求有 DN 时 Legacy 150 窗、Analysis 151 窗。这个筛选只写入复核表，没有写入通用 SQI 源码。1 mmHg 仅用于分组。原代码快速检查失败可返回 1.0，而窗口均值比较门槛为 0.5，仍需另外验证评分语义和弱波选源。

**两端一致性与旧评分兼容性分开核对。** 默认版在 5,199 窗上有 1,775 个均值不同，其中 2 个位于 0.5 两侧，分别为 `mgh057_1254194`、`mgh133_1535262`，全幅均小于 1 mmHg。Analysis 的 DN 两端逐窗相同，Legacy 有 32 窗不同，和原来一致。

额外验证了[实验补丁](sqi_fix/aligned/)，利用差分求和等于两端相减统一过零计算，并排除原主峰转折再次被选中。[实验结果](validation/pressure_sqi_retest/aligned/parity_summary.csv) 中两端 5,199 窗 SQI 均值全等，但原生端 3,284 个原成功窗均值改变，1 窗跌破 0.5。Web 有 3,207 窗均值改变，2 窗跌破 0.5。5,000 点原生端也有 3,083 个旧均值改变。该方案仅作对照，默认不启用。

## 本机复跑

需保留原回放输入及清单、上次异常诊断文件、本机 SO 源码和 Git 对象、PythonWeb 与模型、MSVC 和原 Python 环境。结果另存 `validation/pressure_sqi_retest/`。该目录按仓库现有规则不纳入 Git。本机测试 58 项通过，其中 4 项出现原有小波边界提示。

```powershell
python -B retest_so_sqi.py
python -B retest_sqi_5000.py
python -B retest_routes_5000.py
python -B verify_sqi_repair.py
python -B -m pytest -q
```

对照实验分别给 `retest_so_sqi.py`、`retest_sqi_5000.py` 和 `verify_sqi_repair.py` 增加 `--aligned`，结果写入单独的 `aligned/` 子目录。未在 ARM64、RKNN、采集设备或完整控制链路上验证。
