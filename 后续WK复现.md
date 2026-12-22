# 后续 Windkessel 研究的 Python 复现与 DN 对照

2026-12-02。**定位 DN 时，固定二元 WK 是这轮最值得与原三元 WK 并列保留的方法。提前预测仍没有一个通过现有资料验证的赢家。** 二元法把压力下降速度直接映射到流量，三元法加入近端特征阻抗后，逆算对快速变化的响应更缓。在同一段压力上，二者可以每搏都报一点，却相差数十至数百毫秒。后续论文中若干方法解决的是用流量估血压、估计血管参数或整搏 CO，这些试验采用各自原定的输出指标。

## 压力定位和提前预测

### 本地记录

沿用冻结窗口，原压和额外 20 Hz 单向低通、零历史和 12 秒历史分别导出。下表取额外 20 Hz、零历史、内部 15 Hz 因果低通。固定二元与固定三元共用 333.3 ms 最短压力起点间隔、相同的正向压力升幅判定、20% 提示及负谷判定；Jansen 共用相同的压力起点，在下一搏起点确认后回算本搏。R–R 注释只用于下表计数。

| 记录与条件 | 固定二元 WK | 固定三元 WK | Jansen 同搏非线性 |
|---|---:|---:|---:|
| MGH043 明确停泵，32 个完整 R–R，零点 / 一点 / 多点 | 0 / 30 / 2 | 0 / 30 / 2 | 2 / 30 / 0 |
| MGH055 单侧停泵记录，56 个完整 R–R，同上 | 0 / 56 / 0 | 0 / 53 / 3 | 2 / 51 / 3 |
| 四个启泵 BIN 全记录，候选总数 | 177 | 177 | 人口学输入缺失 |

MGH043 中二元、三元都只报一点的有 28 搏。二元相对三元的中位移动为 **−80.6 ms**，四分位范围 −93.8 至 −59.0 ms。同样在 28 个 Jansen、三元均唯一的区间内，Jansen 相对三元的中位移动为 +1.4 ms，极值从 −266.7 至 +530.6 ms。相同的计数会同时掩盖两个问题：一个模型可能选中更早的谷，也可能把同一个候选分配到相邻 R–R。两套方法均唯一的区间随方法组合而变。历史 PythonWeb Legacy IEM 在相同主条件的计数为 2 / 27 / 3。以上记录缺逐搏独立 DN；启泵比较只取已核对的 W84 压力及采样率。[同搏点位明细](validation/paper_comparison/local_rr_pairs.csv) · [二元与三元逐窗结果](validation/local_wk2/windows.csv) · [历史 IEM](validation/pythonweb_lp20/comparison.html)

![同一停泵压力及两种逆算流量](validation/local_wk2/mgh043.png)

### 压力质量能说明多少 DN 定位问题

**2026-12-02 调研。** Okeke 等公开了逐搏有创动脉压伪影识别模型 OkekeClean。作者从 7 个中心、63 名心脏骤停复苏后 ICU 患者的 5,707 小时记录中获得 10,005 个标注搏。公开 Python 包将 125 Hz 压力切为完整心搏，每搏转为一张灰度图，输出伪影概率。在作者的留出测试集上，集成模型的 AUROC 为 0.958，伪影灵敏度为 95.2%，特异度为 73.0%。单独使用浅层微调的 EfficientNet-B0，灵敏度为 79.9%，特异度为 93.9%。这些是伪影标签的指标。论文和模型卡未给出 IABP 辅助搏的单独结果，也没有报告 DN 定位误差。按公开接口推断，当前搏的完整评分要等到该搏结束，能用于回顾性筛查，提前预测时只能引用当时已经获得的信息。[原始论文](https://doi.org/10.1016/j.bspc.2026.110434) · [Python 推理代码](https://github.com/moberg-analytics/oss-models/tree/main/packages/okekeclean) · [权重和分类阈值](https://huggingface.co/moberg-analytics/okekeclean-abp)

另一个值得区分的现象是**压力仍然有清楚的搏动，但收缩末期的局部切迹变浅或消失**。2024 年一项冠脉导管检查会议研究用 761 条主动脉压记录评估阻尼，作者将 DN 消失列为导管过深嵌入冠脉开口时的早期形态变化。这个病因及其评级适用于该研究场景。2025 年 Pal 等的 IEM 地标研究验证定位时，抽取了全部地标可见的 10,000 个 4 秒 ABP 窗。该结果能说明切迹可见时的定位表现。对反搏增强波遮盖 DN 的情形，仍缺独立标注验证。[导管阻尼研究摘要](https://doi.org/10.1093/eurheartj/ehae666.2330) · [IEM 研究的方法](https://www.nature.com/articles/s44325-025-00096-0) · [IABP 反搏压力与逆算流量示例](https://pmc.ncbi.nlm.nih.gov/articles/PMC7080671/)

**本地核对。** PythonWeb 从每搏形态特征算分，再给出窗均值。两组充放气点均有输入时，现有接口跳过此评分并返回空列表及均值 0。MGH043 停泵段的 6 个无历史、外层 20 Hz 低通窗口，窗均 SQI 范围为 1.8445–2.7862。在分数最高的窗口（起始样本 486000，360 Hz），固定二元和三元 WK 在 6 个 R–R 中都只给出一个 DN，两法相差的绝对值为 52.8–291.7 ms，中位数为 86.1 ms。这是同搏算法分歧，记录缺少独立 DN 标注，无法据此判断哪一点正确。[PythonWeb 评分入口](E:/iabp/PythonWeb/my_django_server/abp_model.py:310) · [窗口得分](validation/pythonweb_lp20/windows.csv) · [逐搏点位差](validation/paper_comparison/local_rr_pairs.csv)

建议将现有 PythonWeb SQI、固定公开权重的伪影概率与人工对收缩末段 DN 可见性的判断并列比较（可定位、不确定、不可见）。对有人工参考的搏，按保留比例比较定位绝对误差。对不可见搏，统计仍然报点的比例。提前预测另记实际提示时刻及其距参考 DN 的提前量。停泵与启泵分别统计，启泵 BIN 的充放气时标不作为参照。这是本项目的验证建议，以上本地数字仅来自既有回放。

#### OkekeClean 公开权重本地回放

用作者的 Python 包 1.1.0 和两个 SHA-256 已核对的 ABP 权重做 CPU 推理。集成版伪影阈值为 0.184，EfficientNet-B0 为 0.04994076，均为作者配置。MGH 使用与 PythonWeb 相同的六个连续 6 秒窗，每个窗口独立给分。四个启泵 BIN 使用按 2026 年 9 月 V2.1 协议已校验的 W84 压力缓存，每个文件一次给分。主结果均先用已有的 20 Hz 单向低通，再用多相抗混叠滤波重采样至 125 Hz。启泵输入只有压力。作者以低谷切分，最小谷间距为 58 个模型采样点，每段单独缩放到 224 × 224 图像。下表的分母为完成切分的谷间区段，独立心搏数可能不同。首尾未切分部分单列到覆盖率。

| 20 Hz 主输入 | 已评分段数 | 集成版判伪影 | B0 判伪影 | 评分时间覆盖 |
|---|---:|---:|---:|---:|
| MGH043 明确停泵段 | 36 | 36 | 36 | 88.8% |
| MGH055 仅有停泵记录 | 51 | 51 | 51 | 88.6% |
| 四个启泵 BIN 合计 | 173 | 173 | 169 | 97.6% |

集成版在三个组都没有保留任何已评分段。去掉额外的 20 Hz 低通，集成版仍标记 260/260 段，B0 标记 254/260 段（有额外低通时 256/260）。将两条 MGH 的原始样本各自连续输入 36 秒，20 Hz 滤波和模型分段都不在 6 秒边界重启，分段数量从 36、51 增至 38、56。两种模型仍标记全部 94 段。上述各配置使用相同记录，分母不能相加。[逐记录汇总](validation/okekeclean/summary.csv) · [连续输入复核](validation/okekeclean/continuous_mgh.csv)

MGH043 的六窗 PythonWeb SQI 为 1.8445–2.7862。固定 WK2 与 WK3 都恰报一个 DN 的 28 个 R–R 中，全部 WK3 候选落在两模型判作伪影的区段。按任一默认阈值筛选后，这 28 个区间的定位误差都无从比较。启泵 B0 保留的 4 段全部来自文件尾号 112258，起点依次为 2.072、5.296、24.656、25.736 秒。集成版对这四段均判伪影。示例中 2.072–2.600 秒的反搏记录区段有清楚的上升支和峰后小凹陷，集成版与 B0 的伪影概率分别为 0.411、0.038。这些判断尚缺本地独立伪影与 DN 标签。[逐段概率与点数](validation/okekeclean/segments.csv) · [窗口与现有 SQI](validation/okekeclean/windows.csv) · [R–R 与 DN 分歧](validation/okekeclean/rr.csv)

![左侧为原始与滤后压力及两种 WK 候选，右侧为黄色区段实际送入网络的图像](validation/okekeclean/model_inputs.png)

环境与源数据沿用本地项目，权重存放在 `author_sources/okekeclean-abp`。复跑命令为 `.okeke-env/Scripts/python.exe replay_okekeclean.py --mgh "E:/iabp/iabp report/datasets/mgh_iabp.zip"`。[回放入口](replay_okekeclean.py) · [软件版本、权重摘要与默认参数](validation/okekeclean/run.json) · [六条记录波形](validation/okekeclean/waveforms.png)

#### 常规桡动脉压的独立对照

VitalDB 中 53 名成人符合预定入选条件：择期肝或肾供者手术、ASA I、术前窦性心律、无高血压及糖尿病病史，有单根桡动脉置管记录及 SNUADC/ART 轨道，术程至少 15 分钟。按病例号排序、每名供者只取一次，取前 12 名。每人固定取手术开始后第 5 和第 10 分钟各 36 秒。病例 1539 的两个固定窗全缺测，原样记录，最终 11 人 22 窗共 792 秒。该组来自独立常规手术桡动脉监测，数据库缺逐搏泵状态和人工质量标签。没有用 OkekeClean 的返回值挑选病例或窗口。[VitalDB 原始研究](https://www.nature.com/articles/s41597-022-01411-5) · [数据接口](https://vitaldb.net/docs/?documentId=API%2FWeb_API_OpenDataset.md) · [队列和源轨道](validation/vitaldb_controls/cohort.csv)

全部可用窗符合本轮预定的规则形态描述。对 20 Hz 压力，用突出度至少 20 mmHg、最小峰距 320 ms 定位主峰。逐窗要求收缩峰中位值 80–160 mmHg、峰间谷中位值 45–100 mmHg、心率 40–120 次/分、峰间期相对中位绝对偏差不超过 0.10、归一到相同长度的搏形与中位模板的相关系数中位值至少 0.90。实测收缩峰中位值范围 85–150 mmHg，舒张谷 53–90 mmHg，模板相关系数 0.935–0.999。规则描述压力和形态的重复性。DN 可见性和压力管道动态响应均无独立判读。

| 输入 | 评分段数 | 集成版判作伪影 | EfficientNet-B0 判作伪影 |
|---|---:|---:|---:|
| 500 Hz 原压经抗混叠重采样到 125 Hz | 848 | 704（83.0%） | 772（91.0%） |
| 相同原压额外做 20 Hz 单向低通，再重采样 | 848 | 494（58.3%） | 597（70.4%） |

两种输入各自按公开算法分段，段数相同不保证每个边界相同。20 Hz 主输入评分覆盖 772.872 秒（可用时长的 97.6%）。该条件下病例 1095 的 71 段全部被集成版标记，其收缩峰后可见重复出现的深谷和次峰。病例 1809 的 69 段全部被集成版保留，下降支的凹陷更浅。两例按集成版标记比例的两端选作展示，全组波形也已保留。PythonWeb 对相同滤后压力给出了全部 132 个 6 秒小窗的 SQI，各 36 秒窗口内的 SQI 中位数为 3.243–4.128。[窗口与 SQI](validation/vitaldb_controls/windows.csv) · [逐段概率](validation/vitaldb_controls/segments.csv) · [全部可用病例固定 5 秒波形](validation/vitaldb_controls/donors.png)

![两个评分极端病例的桡动脉压与 WK2、WK3 候选](validation/vitaldb_controls/case_contrast.png)

以相邻压力主峰分组，830 个完整区间中，WK2 与 WK3 各报一个 DN 的有 818 个。按 WK3 候选所在模型段对齐，集成版保留的 353 个区间内 WK2 相对 WK3 中位提前 144 ms，标记伪影的 464 个区间内提前 150 ms，另 1 个无评分覆盖。两法点位相差不超过 50 ms 的 69 个区间中，37 个被标记，32 个保留。由此可量化筛选对候选覆盖的影响。缺少独立 DN 参考点，无法据此判定定位误差或灵敏度。[同一压力峰间的 WK2、WK3、PythonWeb IEM 候选](validation/vitaldb_controls/dn_pairs.csv) · [复现代码](replay_vitaldb_controls.py)

复跑使用同一 OkekeClean 环境与权重，依次运行 `.okeke-env/Scripts/python.exe replay_vitaldb_controls.py --fetch` 与 `.okeke-env/Scripts/python.exe replay_vitaldb_controls.py`。取数阶段仅缓存选定的两段压力及病例、轨道索引。[复现参数](validation/vitaldb_controls/run.json)

#### 收缩末段 DN 可见性试验（2026-12-03）

**问题。** 给定一个已分出的脉搏，能否从实测波形上给重搏切迹画出一个可复核的时间区间？保留 WK2、WK3、IEM、PythonWeb 整搏 SQI 和 OkekeClean。新增的离线评分用当前搏的后续样本，可用于回看。这里评价的是外周波形地标，主动脉瓣关闭和实时提前量需要其他参照。

**固定的工程规则。** 收缩峰后从 40 ms 开始，最迟检查到峰后 450 ms、周期的 60% 或本搏末端（三者取早）。在 20 Hz 单向低通及约 9 ms 居中中值滤波两路上分别找最突出谷，检查其两侧起伏、近谷底区间宽度、两路时差及相隔至少 50 ms 的次强谷。清楚级要求两路突出度均至少为局部滤后极差的 5% 和噪声尺度的 3 倍，谷底宽度最多 60 ms，两路相差最多 25 ms，次强谷不超过主谷的 80%。噪声尺度取原波与中值滤波差的绝对值的第 90 百分位，设局部极差 1% 的下限。有谷且起伏达到噪声的 1.5 倍可保留为待复核候选，低于该水平或没有回升时不发出位置。连续分数是各条件离阈值的最小比值。各阈值为试验设定，未按病例或标注调参。[实现](dn_visibility.py)

**动脉压结果。** 采用既有 11 名桡动脉置管供者的 22 个可用窗口，另 2 个预定窗缺测。830 个完整峰间区段中清楚 533、不确定 155、无法定位 142。病例 1095 的 71 段全判清楚，1809 的 68 段全部无法定位。每窗固定抽第三个区间，由本次分析助手在隐藏病例号与所有模型输出的原始压力图上先读图，记录可见等级和可接受的谷底区间，再与模型对照。部分病例的其他波形在以往任务中看过，本轮读图没有临床专家复核。12 个读图清楚的区间中，算法判清楚 11 个，1 个降为不确定。8 个读图不确定的区间中有 3 个被算法判清楚。2 个读图无可辨谷的区间均未给位置。12 个清楚区间的宽度为 30–45 ms，局部法的 12 个候选均在区间内，WK3 的 9 个在内、另 3 个距边界 1–3 ms。落在区间内记为到区间距离 0，并非精确到毫秒。[读图输入 1](validation/dn_visibility/review_1.png) · [读图输入 2](validation/dn_visibility/review_2.png) · [读图记录及逐点差异](validation/dn_visibility/review_results.csv) · [全量逐搏结果](validation/dn_visibility/beats.csv)

在相同的 22 个抽样区间按各评分选前 11 个。局部评分选出的 11 个里面有 9 个读图清楚，PythonWeb SQI 为 6 个，OkekeClean 集成和 B0 各 4 个。此处比较可见性排序，各法保留组内清楚搏的 WK3 到参考区间的中位距离均为 0 ms。11 个受试者每人贡献两搏，这一小样本不能证明定位性能已经改善。[相同保留量对照](validation/dn_visibility/matched_coverage.csv) · [成功与误判示例](validation/dn_visibility/examples.png)

**PPG 独立检验。** 从 pyPPG 作者的公开归档读取 219 条指端 PPG，每名受试者一个预选搏，用 MG 标注的搏边界限定被测搏，收缩峰由信号确定。以归档两套 merged 文件中实际存在的 DN 记录为准，两人都有点 189、单人有点 28、均无点 2。参考位置取双人均值。原始输入沿用与压力相同的规则和 20 Hz 滤后比较支路。在 189 个双人有标注的搏中，清楚 3、不确定 1、未定位 185。3 个清楚点的绝对误差中位数为 10.7 ms。另将输入先按 pyPPG 默认滤波和波形平滑处理再跑原规则，在同样 189 搏中清楚 5、不确定 4、未定位 180，5 个清楚点包含一个 132.9 ms 偏差。原规则在 PPG 上覆盖率低。[双人标注与波形](https://zenodo.org/records/10523285) · [原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11003363/) · [作者预处理](https://pyppg.readthedocs.io/en/latest/_modules/pyPPG/preproc.html) · [逐搏对照](validation/dn_visibility/ppg_beats.csv)

观察上述拒判后，额外保留一个探索性肩部候选作为对照。在同一搜索范围内取预滤波 PPG 的二阶导数最强正局部峰，全部 219 搏都报点。在 189 个双人有标注搏上绝对误差中位数为 23.7 ms，108 个在 ±25 ms 内，178 个在 ±50 ms 内。其余 30 个双人参考不全的搏也全部报点，其中包括两人均未标记的 2 搏。这条支路只生成候选，缺少判定候选可信的依据。原档按高质量脉搏预选，少量无点样本也不足以估计真实拒判能力。[曲率候选逐搏结果](validation/dn_visibility/ppg_curvature.csv) · [PPG 波形示例](validation/dn_visibility/ppg_examples.png)

运行 `python replay_dn_visibility.py` 复算动脉压。PPG 数据使用 Zenodo 归档中的 `PPG-BP_annot.zip`，存放在 `author_sources/pyppg-benchmark/` 后运行 `python replay_ppg_visibility.py`。缺样、平线、只有肩部但没有回升的合成输入，以及时间基准、幅度尺度和谷底区间已做针对性测试。阻尼、仪器饱和与绝对测压准确性需要另行评估。[压力回放](replay_dn_visibility.py) · [PPG 回放](replay_ppg_visibility.py) · [测试](test_dn_visibility.py)

#### 已开启反搏时的成熟方案与公开边界

- **设备已经具备时机判断及质量不足提示。** Teleflex 的 AutoCAT 2 WAVE 规格说明把光纤主动脉压与 WAVE 流量时机模式关联。Getinge Cardiosave 指南分别展示未辅助收缩、辅助收缩、舒张增强及辅助舒张末压，波形质量差或增强不足可出现无法更新时机的提示。公开指南给出了可观察的现象和处理流程，未公开可在任意 W84 录波上逐搏复算的 SQI。[Teleflex 规格](https://www.teleflex.com/la/en/product-areas/interventional/cardiac-assist/autocat-2-series-iabp/EN_AutoCAT2-Wave-Product-Specification.pdf) · [Getinge 形态与报警](https://www.getinge.com/dam/hospital/documents/english/cardiosave_iabp_operation_-_quick_reference_guide-114970-en.pdf#page=39)
- **提前预测的临床证据来自专用测量与设备场景。** Schreuder 等在 27 名低射血分数心外科患者中试验同搏预测，1:4 辅助分析中充气相对 DN 的平均时差为 0.6 ± 5 ms，1:1 下 320 个心律失常搏中有 318 个被判正确辅助。Bakker 等在 60 名临床患者的 320 条 1:2 纸条上独立检查 AutoPilot，52 条（16%）出现超过研究判据的充气或放气定时偏差。前者按搏、后者按纸条，不能合并解释。[同搏临床试验](https://pubmed.ncbi.nlm.nih.gov/15734425/) · [AutoPilot 临床观察](https://doi.org/10.1177/0267659112450060)
- **回看已完成的辅助搏可以参考 WKflow。** Jansen 等在 12 名患者中用高保真主动脉压力和左室电导容积测量验证 SV。在搏末压力约束下更新外周阻力，从估算流量的峰后首谷取收缩末端。论文给出辅助与非辅助压力图，主要验证终点为 SV，未给出反搏 DN 逐点误差或波形质量分类准确率。[WKflow 原文与图 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7080671/)
- **将设备结果迁移到 W84 前需要明确压力来源。** 11 人同步记录研究发现，相对高保真主动脉根部压力，充气地标在 IABP 液腔压力平均晚 74 ± 29 ms，在桡动脉压平均晚 175 ± 50 ms。这是特定队列的充气地标时差，不应用作 DN 的固定补偿。当前启泵 BIN 的充放气标记继续排除。已有材料支持用压力和已有同步参考做离线形态、DN 位置及提示时间的验证，本次未找到只需通用压力、经过反搏专门外部验证、可直接采用的开源逐搏 DN 可信度评分。[同步压力研究](https://pubmed.ncbi.nlm.nih.gov/21883317/)

### 已知输入流量的外部模拟

Osman 仓库发布了 50 组、33,027 个独立分段心搏的压力、生成压力所用的流量、时间和二元模型参数。全部心搏都含可辨认的收缩峰后首个负流量谷。用其作参照，保持每搏 64 个原采样点，按给定周期计算采样率，冷启动一次；这项试验不考核跨搏分割。检测器的事件规则、顺应性 1.99、初始阻力 1.0 和原三元阻抗 0.061 均未按参考点调整。专门列出的已知参数对照额外读取模拟器的壁参数和本搏阻力。每搏允许一对一匹配一个参考，误差边界含恰好 50 ms，候选特征时间和实际确认时间分别统计。[作者数据与模型](https://github.com/TAMU-ESP/WPINN)

| 模型 | 仅内部 15 Hz，±50 ms 命中 / 33,027 | 外加 20 Hz，±50 ms 命中 / 33,027 | 外加 20 Hz，候选位置中位偏差 | 同条件，确认时刻中位偏差 |
|---|---:|---:|---:|---:|
| 固定二元 | 33,027 | 31,986 | +37 ms | +54 ms |
| 已知生成参数的非线性二元 | 33,027 | 27,726 | +45 ms | +57 ms |
| 原线性三元，搏末反馈 | 0 | 0 | +270 ms | +282 ms |

位置和确认偏差取有候选且有参照的心搏，含超出 ±50 ms 的点。外加 20 Hz 时，三元组产生 32,601 个 DN。二元固定组两种滤波条件均产生 33,027 个 DN。对固定二元而言，外加 20 Hz 时有 22,870 搏给出 20% 下降提示，其中仅 1,272 搏在参考谷之前发出。原三元在全部 33,027 搏发出提示，全部落在参考谷之后，中位晚 72 ms。由二元模型生成的压力可缺乏明显的切迹，加入近端阻抗的逆算在这种压力上形成较宽的晚谷。已知生成参数也无法抵消因果滤波的相移。不同心搏共享模拟机制，33,027 搏的结果不能作为患者准确率。[含 20 Hz 的汇总](validation/osman_flow_dn/summary.json) · [仅内部 15 Hz 的汇总](validation/osman_flow_dn_internal15/summary.json) · [逐模拟对象](validation/osman_flow_dn/by_subject.csv)

![三组预先固定的示例，含输入参考流量、滤后压力及两种逆算流量](validation/osman_flow_dn/waveforms.png)

### Saffarpour 原文的五个专家标记

Physiowise 图 3 给出五个带专家 DN 时刻的动物动脉压实例。图中没有标定 mmHg 纵轴，因此仅核对“收缩峰后至少 50 ms 的实测压力首谷”这一形态规则。按原横轴读图后统一到 100 Hz，使用固定的五点二阶 Savitzky–Golay 平滑。第一搏的规则选中了更早的小凹陷，约早 132 ms；另四搏的标记都位于下降支肩部，规则没有给点。五幅图清楚地展示了只看压力局部谷值会漏掉哪类 DN。这五例是作者挑选的展示图，原始 648 搏专家标注未取得。[五例波形与专家标记](validation/pw_expert_examples/figure3.png) · [逐例读数](validation/pw_expert_examples/figure3.csv)

### Jansen 原文图 1

从期刊 PDF 的黑线读取正常和反搏的实测主动脉压；把图内红色短竖线换算为作者 WKflow 的关瓣标记。按坐标轴 250 Hz 读取两幅图各自第 1–175 个样本，同一套检测规则分别回放。仅读图，点位精度受印刷分辨率、线宽和 4 ms 原采样间隔限制。

| 图 1，外加 20 Hz | 原作者标记 | 二元候选相对标记 | 三元候选相对标记 | 三元 20% 提示相对标记 |
|---|---:|---:|---:|---:|
| 正常搏 | 约 291 ms | 晚 17 ms | 晚 45 ms | 晚 5 ms |
| 反搏搏 | 约 291 ms | 晚 13 ms | 晚 33 ms | 晚 1 ms |

两搏的二元候选都较接近图上标记，但二元在这两个片段都未发出提前提示。两例均为孤立心搏，红线来自作者的模型判断，未提供同步的独立瓣膜测量。保留原始输入、两档滤波、逐点映射和各自发报时间。[比较图](validation/jansen_figure1/comparison.png) · [逐例数值](validation/jansen_figure1/metrics.json) · [原文图 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7080671/)

## 逐篇复现范围

**Jansen 2019/2020。** 按 §2.2，用前搏阻力由本搏压力逆算流量，初判收缩末端后将余下的入口流量置零，用同一组 (C(P), Z(P)) 正推压力，通过本搏末端测量值更新阻力，然后重算本搏流量并取峰后首谷。对压力起点至该谷的有符号流量作梯形积分得到 SV，再用本搏周期换算 CO。储血腔在梯形步内用有界 Newton 解容积守恒。壁体与年龄、性别关系采用专利示例。压力起点处假定零流量，峰在主要上升支内确定，端点求根区间为 0.05–10 mmHg·s/mL；这些属独立实现。主记录 34 个完整压力起点间隔中 32 个成功、2 个找不到括根。成功搏的 SV、CO 中位数为 36.7 mL、2.31 L/min，缺独立 SV/CO 参照。最终 DN 的可用时间比候选位置中位晚 838 ms。早先把已完成上一搏的线性阻力用于下一搏的实时变体另存。[逐搏结果](validation/jansen_fullbeat/beats.csv) · [初算流量、终算流量与零舒张流量正推压力](validation/jansen_fullbeat/mgh043.png) · [专利](https://patents.google.com/patent/US5400793A/en)

**Saffarpour 2023，Physiowise。** 保留三搏简化 RC 与三腔闭环。新增 §5.1 的舒张低点正弦基线估计、§6.3 所列两阶段权重，以及 §5.5 的投票规则。论文式 8 的数据项采用未按点数平均的加权残差，参数项采用表 1 的尺度，未公开的收缩期比例先验尺度沿用工程值。分析 349 个主条件三搏窗，131 个未分出附加回流作用、115 个第一阶段还不如常数均值、56 个第一阶段未达求解条件、44 个第二阶段未达条件、3 个未超过单独射血模型。最终通过全部条件的模型 DN 为 0；旧闭环版本在含其他滤波与历史条件的 844 窗也均拒判。

离线 Mayer 波采用 0.04–0.15 Hz 搜索、至少两周期及相对常数的 BIC 改善作为工程判据。12 个 MGH 窗不足以辨识慢波，四条 BIN 都更支持常数基线。投票对同一基础规则分别处理原压和简化 RC 增强曲线，两者都有点时取位置均值，仅一方有点时取该点；保留半样本。原始和增强候选、投票共列于 844 行。同论文的三腔拓扑与两阶段初始化已实现；合并回流腔顺应性、连续灵敏度 ODE、平滑瓣膜、原版 Li/Pan 判定和 648 搏专家数据仍未逐项重现。投票记录含单一来源回退。[权重回放](validation/pw_paper_weights/paper_weights.csv) · [慢波判据](validation/pw_paper_weights/mayer.csv) · [投票](validation/pw_paper_weights/vote.csv) · [原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10861158/)

**Tricarico 2023。** 从图 2 五个面板读取三条群体平均流量和两条压力。按作者方法对椎动脉借用锁骨下动脉压力，按各波形均值及周期归一化。保留表 2 中位参数，并独立运行两参数信赖域反射最小二乘、正向 RK4、周期频域逆算及每类动脉 1,500 组均匀采样敏感性分析。RK4 每个归一化周期取 10,000 步，优化容差 0.001；频域模拟用于随机采样，搜索上下限及随机种子由本项目指定。三类动脉依次为颈、锁骨下、椎动脉。表 2 参数正向压力相对 L2 误差为 5.18%、3.60%、5.96%，反向流量为 16.45%、27.19%、17.51%。对群体平均曲线本身拟合的压力误差降至 3.75%、2.54%、3.87%。这组拟合仅用于复查论文的辨识步骤，未用于本地 DN。受试者级训练、中位数汇总、术后独立验证需作者个体数据。[描线与原图叠加](validation/tricarico_figure2/digitization.png) · [压力与流量](validation/tricarico_figure2/waveforms.png) · [原文](https://doi.org/10.3389/fbioe.2023.1127855)

**Osman 2026，WPINN。** 在独立的 Python 3.10 与作者指定的 TensorFlow 2.13 环境，运行公开 256 搏示例。复跑 notebook 的 SBP/DBP、两档极端百分位、CONV/PDP2、每组 5 个种子共 40 次，每次 64 轮。低、高血压两端用于训练和验证，中部为测试，物理项按作者实现可用未标记的验证和测试输入，验证压力选择检查点。终点误差沿用作者定义，SBP 取最大值，DBP 取首样本，按原顺序做居中的十搏平均。PDP2 在四个划分上的压力波形 RMSE 均较低。以 SBP 2.5% 为例，五次平均全波形 RMSE 从 CONV 24.71 降至 PDP2 18.72 mmHg，SBP 终点 RMSE 从 17.04 降至 6.18 mmHg。

另在上述固定划分与一个种子跑齐 CONV、CP2/3、BBP2/3、PDP2/3。作者 BBP 分支要求第四通道 SV，但示例未给 SV，且构造器默认三通道。本项目对作者输入流量做时间积分求净 SV，只在 BBP 调用处指定四通道。七模型结果和 40 次主比较分别列出。作者人体数据未取得。WPINN 的压力估计与上文对其公开模拟压力做 DN 回放是两个独立实验。[五种子结果](validation/paper_comparison/wpinn_5_seeds.csv) · [七模型同划分](validation/paper_comparison/wpinn_seven.csv) · [作者代码](https://github.com/TAMU-ESP/WPINN)

**Kissas 2020。** 恢复人体 MRI 四血管教程的原权重，在 TF1 兼容模式执行原 notebook 的全部 200 个增量训练步。Aorta3 测点 800 个时间样本的速度相对 L2 误差由 25.94% 变为 27.25%，面积误差由 2.31% 变为 2.33%；初始速度也用于作者给的初值，缺人体压力真值。出口 2 的 RCR 另按作者 50 个傅里叶项、粗查一次加五次细查、共 600 组参数重算。以已发布模型的压力输出为参照，最优远端阻力约 2.092×10⁹ Pa·s/m³，顺应性约 2.759×10⁻¹⁰ m³/Pa，压力相对 L2 为 3.98%。独立 ODE 解与解析实现最大差 6.1×10⁻⁷ Pa。另逐血管复算作者归档 Y 分叉与骨盆案例的压力和速度误差，含骨盆 7 枝与已辨识 RCR 的 DG 对照。这两组用已发表预测数组，人体教程用原权重继续训练。[人体测量对照](validation/paper_comparison/author_outputs.png) · [出口辨识](validation/author_kissas_rcr/outlet2.json) · [十条血管](validation/author_kissas_figures/branches.csv) · [作者代码](https://github.com/PredictiveIntelligenceLab/1DBloodFlowPINNs)

**Anagnostopoulos 2026 预印本。** 独立实现八段一维连续与动量方程、流量守恒和静压连续、末端三元 WK、式 23 的非线性面积、4 阶周期特征、1 维血管嵌入、4×28 隐层、袖带压力极值损失和在线学习的三项比例因子。使用独立有损传输线生成一个合成参照，训练时仅给合成袖带极值和假设的入口波形形状，中心压力与真实流量留作事后核对。几何、管壁 (P_m,P_w)、出口负载、配点、损失尺度和入口模板均写在脚本中。使用等截面弹性段；103 段个体缩放、黏弹项和原 Asklepios/临床队列未复跑。论文入口条件叙述与所列自变量有歧义，此处明确在入口随时间施加模板。

同一算例的参照 CO 为 4.50 L/min。运行 100 步 Rprop，再用论文所引 SSBroyden2 原码运行 4,000 步。固定末端参数时得到 4.572 L/min、中心压力 RMSE 1.99 mmHg；共同估计末端参数时得到 4.616 L/min、1.20 mmHg。两次均达到迭代上限。4,000 步 L-BFGS 在固定末端参数时得 4.537 L/min，共同估计末端参数时得 4.711 L/min。标准向外流量约定下，末端方程为 $P+R_2 C\dot P-(R_1+R_2)Q-R_1R_2 C\dot Q=0$。按论文式 6 的印刷流量符号另跑同样的 L-BFGS，得到 0.00078 L/min，入口幅度趋零，两个袖带极值仍接近参照。仅凭两项袖带读数不能判断所恢复的流量是否合理。五组曲线、权重和失配项分别保留。[SSBroyden2 固定末端](validation/anagn_inverse/ssbroyden2_fixed/metrics.json) · [SSBroyden2 同时估计末端](validation/anagn_inverse/ssbroyden2/metrics.json) · [印刷符号对照](validation/anagn_inverse/printed/metrics.json) · [预印本](https://arxiv.org/abs/2604.03221v2) · [优化器源码](https://github.com/jorgeurban/self_scaled_algorithms_pinns)

**Zhao 2025 与早期研究。** Zhao 是综述，本项目保留其模型分类和误差来源作为解读材料。1997 检测、2002 预测、2005 应用、1984 壁模型与专利的原文对应关系见原调研。按约定，1993 年全文留待补充。现有可执行分支是公开方法及注明的独立推导，商业 WAVE 的私有滤波、门控和固件状态机仍未知。[前期文献核对](WAVE与WKflow文献调研.html)

## 复跑

默认压力检测器和历史输出目录均保留。新运行可选择新的输出目录。下列命令按当前项目根目录执行。前两条的 CSV 需给出实际采样率，默认读取等间隔的 pressure_mmhg；内部 15 Hz 单向低通始终生效。二元控制用 (q_n=(V(P_n)-V(P_{n-1}))f_s+P_n/R_p)，固定壁取 (V=CP)。首点沿用共享检测器的零流量初始化。

```powershell
python detect_dn.py pressure.csv --fs 250 --model wk2-fixed --min-cycle-ms 333.3333333333333 --events wk2.csv --trace wk2_trace.csv
python detect_dn.py pressure.csv --fs 250 --resistance fixed --min-cycle-ms 333.3333333333333 --events wk3.csv --trace wk3_trace.csv
python replay_local_wk2.py --mgh W:/DataSampleBase/mgh_iabp.zip --out validation/local_wk2
python replay_jansen.py --mgh W:/DataSampleBase/mgh_iabp.zip --out validation/jansen_fullbeat
python replay_jansen_figure.py --out validation/jansen_figure1
python replay_pw_paper.py --mgh W:/DataSampleBase/mgh_iabp.zip --out validation/pw_paper_weights
python inspect_physiowise_examples.py --out validation/pw_expert_examples
python replay_known_flow.py --out validation/osman_flow_dn
python replay_known_flow.py --outer-lowpass 0 --out validation/osman_flow_dn_internal15
python reproduce_tricarico.py --out validation/tricarico_figure2
python reproduce_kissas_rcr.py --out validation/author_kissas_rcr
python reproduce_kissas_figures.py --out validation/author_kissas_figures
python reproduce_anagn.py --optimizer ssbroyden2 --out validation/anagn_inverse/ssbroyden2
python reproduce_anagn.py --optimizer ssbroyden2 --fixed-wk --out validation/anagn_inverse/ssbroyden2_fixed
python reproduce_anagn.py --fixed-wk --out validation/anagn_inverse/fixed
python reproduce_anagn.py --out validation/anagn_inverse/learned
python reproduce_anagn.py --printed-sign --out validation/anagn_inverse/printed
.repro-env/Scripts/python.exe reproduce_kissas.py --out validation/author_kissas
.repro-env/Scripts/python.exe reproduce_wpinn.py --out validation/author_wpinn
.repro-env/Scripts/python.exe reproduce_wpinn.py --targets SBP --percentiles 2.5 --models CP2 CP3 BBP2 BBP3 PDP3 --repeats 1 --out validation/author_wpinn_extra
python summarize_paper_runs.py
```

通用回放使用 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3、Numba 0.61.0。读图用 pdfplumber 0.11.9，八段网络用 PyTorch 2.11.0 CPU。独立 TensorFlow 环境使用 Python 3.10、作者 requirements.txt，另加 matplotlib==3.7.5 及 tqdm。作者源码提交分别为 Osman 的 `6d85d89371bd2f693afa8eac1f2efa5fb450c73a`、Kissas 的 `da2b583efc7083a4d6bdbfc4c5deb3e92f380118` 和优化器的 `a4e7bc1bd00b89880ab9361712b371327645f82c`。32 项本地测试通过，包含独立连续 ODE 正推与非线性逆算、步长减半的二阶收敛、周期 RK4 正弦频响、慢波分辨条件、二元分支逐点因果性与普通 CSV 入口。[输入和实现 SHA-256](validation/paper_comparison/sha256.json)
