# 基于卷积神经网络的滚动轴承故障诊断技术
## 第一、二周阶段工作报告

### 一、研究目的与技术路线

本课题针对正常、内圈、外圈、滚动体四种状态，研究局部损伤引起的周期冲击，从驱动端振动序列建立轻量化 CNN 诊断模型，并用传统支持向量机建立基线。技术路线为：故障机理 → 数学仿真及包络分析 → CWRU 官方数据获取与检查 → 原始记录按载荷划分 → 抗混叠重采样与切片 → 模型训练 → 独立测试 → 抗噪对比 → 训练端噪声增强。

### 二、第一周任务

**1. 文献知识与设计依据**

| 文献 | 主要知识 | 对应项目 |
|---|---|---|
| Randall & Antoni (2011) | 局部损伤产生冲击，结构共振承载冲击周期信息；Hilbert 包络解调可以提取重复频率；实际可先带通滤波。 | simulate、signal_plot |
| Smith & Randall (2015) | CWRU 实验台、特征频率、记录差异与基准诊断；实测信号不一定符合简单周期模型。 | 数据选择、包络谱比较 |
| Zhang et al. (2017) | 宽首层卷积与窄后续卷积从原始振动信号学习特征；通过噪声与跨载荷评价鲁棒性。 | 轻量化 CNN、抗噪实验 |
| Lei et al. (2020) | 故障诊断从人工特征、机器学习向深度特征学习发展；工业部署须考虑域偏移。 | 技术路线、局限性 |
| Kiranyaz et al. (2021) | 一维卷积沿序列滑动，权重共享；激活、池化、全连接构建分类器。 | Conv1d、MaxPool1d |
| Cortes & Vapnik (1995) | 最大间隔分类；通过核函数处理非线性边界。 | RBF-SVM |
| Kingma & Ba (2015) | Adam 用梯度一阶、二阶矩及偏差修正自适应更新参数。 | Adam，lr=0.001 |
| Ioffe & Szegedy (2015) | Batch Normalization 改善训练；推理用运行统计量。 | BatchNorm1d |
| Srivastava et al. (2014) | Dropout 随机屏蔽激活，缓解过拟合。 | Dropout=0.2 |
| Wheat et al. (2024) | 振动片段的划分方式会显著影响评估；同源数据混入训练和测试可高估泛化。 | 按原始记录与载荷划分 |

**2. 故障频率**

假设外圈固定、内圈旋转、滚动体无滑动。轴转速 n（rpm），转频 fr=n/60（Hz），滚动体数 Z、滚动体直径 d、节圆直径 D、接触角 θ。令 q=(d/D)cosθ。保持架转频 FTF=fr(1−q)/2，所以外圈通过频率 BPFO=Z·FTF；内圈相对保持架的转速为 fr−FTF，所以 BPFI=Z(fr−FTF)。依据两接触点的纯滚动约束，滚动体自转 BSF=(D/2d)fr(1−q²)。

| 特征 | 公式 | 1800 rpm 理论值(Hz) |
|---|---|---:|
| BPFI | Z fr(1+q)/2 | 162.456 |
| BPFO | Z fr(1−q)/2 | 107.544 |
| BSF | (D/2d)fr(1−q²) | 70.703 |
| 2×BSF | 两次接触冲击频率近似 | 141.405 |
| FTF | fr(1−q)/2 | 11.948 |

采用任务书 SKF 6205 倍数，实际可能因滑移偏离理论值。

**3. 仿真和频谱**

正常信号为低频转频背景和随机噪声；故障信号叠加衰减正弦响应 h(t)=exp(−βt)sin(2πfₙt)（t≥0，否则为0），冲击间隔约 1/f_fault，时移标准差0.15 ms。内圈故障幅值受转频调制，滚动体受保持架频率调制，外圈近似稳态冲击。β=180–360 s⁻¹、共振频率2200–3200 Hz；绘图5 dB、1800 rpm、采样率12 kHz、记录2 s。包络 e=|x+jH(x)|，去均值、Hann加窗后FFT，频率分辨率0.5 Hz。模型训练仿真信号采用独立种子10/20/30、每类240/60/60段、SNR随机0–12 dB。

![内圈仿真](../results/sim/Inner_signal.png)

其余图及理论频率附近±5 Hz的局部谱峰见 results/sim/ 和 frequency_check.csv。仿真理论/局部峰（Hz）分别为 Inner 162.456/162.5、Outer 107.544/107.5、Ball 141.405/141.5。实测3 HP的理论/局部峰分别为 Inner 155.326/155.0、Outer 103.063/103.5、Ball 135.199/132.0。滚动体局部谱峰偏差约3.2 Hz，应结合滑移、调制与共振分析，不可声称所有峰精确吻合。局部峰是检验候选频率，不是无监督检出故障的充分证据。这里采用全频带Hilbert包络，实际可先选择共振频带。

**4. 实测数据**

CWRU驱动端0.007英寸缺陷（0.1778 mm），外圈6点钟位置，载荷0—3 HP；16个官方文件已经下载并验证。故障数据来自官方48 kHz页面；正常基线使用48 kHz原始采样率假设（任务书及文献[11]的描述）。不同公开研究对正常基线采样率的表述并不一致，官方总页未分别标注这四份记录的采样率，MAT本身亦不提供可靠采样率字段。采样率假设须保留为局限，不能称已由MAT文件确证。统一 resample_poly(1,4) 至12 kHz；2048点窗口、2048步长（0.17067 s），逐窗 Z-score。标签 Normal=0、Inner=1、Outer=2、Ball=3。先按载荷划分再切片，未混用文件。官方 Normal_2.mat 内含来自 Normal_1 的 X098_DE_time，必须用 X099_DE_time；已对16个选定通道计算 SHA256 并核对不重复。

| 集合 | 载荷 | 文件数 | 每类窗口数 | 总窗口 |
|---|---|---:|---:|---:|
| 训练 | 0、1 HP | 8 | 88 | 352 |
| 验证 | 2 HP | 4 | 59 | 236 |
| 测试 | 3 HP | 4 | 59 | 236 |

精确原始长度、通道名、转速（MAT缺失时用名义转速）、哈希及划分见 docs/cwru_preprocessing_manifest.csv。三份 NPZ 包含 X、y、raw、source、start，已通过尺寸、标准化及文件隔离检查。

**5. CNN实现**

| 层 | 参数 | 输出尺寸 |
|---|---|---|
| 输入 | 一维振动窗 | 1×2048 |
| 卷积块1 | k=63,s=4,p=31；BN/ReLU/池化2 | 16×256 |
| 卷积块2 | k=7,s=1,p=3；BN/ReLU/池化2 | 32×128 |
| 卷积块3 | k=5,s=1,p=2；BN/ReLU/池化2 | 64×64 |
| 自适应均值池化 | 长度8，展平，Dropout 0.2 | 512 |
| 全连接 | 512→4 | 4 logits |

模型参数17,220，Adam、CrossEntropyLoss、学习率0.001、20 Epoch、批量64、随机种子42。验证准确率最佳时保存权重；不根据测试集选择基础模型。宽首层覆盖63个采样点（约5.25 ms），借鉴WDCNN但不是其原结构复刻。

### 三、第二周任务

SVM基线采用标准化窗口的峰峰值、峰值因子、峭度、偏度、普通谱频带能量占比、包络谱能量占比，训练集拟合StandardScaler，RBF核；C候选1、10、100，以验证准确率选取（并列取较小C）。CNN和SVM用完全相同的训练、验证和测试窗口。

抗噪定义：Pn=Ps/10^(SNR/10)。原始窗口增加20、10、5、0 dB高斯白噪声；各条件重复3种种子101/102/103，再逐窗标准化。这是追加噪声与原始输入功率的比值，非真实信号的总SNR。

噪声增强：每轮训练随机将40%窗口保持原样，10%、15%、20%、15%分别追加20、10、5、0 dB噪声。验证模型选取依据原始、5、0 dB验证准确率的平均值；验证噪声种子和测试噪声种子不同。它是看到基础模型测试结果后增加的探索性优化，虽未将测试样本用于训练或选取最佳权重，但测试集已参与研究方向判断，不能把增强结果视为一次全新的盲测；应另用未观察过的工况或轴承确认。

#### 3.1 独立测试结果（本次实际运行）

| 实验 | 模型 | Accuracy | Macro-F1 | 正确数/总数 |
|---|---|---:|---:|---:|
| 仿真 | CNN | 99.17% | 0.9917 | 238/240 |
| 仿真 | SVM | 97.50% | 0.9750 | 234/240 |
| 实测3 HP | CNN | 100.00% | 1.0000 | 236/236 |
| 实测3 HP | SVM | 100.00% | 1.0000 | 236/236 |
| 实测3 HP（增强） | CNN | 100.00% | 1.0000 | 236/236 |

实测基础CNN与SVM均无未加噪测试误判；四类Precision、Recall、F1均为1.000。原仓库README的98.31%（232/236）是旧实验结果，与本次独立复跑结果分开记录。仿真CNN有2个Inner被误判为Outer；本次SVM按验证集选参，不是上一版固定C=10。

#### 3.2 CWRU抗噪测试

| 追加SNR | CNN基础 | SVM基础 | CNN增强 |
|---|---:|---:|---:|
| 原始 | 100.00% | 100.00% | 100.00% |
| 20 dB | 99.86% ± 0.24 | 100.00% ± 0.00 | 100.00% ± 0.00 |
| 10 dB | 95.90% ± 1.07 | 93.50% ± 1.29 | 100.00% ± 0.00 |
| 5 dB | 76.98% ± 0.65 | 25.00% ± 0.00 | 100.00% ± 0.00 |
| 0 dB | 48.73% ± 0.42 | 25.00% ± 0.00 | 99.15% ± 0.00 |

注：±为三个噪声随机种子的样本标准差（百分点），原始仅一次，无重复估计。

![CWRU抗噪比较](../results/cwru_robustness_comparison.png)

- CNN基础0 dB三次合计主要误判：Ball→Inner 177次、Outer→Inner 170次、Normal→Inner 11次、Outer→Ball 5次。
- SVM基础5 dB三次合计主要误判：Normal→Inner 177次、Outer→Inner 177次、Ball→Inner 177次。
- CNN增强0 dB三次合计主要误判：Ball→Inner 6次。

0 dB下基础CNN性能明显下降，SVM出现类别塌缩，表明噪声会改变人工特征分布。训练端噪声增强在此实验中显著改善了鲁棒性，但仅针对相同故障尺寸、传感器位置及人工白噪声；不能推断在真实工业噪声或未知轴承上也有同等表现。基础与增强网络参数量相同，改善来自训练数据和验证策略的组合，不是网络参数增多。增强方案在观察基线结果后提出，属于探索性分析，应另设新轴承或新数据集确认。

### 四、验收及局限性
- 第一周：文献调研、特征频率、四类仿真/包络谱、真实数据获取、16通道检查、抗混叠重采样、划分和CNN训练已完成。
- 第二周：独立测试、分类指标、混淆矩阵、学习曲线、SVM基线、20/10/5/0 dB抗噪、跨载荷评估及报告整理已完成；另完成噪声增强探索。
- 同故障试件跨载荷数据可能依然具有共同个体特征；100%准确率不等于新轴承泛化。单次训练种子不能证明训练稳定性；噪声重复实验只评估不同加噪种子的变动。应在第三周增加跨轴承或跨数据集评估及多训练种子。
- 本报告为阶段工作报告，不是学校格式审定后的最终毕业论文。没有直接修改远端GitHub仓库。

### 五、参考文献与阅读顺序
1. Randall R B, Antoni J. Rolling element bearing diagnostics—A tutorial. MSSP, 2011. https://doi.org/10.1016/j.ymssp.2010.07.017
2. Smith W A, Randall R B. Rolling element bearing diagnostics using the CWRU data: A benchmark study. MSSP, 2015. https://doi.org/10.1016/j.ymssp.2015.04.021
3. Zhang W, et al. A New Deep Learning Model for Fault Diagnosis with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals. Sensors, 2017, 17:425. https://doi.org/10.3390/s17020425
4. Lei Y, et al. Applications of machine learning to machine fault diagnosis: A review and roadmap. MSSP, 2020. https://doi.org/10.1016/j.ymssp.2019.106587
5. Kiranyaz S, et al. 1D convolutional neural networks and applications: A survey. MSSP, 2021. https://doi.org/10.1016/j.ymssp.2020.107398
6. Cortes C, Vapnik V. Support-Vector Networks. Machine Learning, 1995. https://doi.org/10.1007/BF00994018
7. Kingma D P, Ba J. Adam: A Method for Stochastic Optimization. ICLR, 2015. https://arxiv.org/abs/1412.6980
8. Ioffe S, Szegedy C. Batch Normalization. ICML, 2015. https://proceedings.mlr.press/v37/ioffe15.html
9. Srivastava N, et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR, 2014. https://jmlr.org/papers/v15/srivastava14a.html
10. Wheat et al. Impact of Data Leakage in Vibration Signals Used for Bearing Fault Diagnosis, 2024. https://experts.mcmaster.ca/scholarly-works/3490310
11. Lite and Efficient Deep Learning Model for Bearing Fault Diagnosis Using the CWRU Dataset. https://pmc.ncbi.nlm.nih.gov/articles/PMC10054387/ （正常基线采样率参考）
12. CWRU Bearing Data Center. https://engineering.case.edu/bearingdatacenter

优先精读1→2→3→5→10，再补4、6—9用于论文绪论和模型原理。本报告中的文献知识为前期整理与公式推导，不代表已逐页精读所有文献。

### 六、交付前独立复核记录

- 16个官方MAT文件的文件SHA-256、选定通道SHA-256、长度、文件编号和载荷标签均与清单一致。重新执行抗混叠重采样和切片，824个原始窗口及标准化数组、标签、起点和来源逐点一致。824个原始窗口哈希互异（仅证明无完全相同的窗口，不排除相似信号或相同试件造成的相关性）。
- 复载仿真、CWRU基准及增强共3组CNN/SVM模型，重新计算78项模型×噪声条件×种子结果，同时校核各类指标、混淆矩阵、噪声幅值、汇总均值/标准差、验证集最佳轮次和SVM C选择结果，全部通过。
- 同一CPU环境、随机种子42重新从原始MAT训练20轮CWRU基础模型，学习曲线、CNN/SVM模型文件、预测记录、分类报告及抗噪结果与原成果逐字节一致。不代表跨平台或其他随机种子保证相同指标。
- 正常基线采样率存在公开文献描述差异。为验证这一假设的敏感程度，另外进行假设正常数据12 kHz（故障仍为48 kHz）的基础实验，完全保留原始报告的48 kHz主协议，并非以测试表现选择采样率。

| 假设 | 测试窗口数（Normal/Inner/Outer/Ball） | CNN原始准确率 | CNN原始Macro-F1 | CNN 0 dB准确率 | CNN 0 dB Macro-F1 |
|---|---|---:|---:|---:|---:|
| 主协议：正常48 kHz | 236（59/59/59/59） | 100.00% | 1.0000 | 48.73% | 0.3717 |
| 敏感性：正常12 kHz | 414（237/59/59/59） | 96.38% | 0.9354 | 71.50% | 0.3750 |

不同采样率假设会同时改变正常窗口的长度及类别数量，不能把两行直接当成等条件模型优劣排名。尤其12 kHz假设下原始测试样本多数为Normal，因此0 dB下71.50%的总体准确率并不意味着识别全部故障能力良好。实际采样率必须依据数据采集元信息而不是分类准确率选取。敏感性数据及权重见 results/sampling_rate_sensitivity/，主实验指标未被替换。

复核命令：生成 prepared_diagnosis/ 与 results/reproduced/ 中的三个实验权重后，执行 `uv run python src/audit_experiments.py`。实际执行输出见 docs/final_audit.txt。Git补丁包含已验证的CSV/JSON/PNG结果，不提交原始MAT、NPZ及模型权重，按复现说明重新生成。建议第三周以未参与本次研究决策的轴承/数据集，重新进行独立确认。
