# Rolling Bearing Fault Diagnosis — checked extension

在原仓库基础上新增实验与复核程序，保留旧源码、依赖清单、Python版本及历史实验。
Git 补丁基准为 GitHub main 提交 6a8806a5cb61ba1085730e53a0e6d424fb97a697。
补丁包含已运行的图表、CSV、分类报告、配置和日志。遵循原仓库忽略规则，不提交 MAT、NPZ、CNN 或 SVM 权重；这些文件由下述命令下载或重新生成。

## 安装

建议单独建立Python 3.12 CPU环境，避免影响原项目的Python 3.11和原 requirements.txt。

```bash
uv venv --python 3.12 .venv-diagnosis
uv pip install --python .venv-diagnosis/bin/python -r requirements-reproduction.txt
uv pip install --python .venv-diagnosis/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
```

Windows 下将 .venv-diagnosis/bin/python 改为 .venv-diagnosis/Scripts/python.exe。
若精确CPU包在你的平台无法获取，可使用 requirements-diagnosis.txt 中的版本范围及平台对应PyTorch版本，但可能无法逐字节复现存档结果。
使用独立环境解释器执行下列命令（Linux/macOS）：

```bash
.venv-diagnosis/bin/python src/download_cwru.py --data data
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru --prepare-only
.venv-diagnosis/bin/python src/bearing_experiment.py --mode sim
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru --augment-noise
.venv-diagnosis/bin/python src/audit_experiments.py
.venv-diagnosis/bin/python src/analyze_results.py
```

Windows 同样替换解释器路径。若已存在 data/ 中的MAT文件，下载脚本将校验并复用；发现损坏时先备份/移除该文件。
默认新输出是 prepared_diagnosis/ 和 results/reproduced/，均不会覆盖存档。若已存在非空输出目录，使用其他 --out 路径，之后向审计脚本传入 --prepared 与 --models-root。审计要求训练、验证、测试使用主协议的16份原始数据以及原实验版本和种子；本地环境不同可能有数值差异，严格逐项比对失败不代表用户自行训练的模型一定无效。
审计自动对比新生成的权重和已提交的历史CSV/JSON结果。也可以只运行数据预处理和 src/verify_prepared.py。
正常基线48 kHz是主协议假设；12 kHz敏感性结果独立保存在 results/sampling_rate_sensitivity/，不能以模型准确率反推实际采样率。
复现敏感性实验：
```bash
.venv-diagnosis/bin/python src/bearing_experiment.py --mode cwru --normal-fs 12000 --out results/reproduced/sampling_rate_sensitivity
```
仿真绘图：
```bash
.venv-diagnosis/bin/python src/bearing_experiment.py --mode plot --out results/reproduced/plot
```

## 结果及文档
- docs/stage_report.md：阶段报告和文献笔记。
- docs/cwru_download_manifest.csv：官方 MAT 下载链接和本地命名。
- docs/cwru_verified_downloads.csv、cwru_preprocessing_manifest.csv：此前实际下载及选定通道哈希、窗口划分。
- docs/final_audit.txt：实际复核日志。
- results/sim、cwru、cwru_noise_augmented、sampling_rate_sensitivity：存档结果。
- results/cwru_robustness_comparison.png：CNN/SVM与增强CNN抗噪对比。

基准和增强模型的准确率均是特定CWRU跨载荷协议下的结果，不代表未知轴承泛化。增强为观察基准后进行的探索性研究，不能视作新盲测。
