# EEG 预处理与输入格式

本页说明 MGSTFNet 使用的 EEG 预处理方法、样本构建方式和输入格式。EEG 预处理使用 EEGLAB 工具箱[^DelormeMakeig2004][^EEGLABOfficialRepository]，ASR 使用 clean_rawdata 插件实现[^CleanRawdataOfficialRepository]。相关软件与方法引用见 [references.bib](references.bib)。

## 儿童数据

本研究参照 García-Ponsoda 等（2024）[^GarciaPonsoda2024]的滤波与 ASR 方法处理儿童 EEG。首先进行 0.5–40 Hz FIR 带通滤波，随后采用 ASR 重建受伪迹影响的信号。数据保留 19 个通道及 128 Hz 采样率，以 5 s 窗口、80% 重叠率构建样本，每窗包含 640 个采样点，步长为 128 点（1 s）。

## 成人数据

成人 EEG 预处理结合自动处理与人工检查，包括 1–30 Hz 带通滤波、双侧乳突重参考、坏导检测与人工坏导检查、球面插值、ICA 伪迹校正、ASR 处理及人工坏段检查。另采用 ±100 μV 信号幅值判据进行筛查。信号降采样至 250 Hz，并按视觉 oddball 刺激提取刺激前 200 ms 至刺激后 600 ms 的试次。模型输入包含 19 个通道，每试次长 0.8 s，包含 200 个采样点。

成人 clean_rawdata 的 ASR 阈值为 20（`BurstCriterion=20`），距离度量为欧氏距离（`Distance='Euclidian'`）。平直通道判据为 5 s（`FlatlineCriterion=5`），通道相关性判据为 0.8（`ChannelCriterion=0.8`），通道噪声判据为 4（`LineNoiseCriterion=4`）。其中，ASR 参数 20 与上述 ±100 μV 信号幅值判据分别用于不同的伪迹筛查步骤。

插件内额外高通关闭（`Highpass='off'`）；此前的 1–30 Hz 带通滤波仍按上述流程执行。ASR 异常时段剔除开启（`BurstRejection='on'`），同时启用额外坏段剔除，超界通道比例阈值为 0.25（`WindowCriterion=0.25`）。0.25 表示窗口内超界通道比例的判定阈值，不表示固定剔除 25% 的数据。

## 通道与输入格式

两队列使用相同的 19 通道顺序：

```text
Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz
```

旧名称 T3、T4、T5、T6 分别对应 T7、T8、P7、P8；名称映射不改变实际通道顺序。

EEG 输入为 `float32`，形状为 `[B, T, 19]`，其中儿童 `T=640`，成人 `T=200`。连接矩阵的两个通道轴均采用上述顺序。

## 微状态输入

微状态采用四状态解 MS1–MS4，标签编码为 0–3，使用三点平滑，并与对应 EEG 采样点对齐。三点分别对应儿童约 23.44 ms、成人 12 ms。标签类型为 `int64`，形状为 `[B, T]`。

每折的微状态模板与状态连接矩阵仅由该折训练数据估计，留出数据使用该折训练模板进行回填。输入标签及四张状态连接矩阵均与当前训练折对应，状态连接矩阵形状为 `[4, 19, 19]`。

## 评估划分与样本构建

儿童被试内评估先划分不重叠的连续时间块，再在各块内构建窗口；成人被试内评估以试次划分。两队列的跨被试评估均以被试分组。

## 参考文献与官方实现

[^DelormeMakeig2004]: Delorme A, Makeig S. EEGLAB: an open source toolbox for analysis of single-trial EEG dynamics including independent component analysis. *Journal of Neuroscience Methods*. 2004;134(1):9–21. [DOI](https://doi.org/10.1016/j.jneumeth.2003.10.009).

[^EEGLABOfficialRepository]: Swartz Center for Computational Neuroscience. [EEGLAB 官方仓库](https://github.com/sccn/eeglab).

[^CleanRawdataOfficialRepository]: Kothe C, Miyakoshi M, Delorme A. [clean_rawdata 官方仓库](https://github.com/sccn/clean_rawdata).

[^GarciaPonsoda2024]: García-Ponsoda S, Maté A, Trujillo J. Refining ADHD diagnosis with EEG: The impact of preprocessing and temporal segmentation on classification accuracy. *Computers in Biology and Medicine*. 2024;183:109305. [DOI](https://doi.org/10.1016/j.compbiomed.2024.109305).
