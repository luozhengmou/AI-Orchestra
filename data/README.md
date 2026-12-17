# 数据来源和许可

## 专业三维动捕与音频

- Dataset: Pàmies-Vilà, Montserrat; Mayer, Alexander; Matusiak, Ewa; Chatziioannou, Vasileios (2024). *Dataset to “A method for the reproduction of cello bow kinematics using a robotic arm and motion capture”*. Zenodo. [10.5281/zenodo.10696680](https://doi.org/10.5281/zenodo.10696680).
- Article: [10.1051/aacus/2024035](https://doi.org/10.1051/aacus/2024035). 数据可用性部分声明 Zenodo 数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 原始本地记录中的标记位置单位为 m，采样 240 Hz；音频 44.1 kHz。该演奏使用 G2、D3、A3 空弦，由维瓦尔第《春》改编。本文仅引用原作者数据，不代表作者参与本项目。
- `viewer/`、`figures/`、`results/c01/`–`results/c04/` 与部分内嵌数组的脚本为该数据的项目衍生结果：坐标转换、下采样、IK、仿真实际轨迹、音高识别及合成声音，已说明修改。衍生数据保留原始来源署名；原始数据许可不意味着第三方工具代码全部采用同一许可。
- 原始 CSV 和 WAV 不重复托管，请从 DOI 入口下载真人 Player 对应两项文件，放置如下。其校验值来自本轮上传本地副本：

| 文件名 | 文件大小（bytes） | SHA-256 |
|---|---:|---|
| DataMocap_Player.csv | 6549815 | 2dcf299ca572a84ef3a3103ce5065602ada5b2e9e1f337ac57a3bc6055f29f1c |
| sound_player.wav | 5998382 | 7148e1883105b782e3c311bd5c4987b4d46860df865645ba8fd966bf3a9e177a |

完整原始来源说明见 [ReadMe_CelloSpringRecordings.txt](ReadMe_CelloSpringRecordings.txt)。为了复现，检查下载文件是否与上述版本相同；如不同，记录实际版本而非强行套用本结果。

## 早期 A/B 普通视频素材

原素材 BV1eAtgzuEn9、01:38–01:48，仅记录研究素材标识和实验情况。原视频、视频截图、粗略人工标注产生的轨迹和 CoTracker 预览不公开重新分发。追踪器源码为本项目工具，CoTracker 模型与依赖需按它们各自的许可自行安装。早期结果在历史战情板中保留。

## 归档范围

公开仓库只保留当前可核查的项目产物与源数据引用；不上传私有本机路径截图、第三方演奏视频、二进制 macOS 应用、模型权重或重复第三方数据大文件。ROS2 结果为用户终端截图的明确标注转录。用户机器上的 C01 Optuna 基线原始时间序列 `c01_optuna_baseline_log.csv` 未传入本会话，因此保留其汇总指标和可复现代码；留出基线原始日志已归档。其他更早的手写/临时 demo 若未提供文件，仅文字记录。
