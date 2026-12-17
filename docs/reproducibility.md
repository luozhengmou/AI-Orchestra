# 复现指南（仿真专用）

环境见原记录：Apple Silicon MacBook Air，16 GB；Python 3.11 虚拟环境；MuJoCo 查看器显示 4.2.0；NumPy、Optuna、ChucK/STK；Docker ROS2 Jazzy ARM64。Menagerie 仓库 commit、具体依赖补丁版本未记录，因此不能保证逐字节复现不同环境。所有轨迹、声音及真实设备对接均分开；下面不启动任何真实设备控制器。

## 准备输入

- 在仓库根目录运行。获得 [公开数据](../data/README.md) 后将两个输入文件放到 `data/`（原始大文件不随仓库重复上传）。
- 准备 MuJoCo Python 环境及已有的 `mujoco_menagerie/universal_robots_ur5e` 模型目录，来源 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)；代码查找的是运行目录下的这个路径。模型不随本仓库复制。
- Python 依赖：numpy、mujoco、optuna、scipy。Mac 可视化使用 MuJoCo 附带的 `mjpython`，其他分析使用普通 Python。STK 发声用 [ChucK](https://chuck.stanford.edu/doc/reference/ugens-stk.html)（Homebrew: `brew install chuck`）。

## C01：模型与控制器实验
```bash
mjpython code/sim/sim_c01_retarget.py --csv data/DataMocap_Player.csv
python code/sim/sim_c01_optuna.py --csv data/DataMocap_Player.csv --seconds 8 --trials 50 --seed 42
python code/sim/sim_c01_holdout.py --csv data/DataMocap_Player.csv --params results/c01/c01_optuna_best.json
```
第一条是交互查看器，结束窗口后继续。第二、三条会在当前运行目录创建新日志，不覆盖 `results/c01/` 的原记录。优化器搜索 50 组参数，固定首 8 秒调参结果在后 8 秒评估。同一演奏内留出，非独立跨曲目测试。前期的可视化参考 [无声三维查看器](../viewer/C01_Cello_Mocap_Viewer.html)。

## C02/C03：运动驱动声音
```bash
chuck --silent code/audio/c02_bow_sound.ck
python code/audio/c03_extract_and_build.py --wav data/sound_player.wav --log results/c01/c01_holdout_fixed_log.csv --out generated
chuck --silent generated/c03_melody.ck
python code/audio/analyze_c03_audio.py --reference data/sound_player.wav --synthetic c03_melody.wav --score generated/c03_performance_8s.csv
```
C02 固定 D3；C03 使用 8–16 s 原录音音高、实际仿真弓速度驱动独立 STK 模型。发声参数未校准到牛顿等实测单位。原两份 WAV 文件存在长度字段相差 8 字节的读取警告，实际均可读取 374,850 个 (44.1 kHz) 音频样本，即 8.5 秒。保留原始文件不修改。8 秒声音比对指标使用前 8 秒、96 ms Hann 窗和 16 ms 步长、三候选弦谐波匹配及连续性约束，不是人工标注真值。

## C04：独立回放与 ROS2 消息测试

```bash
python code/sim/sim_c04_trajectory.py export --csv data/DataMocap_Player.csv --params results/c01/c01_optuna_best.json
python code/sim/sim_c04_trajectory.py check --archive results/c04/c04_sim_trajectory.json
python code/sim/sim_c04_trajectory.py replay --archive results/c04/c04_sim_trajectory.json
```

回放不读动捕或再算 IK。归档原 961 点 JSON 以及从该 JSON 精确重建的 CSV（注明 derived，非用户未上传的原 CSV）。导出与回放会在当前目录写入新结果。模型启用几何体碰撞检查范围有限，弓和琴弦不参与碰撞；速度加速度只是测量峰值。

本地 ROS2 运行时检查（之前实测通过，无发布、网络禁用；[官方镜像](https://hub.docker.com/_/ros)）：

```bash
docker pull ros:jazzy-ros-base
docker run --rm --network none -v "$PWD:/workspace:ro" -w /workspace ros:jazzy-ros-base \
  python3 code/sim/sim_c04_trajectory.py ros2-check --archive results/c04/c04_sim_trajectory.json
```

预期日志为 `ROS2_local_serialization_pass`，961 个点，原测试 84,716 字节，`published=false`。这不是 ROS2 轨迹控制器执行，也不是实际设备验证。不要把仿真参数直接移植实机。

## B：追踪工具（历史）

见 [源代码与构建说明](../code/route-b-motion-tracker/README.md)。该工具需已有 CoTracker3 权重、Python/MPS 环境与本地 FFmpeg。原 Mac APP 二进制未传入本次归档；代码保持原结构。官方 [CoTracker](https://github.com/facebookresearch/co-tracker) 与模型依赖另行获取。
