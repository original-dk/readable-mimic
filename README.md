# Readable Mimic

按 `Motion → command / obs → history → Actor → 仿真 → ReplayBuffer`，以及
`ReplayBuffer → WM → imagined rollout → Actor / Critic` 组织的动作跟踪实现。

本分支为 `compile_speed_genesis`，同时支持 Genesis 与 MuJoCo/mjlab。
`compile_speed` 保留迁移 Genesis 之前的实现；`pure_mimic` 是更早的基线。

## 1. 安装：两个后端分别使用独立 uv 环境

以下命令在项目根目录执行，示例使用 Linux Bash。需要 uv、NVIDIA GPU 和可用的 CUDA 驱动。
Python 支持 3.11–3.13，本地验证使用 3.11；Linux 的 PyTorch 2.9.0 从 cu128 源安装。
CPU 小模型测试不代表已经验证 GPU 上的训练速度或论文复现指标。

```bash
cd ~/readable-mimic
git switch compile_speed_genesis
uv --version

UV_PROJECT_ENVIRONMENT=.venv-genesis uv sync --extra genesis --locked
UV_PROJECT_ENVIRONMENT=.venv-mujoco uv sync --extra mujoco --locked
```

首次新建环境可在 sync 后加 `--python 3.11`。已有可用环境无需为了文档示例更换 Python。
不要使用 `--all-extras`：两个后端的第三方 Pillow 要求不兼容，extra 已声明互斥。
每次运行都同时指定环境目录和 extra；目录名称本身不会选择物理后端，后端由配置的 `simulator` 决定。
`uv run` 正常自动同步依赖，不需要手动激活环境或常规使用 `--no-sync`。

Windows PowerShell 使用相同命令，但先单独设置环境变量，例如：

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-genesis"
uv sync --extra genesis --locked
uv run --extra genesis python -m readable_mimic.train --config config.json
```

固定版本：`torch==2.9.0`、`mujoco==3.11.0`、`genesis-world==1.4.5`、
`mjlab==1.6.0`、`mjviser==0.0.16`、`warp-lang==1.16.0`；以 `uv.lock` 为准。
mjviser 0.0.17 会引入与 MuJoCo 3.11 文件冲突的 mujoco-core 4.x，因此不使用它。

### 已有损坏环境的恢复

旧环境可能曾混装 mujoco/mujoco-core。更新锁文件不会自动修复已经丢失的包文件。
对发生错误的那个环境执行一次：

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv sync --extra genesis --reinstall-package mujoco --no-cache
# MuJoCo 环境出错时改用下面这一条：
UV_PROJECT_ENVIRONMENT=.venv-mujoco uv sync --extra mujoco --reinstall-package mujoco --no-cache
```

不要再单独安装 mujoco-core，也不需要卸载整个 PyTorch 或删除项目数据。
如果仍报动态库错误，保留完整输出，检查实际包路径和动态库，不能只凭包版本判断安装正确。

### 安装检查

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis python -c \
  "import torch,mujoco,genesis; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(mujoco.__file__,mujoco.__version__,mujoco.MjModel); print(genesis.__version__)"

UV_PROJECT_ENVIRONMENT=.venv-mujoco uv run --extra mujoco python -c \
  "import torch,mujoco,mjlab; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(mujoco.__file__,mujoco.__version__,mujoco.MjModel)"
```

训练配置默认 `device: "cuda:0"`；若 CUDA 不可用，先检查 `nvidia-smi` 与上面打印的 PyTorch/CUDA 信息。
Genesis 也需要 MuJoCo 绑定来加载原版 FK，但它的物理和视频渲染均由 Genesis 完成。

## 2. 准备模型和动作数据

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis python tools/download_data.py
```

此脚本下载 LAFAN1 G1 动作、URDF 和 meshes，再运行 `tools/urdf_to_mjcf.py` 生成 MJCF。
两后端共用同一份数据，无需各下载一次。已有完整文件会跳过，下载中的内容写入 `.part` 文件。
训练前应存在：

```text
data/g1_description/g1_29dof_rev_1_0.urdf
data/g1_description/g1_29dof.xml
data/g1_description/meshes/
data/lafan1_g1/*.csv
```

数据不存入 Git。LAFAN1 与机器人资产分别遵循其原许可证，见第三方声明。

### 100STYLE / AMASS → G1 数据

两个数据集各用一个目录，训练输入与中间结果分开：

```text
data/
  100style/
    raw/                 # BVH、Frame_Cuts.csv、archives/100STYLE.zip
    candidates/          # 30 Hz G1 CSV 与逐动作 JSON
    cache/               # reports/、旧实验和落地修正备份
    train/               # 通过统一筛选的 CSV，只有 CSV
  amass/
    raw/                 # 各子集 NPZ、archives/、download_manifest.json
    candidates/          # 全部子集共用的 G1 候选输出
    cache/               # reports/、中间缓存
    train/               # 通过同一套筛选的 CSV，只有 CSV
```

`raw`、候选和许可证数据不提交 Git。机器人和授权 SMPL-X 模型仍作为共享资源保存在
`data/g1_description/`、`data/body_models/smplx/`。旧试验集中在 `100style/cache/legacy/`；
旧 AMASS 修复前候选已删除，不能作为训练输入。

离线重定向使用独立 uv 环境，CPU 即可：

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv sync --extra retarget --locked
```

100STYLE 的下载、官方帧裁剪、BVH 轴向与 IK 配置在 `retarget_100style.json`：

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget python tools/download_100style.py
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget \
  python -m readable_mimic.retargeting.convert_100style --config retarget_100style.json
```

官方数据为 100 种风格、810 条片段。BVH 按每个关节声明的旋转顺序读取，厘米转米、Y-up 转 Z-up，
按 `[START, STOP)` 裁剪并重采样为 30 Hz，不镜像、不改变播放速度。
转换器只执行重采样和 IK，保持 IK 的基座高度，不做足底修正或平滑。
AMASS 转换器遵守同样的阶段划分；统一由 `tools/process_motion_csv.py` 做后处理。
新转换元数据包含 `grounding_applied: false`、`processing_stage: retargeted`。
本地统一第一阶段结果位于 `data/100style/candidates` 和 `data/amass/candidates`，
各家输入格式由各自转换器处理，输出都遵守同一个 30 Hz G1 CSV 格式。
旧版已做接地修正的候选保存在各数据集的 `cache/legacy/grounded_candidates_previous/`，
不会与新候选混用。本次只更新第一阶段结果，未重新生成或覆盖正式 train。
如需变更 IK 并保留本批候选，转换器支持 `--output-dir <新候选目录>`。

AMASS 需要本人获得各子集与 SMPL-X 模型授权。只使用 **SMPL-X N**，不混入 G、SMPL+H 或 Render。
从官网下载的完整压缩包统一放入 `data/amass/raw/archives/`：

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget \
  python tools/prepare_amass.py --config retarget_amass.json --archives data/amass/raw/archives
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget \
  python -m readable_mimic.retargeting.convert_amass --config retarget_amass.json
```

**CMU 与其他 AMASS 子集只使用同一个 `convert_amass.py`。** `retarget_amass.json` 的 `datasets`
限定处理范围，当前保留 CMU、CNRS、HDM05、SOMA、Transitions、SFU、PosePrior；其他已下载原始库仍可留存，
不会因此自动参与转换。已放弃的 ACCAD、BMLmovi、BMLrub、DFaust、EKUT、HumanEva、
Eyes_Japan_Dataset、KIT、MoSh 已删除并排除，勿用空列表重新导入。
转换读取 `*_stageii.npz` 的身体形状与前 22 个关节，不计算手指、表情或软组织；按真实帧率插值为 30 Hz。
AMASS IK 对齐 GMR 的身高缩放、关节零位种子、离线限位、足尖坐标系及迭代停止条件。
**处理第一帧前，基座位置和朝向对齐到该帧的机器人目标，包含 SMPL→G1 旋转偏移**；
固定世界零朝向在初始方向差较大时可能把肩肘 IK 推到反折局部解。
仅在离线模型副本添加足尖任务帧，训练机器人 XML 和限位不变。
过去 CMU `01_01`、`05_06` 与 GMR 默认固定初始化的数值一致性属于旧版本验证；
当前比较原版算法时也需要使用同样的首帧初始化，不能要求与错误分支的旧轨迹逐值相同。
人体 FK 与官方 SMPL-X 的位置误差实测约 1.74e-7 m；这些是运动学一致性证据，不是动态跟踪保证。

### 第一阶段统一 CSV 结果

第一阶段只做源格式读取、必要的官方片段裁剪、重采样和 G1 重定向，不做动作质量剔除、平滑或足底修正。
CSV 无表头，每行 36 列，30 Hz，位置单位米、关节单位弧度：
`base_pos_w[3], base_quat_xyzw[4], joint_pos[29]`。四元数为 xyzw，关节顺序为项目 G1 的 `joint_names`。
不同来源的 CSV 可直接交给同一个 `tools/process_motion_csv.py`。
LAFAN1 原有 `data/lafan1_g1` 的 40 条 CSV 已是同一布局，保持上游文件不变；不对其上游处理历史作新的判定。

| 目录/前缀 | 原格式 | CSV 数量 |
|---|---|---:|
| `data/100style/candidates/` | BVH | 810 |
| `data/amass/candidates/CMU__*` | SMPL-X NPZ | 1,983 |
| `data/amass/candidates/CNRS__*` | SMPL-X NPZ | 79 |
| `data/amass/candidates/HDM05__*` | SMPL-X NPZ | 215 |
| `data/amass/candidates/SOMA__*` | SMPL-X NPZ | 69 |
| `data/amass/candidates/Transitions__*` | SMPL-X NPZ | 110 |
| `data/amass/candidates/SFU__*` | SMPL-X NPZ | 44 |
| `data/amass/candidates/PosePrior__*` | SMPL-X NPZ | 35 |

逐动作 JSON 保留来源和格式信息，并明确 `processing_stage: retargeted`、`grounding_applied: false`。
各自的 `cache/reports/unified_csv_validation.json` 记录全量文件、来源覆盖和校验值验证结果。
100STYLE 利用经源文件、配置、模型指纹验证的早期备份，去除其精确记录的常量高度偏移恢复 IK 输出；
与新转换器重新求解的三个样本最大差异为 1e-8（CSV 舍入精度）。AMASS 由新转换器完整重新求解。
所有已放弃子集维持排除；尚未导入的 GRAB 等下载包不属于本批结果。

### HDM05 首帧初始化修复复测

回归样例为 `HDM05__tr__HDM_tr_01-01_01_120_stageii` 和
`HDM05__mm__HDM_mm_08-01_01_120_stageii`。前者旧结果的左肩俯仰约 99.8% 帧贴限位，
后者右肩/肘也进入反折分支。修正首帧基座初始化后，两条完整轨迹的肩部限位饱和比例均为零。
测试增加了相同任务旋转至 0、145、−85 度世界朝向时关节解不变的检查，防止同类回归。

HDM05 全部 215 条修复版原始候选在 `data/amass/cache/hdm05_fixed/candidates/`，
再次经过 CSV 后处理的全部候选在 `data/amass/cache/hdm05_fixed/processed/candidates/`，
筛选通过的测试 CSV 在 `processed/train/`。
已将 215 条修复版 HDM05 同步到正式 `data/amass/candidates`，旧候选及旧后处理缓存备份在
`data/amass/cache/legacy/hdm05_before_promotion/`。按用户原命令以 `data/amass/train` 作为输出根重跑后，
真正的导出 CSV 位于 `data/amass/train/train/`（输出根不是最终 train），其中 `mm_08-01_01` 已与修复版逐字节一致。
旧播放器需关闭重开才能加载更新文件；代码更新不会自动替换另一台机器上已有的 CSV，跨机器需同步更新的数据。
`arm_tracking_comparison.json`、`initialization_regression.json` 保留完整对照数值。
该修复在统一 AMASS 转换器中生效；旧 CSV 不会自动改变，其他库重转时应使用新的候选目录。

### 统一筛选并导出 train

两类候选均为无表头、36 列、米/弧度的 CSV：
`base_pos_w[3], base_quat_xyzw[4], joint_pos[29]`，关节顺序为项目的 `G1_JOINT_NAMES`。
逐动作 JSON 保存 30 Hz、帧数、来源、关节顺序、落地修正及 CSV SHA256；报告不放进 train。
相同源与配置会复用校验过的结果；改变 IK 或模型时使用新的候选目录，避免混用版本。

统一处理入口是 **`tools/process_motion_csv.py`**，内部复用 `tools/prepare_training_data.py` 的筛选与导出实现。两类数据共享
默认规则 **`motion_filter_level_1.json`**（原 `motion_filter_keep_fallup.json`）。
需要使用原严格规则时，显式传入 `--rules motion_filter_level_0.json`。

`--output-dir` 是处理根目录。若输入是 `data/amass/candidates` 且输出根设为 `data/amass`，
处理后的候选写入 `data/amass/processed_candidates`，训练 CSV 写入 `data/amass/train`。

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget \
  python tools/process_motion_csv.py --input-dir data/100style/candidates \
  --output-dir data/100style/cache/csv_processed_v2 --config retarget_100style.json
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget \
  python tools/process_motion_csv.py --input-dir data/amass/candidates \
  --output-dir data/amass/cache/csv_processed_v2 --config retarget_amass.json
```

检查列数、有限值、四元数、30 Hz、帧数与校验值、关节顺序、限位和速度、基座高度和倾角。
**逐帧**用实际足底碰撞几何检查平地支撑：足底高于 2 cm 视为腾空，连续超过 1 秒拒绝；
超过 0.1 秒的短时腾空还必须具有起落地边界，且整机质心的重力抛物线拟合最大误差不超过 6 cm。
足底穿地超过 3 mm 也拒绝。这里检查的是碰撞面的最低点，不是踝关节原点；保留正常短时跳跃，
楼梯、悬停及依赖高处支撑的参考不能因为“没有穿地”就通过。各阈值集中在 `motion_filter_level_1.json`。
每 5 帧另外检查非足部地面穿透；可能依赖道具或其他支撑的名称也会被标记。
报告记录悬空比例、最长悬空时长、足底高度、各腾空区间与拟合误差，以及筛选源码 SHA256。
`CMU__13__13_37` 是本地回归样例：连续悬空约 8.77 秒，必须被拒绝，不通过名字黑名单绕过检测。
只有全部检查通过的动作复制到 train，其他候选保留供复核，原因见各自
`cache/reports/screening_report.json`。单独复核已经后处理的候选时，可运行
`tools/prepare_training_data.py --config <输出根目录>/cache/reports/filter_config.json --rules motion_filter_level_1.json`；
加 `--export` 才更新 train。这个独立筛选命令不做平滑和接地，不能替代统一后处理入口。
自动筛选不证明无抖动、无自碰撞或策略能稳定跟踪，实际训练前仍应预览并评估。
手动测试后不满意的动作，把不带扩展名的完整文件名加入 `motion_filter_level_1.json` 的
`excluded_motions`，再执行导出；同一规则会阻止它再次进入 train。
`cache/reports/training_export.json` 记录导出校验值；后续筛选只清理此前工具导出的旧文件，
遇到手工修改的训练文件会报错保留。导出临时文件放 cache，train 只有最终 CSV。

训练配置的 `motion_dir` 指向本次输出目录的 `train`，例如 `data/amass/cache/csv_processed_v2/train`；
加载器照常重采样至 50 Hz 并做 FK。原有正式 train 目录保留，不自动替换。
不要把 raw、candidates 或 cache 指定为正式训练目录。

### Level 1 楼梯筛选

`motion_filter_level_1.json` 的 `stair_support` 独立定义楼梯规则。先完成足底修正，再检查处理后的 CSV。
同一只脚的速度低于 0.15 m/s、两脚脚底都高于地面 8 cm、骨盆比起始参考高度抬升超过 12 cm，
三项连续同时满足至少 0.3 秒时标记 `stair_support`。起始参考高度取五帧中值滤波后的前九帧中位数。
明确的地形名称可单独触发 `stair_terrain_label`，骨盆漂移指标单独记录供复核。

在 2,535 条处理后的 AMASS 候选上，楼梯专项命中 104 条。已知楼梯 `CMU__36__36_01` 和
`CMU__13__13_37` 均命中；翻跟头 `CMU__90__90_03`、跳绳
`HDM05__tr__HDM_tr_03-10_02_120` 和单腿支撑 `PosePrior__03099__lar3` 均未命中。
专项名单位于 `data/amass/cache/reports/stair_combined_hits.csv`，不含椅子规则的结果。

### CSV → CSV 批量平滑与筛选（推荐入口）

只用原 CSV 即可，不要求输入同名 JSON、AMASS NPZ 或 SMPL-X 模型。
输入固定为项目的 **30 Hz、36 列 G1 CSV**：`base_pos_w[3], base_quat_xyzw[4], joint_pos[29]`。
仍需要项目的 G1 MJCF 来计算足底碰撞面、关节限位和质心。

Linux：

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget python tools/process_motion_csv.py \
  --input-dir data/amass/candidates \
  --output-dir data/amass/cache/csv_processed_v2 \
  --pattern "CMU__*.csv"
```

Windows PowerShell：

```powershell
$env:UV_PROJECT_ENVIRONMENT=".venv-retarget"
uv run --extra retarget python tools/process_motion_csv.py --input-dir data/amass/candidates --output-dir data/amass/cache/csv_processed_v2 --pattern "CMU__*.csv"
```

`--pattern "CMU__*.csv"` 只处理 CMU；省略 `--pattern` 处理输入目录中全部 CSV。
也可将输入换成 `data/amass/train` 或 `data/100style/candidates`，并使用新的输出目录。
选择范围和路径以命令参数为准。
默认 `--config retarget_amass.json` 提供 G1 模型和足部名称，
`--rules motion_filter_level_1.json` 提供平滑、接地修正参数和全部筛选阈值。

流程：**原 CSV → 平滑 → 按原 CSV 的接地分段修正足底高度 → 共同筛选 → 新 CSV**。
关节和基座位置采用二阶 5 Hz 双向零相位滤波；朝向先校正四元数符号连续性，滤波后归一化。
滤波越限用连续幅度收缩处理。`grounding` 配置集中管理接地：先以足底高度的 2% 分位估计整体
偏差，只允许 5 cm 内的基准对齐（超出则不做整体搬移），再识别支撑分段。
支撑帧由对齐后原 CSV 中实际足底碰撞面位于
`[-max_foot_penetration, foot_contact_height]` 的区间确定；无支撑时保留轨迹交给筛选，
不会把持续悬空或深度穿地的动作整体搬到地面。
**此 CSV-only 分段不读取人体标签，与旧 NPZ 辅助平滑的输出不保证逐值一致。**

当前共同限制是：基座倾角 70 度、连续离地 1 秒、质心重力轨迹拟合误差 6 cm；
原有格式、四元数、限位、速度、最低基座高度和接地检查继续生效。
最大关节改动超过 `smoothing.max_joint_change_degrees`（30 度）的平滑结果标记为
`large_smoothing_change`，留在候选供复核，不直接进入 train。所有参数在 `motion_filter_level_1.json`。

输出结构：

```text
data/amass/cache/csv_processed_v2/
  candidates/             # 全部处理成功的新 CSV 与元数据
  train/                  # 筛选通过的新 CSV，只有 CSV
  cache/reports/
    processing_report.json # 来源、参数、处理失败、改变量
    screening_report.json  # 每条通过/拒绝原因与异常时段
    training_export.json   # train 文件校验值
```

脚本不改输入文件，拒绝输入与输出目录相同或相互嵌套；递归输入会把相对路径用 `__` 合成唯一文件名。
相同输入和处理参数校验后复用缓存，并重新执行筛选。改变平滑参数或输入内容时使用新的输出目录；
只调整筛选限制时可以复用原输出目录。处理失败时会记录错误、以非零状态退出，不更新 train。
快动作仍可能被平滑削弱，请预览新 CSV；筛选通过不代表动力学可行。

旧的 `data/amass/cache/cmu_smoothed` 是使用原始人体支撑标签生成的历史测试集，保留用于对照。
新的 CSV-only 批处理使用独立输出目录，避免混用不同接地分段版本。

### 直接查看 CSV 动作

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget \
  python tools/play_motion.py --motion data/100style/candidates/Aeroplane_FW.csv --loop
```

直接赋值 MuJoCo `data.qpos` 并调用 `mj_forward`；不运行策略、PD 或物理步进。
CSV 四元数 `xyzw` 在播放时转换为 MuJoCo 的 `wxyz`。默认 30 fps，`--headless` 可快速检查加载，
关窗或 Ctrl+C 退出；`--loop` 循环播放，`--fps` 和 `--mjcf` 可指定帧率和模型。
100STYLE 遵循 CC BY 4.0，GMR 遵循 MIT，引用与许可见 `THIRD_PARTY_NOTICES.md`。

## 3. 训练配置与启动

所有实验配置放在 JSON 中。仓库 `config.json` 默认 `simulator: "genesis"`。

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis \
  python -m readable_mimic.train --config config.json
```

如果训练 MuJoCo，先在项目根目录复制配置，修改其中的 `simulator` 为 `mujoco`，
并给 `log_dir` 设置单独的目录，例如 `runs/mujoco`，避免覆盖另一个实验：

```bash
cp config.json config.mujoco.json
# 编辑 config.mujoco.json：simulator=mujoco，log_dir=runs/mujoco
UV_PROJECT_ENVIRONMENT=.venv-mujoco uv run --extra mujoco \
  python -m readable_mimic.train --config config.mujoco.json
```

`motion_dir`、`log_dir`、配置中的 `resume` 相对于配置文件目录解析。

`motion_dir` 支持单个目录或目录列表，例如
`"motion_dir": ["data/lafan2/train", "data/amass/train"]`。
多个目录合并为同一个动作库，按配置顺序加载，各目录内按文件名排序。
重复指向同一文件时只加载一次；不同文件使用同一动作名时会报错，需先修改文件名。
训练、评估和 ONNX 导出均使用这套读取方式。采样按合并后的时间 bin 分配，
目录之间的采样比例取决于动作时长和当前困难度采样。
不要直接将根目录配置移到 `runs/main/` 后继续使用原来的相对路径。
训练保存的 `runs/main/config.json` 包含已解析的绝对路径；复制到另一台机器时要检查这些路径。

主要配置：

| 字段 | 含义 |
|---|---|
| simulator | genesis 或 mujoco；必须与运行 extra 匹配 |
| num_envs / iterations | 并行环境数 / 总训练轮数 |
| motion_dir / log_dir | 动作目录 / 本次实验输出目录 |
| simulation | 50 Hz 控制、4 个物理子步及求解器参数 |
| genesis | Genesis 特有选项；默认关闭自碰撞，与 G1 MuJoCo 设置对齐 |
| domain_randomization / observation_noise / reward | 随机化、观测噪声、奖励参数 |
| compile_world_model / compile_actor | CUDA 训练中的 WM、Actor 路径编译开关 |
| allow_tf32 | 允许 float32 矩阵使用 TF32；不是严格 FP32 精度，不使用 BF16/autocast |
| profile_speed | 分阶段同步计时，会增加诊断开销 |

两后端复用 G1 关节顺序、PD 增益、力矩限制、armature、奖励和学习超参数。
摩擦和质心随机化实际写入引擎；积分器和接触求解实现仍有差别，不能视为数值等价。
MuJoCo 专用选项不会全部映射到 Genesis，具体边界见 `CONFIG_PARITY.md`。

## 4. 日志、checkpoint 与继续训练

`log_dir` 下保存完整配置、`metrics.jsonl`、`last.pt` 和独立的编号 checkpoint：

```text
runs/main/config.json
runs/main/metrics.jsonl
runs/main/last.pt
runs/main/checkpoints/iteration_000100.pt
```

`ckpt_every` 控制保存间隔；正常结束也会保存。checkpoint 包含四个模型及标准化统计、
三个优化器、配置、轮次、学习率控制和随机状态；不保存 Buffer 或仿真环境。
恢复后会重新采样 warmup，是 warm restart，不保证与不间断训练逐步完全一致。

将当前配置的 `iterations` 改为大于 checkpoint 轮数的总目标后运行：

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis \
  python -m readable_mimic.train --config config.json --resume runs/main/last.pt
```

也可设置配置中的 `resume`。CLI 的 `--resume` 优先，路径相对于当前工作目录。
网络和算法设置从 checkpoint 恢复；当前配置中的设备、路径、总轮数、保存/日志间隔、
计时/编译/TF32 开关和仿真后端设置仍有效。回退旧 checkpoint 时建议换 log_dir。
历史字段重命名前的 checkpoint 不保证兼容；换物理后端继续训练也不等于精确续跑。

日志中 loss 显示四位小数，其他浮点数三位，`metrics.jsonl` 保留原始精度。
`sim_r` 是训练采样得到的归一化单步奖励，`episode_return` 是已结束 episode 的归一化回报，二者统计口径不同。
计时字段为日志窗口内平均每轮毫秒数：collect、world_model、actor_backward 的汇总由子项相加。
`iteration_ms` 不重复计入汇总，不含日志和 checkpoint；`it/s` 按日志之间的实际墙钟时间计算。
第一次前向/反传可能触发编译，应比较稳定后的日志；正常测速时可关闭 profile_speed。

## 5. Genesis 原生视频评估

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis \
  python -m readable_mimic.evaluate \
  --config runs/main/config.json \
  --checkpoint runs/main/last.pt \
  --motions "walk1_subject1|dance1_subject1" \
  --duration 30 --ghost-base follow --output-dir videos/genesis
```

确认评估配置的 simulator 为 genesis。评估只使用 `--checkpoint` 指定的权重，
不会跟随配置中的训练 resume 再加载另一个 checkpoint。
网络结构取自 checkpoint，EMA Actor 有效时优先使用，否则使用 Actor。
环境、物理后端与数据路径取自评估配置。

Genesis 使用原生相机及默认地面/光照，机器人和透明 ghost 放在独立显示场景，
不改变实际 rollout 的接触或摩擦；使用 PyAV 进程内编码。无需启动 viewer。

## 6. 用 MuJoCo 评估同一个 checkpoint

从根配置复制为 `config.mujoco.json`，设置 simulator=mujoco，并确认 motion_dir 有效。
checkpoint 可以是 Genesis 训练的，无需修改权重：

```bash
UV_PROJECT_ENVIRONMENT=.venv-mujoco uv run --extra mujoco \
  python -m readable_mimic.evaluate \
  --config config.mujoco.json \
  --checkpoint runs/main/last.pt \
  --motions "walk1_subject1|dance1_subject1" \
  --duration 30 --ghost-base follow --output-dir videos/mujoco
```

这是真正的 MuJoCo 物理与渲染，不是只换输出目录。MuJoCo 视频使用棋盘地面。
跨后端评估用于检查差异，不应由画面相似推断动力学一致。

两后端都每条轨迹输出一个 MP4，固定 50 FPS、960×720。
`--duration` 是每条视频的模拟秒数；`--motions all` 导出全部，列表中的 `|` 必须加引号。
每条轨迹随机起点，摔倒或片段结束后在同一轨迹重新随机起步。
`--ghost-base follow` 对齐机器人 xy/yaw，`reference` 保留原始世界轨迹。

评估时可用 `--motion-dir` 覆盖配置里的动作目录。省略该参数时沿用配置中的 `motion_dir`。
覆盖仅对本次评估生效，训练配置文件不会被改写。`--motions` 从评估使用的目录中按动作名匹配。

例如，用 BONES-SEED 训练的 checkpoint 评估 LAFAN1 动作：

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis \
  python -m readable_mimic.evaluate \
  --config runs/boneseed/config.json \
  --checkpoint runs/boneseed/last.pt \
  --motion-dir data/lafan1_g1 \
  --motions "walk1_subject1|dance1_subject1" \
  --duration 60 --ghost-base follow --output-dir videos/genesis/boneseed
```
评估关闭训练噪声和随机化：摩擦为 1.0，关节偏移和质心偏移为零。
视频生成不等待实时；此命令是可视化 rollout，不是完整动作的标准评测分数。
Linux 无 DISPLAY 时使用离屏渲染；MuJoCo 可显式设置 `MUJOCO_GL=egl`，Genesis 原生相机使用其离屏后端。

## 7. 独立 ONNX sim2sim

独立部署代码位于 `src/readable_mimic/deployment/`，详见该目录的 README。
播放器只用 NumPy、ONNX Runtime 和原生 MuJoCo，不调用训练 Env，不导入 Torch。

```bash
UV_PROJECT_ENVIRONMENT=.venv-deploy uv sync --extra deploy --locked
UV_PROJECT_ENVIRONMENT=.venv-deploy uv run --extra deploy \
  python -m readable_mimic.deployment.export_onnx \
  --checkpoint runs/main/last.pt --config runs/main/config.json --output exports/policy.onnx
UV_PROJECT_ENVIRONMENT=.venv-deploy uv run --extra deploy \
  python -m readable_mimic.deployment.play_mujoco \
  --model exports/policy.onnx --motions "walk1_subject1|dance1_subject1" --duration 30
```

导出 ONNX、JSON 控制配置和 NPZ 参考动作三个配套文件；默认使用 EMA，标准化与 reference skip 包含在 ONNX 中。
MJCF/meshes 仍需保留，迁移后可用 --mjcf 指定资产路径。播放默认打开 viewer，服务器使用 --headless。
可编辑导出的 JSON 中 friction、kp_scale、kd_scale 测试参数偏差；不把这些物理参数输入 Actor。
这是独立部署测试，不替换已有 evaluate 的原生视频路径。

## 8. 验证

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis pytest -q
UV_PROJECT_ENVIRONMENT=.venv-mujoco uv run --extra mujoco pytest -q
uv lock --check
```

可选后端未安装时，对应测试会跳过。测试包含 FK 数值与梯度、编译图、Replay 窗口、
训练/续训、速度统计、视频帧数与 reset；Genesis 测试实际运行 CPU 物理。
原生 Genesis 相机和 MP4 编解码另已在本机执行过真实 smoke test；不代表已验证 Linux/5090 全部驱动组合。

## 模块与数据约定

| 文件 | 职责 |
|---|---|
| trainer.py / updates.py | 采样与训练调度 / WM、Actor、Critic 更新 |
| env.py | 共用 obs、reset、reward、transition 流程 |
| sim.py / sim_mujoco.py / sim_genesis.py | 时间常量与 xi / 各物理后端 |
| evaluate.py / render_genesis.py | 评估、MuJoCo 视频 / Genesis 原生视频 |
| data_transforms.py | obs、command、history、Critic 输入与训练目标转换 |
| actor.py / critic.py / world_model.py | 三个网络 |
| motion.py / kinematics.py / task.py | 参考动作 / 原版 FK / 奖励和终止 |
| buffer.py / mirror.py / optimizers.py / timing.py | 回放 / 镜像 / 优化器 / 计时 |
| robot.py / g1/g1_constants.py | 通用机器人描述 / G1 关节与驱动参数 |

数据使用 `ref_`、`base_`、`joint_pos`、`joint_vel`、`last_action` 等名称；
`_w` 表示世界系，`_heading` 表示 yaw 坐标系，`body_*_w` 对应 link 原点。
xi 顺序为 `[friction, joint_pos_offset, center_of_mass_offset]`，Buffer 保存原值，
WM/Critic 输入处归一化；Actor 使用 history 与 command。
固定索引、偏移范围和归一化尺度在初始化构建，不缓存随机采样或正在更新的统计。

参考 BlinkMimic commit `d264658d6c9ce61fb52f9f0f8985a369f3ccc409`，保留 LICENSE 和第三方声明。
未实现失败优先/probe reset、AMP、手工 CUDA Graph、fused Adam 或异步 checkpoint。
更多超参数及算法边界见 `CONFIG_PARITY.md`。


CSV 筛选中的 `unsupported_support` 只针对近静止坐姿，不再直接拒绝动态质心出界。
必须同时满足：双侧大腿接近水平（竖直分量/大腿长度不超过 0.65）、有脚底接近地面、
质心速度不超过 0.15 m/s、质心加速度不超过 1.5 m/s²、两脚速度均不超过 0.12 m/s，
且质心水平投影超出脚底支撑区域 0.05 米，连续超过 0.5 秒。
所有阈值和大腿身体名称统一位于 `motion_filter_level_1.json`；腾空、运动或离开坐姿会中断计时。
这是外部支撑依赖的保守几何启发式，不代表完整动力学验证，也不能识别所有坐椅子动作。
报告保留最大质心出界距离，以及满足上述全部条件的连续区间和最长时长。
在 `process_motion_csv.py` 的共用筛选阶段执行，已有平滑缓存仍会重新筛选。
重跑原命令后，先前导出且未被手工修改的不合格 CSV 会从输出的 `train/` 移除；原始候选保留。
基座倾角与短时腾空的抛物线拟合偏差只作为报告指标，不作为拒绝条件。
仍拒绝超过允许时长的连续悬空、首尾无法核验的较长腾空、穿地、外部支撑依赖以及数据格式/关节限位等错误。

### BONES-SEED G1

从项目根目录运行。输入是解包后的 G1 CSV 目录，支持递归查找。

```bash
uv run --extra retarget python tools/prepare_boneseed.py --input-dir /path/to/g1/csv --output-dir data/boneseed
```

先试跑时加 `--pattern '*walk*.csv' --limit 5`，并使用单独的输出目录。只做格式转换时加
`--convert-only`。`converted/` 是 30 Hz、无表头的 36 列 G1 CSV，`processed/train/`
是通过共用平地筛选的训练 CSV。训练时把运动目录指向 `processed/train/`。
`boneseed_conversion.csv` 记录名称拒绝原因，`processed/cache/reports/screening_report.json`
记录几何筛选结果。仅转换或全部被名称拦截时只生成转换阶段输出。

名称规则参考 [Uni-SuperMimic BONES-SEED 筛选](https://github.com/Motphys/Uni-SuperMimic/blob/main/src/unisupermimic/data/boneseed.py)，
仅选用楼梯、外物支撑等相关词，配置在 `motion_filter_level_1.json` 的 `boneseed` 段。
几何检查沿用本项目的持续悬空、落地和坐姿支撑规则。无标签楼梯的识别取决于这些几何条件。


### 执行器目标延迟

训练配置 `domain_randomization.action_delay_max_ms` 支持 0、5、10、15、20 ms，
默认 20 ms。每个并行环境在 reset 时均匀采样一个物理步延迟，episode 内保持固定。
设为 0 可关闭随机延迟，并使用原有 world model / critic 输入维度。

Policy 每 20 ms 输出一次动作。Genesis 使用 dt=0.005、substeps=1，
每个控制周期外部推进四步；MuJoCo 同样每周期推进四个 5 ms 物理步。
延迟 10 ms 时，前两步沿用上一位置目标，后两步执行新目标。
Reset 的旧目标取实际初始关节姿态。

启用延迟后，G1 的 xi 从 40 维变为 41 维，末项为物理步数 0–4；
buffer 额外保存 previous_target，world model 和 critic 接收该目标相对当前关节的位置误差。
四个物理步均结束后，当前下发目标成为下一周期的 previous_target。
观测中的 last_action 仍表示上一条下发动作。启用延迟需要重新训练 world model 和 critic。

评估与 ONNX 播放使用 `--dr dr.json`，其中 `action_delay_ms` 为固定延迟值，
例如 10.0。省略该配置时使用标称零延迟。模型困难度排名使用标称零延迟。


#### 基于 MorphMimic 的延迟建模改进

执行器延迟的采样方式参考 MorphMimic。该项目在物理步尺度延迟位置目标，
默认范围为 0–20 ms，每个 episode 内保持固定，标称评估使用零延迟。
本项目在此基础上增加显式延迟状态，作为 world model 与 critic 的输入，
改进目标是减少隐藏执行器状态给动力学预测和价值估计带来的不确定性。
参考版本为提交 `770394b4a0cad9effbf807a6c03435d1699733d0`。
[MorphMimic 延迟配置](https://github.com/lzyang2000/morphmimic/blob/770394b4a0cad9effbf807a6c03435d1699733d0/src/morphmimic/env/env_cfg.py)

MorphMimic 的 world model 使用当前物理状态、当前动作、33 维 xi 和可选形态参数；
xi 包含摩擦、编码器偏置和躯干 COM 偏移。其 world model 与 critic 输入未显式包含
采样到的执行器延迟或待执行的位置目标队列。本项目为 xi 增加延迟步数，
并在 replay 中记录 `previous_target`，将其相对当前关节位置的误差提供给
world model 和 critic。
[MorphMimic world model](https://github.com/lzyang2000/morphmimic/blob/770394b4a0cad9effbf807a6c03435d1699733d0/src/morphmimic/model/world_model.py) ·
[MorphMimic critic](https://github.com/lzyang2000/morphmimic/blob/770394b4a0cad9effbf807a6c03435d1699733d0/src/morphmimic/model/policy.py)

设计依据是执行器目标缓冲会影响后续运动。例如，两条样本的当前关节位置、
速度和新目标相同，但旧目标或延迟不同，下一控制周期的状态仍可能不同。
在最大延迟不超过一个控制周期的当前设置下，上一条目标和延迟步数能够描述
这一段目标切换过程。Reset 时使用实际初始关节姿态初始化旧目标；
imagined rollout 中沿用相同的目标历史更新规则，并保留跨步梯度。
Critic 也读取该历史状态，以区分后续执行目标不同的状态。

这是相对于参考实现的建模扩展，其实际训练收益需要消融实验验证。
新增输入增加了 replay 存储、模型输入维度和训练成本，启用时需要重新训练
world model 与 critic。验证时应固定物理延迟分布、数据集和训练预算，
比较“仅仿真延迟”和“仿真延迟加显式延迟状态”两种设置，
检查多步预测误差、梯度稳定性、跟踪质量和达到目标成功率所需的训练时间。


### 固定楼梯接触条件训练与双来源评估

```bash
python tools/label_contacts.py --config config.stairs.json
python -m readable_mimic.train --config config.stairs.json

python -m readable_mimic.evaluate --config config.stairs.json --checkpoint runs/stairs_contact/last.pt --terrain-source geometry --start-frame 0 --ghost-base reference --seed 0 --output-dir videos/stairs_contact
python -m readable_mimic.evaluate --config config.stairs.json --checkpoint runs/stairs_contact/last.pt --terrain-source lidar --start-frame 0 --ghost-base reference --seed 0 --output-dir videos/stairs_contact
```

两次评估使用同一个 checkpoint，分别输出 `reference.geometry.mp4/.json` 和 `reference.lidar.mp4/.json`，不会覆盖。
JSON 记录所用的 terrain_source。省略 --terrain-source 时沿用 checkpoint 的训练来源。
评估关闭额外扫描噪声和 episode 高度偏移；LiDAR 自身的测距噪声仍按保存的 lidar.noise_std 配置。
比较时保持 seed、起点、DR 和仿真后端一致；可给两条命令都添加同一个 --dr dr.json。

`policy_command="contact"` 启用接触条件输入；普通 config.json 继续使用原 motion command。
actor 使用 5 帧本体历史（5×93）、9×7 局部高度扫描（63）、九个接触目标（27）和 goal（3），合计 558 维。
无效或超出局部范围的接触目标置零，不再输入未来参考关节姿态，也不使用 ref action skip。
critic 使用当前无噪声本体状态、基座线速度、17×11 扫描、参考运动学、九个参考身体位置与接触标志，
另保留 xi 和延迟目标误差；当前配置为 453 维。
WM 使用原动力学状态、当前 action、xi、延迟目标误差和 17×11 扫描，当前配置为 357 维。
两种来源使用相同的扫描接口、10 cm 网格、基座 yaw 坐标和相对基座高度，不改变 actor 权重或输入维度。

#### 训练默认 geometry

config.stairs.json 默认 `terrain_source="geometry"`，直接从当前固定楼梯几何获取局部高度。
训练不创建雷达或点云地图，也不为 replay 分配地图快照。WM/critic 和 imagined rollout 按当前/预测位姿重新查询干净几何。
仅 actor 扫描使用 `height_scan_noise.uniform=0.1`（每格每步均匀 ±0.1 m）和
`height_scan_noise.episode_bias=0.05`（每次 reset 采样一个 ±0.05 m 的整幅高度偏移，episode 内固定）。
参考论文表 S2 的 tracker 扫描扰动和 Z 漂移范围；这里仅实现扫描高度随机化，并未实现完整里程计延迟/漂移模型。
`height_scan_noise.unknown_fraction=[0.0,0.45]` 在训练时随机遮掉连续矩形区域，目标面积比例在该范围采样；
`unknown_probability=0.5` 让约一半的训练命令保留完整扫描，另一半施加缺失增强。
离散网格的实际缺失比例可能略有不同。缺失值与 LiDAR 一样编码为 -4 m，且不叠加高度噪声或偏移。
这是针对当前模拟 LiDAR 缺失输入的廉价增强，不是论文明确给出的训练设置，也不是精确雷达可见性模型。
WM/critic 仍读取干净几何，评估不施加这种人工遮挡；[0,0] 可关闭。
仅有小幅高度噪声的几何 checkpoint 不保证能直接迁移到存在大量未知单元的 LiDAR 输入，需重新训练或续训验证。

高度偏移与 transition 一起存入 replay，imagined rollout 延用采样起点所属 episode 的偏移，每步重新采样逐格噪声。
普通 proprioception 噪声仍按原配置。两个幅度均设为 0 可关闭扫描随机化。

接触版 geometry/lidar 具有相同网络输入格式，可以选择切换来源续训，replay 仍按原逻辑重新收集；
切换后的感知分布不同，性能需要重新评估。旧 motion-command checkpoint 不能当作接触命令 checkpoint 续训。
训练保持 29 关节、既有 actor 网络、tracking 奖励、梯度优化和随机起点策略；
并未实现论文 PPO、逆向课程或 Stage-2 planner。
`contact_goal_lookahead_s` 默认固定 1.0 秒，可配置在 [0.5,1.5] 秒。
reset 水平平移和 roll/pitch 扰动为 0，yaw 为 ±0.02 rad，根高度 ±0.005 m，关节初始角 ±0.02 rad。
随机起点不按支撑标签筛选，腾空帧也可初始化；参考接触标签仍用于接触奖励。

#### lidar 感知验证

`--terrain-source lidar` 评估时使用头部 LiDAR → 射线首次命中点云 → 3 cm 地图 → 局部扫描。
也可以把训练配置的 terrain_source 改成 lidar 做感知训练消融；该模式计算和存储开销较大。
传感器安装在 head_link，局部偏移 [0,0,0.56] m；该模型 head_link 原点低于头顶。
传感器坐标系 FOV 为水平 360°、垂直 [-7°,52°]，每次 20000 条射线、10 Hz、量程 0.1–6 m。
视场与典型点率依据 [Livox MID-360 官方规格](https://www.livoxtech.com/mid-360/specs)。
安装旋转 `rotation_rpy_deg=[180,30,0]` 是本项目为向下观察选择的外参，不是已核实的论文安装外参。
这是虚拟扫描模式，不是 MID-360 的精确光学/时序仿真。

当前射线后端支持静态平面和轴对齐 box，前方表面会遮挡后方表面；尚未模拟机器人自身遮挡。
使用仿真位姿作为理想里程计，点云融合至逐环境 6×3 m 地图；reset 清空对应环境地图，出界后重新建图。
暂用几何融合和 9 cm 邻域最小值填补，仍无观测证据的单元保持未知，不用几何真值补齐。
未知值在模型扫描输入中编码为 -4 m，查询同时返回有效标志供后续 planner 使用。
未实现论文 DLIO、学习式不确定性融合或多层梯子保护先验，不能视为完整论文感知复现。
`ElevationMap.integrate` 是点云入口，`grid_filter` 是后续学习式过滤接口。

LiDAR 训练时，replay 保存每条 transition 的 187 个 FP16 世界高度（NaN 表示未知）和 5 维 FP32 锚点；
4096 环境、1000 步 buffer 的额外存储约 1.50 GiB。NaN 在扫描查询中转换成有限哨兵值，不直接进入网络。
imagined rollout 只查询采样起点的感知地图快照，不读取未来测量或实时地图。

头部雷达和射线预览：
```bash
python tools/play_motion.py --scene assets/acp_stairs/scene.xml --motion assets/acp_stairs/reference.npz --lidar --loop
```
蓝色圆柱为可视化传感器，不额外增加质量；绿色线为命中，淡蓝线为未命中，红点为回波。
仅抽样显示最多 64 条射线，实际测量使用配置中的全部射线。
ONNX 导出保存训练来源与 LiDAR 配置，MuJoCo 播放也支持 `--terrain-source geometry|lidar`。

接触标注需按最终楼梯/机器人运行 tools/label_contacts.py 重新生成，加载时校验机器人、轨迹哈希与场景参数。
工具只使用碰撞几何，检查距离见证点位于地形表面，容差 15 mm、允许穿透 5 mm、
身体原点速度 ≤0.3 m/s，最短接触段 0.2 s。未来 1.5 s 内选最早有效段，以段起始地形点作为目标。
这是几何接触近似，不是力传感真值；成功上楼和落脚仍需物理评估。

#### 编译与感知性能

楼梯配置保留 `compile_actor=false`，使涉及全身 FK 的 reward 路径使用 eager，绕开之前的 Triton 反向内核问题。
`compile_actor_step=true` 独立编译 actor 步进、policy surrogate 和 critic 特征；`compile_world_model=true` 保留 WM 编译。
独立步进做过 CPU AOT 梯度一致性检查，实际 CUDA/Triton 仍需在训练 GPU 验证；若失败可将 compile_actor_step 设为 false。

LiDAR 路径只计算安装点 FK 链，按 lidar.batch_size（默认 128）分批，移除了逐批 recenter GPU 同步；
7×7 填补用等价的两次一维过滤，局部 reset 只更新对应快照。
profile_speed=true 时 collect_lidar_ms 单独统计感知更新；reset 的重新测量计入 collect_finalize_ms。
CPU 4 线程、128 环境、20000 射线对照：扫描约 1724 → 973 ms，掩码一致、高度在 1e-6 内一致；不代表 GPU 整轮提速。
可独立测量 GPU 感知开销：
```bash
python tools/benchmark_lidar.py --config config.stairs.json --device cuda --num-envs 4096 --batch-size 128
```

LiDAR 评估很早失败时，可加入 `--scan-diagnostics`。它在第一帧输出并保存已知覆盖率、
扫描归一化幅度、动作最大值及动作与几何输入对照的差异。
`diagnostic_only_oracle_fill_delta_vs_geometry_l2` 仅用于离线归因：将未知格替换为几何值后比较动作，
该对照动作从不送入物理控制，不是 LiDAR 模式的输入补齐或回退。
如果原动作差异大、该对照差异接近零，说明缺失格编码比已知区域测量误差更值得优先排查。


### PHP Parkour 原始动作/地形播放

已下载的压缩包位于 data/php_parkour。先解压目标 bundle，再直接播放原始 motion NPZ：
```bash
python tools/unpack_php_parkour.py --bundle low-step
python tools/play_motion.py --motion data/php_parkour/low-step/forward_walk0.5s_step0.5s_motion.npz --loop
```
播放器自动加载同名 *_terrain.npy，默认使用所有 box 的同一个变体 0。
`--terrain-variant 1` 可选择另一组完整地形；`--terrain-file path.npy` 可显式指定。
盒子按原位置、wxyz 四元数和完整尺寸绘制，不丢弃旋转或把不同变体混在一起。
支持准备好的 joint_pos[36] 格式，也支持有 joint_names/body_names 的 joint_pos[29] 格式，按名称映射到本项目 G1 顺序。
PHP fps 来自文件，本批 low-step 数据为 50 Hz。原始压缩包和动作数值不修改。

bundle 可选 locomotion、low-step、high-step、low-climb-76、high-climb-76；--bundle all 可解压全部动作包。
motion-matching 的 database *.bin 是另一种数据库格式，不通过此播放器加载。
上游格式说明：https://github.com/amazon-far/php_parkour/blob/main/motion_matching/README.md

原始 PHP 目录不能直接替换 config.stairs.json 的 motion_dir；使用下方一键准备生成训练格式和地形绑定。
现有虚拟 LiDAR 后端只支持轴对齐地形，PHP 多地形目前使用 geometry 输入，旋转地形播放暂不使用 --lidar。

### PHP Parkour 一键准备、播放和训练

五个压缩包放到 `data/php_parkour/` 后，在项目根目录只需运行这一条（Linux 服务器）：

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget python tools/prepare_php_parkour.py
```

自动完成解压 → 轨迹修复及重试 → 全变体穿透检查 → 独立碰撞检查 → 接触标注 →
生成 `data/php_parkour_ready/` 和 `config.php_parkour.json` → 通过实际训练数据加载器检查 actor、WM、critic 输入。
无需图形界面；CPU 并行数默认最多 8，可加 `--workers 4`。中断后重新执行同一条命令，复用已验证结果。

准备完成后，直接播放或开始联合训练：

```bash
python tools/play_motion.py --php --loop
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis python -m readable_mimic.train --config config.php_parkour.json
```

有桌面的电脑也可以在准备命令末尾加 `--play`，完成后自动打开示例播放器。
无桌面的服务器可用 `python tools/play_motion.py --php --headless` 验证播放路径。
如果希望**从压缩包一直到启动训练都只执行一条命令**，直接运行：

```bash
UV_PROJECT_ENVIRONMENT=.venv-retarget uv run --extra retarget python tools/prepare_php_parkour.py --train
```

工具会在数据准备完成后自动切换到独立的 `.venv-genesis` 启动训练，保留当前终端日志。
`--train` 和 `--play` 二选一；不带任何一个时，只准备好数据和训练配置。

本版本保留全部 296 条 motion，使用已修复的地形变体 0；需复查的轨迹在 manifest/ready.json 中保留标记，
不会静默删除。`data/php_parkour_ready/motions/` 中每条训练 motion 都有独立的配套 terrain NPY，
可用 `--motion` 播放任意一条。当前本地结果有 14 条需复查，并不代表所有参考动作都已完全无穿透或动力学可行。

Genesis 在一次构建中使用异构 box 槽位，把每条 motion 对应的地形分配给固定环境组；
4096 环境重复覆盖这些组合，reset 在对应 motion 内采样起点。模型排名的 reset 也限制在各自 motion 内。
actor、WM、critic 的扫描均查询该样本的地形；replay 根据已保存的 motion 帧恢复地形，WM 镜像增强同时镜像 box。
训练接口及输入维度保持现有接触策略设计。准备流程已在 CPU 验证，4096 环境的 Genesis/CUDA 运行性能需在训练服务器验证。

`config.php_parkour.json` 首次从楼梯配置生成；再次准备会保留其中的训练超参数，更新数据路径。
`data/` 不随 Git 提交；服务器放好上述压缩包即可。若缺少 G1 XML/标准网格，一键工具会从项目原有数据源补齐
（需要联网），已有可用模型则直接复用；不必手动复制本地生成的 ready 数据。
当前多地形训练使用 Genesis + geometry。策略评估一次选择一条 motion，例如：

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis python -m readable_mimic.evaluate --config config.php_parkour.json --checkpoint runs/php_parkour/last.pt --motions low-step__forward_walk0.5s_step0.5s_motion --terrain-source geometry --output-dir videos/php_parkour
```

评估其他地形变体，在上述命令加 `--terrain-variant 1`（可选 0–9）。它会加载该 motion 配套 NPY 的
同一组 box 变体，同步切换物理场景和高度扫描，并在内存中按新场景重新标注参考接触目标。
不会覆盖准备好的训练文件，也不会重新 IK 或修改参考 motion。显式指定变体时输出文件带
`.variant1.geometry` 等后缀，避免覆盖默认结果；不指定参数时仍使用准备好的变体 0 和接触标注。

将 `--terrain-source geometry` 换成 `--terrain-source lidar`，可用头部模拟雷达评估同一场景，
也可与 `--terrain-variant` 同用。雷达支持 PHP 的旋转 box，以首次命中点云累积高度图；
不会直接读取完整地形高度补齐不可见区域。接触目标仍来自参考标注，LiDAR 只替换局部高度感知。

当前训练只使用变体 0，因此其他变体属于**已知动作上的地形泛化评估**，并非新动作或完整 planner 的泛化测试。
接触目标仍由参考轨迹和新地形几何提供，属于给定参考接触指令的 tracker 测试。
显式指定变体时，日志及结果 JSON 的 `terrain_evaluation` 记录变体、标注来源和参考轨迹在新场景中的穿透统计。
其中 `geometry_changed_from_prepared` 标明几何是否真的不同；空地形的多个变体相同，换编号并不能测试泛化。
`ref_geometry_clear_5mm` 只说明参考轨迹穿透不超过 5 mm；不保证有足够支撑或动力学可行。
如果新变体本身与参考轨迹冲突，失败不能只归因于策略泛化不足。

<details>
<summary>高级：手动分步修复、参数与报告说明</summary>

### PHP Parkour 离线轨迹修复（手动）

#### Linux 服务器准备

以下命令均在项目根目录执行。修复使用 CPU 上的 MuJoCo 和 SciPy，不需要启动 Genesis、CUDA 或图形界面。
服务器需要完整项目（包含 `src/readable_mimic`、`tools/refine_php_motions.py`、
`tools/play_motion.py` 和 `tools/unpack_php_parkour.py`），不能只复制修复脚本。
另外准备完整的 `data/g1_description` 机器人 XML/网格，以及 `data/php_parkour` 下的五个原始动作压缩包：

```text
php-motions-locomotion-v1.tar.gz
php-motions-low-step-v1.tar.gz
php-motions-high-step-v1.tar.gz
php-motions-low-climb-76-v1.tar.gz
php-motions-high-climb-76-v1.tar.gz
```

`data/` 不随 Git 提交，需要单独同步。若已经解压了全部 motion/terrain 配对文件，可以跳过解压步骤。
为离线工具单独建立环境，避免 `uv` 切换 extras 时影响正在训练的 `.venv-genesis`：

```bash
cd ~/readable-mimic
export UV_PROJECT_ENVIRONMENT=.venv-retarget
uv sync --extra retarget
uv run --extra retarget python tools/unpack_php_parkour.py --bundle all
```

后续命令在同一个终端执行；新开终端后需要重新执行 `export UV_PROJECT_ENVIRONMENT=.venv-retarget`。
这里的计算不会使用 GPU，但安装环境时仍会按项目锁定配置安装 PyTorch 及其依赖。

#### 先试一条，再处理整批

```bash
uv run --extra retarget python tools/refine_php_motions.py \
  --filter low-step/forward_walk0.5s_step0.5s --limit 1 --workers 1
```

确认有输出后，依次运行整批修复和两轮重试。默认读取 `data/php_parkour`，默认输出到
`data/php_parkour_refined`；下面显式写出输出目录，便于替换：

```bash
uv run --extra retarget python tools/refine_php_motions.py --output data/php_parkour_refined --workers 8
uv run --extra retarget python tools/refine_php_motions.py --output data/php_parkour_refined --iterations 48 --workers 8
uv run --extra retarget python tools/refine_php_motions.py --output data/php_parkour_refined --iterations 48 --clear-weight 10000 --workers 8
```

`--workers` 是 CPU 进程数，不是环境数或 GPU 数。可从 4 或 8 开始，按服务器 CPU/内存调整；
在服务器并行训练时可以调小。两轮重试跳过已通过的轨迹，仅处理未通过且需要新参数/更多迭代的轨迹，
并保留质量更好的结果。原 motion 和 terrain 文件不覆盖。

#### 独立检查与报告

整批完成后，可独立检查 MuJoCo 实际生成的碰撞接触，交叉验证距离查询的结果：
```bash
uv run --extra retarget python tools/refine_php_motions.py --output data/php_parkour_refined --audit-only --workers 8
uv run --extra retarget python tools/refine_php_motions.py --output data/php_parkour_refined --summarize-only --workers 4
```
该检查仍是逐帧几何检查，不运行控制器或动力学 rollout；结果写入 `physics_collision_audit`，
并进一步收紧 `accepted_geometry` 与各变体的 `geometry_clear_5mm`。
最后的汇总命令还会写入逐项 `quality_checks`。重试若改写了轨迹，需要在重试完成后重新运行碰撞检查。

查看完成数量、通过数量和需复查名单：

```bash
uv run --extra retarget python - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("data/php_parkour_refined/refinement_report.json").read_text())
for key in ("total", "expected", "complete", "accepted_geometry", "physics_audited", "geometry_clear_pairs_5mm"):
    print(f"{key}: {report[key]}")
print("Needs review:")
for motion in report["needs_review"]:
    print(motion)
PY
```

本批数据完整处理时 `total=expected=296`、`complete=true`；碰撞检查全部完成时 `physics_audited=296`。
命令成功退出不表示所有 motion 都通过几何阈值，仍要检查 `accepted_geometry` 和 `needs_review`。

#### 断开 SSH 后继续运行

也可以在完成环境准备和解压后，将整套流程放到一个后台任务里顺序执行。
不要同时启动多个修复任务写同一个输出目录；以下流程遇到执行错误会停止：

```bash
mkdir -p outputs
nohup bash -c '
set -e
export UV_PROJECT_ENVIRONMENT=.venv-retarget
uv run --extra retarget python tools/refine_php_motions.py --workers 8
uv run --extra retarget python tools/refine_php_motions.py --iterations 48 --workers 8
uv run --extra retarget python tools/refine_php_motions.py --iterations 48 --clear-weight 10000 --workers 8
uv run --extra retarget python tools/refine_php_motions.py --audit-only --workers 8
uv run --extra retarget python tools/refine_php_motions.py --summarize-only --workers 4
' > outputs/php_refine.log 2>&1 < /dev/null &
echo "PID: $!"
```

用 `tail -f outputs/php_refine.log` 查看进度。中断后重新运行同一流程，工具会复用已经保存的逐 motion 结果。
每条轨迹完成后保存结果，不会恢复中断时尚未完成的单条 IK 迭代。

#### 参数与输出约定

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--input` | `data/php_parkour` | 已解压的原始 motion 根目录，递归查找 `*_motion.npz` |
| `--output` | `data/php_parkour_refined` | 修复数据及报告目录；不能与输入目录相同或相互嵌套 |
| `--workers` | 4 | CPU 并行进程数 |
| `--iterations` | 12 | 整段 IK 优化迭代次数 |
| `--clear-weight` | 1000 | 穿透惩罚权重 |
| `--variant` | 0 | 优化所使用的完整地形变体编号 |
| `--filter` | 空 | 按相对路径子串筛选，例如 `low-climb-76/` |
| `--limit` | 不限制 | 本次最多处理的 motion 数量 |
| `--audit-only` | 关闭 | 对已有输出运行独立碰撞检查，不重新优化 |
| `--summarize-only` | 关闭 | 从已有逐 motion 报告重建汇总，不重新优化；与 audit-only 互斥 |

自定义输入位置时，例如 `--input /mnt/datasets/php_parkour --output /mnt/datasets/php_parkour_refined`，
后续重试、检查和汇总也需传入同样的两个目录。
改变机器人、原始 motion、地形或优化变体时，应使用新的输出目录；旧结果的身份校验会阻止混用。

输出仍是分开的配对文件：`*_motion.npz` 保存轨迹，`*_terrain.npy` 保存地形，
`*_refinement.json` 保存该条轨迹的修复/检查结果。总报告为 `refinement_report.json`。
有图形界面的本地电脑可以播放修复结果；无桌面的服务器可以只验证读取和逐帧播放路径：

```bash
uv run --extra retarget python tools/play_motion.py --motion data/php_parkour_refined/low-step/forward_walk0.5s_step0.5s_motion.npz --headless
```

本地交互播放将 `--headless` 换为 `--loop`。`--terrain-variant 1` 可检查另一套配对地形。

#### 修复方法与适用范围

思路参考 [Acp_supermimic_vibed 的 refine_motion.py](https://github.com/bytepioneerX/Acp_supermimic_vibed/blob/main/supermimic/acp/refine_motion.py)。
这里用本项目 G1 的真实碰撞几何和 MuJoCo 距离/雅可比，整段联合优化浮动基座与关节，
平衡原身体位置、非穿透、推断出的原始支撑接触，以及修正量的一阶/二阶时间平滑。
接触来自几何距离、身体速度和持续时间，不代表支撑力；腾空段不强行贴地。
不增加对方的手部碰撞体，也不修改训练奖励、DR 或网络。

默认对地形变体 0 修复（`--variant` 可选择其他变体），随后检查全部十个变体的穿透情况。
输出保留原目录结构、joint_names 顺序及配套地形，重算身体位姿和关节/身体速度；原数据不覆盖。
`refinement_report.json` 和逐 motion 的 `*_refinement.json` 记录修复前后误差、姿态改变量和各变体检查结果。
`accepted_geometry` 要求所选变体穿透不超过 5 mm、原接触段距离误差 P95 不超过 15 mm、
基座位置最大改动不超过 15 cm、关节最大改动不超过 0.6 rad。这只是几何检查，仍需播放和物理验证。
其他变体的 `geometry_clear_5mm` 仅表示穿透检查通过，不等于接触、支撑或动力学全部合法。

相同命令可以断点续跑；提高 `--iterations 48` 时跳过已通过的轨迹，只重试未通过的轨迹，保留质量更好的结果。
`--clear-weight 10000` 可在重试时增加穿透惩罚；不会放宽关节限位或验收阈值。
`--filter low-step/ --limit 1 --workers 1` 可先试一条。
指定 filter/limit 时写 `refinement_subset_report.json`，不覆盖全量汇总。
分组处理后可用 `--summarize-only` 从逐 motion 报告重建全量汇总，并验证已有碰撞检查的输出文件哈希。
旧接触标注会删除；接入多地形训练前，需要为最终轨迹和对应变体重新生成接触标注，不能直接用当前固定楼梯的标签。
一键准备流程已经包含此标注步骤；手动修复结束后可以直接运行一键准备，复用修复结果并补齐训练数据。

PHP 配置通过 `self_collision_reset` 排除自穿透帧前后各 50 个训练帧（50 Hz，各 1 秒，包含边界）：

```json
"self_collision_reset": {"enabled": true, "threshold_mm": 1.0, "margin_frames": 50}
```

实际重置时统一调用 `ReferenceMotion.select_start_frames(candidates)`：合法候选保持原样，非法候选
优先在原 bin 中随机选择合法帧；整个 bin 都非法时，在同一 motion 中选择，不会串到其他地形。
普通采样、模型排序和失败采样仍负责提出候选，不各自实现自碰撞过滤。模型排序启用时保留其末尾预留长度。
actor 的 replay 想象起点和 WM 数据采样不受此功能限制，motion 轨迹也不截断；评估显式起点保持原样。
第一次启动使用项目 MJCF 和 MuJoCo 检查源姿态（不等于 Genesis 过滤完全复现），
结果按源姿态、fps、机器人 XML 和阈值缓存到 motion 目录的 `.self_collision_cache`；后续启动复用。
若某条动作没有合法起点则报错。DR 扰动后的姿态不保证无碰撞；关闭 `enabled` 即恢复原候选起点。

</details>

### 独立接触指令评估

`evaluate_contact` 使用原生 MuJoCo 运行 contact checkpoint，从任务 JSON 读取初始站姿、地形和接触阶段。

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis python -m readable_mimic.evaluate_contact --checkpoint runs/php_parkour_compile_actor/last.pt --task contact_task.stand.json --terrain-source lidar --duration 120 --output outputs/contact_eval.json
```

`--headless` 可关闭窗口。`--terrain-source geometry` 使用精确场景扫描进行对照。
`contact_task.stand.json` 是平地站立接口示例，可复制后配置新地形与目标。`boxes` 每项为
`[x,y,z,qw,qx,qy,qz,size_x,size_y,size_z]`（完整尺寸）。`initial_base_pos`、可选的
`initial_base_quat`（wxyz）和 `initial_joint_pos` 定义起始姿态，省略关节位置时使用机器人默认站姿。

每个 stage 提供九个世界坐标 `targets` 和对应的 `valid`，顺序为左脚踝、右脚踝、左膝、右膝、
左手腕、右手腕、左肘、右肘、骨盆。坐标对应这些 link 的原点。另提供 `goal_xy` 和世界朝向 `yaw`（弧度）。
所有有效目标距离小于 `contact_tolerance`（默认 0.08 m），且基座抵达 `goal_xy` 的
`goal_tolerance`（默认 0.2 m）范围内，持续 `hold_s`（默认 0.1 s）后切换下一阶段。
此处接触达成按几何距离判断。接触目标仍按训练时可见范围裁剪，超出前后 0.8 m 或左右 0.5 m 的目标编码为零。

完成全部阶段记为 success，基座竖直方向余弦低于 `min_upright`（默认 0.5）记为 fall，
超过时限记为 timeout。结果 JSON 记录阶段完成比例、各阶段到达时间、总用时及最终位置。
任务持续运行到成功、跌倒或超时，阶段由达成条件驱动。该入口使用名义 PD 参数和 5 ms 物理步，策略每 20 ms 执行。

独立接触策略的台阶泛化批量评估可运行：

```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis python tools/evaluate_contact_generalization.py --checkpoint runs/php_parkour_compile_actor/last.pt --output-dir outputs/contact_generalization
```

默认对平地、8 cm、16 cm 台阶分别运行 geometry 和 LiDAR，共六组，单组最多 40 秒。
添加 `--viewer` 可逐组观看窗口，`--heights 0,0.05,0.1,0.15` 可指定高度，
`--terrain-source geometry` 或 `lidar` 可单独运行一种输入。输出目录包含生成的任务、逐组结果和 `summary.json`。
每组九个阶段，由站稳、交替迈步、上台阶和下台阶组成，阶段按目标达成切换。
目标为手工设计的脚踝位置，使用 2.5 cm 距离容差；成功只表示该几何目标序列和导航目标完成，
需要结合窗口观察支撑和运动质量。平地基线也失败时，先检查接触指令序列与策略训练分布的匹配。
高度组是独立构造的地形，是否严格未见需要结合训练数据范围判断。一次确定性运行给出任务完成结果，
不提供随机重复实验意义上的成功率。
