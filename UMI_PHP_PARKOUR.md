# UMI PHP Parkour (`0.10.2_umi_php_cnn`)

本文档记录 `readable-mimic` 从 ACP 两阶段显式接触点路线转向 **UMI（Universal Motion Interface）+ 任务编码器（`FuncEncoder`）** 路线的架构演进、消融实验、三版架构数据流对比以及完整的训练与评估指令。

---

## 1. 为什么放弃 ACP 两阶段接触点路线，转向 UMI？

仓库早期分支（如 `v0.8.3_compile_actor`）复现了 ACP（*Humanoid Mobility via Attention-based Contacts*, `arXiv:2610.31608v1`）的 Stage-1 显式接触点思路：策略输入包含 `9` 个身体部位的 27 维接触目标 `contact_targets`。实际工程落地中发现该路线存在以下痛点：

1. **数据标注与维护链路重**：必须依赖离线几何标注（`tools/label_contacts.py`），并严格绑定机器人 MJCF 哈希、动作哈希与地形 box 几何；地形或动作稍有变动就需要重新标注。
2. **部署前必须额外训练第二阶段 Contact Planner**：Stage-1 控制器依赖参考接触点 `contact_targets`，脱离参考动作部署时还必须额外训练并维护一个独立的 Contact Planner，存在「Planner 预测误差 → Tracker 跟踪误差」的级联放大问题。
3. **底层策略难以复用**：每次改感知输入或噪声分布，往往需要从头重训庞大的端到端策略。

转向 **UMI 路线（`0.9.0` → `0.10.x`）** 后的优势：

1. **通用运动能力与任务感知彻底解耦**：先训好一个通用的 `universal_motion_interface`（包含 `Actor` 的 `encode/decode`、`WorldModel` 与 `Critic`），将全身控制能力沉淀在 **32D `motion_latent` + 冻结的 `Actor.decode`** 中。
2. **去掉显式接触点中间层**：`FuncEncoder` 直接从 `(observation_history, goal, height_scan)` 映射到 32D `motion_latent`，无需离线接触点标注，也不需要额外维护 Contact Planner；平地走与爬楼梯/跨箱子在地形高度特征上天然可分，不会优化冲突。
3. **极快的迭代与消融闭环**：`WorldModel`、`Critic` 和 `Actor.decode` 全部冻结，迭代网络结构或感知噪声只需重训轻量的 `FuncEncoder`——其中 **Step 1 监督蒸馏仅需约 11 分钟**，可直接作为定量准入门槛，达标后再投入 GPU 时间跑 Step 2 BPTT。

---

## 2. 架构演进与设计说明（MLP Baseline → ACP-style CrossCNN → DS-CrossCNN）

### 2.1 从 `-4.0` 空洞到「轻噪声训练 + `--lidar-fill` 感知修复」
- **问题定位**：`0.10.0` 纯干净几何训练的模型在 `--terrain-source lidar` 下失败率高，离线排查证实已知格点测距误差仅 `2.8 mm`，失败根因是头部 LiDAR 在开局和地图重置时，机身下方与后方约 `48%` 格点为未知哨兵值 `-4.0`。
- **训练加 `-4.0` 遮挡的副作用**：直接搬用 `v0.8.3` 的重噪声（`uniform=0.1, episode_bias=0.05`）和随机 `-4.0` 遮挡会糊掉 box 边缘，导致动作僵硬；高比例后方 `-4.0` 遮挡又容易让 MLP 在 `geometry` 和 `lidar` 两种分布间互相拉扯。
- **最终收敛方案**：对齐 ACP 论文的仿真训练与感知端修复思路——训练端仅加轻噪声（`uniform: 0.01`, `episode_bias: 0.01`，无 `-4.0` 遮挡），评估/推理端启用 `--lidar-fill`（`fill_unknown_scan`，纯因果迭代 `3×3` 最小池化传播，无 Oracle 泄露）。实测 MLP 14000 轮 + `--lidar-fill` 在 `lidar` 下即达到 **0 失败、`sim_r = 0.884`**（干净 `geometry` 基准的 `98.5%`）。

### 2.2 为什么提出 **DS-CrossCNN（Direct-State Cross-Attention CNN）**？
1. **ACP-style CrossCNN（瓶颈版）为什么反而不如 MLP Baseline？**
   - **本体历史被强行压窄（最大瓶颈）**：`observation_history (5×93) + goal (3) = 468` 维包含了步态相位、左右脚切换与速度趋势等关键信息。MLP Baseline 将这 468 维直接送入 `512 → 256 → 128 → 32`；而直接照搬 ACP 思路的 CrossCNN 先用 `state_encoder` 把它压进了 **64 维瓶颈**，并将输出头缩成了 `256 → 128`，导致 Step 1 误差反而比 MLP 高了近 30%（ACP 论文里 Cross-Attention 只做上层接触点规划、高频步态由独立的下游 Tracker 负责，而 UMI 中 `FuncEncoder` 同时承担感知与步态相位映射）。
   - **高度幅值被归一化抹平**：`token_norm (LayerNorm)` 对空间 token 做零均值单位方差归一化，削弱了“矮台阶 vs 高台”的绝对高度幅值。
   - **全分辨率重型 CNN 算力过剩**：早期 3 层 128 通道全 `17×11` 卷积在 64 步 BPTT 中显存暴增且速度腰斩；改为 `Conv2d(2, 32, 3, padding=1)`（保留 `17×11` 10 cm 边缘）→ `Conv2d(32, 64, 3, stride=2, padding=1)`（`9×6 = 54` token）后，计算量降 14 倍，速度回到与 MLP 接近且不再需要 checkpoint 重算。
2. **DS-CrossCNN 的核心设计**：
   - **保留完整本体直连主干**：`state_input (468)` 不再经过 64 维压缩，直接进入原版宽度的 `self.network (512 → 256 → 128 → 32)`；`query_encoder` 仅作为旁路生成 4 组地形查询向量，彻底消除本体信息瓶颈。
   - **显式 3D 关注坐标 `attended_xyz`（不经归一化）**：除了注意力加权特征 `weights @ V (256)`，额外计算 `mean_head(weights) @ xyz (12)`，将 4 个关注点的真实米制 `(x, y, z)` 直接拼入主干，保留精确的空间位置与绝对高度。
   - **QK-Norm + `attended_norm` 稳住 Step 2 高学习率训练**：Step 2 中 `actor_optimizer` 学习率为 `0.0004 × 4 = 0.0016`（Adam 负责 CNN 与注意力层）。若不对注意力分支做归一化，450–600 轮时特征幅值会放大并把后端 `tanh` 冲饱和导致退化；对 `Q`、`K` 加 `LayerNorm`（QK-Norm）并对 256 维注意力特征加 `attended_norm` 后，既完全保住了 Step 1 精度（`attended_xyz` 不归一化），又彻底消除了 Step 2 饱和塌陷（900 轮 `sim_r = 0.687`、`episode_return = 0.709` 稳步上升，已超过同阶段 MLP 的 1000 轮 `0.676 / 0.705`）。

---

## 3. Step 1 消融实验对比（1000 轮，同噪声 `uniform=0.01, episode_bias=0.01`）

三组实验在完全相同的 `samples = 16384`、`teacher_reward = 0.105093248` 条件下跑完 1000 轮 Step 1 蒸馏：

| 模型名称 | 架构特点 | `latent_mse` ↓ | `action_mse` ↓ | 单轮耗时 | 相对 MLP 变化 |
| --- | --- | :---: | :---: | :---: | :---: |
| **MLP Baseline** | `history+goal+scan` 展平直连 `512→256→128→32` | `0.006314` | `0.009871` | `0.682 s` | 基线 |
| **ACP-style CrossCNN** | 本体压进 64D 瓶颈 + `token_norm` + `256→128→32` | `0.007909` | `0.012732` | `0.695 s` | `+25.3%` / `+29.0%`（退步） |
| **DS-CrossCNN（当前版）** | **本体直连 `512→256→128` + QK-Norm/`attended_norm` + 3D 坐标** | **`0.005522`** | **`0.008447`** | `0.694 s` | **`-12.5%` / `-14.4%`（最优）** |

> DS-CrossCNN 单轮耗时与纯 MLP 基本持平（`0.694 s` vs `0.682 s`），Step 1 误差显著优于 MLP Baseline 与 ACP-style CrossCNN，且 Step 2 在 `1.62 it/s` 下稳定收敛无退化。

---

## 4. 三版架构数据流对比（MLP Baseline vs ACP-style CrossCNN vs DS-CrossCNN）

### 4.1 MLP Baseline

```mermaid
flowchart TD
    H["observation_history (B, 5, 93)"] --> RN["RunningNorm + Flatten (B, 465)"]
    G["goal (B, 3)"] --> CAT["Concat (B, 655)"]
    S["height_scan (B, 187)"] --> CAT
    RN --> CAT
    CAT --> MLP["self.network MLP (655 -> 512 -> 256 -> 128 -> 32) + tanh"]
    MLP --> Z["motion_latent (B, 32)"]
```

### 4.2 ACP-style CrossCNN（存在 64D 本体瓶颈与 `token_norm`）

```mermaid
flowchart TD
    H["observation_history (B, 5, 93)"] --> RN["RunningNorm + Flatten (B, 465)"]
    G["goal (B, 3)"] --> ST["cat(history, goal) (B, 468)"]
    RN --> ST

    %% 瓶颈：468 被压缩到 64
    ST --> SE["state_encoder (468 -> 256 -> 64) 瓶颈!"]
    SE -->|"仅 64 维进入主干"| CAT["Concat (B, 320)"]
    SE --> QE["+ query_embed -> queries (B, 4, 64)"]
    QE --> Q["q_proj -> Q (B, 4 heads, 4, 16)"]

    %% 地形 CNN + LayerNorm
    S["height_scan (B, 187)"] --> SM["safe_scan + valid_mask (B, 2, 17, 11)"]
    SM --> CNN["terrain_cnn (2 -> 32 -> 64, stride=2) + pos_encoder(grid_xy)"]
    CNN --> TN["token_norm LayerNorm (削弱绝对高度)"]
    TN --> KV["kv_proj -> K, V (B, 4 heads, 54, 16)"]

    %% Cross-Attention
    Q --> W["weights = softmax(Q K^T / 4) (B, 4 heads, 4, 54)"]
    KV --> W
    W --> AF["attended = weights @ V (B, 256)"]
    KV --> AF

    %% 较窄的 MLP 输出头
    AF --> CAT
    CAT --> MLP["self.network MLP (320 -> 256 -> 128 -> 32) + tanh"]
    MLP --> Z["motion_latent (B, 32)"]
```

### 4.3 DS-CrossCNN（Direct-State Cross-Attention CNN，当前最终版）

```mermaid
flowchart TD
    H["observation_history (B, 5, 93)"] --> RN["RunningNorm + Flatten (B, 465)"]
    G["goal (B, 3)"] --> ST["state_input = cat (B, 468)"]
    RN --> ST

    %% 本体直连主干（无压缩）
    ST -->|"直连不压缩 (B, 468)"| CAT["Concat (B, 736)"]

    %% 旁路生成 Query（含 Q-Norm）
    ST --> QE["query_encoder (468 -> 256 -> 64) + query_embed"]
    QE --> Q["q_proj -> q_norm -> Q (B, 4 heads, 4, 16)"]

    %% 地形 CNN 分支（含 K-Norm，保留真实 3D 坐标）
    S["height_scan (B, 187)"] --> SM["safe_scan + valid_mask (B, 2, 17, 11)"]
    SM --> CNN["terrain_cnn (2 -> 32 -> 64, stride=2) + pos_encoder(grid_xy)"]
    CNN --> K["kv_proj -> k_norm -> K (B, 4 heads, 54, 16)"]
    CNN --> V["kv_proj -> V (B, 4 heads, 54, 16)"]
    SM --> XYZ["grid_xy + z_tokens -> xyz (B, 54, 3)"]

    %% Cross-Attention + attended_norm + 显式 3D 关注坐标
    Q --> W["weights = softmax(Q K^T / 4) (B, 4 heads, 4, 54)"]
    K --> W
    W --> AF["attended_norm(weights @ V) (B, 256)"]
    V --> AF
    W --> AX["attended_xyz = mean_head(weights) @ xyz (B, 12, 无归一化)"]
    XYZ --> AX

    %% 汇总进原版宽度主干 MLP
    AF --> CAT
    AX --> CAT
    CAT --> MLP["self.network MLP (736 -> 512 -> 256 -> 128 -> 32) + tanh"]
    MLP --> Z["motion_latent (B, 32)"]
```

---

## 5. 训练指令

前提：已训练好通用运动教师模型 `runs/universal_motion_interface/last.pt`，且 `config.json` 中已配置 `terrain_manifest` 与轻量地形噪声（`uniform: 0.01`, `episode_bias: 0.01`）。

### Step 1：冻结 Teacher 监督蒸馏（约 11 分钟，1000 轮）
```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis --locked \
  python -m readable_mimic.train_func_encoder \
  --config config.json \
  --checkpoint runs/universal_motion_interface/last.pt \
  --output runs/umi_php_ds_crosscnn_step1
```

### Step 2：冻结动力学与解码器的 Replay BPTT 微调
默认读取 `config.json` 的 `iterations` 与 `ckpt_every`，也可通过 `--iterations` 覆盖总轮数（例如 14000 轮）：
```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis --locked \
  python -m readable_mimic.train_func_encoder_bptt \
  --config config.json \
  --checkpoint runs/universal_motion_interface/last.pt \
  --func-encoder runs/umi_php_ds_crosscnn_step1/last.pt \
  --output runs/umi_php_ds_crosscnn \
  --iterations 14000
```

> 说明：`train_func_encoder` 与 `train_func_encoder_bptt` 会自动忽略 `motion_dir`，仅加载 `terrain_manifest` 中的 PHP 地形动作。

---

## 6. 评估指令

### 6.1 单动作评估（几何基准 vs LiDAR + `--lidar-fill`）

**几何地形基准（`geometry`）：**
```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis --locked \
  python -m readable_mimic.evaluate \
  --config config.json \
  --checkpoint runs/universal_motion_interface/last.pt \
  --func-encoder runs/umi_php_ds_crosscnn/last.pt \
  --motions high-step__run_forward_0.6s_step0.5s_motion \
  --start-frame 0 --duration 30 --seed 0 \
  --output-dir videos/umi_php_ds_crosscnn/geometry
```

**头部虚拟 LiDAR + 因果最小传播填充（推荐，部署对齐模式）：**
```bash
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis --locked \
  python -m readable_mimic.evaluate \
  --config config.json \
  --checkpoint runs/universal_motion_interface/last.pt \
  --func-encoder runs/umi_php_ds_crosscnn/last.pt \
  --motions high-step__run_forward_0.6s_step0.5s_motion \
  --start-frame 0 --duration 30 --seed 0 \
  --output-dir videos/umi_php_ds_crosscnn/lidar_fill \
  --terrain-source lidar --lidar-fill
```

### 6.2 多动作与未见地形变体批量评估
```bash
MOTIONS="high-step__run_forward_0.6s_step0.5s_motion|high-climb-76__run_forward_1.5s_step0.8s_motion|low-climb-76__left_90_walk1.2s_step1.2s_motion"

# 1. 标准地形（variant 0）LiDAR + fill
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis --locked \
  python -m readable_mimic.evaluate \
  --config config.json \
  --checkpoint runs/universal_motion_interface/last.pt \
  --func-encoder runs/umi_php_ds_crosscnn/last.pt \
  --motions "$MOTIONS" \
  --start-frame 0 --duration 30 --seed 0 \
  --output-dir videos/umi_php_ds_crosscnn/multi_lidar_fill \
  --terrain-source lidar --lidar-fill

# 2. 未见地形变体（例如 --terrain-variant 1）
UV_PROJECT_ENVIRONMENT=.venv-genesis uv run --extra genesis --locked \
  python -m readable_mimic.evaluate \
  --config config.json \
  --checkpoint runs/universal_motion_interface/last.pt \
  --func-encoder runs/umi_php_ds_crosscnn/last.pt \
  --motions "$MOTIONS" \
  --terrain-variant 1 \
  --start-frame 0 --duration 30 --seed 0 \
  --output-dir videos/umi_php_ds_crosscnn/variant1_lidar_fill \
  --terrain-source lidar --lidar-fill
```
