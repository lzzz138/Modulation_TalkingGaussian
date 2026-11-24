# TalkingGaussian Baseline Enhacement

## 11. 当前项目相对于 TalkingGaussian 的三个主要创新点

当前项目保留 TalkingGaussian 原有的 **Face–Mouth Decomposition**：Face branch 负责头部、
上半脸和整体面部形变，Mouth branch 独立负责口腔内部 Gaussian 的位置形变，最后通过同一个
3D Gaussian Rasterizer 合成。本文的修改包含一个由两个子模块组成的在线 Face branch 方法，
一个离线头姿校准方法，以及一个姿态条件化的形变残差方法：

1. **Query-Guided Scale-Aware Face Modulation（QGSFM）**

   该创新点由两个前后串联的子模块组成。**Spatial Query-Guided Audio–AU Fusion（SQAF）**
   使用三组可学习 plane query 建立 XY、YZ、XZ 三平面的空间模板，对音频条件和上半脸 AU
   条件进行逐位置门控融合；**Gaussian-Scale-Aware Modulation（GSAM）** 再将融合特征扩展为
   `8×8`、`16×16`、`32×32` 三尺度调制图，并根据每个 Gaussian 的静态空间特征和
   canonical scale 自适应混合调制尺度。二者共同构成一个完整的 Face branch 条件调制方法。

2. **Canonical Feature Head Stabilizer（CFHS）**

   在 3DMM 粗跟踪之后、生成 `transforms_train.json` 和 `transforms_val.json` 之前，从可靠训练帧建立人物专属 canonical 特征模板，让每帧直接对齐同一模板，并通过连续置信度与全序列 SE(3) 时间约束修正相机姿态。

3. **PCV-DF：姿态条件化的可见性感知形变场**

   在固定 CFHS 相机下，使用当前姿态、观察方向和模型深度可见性，为原 QGSFM 位移添加小幅残差。

后文使用 `QGSFM` 表示完整的“查询引导尺度感知人脸调制”，使用 `SQAF` 和 `GSAM` 指代其中
的条件融合与尺度路由子模块；`CFHS` 表示“Canonical 特征头部稳定器”。

第一个创新点 QGSFM 参与 Face motion network 的训练和推理；第二个创新点 CFHS 属于数据
预处理，只离线生成更稳定的相机外参；第三个创新点条件化 Face 位移残差，相机在训练和推理中均保持输入值。

### 整体流程图

```text
                         Offline data preprocessing
┌───────────────────────────────────────────────────────────────────────────┐
│ Reference video → 3DMM coarse tracking → CFHS canonical alignment       │
│                                                        │                  │
│                                                        ▼                  │
│                                      refined camera poses R*, T*          │
│                                                        │                  │
│                                                        ▼                  │
│                              transforms_train.json / transforms_val.json  │
└───────────────────────────────────────────────────────────────────────────┘
                                                         │
                                                         ▼
                    Mouth 50k → Face 50k with PCV-DF
                                                         │
                                                         ▼
                     Base QGSFM → visibility prepass → bounded pose residual
                                                         │
                                                         ▼
                               Shared camera and projection
                                                         │
                  ┌──────────────────────────────────────┴──────────────┐
                  │                                                     │
                  ▼                                                     ▼
        Face Gaussian field                                  Mouth Gaussian field
                  │                                                     │
                  ▼                                                     ▼
   learned plane queries                               Original mouth motion field
   → SQAF audio/AU fusion
   → GSAM scale-aware modulation
                  │                                                     │
                  ▼                                                     ▼
       Δxyz, Δrotation, Δscale                                  Δxyz (mouth)
                  │                                                     │
                  └──────────────────────┬──────────────────────────────┘
                                         ▼
                              3DGS rasterization + fusion
                                         ▼
                                  synthesized frame
```

---

## 12. 创新点一：Query-Guided Scale-Aware Face Modulation（QGSFM）

QGSFM 将 SQAF 和 GSAM 视为同一调制链路的两个组成部分：SQAF 解决异构驱动条件如何映射到
三平面空间，GSAM 解决融合后的空间条件如何适配不同 Gaussian 的表征尺度。两者共享中间特征
`F16` 并联合端到端训练，因此论文中应作为一个完整创新点提出，而不是两套独立方法。

### 12.1 组成部分一：Spatial Query-Guided Audio–AU Fusion（SQAF）

#### 12.1.1 要解决的问题

**核心问题：异构驱动条件与面部局部空间表征之间的适配不足（Condition–Representation Alignment）。**

在单目音频驱动说话人合成中，语音与上半脸 AU 具有不同的物理含义和空间作用规律：语音主要提供发音相关运动信息，AU 提供眨眼、眉眼等上半脸表情信息；两者也可能在局部区域产生协同作用。不同面部位置对这两类条件的依赖程度会随当前发音和表情发生变化。

原始 [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian/blob/main/scene/motion_net.py) 已通过 `aud_ch_att_net` 和 `eye_att_net`，基于 Gaussian 空间编码分别调节音频与 AU 特征。因此，不能将其描述为完全缺少空间感知或简单地将两个全局条件直接拼接。其可改进之处在于：逐点条件注意力没有显式建立共享规范空间中的动态音频–AU 融合表示，也没有直接建模两类条件随当前帧变化的空间相对贡献。

SQAF 使用可学习的三平面 query 作为共享空间载体，分别构造音频和 AU 候选特征，并通过逐位置 softmax 门控生成随当前条件变化的融合特征图。这为后续 Gaussian 的尺度自适应调制提供统一空间表示。

该问题在普通说话、眨眼、表情变化及自然转头时均存在，不以极端头部姿态为前提。门控的空间专门化及其对局部运动质量的贡献需要通过消融和可视化验证。

#### 12.1.2 可学习 Plane Query

模块为三个 plane 建立共享于所有帧的可学习参数：

```text
plane_query: [1,3,32,16,16]
```

其中 `3` 对应 XY、YZ、XZ，`32` 是 query channel，`16×16` 是基础空间分辨率。它可以理解为
三张可训练的 canonical plane template：参数本身学习稳定的空间组织方式，当前帧的音频和 AU
则在该模板上产生条件偏移。

音频和 AU 分别投影成每个 plane 的通道偏置：

```text
enc_a        [1,32] → projector → audio_bias [1,3,32,1,1]
enc_e_global [1, 6] → projector → upper_bias [1,3,32,1,1]
```

通过广播加法得到两类条件化 query：

```text
audio_query = plane_query + audio_bias
upper_query = plane_query + upper_bias
```

这种设计没有直接让全局条件预测完整调制图，而是让条件在共享空间模板上改变响应，从而保留
跨帧一致的三平面坐标语义。

#### 12.1.3 空间门控融合

两类条件化 query 分别经过卷积得到候选特征：

```text
audio_candidate: [3,32,16,16]
upper_candidate: [3,32,16,16]
```

门控网络将基础 query 和两类候选特征拼接：

```text
concat(query, audio_candidate, upper_candidate): [3,96,16,16]
                              │
                              ▼
                     gate_conv + softmax
                              │
                              ▼
                     gate: [3,2,16,16]
```

这里的两路 softmax 在每个 plane、每个像素位置归一化：

```text
gate_audio(p) + gate_upper(p) = 1

F16(p) = gate_audio(p) × audio_candidate(p)
       + gate_upper(p) × upper_candidate(p)
```

因此 gate 不是一组全局音频/AU 权重，而是三平面上的空间变化权重。融合结果
`F16: [3,32,16,16]` 随当前帧条件变化，并作为后续固定尺度或多尺度 gamma/beta 调制图的共享
生成特征。

#### 12.1.4 SQAF 子模块流程图

```text
DeepSpeech context                         Upper-face AUs
       │                                         │
       ▼                                         ▼
 AudioNet + temporal attention               AU encoder
       │ enc_a [1,32]                           │ enc_e [1,6]
       ▼                                         ▼
 audio projector                            upper projector
       │ audio_bias                             │ upper_bias
       └──────────────┐          ┌──────────────┘
                      ▼          ▼
             learned plane_query [1,3,32,16,16]
                      │          │
          query + audio_bias    query + upper_bias
                      │          │
                      ▼          ▼
               audio Conv     upper Conv
                      │          │
                      └────┬─────┘
                           ▼
          concat(base query, audio candidate, AU candidate)
                           │
                    spatial gate + softmax
                           │
                           ▼
             gate_audio(p), gate_upper(p)
                           │
                           ▼
             gated spatial feature F16
                           │
                           ▼
                  gamma/beta modulation maps
```

#### 12.1.5 QGSFM 内部串联关系

SQAF 回答“音频与 AU 如何在三平面空间中分配”，输出统一的 `F16`；GSAM 回答“每个
Gaussian 应从哪种空间分辨率读取调制”，从 `F16` 构建多尺度金字塔并进行 Gaussian 级路由。
两者前后相接、共享中间表示并接受同一重建目标监督，共同构成 QGSFM。

---

### 12.2 组成部分二：Gaussian-Scale-Aware Modulation（GSAM）

#### 12.2.1 要解决的问题

**核心问题：统一调制尺度难以显式适配非均匀 Gaussian 的空间表征。**

面部动态具有不同空间尺度：眼睑、嘴角等区域可能需要更细粒度的运动表达，而脸颊等区域可能需要更连续的局部运动。经过增密和优化后，Gaussian 基元的基础尺寸、各向异性及空间支持范围也不相同。

原始 TalkingGaussian 已使用多层三平面 HashGrid 编码，因此不能声称其不具备多尺度空间表示。这里的不足特指条件调制没有显式根据各 Gaussian 的基础尺度选择或混合调制分辨率。在本项目的固定分辨率调制对照中，所有 Gaussian 均读取同一 `16×16` 条件调制图，难以主动适配上述表征差异。

GSAM 基于 SQAF 的共享融合特征构建 `8×8`、`16×16`、`32×32` 调制金字塔，结合静态空间编码和 canonical/base scale，学习每个 Gaussian 的尺度混合权重，并通过 FiLM 调制其空间特征。目标是使基础形变场具有更灵活的区域与尺度表达能力。

不同尺度的实际作用应由路由权重、固定尺度及均匀融合消融验证，而不预设大 Gaussian 必然选择低分辨率、小 Gaussian 必然选择高分辨率。

#### 12.2.2 多尺度调制金字塔

音频与 AU 首先按照第 5 节所述方式生成共享特征：

```text
DeepSpeech → AudioNet + AudioAttNet ─┐
                                     ├─→ audio/AU gated fusion → F16
Upper-face AUs → AU encoder ─────────┘
```

其中：

```text
F16: [3, 32, 16, 16]
```

这里的 `3` 对应 XY、YZ、XZ 三个 plane。当前实现不训练三套完全独立的生成器，而是从同一个
`F16` 构建三尺度特征：

```text
                         stride-2 Conv
                       ┌────────────────→ F8  [3,32, 8, 8]
                       │
F16 [3,32,16,16] ──────┼────────────────→ F16 [3,32,16,16]
                       │
                       └─ bilinear upsample + Conv
                                         → F32 [3,32,32,32]
```

每个尺度分别经过 `1×1 Conv: 32 → 24`，输出 12 个 hash channel 的 gamma 和 beta：

```text
M8:  [1,3,2,12, 8, 8]
M16: [1,3,2,12,16,16]
M32: [1,3,2,12,32,32]
```

三种调制图共享上游 audio/AU 条件和 `F16` 特征，因此实验变量主要是空间分辨率，而不是三套
互不相关的调制网络。

#### 12.2.3 Gaussian 尺度描述符

尺度路由使用 Gaussian 模型中的 canonical/base scale，而不是 deformation MLP 当前帧预测的
`d_scale`。渲染器将下面的数据传入 MotionNetwork：

```text
pc.get_scaling.detach(): [N,3]
```

对每个 Gaussian 的三个正尺度 `s_x, s_y, s_z` 取对数：

```text
log_s = log(clamp(s, 1e-8))                         [N,3]
mean_s = mean(log_s, dim=-1)                        [N,1]
q = [mean_s, log_s_x-mean_s, log_s_y-mean_s,
     log_s_z-mean_s]                                [N,4]
```

`mean_s` 表达 Gaussian 的总体大小，后三维表达三个轴相对于均值的各向异性。`detach()` 保证
路由损失不会通过该输入直接改变 Gaussian 的基础尺度。

#### 12.2.4 Gaussian-Level Scale Router

路由器输入由静态三平面 HashGrid 特征和尺度描述符组成：

```text
static enc_x [N,36] ─┐
                     ├─ concat [N,40] → Linear 40→32 → ReLU
scale q      [N, 4] ─┘                         → Linear 32→3 → Softmax
                                                               │
                                                               ▼
                                                    W [N,3]
                                                  = [w8,w16,w32]
```

每个 Gaussian 获得一组满足 `w8 + w16 + w32 = 1` 的路由权重。当前版本是
**Gaussian-level routing**：同一个 Gaussian 的三个 plane 和每个 plane 的 12 个 hash channel
共享这组尺度权重，暂时不做 channel-level 或 hash-level routing。

路由器最后一层采用以下初始化：

```text
weight = 0
bias   = [-1, 2, -1]       # 依次对应 8、16、32
```

因此训练初期优先使用已经验证过的 `16×16` 路径，再逐步学习是否将不同 Gaussian 路由到
`8×8` 或 `32×32`。

#### 12.2.5 多尺度采样、融合和 FiLM

对一个 plane，以 XY 为例，Gaussian 的 XY 坐标会分别在三个尺度的调制图中进行双线性采样：

```text
XY coordinates [N,2]
        ├─ grid_sample(M8)  → gamma8,  beta8  [N,12]
        ├─ grid_sample(M16) → gamma16, beta16 [N,12]
        └─ grid_sample(M32) → gamma32, beta32 [N,12]
```

然后由该 Gaussian 的路由权重进行尺度混合：

```text
gamma_hat = w8*gamma8 + w16*gamma16 + w32*gamma32
beta_hat  = w8*beta8  + w16*beta16  + w32*beta32
```

最终保持原来的 FiLM 公式：

```text
feat_dyn = (1 + strength*tanh(gamma_hat))*feat + strength*beta_hat
```

XY、YZ、XZ 三个 plane 分别处理后仍得到：

```text
3 × [N,12] → enc_x_dyn [N,36]
```

因此后续 audio attention、eye attention、`[N,74]` 特征拼接和 deformation MLP 与原流程兼容。

#### 12.2.6 QGSFM 完整流程图

```text
DeepSpeech [8,29,16]                          Upper-face AUs [6]
          │                                             │
          ▼                                             ▼
AudioNet + AudioAttNet                              AU encoder
          │ [1,32]                                    │ [1,6]
          └──────────────────┬──────────────────────────┘
                             ▼
                  audio/AU spatial gated fusion
                             │
                    F16 [3,32,16,16]
                             │
                  ┌──────────┼──────────┐
                  ▼          ▼          ▼
               M8 γ/β     M16 γ/β    M32 γ/β
                  │          │          │
Gaussian XYZ ─────┼──────────┼──────────┼──→ tri-plane coordinate sampling
    │             │          │          │
    ▼             └──────────┴──────────┘
Tri-plane HashGrid             │
    │ static [N,36]            ▼
    ├──────────────────→ Gaussian-scale weighted mixture ──→ gamma_hat, beta_hat
    │                                  ▲
    │                                  │ [w8,w16,w32]
    │                    Gaussian Scale Router
    │                      ▲              ▲
    │                      │              │
    │             static enc_x       detached base scale [N,3]
    │
    └──────────────────────────────┐
                                   ▼
                         FiLM-modulated enc_x [N,36]
                                   │
                    audio attention + eye attention
                                   │
                              concat [N,74]
                                   │
                            deformation MLP
                                   │
                         Δxyz, Δrotation, Δscale
                                   │
                            Face Gaussian rendering
```

#### 12.2.7 训练约束和日志

多尺度版本沿用原有重建、形变、mask、attention 和 LPIPS 损失。与固定 `16×16` 版本相比，
TV loss 改为三个尺度 TV loss 的平均值：

```text
L_TV_multi = (TV(M8) + TV(M16) + TV(M32)) / 3
```

当前第一版没有加入 routing entropy、load balancing 或 Gaussian-scale prior loss，避免将多个
实验因素混在一起。训练时 TensorBoard 每 100 iteration 记录：

```text
scale_router/weight_8
scale_router/weight_16
scale_router/weight_32
```

它们是当前帧所有 Gaussian 的平均路由权重，可用于观察路由是否始终退化到某一个尺度。

默认参数：

```text
--geometry_mod_multiscale 1
--geometry_mod_map_res 16
```

可以通过训练脚本的第四个参数控制多尺度开关：

```bash
# 开启 8/16/32 多尺度调制（默认）
bash scripts/train_xx.sh data/<ID> output/<run_name> <GPU_ID> 1

# 固定 16×16 调制，用作消融实验
bash scripts/train_xx.sh data/<ID> output/<run_name> <GPU_ID> 0
```

多尺度与固定尺度模型的 checkpoint 结构不同，加载时会进行一致性检查，不能直接混用。

---

## 13. 创新点二：Canonical Feature Head Stabilizer（CFHS）

### 13.1 它要解决什么问题

**核心问题：全局位姿误差对局部非刚性形变学习的干扰（Canonical Coordinate Reliability）。**

TalkingGaussian 从单目视频通过 3DMM tracking 估计逐帧头部姿态，并将相应相机外参写入 `transforms_train.json` 和 `transforms_val.json`，供 Face 和 Mouth 两组 Gaussian 共同使用。二维重建误差同时受到全局投影与局部形变影响；当粗跟踪存在旋转或平移误差时，运动网络可能通过不必要的局部非刚性位移补偿全局刚性误差，影响局部运动表达及时间一致性。

这种问题不要求头部达到接近 90° 的极端侧脸。正常说话时的轻微头动、自然转头、眨眼、张嘴、局部自遮挡和检测噪声均可能影响跟踪可靠性。较大姿态只是可能放大上述问题的困难场景，而非本方法成立的必要前提。

CFHS 的目标是在学习 Gaussian 动态形变之前，建立更加可靠的规范坐标与相机轨迹，而不是学习新的非刚性运动场。它从可靠训练帧中构建人物专属 canonical 特征模板；在 `expression_invariant` 模式下，通过表情 PCA 和加权岭回归分离表情相关特征变化，估计基准模板。随后固定 3DMM 几何与表情参数，对每帧进行直接 SE(3) 残差对齐，再结合连续置信度及全序列时间约束稳定修正量。

[DenseMarks](https://arxiv.org/abs/2511.02830) 原论文已经将规范特征用于 FLAME/VHAP 单目头部跟踪，并估计人物相关的 UV 特征纹理。本文不能将使用 DenseMarks 或构建人物模板本身作为首次贡献。CFHS 的差异化设计是表情相关变化分离、可靠锚点模板、连续置信度控制及残差时序优化的组合；其独立贡献需要与普通 DenseMarks 特征对齐、模板模式及时间平滑对照验证。

它位于粗 3DMM tracking 与 transforms 生成之间：

```text
ori_imgs + parsing + landmark confidence + track_params.pt
                              │
                              ▼
            DenseMarks canonical feature extraction
                              │
                              ▼
          identity-specific canonical feature template
                              │
                              ▼
       per-frame SE(3) direct alignment + confidence fusion
                              │
                              ▼
              full-sequence temporal refinement
                              │
                              ▼
                  track_params_canonical.pt
                              │
                              ▼
          transforms_train.json / transforms_val.json
```

CFHS 固定 3DMM identity 和 expression geometry，只修正每帧粗姿态上的 6 维 SE(3) 增量。它
不改变音频、AU、Gaussian 初始化或 Face/Mouth motion network，也不是训练期间额外运行的网络。

### 13.2 第一步：提取逐帧 Canonical 特征

对每一帧原始图像，DenseMarks 输出：

```text
uvw feature: [3,Hf,Wf]
head mask:   [Hf,Wf]
```

这里的 `uvw` 不是 RGB 颜色，而是与统一头部表面对应的 canonical embedding。直观理解是：
同一人的鼻梁位置即使在不同帧、不同角度下出现在不同像素处，理想情况下仍应具有相近的
canonical 特征。

提取结果保存在 `canonical_features/` 中。manifest 会记录图像哈希、特征尺寸、模型权重哈希和
帧顺序；图像被修改、帧数不一致或权重不匹配时会明确报错，防止错误复用旧缓存。

### 13.3 第二步：选择可靠帧并建立人物模板

模板不能由任意单帧直接复制，因为单帧可能包含闭眼、张嘴、自遮挡或 tracking 误差。系统先用
粗 3DMM 姿态和几何计算每个表面 anchor 的朝向与 z-buffer 可见性，再综合以下指标选择模板帧：

- landmark detector confidence；
- 3DMM landmark 重投影误差；
- 刚性头部区域的可见比例；
- yaw 分箱，保证模板包含不同观察角度；
- 每个 yaw 区间的候选帧数量上限，避免正脸帧淹没侧脸帧。

默认只从训练区间，即完整序列前 `10/11` 中选择模板帧，避免读取验证帧建立模板。最多使用
128 个可靠帧。

对同一 3DMM 刚性表面点，在所有可靠帧的投影位置采样 DenseMarks 特征，然后聚合为人物专属
模板：

```text
3D surface point X_i
       │ project with coarse R_t,T_t
       ▼
image position p_(i,t)
       │ sample DenseMarks
       ▼
canonical observation f_(i,t)
       │ robust multi-frame aggregation
       ▼
template feature f_bar_i
```

默认的 `expression_invariant` 模式还会对 3DMM expression 参数做 PCA，并用岭回归分离与表情
相关的特征变化。回归截距作为中性模板特征，因此张嘴或眨眼不会被简单写进身份模板。每个
anchor 还会根据跨帧重复性、观测覆盖率和 yaw 覆盖率得到模板可靠性权重。

### 13.4 第三步：每帧直接对齐模板

对第 `t` 帧，以粗姿态 `(R_t^0,T_t^0)` 为起点，只优化一个 6 维修正：

```text
delta_xi_t = [rotation correction, translation correction]

(R_t*,T_t*) = compose_increment(delta_xi_t, R_t^0,T_t^0)
```

修正后的姿态把刚性 3D anchor 投影到当前帧，在投影点采样当前 DenseMarks 特征，并与模板中同一
表面位置的特征比较：

```text
L_align(t) = sum_i w_(i,t) ||F_t(project(T_t* X_i)) - f_bar_i||
             / sum_i w_(i,t)
```

`w_(i,t)` 同时包含模板可靠性、当前姿态可见性、head mask 和图像边界检查。这样，大 yaw 下被
遮挡的一侧不会参与对齐。优化还包含 pose prior，并限制最大旋转和平移修正，避免特征歧义把
姿态拉到不合理位置。

这一过程与相邻光流跟踪的关键区别是：每一帧都直接对齐同一个模板。某段侧脸发生遮挡后，人物
重新转回正脸时仍然对齐原模板，不依赖遮挡期间累计下来的轨迹。

### 13.5 连续置信度：避免逐帧硬切换

早期实现采用“通过检查就全部使用修正，否则完全退回粗姿态”的硬切换。若相邻两帧刚好落在
阈值两侧，姿态会突然跳变。当前实现为每帧计算 `0～1` 的连续置信度：

```text
c_t = geometric_mean(
    anchor confidence,
    improvement confidence,
    coverage confidence,
    spatial confidence,
    bound confidence
)

delta_xi_t_applied = c_t × delta_xi_t
```

五个组成部分分别检查：

1. **Anchor 数量**：当前帧是否有足够多可靠表面点；
2. **损失改善**：优化后 canonical 特征误差是否真的下降；
3. **覆盖保留率**：优化后仍在 mask 和图像范围内的 anchor 是否大量丢失；
4. **空间分布**：anchor 是否同时覆盖二维头部区域，而不是集中在一个很小的局部；
5. **边界余量**：修正是否贴近最大旋转或最大平移限制。

置信度高时保留大部分直接对齐结果；证据较弱时只应用较小修正；检查完全失败时自然回到粗
3DMM 姿态。这里通过缩放 SE(3) twist 实现连续插值，而不是在两个姿态矩阵之间逐元素平均。

### 13.6 全序列 SE(3) 时间约束

连续置信度消除了硬切换，但逐帧特征本身仍可能存在轻微噪声。因此系统在所有批次完成后，对
整段修正序列统一执行时间优化，而不是只在每个 32 帧 batch 内平滑：

```text
L_temporal = L_data
           + lambda_c × L_coarse
           + lambda_v × L_velocity
           + lambda_a × L_acceleration
```

其中：

```text
L_data         = ||delta'_t - delta_t_applied||²
L_coarse       = (1-c_t) ||delta'_t||²
L_velocity     = ||delta'_t - delta'_(t-1)||²
L_acceleration = ||delta'_(t+1)-2delta'_t+delta'_(t-1)||²
```

- `L_data` 保留每帧 canonical 对齐提供的观测；
- `L_coarse` 让低置信度帧更靠近原始粗姿态；
- `L_velocity` 抑制相邻修正突然变化；
- `L_acceleration` 抑制单帧尖峰和高频摆动。

旋转和平移先分别用允许的最大修正幅度归一化，避免单位不同导致某一项主导优化。当前默认权重
为 `lambda_v=0.15`、`lambda_a=0.05`、`lambda_c=0.10`，优化 100 步。时间项作用于“附加的
姿态修正”，因此原始 3DMM 轨迹中的真实快速转头仍被保留。

### 13.7 两轮模板更新

完整对齐执行两轮：

```text
coarse pose → initial template → first alignment
                              │
                              ▼
               select high-confidence template frames
                              │
                              ▼
           rebuild visibility and canonical template
                              │
                              ▼
                 second alignment + temporal refinement
```

第一轮改善模板帧的姿态；第二轮使用高置信度结果重新计算可见性和模板，再从原始粗姿态出发得到
最终修正。若高置信度模板帧不足，则安全回退到第一轮选择的可靠帧集合。

### 13.8 完整流程图

```text
Reference frames                            Coarse 3DMM
      │                                geometry, expression, R0,T0
      ▼                                           │
DenseMarks uvw + head mask                        ▼
      │                                surface anchors + visibility
      │                                           │
      └───────────────┬───────────────────────────┘
                      ▼
       reliable training-frame selection by
   confidence + reprojection + visibility + yaw bins
                      │
                      ▼
      multi-view expression-invariant identity template
                      │
                      ▼
       each frame directly aligns to the same template
                      │
                      ▼
 anchor count + loss improvement + retained coverage
       + spatial extent + correction-bound margin
                      │
                      ▼
          continuous confidence c_t in [0,1]
                      │
                      ▼
             c_t × per-frame SE(3) correction
                      │
                      ▼
 full-sequence velocity + acceleration refinement
                      │
                      ▼
                refined R*_t,T*_t
                      │
                      ▼
             track_params_canonical.pt
                      │
                      ▼
        transforms_train.json / transforms_val.json
                      │
                      ▼
 shared camera input for Face and Mouth Gaussian rendering
```

### 13.9 输出与诊断文件

CFHS 生成：

```text
canonical_features/
canonical_template.npz
canonical_diagnostics.json
track_params_canonical.pt
transforms_train.json
transforms_val.json
```

- `canonical_features/`：逐帧 DenseMarks 特征、head mask 和校验 manifest；
- `canonical_template.npz`：模板特征、anchor 可靠性、模板帧和 yaw 分箱；
- `track_params_canonical.pt`：保留原 3DMM 参数，并保存最终 `rot`、`trans` 和 `euler`；
- `canonical_diagnostics.json`：记录每帧置信度及其五个分量、优化前后损失、原始与应用后的修正、
  时间调整量、重投影误差和旋转速度/加速度；
- transforms 文件：TalkingGaussian 训练和渲染实际读取的相机外参。

诊断中的 `accepted` 仅表示 `confidence >= 0.5` 的高置信度统计，不再控制全量采用或完全回退。
判断方法是否有效时，应同时查看渲染视频、旋转加速度、LVD、tLPIPS、tOF 和 Flow Warp Error；
不能只凭 canonical 特征损失下降就断言最终视频一定更稳定。

### 13.10 新视频的数据处理方式

完整预处理并启用 CFHS：

```bash
python data_utils/process.py data/<ID>/<ID>.mp4 \
    --head_stabilizer canonical \
    --canonical_python /path/to/python>=3.10 \
    --densemarks_repo /path/to/densemarks \
    --densemarks_weights /path/to/model.safetensors \
    --canonical_keep_cache
```

基础预处理已经完成时，只执行 canonical 对齐：

```bash
python data_utils/process.py data/<ID>/<ID>.mp4 \
    --task 11 \
    --canonical_python /path/to/python>=3.10 \
    --densemarks_repo /path/to/densemarks \
    --densemarks_weights /path/to/model.safetensors \
    --canonical_keep_cache \
    --canonical_overwrite
```

然后同步刷新 transforms：

```bash
python data_utils/process.py data/<ID>/<ID>.mp4 \
    --task 9 \
    --track_params track_params_canonical.pt
```

`--canonical_keep_cache` 会保留特征，后续调整置信度或时间约束时无需再次运行 DenseMarks。
DenseMarks 提取环境要求 Python 3.10 或更高；几何可见性和对齐阶段使用 TalkingGaussian 环境并
依赖 CUDA。

---


## 14. 创新点三：PCV-DF 姿态条件化的可见性感知形变场

### 14.1 要解决的问题

**核心问题：基础面部形变场对当前局部观测条件的适应不足（Observation-Aware Deformation Refinement）。**

即使使用较可靠的相机位姿，并通过 QGSFM 增强基础运动场表达能力，单目视频中不同 Gaussian 所获得的二维观测约束仍然不均衡。自然转头、面部轮廓变化及局部非刚性运动会改变表面的投影面积、遮挡关系和局部几何误差在渲染中的表现。该问题在普通姿态变化下同样存在。

QGSFM 主要依赖规范空间位置、音频与 AU 预测基础形变，尚未显式利用当前形变后的几何可见性。全局相机姿态也不能直接描述每个 Gaussian 的局部观察状态：同一帧中，鼻梁、两侧脸颊及轮廓附近的 Gaussian 可能具有不同的深度一致性和可见程度。

PCV-DF 利用固定相机和基础形变后的 Face Gaussian 进行无梯度低分辨率预渲染，从深度与 alpha 构建逐 Gaussian 可见性近似，结合相机旋转、逐点视线方向及基础运动特征，预测带门控的有界位置残差。其目标是在保留音频/AU 驱动基础形变的同时，补偿与观察条件相关的局部残余重建误差，而不是重新估计相机或重新预测完整运动场。

需要明确：真实三维表情不会因观察视角变化而任意改变。预渲染可见性来自当前模型，不是真实可见性标签，也不是经过校准的观测不确定性。PCV-DF 的姿态相关残差可能吸收相机或外观误差，因此渲染质量改善不能直接证明真实三维几何更准确。现有完整模型对 B 组已有初步正向结果，但可见性本身的独立贡献仍须通过等容量和仅姿态条件消融，以及固定音频/AU 的相机扫描验证。

### 14.2 当前实现与训练配置

以 B 组固定 CFHS 相机和完整 QGSFM 为基础，为 Face 基础位移添加有界姿态残差。
训练为 Mouth 50k → Face 50k → Fuse 10k；6k–9k渐进启用残差，之后共同训练。

原 QGSFM 每帧只运行一次。用其基础形变后的Gaussian进行短边128的无梯度预渲染，
将累计深度除以alpha，再根据投影、alpha、深度差构成可见性近似。
不读取验证图像，不使用未经验证的Gaussian法线，不维护历史逐点覆盖。

残差网络输入36维空间、32维音频、6维AU、6维旋转、3维视线及4维可见性，
使用87→64→64共享层与位移/门控两个输出头。位移头零初始化，门控初始bias为−2。
每轴最大附加位移0.001，正则权重0.001；两者均随启用强度渐增。
基础几何和运动通过原RGB继续训练，预渲染不参与反向或增密统计。

Fuse首次前向前冻结几何和全部运动，沿用原外观微调。推理保留残差和预渲染。
入口 `scripts/train_pcv_df.sh`，配置、恢复及四组等容量对照见 `docs/pcv_df.md`。
比较B路径、无姿态条件残差、仅姿态残差和完整可见性条件，不能仅凭对B的改善归因于可见性。

本设计参考 [SDTalk](https://arxiv.org/abs/2605.09956) 的分区与粗细运动思想，
以及 [SyncTalk++](https://arxiv.org/abs/2506.14742) 对头姿稳定的重视，不是完整复现。
姿态相关残差可能吸收相机和外观误差；真实三维正确性及新视角连续性必须独立验证。
原 D 组在线UVW方案保留为历史独立对照。

## 15. 三个创新点之间的关系

三个创新点统一服务于**单目监督下可靠、细粒度的 Gaussian 面部形变建模**，分别作用于坐标基础、条件表达和观测适应三个层次。

| 层次 | 方法 | 核心作用 |
| --- | --- | --- |
| 坐标基础（Align） | CFHS | 离线校准相机，减少全局跟踪误差对局部形变学习的干扰 |
| 条件表达（Modulate） | QGSFM | 融合音频/AU 空间条件，并适配 Gaussian 的空间尺度，形成基础运动场 |
| 观测适应（Refine） | PCV-DF | 根据当前姿态和逐点可见性，为基础 Face 位移提供有界残差 |

执行顺序为 CFHS 离线预处理 → QGSFM 基础形变 → PCV-DF 观测感知残差 → Face/Mouth 渲染融合。三者不共享可优化相机；PCV-DF 不更新相机外参。原 D 组在线 UVW 位姿优化保留为历史独立对照，不属于当前三创新点及论文主线。

## 16. 当前论文的叙事建议

### 16.1 建议的核心问题与研究定位

**研究任务：** 单目视频训练的个体化音频驱动三维说话人合成（person-specific audio-driven 3D talking head synthesis from monocular video）。

**核心技术问题：** 单目视频监督下可靠、细粒度的 Gaussian 面部形变建模（Reliable Facial Deformation Learning under Monocular Supervision）。

**研究目标：** 提高说话人合成的视觉保真度、局部运动表现及时间稳定性。

不再将“极端大姿态下的稳定性”作为论文成立的前提。现有训练视频不包含充分的接近 90° 姿态样本，因此自然头动、表情变化、局部遮挡和较大幅度转头应作为影响形变学习的因素及专项分析场景，而非论文主张已解决的极端姿态泛化任务。

TalkingGaussian 通过持久 canonical Gaussian 表示与 Face–Mouth decomposition 学习动态人脸。二维重建监督同时受到驱动条件、Gaussian 空间表示、全局相机位姿以及当前观察状态的影响。较低的二维重建误差并不必然意味着准确的三维运动。在这一框架中，本文关注以下三个彼此关联的问题：

| 技术问题 | 对应方法 | 目标 |
| --- | --- | --- |
| 异构条件与非均匀空间表征的适配不足 | QGSFM（SQAF + GSAM） | 增强面部基础形变表达 |
| 全局位姿误差可能干扰非刚性形变学习 | CFHS | 提供可靠的坐标基础 |
| 基础形变场缺少当前局部观测条件 | PCV-DF | 补偿与观察条件相关的残余重建误差 |

英文问题定义：

> Learning reliable facial deformations from monocular talking-head videos remains challenging because heterogeneous driving signals act differently across facial regions and Gaussian spatial scales, imperfect head-pose estimates may interfere with non-rigid motion learning, and changing visibility provides uneven constraints on local geometry. We investigate a Gaussian deformation framework that combines adaptive conditional modulation, canonical pose refinement, and observation-aware residual deformation to improve visual fidelity and temporal consistency.

中文问题定义：

> 单目说话视频中的面部形变学习同时受到驱动条件表达、全局坐标可靠性与局部观察状态的影响。音频与上半脸 AU 在不同面部区域的作用存在差异，非均匀 Gaussian 基元具有不同的空间表征尺度；头部位姿估计误差可能干扰非刚性运动学习，而自然头动和表情变化又会改变局部可见性与投影约束。因此，本文研究如何在可靠的规范坐标基础上构建具有空间、尺度及观测条件适应能力的 Gaussian 面部形变模型，以改善合成质量和时间一致性。

### 16.2 论文故事的逻辑顺序

建议 Introduction 按五段组织，Method 按实际执行顺序组织。三个创新点的编号可以保留，但方法章节建议先介绍 CFHS，再介绍 QGSFM 和 PCV-DF。

#### 第一段：研究背景与任务

介绍音频驱动说话人合成的应用，以及 3DGS 在实时渲染和高保真个体化头像中的潜力。TalkingGaussian 通过持久 Gaussian 基元与 Face–Mouth 分解表示面部动态。本文沿用单目个体化训练及双分支框架，不主张单图泛化或免训练的新身份合成。

#### 第二段：单目监督下可靠面部形变学习的挑战

从基础渲染关系出发：

```text
Δx_base = Fθ(x, audio, AU)
I_hat = Renderer(G_deformed, K, R, T)
```

同一二维重建误差可能涉及基础形变、相机投影、遮挡和外观等不同因素。更强的网络容量或更低的 RGB 误差不保证真实三维运动更加准确。因此，本文将问题分解为条件表达、坐标基础和观测适应三个层次，而不将研究限定为极端头部姿态。

#### 第三段：条件与空间表征适配，引出 QGSFM

原始 TalkingGaussian 已具备逐点音频/AU 注意力与多层 HashGrid 空间编码，其不足不是完全缺少空间感知，而是缺少显式共享规范空间中的动态异构条件融合及 Gaussian 尺度感知的条件调制。

SQAF 采用可学习三平面 query 构造逐位置门控融合特征；GSAM 从共享 F16 建立 8/16/32 调制金字塔，并根据空间编码及基础尺度学习混合权重，再通过 FiLM 形成基础形变所需的动态空间特征。二者是一个连续调制方法，不拆成两项独立贡献。

#### 第四段：全局坐标与局部观测可靠性，引出 CFHS 和 PCV-DF

粗 3DMM 跟踪误差可能被局部非刚性形变吸收。CFHS 在训练前利用 DenseMarks 特征、表情解耦的个体模板、连续置信度及全序列残差时间约束修正逐帧相机外参，为双分支训练提供坐标基础。

即使相机校准更可靠，局部观测不均衡仍可能存在。PCV-DF 以固定相机和基础形变后的 Gaussian 为输入，通过低分辨率深度/alpha 预渲染获取逐点可见性近似，结合姿态与视线条件预测有界位移残差。它不继续修正相机，也不替代基础音频运动场。

需要强调，较大转头只是上述问题的典型场景之一；当前方法关注的是观察条件相关的渲染残差，而非证明真实面部表情应随相机视角变化。

#### 第五段：完整框架及方法贡献

全文的统一逻辑为 **Align → Modulate → Refine**：

```text
Monocular talking-head video
              |
              v
  CFHS: canonical pose refinement
   Reliable coordinate foundation
              |
              v
  QGSFM: SQAF + GSAM + FiLM
   Adaptive conditional deformation
              |
              v
  PCV-DF: pose + visibility + bounded residual
   Observation-aware refinement
              |
              v
  Face/Mouth Gaussian rasterization and fusion
              |
              v
  High-fidelity, temporally consistent synthesis (objective)
```

该流程表达的是模块之间的依赖和研究目标，而不是已被证明的严格因果解耦或联合相机优化闭环。

### 16.3 可以直接用于论文的贡献表述

以下为方法贡献候选表述；最终强度应随消融和相关工作对比结果调整。

**英文：**

1. **Query-Guided Scale-Aware Face Modulation (QGSFM).** We introduce a unified modulation mechanism that employs learnable canonical plane queries for spatially adaptive audio–AU fusion, followed by a shared multi-resolution modulation pyramid and Gaussian-level scale routing. This enables facial Gaussians to receive spatially and scale-adaptive conditioning for base deformation prediction.
2. **Canonical Feature Head Stabilizer (CFHS).** We develop an offline pose refinement procedure based on pretrained DenseMarks features, combining an expression-decoupled identity-specific canonical template with continuous alignment confidence and full-sequence temporal regularization of pose increments, aiming to reduce the interference of tracking errors with non-rigid deformation learning.
3. **Pose-Conditioned Visibility-Aware Deformation Field (PCV-DF).** We introduce a bounded residual deformation branch that conditions local Face Gaussian displacement on camera pose, viewing directions, and per-Gaussian visibility descriptors derived from a depth–alpha pre-rendering pass. It refines base deformations under fixed camera poses without replacing the primary audio-driven motion field.

**中文：**

1. 提出查询引导尺度感知人脸调制方法（QGSFM），通过可学习三平面 query 实现音频与上半脸 AU 的空间自适应融合，构建共享多分辨率调制金字塔与 Gaussian 级尺度路由，使基础运动场获得与局部区域和 Gaussian 表征尺度相适配的驱动条件。
2. 设计 Canonical 特征头部稳定器（CFHS），基于预训练 DenseMarks 特征构建分离表情相关变化的个体规范模板，结合连续置信度及全序列位姿增量时间正则进行离线姿态校准，旨在减少全局跟踪误差对局部非刚性形变学习的干扰。
3. 提出姿态条件化的可见性感知形变场（PCV-DF），利用当前模型的深度/alpha 预渲染构建逐 Gaussian 可见性描述，并结合姿态和视线条件预测有界位置残差，在固定相机下精细化 QGSFM 的基础 Face 形变。

CFHS 的独立新颖性需要相对 DenseMarks 跟踪应用的对照支持；PCV-DF 的可见性贡献需要相对等容量残差和仅姿态条件的对照支持。

### 16.4 摘要中的方法概括

**英文：**

> We present a Gaussian talking-head framework for reliable facial deformation learning from monocular videos. It refines camera poses using expression-decoupled canonical feature alignment, learns spatially and scale-adaptive audio–AU modulation for base deformation, and incorporates pose-conditioned visibility-aware residuals to refine local facial Gaussian displacements.

**中文：**

> 本文提出一种面向单目视频的可靠 Gaussian 面部形变建模框架：首先通过表情解耦的规范特征对齐校准相机位姿，其次采用查询引导的空间融合与尺度感知调制学习基础面部形变，最后利用姿态和逐 Gaussian 可见性条件生成有界位置残差，以改善说话人合成的视觉保真度和时间一致性。

摘要的结果部分待完整 baseline、消融和专项实验完成后补写，不预先声称达到 SOTA、恢复真实三维运动或解决极端姿态泛化。

### 16.5 标题方向

推荐标题（不限定极端头部姿态）：

- **Reliable Facial Deformation Learning for High-Fidelity Audio-Driven Gaussian Talking Heads**
- **Align, Modulate, and Refine: Reliable Gaussian Deformation for Audio-Driven Talking Heads**
- **ModulationTalk: Scale-Adaptive and Observation-Aware Deformation for Gaussian Talking Heads**

第一种强调统一研究问题，第二种体现三个模块的实际流程，第三种突出主要网络贡献。若后续时序指标和视觉证据充分，可在标题中进一步强调 temporal stability。方法名称为暂定，投稿前需检查重名。

### 16.6 论文中需要避免的表述

- 不将接近 90° 的极端头部姿态、训练姿态范围外泛化或严重自遮挡恢复作为已验证的贡献；报告实际姿态范围和数据分布。
- 不声称原始 TalkingGaussian 完全没有空间条件注意力或多尺度编码。本文区别在显式规范空间动态融合及 Gaussian 尺度感知的条件调制。
- 不把 learned plane query 或门控图描述为显式语义分割；不声称尺度路由必然形成大小与分辨率的单调映射，需用可视化及消融验证。
- 不把 CFHS 描述为联合优化三维几何和相机、严格刚性/非刚性解耦，或严格基于 SE(3) 流形的测地线时序优化。当前实现固定 3DMM identity 和 expression，优化六维位姿增量，并在归一化增量参数上进行时间正则。
- 不把 DenseMarks 特征、人物相关 UVW 参考或基于 UVW 的头部跟踪本身作为本文首次提出的技术。CFHS 的回归截距对应中心化表情的基准状态，不等于严格中性表情；表情不变性需要实验支持。
- 不把 PCV-DF 描述为相机优化或真实可见性监督。可见性来自模型自身的预渲染，作为残差 MLP 条件输入，不强制不可见点的残差为零。每轴位移上限是模型世界坐标单位，不是毫米。
- 不声称 PCV-DF 恢复真实视角无关三维形变。姿态条件可能导致视角相关的几何变化；应区分目标视角渲染改善和三维一致性，并报告固定音频/AU 的相机扫描结果。
- 不声称 Face branch 直接动态修改 opacity 或 SH color。网络虽然输出 `d_opa`，当前 renderer 未应用它；基础动态更新是 position、rotation、scale，PCV-DF 直接增加的仅为 XYZ 残差。
- 不以总体 PSNR/LPIPS 代替局部运动、姿态质量、时序稳定性或可见性有效性的直接证据。不把递进消融解释为已证明协同作用。
- 原在线 UVW 位姿优化不属于当前论文的第三创新点；不将其算法、贡献或历史结果与 PCV-DF 混用。

### 16.7 建议的实验叙事与消融

#### 16.7.1 当前递进消融与初步证据

当前五视频平均实验中，Baseline、A、B 和完整模型已获得初步结果。下表仅保留用户已提供的主要指标；完整模型在原实验表中记为 B1，论文汇报统一为 C。

| 实验 | QGSFM | CFHS | PCV-DF | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | LMD_px ↓ | tOF_px ↓ |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TalkingGaussian baseline | — | — | — | 28.50926 | 0.88044 | 0.06316 | 14.51972 | 2.966624 | 0.484457 |
| A | ✓ | — | — | 28.61468 | 0.88214 | 0.06220 | 15.19260 | 3.013485 | 0.497804 |
| B | ✓ | ✓ | — | 29.12732 | 0.89388 | 0.05836 | 14.81080 | 3.011977 | 0.443139 |
| C（原 B1） | ✓ | ✓ | ✓ | 29.32848 | 0.89598 | 0.05660 | 13.12114 | 2.935350 | 0.434181 |

初步观察：

- QGSFM 单独加入后，PSNR、SSIM、LPIPS 改善，但 FID、LMD 和 tOF 退步，不能声称它独立改善所有稳定性指标。
- B 相比 A 的 PSNR 增加约 0.513 dB，tOF 下降约 0.05467；C 相比 B 的 PSNR 增加约 0.201 dB，FID 下降约 1.690，LVD 则由 3.266597 增至 3.286799。
- 完整模型相比原始基线的 PSNR 增加约 0.819 dB，LPIPS 下降约 10.39%，tOF 下降约 10.38%，Flow Warp Error Excess 下降约 20.37%。上述是五视频平均初步结果，并非显著性检验或外部模型比较结论。
- 当前递进结果支持继续验证“基础形变表达 → 坐标可靠性 → 观测适应”的研究假设，但不能单独证明三者的独立效应及交互作用。补充去 QGSFM、去 CFHS 等组合对照，统一新旧实验组标签，保留原始记录以便追溯。

#### 16.7.2 QGSFM：条件与尺度适配的机制验证

- SQAF：比较原始注意力、无 query 或无空间门控、固定平均门控和完整空间门控；尽可能控制网络容量及训练预算。
- GSAM：比较固定 8/16/32 分辨率、均匀多尺度融合及学习式路由；按基础尺度和区域统计路由权重。
- 同时报告全脸、上半脸与口唇局部指标，并展示 audio/AU gate heatmap、不同发音/表情下的调制图以及局部渲染 crop。不能只凭全局 PSNR 证明空间专门化。

#### 16.7.3 CFHS：坐标可靠性的机制验证

- 比较粗 3DMM、普通轨迹平滑、普通 DenseMarks 特征对齐、universal/identity/expression_invariant 模板及去连续置信度、去时序正则版本。
- 条件允许时公平比较 DenseMarks + VHAP 跟踪；统一坐标约定、输入和评价方式，说明其与当前 3DMM 的差异。
- 在共同参考姿态上施加已知旋转和平移扰动，测量相对参考的恢复误差，并报告独立关键点重投影误差及修正轨迹的时间统计。参考跟踪不是严格真值。
- 检查表情变化与自然转头共同出现时的结果；对最终实际应用的相机重新计算特征对齐误差，避免将候选优化误差等同于最终位姿误差。
- 模板来自训练帧；如重建评价使用验证 RGB 进行离线相机校准，应如实披露输入条件，不宣称完全不使用目标图像。

#### 16.7.4 PCV-DF：观测条件的独立作用

使用 `docs/pcv_df.md` 中的同一 6k checkpoint 分叉协议：

| 组别 | 残差网络 | Pose | Visibility | 研究问题 |
| --- | --- | --- | --- | --- |
| B | 无有效残差 | — | — | 基础模型 |
| P0 | 等容量残差 | — | — | 网络容量增量 |
| P1 | 等容量残差 | ✓ | — | 姿态条件增量 |
| P2 | 等容量残差 | ✓ | ✓ | 逐 Gaussian 可见性增量 |

P0/P1/P2 参数量一致，但完整模式增加预渲染计算。只有 P2 相对 P1 的稳定收益才能支持可见性的独立贡献；P2 相对 B 的总体改善不足以完成这一归因。

- 使用共同参考位姿统计实际 yaw 范围、分组样本数及各组指标；可以使用训练分位数定义相对姿态区间，但不能把它直接等同于真实解剖学角度或极端姿态。
- 基于共同参考模型分析不同可见性变化程度的帧或区域，检查局部重建增益；观察门控、残差幅度、饱和比例及可见性描述的关系。
- 固定音频/AU，连续改变相机观察方向，检查轮廓跳变、几何残差和跨视角一致性；报告推理 FPS、额外预渲染耗时及显存。

#### 16.7.5 完整系统与外部 Baseline

统一视频划分、输入驱动条件、相机协议、图像分辨率和指标实现。报告 PSNR、SSIM、LPIPS、FID、LMD、tLPIPS、Stability、LVD、tOF、Flow Warp Error Excess，并补充音视频同步指标、推理速度及逐视频结果。区分自重建与未见音频驱动：后者不能用不存在的目标视频计算有参考指标，应评价同步性、自然性和时间一致性，并说明 AU 和头姿来源。

建议优先评估原始 TalkingGaussian（ECCV 2024）、GaussianTalker（ACM MM 2024）、Audio-Plane、SyncTalk++（2025）和 GaussianHeadTalk（WACV 2026）；根据公开代码、训练条件与任务一致性确定最终名单。单图泛化方法若纳入，应另行说明协议差异，不直接混用不同设置的论文指标。

最终应以实际实验支持的结论为准：面部形变表达、视觉保真度、局部运动和时序表现分别报告。大姿态相关结果是专项分析，不再作为全文唯一的研究依据。
