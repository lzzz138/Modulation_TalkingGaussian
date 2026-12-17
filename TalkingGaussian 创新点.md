TalkingGaussian 创新点

11. 当前项目相对于 TalkingGaussian 的三个主要创新点

自然头部运动与复杂面部表情变化下，高保真且时序稳定的音频驱动 Gaussian 说话人合成

本文研究从单段单目视频学习个体化 Gaussian 说话人。在自然说话中，轻微点头、转头和回正可以与眨眼、眉眼变化及口唇开合同时发生。模型需要在这些动作叠加时保留人物外观和面部细节，并使相邻帧的轮廓、纹理及表情变化与真实视频相符。

TalkingGaussian 采用 Face–Mouth 分解。Face branch 建模头部和外部面部形变，Mouth branch 独立建模口腔内部 Gaussian 的位移，两支共享相机并由 3DGS rasterizer 渲染融合。本文在该架构上，分别从驱动条件、头部位姿和逐点观察状态入手。

1. Query-Guided Scale-Aware Face Modulation（QGSFM）。同一帧中，发音与上半脸表情对面部不同区域的驱动作用不同。SQAF 在 XY、YZ、XZ 规范平面上用可学习查询进行逐位置音频–AU 门控融合，GSAM 根据每个 Gaussian 的规范空间特征和基础尺度，自适应混合 8×8、16×16、32×32 三个分辨率的调制图。二者共同为 Face branch 的基础形变提供与区域和尺度相适配的条件。
2. Canonical Feature Head Stabilizer（CFHS）。自然头动与表情同时发生时，粗跟踪误差可能被训练过程吸收到局部非刚性形变中。CFHS 以可靠训练帧构建表情解耦的个体规范模板，经逐帧对齐、连续置信度加权及全序列位姿增量时间正则，离线修正 3DMM 粗跟踪外参，为双分支训练和渲染提供相机输入。
3. Pose-Conditioned Visibility-Aware Deformation Field（PCV-DF）。自然转头及表情变化会改变脸颊、轮廓等区域的局部可见程度。PCV-DF 在给定相机下对基础形变后的 Face Gaussians 做低分辨率深度–alpha 预渲染，将逐 Gaussian 可见性近似与相机姿态、视线方向和基础运动特征结合，预测有界的 XYZ 残差。

创新点编号沿用 QGSFM、CFHS、PCV-DF，方法章节按实际执行顺序介绍 CFHS、QGSFM、PCV-DF。CFHS 在预处理阶段输出 transforms_train.json 和 transforms_val.json，QGSFM 与 PCV-DF 则在 Face branch 的训练和推理中使用。

整体流程图

    flowchart TD
        V["单目说话视频"] --> C["3DMM 粗跟踪与 CFHS 离线校准"]
        C --> P["细化后的相机外参"]
        A["音频与上半脸 AU"] --> Q["QGSFM 基础 Face 形变"]
        Q --> R["PCV-DF 可见性估计与位置残差"]
        P --> R
        A -->|音频特征| M["原有 Mouth 形变"]
        P --> F["双分支 Gaussian 渲染与融合"]
        R --> F
        M --> F

---

12. 创新点一：Query-Guided Scale-Aware Face Modulation（QGSFM）

说话者自然转头时，发音引起的口唇和下颌运动常与眨眼、眉眼等表情变化交叠。QGSFM 对位于不同面部区域、具有不同基础尺度的 Face Gaussians 提供自适应的驱动条件，以保留同时发生的局部表情细节。

SQAF 和 GSAM 构成同一条调制链路。SQAF 将音频与 AU 映射到共享规范三平面并逐位置融合，GSAM 使用共享特征 F16 构建多尺度调制图，由每个 Gaussian 学习尺度混合权重。两者在 Face motion network 中联合训练。

12.1 组成部分一：Spatial Query-Guided Audio–AU Fusion（SQAF）

12.1.1 要解决的问题

音频提供发音相关运动线索，上半脸 AU 提供眨眼、眉眼等表情线索。说话伴随眨眼或转头时，不同面部区域对两类条件的依赖随当前帧变化。基础 Face 形变需要同时保留这些线索。

原始 TalkingGaussian 使用逐点音频和 AU 注意力，根据 Gaussian 空间编码分别调节两类条件。SQAF 在共享规范三平面上使用可学习查询生成两组条件特征，并通过逐位置 softmax 得到随空间位置和当前帧变化的融合特征图。该空间图作为后续多尺度调制的共同输入。

12.1.2 可学习 Plane Query

模块为三个 plane 建立共享于所有帧的可学习参数：

    plane_query: [1,3,32,16,16]

其中 3 对应 XY、YZ、XZ，32 是 query channel，16×16 是基础空间分辨率。它可以理解为

三张可训练的 canonical plane template：参数本身学习稳定的空间组织方式，当前帧的音频和 AU

则在该模板上产生条件偏移。

音频和 AU 分别投影成每个 plane 的通道偏置：

    enc_a        [1,32] → projector → audio_bias [1,3,32,1,1]
    enc_e_global [1, 6] → projector → upper_bias [1,3,32,1,1]

通过广播加法得到两类条件化 query：

    audio_query = plane_query + audio_bias
    upper_query = plane_query + upper_bias

这种设计没有直接让全局条件预测完整调制图，而是让条件在共享空间模板上改变响应，从而保留

跨帧一致的三平面坐标语义。

12.1.3 空间门控融合

两类条件化 query 分别经过卷积得到候选特征：

    audio_candidate: [3,32,16,16]
    upper_candidate: [3,32,16,16]

门控网络将基础 query 和两类候选特征拼接：

    concat(query, audio_candidate, upper_candidate): [3,96,16,16]
                                  │
                                  ▼
                         gate_conv + softmax
                                  │
                                  ▼
                         gate: [3,2,16,16]

这里的两路 softmax 在每个 plane、每个像素位置归一化：

    gate_audio(p) + gate_upper(p) = 1
    
    F16(p) = gate_audio(p) × audio_candidate(p)
           + gate_upper(p) × upper_candidate(p)

因此 gate 不是一组全局音频/AU 权重，而是三平面上的空间变化权重。融合结果

F16: [3,32,16,16] 随当前帧条件变化，并作为后续固定尺度或多尺度 gamma/beta 调制图的共享

生成特征。

12.1.4 SQAF 子模块流程图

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

12.1.5 QGSFM 内部串联关系

SQAF 回答“音频与 AU 如何在三平面空间中分配”，输出统一的 F16；GSAM 回答“每个

Gaussian 应从哪种空间分辨率读取调制”，从 F16 构建多尺度金字塔并进行 Gaussian 级路由。

两者前后相接、共享中间表示并接受同一重建目标监督，共同构成 QGSFM。

---

12.2 组成部分二：Gaussian-Scale-Aware Modulation（GSAM）

12.2.1 要解决的问题

核心问题：统一调制尺度难以显式适配非均匀 Gaussian 的空间表征。

面部动态具有不同空间尺度：眼睑、嘴角等区域可能需要更细粒度的运动表达，而脸颊等区域可能需要更连续的局部运动。经过增密和优化后，Gaussian 基元的基础尺寸、各向异性及空间支持范围也不相同。

原始 TalkingGaussian 已使用多层三平面 HashGrid 编码，因此不能声称其不具备多尺度空间表示。这里的不足特指条件调制没有显式根据各 Gaussian 的基础尺度选择或混合调制分辨率。在本项目的固定分辨率调制对照中，所有 Gaussian 均读取同一 16×16 条件调制图，难以主动适配上述表征差异。

GSAM 基于 SQAF 的共享融合特征构建 8×8、16×16、32×32 调制金字塔，结合静态空间编码和 canonical/base scale，学习每个 Gaussian 的尺度混合权重，并通过 FiLM 调制其空间特征。目标是使基础形变场具有更灵活的区域与尺度表达能力。

不同尺度的实际作用应由路由权重、固定尺度及均匀融合消融验证，而不预设大 Gaussian 必然选择低分辨率、小 Gaussian 必然选择高分辨率。

12.2.2 多尺度调制金字塔

音频与 AU 首先按照第 5 节所述方式生成共享特征：

    DeepSpeech → AudioNet + AudioAttNet ─┐
                                         ├─→ audio/AU gated fusion → F16
    Upper-face AUs → AU encoder ─────────┘

其中：

    F16: [3, 32, 16, 16]

这里的 3 对应 XY、YZ、XZ 三个 plane。当前实现不训练三套完全独立的生成器，而是从同一个

F16 构建三尺度特征：

                             stride-2 Conv
                           ┌────────────────→ F8  [3,32, 8, 8]
                           │
    F16 [3,32,16,16] ──────┼────────────────→ F16 [3,32,16,16]
                           │
                           └─ bilinear upsample + Conv
                                             → F32 [3,32,32,32]

每个尺度分别经过 1×1 Conv: 32 → 24，输出 12 个 hash channel 的 gamma 和 beta：

    M8:  [1,3,2,12, 8, 8]
    M16: [1,3,2,12,16,16]
    M32: [1,3,2,12,32,32]

三种调制图共享上游 audio/AU 条件和 F16 特征，因此实验变量主要是空间分辨率，而不是三套

互不相关的调制网络。

12.2.3 Gaussian 尺度描述符

尺度路由使用 Gaussian 模型中的 canonical/base scale，而不是 deformation MLP 当前帧预测的

d_scale。渲染器将下面的数据传入 MotionNetwork：

    pc.get_scaling.detach(): [N,3]

对每个 Gaussian 的三个正尺度 s_x, s_y, s_z 取对数：

    log_s = log(clamp(s, 1e-8))                         [N,3]
    mean_s = mean(log_s, dim=-1)                        [N,1]
    q = [mean_s, log_s_x-mean_s, log_s_y-mean_s,
         log_s_z-mean_s]                                [N,4]

mean_s 表达 Gaussian 的总体大小，后三维表达三个轴相对于均值的各向异性。detach() 保证

路由损失不会通过该输入直接改变 Gaussian 的基础尺度。

12.2.4 Gaussian-Level Scale Router

路由器输入由静态三平面 HashGrid 特征和尺度描述符组成：

    static enc_x [N,36] ─┐
                         ├─ concat [N,40] → Linear 40→32 → ReLU
    scale q      [N, 4] ─┘                         → Linear 32→3 → Softmax
                                                                   │
                                                                   ▼
                                                        W [N,3]
                                                      = [w8,w16,w32]

每个 Gaussian 获得一组满足 w8 + w16 + w32 = 1 的路由权重。当前版本是

Gaussian-level routing：同一个 Gaussian 的三个 plane 和每个 plane 的 12 个 hash channel

共享这组尺度权重，暂时不做 channel-level 或 hash-level routing。

路由器最后一层采用以下初始化：

    weight = 0
    bias   = [-1, 2, -1]       # 依次对应 8、16、32

因此训练初期优先使用已经验证过的 16×16 路径，再逐步学习是否将不同 Gaussian 路由到

8×8 或 32×32。

12.2.5 多尺度采样、融合和 FiLM

对一个 plane，以 XY 为例，Gaussian 的 XY 坐标会分别在三个尺度的调制图中进行双线性采样：

    XY coordinates [N,2]
            ├─ grid_sample(M8)  → gamma8,  beta8  [N,12]
            ├─ grid_sample(M16) → gamma16, beta16 [N,12]
            └─ grid_sample(M32) → gamma32, beta32 [N,12]

然后由该 Gaussian 的路由权重进行尺度混合：

    gamma_hat = w8*gamma8 + w16*gamma16 + w32*gamma32
    beta_hat  = w8*beta8  + w16*beta16  + w32*beta32

最终保持原来的 FiLM 公式：

    feat_dyn = (1 + strength*tanh(gamma_hat))*feat + strength*beta_hat

XY、YZ、XZ 三个 plane 分别处理后仍得到：

    3 × [N,12] → enc_x_dyn [N,36]

因此后续 audio attention、eye attention、[N,74] 特征拼接和 deformation MLP 与原流程兼容。

12.2.6 QGSFM 完整流程图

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

12.2.7 训练约束和日志

多尺度版本沿用原有重建、形变、mask、attention 和 LPIPS 损失。与固定 16×16 版本相比，

TV loss 改为三个尺度 TV loss 的平均值：

    L_TV_multi = (TV(M8) + TV(M16) + TV(M32)) / 3

当前第一版没有加入 routing entropy、load balancing 或 Gaussian-scale prior loss，避免将多个

实验因素混在一起。训练时 TensorBoard 每 100 iteration 记录：

    scale_router/weight_8
    scale_router/weight_16
    scale_router/weight_32

它们是当前帧所有 Gaussian 的平均路由权重，可用于观察路由是否始终退化到某一个尺度。

默认参数：

    --geometry_mod_multiscale 1
    --geometry_mod_map_res 16

可以通过训练脚本的第四个参数控制多尺度开关：

    # 开启 8/16/32 多尺度调制（默认）
    bash scripts/train_xx.sh data/<ID> output/<run_name> <GPU_ID> 1
    
    # 固定 16×16 调制，用作消融实验
    bash scripts/train_xx.sh data/<ID> output/<run_name> <GPU_ID> 0

多尺度与固定尺度模型的 checkpoint 结构不同，加载时会进行一致性检查，不能直接混用。

---

13. 创新点二：Canonical Feature Head Stabilizer（CFHS）

13.1 它要解决什么问题

在自然转头、点头和表情变化交叠的帧中，单目跟踪需要从同一画面估计全局头姿和局部非刚性运动。3DMM 粗跟踪的旋转或平移误差会改变 Face 和 Mouth 的共同投影。图像监督下，局部 Gaussian 位移可能补偿这部分投影误差，使转头过程中的面部轮廓和细节出现跨帧偏移。

CFHS 在 3DMM tracking 与相机外参生成之间运行。它首先从可靠训练帧构建人物专属 canonical 特征模板。默认的 expression_invariant 模式采用表情 PCA 和加权岭回归估计表情解耦参考。在固定 3DMM 身份和表情参数的条件下，每帧直接与模板对齐，求得六维 SE(3) 位姿增量，再以连续置信度及全序列时间正则约束修正量。输出的相机外参由两个 Gaussian 分支共同使用，时间约束作用于附加修正量，原始轨迹继续提供自然头动的信息。

DenseMarks 已将规范特征用于 FLAME/VHAP 单目跟踪，并估计人物相关的 UV 特征纹理。CFHS 的设计集中于表情相关变化分离、可靠锚点模板、连续置信度控制与残差时序优化，模板表情解耦的贡献通过同设置下的模板对照判断。

其数据流如下。

    ori_imgs + parsing + landmark confidence + track_params.pt
        → DenseMarks canonical feature extraction
        → expression-decoupled identity-specific template
        → per-frame SE(3) direct alignment and confidence weighting
        → full-sequence temporal refinement of pose increments
        → track_params_canonical.pt
        → transforms_train.json / transforms_val.json

CFHS 的优化变量为每帧六维位姿增量，Gaussian 训练与推理直接使用预处理输出的相机。

13.2 第一步：提取逐帧 Canonical 特征

对每一帧原始图像，DenseMarks 输出：

    uvw feature: [3,Hf,Wf]
    head mask:   [Hf,Wf]

这里的 uvw 不是 RGB 颜色，而是与统一头部表面对应的 canonical embedding。直观理解是：

同一人的鼻梁位置即使在不同帧、不同角度下出现在不同像素处，理想情况下仍应具有相近的

canonical 特征。

提取结果保存在 canonical_features/ 中。manifest 会记录图像哈希、特征尺寸、模型权重哈希和

帧顺序；图像被修改、帧数不一致或权重不匹配时会明确报错，防止错误复用旧缓存。

13.3 第二步：选择可靠帧并建立人物模板

模板不能由任意单帧直接复制，因为单帧可能包含闭眼、张嘴、自遮挡或 tracking 误差。系统先用

粗 3DMM 姿态和几何计算每个表面 anchor 的朝向与 z-buffer 可见性，再综合以下指标选择模板帧：

- landmark detector confidence；
- 3DMM landmark 重投影误差；
- 刚性头部区域的可见比例；
- yaw 分箱，保证模板包含不同观察角度；
- 每个 yaw 区间的候选帧数量上限，避免正脸帧淹没侧脸帧。

默认只从训练区间，即完整序列前 10/11 中选择模板帧，避免读取验证帧建立模板。最多使用

128 个可靠帧。

对同一 3DMM 刚性表面点，在所有可靠帧的投影位置采样 DenseMarks 特征，然后聚合为人物专属

模板：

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

默认的 expression_invariant 模式还会对 3DMM expression 参数做 PCA，并用岭回归分离与表情

相关的特征变化。回归截距对应中心化表情系数下的基准模板特征，可减弱张嘴或眨眼对模板的影响。每个

anchor 还会根据跨帧重复性、观测覆盖率和 yaw 覆盖率得到模板可靠性权重。

13.4 第三步：每帧直接对齐模板

对第 t 帧，以粗姿态 (R_t^0,T_t^0) 为起点，只优化一个 6 维修正：

    delta_xi_t = [rotation correction, translation correction]
    
    (R_t*,T_t*) = compose_increment(delta_xi_t, R_t^0,T_t^0)

修正后的姿态把刚性 3D anchor 投影到当前帧，在投影点采样当前 DenseMarks 特征，并与模板中同一

表面位置的特征比较：

    L_align(t) = sum_i w_(i,t) ||F_t(project(T_t* X_i)) - f_bar_i||
                 / sum_i w_(i,t)

w_(i,t) 同时包含模板可靠性、当前姿态可见性、head mask 和图像边界检查。这样，大 yaw 下被

遮挡的一侧不会参与对齐。优化还包含 pose prior，并限制最大旋转和平移修正，避免特征歧义把

姿态拉到不合理位置。

这一过程与相邻光流跟踪的关键区别是：每一帧都直接对齐同一个模板。某段侧脸发生遮挡后，人物

重新转回正脸时仍然对齐原模板，不依赖遮挡期间累计下来的轨迹。

13.5 连续置信度：避免逐帧硬切换

早期实现采用“通过检查就全部使用修正，否则完全退回粗姿态”的硬切换。若相邻两帧刚好落在

阈值两侧，姿态会突然跳变。当前实现为每帧计算 0～1 的连续置信度：

    c_t = geometric_mean(
        anchor confidence,
        improvement confidence,
        coverage confidence,
        spatial confidence,
        bound confidence
    )
    
    delta_xi_t_applied = c_t × delta_xi_t

五个组成部分分别检查：

1. Anchor 数量：当前帧是否有足够多可靠表面点；
2. 损失改善：优化后 canonical 特征误差是否真的下降；
3. 覆盖保留率：优化后仍在 mask 和图像范围内的 anchor 是否大量丢失；
4. 空间分布：anchor 是否同时覆盖二维头部区域，而不是集中在一个很小的局部；
5. 边界余量：修正是否贴近最大旋转或最大平移限制。

置信度高时保留大部分直接对齐结果；证据较弱时只应用较小修正；检查完全失败时自然回到粗

3DMM 姿态。这里通过缩放 SE(3) twist 实现连续插值，而不是在两个姿态矩阵之间逐元素平均。

13.6 全序列 SE(3) 时间约束

连续置信度消除了硬切换，但逐帧特征本身仍可能存在轻微噪声。因此系统在所有批次完成后，对

整段修正序列统一执行时间优化，而不是只在每个 32 帧 batch 内平滑：

    L_temporal = L_data
               + lambda_c × L_coarse
               + lambda_v × L_velocity
               + lambda_a × L_acceleration

其中：

    L_data         = ||delta'_t - delta_t_applied||²
    L_coarse       = (1-c_t) ||delta'_t||²
    L_velocity     = ||delta'_t - delta'_(t-1)||²
    L_acceleration = ||delta'_(t+1)-2delta'_t+delta'_(t-1)||²

- L_data 保留每帧 canonical 对齐提供的观测；
- L_coarse 让低置信度帧更靠近原始粗姿态；
- L_velocity 抑制相邻修正突然变化；
- L_acceleration 抑制单帧尖峰和高频摆动。

旋转和平移先分别用允许的最大修正幅度归一化，避免单位不同导致某一项主导优化。当前默认权重

为 lambda_v=0.15、lambda_a=0.05、lambda_c=0.10，优化 100 步。时间项作用于“附加的

姿态修正”，因此原始 3DMM 轨迹中的真实快速转头仍被保留。

13.7 两轮模板更新

完整对齐执行两轮：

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

第一轮改善模板帧的姿态；第二轮使用高置信度结果重新计算可见性和模板，再从原始粗姿态出发得到

最终修正。若高置信度模板帧不足，则安全回退到第一轮选择的可靠帧集合。

13.8 完整流程图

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

13.9 输出与诊断文件

CFHS 生成：

    canonical_features/
    canonical_template.npz
    canonical_diagnostics.json
    track_params_canonical.pt
    transforms_train.json
    transforms_val.json

- canonical_features/：逐帧 DenseMarks 特征、head mask 和校验 manifest；
- canonical_template.npz：模板特征、anchor 可靠性、模板帧和 yaw 分箱；
- track_params_canonical.pt：保留原 3DMM 参数，并保存最终 rot、trans 和 euler；
- canonical_diagnostics.json：记录每帧置信度及其五个分量、优化前后损失、原始与应用后的修正、
  时间调整量、重投影误差和旋转速度/加速度；
- transforms 文件：TalkingGaussian 训练和渲染实际读取的相机外参。

诊断中的 accepted 仅表示 confidence >= 0.5 的高置信度统计，不再控制全量采用或完全回退。

判断方法是否有效时，应同时查看渲染视频、旋转加速度、LVD、tLPIPS、tOF 和 Flow Warp Error；

不能只凭 canonical 特征损失下降就断言最终视频一定更稳定。

13.10 新视频的数据处理方式

完整预处理并启用 CFHS：

    python data_utils/process.py data/<ID>/<ID>.mp4 \
        --head_stabilizer canonical \
        --canonical_python /path/to/python>=3.10 \
        --densemarks_repo /path/to/densemarks \
        --densemarks_weights /path/to/model.safetensors \
        --canonical_keep_cache

基础预处理已经完成时，只执行 canonical 对齐：

    python data_utils/process.py data/<ID>/<ID>.mp4 \
        --task 11 \
        --canonical_python /path/to/python>=3.10 \
        --densemarks_repo /path/to/densemarks \
        --densemarks_weights /path/to/model.safetensors \
        --canonical_keep_cache \
        --canonical_overwrite

然后同步刷新 transforms：

    python data_utils/process.py data/<ID>/<ID>.mp4 \
        --task 9 \
        --track_params track_params_canonical.pt

--canonical_keep_cache 会保留特征，后续调整置信度或时间约束时无需再次运行 DenseMarks。

DenseMarks 提取环境要求 Python 3.10 或更高；几何可见性和对齐阶段使用 TalkingGaussian 环境并

依赖 CUDA。

---

14. 创新点三：PCV-DF 姿态条件化的可见性感知形变场

14.1 要解决的问题

头部转动和局部表情变化同时发生时，同一批 Face Gaussians 在相邻帧中的投影面积、遮挡关系与深度顺序可能发生变化。即使使用 CFHS 校准后的相机和 QGSFM 基础形变，鼻梁、两侧脸颊与面部轮廓仍会受到程度不同的图像约束。

PCV-DF 对基础形变后的 Face Gaussians 执行低分辨率、无梯度的深度–alpha 预渲染，计算逐 Gaussian 可见性近似。该描述与相机旋转、逐点视线及基础运动特征共同输入残差网络，为 XYZ 预测带门控的有界修正量。相机保持给定值，音频和 AU 驱动的基础形变继续承担主要运动。

该模块针对当前观察条件下的残余重建误差。预渲染描述反映模型内部的可见程度，已有的整模块消融对应启用残差分支后的变化。可见性输入本身的增量由同容量的仅姿态分支与姿态加可见性分支对照。

14.2 当前实现与训练配置

以固定的 CFHS 相机和完整 QGSFM 为基础，为 Face 基础位移添加有界姿态残差。

训练顺序为 Mouth 50k → Face 50k → Fuse 10k。Face 阶段在第 6k–9k 步渐进启用残差，之后共同训练。

QGSFM 每帧运行一次。用基础形变后的 Gaussians 进行短边 128 像素的无梯度预渲染。

将累计深度除以 alpha，以投影有效性、采样 alpha、归一化深度差及其置信度组成可见性描述。

残差分支的可见性输入取自当前相机和模型的预渲染。

残差网络输入 36 维空间、32 维音频、6 维 AU、6 维旋转、3 维视线和 4 维可见性特征。

共享层为 87→64→64，输出为位移和门控。位移头零初始化，门控初始偏置为 −2。

每轴最大附加位移为 0.001 模型世界坐标单位，残差正则权重为 0.001，两者均随启用强度渐增。

基础几何和运动继续由最终 RGB 渲染监督训练，增密统计也来自最终渲染。

Fuse 在首次前向前冻结几何和全部运动参数，沿用原外观微调。推理保留残差和预渲染。

入口 scripts/train_pcv_df.sh，配置、恢复及四组等容量对照见 docs/pcv_df.md。

分叉对照包含残差关闭、无姿态条件残差、仅姿态残差和姿态加可见性残差。

相关设计背景包括 SDTalk 的分区与粗细运动建模，以及 SyncTalk++ 的头姿稳定思路。在线 UVW 位姿优化属于仓库的历史实验，当前方法中的姿态校准由 CFHS 离线完成。

15. 三个创新点之间的关系

主线是在自然头部运动与复杂面部表情同时发生时，维持合成的人脸保真度与跨帧稳定性。单目渲染监督同时受到相机投影、局部运动和当前可见表面的影响。三个模块分别处理生成流程中的一个环节。

  自然说话场景中的困难                          	模块与处理阶段                                 	对合成目标的作用                                
  转头、点头与表情变化交叠时，粗跟踪误差可能被写入局部非刚性形变     	CFHS 在训练前校准头姿，时间正则作用于归一化的位姿修正量          	提供一致的投影坐标，减少跟踪波动对跨帧渲染的干扰，同时保留原轨迹中的自然运动信息
  发音、眨眼和眉眼变化在不同位置和空间尺度上产生不同运动         	QGSFM 在 Face branch 中融合音频与 AU，再进行 Gaussian 级多尺度调制	保留同时发生的表情细节，为基础形变提供适配区域和尺度的条件           
  转头与非刚性运动改变局部遮挡和投影，基础形变仍可能出现视角相关的重建残差	PCV-DF 用当前相机和基础形变计算可见性近似，再预测小幅位置残差      	在当前观察条件下精细化基础形变，支持面部轮廓和局部细节的连续呈现        

CFHS 校准后的相机供 Face 和 Mouth 共用，也用于 PCV-DF 的可见性预渲染。QGSFM 先生成基础 Face 形变，PCV-DF 再叠加位置残差，最终与原有 Mouth branch 合成。当前的时序证据来自跨帧图像变化与参考视频的比较。各模块对姿态、表情或可见性的独立贡献以匹配消融为依据。

16. 论文叙事与实验依据

16.1 研究定位

本文面向由单段单目视频训练的个体化音频驱动 Gaussian 说话人合成，研究对象是包含自然转头、轻微点头等头动，并伴随眨眼、眉眼活动和口唇开合等表情变化的说话序列。复杂表情在这里指自然说话中多个面部区域同时或连续变化，具体表现以测试视频为准。

高保真对应生成画面与参考画面在外观、纹理及面部细节上的一致程度。时序稳定对应轮廓、纹理和表情随相邻帧的变化与参考视频相符，正常头部运动和发音动作应随时间保留。两方面分别由图像指标、跨帧指标及对齐的连续帧或视频支持。

英文问题定义  

We study high-fidelity and temporally stable audio-driven Gaussian talking-head synthesis under natural head motion and complex facial expression changes. When head motion coincides with articulation and upper-face activity, pose estimation errors can interfere with non-rigid deformation learning, audio and expression cues affect facial regions at different scales, and changing visibility leaves uneven image observations across the face.

16.2 Introduction 的五段逻辑

1. 从自然说话的现象切入。 说话者会一边转头或点头，一边改变口型和眉眼表情。个体化合成需要在这些动作交叠时保留人物外观，让轮廓和表情随时间连贯变化。自然转头和眉眼、口唇变化可以作为切入场景，正文中的具体误差现象以同帧渲染为依据。
2. 从单目监督解释困难。 对一帧图像，刚性头姿、非刚性表情与局部可见性共同决定二维投影。粗相机残差可能在训练中被 Face 位移补偿。音频和 AU 在区域与尺度上的影响随帧变化，部分面部 Gaussian 的图像约束也会随着头动和表情变化而变弱。
3. 顺着生成流程引出方法。 CFHS 先用经过表情解耦的个体规范模板修正外参；QGSFM 在规范空间生成空间与尺度自适应的基础 Face 形变；PCV-DF 根据当前姿态和逐点可见性估计有界位置残差。原有 Mouth 分支与 Face 共享校准后的相机。
4. 交代相对于基础模型的改动。 TalkingGaussian 已采用逐点音频/AU 注意力、多层空间编码以及 Face–Mouth 分解。本文的改动集中于显式规范平面的音频–AU 融合和逐 Gaussian 尺度路由、针对表情变化的离线姿态校准，以及利用深度–alpha 预渲染条件化的局部残差。
5. 用现有实验收束主线。 五段留出视频的自重建结果显示，完整模型相对 TalkingGaussian 的 PSNR 提高约 0.82 dB，LPIPS 和 tLPIPS 分别下降约 10.4% 和 6.9%。以此支持整体画质与跨帧变化一致性的改善。自然转头和表情交叠时的具体画面表现，由后续同音频、同时间点的定性图和连续渲染补充。

16.3 论文贡献表述

中文

1. 提出 CFHS，从可靠训练帧的 DenseMarks 规范嵌入构建表情解耦的个体参考模板，并以连续置信度和全序列位姿增量时间正则进行离线相机校准，减轻自然头动和表情共现时的跟踪误差对形变学习的干扰。
2. 提出 QGSFM，使用可学习规范平面查询对音频和上半脸 AU 进行逐位置融合，再由 Gaussian 级尺度路由混合多分辨率调制特征，为同时发生的发音与表情变化提供区域与尺度自适应的基础 Face 形变。
3. 提出 PCV-DF，以固定相机下基础形变后的 Face Gaussians 为输入，从深度–alpha 预渲染估计逐点可见性，并结合姿态和视线预测有界位置残差，使基础形变能够适应自然头动时变化的局部观察条件。

英文

1. Canonical Feature Head Stabilizer (CFHS). We refine tracked poses offline using an expression-decoupled, identity-specific template built from DenseMarks embeddings. Confidence-weighted alignment and temporal regularization of pose increments reduce the interference of tracking errors with non-rigid deformation learning.
2. Query-Guided Scale-Aware Face Modulation (QGSFM). We use learnable canonical plane queries to fuse audio and upper-face action units spatially, and route multi-resolution modulation features according to each Gaussian's canonical position features and base scale. The resulting modulation conditions the base Face deformations on simultaneous articulation and facial activity.
3. Pose-Conditioned Visibility-Aware Deformation Field (PCV-DF). We estimate per-Gaussian visibility from a depth–alpha pre-render of the base-deformed Face Gaussians and combine it with camera pose and viewing direction to predict bounded position residuals under fixed camera poses.

16.4 摘要中的方法与结果概括

自然头部运动与复杂面部表情往往同时出现，使单目说话人合成难以在保留面部细节的同时维持跨帧一致性。本文提出一套面向个体化音频驱动 Gaussian 说话人的方法。CFHS 通过表情解耦的个体规范模板离线校准头部位姿；QGSFM 将音频与上半脸 AU 融合为空间和尺度自适应的基础形变条件；PCV-DF 根据当前相机和逐 Gaussian 可见性预测有界位置残差。在五段单目视频的留出自重建中，完整模型相较于 TalkingGaussian 将 PSNR 提高 0.82 dB，LPIPS 与 tLPIPS 分别降低 10.4% 和 6.9%。

High-fidelity, temporally stable Gaussian talking-head synthesis from monocular video is challenging when natural head motion coincides with complex facial expression changes. We refine the tracked head poses offline using an expression-decoupled canonical template, learn spatially and scale-adaptive modulation of audio and upper-face action units for base deformation, and predict bounded position residuals from pose and estimated per-Gaussian visibility. In held-out reconstruction on five monocular videos using tracked poses and upper-face action units, the full model improves PSNR by 0.82 dB and reduces LPIPS and tLPIPS by 10.4% and 6.9%, respectively, relative to TalkingGaussian.

16.5 当前论文标题

Personalized Gaussian Talking Heads with Pose Refinement and Adaptive Facial Deformation

标题沿用论文初稿的表述。自然头部运动、复杂面部表情、高保真和时序稳定分别在摘要、引言动机和结果中展开。

16.6 论文表述与证据对应

  表述             	当前对应的实现或证据                              
  自然头部运动与复杂面部表情变化	指实际测试视频中的转头、点头、回正及自然说话中的眉眼、口唇变化。姿态范围、表情类型和样本覆盖以原始序列为准。
  音频驱动与表情条件      	音频提供发音相关驱动，Face branch 另外接收上半脸 AU，渲染使用给定的头姿。留出自重建使用测试段的音频、从测试帧提取的 AU 和头姿，CFHS 模板由训练帧建立。
  高保真与时序稳定       	PSNR、SSIM、LPIPS 和 FID 反映画面质量的不同方面。tLPIPS 度量生成与参考视频相邻帧变化的感知差异。表情动作和自然头动的具体表现应结合对齐的连续帧或视频。
  表情解耦的个体模板      	DenseMarks 已支持规范特征跟踪及人物相关纹理。CFHS 的表情回归截距对应中心化表情系数的基准状态，独立作用以普通个体模板和表情解耦模板的对照为依据。
  可见性与位置残差       	可见性描述来自当前模型的深度–alpha 预渲染。PCV-DF 更新的是当前相机下的 Face Gaussian 位置，验证结论对应可见性输入对渲染的增量。

16.7 实验叙事与消融

16.7.1 已有的五视频汇总结果

下表与当前论文的 Table 1 和 Table 2 采用同一组名，列出与主线直接相关的指标。

  方法                 	PSNR（dB）↑	SSIM ↑	LPIPS ↓	FID ↓	LMD（px）↓	tLPIPS ↓
  TalkingGaussian    	    28.51	0.8804	 0.0632	14.52	  2.9666	  0.1100
  w/o CFHS           	    28.84	0.8859	 0.0596	13.29	  2.9505	  0.1078
  w/o QGSFM          	    29.29	0.8951	 0.0562	13.34	  2.9348	  0.1025
  w/o PCV-DF         	    29.13	0.8939	 0.0584	14.81	  3.0120	  0.1036
  w/o CFHS and PCV-DF	    28.61	0.8821	 0.0622	15.19	  3.0135	  0.1099
  Ours（完整模型）         	    29.33	0.8960	 0.0566	13.12	  2.9354	  0.1024

- CFHS。完整模型相对 w/o CFHS 的 PSNR 提高约 0.49 dB，tLPIPS 由 0.1078 降至 0.1024。在关闭 PCV-DF 的条件下，加入 CFHS 的 PSNR 增量约为 0.51 dB。两种组合都显示了加入这一姿态校准模块后的重建收益。
- QGSFM。完整模型相对 w/o QGSFM 的 PSNR 提高约 0.04 dB、FID 降低约 0.22，LPIPS 和 LMD 略有增加。当前指标反映的是整个调制模块的增量，区域自适应和尺度路由的作用需要独立对照。
- PCV-DF。与 w/o PCV-DF 相比，完整模型的 FID 由 14.81 降至 13.12，LMD 由 3.0120 px 降至 2.9354 px，Sync-C 由 5.374 增至 5.914。这是加入整个残差场后的变化，姿态与可见性输入分别对应下述分叉对照。

当前可用结果是五视频均值。逐视频日志用于核实改善在不同说话人和序列中的分布，报告波动、检验显著性或做条件分组时均需对应的原始记录。

16.7.2 与主线对应的定性图

图 2 采用跨模型全脸对比。每行在同一身份和同一测试时间点对齐参考帧与各模型结果。优先从已有测试视频中选取一段自然转头并伴随发音的序列，再选一段眨眼、眉眼与口型连续变化的序列。在图中保留连续的代表帧，视频中保留相同帧范围和音频。重点观察头部轮廓、面部纹理和表情过渡。

当前图 2 保留图注，待实际渲染补齐后撰写观察结论。本版以全脸同帧对比和五视频整体指标组织结果。

16.7.3 三项机制对照

  模块    	优先对照                                    	需要共享的条件                                 
  CFHS  	identity vs. expression_invariant       	DenseMarks 特征、模板帧、锚点、粗 3DMM 输入和其他求解参数。报告同一测试序列的重建结果，有可用的独立关键点或参考位姿时补充对齐指标。
  QGSFM 	同一多尺度调制图下，均匀权重 vs. 学习式路由。固定 16×16 可作为单尺度参考。	同一音频–AU 融合、静态空间特征、调制分辨率组合和训练预算。         
  PCV-DF	P1（仅姿态）vs. P2（姿态＋可见性）。另保留残差关闭与 P0（无观测条件残差）用于解释容量增量。	来自同一 6k Face checkpoint 的分叉，同一 CFHS 相机、Mouth checkpoint、残差网络容量及评估协议。

PCV-DF 的分叉配置见 仓库中的 PCV-DF 说明。P2 相对 P1 对应加入逐 Gaussian 可见性描述的效果。若后续报告推理效率，应在同一硬件、分辨率和计时口径下记录预渲染开销。

16.7.4 比较协议与待补材料

主结果沿用当前论文的留出视频自重建口径。补齐五段视频的来源、训练与测试帧范围、分辨率和帧率，并核对每个基线采用的模型版本、训练或适应方式、输入条件和评估实现。GaussianTalker 的同名实现须以实际 checkpoint 确认。逐视频日志、对齐后的渲染和机制对照记录用于支撑论文中的专项结论。

如后续加入未见音频驱动，单独说明音频、AU 与头姿来源，并使用与该协议匹配的同步和视频证据。
