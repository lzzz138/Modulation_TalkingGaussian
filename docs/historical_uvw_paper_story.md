# 历史在线 UVW 位姿方案：归档叙事

以下内容对应历史 D 组，不代表当前 PCV-DF 方法，也不是当前论文贡献建议。

## 16. 历史在线位姿方案的论文叙事（不作为 PCV-DF 的实现说明）

### 16.1 建议的核心问题

论文不宜把问题简单写成“TalkingGaussian 的调制图分辨率不够”或“我们增加若干模块”。这种表述
容易被审稿人理解为局部工程改动，而且 CFHS 与 Face branch 看起来缺少联系。

更合适的核心问题是：

> Talking head Gaussian avatars require local audio-driven deformation to be learned in a stable spatial
> coordinate system. Existing motion fields do not explicitly align heterogeneous driving signals with
> facial regions and Gaussian spatial scales, while unreliable large-pose tracking further corrupts the
> coordinate system in which these local motions are learned.

对应的中文问题定义是：

> 音频驱动的 Gaussian 数字人需要在稳定的空间坐标中学习局部面部形变。然而，现有 motion
> field 缺少对异构驱动条件、局部空间区域和 Gaussian 表征尺度的显式对齐；大姿态下不可靠的
> 头姿跟踪又会破坏这种空间对应关系，最终造成局部运动表达不足和全局头部抖动。

这个问题可以概括为：

```text
Reliable and Scale-Aligned Gaussian Motion Learning

               What drives the motion?
                         │
                  SQAF
       Audio–AU spatial alignment
                         │
                         ▼
             Where and at what scale?
                         │
                  GSAM
       Gaussian-scale-aware routing
                         │
                         ▼
           In which coordinate system?
                         │
               CFHS initialization + UVW-guided online pose refinement
```

三个创新点覆盖相互关联的层次：QGSFM 联合处理 **condition alignment** 和
**scale alignment**，CFHS 提供离线 **coordinate initialization**，固定 UVW 对应将
**coordinate reliability** 延伸到训练过程。

### 16.2 论文故事的逻辑顺序

建议 Introduction 按以下顺序展开。

#### 第一段：TalkingGaussian 的优势与基本前提

TalkingGaussian 通过 persistent Gaussian fields 和 Face–Mouth decomposition 获得高效、结构
稳定的说话人渲染。其关键过程是：在 canonical Gaussian field 上查询空间特征，根据音频和表情
预测形变，再通过跟踪得到的相机姿态进行渲染。

这里自然引出一个隐藏前提：准确的动画要求 **驱动条件、Gaussian 空间表示和相机坐标三者保持
一致**。

#### 第二段：条件与空间区域没有显式对齐

语音和 AU 是两种异构驱动信号。语音主要描述发音状态，AU 描述眼部和上半脸表情。将它们作为
全局向量送入 deformation MLP，虽然可以产生运动，但没有明确建模两类条件在不同面部区域的
相对作用。

由此提出第一个观察：

> A global condition vector tells the network what happens, but does not explicitly tell it where each
> driving source should dominate.

QGSFM 的第一个组成部分因此引入 learned plane queries。query 提供 canonical 空间模板，空间 gate 再决定
每个位置更依赖 audio candidate 还是 AU candidate，生成空间条件化的 modulation feature。

#### 第三段：固定调制分辨率与 Gaussian 尺度不匹配

即使获得了空间调制图，单一 `16×16` 分辨率仍对所有 Gaussian 一视同仁。Gaussian field 本身是
多尺度且非均匀的：不同 Gaussian 的尺寸和各向异性不同，densification 后的局部结构也具有更细
的空间支持范围。

由此提出第二个观察：

> A single modulation resolution cannot simultaneously preserve smooth regional motion and resolve local
> high-frequency deformation for heterogeneous Gaussians.

QGSFM 的第二个组成部分从共享 `F16` 构建 `8/16/32` modulation pyramid，并让每个 Gaussian 根据静态
HashGrid 特征和 detached canonical scale 学习一组尺度混合权重。这里应使用“learns to select or
mix suitable modulation resolutions”，不要在没有可视化证据时直接声称“小 Gaussian 一定选择
32×32”。

#### 第四段：不稳定相机坐标会污染局部形变学习

前两个模块都依赖 canonical Gaussian 坐标和每帧相机姿态。当大 yaw 导致自遮挡时，可用
landmark 变少，轮廓点的像素位置与真实表面位置也更难稳定对应，容易污染粗 3DMM pose。相机
误差会被训练过程吸收到 Gaussian deformation 中，使网络用局部非刚性形变补偿全局刚性误差，
并在渲染中表现为整体头部抖动。

由此提出第三个观察：

> Scale-aware local motion remains ill-posed when the global camera coordinate is temporally unreliable.

第二个创新点 CFHS 在训练前建立人物专属 canonical 特征模板，使每帧直接对齐同一模板，
再用连续可靠性融合和全序列 SE(3) 时间约束得到相机初值。第三个创新点利用多视角固定
Gaussian UVW 对应，让当前头像的渲染结果在训练中进一步校准训练帧相机。

#### 第五段：方法闭环

最终方法形成以下闭环：

```text
CFHS provides the initial camera trajectory
                │
                ▼
fixed UVW correspondences guide online pose refinement
                │
                ▼
SQAF aligns audio/AU with spatial regions
                │
                ▼
GSAM aligns modulation resolution with local representation
                │
                ▼
deformation MLP predicts local face motion in the refined coordinate system
```

论文的主张应落在“更可靠、更细致的 motion learning”上，而不是仅强调网络更复杂。

### 16.3 可以直接用于论文的贡献表述

英文 contribution list 可以写成：

1. **Query-Guided Scale-Aware Face Modulation (QGSFM).** We introduce a unified face modulation method
   that first employs learnable canonical plane queries to spatially gate audio and upper-face AU
   conditions, and then constructs a shared multi-resolution modulation pyramid with a Gaussian-level
   router conditioned on static spatial features and canonical Gaussian scales. This enables each facial
   Gaussian to receive source-aware and scale-adaptive modulation before FiLM-based deformation.
2. **Canonical Feature Head Stabilizer (CFHS).** We build an expression-insensitive identity template from
   reliable multi-view canonical features, directly align every frame to this shared template, and combine
   continuous alignment confidence with full-sequence SE(3) temporal refinement for stable camera transforms.
3. **Fixed-UVW-Guided Alternating Pose Refinement.** We robustly bind canonical UVW descriptors to facial
   Gaussians using reliable multi-view observations, then alternate per-frame camera updates driven by
   stable-region UVW/RGB rendering consistency with Face and Mouth reconstruction.

中文表述可以写成：

1. 提出查询引导尺度感知人脸调制方法（QGSFM）：首先基于可学习三平面 query 对音频和 AU
   条件进行逐位置门控融合，再通过共享多分辨率调制金字塔和 Gaussian 级路由器，为不同空间
   位置与尺度的 Gaussian 自适应混合调制分辨率；
2. 提出 Canonical 特征头部稳定器（CFHS）：从可靠多视角观测构建表情不敏感的人物模板，
   将每帧直接对齐共享模板，并结合连续置信度与全序列 SE(3) 时间约束生成稳定相机轨迹。
3. 提出固定 UVW 对应引导的交替位姿优化：通过多视角可靠观测为 Face Gaussian 绑定规范特征，
   在双分支训练中交替进行稳定区域的渲染位姿校准与原有 Face/Mouth 重建。

### 16.4 摘要中的一句话方法概括

可以使用下面这句作为摘要方法部分的基础：

> We present a reliable and scale-aligned Gaussian motion framework that first stabilizes large-pose
> camera trajectories with CFHS, refines training-frame poses through fixed-UVW rendering consistency,
> then spatially fuses audio and AU conditions through SQAF and routes facial Gaussians across
> multi-resolution modulation fields with GSAM.

对应中文：

> 我们提出一种可靠且尺度对齐的 Gaussian 运动建模框架：先由 CFHS 提供离线相机初值，
> 再用固定 UVW 渲染一致性校准训练帧位姿，同时通过 SQAF 与 GSAM 学习空间化、尺度自适应
> 的面部形变。

### 16.5 标题方向

如果实验结果同时证明局部质量和大姿态稳定性，可以考虑：

- **Reliable and Scale-Aligned Gaussian Motion Fields for Talking Head Synthesis**
- **ScaleTalkGaussian: Scale-Aligned Motion Fields with Canonical Pose Stabilization**
- **Stable Gaussian Talking Heads via Query-Guided Modulation and Scale-Aware Routing**

第一种覆盖三个创新点且不把论文标题绑定在某一个实现细节上。第二种更强调方法名称，
但需要全文统一使用该名称。第三种更具体，适合实验主要围绕 Face branch 和稳定性展开的情况。

### 16.6 论文中需要避免的表述

- 不要把 learned plane query 描述成显式人脸语义分割。当前 gate 是从重建监督中学习的空间权重，
  没有区域语义标签；
- 不要声称 router 必然建立“大 Gaussian→低分辨率、小 Gaussian→高分辨率”的单调映射。当前
  router 同时读取空间特征和尺度描述符，输出是学习到的混合权重；
- 不要把 CFHS 描述成 jointly optimizing 3D geometry and pose。当前实现固定 3DMM geometry，
  优化每帧姿态的 SE(3) 增量，并在整段修正序列上施加时间约束；
- 不要把 DenseMarks 本身描述为本文创新。当前创新点是人物模板构建、直接姿态对齐、连续
  可靠性融合和全序列时间优化组成的稳定流程；
- 不要声称 Face branch 动态修改 opacity 或 SH color。网络虽然输出 `d_opa`，当前 renderer 没有
  应用它，实际动态更新的是 position、rotation 和 scale；
- 不要仅凭总体 PSNR/LPIPS 证明尺度路由或头部稳定。每个主张都需要对应证据。
- 不要将 UVW 在线优化描述成验证帧的位姿学习，或声称它已在所有质量指标上超过仅用 CFHS；
  训练帧在线修正与验证帧离线位姿应分别说明。

### 16.7 建议的实验叙事与消融

为了验证三个创新点及 QGSFM 内部两个子模块的作用，建议至少设置以下递进消融：

| 实验 | SQAF | Modulation pyramid | Scale router | CFHS | 在线 UVW 位姿 | 回答的问题 |
| --- | --- | --- | --- | --- | --- | --- |
| A0 TalkingGaussian baseline |  |  |  |  |  | 原始性能 |
| A1 global/ungated modulation |  |  |  |  |  | 仅增加调制是否有效 |
| A2 SQAF | ✓ |  |  |  |  | 空间条件融合是否有效 |
| A3 multi-scale uniform average | ✓ | ✓ |  |  |  | 多尺度本身是否有效 |
| A4 GSAM | ✓ | ✓ | ✓ |  |  | 自适应路由是否优于平均融合 |
| A5 QGSFM＋CFHS | ✓ | ✓ | ✓ | ✓ |  | 离线位姿校准是否进一步改善结果 |
| A6 QGSFM＋CFHS＋在线 UVW | ✓ | ✓ | ✓ | ✓ | ✓ | 训练内位姿校准的增量效果 |

此前五视频位姿消融以相同 QGSFM 配置比较 **A：粗 3DMM、B：CFHS、
C：CFHS＋双分支交替位姿优化**。此前实验对应表中的 A4/A5/A6，但不代替 SQAF 与
GSAM 的单独消融。比较 B 与 C 时须保持数据划分、训练预算与评价协议一致。

对应证据建议如下：

- QGSFM/SQAF 子模块：全脸与上半脸/下半脸区域的 PSNR、LPIPS、landmark error；audio/AU gate
  heatmap；去掉 query、去掉 gate、固定平均 gate 的消融；
- QGSFM/GSAM 子模块：固定 `8×8`、固定 `16×16`、固定 `32×32`、uniform multi-scale 和 learned
  router 对比；按 Gaussian scale 分组统计 routing weights；嘴角、眼睑等局部 crop 的质量；
- CFHS：按 yaw 区间报告 LVD、tOF、Flow Warp Error 和 pose acceleration；与粗 3DMM、
  普通轨迹平滑、无连续置信度、无时间约束以及通用/人物/表情不敏感模板对比；重点展示
  ‘转头—遮挡—返回’序列；
- 固定 UVW 在线优化：报告可绑定 Gaussian 比例、可靠 UVW 像素覆盖率、候选位姿接受率，
  并对已知旋转/平移扰动直接测量恢复误差；再比较 B/C 的质量与时间指标，尤其检查
  大 yaw、遮挡及返回片段；
- 完整模型：PSNR、SSIM、LPIPS、FID、CSIM 等总体指标，以及 lip synchronization 指标。总体
  图像质量与时间稳定性应分别报告，避免单一指标承担全部结论。

只有当这些消融支持对应假设后，摘要和结论中才使用“improves spatial specialization”、
“adapts modulation scale”或“reduces large-pose jitter”等结果性表述。
