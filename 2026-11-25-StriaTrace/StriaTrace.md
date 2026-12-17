# StriaTrace: Efficient Tracing and Diagnosis for Online LLM Inference (Operational Systems)

> 阅读时间：2026-11-25

## 0. 论文信息

- **系统**：StriaTrace
- **作者**：Haonan Wu、Yanqing Chen、Kun Qian、Xue Li、Jingbo Xu、Erci Xu、Ennan Zhai、Wenyuan Yu、Guangtao Xue、Jingren Zhou
- **机构**：上海交通大学、阿里巴巴集团、上海市可信数据流通与治理及 Web3 重点实验室（上海交通大学）
- **来源**：OSDI ’26，Operational Systems Paper，2026 年 7 月，印刷页 627–645。[USENIX 论文页面](https://www.usenix.org/conference/osdi26/presentation/wu-haonan)
- **原文**：[本地 PDF](./StriaTrace.pdf) · [USENIX 正式版](https://www.usenix.org/system/files/osdi26-wu-haonan.pdf)
- **页数**：本地 PDF 共 20 页。第 1 页为会议封面，第 2 页对应印刷页 627。下文链接使用 PDF 阅读器页码。
- **关键词**：在线 LLM 推理、TTFT、TPOT、关键路径、跨层追踪、经验 Roofline、异常诊断
- **阅读状态**：未开始

## 0.1 阅读进度

- [x] Abstract（PDF p. 2）
- [ ] §1 Introduction（PDF pp. 2–3）
- [ ] §2 Background（PDF pp. 3–4，Figure 1）
- [ ] §3 Motivation（PDF p. 4，Figure 2，Table 1 位于 p. 5）
- [ ] §4 Exploring Design Space（PDF p. 5，Figure 3）
- [ ] §5.1 Overview（PDF p. 6，Figure 4）
- [ ] §5.2 Host-side Tracing（PDF pp. 6–7，Table 2、Figure 5）
- [ ] §5.3 Device-side Tracing（PDF pp. 7–8，Figure 6）
- [ ] §5.4 Trace Analysis（PDF pp. 8–9，Figures 7–8）
- [ ] §6.1 Setup（PDF p. 10）
- [ ] §6.2 Overhead Analysis（PDF p. 10，Figure 9 和 Table 3 位于 p. 9）
- [ ] §6.3 Effectiveness of Anomaly Detection（PDF pp. 10–11，Figure 10）
- [ ] §6.4 StriaTrace in Production（PDF p. 11，Table 4）
- [ ] §7 Case Study（PDF pp. 11–13，Figure 11）
- [ ] §8 Discussion（PDF pp. 13–14）
- [ ] §9 Related Work、§10 Conclusion（PDF p. 14）
- [ ] 附录 A–C（PDF pp. 18–20，按需回查）
- [ ] 我的总结与复述

## 0.2 建议阅读主线

1. 先用 Figures 1–3 串起一次请求的执行流程，标出延迟指标的测量区间和跨进程同步点。
2. 结合 Figures 4–8，沿着一个 inference step 追踪 CPU 与 GPU 事件的采集、关联、保留和报告。
3. 对读 §6.3、§6.4 和 §7，分别记录故障注入的检测结果、生产告警的判定口径，以及 SRE 在案例中用到的证据。再回看 §6.2 的开销。

## Abstract

- 摘要如何界定在线推理的可观测性问题？它提出了哪些关于追踪开销和现场诊断的主张？

### ==我的笔记==

LLM Serving和LLM Training不同，Serving更强调稳定地追求SLOs，而Training更强调高吞吐量，因此Serving需要更加注重改进追踪和诊断方案。已有解决方案的两大局限：

- 已有追踪工具的==过高开销==
- 以训练为中心的诊断工具不适合捕捉在推理过程中的零星异常

所以作者的方法来自生产经验：

- **追踪同步节点**
- **追踪重要路径**
- **仅在异常情况下进行详细跟踪**

两项创新：

作者还训练了一个**“用回归拟合出来的延迟上界”**模型，**就是一条线性回归拟合出来的 P99 延迟上界（roofline）**。它回答的是：**这一轮推理处理了这么多 token，慢到什么程度才值得排查？**

此外还有一个**“基于关联分析的诊断”**，是把同一次推理 step 的 CPU span、Python 调用栈和 GPU kernel 事件放到同一条时间线上，对照它们在各个 rank 上何时发生。

## 1. 引言（Introduction）

- 偶发的推理延迟异常会怎样影响 SLO？线上请求的哪些特征增加了离线复现的难度？

### 我的笔记

（待读后填写）

## 2. 背景（Background）

[Figure 1 · 分布式推理流程（PDF p. 3）](./StriaTrace.pdf#page=3)

![image-20261125103946310](./assets/image-20261125103946310.png)

### 我的笔记

（待读后填写）

## 3. 动机（Motivation）

### 3.1 普遍存在的性能退化（Pervasive Performance Degradation）

[Figure 2 · 生产环境中的 TTFT 和 TPOT 尖峰（PDF p. 4）](./StriaTrace.pdf#page=4)

![image-20261125104345847](./assets/image-20261125104345847.png)

- 图中平均值与尾部延迟各呈现什么现象？TTFT 和 TPOT 的 SLO 违约分别按什么单位统计？

  平均值都非常稳定，但是尾部延迟波动较大。5.34%的**requests**违反了TTFT SLO，1.18%的**tokens**违反了TPOT SLO。

### 3.2 现有方案的局限（Limitations of Existing Solutions）

[Table 1 · 现有追踪和诊断方案对比（PDF p. 5）](./StriaTrace.pdf#page=5)

- 按数据来源、采集策略、开销和在线诊断能力阅读表格。训练诊断依赖的哪些条件在在线推理中难以满足？

### 我的笔记

（待读后填写）

## 4. 设计空间探索（Exploring Design Space）

[Figure 3 · 关键同步点（PDF p. 5）](./StriaTrace.pdf#page=5)

![image-20261125112431833](./assets/image-20261125112431833.png)

- 图中的 KV cache 访问和 EngineCore ↔ GPUWorker RPC 在哪里阻塞请求推进？
- 同步边界、关键路径和异常时的细粒度保留，各自决定了追踪流程中的什么？

### ==我的笔记==

为了实现对推理服务的低开销和持续的追踪，作者提出了三个原则：

- **原则一：在关键同步点插桩，而不是逐一在内部函数插桩。**

  图 3 标出了两类：访问外部 KV cache，以及 `EngineCore` 和 `GPUWorker` 之间的 RPC。比如，`EngineCore` 把任务派给 worker 后，得等执行结果才能推进。在这个边界打点，就能先判断**时间花在派发前，还是派发后的执行与等待**。确定慢在哪一段以后，再用更细的信号查原因。

- **原则二：优先追踪决定完成时间的关键路径，而不是详尽追踪。**

  只是在关键同步点插桩还是代价太大。

  一个推理实例里，主线程、后台线程和 GPU 经常同时工作。**关键路径是这次 step 必须走完的一串依赖。** 后台线程忙了 20 ms，如果这段工作和推理完全重叠，step 可以照常结束。如果后台线程占住 GIL，导致主线程迟迟发不出下一个 GPU kernel，这段等待就会拖长 step，并在 GPU 时间线上留下空档。

- **原则三：部署异常驱动的高保真的追踪**

  > ==其实采样的压力还是和全量采集一样的，只是在存储和传输阶段的压力变小了。==

  偶发尖峰可能只出现一次，所以需要在运行时持续采集。以 GPU 轨迹为例，StriaTrace 对正常 step 默认只留下汇总指标。等后面的 **Roofline** 判定某个 step 在相近 token 数下慢得反常，就保留该 step 的完整 kernel 轨迹。这样，工程师事后还能看到**卡顿发生当时**的现场，日常传输和存储的数据量也能降下来。

## 5. 系统设计（Design）

### 5.1 总览（Overview）

[Figure 4 · StriaTrace 架构（PDF p. 6）](./StriaTrace.pdf#page=6)

![image-20261125141702966](./assets/image-20261125141702966.png)

- 实例侧采集器与集中分析后端各负责哪些步骤？关联 CPU、GPU 与请求轨迹时需要哪些元数据？

### 我的笔记

StriaTrace主要有三种不同的追踪数据：

- CPU端数据：在系统模组之间的处理延迟
- GPU端数据：记录硬件级别的运行
- 基础元数据：包含request ID和instance IDs，用来记录这是那一次请求？以及这个请求经过了哪些推理实例？

### 5.2 主机侧追踪（Host-side Tracing）

#### 5.2.1 粗粒度插桩（Coarse-grained Instrumentation）

[Table 2 · 单步函数调用统计与插桩范围（PDF p. 6）](./StriaTrace.pdf#page=6)

- 同步边界与 semantic span 分别标记什么？阅读 Table 2 时，区分函数种类、调用次数和插桩 span 数。

#### 5.2.2 细粒度上下文采样（Fine-grained Context Profiling）

[Figure 5 · 后台线程与推理主线程的 GIL 争用（PDF p. 7）](./StriaTrace.pdf#page=7)

> **插图占位** · `![Figure 5 · 后台线程与推理主线程的 GIL 争用](./assets/figure-5.png)`

- 对照两个 rank 的时间线，py-spy 堆栈、线程状态和 kernel 空档如何互相印证？

#### 5.2.3 降低运行时开销（Minimizing Runtime Overhead）

- OpenTelemetry 后台导出在哪个环节引入延迟抖动？StriaTrace 选择在哪个执行窗口导出 trace？

### 我的笔记

（待读后填写）

### 5.3 设备侧追踪（Device-side Tracing）

#### 5.3.1 面向硬件执行的插桩（Hardware-Centric Instrumentation）

[Figure 6 · CPU 与 GPU 瓶颈的时间线对比（PDF p. 7）](./StriaTrace.pdf#page=7)

> **插图占位** · `![Figure 6 · CPU 与 GPU 瓶颈的时间线对比](./assets/figure-6.png)`

- StriaTrace 订阅哪些 CUPTI 活动？如何从 kernel 的间隔和持续时间判断瓶颈可能位于哪一侧？

#### 5.3.2 按异常保留数据（Anomaly-Driven Data Retention）

- 正常 step 留下哪些信息？检测到异常时保留哪些细节？采集、传输与存储三个环节各有什么成本？

### 我的笔记

（待读后填写）

### 5.4 追踪分析（Trace Analysis）

#### 5.4.1 面向异常检测的自适应 Roofline（Adaptive Roofline for Anomaly Detection）

[Figure 7 · 经验 Roofline 的拟合过程（PDF p. 8）](./StriaTrace.pdf#page=8)

> **插图占位** · `![Figure 7 · 经验 Roofline 的拟合过程](./assets/figure-7.png)`

- Prefill 和 Decode 的 token 数分别如何定义？P99 边界如何从历史数据拟合并更新？
- 图中的异常判定以哪个延迟指标为对象？这个判定与请求级 TTFT、TPOT 的 SLO 有什么关系？

#### 5.4.2 分层分析与报告（Hierarchical Analysis and Reporting）

[Figure 8 · Perfetto 端到端时间线（PDF p. 9）](./StriaTrace.pdf#page=9)

![image-20261126152443861](./assets/image-20261126152443861.png)

- Request、Framework 和 Kernel 三层各呈现什么？报告如何将主导延迟的 span 与 py-spy 堆栈、GIL 状态或 kernel 异常关联？

### 我的笔记

便于深入观察，StriaTrace将执行上下文组织成三个语义层：

- request层（最上面 `LLMRequest` 那条带 `Req id` 的蓝色长条）：当前看的是哪条请求，以及它在时间轴上覆盖的范围。观察端到端生命周期，区分排队时延和总体延迟超时。
- 框架层（中间 `Engine Core` 和 `GPU Worker 0` 下的彩色区块）：vLLM 当时在做什么（如调度器判断，KV cache block分配，worker协调活动）。`Engine Core` 下能看到 `prefill`、`decode`、`execute_model`、`sample_tokens` 等阶段。`GPU Worker 0` 下能进一步看到 `model_forward`。
- 内核层（底部 `Kernel strm. 1`、`Kernel strm. 2` 和 `Mem strm. 1`）：GPU 上实际运行的 kernel，以及内存传输分别发生在哪些时间段。

## 6. 实验评估（Evaluation）

### 6.1 实验设置（Setup）

[实验设置（PDF p. 10）](./StriaTrace.pdf#page=10) · [对照工具配置（附录 B，PDF pp. 18–19）](./StriaTrace.pdf#page=18)

- 记录硬件、模型、部署拓扑、并行度、请求到达过程与长度设置。比较各工具时，它们的采集范围分别是什么？

| 对照组 | 开启的采集与配置 | 指标 | 结果 | 我的理解 |
| --- | --- | --- | --- | --- |
| Baseline | | | | |
| NSys | | | | |
| TProf | | | | |
| Scalene-0.1 / Scalene-0.01 | | | | |
| Stria-C | | | | |
| Stria-G | | | | |
| Stria | | | | |

### 6.2 开销分析（Overhead Analysis）

[Figure 9 · 追踪工具的延迟开销对比（PDF p. 9）](./StriaTrace.pdf#page=9)

> **插图占位** · `![Figure 9 · 追踪工具的延迟开销对比](./assets/figure-9.png)`

[Table 3 · 追踪数据生成速率（PDF p. 9）](./StriaTrace.pdf#page=9)

- 分别记录 Prefill 的 TTFT 和 Decode 的 TPOT，包括中位数、P99、并发度和相对 Baseline 的变化。
- 对读 Stria-C、Stria-G 和 Stria，观察 CPU、GPU 采集各自的延迟与数据量开销。

### 6.3 异常检测效果（Effectiveness of Anomaly Detection）

[Figure 10 · 两类注入异常在 Roofline 图上的分布（PDF p. 10）](./StriaTrace.pdf#page=10)

> **插图占位** · `![Figure 10 · 两类注入异常在 Roofline 图上的分布](./assets/figure-10.png)`

- Injected、Intrinsic 和 Normal 是如何标注的？召回率的分母是什么？实验覆盖了哪些异常类型？

| 实验组 | 判定口径 | 指标与结果 | 我的理解 |
| --- | --- | --- | --- |
| Host-side stall | | | |
| Device-side contention | | | |

### 6.4 生产环境中的 StriaTrace（StriaTrace in Production）

[Table 4 · 生产异常与诊断结果（PDF p. 11）](./StriaTrace.pdf#page=11)

![image-20261125145041278](./assets/image-20261125145041278.png)

- 硬件、配置和代码问题的定位粒度有什么差异？哪些情况需要人工利用历史 trace 回查？
- 生产环境如何判断误报？持续性能退化在什么情况下会影响经验基线？

### 我的笔记

（待读后填写）

## 7. 案例研究（Case Study）

### ==7.1 端到端诊断（End-to-End Pipeline Diagnosis）==

[Figure 11 · Token 采样延迟尖峰的追踪时间线（PDF p. 12）](./StriaTrace.pdf#page=12)

![image-20261125150601454](./assets/image-20261125150601454.png)

- 按「慢 step → 慢 rank → span → GPU 空档 → Python 堆栈」记录排查顺序。SRE(工程师) 用什么证据确认问题及修复效果？

  | 步骤                            | 主要执行组件                                                 | 用了什么信息，交给下一步什么                                 |
| ------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
  | **1. 找出哪个 step 异常**       | `EngineCore` 的 step 插桩 + **Roofline**                     | 插桩提供 step 耗时和工作量。Roofline 用 token 数查出相近工作量下的历史延迟边界。图 11 里，连续几个 decode step 的活跃请求保持稳定，通常耗时约 **75 ms**，有一步却超过 **160 ms**。这一步给后面划出了**要查的实例和时间窗**。 |
| **2. 保住异常现场**             | **Filter** + 集中后端的 **Storage**                          | Roofline 的异常判定让 Filter 保留该 step **已经采到的 GPU kernel 明细**。后端可以用这些记录，连同 CPU span 和 py-spy 快照，还原那个时间窗里发生了什么。 |
  | **3. 从整个实例缩到一个 rank**  | 集中后端的 **Analyzer**，使用各 `GPUWorker` 的 span 和同步边界 | 把同一个 step 的各 rank 时间线放在一起看。**Rank 1 明显落后**，其他 rank 被它拖住。下一步的范围就从「8 张 GPU 的整个 step」缩到 **Rank 1 在该 step 内的活动**。 |
| **4. 从 rank 缩到一个执行阶段** | **Analyzer**，关联 CPU 语义 span 和 CUPTI 的 GPU 轨迹        | Rank 1 的 **`sample` span 拉长**，同一时段的 GPU kernel 流出现约 **80 ms 空档**。CPU span 给出阶段名，GPU 时间线给出等待发生的时间。合起来，下一步就知道该看**哪个 worker、哪个阶段、哪段时间的 CPU 调用栈**。 |
  | **5. 从阶段缩到可疑代码**       | **py-spy** 提供快照，**Analyzer** 做关联                     | 取 Rank 1 推理主线程在这段时间内的快照。线程处于活跃状态、持有 GIL，多次采样的栈顶是 **`make_ndarray_with_pad`，`torch_utils.py:349`**。调用栈还给出了触发路径：`sample_tokens` 经采样惩罚逻辑进入补齐函数。**可疑函数、行号和调用链**就是交给 SRE 的线索。 |
| **6. 确认为什么慢，并验证修复** | **SRE 和 vLLM 工程团队**                                     | 工程师查代码发现，带采样惩罚的请求会触发历史 token 序列补齐。大 batch、长序列下，原实现产生大量临时对象，并反复分配和释放内存。团队改用在预分配内存上操作的 C++ 算子，复测发现**该函数调用的 P99 从 110 ms 降到 43 ms**。 |

### 7.2 借助追踪数据加速定位（Telemetry-accelerated Localization）

> 疑问：这个问题并没有触发Roofline告警，是通过每周的回归测试发现的，那StriaTrace不应该会记录出错时的相关数据啊？为什么工程师还能借助StriaTrace定位问题？

- FlashAttention 回归中，CPU span 与 kernel 符号各提供了什么线索？附录 C.2 如何检验这些线索？
- 投机解码案例中，哪些 token 计数需要对照？如何从计数差异继续定位到调度逻辑？

### 7.3 经验与教训（Experiences & Lessons）

- 作者从持续观测、跨层关联和推理主线程的热路径分别总结了什么经验？

### 我的笔记

==**py-spy 能把卡顿定位到可疑的 Python 函数，甚至给出文件名和行号。**==它定期给线程的调用栈拍一张「快照」，记录线程当时执行到哪里、是从哪些函数一路调用过来的。StriaTrace 用的是 **10 ms** 的采样间隔。 [py-spy 文档](https://github.com/benfred/py-spy) · [StriaTrace §5.2.2](https://www.usenix.org/system/files/osdi26-wu-haonan.pdf#page=7)

在图 11 里，**Rank 1 的 `sample` 阶段变长，GPU 同时出现约 80 ms 的空档**。作者去看这段时间的 py-spy 快照，发现推理主线程连续多次出现在 `make_ndarray_with_pad`，栈顶指向 `torch_utils.py:349`。这样，排查范围就从「采样慢」缩小到一个具体的函数和代码位置。 [图 11](https://www.usenix.org/system/files/osdi26-wu-haonan.pdf#page=12) · [完整调用栈](https://www.usenix.org/system/files/osdi26-wu-haonan.pdf#page=19)

**采样给的是定位线索。** 短暂卡顿可能刚好落在两次采样之间。即使多次采到同一行，也要结合代码和其他 trace 判断它是在做大量计算、分配内存，还是在等某个调用返回。

## 8. 讨论（Discussion）

- 主机侧低频采样和设备侧有限的事件覆盖，会在哪些情况下限制定位？
- 如果迁移到 SGLang 或另一种 GPU 平台，哪些组件需要适配？论文对这些迁移给出了什么证据？

### 我的笔记

（待读后填写）

## 9. 相关工作（Related Work）

- 端到端推理 profiling 与训练诊断各使用什么粒度的信号？这些信号能回答本文提出的哪些定位问题？

### 我的笔记

（待读后填写）

## 10. 结论（Conclusion）

- 通读结论后，为论文的主要主张找出对应的实验图表或生产案例。

### 我的笔记

（待读后填写）

## 参考文献与附录索引

- [References（PDF pp. 15–17）](./StriaTrace.pdf#page=15)
- [附录 A · 主机侧插桩点（PDF p. 18）](./StriaTrace.pdf#page=18) · [Table 5 · Span、进程与线程清单（PDF p. 18）](./StriaTrace.pdf#page=18)
- 附录 B · 追踪工具配置 · [B.1 NSys、B.2 TProf（PDF p. 18）](./StriaTrace.pdf#page=18) · [B.3 Scalene（PDF p. 19）](./StriaTrace.pdf#page=19)
- [附录 C.1 · Token 采样延迟尖峰（PDF p. 19）](./StriaTrace.pdf#page=19) · [Table 6 · 慢 rank 的 Python 调用栈（PDF p. 19）](./StriaTrace.pdf#page=19)
- [附录 C.2 · FlashAttention 性能退化（PDF pp. 19–20）](./StriaTrace.pdf#page=19) · [Table 7 · 两个构建的 kernel 符号（PDF p. 20）](./StriaTrace.pdf#page=20) · [Table 8 · 不同 SM 可用率下的 kernel 延迟（PDF p. 20）](./StriaTrace.pdf#page=20)
- [附录 C.3 · 投机解码中的 ghost tokens（PDF p. 20）](./StriaTrace.pdf#page=20)

## 我的复述

- **一句话概括**：
- **问题与核心机制**：
- **最关键的实验证据及出处**：
- **适用范围与局限**：

## 疑问与待查资料

| 问题 | 出处（小节 / 图表 / 页码） | 当前理解 | 待查资料或实验 |
| --- | --- | --- | --- |
| | | | |
