# RSInfer: An RSI-Native LLM Serving Engine for Live, Compositional, and Safe Self-Improvement

> 阅读时间：待记录

## 0. 论文与材料

- **作者**　Tianyuan Wu、Wei Gao、Ruibo Fan、Chaokun Chang、Hanfeng Lu、Yuechen Tao、Yinghao Yu、Wei Wang
- **机构**　香港科技大学、阿里巴巴集团
- **技术报告**　2026 年 11 月历史版本，共 35 页，下文使用 PDF 阅读器页码。作者于 11 月 21 日从仓库主分支移除这份 PDF，并将报告标为待发布。[本地 PDF](./RSInfer.pdf) · [归档原件](https://github.com/open-agent-infra/RSInfer/blob/fd0c0e0a5da4e15ef23ea93b7953aa28f44e5a3b/doc/RSInfer_Technical_Report.pdf) · [移除记录](https://github.com/open-agent-infra/RSInfer/commit/014b0950ab6cf3205b3a0119f83edb1e219fde87)
- **配套材料**　作者的中文项目说明，归档自提交 `fd37e72`。正文保留了对应的 9 张本地配图。[本地项目说明](./官方项目说明.md) · [GitHub 对应版本](https://github.com/open-agent-infra/RSInfer/blob/fd37e72101adf871a2f284c20a73c6be84e196ba/README_zh.md)
- **关键词**　递归自我改进（RSI）、LLM 推理服务、热更新、CUDA Graph、分布式提交与回滚
- **阅读状态**　已开始

### 阅读进度

- [ ] 动机与目标（图 1）
- [ ] 微内核、逻辑单元与状态单元（图 2）
- [ ] 变更推导、提交与回滚（图 3）
- [ ] 热更新耗时与单卡、四卡推理表现（图 4–6）
- [ ] 多轮请求、优化轨迹与正确性验证（图 7–9）
- [ ] 我的复述与待查问题

### 建议阅读主线

1. 先看图 2，找出调度策略、模型权重和 KV 缓存分别由谁持有。
2. 带着“如果 Agent 换掉一个已被 CUDA Graph 捕获的算子，会发生什么？”读图 3。从发起变更一直追到下一次图回放，再追一次失败路径。
3. 用图 4 回答“一轮修改要等多久”，再用图 6–8 回答“修改后的系统服务真实请求时表现怎样”。两次回答各记下基线和指标。

## 1. 动机与目标

原文入口：§1 从 [p. 2](./RSInfer.pdf#page=2) 开始。图 1(b) 在同页。关于开发实例和独立冷启动验收的分工，见 [§2.3，p. 6](./RSInfer.pdf#page=6)。

[图 1 · RSInfer 工作概览](./assets/fig1_headline.png)

![RSInfer 全景概览](./assets/fig1_headline.png)

- 假设 Agent 连续尝试两版调度策略。沿着“修改 → 重启 → 验证 → 下一轮”列出时间花在哪里，哪些步骤还需在独立实例上重做？

  按每轮都重启的做法，试 A 和试 B 各走一遍：**改策略 → 停掉旧进程并启动新进程 → 初始化 CUDA 和通信组、加载权重、录制 CUDA Graph → 发请求验证**。只改了排序规则，也得为整套引擎的初始化付两次时间成本。[RSInfer 项目说明](https://github.com/open-agent-infra/RSInfer#motivation)

  用 RSInfer，Agent 可以在同一个实例里**热加载 A、试跑，再热加载 B、试跑**。每轮主要花时间在修改代码、等待安全切换、重载受影响的单元，以及跑测试上。比如只换排序策略，官方示例里的 GPU worker 可以继续用已加载的权重和已录制的 CUDA Graph。[官方热更新示例](https://github.com/open-agent-infra/RSInfer/blob/master/doc/quickstart_zh.md)

  **准备采纳 B 时，才在独立实例上从 B 的确切版本冷启动，重做正确性和性能验证。** 如果要声称 B 优于 A，就让两版都在相同硬件、请求轨迹和预热规则下复测。开发实例上的快测用来筛候选，独立实例上的结果用来决定是否采纳。

- 同一段代码在反复热改的进程和全新启动的进程中，为什么可能给出不同的结果？作者希望为每个候选版本记录什么信息？

**我的笔记**

## 2. 系统架构与单元边界

原文入口：[§2 设计原则，p. 5](./RSInfer.pdf#page=5) · [§3 系统架构，p. 7](./RSInfer.pdf#page=7) · [图 2，p. 8](./RSInfer.pdf#page=8) · [§4 两类模型的接入与演进，p. 12](./RSInfer.pdf#page=12)。

[图 2 · 进程、逻辑单元与状态单元](./assets/fig2_arch_map.png) · [官方单元架构图源文件](https://github.com/open-agent-infra/RSInfer/blob/fd37e72101adf871a2f284c20a73c6be84e196ba/doc/modules.html)

![RSInfer 进程与单元全景图](./assets/fig2_arch_map.png)

- 如果只换调度策略，图中哪个单元需要重新加载？权重、KV 池和 NCCL 通信组此时由谁持有？
- 对照说明中的 P1–P7，选一条原则追到接口。例如，多种缓存池各自有容量限制时，调度器怎样判断一个请求能否进入？

**我的笔记**

## 3. 一次变更如何生效，又如何撤回？

原文入口：[§3.3–3.4，p. 10](./RSInfer.pdf#page=10) · [图 3，p. 11](./RSInfer.pdf#page=11) · [§5 验证方法，p. 14](./RSInfer.pdf#page=14)。

[图 3 · 绑定方式、动作等级与变更协议](./assets/fig3_tx_protocol.png) · [作者的形式化验证说明](https://github.com/open-agent-infra/RSInfer/blob/fd37e72101adf871a2f284c20a73c6be84e196ba/tests/framework/formal/README.md)

- 对比在线配置变更和替换已捕获的 GPU 算子。依赖边与绑定方式怎样决定哪些单元要重载、哪些 CUDA Graph 要重录，以及是否要排空请求？
- 从多卡场景任选一个 worker 提交失败的时刻。此时其他 rank 可能处于什么状态？协议如何决定继续提交、回滚或恢复服务？
- TLA+ 模型检查、Python 轨迹回放、CUDA Graph 回放前检查和独立冷启动复测，各自能为哪一种正确性主张提供证据？

| 选取的变更 | 受影响单元与状态 | 准备阶段 | 切换或回滚条件 | 恢复服务的依据 |
| --- | --- | --- | --- | --- |
| | | | | |

**我的笔记**

## 4. 实验与证据

### 4.1 热更新要等多久？

原文入口：[§6.1，p. 17](./RSInfer.pdf#page=17) · [图 4(c)，p. 18](./RSInfer.pdf#page=18) · [表 4 与节省时间的算式，p. 19](./RSInfer.pdf#page=19)。核算时先区分发起的事务、成功提交的事务和正式采纳的版本，再注明独立复验的次数与用时是否披露。

[图 4 · 热更新延迟与连续优化会话](./assets/fig4_reload_matrix.png)

- 选一个单卡案例和一个四卡案例，分别标出计时起点与终点。“完成一次更新的总耗时”和“请求暂停的时长”各是多少？基线使用了怎样的磁盘缓存条件？

**我的笔记**

### 4.2 推理吞吐与延迟如何变化？

原文入口：[图 5，p. 20](./RSInfer.pdf#page=20) · [图 6、表 5，p. 21](./RSInfer.pdf#page=21) · [图 7、表 6，p. 23](./RSInfer.pdf#page=23) · [图 8，p. 24](./RSInfer.pdf#page=24) · [表 7，p. 25](./RSInfer.pdf#page=25)。

[图 5 · Qwen 单卡评测](./assets/fig5_qwen38_sm100.png) · [图 6 · DeepSeek 四卡 Prefill 与 Decode](./assets/fig6_ds1017_sweeps.png)

- 图 5 中，前缀复用、投机解码各对应哪组对照？图 6 中 Prefill 和 Decode 各自扫描哪个变量，纵轴的吞吐是按卡还是按系统计？

[图 7 · AgentX 多轮请求的吞吐与延迟](./assets/fig7_agentx_pareto.png) · [图 8 · AgentX 验证集的延迟分位数](./assets/fig8_agentx_latency.png)

- 在同一并发度下对照首个 token 延迟（TTFT）、后续每个 token 的耗时（TPOT）与输出吞吐。131K 验证集和 256K 盲测集分别支持怎样的判断？哪些尾延迟数据只在验证集上给出？

| 实验 | 模型、硬件与负载 | 对照版本与配置 | 指标及单位 | 结果与出处 |
| --- | --- | --- | --- | --- |
| 热更新与重启 | | | | |
| 单卡 Qwen 推理 | | | | |
| 四卡 DeepSeek 推理 | | | | |
| AgentX 多轮回放 | | | | |

**我的笔记**

### 4.3 一次优化如何成为下一轮的起点？

原文入口：[图 9，p. 26](./RSInfer.pdf#page=26)。回查系统局限见 [§7，p. 26](./RSInfer.pdf#page=26)，相关工作与结论见 [§8，p. 28](./RSInfer.pdf#page=28)，单元目录、变更等级与补充实验见[附录 A–C，pp. 33–35](./RSInfer.pdf#page=33)。

[图 9 · DeepSeek 自主优化轨迹](./assets/fig9_dsv4_evolution.png)

- 从曲线上挑一次性能变化，记下前后版本、改动单元、对应负载和验证方式。怎样区分一次局部算子提速与端到端请求的收益？
- 对照作者列出的优化分支，哪些测试针对 Prefill，哪些针对 Decode 或 AgentX？复查一项结果时，应当取哪个提交和哪套脚本？[Prefill 分支评测说明](https://github.com/open-agent-infra/RSInfer/blob/87567b2e2960b3017bbcb5f5cbed9b9778a318ee/tests/gpu/ds1017_bench/README_zh.md) · [Decode 分支评测说明](https://github.com/open-agent-infra/RSInfer/blob/9f321de350336549fb594ee127937c3cc443c796/tests/gpu/ds1017_bench/README_zh.md)

**我的笔记**

## 5. 我的复述

- **一句话概括 RSInfer 解决的问题**
- **用一个具体改动解释热更新协议**
- **最有说服力的一组实验及其对照条件**
- **结论适用的模型、硬件与负载范围**

## 6. 疑问与待查资料

| 问题 | 项目说明出处 / 正式报告页码 | 当前理解 | 待查资料或实验 |
| --- | --- | --- | --- |
| | | | |
