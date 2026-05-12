# AI Agent 能力建设路线图：从一份面经反推工程知识体系

> 生成时间：2026-05-11  
> 目标：不是为某个学生包装项目答案，而是从 Agent 开发面经中抽象出行业正在关注的能力模块、技术关键词、资料来源与学习路径。

---

## 0. 核心判断

这份面经本质上不是在考“会不会调用大模型 API”，而是在考 **AI Agent 工程化能力**。

它反映出企业现在更关心：

1. 你能否把大模型接入真实业务系统；
2. 你能否让模型稳定调用工具，而不是随意生成答案；
3. 你是否理解 RAG、记忆、向量库、MCP、LangGraph、Agent Harness 等工程组件；
4. 你能否评测、追踪、调试和持续改进 Agent 系统；
5. 你是否具备后端工程、系统设计、并发性能和生产治理意识。

一句话：

> AI Agent 能力不是“会用某个框架”，而是能把 LLM 放进一个可控、可测、可追踪、可恢复、可扩展的工程系统里。

---

## 1. 从面经反推的六层能力模型

```text
基础层：LLM 基础、采样参数、Transformer、模型选型
  ↓
应用层：RAG、Embedding、向量数据库、记忆系统、Tool Calling
  ↓
编排层：ReAct、Plan&Execute、Reflection、LangGraph、多 Agent
  ↓
工程层：MCP、API 封装、参数抽取、状态管理、权限与沙箱
  ↓
评测层：Harness、Trace、Eval、Benchmark、A/B Test、回放分析
  ↓
生产层：可观测性、成本、延迟、安全、并发、缓存、部署
```

---

## 2. 第一层：LLM 基础能力

### 2.1 面经对应问题

- 项目线上链路主要使用哪家厂商大模型？
- 了解 temperature、top_p 吗？分别作用是什么？
- temperature 设置为 0，输入固定输出是否一定完全相同？为什么？
- 简单讲下 Transformer 底层原理。

### 2.2 需要掌握什么

| 能力点 | 具体内容 |
|---|---|
| LLM API | Chat Completion、Streaming、Tool Calling、Structured Output |
| 采样参数 | temperature、top_p、top_k、seed、max_tokens |
| 输出稳定性 | 低温不等于完全确定，模型版本、GPU 浮点、服务副本都会影响输出 |
| Transformer | token、embedding、position encoding、self-attention、FFN、next token prediction |
| 模型选型 | 中文能力、工具调用稳定性、上下文长度、延迟、成本、私有化能力 |

### 2.3 学习重点

不用深入到训练大模型，但要理解：

- 模型为什么会随机；
- 模型为什么会幻觉；
- 为什么结构化输出比纯自然语言输出稳定；
- 为什么 Agent 场景更看重工具调用能力，而不是只看聊天能力。

---

## 3. 第二层：RAG 与知识库能力

### 3.1 面经对应问题

- 项目用到 RAG 增强，文档切分怎么做？
- 固定长度切片截断语句有问题吗？
- 语义切片优缺点？
- 向量数据库是干嘛用的？

### 3.2 RAG 的核心链路

```text
文档采集
→ 文档解析
→ 文档切分
→ Embedding
→ 向量入库
→ 用户查询改写
→ 向量检索 / 混合检索
→ Rerank
→ 上下文压缩
→ LLM 生成答案
→ 引用来源 / 结果评测
```

### 3.3 关键模块

| 模块 | 要掌握的内容 |
|---|---|
| 文档解析 | PDF、HTML、Markdown、表格、代码文档 |
| Chunking | 固定长度切片、递归切片、标题结构切片、语义切片 |
| Embedding | 文本转向量，语义相似度计算 |
| 向量库 | Milvus、FAISS、Chroma、Qdrant、pgvector |
| 检索策略 | top_k、metadata filter、BM25 + vector hybrid search |
| Rerank | bge-reranker、cross-encoder、LLM rerank |
| Query Rewrite | 多查询扩展、HyDE、问题拆解 |
| Grounding | 引用来源，降低幻觉 |

### 3.4 固定切片与语义切片

| 切片方式 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| 固定长度切片 | 简单、快、易控制 token | 容易截断句子，破坏语义 | demo、简单文本、低成本场景 |
| 递归切片 | 兼顾结构和长度，工程稳定 | 需要调参数 | 通用生产场景 |
| 标题/结构切片 | 保留文档层级 | 依赖文档格式质量 | 规章、报告、技术文档 |
| 语义切片 | 语义完整性更好 | 成本更高，参数敏感，长度不稳定 | 长文档、复杂知识库 |

### 3.5 关键判断

> RAG 的质量主要卡在文档切分、召回、排序、上下文压缩和评测，而不是“是否用了向量库”。

---

## 4. 第三层：Memory 记忆系统

### 4.1 面经对应问题

- 请介绍长期记忆 + 短期记忆是怎么实现的？为什么需要记忆？
- 记忆数据具体存什么？原始语料还是标签片段？
- 存入向量库前怎么处理？查询时怎么提取记忆？
- 既然是存用户偏好标签，为什么不用 MySQL，引入向量检索的意义是什么？

### 4.2 记忆类型

| 记忆类型 | 作用 | 示例 |
|---|---|---|
| 短期记忆 | 当前会话上下文 | 用户上一轮说“二教的就行” |
| 工作记忆 | 当前任务状态 | 已检索资料、待完成步骤、失败原因 |
| 长期记忆 | 跨会话稳定信息 | 用户常用校区、常查主题、表达偏好 |
| 情景记忆 | 某次任务摘要 | 上次调研了哪些资料，结论是什么 |
| 程序性记忆 | 做事流程 | 写调研报告的固定步骤、检查清单 |

### 4.3 记忆数据存什么

不建议把所有原始对话直接塞进向量库。更合理的是：

1. **原始事件摘要**

```text
用户上次选择了主校区二教 301，原因是离宿舍近。
```

2. **结构化偏好标签**

```json
{
  "preferredCampus": "main",
  "preferredBuilding": "B2",
  "preferredTime": "afternoon",
  "reason": "near dormitory"
}
```

3. **可检索文本片段**

```text
用户偏好主校区二教，常在下午查找空教室，倾向选择离宿舍近的教室。
```

### 4.4 MySQL 与向量库的分工

| 存储 | 适合内容 | 优势 |
|---|---|---|
| MySQL | 结构化、确定性偏好 | 准确、可更新、可约束 |
| 向量库 | 模糊、语义化、上下文相关记忆 | 能按语义召回，适合自然语言表达 |

关键判断：

> MySQL 存强结构化偏好，向量库存弱结构化语义记忆。两者不是替代关系，而是互补关系。

---

## 5. 第四层：工具调用与 MCP

### 5.1 面经对应问题

- 模型和后端服务 / 工具之间的调用是怎么做的？
- 带参数复杂查询，模型如何提取参数并调用接口？
- 接口字段是英文，模型不知道字段含义，自然语言 → 接口英文参数的映射关系怎么实现？
- 是 MCP 封装的吗？MCP 是自己开发的吗？

### 5.2 工具调用标准链路

```text
用户自然语言
→ 主 Agent 判断意图
→ LLM 根据工具 Schema 生成 tool_call
→ 后端校验 JSON 参数
→ 调用业务 API / 数据库 / MCP 工具
→ 返回 observation
→ LLM 整理自然语言答案
→ 返回用户
```

### 5.3 关键技术点

| 模块 | 要掌握什么 |
|---|---|
| Function Calling | 模型输出结构化 JSON，后端负责执行 |
| Tool Schema | name、description、parameters、required、enum |
| 参数抽取 | 日期、地点、实体、时间段、约束条件 |
| 参数标准化 | 中文表达 → 后端字段，如“下午” → `startPeriod=5,endPeriod=8` |
| 后端校验 | 不信任模型，所有参数必须 validate |
| MCP | 标准化连接工具、资源、数据源 |
| 权限控制 | 哪些工具能调用，哪些操作需人工确认 |
| 工具结果解释 | observation → final answer |

### 5.4 MCP 的意义

MCP，即 Model Context Protocol，是连接 AI 应用与外部工具 / 数据源的开放协议。

可以理解成：

> MCP 是 Agent 连接外部世界的标准插头。

| 角色 | 作用 |
|---|---|
| Host | AI 应用，如 Claude Desktop、IDE、Agent 平台 |
| Client | Host 内部连接 MCP Server 的客户端 |
| Server | 暴露工具、资源、数据源的服务 |

MCP 解决的问题：

- 每个模型或客户端都单独适配工具，重复开发；
- API 封装不可复用；
- 工具描述、参数 Schema、调用协议不统一；
- 权限、安全、审计难治理。

### 5.5 关键判断

> Agent 的“行动能力”不是模型自己变强了，而是通过工具层把外部系统接进来。MCP 的意义是把这种接入标准化、生态化。

---

## 6. 第五层：Agent 执行模式与编排

### 6.1 面经对应问题

- 你的 Agent 使用的是什么执行模式？ReAct / Plan&Execute / Reflection？
- 主 Agent + 多子 Agent 架构，是通过意图识别分流吗？
- LangGraph 核心模块、组件是什么？
- LangGraph 图结构支持循环吗？
- Agent 循环执行有没有最大次数？如何防止死循环？

### 6.2 常见 Agent 模式

| 模式 | 核心思想 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|---|
| CoT | 让模型分步推理 | 提升复杂推理 | 不直接执行动作 | 数学、逻辑、分析 |
| ReAct | Reason → Act → Observe | 适合工具调用，能根据反馈修正 | 成本高，可能循环 | 搜索、API 查询、动态任务 |
| Plan&Execute | 先规划，再执行 | 全局清晰，可控 | 计划错需重规划 | 多步骤任务 |
| Reflection | 执行后反思修正 | 降低错误和遗漏 | 增加成本 | 内容生成、结果校验 |
| Workflow | 固定流程 | 稳定、可控、易测试 | 灵活性差 | 强规则业务流程 |
| Orchestrator-Workers | 主 Agent 分配任务给子 Agent | 适合复杂任务拆解 | 架构复杂 | 多 Agent 协作 |

### 6.3 LangGraph 需要掌握的核心概念

| 概念 | 作用 |
|---|---|
| State | 全局共享状态，保存 messages、参数、工具结果、执行进度 |
| Node | 执行节点，可以是 LLM、Tool、Router、Validator |
| Edge | 节点之间的流程连接 |
| Conditional Edge | 根据 state 动态决定下一步 |
| Reducer | 多节点状态合并方式 |
| START / END | 图的入口和结束 |
| Checkpointer | 状态持久化，支持恢复和长期运行 |
| Interrupt | 人工介入 |
| Recursion Limit | 限制循环步数，防止死循环 |

### 6.4 防止 Agent 死循环

常见机制：

1. 设置最大步数 `max_steps`；
2. 设置总超时时间 `timeout`；
3. 检测重复工具调用；
4. 工具失败次数超过阈值后降级；
5. 缺参数时必须追问，不能盲调工具；
6. 使用状态机 / 图结构限制可走路径；
7. 高风险操作加入 human-in-the-loop。

### 6.5 关键判断

> 企业级 Agent 趋势不是让模型完全自由发挥，而是“模型负责关键判断，工程系统负责控制流、状态、工具、安全和评测”。

---

## 7. 第六层：Agent 评测与可观测性

### 7.1 面经对应问题

- 如何科学评测 Agent 系统效果？
- 新版本对比旧版本如何证明更好？
- 了解 Harness 架构吗？是做什么的？
- 如何降低 Agent 和模型幻觉？
- 不动基础模型、不微调，模型不按格式输出、乱加戏幻觉，有什么优化方案？

### 7.2 Agent 评测指标

| 指标 | 说明 |
|---|---|
| 任务完成率 | 用户目标是否达成 |
| 意图识别准确率 | 是否分流到正确任务 |
| 参数抽取准确率 | 日期、地点、实体、约束是否正确 |
| 工具选择准确率 | 是否调用了正确工具 |
| 工具调用成功率 | 参数是否合法，接口是否成功 |
| RAG 命中率 | 是否检索到正确文档 |
| 答案准确率 | 最终回答是否正确 |
| 幻觉率 | 是否编造事实 |
| 平均调用步数 | 是否过度调用工具 |
| 平均延迟 | 响应时间 |
| Token 成本 | 单次任务成本 |
| 用户满意度 | 用户反馈或人工标注 |

### 7.3 Harness 是什么

Agent Harness 可以理解为：

> 用于标准化运行、记录、评测 Agent 的测试框架。

它负责：

1. 加载测试任务；
2. 启动 Agent；
3. 提供工具环境；
4. 记录每一步 trace；
5. 统计 token、成本、延迟；
6. 判断任务是否成功；
7. 输出评测报告；
8. 支持不同版本 Agent 对比。

### 7.4 Trace 为什么重要

没有 trace，你只能看到最终答案。  
有 trace，你能看到：

- 模型为什么选了这个工具；
- 参数是怎么抽出来的；
- RAG 检索了哪些 chunk；
- 哪一步开始偏离任务；
- 成本和延迟消耗在哪里；
- 新版本为什么比旧版本好或差。

关键判断：

> 没有 trace 和 eval 的 Agent，只是 demo；有 trace、指标、回放、版本对比，才是工程系统。

---

## 8. 生产工程能力：Java / 后端 / 性能部分如何看

### 8.1 面经对应问题

- Java 项目是从零开发还是基于开源学习改造？
- 压测 QPS 从 300 提升到 1800+，核心优化点是什么？
- 多级缓存和数据库的数据一致性怎么解决？
- Java17 有哪些新特性？
- ConcurrentHashMap 底层原理？JDK1.7 和 1.8 区别？

### 8.2 为什么 Agent 面试会问 Java 后端

因为真实 Agent 系统不是只有模型，还包括：

- API 服务；
- 数据库；
- Redis 缓存；
- 队列；
- 任务调度；
- 权限系统；
- 工具服务；
- 日志与监控；
- 压测与部署。

Agent 工程岗位往往是：

```text
后端工程能力
+ LLM 应用能力
+ RAG 能力
+ 工作流编排能力
+ 评测和可观测性能力
```

### 8.3 QPS 优化对应的能力

| 优化方向 | 具体内容 |
|---|---|
| SQL 优化 | 索引、慢查询、避免 N+1、减少字段 |
| 缓存优化 | Redis、本地缓存、多级缓存、TTL |
| 一致性 | Cache Aside、删除缓存、延迟双删、Binlog 补偿 |
| 异步化 | 非核心链路异步处理，削峰填谷 |
| 池化 | 数据库连接池、HTTP 连接池、线程池 |
| JVM | GC、堆内存、线程配置 |
| 压测 | JMeter、wrk、QPS、RT、错误率、资源监控 |

---

## 9. 推荐重点资料

### 9.1 官方与高价值英文资料

| 资料 | 链接 | 重点 |
|---|---|---|
| Anthropic: Building Effective Agents | https://www.anthropic.com/engineering/building-effective-agents | Workflow vs Agent、常见 Agent 模式、工具设计 |
| 12-Factor Agents | https://github.com/humanlayer/12-factor-agents | Prompt ownership、context engineering、control flow |
| LangGraph Overview | https://docs.langchain.com/oss/python/langgraph/overview | 有状态 Agent、持久执行、human-in-the-loop |
| LangGraph Graph API | https://docs.langchain.com/oss/python/langgraph/graph-api | State、Node、Edge、Reducer、Checkpointer |
| MCP Introduction | https://modelcontextprotocol.io/introduction | MCP 的 host/client/server 与工具生态 |
| ReAct Paper | https://arxiv.org/abs/2210.03629 | Reasoning + Acting + Observing |
| OpenAI Agents SDK | https://github.com/openai/openai-agents-python/blob/main/docs/index.md | Agents、handoffs、guardrails、sessions、tracing |
| Microsoft Magentic-One | https://aka.ms/magentic-one-blog | 多 Agent 编排与 Orchestrator 模式 |
| HAL Harness | https://github.com/Not-Diamond/hal-harness | Agent 评测、trace、成本统计 |

### 9.2 中文资料搜索关键词

#### Agent 工程化

```text
AI Agent 工程化 落地
Agent 从 Demo 到生产
Agent 架构 评测 可观测性
Agent 工程实践 LangGraph MCP
```

#### LangGraph

```text
LangGraph State Node Edge Checkpointer
LangGraph ReAct Agent
LangGraph human in the loop
LangGraph 多智能体
```

#### MCP

```text
MCP 工具调用
MCP Server 开发
MCP Function Calling
MCP Agent 工程实践
```

#### RAG

```text
RAG 文档切分 语义切片
RAG 混合检索 rerank
Agentic RAG
RAG 评测
RAG 幻觉治理
```

#### Agent 评测

```text
Agent evaluation harness
AI Agent 评测 trace
LangSmith Langfuse Phoenix
Agent benchmark GAIA SWE-bench tau-bench
```

---

## 10. 建议学习路线

### 第 1 阶段：单工具 Agent

目标：

```text
用户自然语言 → 模型抽参数 → 调后端工具 → 返回答案
```

练习项目：

- 天气查询 Agent；
- 日程查询 Agent；
- 文件搜索 Agent；
- 数据库查询 Agent。

重点练：

- tool schema；
- 参数抽取；
- 缺参数追问；
- 工具失败处理；
- JSON 输出校验。

---

### 第 2 阶段：RAG Agent

目标：

```text
基于私有文档回答问题，并引用来源。
```

练习项目：

- 公司制度问答；
- 项目文档问答；
- 论文阅读助手；
- 代码库问答。

重点练：

- 文档解析；
- chunking；
- embedding；
- vector db；
- hybrid search；
- rerank；
- citation；
- RAG eval。

---

### 第 3 阶段：有状态 Agent

目标：

```text
Agent 能处理多轮任务，能记住用户偏好，能恢复上下文。
```

练习项目：

- 个人研究助手；
- 日程规划助手；
- 面试复习助手；
- 代码任务助手。

重点练：

- short-term memory；
- long-term memory；
- memory extraction；
- memory retrieval；
- state design；
- SQL + vector 混合记忆。

---

### 第 4 阶段：LangGraph / Multi-Agent

目标：

```text
把 Agent 从“循环调用”升级成“可控状态机”。
```

练习项目：Research Agent

```text
用户输入主题
→ Planner 拆任务
→ Search Agent 搜资料
→ Reader Agent 读资料
→ Writer Agent 写报告
→ Critic Agent 检查
→ 最终输出
```

重点练：

- StateGraph；
- nodes；
- conditional edges；
- checkpoint；
- interrupt；
- recursion_limit；
- trace；
- eval set。

---

### 第 5 阶段：评测与生产治理

目标：

```text
证明新版本比旧版本更好，并能定位失败原因。
```

重点练：

- 构造评测集；
- 记录 trace；
- 对比 prompt / model / RAG 策略；
- 统计成本、延迟、成功率；
- 引入 guardrails；
- 加入 human-in-the-loop。

---

## 11. 能力优先级

### P0：必须掌握

1. Function Calling / Tool Calling；
2. JSON Schema / 结构化输出；
3. RAG 基础链路；
4. 向量数据库和 embedding；
5. ReAct / Plan&Execute / Reflection；
6. LangGraph 基础；
7. Agent trace 和 eval。

### P1：强烈建议

1. MCP；
2. Memory 系统；
3. Agentic RAG；
4. LangSmith / Langfuse / Phoenix；
5. 多 Agent 编排；
6. Guardrails；
7. Human-in-the-loop。

### P2：进阶

1. Agent Benchmark；
2. SWE-bench / GAIA / tau-bench；
3. 沙箱执行；
4. 成本优化；
5. 多模型路由；
6. 私有化部署；
7. 模型微调 / DPO / RLHF。

---

## 12. 这份面经体现出的行业趋势

### 12.1 企业不缺“会调 API”的人

更看重：

- 会不会把 LLM 接进真实系统；
- 会不会做工具封装；
- 会不会处理异常；
- 会不会评测新旧版本；
- 会不会降低幻觉和成本。

### 12.2 Agent 岗位越来越像“后端 + AI 工程”

不是纯算法，也不是纯 prompt，而是：

```text
系统设计
+ 后端工程
+ RAG
+ 工具调用
+ 工作流编排
+ 评测平台
+ 可观测性
```

### 12.3 Context Engineering 正在变重要

过去大家讲 Prompt Engineering。

现在更准确的是：

> Context Engineering：给模型什么上下文、怎么压缩、怎么组织、怎么检索、怎么持久化、怎么避免污染。

### 12.4 Workflow 和 Agent 会长期共存

不是所有东西都应该做成 Agent。

生产系统一般是：

```text
确定性流程用 Workflow
不确定决策点用 LLM
复杂开放任务才用 Agent
高风险步骤加 Human-in-the-loop
```

---

## 13. 最终总结

从这份面经里真正应该提炼出的不是“某个学生项目怎么回答”，而是 AI Agent 开发的工程能力框架。

你应该围绕 8 个问题构建能力：

1. **任务怎么理解？**  
   intent、slot filling、planning

2. **工具怎么调用？**  
   function calling、MCP、schema、参数校验

3. **知识怎么补充？**  
   RAG、embedding、rerank、citation

4. **记忆怎么管理？**  
   short-term、long-term、SQL + vector

5. **流程怎么控制？**  
   ReAct、Plan&Execute、LangGraph、workflow

6. **错误怎么恢复？**  
   retry、fallback、reflection、human-in-the-loop

7. **效果怎么证明？**  
   benchmark、harness、trace、eval、A/B

8. **生产怎么治理？**  
   security、cost、latency、observability、permission

最终目标：

> 把大模型从“会回答问题的黑盒”，变成一个能接工具、能查知识、能记状态、能被评测、能被追踪、能安全执行任务的工程系统。
