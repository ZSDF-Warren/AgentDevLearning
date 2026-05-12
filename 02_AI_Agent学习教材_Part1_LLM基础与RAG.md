# AI Agent 学习教材 Part 1：LLM 基础与 RAG 知识库

> 版本：v0.1 教材式初版  
> 生成时间：2026-05-11  
> 目标读者：希望系统构建 AI Agent 工程能力的人，而不是只想收集名词或链接的人。  
> 使用方式：先通读正文建立理解，再看每章末尾的延伸阅读，最后用练习题检验掌握情况。

---

## 前言：为什么 Agent 学习要先从 LLM 与 RAG 开始？

AI Agent 看起来像一个“会自己做事的智能体”，但工程上它不是凭空出现的。一个 Agent 通常由几类能力拼起来：

```text
理解用户目标
→ 调用大模型做判断
→ 查资料或读记忆
→ 选择工具
→ 生成结构化参数
→ 调用后端服务
→ 根据结果继续决策
→ 输出最终答案
```

在这条链路里，第一块地基是 **LLM 基础**，第二块地基是 **RAG 与知识库**。

- 如果不懂 LLM 生成机制，就很难解释模型为什么不稳定、为什么会幻觉、为什么同一个问题会有不同答案。
- 如果不懂 RAG，就很难让模型基于私有文档、实时资料和权威来源回答问题。
- 如果不懂结构化输出，就很难让模型稳定调用工具。
- 如果不懂检索和评测，就很难证明系统变好了。

所以这份教材先只讲两层：

1. **LLM 基础**：模型如何生成、参数如何控制、结构化输出为什么重要、Transformer 需要理解到什么程度。
2. **RAG 与知识库**：为什么需要 RAG、文档如何变成知识库、chunking / embedding / vector database / rerank / evaluation 如何串起来。

你不需要一次读完所有外部资料。本文的目标是让你在文档内先理解 80%，再用外部文章做深入。

---

# 第一部分：LLM 基础

---

## 1. LLM 是如何生成答案的？

### 1.1 这个问题为什么重要？

很多人第一次接触大模型，会把它理解成“一个很大的知识库”。这容易带来误解：

- 以为模型回答就是查到了事实；
- 以为模型应该每次输出完全一样；
- 以为模型会天然知道自己不知道；
- 以为只要 prompt 写得好，模型就不会乱说。

更准确的理解是：

> LLM 本质上是在给定上下文后，预测下一个 token 的概率分布，然后按某种解码策略一个 token 一个 token 地生成文本。

这句话是理解后续所有内容的入口。

---

### 1.2 什么是 next token prediction？

假设输入是：

```text
今天晚上我们去
```

模型内部可能会得到一个概率分布：

```text
吃饭：42%
看电影：24%
散步：15%
打球：8%
图书馆：5%
其他：6%
```

模型不会一次性“想好完整句子”，而是先决定下一个 token。比如它选择了“吃饭”。接着上下文变成：

```text
今天晚上我们去吃饭
```

然后模型继续预测下一个 token：

```text
吧：35%
，：25%
然后：14%
怎么样：10%
其他：16%
```

如此反复，直到达到停止条件。

这就是“next token prediction”。

---

### 1.3 为什么模型不是数据库？

数据库查询是确定性的：

```sql
select name from user where id = 1;
```

只要数据没变，结果就不会变。

LLM 生成是概率性的：

```text
给定上下文 → 计算下一个 token 的概率分布 → 根据解码策略选择 token
```

因此模型可能出现：

- 同一问题多次回答措辞不同；
- 低概率 token 被采样到；
- 看似自信但事实错误；
- 对不存在的信息进行补全。

这不是“模型故意乱说”，而是生成机制决定的。

---

### 1.4 工程意义

理解 LLM 是概率生成器后，就能解释很多 Agent 工程问题：

| 现象 | 根本原因 | 工程应对 |
|---|---|---|
| 输出不稳定 | 采样策略和服务端非确定性 | 降低 temperature、固定 schema、做校验 |
| 模型编造事实 | 语言概率不等于事实验证 | RAG、工具调用、引用来源 |
| 模型不按格式输出 | 自然语言生成没有强约束 | Structured Outputs、JSON Schema |
| 多轮对话变乱 | 上下文过长且混入噪声 | Context Engineering、状态压缩 |
| 工具参数错误 | 模型生成参数不是执行结果 | 后端 validate、enum、重试与追问 |

---

### 1.5 常见误区

**误区 1：LLM 回答就是从知识库里查出来的。**  
更准确：LLM 根据训练中学到的统计规律生成答案，不等于实时查库。

**误区 2：模型说得流畅就说明是真的。**  
更准确：流畅性来自语言建模能力，真实性需要外部知识、工具或验证。

**误区 3：模型很强，所以不需要后端校验。**  
更准确：模型输出必须被当作“不可信输入”，尤其是工具参数、金额、权限、SQL、文件操作。

---

## 2. Token 与上下文窗口

### 2.1 Token 是什么？

一句话：

> Token 是模型处理文本的基本单位，可以是一个词、一个字、一个词片段、一个符号，具体取决于 tokenizer。

例如一句话：

```text
AI Agent 很有用。
```

在模型内部不会直接以“中文句子”的形式处理，而会被切成若干 token，再转成数字 ID。

你可以粗略理解为：

- 英文单词可能被拆成一个或多个 token；
- 中文字符通常接近一个 token，但不同 tokenizer 会不同；
- 标点、空格、代码符号也可能占 token；
- 输入和输出都会消耗 token。

---

### 2.2 上下文窗口是什么？

一句话：

> 上下文窗口是模型一次调用中能看到的最大 token 数量，包括系统提示词、历史对话、用户问题、工具结果、RAG 文档和模型输出。

如果一个模型支持 128k 上下文，不代表你应该每次都塞满 128k。上下文越长，通常会带来：

1. 成本更高；
2. 延迟更高；
3. 噪声更多；
4. 重要信息可能被淹没；
5. 模型更难稳定遵守指令。

---

### 2.3 Agent 为什么容易撑爆上下文？

普通聊天可能只有：

```text
system prompt + user message + assistant reply
```

Agent 多了很多中间信息：

```text
system prompt
+ 历史对话
+ 用户当前任务
+ 规划步骤
+ 工具列表
+ 工具调用参数
+ 工具返回结果
+ RAG 检索片段
+ 记忆片段
+ 错误信息
+ 反思结果
```

如果每轮都把所有内容原样塞回模型，问题会很快出现。

---

### 2.4 Context Engineering 是什么？

一句话：

> Context Engineering 是主动设计模型每次应该看到什么、不应该看到什么、以什么结构看到。

它包括：

- 历史对话摘要；
- 工具结果压缩；
- RAG 片段筛选；
- 记忆召回；
- 错误信息简化；
- 系统指令分层；
- 无关上下文清理。

在 Agent 中，很多问题不是模型不够强，而是上下文组织得太乱。

---

### 2.5 工程例子

假设用户问：

```text
继续刚才的调研，把结论整理成表格。
```

模型需要知道“刚才的调研”是什么。但你不一定要把前面全部搜索结果都塞进去。更好的方式是：

```text
任务摘要：用户正在调研 AI Agent 工程能力建设。
已完成内容：LLM 基础、RAG、MCP、LangGraph、Agent Eval 等方向初步梳理。
当前请求：把结论整理成表格。
关键约束：中文输出，结论先行，面向学习路线设计。
```

这就是上下文压缩。

---

## 3. 采样参数：temperature、top-k、top-p

### 3.1 为什么需要采样参数？

模型每一步都会得到下一个 token 的概率分布。问题是：应该总选概率最高的 token，还是允许一些低概率 token 也有机会？

采样参数就是控制这个过程的旋钮。

---

### 3.2 Temperature

一句话：

> Temperature 控制模型是“保守”还是“发散”。

仍然用这个例子：

```text
今天晚上我们去____
```

模型预测：

```text
吃饭：45%
看电影：25%
散步：15%
打球：8%
海边写诗：2%
其他：5%
```

低 temperature 会让高概率选项更突出：

```text
吃饭：更容易被选中
海边写诗：几乎不会出现
```

高 temperature 会让概率分布更平坦：

```text
看电影、散步、打球，甚至“海边写诗”都有更多机会出现
```

工程建议：

| 场景 | 推荐 temperature | 原因 |
|---|---:|---|
| JSON 抽取 | 0 - 0.2 | 要稳定、可解析 |
| 工具调用参数 | 0 - 0.2 | 参数不能乱飘 |
| 事实问答 | 0.1 - 0.4 | 减少编造 |
| 总结报告 | 0.3 - 0.7 | 稳定且自然 |
| 创意文案 | 0.8+ | 需要多样性 |

---

### 3.3 temperature=0 是否完全确定？

不一定。

更准确地说：

> temperature=0 通常表示尽量走贪心或近似确定性解码，但不保证整个线上推理系统完全确定。

可能导致差异的原因：

1. 模型服务部署了多个副本；
2. 模型版本灰度更新；
3. GPU 浮点计算存在非确定性；
4. 服务端可能仍有其他采样参数；
5. 上下文中包含时间、工具结果等动态信息；
6. 并发批处理可能影响底层计算。

工程结论：

> 如果你需要稳定结构化结果，不要只依赖 temperature=0，还要使用 JSON Schema、字段校验、重试和后端验证。

---

### 3.4 Top-k

一句话：

> top-k 表示只从概率最高的 k 个候选 token 中选择。

例如：

```text
A：40%
B：25%
C：15%
D：10%
E：5%
其他：5%
```

如果 top_k=3，模型只会从 A、B、C 中采样，D、E 和其他 token 被排除。

优点：

- 简单；
- 能过滤掉很低概率的奇怪 token；
- 可以减少胡言乱语。

缺点：

- k 是固定的；
- 有些场景概率分布很尖锐，k 太大仍会引入噪声；
- 有些场景概率分布很平坦，k 太小会限制表达。

---

### 3.5 Top-p

一句话：

> top-p 从累计概率达到 p 的最小候选集合中采样，候选数量是动态的。

例如：

```text
A：40%
B：25%
C：15%
D：10%
E：5%
其他：5%
```

如果 top_p=0.8：

```text
A + B + C = 80%
```

候选集合就是 A、B、C。

如果另一个场景分布是：

```text
A：90%
B：4%
C：3%
D：2%
E：1%
```

top_p=0.8 可能只保留 A。

所以 top-p 比 top-k 更动态。

---

### 3.6 参数选择的核心原则

1. **结构化任务要低随机性**：抽取、分类、工具参数生成都应该低 temperature。
2. **创意任务允许高随机性**：文案、创意、头脑风暴可以提高 temperature。
3. **不要同时乱调多个参数**：否则不知道效果变化来自哪里。
4. **评测比感觉重要**：用固定测试集比较不同参数组合。

---

## 4. 解码策略：Greedy、Beam Search、Sampling

### 4.1 Greedy Search

一句话：

> Greedy Search 每一步都选概率最高的 token。

优点：

- 快；
- 稳定；
- 适合短输出。

缺点：

- 容易重复；
- 可能错过整体更好的句子；
- 输出可能保守、单调。

类比：

> 每一步都走当前看起来最近的路，但不一定得到全局最优路线。

---

### 4.2 Beam Search

一句话：

> Beam Search 同时保留多个候选序列，最后选择整体概率较高的序列。

它不像 greedy 只保留一条路，而是保留多条可能路径。

适合：

- 翻译；
- 摘要；
- 语音识别；
- 图像描述。

不太适合：

- 开放式聊天；
- 创意写作；
- 需要多样性的回答。

原因是 beam search 往往会偏向安全、高概率、模板化输出。

---

### 4.3 Sampling

一句话：

> Sampling 按概率抽样，而不是总选最高概率 token。

它能生成更多样的文本，但也更可能跑偏。

所以开放式生成常搭配：

```text
temperature + top-k / top-p
```

---

### 4.4 Agent 工程怎么理解解码策略？

在 Agent 中，你不一定直接配置 greedy 或 beam，但你要理解：

- 工具调用参数生成，本质上需要低随机性；
- 创意写作需要适度随机性；
- 结构化输出需要 schema 约束，而不只是调低 temperature；
- 评测时要固定参数，减少变量。

---

## 5. 结构化输出：为什么它是 Agent 工程基础？

### 5.1 自然语言输出的问题

如果你让模型回答：

```text
请判断用户意图，并提取日期、地点、人数。
```

模型可能输出：

```text
用户想要查询空教室，日期应该是下周三，地点是二教，人数大概是 40 人。
```

这对人类可读，但对程序不友好。后端还要再解析一遍。

更糟的是，模型可能每次格式都不同：

```text
意图：查空教室
时间：下周三下午
地点：二教
容量：40人
```

或者：

```text
{
  "目的": "找教室",
  "时间": "下周三下午",
  "楼": "二教",
  "people": 40
}
```

字段名、语言、结构都可能变化。

---

### 5.2 Structured Outputs 解决什么？

一句话：

> Structured Outputs 用 JSON Schema 约束模型输出，让结果可解析、可校验、可执行。

期望输出：

```json
{
  "intent": "query_empty_classroom",
  "date_expression": "下周三",
  "time_expression": "下午",
  "building": "二教",
  "capacity": 40
}
```

后端可以直接做：

```text
validate schema
→ normalize date
→ map building
→ call API
```

---

### 5.3 JSON Mode 与 Structured Outputs 的区别

| 能力 | JSON Mode | Structured Outputs |
|---|---|---|
| 保证是合法 JSON | 是 | 是 |
| 保证字段符合 schema | 不一定 | 是 |
| 限制枚举值 | 不一定 | 是 |
| 禁止额外字段 | 不一定 | 可通过 schema 限制 |
| 适合工具调用 | 一般 | 更适合 |

JSON Mode 只能保证“像 JSON”，Structured Outputs 更强调“符合你定义的数据结构”。

---

### 5.4 Agent tool calling 中为什么重要？

Agent 调用工具时，模型输出不是最终答案，而是一个动作：

```json
{
  "tool": "query_empty_classroom",
  "arguments": {
    "date": "2026-05-13",
    "building_code": "B2",
    "start_period": 5,
    "end_period": 8,
    "capacity": 40
  }
}
```

这一步如果错了，后续工具调用就会错。

因此工程上要做到：

1. 工具 schema 写清楚；
2. 字段有 description；
3. 能用 enum 就用 enum；
4. required 字段明确；
5. 后端二次校验；
6. 缺参数时追问，而不是乱猜。

---

### 5.5 常见误区

**误区 1：prompt 里写“请严格输出 JSON”就够了。**  
不够。模型仍可能输出解释文字、漏字段或加字段。

**误区 2：结构化输出只适合抽取任务。**  
不对。Agent 的路由、工具调用、评测、规划步骤都可以结构化。

**误区 3：有 schema 就不用后端校验。**  
不对。模型输出仍然是外部输入，必须校验业务合法性。

---

## 6. Transformer / Attention 的最小必要理解

### 6.1 为什么要学 Transformer？

做 Agent 工程不需要你手写 Transformer，但你需要理解一些直觉：

- 为什么模型能处理上下文；
- 为什么上下文越长越贵；
- 为什么模型可以关注句子中不同位置的信息；
- 为什么模型不是规则系统，而是向量计算系统。

---

### 6.2 Embedding

一句话：

> Embedding 是把 token 转成向量，让模型可以在数学空间里处理语言。

例如：

```text
猫、狗、动物
```

这些词在向量空间里可能更接近，而“桌子”“火箭”距离更远。

Embedding 不是简单字典，而是一种语义表示。

---

### 6.3 Self-Attention

一句话：

> Self-Attention 让每个 token 根据当前语境决定应该关注哪些其他 token。

例子：

```text
小明把书放进书包，因为它很重。
```

“它”指什么？可能是“书”，不是“书包”。模型需要根据上下文判断。

Self-Attention 就是让“它”这个 token 去关注前面的相关 token。

---

### 6.4 Q / K / V 直觉

可以用“检索资料”类比：

- Query：我现在想找什么？
- Key：每段信息的索引标签是什么？
- Value：真正要拿走的信息内容是什么？

Attention 做的事：

```text
用 Query 和所有 Key 计算相关性
→ 得到注意力权重
→ 按权重加权 Value
→ 形成新的 token 表示
```

不需要一开始背公式，先理解这个信息流就够了。

---

### 6.5 Multi-Head Attention

一句话：

> 多头注意力让模型从多个角度同时理解上下文。

一个头可能关注语法关系，一个头可能关注指代关系，一个头可能关注时间关系。

类比：

> 读一篇文章时，一个人关注人物关系，另一个人关注时间线，另一个人关注因果关系，最后把理解合并。

---

### 6.6 工程上理解到哪里够用？

如果你的目标是 Agent 工程，不是模型训练，第一阶段理解到这些就够了：

1. 模型输入是 token；
2. token 被转成 embedding；
3. attention 让 token 之间交换信息；
4. 多层 Transformer 逐步形成上下文表示；
5. 最后输出下一个 token 的概率分布；
6. 生成过程受解码策略影响。

---

## 第一部分延伸阅读

1. **The Illustrated Transformer**  
   https://jalammar.github.io/illustrated-transformer/  
   用途：用图理解 Transformer、Self-Attention、Q/K/V。  
   重点看：Self-Attention、Multi-Head Attention、Positional Encoding。

2. **Hugging Face: How to generate text**  
   https://huggingface.co/blog/how-to-generate  
   用途：理解 greedy、beam search、sampling、temperature、top-k、top-p。  
   重点看：不同解码策略的适用场景。

3. **Prompting Guide: LLM Settings**  
   https://www.promptingguide.ai/introduction/settings  
   用途：快速查阅 temperature、top_p、max length、stop sequence 等参数。

4. **OpenAI Prompt Engineering Best Practices**  
   https://help.openai.com/en/articles/6654000-prompt-engineering  
   用途：理解 prompt 基本工程方法。

5. **OpenAI Structured Outputs**  
   https://developers.openai.com/api/docs/guides/structured-outputs  
   用途：理解结构化输出为什么是生产级 AI 应用关键能力。

---

# 第二部分：RAG 与知识库

---

## 7. 为什么需要 RAG？

### 7.1 LLM 的知识边界

LLM 很强，但它有明显边界：

1. 训练数据有截止时间；
2. 不知道你的企业内部资料；
3. 不知道实时变化的数据；
4. 回答时不天然给出引用来源；
5. 可能自信地编造事实。

例如你问：

```text
我们团队最新的代码发布流程是什么？
```

如果这个流程只存在公司内部文档里，模型无法凭训练知识知道。

---

### 7.2 RAG 的基本思想

RAG，全称 Retrieval-Augmented Generation，检索增强生成。

一句话：

> 先从外部知识库检索相关资料，再让模型基于这些资料回答。

流程：

```text
用户问题
→ 检索相关文档片段
→ 把片段作为上下文交给模型
→ 模型基于上下文回答
```

这像开卷考试：

- LLM 是考生；
- 知识库是参考资料；
- retriever 是帮考生翻书的人；
- prompt 是答题要求。

---

### 7.3 RAG 与微调的区别

| 方式 | 作用 | 适合场景 | 不适合场景 |
|---|---|---|---|
| RAG | 给模型提供外部知识 | 私有文档、实时信息、可引用问答 | 需要改变模型行为风格的任务 |
| 微调 | 改变模型行为和能力分布 | 特定格式、风格、领域任务模式 | 高频更新知识、需要引用来源 |

关键判断：

> 知识更新优先考虑 RAG；行为模式调整才考虑微调。

---

### 7.4 RAG 能不能消除幻觉？

不能完全消除，只能降低。

RAG 仍可能出错：

1. 没检索到正确资料；
2. 检索到了但排序靠后；
3. 上下文太多，模型忽略关键片段；
4. 文档本身错误；
5. 模型没有严格基于上下文回答；
6. 用户问题需要多跳推理，简单检索不够。

所以 RAG 必须配合评测、引用、rerank、prompt 约束和工具验证。

---

## 8. RAG 的完整工作流

### 8.1 Indexing 阶段

Indexing 是离线准备阶段。

```text
原始资料
→ 加载 / 解析
→ 清洗
→ 切分 chunk
→ 生成 embedding
→ 存入向量库
→ 保存 metadata
```

这个阶段决定知识库质量。

如果文档解析错了、chunk 切坏了、metadata 丢了，后面模型再强也很难答好。

---

### 8.2 Querying 阶段

Querying 是用户提问时发生的在线阶段。

```text
用户问题
→ query embedding
→ 检索相关 chunk
→ metadata filter
→ rerank
→ 组装上下文
→ LLM 生成回答
→ 输出引用来源
```

这个阶段决定响应质量、延迟和成本。

---

### 8.3 一个具体例子

知识库里有一份公司休假制度：

```text
员工年假原则上应在当年度内休完。
如因工作原因确有必要，经部门审批后，可延期至下一年度第一季度前使用。
```

用户问：

```text
年假可以跨年吗？
```

RAG 系统应该：

1. 把问题转成向量；
2. 检索到“年假规则”相关 chunk；
3. 把该 chunk 放入上下文；
4. 让模型回答：

```text
原则上应在当年度内休完；如因工作原因确有必要，并经部门审批，可以延期到下一年度第一季度前使用。
```

如果系统回答：

```text
年假都可以自由跨年。
```

说明它没有忠实基于上下文。

---

## 9. 文档解析：知识库的入口

### 9.1 为什么文档解析重要？

很多 RAG 问题不是模型问题，而是文档解析阶段就坏了。

例如 PDF 里有一个表格：

| 等级 | 权限 | 审批人 |
|---|---|---|
| P1 | 可发布生产 | 部门负责人 |
| P2 | 可发布测试 | 项目负责人 |

解析后如果变成：

```text
等级 权限 审批人 P1 P2 可发布生产 可发布测试 部门负责人 项目负责人
```

模型就很难理解哪个权限对应哪个审批人。

---

### 9.2 不同文档的坑

| 类型 | 常见问题 | 处理建议 |
|---|---|---|
| PDF | 多栏乱序、页眉页脚污染、表格结构丢失 | 使用专业 parser，保留页码和标题 |
| HTML | 导航栏、广告、评论区混入正文 | 提取正文区域，过滤噪声 |
| Markdown | 标题层级可能被忽略 | 保留 heading path |
| Word | 表格、批注、样式复杂 | 转结构化文本或 Markdown |
| 代码文档 | 代码块和解释混合 | 保留代码块边界和文件路径 |

---

### 9.3 Metadata 为什么重要？

Metadata 是每个 chunk 的背景信息，例如：

```json
{
  "source": "员工手册.pdf",
  "page": 12,
  "section": "休假制度 > 年假规则",
  "updated_at": "2026-03-01",
  "department": "HR"
}
```

它有几类用途：

1. **引用来源**：告诉用户答案来自哪里；
2. **权限过滤**：不同用户只能看到不同文档；
3. **时间过滤**：优先使用最新版本；
4. **章节增强**：让 chunk 更容易被理解；
5. **调试定位**：检索错了能知道错在哪里。

---

## 10. Chunking：RAG 质量的关键环节

### 10.1 为什么不能整篇文档塞给模型？

因为：

1. 文档可能超过上下文窗口；
2. 成本太高；
3. 无关内容会干扰模型；
4. 相关信息埋在中间可能被忽略；
5. 检索无法精确定位答案。

所以要切成 chunk。

一句话：

> Chunking 是把长文档切成“既能独立表达意思，又方便检索”的知识片段。

---

### 10.2 chunk 太大有什么问题？

假设 chunk 很大，包含这些内容：

```text
招聘制度、薪酬制度、年假规则、报销制度、绩效制度、离职流程……
```

用户问“年假能否跨年”，这个 chunk 虽然包含答案，但也有大量噪声。

问题：

- 向量表示会被多个主题混合；
- 检索不精准；
- LLM 上下文浪费；
- 回答可能被无关内容干扰。

---

### 10.3 chunk 太小有什么问题？

如果切成：

```text
经部门审批后，可延期至下一年度第一季度前使用。
```

这个片段缺少主语，模型不知道说的是年假、报销还是调休。

问题：

- 信息不完整；
- 断章取义；
- 需要依赖上下文；
- 容易回答不准确。

---

### 10.4 fixed chunking

固定切分是按固定长度切，比如每 500 tokens 一段，overlap 50 tokens。

优点：

- 简单；
- 快；
- 易实现；
- 适合做 baseline。

缺点：

- 可能切断句子；
- 可能跨越多个主题；
- 不理解文档结构。

适合：

- 快速原型；
- 文本结构简单；
- 初始实验。

---

### 10.5 recursive chunking

递归切分会优先按大的自然边界切，比如：

```text
章节 → 段落 → 句子 → 空格 → 字符
```

它的目标是：

> 尽量保留自然语义边界，同时控制 chunk 大小。

这是很多 RAG 系统的通用起点。

优点：

- 比固定切分更尊重文本结构；
- 实现成本不高；
- 工程稳定。

缺点：

- 依赖分隔符质量；
- 对复杂 PDF / 表格不一定够。

---

### 10.6 semantic chunking

语义切分不是按固定长度，而是根据语义变化切。

例如一篇文章：

```text
第一部分讲 RAG 概念
第二部分讲 embedding
第三部分讲 rerank
```

语义切分希望在主题变化处切开。

优点：

- chunk 语义完整；
- 减少跨主题噪声；
- 对长文档更友好。

缺点：

- 计算成本更高；
- 需要 embedding 或模型辅助；
- 参数敏感；
- chunk 长度不稳定。

---

### 10.7 overlap

Overlap 是相邻 chunk 之间的重叠部分。

例子：

```text
chunk 1: A B C D E
chunk 2: D E F G H
```

D E 就是 overlap。

作用：

- 避免边界信息丢失；
- 保留上下文连续性。

问题：

- overlap 太小：边界信息丢失；
- overlap 太大：重复内容多，成本升高，检索结果冗余。

常见起点：

```text
overlap = chunk_size 的 10% - 20%
```

---

### 10.8 如何选择 chunk size？

没有通用最优值，只能用实验决定。

初始建议：

| 文档类型 | chunk size 起点 |
|---|---:|
| FAQ / 短问答 | 100 - 300 tokens |
| 普通说明文档 | 500 - 800 tokens |
| 技术文档 | 600 - 1000 tokens |
| 法律 / 制度文档 | 按章节结构优先 |
| 代码文档 | 按函数、类、文件结构切 |

最终看指标：

- hit rate；
- context precision；
- context recall；
- answer faithfulness；
- token 成本；
- 人工评估。

---

## 11. Embedding：文本如何变成可检索的向量？

### 11.1 Embedding 是什么？

一句话：

> Embedding 是把文本转成向量，让机器可以计算语义相似度。

例如：

```text
“年假可以跨年吗？”
“年假延期使用规则”
```

这两句话字面不完全一样，但语义接近。Embedding 希望它们在向量空间中距离更近。

---

### 11.2 向量相似度是什么？

系统会把 query 和 chunk 都变成向量：

```text
query_vector = embed("年假可以跨年吗？")
chunk_vector = embed("年假原则上应在当年度内休完……")
```

然后计算相似度，比如 cosine similarity。

相似度越高，越可能被检索出来。

---

### 11.3 为什么 embedding 不是万能的？

Embedding 擅长语义相似，但不擅长所有问题。

例如用户问：

```text
错误码 E2037 是什么意思？
```

关键词 “E2037” 非常关键。如果 embedding 模型没学好这个编码，它可能召回语义相近但错误的内容。

所以企业 RAG 常常需要 hybrid search，把向量检索和关键词检索结合起来。

---

### 11.4 为什么换 embedding 模型要重建索引？

不同 embedding 模型生成的向量空间不同。

如果文档用模型 A 向量化，query 用模型 B 向量化，它们可能不在同一个语义空间里，相似度就没有意义。

所以：

> 文档 chunk 和用户 query 应使用同一个 embedding 模型；更换 embedding 模型通常需要重建整个向量索引。

---

## 12. 向量数据库

### 12.1 向量数据库和 MySQL 有什么不同？

MySQL 擅长精确查询：

```sql
select * from policy where id = 123;
```

向量数据库擅长相似查询：

```text
找出和“年假能否延期”语义最接近的 5 个片段。
```

对比：

| 能力 | MySQL | 向量数据库 |
|---|---|---|
| 精确字段查询 | 强 | 弱 |
| 语义相似检索 | 弱 | 强 |
| 结构化事务 | 强 | 一般 |
| 文本问答召回 | 一般 | 强 |
| metadata filter | 强 | 支持但能力不同 |

---

### 12.2 常见向量库

| 工具 | 适合场景 |
|---|---|
| FAISS | 本地实验、轻量检索 |
| Chroma | 快速原型、本地开发 |
| Qdrant | 开源、工程化友好 |
| Milvus | 大规模向量检索 |
| Pinecone | 云托管、省运维 |
| pgvector | 已有 PostgreSQL 体系 |

选型时关注：

- 数据量；
- 延迟；
- 是否需要云服务；
- metadata filter；
- 多租户；
- 删除和更新；
- 运维成本。

---

### 12.3 metadata filter

用户问：

```text
请回答 2026 年新版制度里年假能否跨年。
```

如果知识库里有 2023、2024、2026 多个版本，就不能只靠语义相似度。

需要 metadata filter：

```json
{
  "document_type": "policy",
  "year": 2026,
  "department": "HR"
}
```

这样能避免旧文档干扰。

---

## 13. Retrieval 策略：vector search、BM25、hybrid search

### 13.1 Vector Search

向量检索适合语义问题：

```text
员工离职前要做哪些交接？
```

即使文档里写的是：

```text
离岗人员需完成资产归还、权限回收和工作移交。
```

向量检索也可能找到，因为语义相近。

---

### 13.2 BM25 / 关键词检索

BM25 适合精确关键词：

```text
E2037
API getUserProfile
合同编号 HT-2026-001
```

这些东西语义不重要，精确匹配更重要。

---

### 13.3 Hybrid Search

Hybrid Search 结合：

```text
向量检索 + 关键词检索
```

适合企业知识库，因为企业问题经常混合自然语言和专业术语：

```text
LQMultiPlatDemo Android cook 失败，错误码 UATHelper 25 怎么处理？
```

这里既有语义，也有专有名词和错误码。

---

### 13.4 Query Rewrite

用户问题可能太口语化：

```text
这个假能不能拖到明年？
```

系统可以改写成：

```text
年假是否可以延期到下一年度使用？审批条件是什么？
```

Query rewrite 能提升检索效果，但也可能改错。所以需要评测。

---

## 14. Rerank：为什么检索之后还要重排？

### 14.1 初始检索的问题

向量检索通常很快，但不一定最准确。为了不漏掉正确结果，我们可能取 top_k=20。

但 LLM 不应该看到 20 个 chunk，因为：

- 上下文太长；
- 噪声太多；
- 成本增加；
- 关键内容可能被淹没。

所以需要 rerank。

---

### 14.2 Bi-Encoder 与 Cross-Encoder

初始向量检索通常是 bi-encoder：

```text
query → 向量
chunk → 向量
计算相似度
```

优点：快。  
缺点：信息被压缩到向量里，可能不够精细。

Reranker 常用 cross-encoder：

```text
(query, chunk) 一起输入模型
→ 输出相关性分数
```

优点：更准。  
缺点：慢，成本高。

---

### 14.3 两阶段检索

生产 RAG 常用：

```text
第一阶段：快速召回 top_k=20
第二阶段：rerank 选 top_n=3-5
第三阶段：把 top_n 交给 LLM
```

这样兼顾：

- 召回率；
- 精确度；
- 上下文成本；
- 答案质量。

---

### 14.4 rerank 什么时候值得用？

值得用：

- 文档很多；
- 检索噪声大；
- 问答准确性要求高；
- top_k 增大后上下文太吵；
- 专业知识库。

不一定需要：

- 文档很少；
- 问题简单；
- 延迟极敏感；
- demo 阶段。

---

## 15. 为什么 RAG 检索到了资料仍然会答错？

### 15.1 检索错了

最直接：正确资料没被召回。

原因可能是：

- chunk 切坏；
- embedding 不适合；
- query 太模糊；
- 没做关键词检索；
- metadata filter 错误。

---

### 15.2 排序错了

正确资料召回了，但排在第 15 位。你只取 top 5，结果没进上下文。

解决：

- 增大初始 top_k；
- 加 rerank；
- 优化 query rewrite；
- 优化 chunk metadata。

---

### 15.3 上下文太吵

你把太多无关 chunk 塞给模型，模型可能抓错重点。

解决：

- 减少 top_n；
- rerank；
- 上下文压缩；
- 明确要求“只基于上下文回答”。

---

### 15.4 模型没有忠实基于上下文

模型看到上下文后，仍然可能用自身知识补全。

解决：

- prompt 中要求引用来源；
- 不知道就说不知道；
- 使用 faithfulness 评测；
- 对关键事实做工具验证；
- 在高风险场景加入人工审核。

---

## 16. RAG 评测

### 16.1 为什么要评测？

如果只看最终答案，你不知道问题出在哪里。

例如答案错了，可能是：

1. 文档没解析好；
2. chunk 切坏；
3. embedding 召回错；
4. rerank 排错；
5. prompt 没约束好；
6. 模型幻觉。

评测就是把这些环节拆开看。

---

### 16.2 Retrieval 指标

#### Hit Rate

一句话：

> 正确 chunk 是否出现在 top_k 检索结果里。

例如 10 个问题，有 8 个问题的正确 chunk 出现在 top_5，hit rate@5 = 80%。

#### MRR

Mean Reciprocal Rank，关注正确结果排得是否靠前。

如果正确结果排第 1，分数高；排第 10，分数低。

---

### 16.3 Generation 指标

#### Faithfulness

一句话：

> 回答是否忠实于检索上下文。

如果上下文说“需审批后可延期”，模型回答“可以自由延期”，faithfulness 就低。

#### Answer Relevancy

一句话：

> 回答是否真正针对用户问题。

用户问“年假能否跨年”，模型讲了一堆“年假天数计算”，相关性就不高。

---

### 16.4 Context 指标

#### Context Precision

一句话：

> 检索到的上下文中，有多少是有用的。

如果 top_5 里只有 1 条相关，precision 低。

#### Context Recall

一句话：

> 回答问题所需的信息是否都被召回。

如果问题需要“条件 + 截止时间”，但只召回了条件，没有召回截止时间，recall 不足。

---

### 16.5 评测的工程流程

```text
准备测试问题
→ 标注正确答案和来源 chunk
→ 跑 RAG 系统
→ 记录检索结果和最终回答
→ 计算 retrieval 指标
→ 计算 generation 指标
→ 分析失败样本
→ 优化 chunking / embedding / rerank / prompt
```

关键：

> 没有测试集，就无法证明 RAG 系统变好了。

---

## 第二部分延伸阅读

1. **LlamaIndex RAG Concepts**  
   https://developers.llamaindex.ai/python/framework/understanding/rag/  
   用途：理解 RAG 的 loading、indexing、storing、querying、evaluation 五阶段。

2. **LangChain RAG Tutorial**  
   https://docs.langchain.com/oss/python/langchain/rag  
   用途：看 Document Loader、Text Splitter、Embedding、Vector Store、Retriever 如何组成 RAG。

3. **Pinecone RAG Guide**  
   https://www.pinecone.io/learn/retrieval-augmented-generation/  
   用途：理解 RAG 为什么重要，以及向量数据库在 RAG 中的位置。

4. **Pinecone Chunking Strategies**  
   https://www.pinecone.io/learn/chunking-strategies/  
   用途：深入理解 fixed / recursive / semantic chunking 和 chunk size 选择。

5. **Pinecone Rerankers**  
   https://www.pinecone.io/learn/series/rag/rerankers/  
   用途：理解 bi-encoder、cross-encoder 和两阶段检索。

6. **RAGAS Metrics**  
   https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/  
   用途：理解 faithfulness、answer relevancy、context precision、context recall 等指标。

---

# 第三部分：练习与检查

---

## 17. LLM 基础练习

### 练习 1：temperature 对比

用同一个问题分别测试不同 temperature：

```text
请解释什么是 RAG，并给出一个企业应用例子。
```

记录：

| temperature | 输出稳定性 | 是否发散 | 是否有幻觉 | 适合场景 |
|---:|---|---|---|---|
| 0 | | | | |
| 0.3 | | | | |
| 0.7 | | | | |
| 1.0 | | | | |

---

### 练习 2：结构化输出

输入：

```text
帮我下周三下午在二教找一间能容纳 40 人的空教室。
```

设计 JSON Schema，抽取：

```json
{
  "intent": "query_empty_classroom",
  "date_expression": "下周三",
  "time_expression": "下午",
  "building": "二教",
  "capacity": 40
}
```

思考：

1. 哪些字段 required？
2. 哪些字段应该 enum？
3. 如果用户没说人数，应该填 null 还是追问？
4. 模型输出后后端还需要校验什么？

---

## 18. RAG 基础练习

### 练习 1：最小 RAG

准备 3 篇文档，设计 10 个问题。

流程：

```text
文档解析
→ recursive chunking
→ embedding
→ vector store
→ 检索 top_k
→ 拼上下文
→ LLM 回答
```

记录：

| 问题 | 正确来源 | top_k 是否命中 | 回答是否正确 | 是否引用来源 |
|---|---|---|---|---|
| | | | | |

---

### 练习 2：chunk size 对比

同一批文档，测试：

| 实验 | chunk size | overlap |
|---|---:|---:|
| A | 300 | 50 |
| B | 600 | 100 |
| C | 1000 | 150 |

观察：

1. 哪个 hit rate 更高？
2. 哪个回答更完整？
3. 哪个上下文噪声更多？
4. 哪个成本更高？

---

### 练习 3：rerank 对比

流程：

```text
向量检索 top_k=20
→ 直接取前 5 回答
→ rerank 后取前 5 回答
→ 对比答案质量
```

记录：

| 问题 | 无 rerank 是否答对 | rerank 后是否答对 | 延迟变化 | 结论 |
|---|---|---|---|---|
| | | | | |

---

## 19. 学习检查问题

### LLM 基础

1. LLM 为什么不是数据库？
2. next token prediction 是什么意思？
3. token 和上下文窗口对 Agent 有什么影响？
4. temperature 和 top_p 的区别是什么？
5. temperature=0 为什么不保证完全确定？
6. greedy search 和 sampling 有什么区别？
7. Structured Outputs 为什么比普通 JSON prompt 更适合工程系统？
8. Self-Attention 的直觉是什么？

### RAG

1. RAG 解决什么问题，不解决什么问题？
2. RAG 的 indexing 和 querying 阶段分别做什么？
3. 为什么不能把整篇文档都塞给模型？
4. chunk 太大和太小分别有什么问题？
5. fixed / recursive / semantic chunking 有什么区别？
6. embedding 为什么能做语义检索？
7. 向量数据库和 MySQL 有什么不同？
8. 为什么企业知识库常需要 hybrid search？
9. rerank 为什么能提升 RAG 质量？
10. faithfulness、answer relevancy、context precision、context recall 分别衡量什么？

---

## 20. 下一步学习方向

当你掌握 LLM 基础和 RAG 后，下一步应该进入 Agent 的行动层：

```text
Tool Calling
→ MCP
→ Memory
→ LangGraph
→ Agent Eval / Observability
→ 生产治理
```

建议下一份教材：

```text
AI Agent 学习教材 Part 2：Tool Calling、MCP 与 Memory
```

它会回答：

1. 模型如何从自然语言生成工具调用参数？
2. Function Calling 和 MCP 是什么关系？
3. 后端如何校验模型参数？
4. 短期记忆、长期记忆、工作记忆怎么设计？
5. 为什么 Memory 不能简单等于聊天记录？

---

# 最终总结

第一层 LLM 基础，让你理解：

> 模型是如何生成内容的，以及如何用参数、提示词、结构化输出提高稳定性。

第二层 RAG，让你理解：

> 如何把外部知识变成可检索、可引用、可评测的知识系统。

这两层是 Agent 能力的底座。

没有 LLM 基础，你无法解释模型为什么不稳定；  
没有结构化输出，你无法稳定调用工具；  
没有 RAG，你无法让模型基于私有知识回答；  
没有 RAG 评测，你无法证明系统真的变好了。

真正的目标不是记住名词，而是建立工程判断：

> 在真实系统里，哪些事情交给模型，哪些事情交给检索，哪些事情交给工具，哪些事情必须由后端和评测系统兜底。
