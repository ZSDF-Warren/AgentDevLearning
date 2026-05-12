---
name: ai-agent-learning-curriculum-builder
description: This skill should be used when creating, expanding, or revising AI Agent learning教材, roadmap chapters, or self-contained study materials for Chen Tianyu. It turns topic lists and interview-derived knowledge areas into complete Chinese teaching content with explanations, examples, engineering implications, pitfalls, exercises, and curated readings.
agent_created: true
---

# AI Agent Learning Curriculum Builder

## Purpose

Create self-contained Chinese教材式学习内容 for AI Agent engineering. Transform knowledge maps, interview questions, and technical topic lists into teachable chapters that reduce the need for the reader to search externally before understanding the basics.

Use this skill when producing or revising AI Agent learning materials, especially for topics such as LLM basics, RAG, tool calling, MCP, memory, LangGraph, ReAct, Plan&Execute, Reflection, Agent evaluation, Harness, observability, production governance, backend engineering, safety, and cost control.

## Output principles

Prioritize teaching over indexing. Do not produce only terminology lists or link collections. Make the main document understandable on its own.

Use this structure for each major concept:

1. State the problem the concept solves.
2. Give a one-sentence explanation.
3. Use a concrete analogy or example.
4. Explain the simplified technical mechanism.
5. Explain engineering usage in Agent systems.
6. List common mistakes and misconceptions.
7. Connect the concept to adjacent concepts.
8. Provide a minimal practice task or thought exercise.
9. Provide 2-4 curated readings only after the teaching content.
10. Add check questions for self-testing.

## Writing style

Write in Chinese. Use conclusion-first, direct, research-oriented language. Prefer clear examples and engineering judgment over abstract definitions. Avoid buzzword-only explanations.

Use these section types consistently:

- `为什么需要它？`
- `一句话理解`
- `例子`
- `技术机制`
- `工程用法`
- `常见误区`
- `和其他概念的关系`
- `最小练习`
- `延伸阅读`
- `检查问题`

Use tables when comparing concepts. Use code blocks for schemas, flows, prompts, JSON, and pseudo-code. Use simple ASCII flow diagrams when helpful.

## Quality bar

A chapter is not complete unless a reader can understand the core concept without opening the external links first.

Before finalizing, check:

- Does every topic explain why it exists?
- Does every topic include at least one example?
- Are engineering implications explicit?
- Are common pitfalls included?
- Are recommended readings annotated with purpose and what to focus on?
- Are check questions included?
- Is the content suitable for later expansion into HTML or slides?

## Recommended chapter grouping for the Agent curriculum

Use the following parts unless the user specifies otherwise:

1. Part 1: LLM 基础与 RAG 知识库
2. Part 2: Tool Calling、MCP 与 Memory
3. Part 3: Agent 执行模式与 LangGraph 编排
4. Part 4: Agent 评测、Harness 与可观测性
5. Part 5: 生产治理、后端工程、安全与成本

## Project paths

Store generated教材 documents under:

`/Users/taiweiqing/Documents/WorkBuddy/GoalManage/workspace/`

For a single part, create a dedicated folder:

`workspace/AI_Agent学习教材_PartX_<topic>/`

For the complete combined document, use:

`workspace/AI_Agent学习教材_完整工程版/AI_Agent学习教材_完整工程版.md`

## External readings policy

Use authoritative or high-signal sources first:

- Official docs: OpenAI, Anthropic, LangChain, LangGraph, LlamaIndex, MCP, Hugging Face.
- Engineering essays: Anthropic Building Effective Agents, 12-Factor Agents.
- Papers and reports: ReAct, Reflexion, Magentic-One, SWE-bench, GAIA, tau-bench.
- Tool docs: LangSmith, Langfuse, Phoenix, RAGAS.

Treat external readings as reinforcement, not as the main content.

## Revision rule

If the user says the material is too shallow, too link-heavy, or not complete enough, rewrite toward a教材式 form rather than adding more links. Expand explanations, examples, pitfalls, and exercises before adding more references.
