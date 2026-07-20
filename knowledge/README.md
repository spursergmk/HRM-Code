# 可复用技术知识文档

本目录沉淀能够跨项目复用的工程经验，服务于长期技术学习与职业实践。

它与 `planning/KNOWLEDGE_DICTIONARY.md` 的区别是：

- **知识词典**：回答“这个术语是什么意思”，强调短、准、便于查阅；
- **知识文档**：回答“遇到这类任务应如何思考、执行、验证和排错”，强调方法、因果关系、检查清单与迁移能力；
- **recipe**：记录本项目已经批准的具体命令和路径，目标是原样执行；
- **planning**：记录尚在推进的假设、决策、实验矩阵和开放问题。

## 文档索引

| 文档 | 可复用主题 |
|---|---|
| [`experiment_launch_and_monitoring.md`](experiment_launch_and_monitoring.md) | 从 clone 到正式训练：配置、门槛、基线、smoke、后台运行、ETA、监控与恢复 |
| [`code_evaluation_benchmarks.md`](code_evaluation_benchmarks.md) | HumanEval、MBPP、SWE-bench 与 Lite 的任务、能力边界和工程关系 |

## 写作原则

1. 解释命令背后的工程目标，而不只保存命令。
2. 明确什么证据代表成功，什么现象只是表面正常。
3. 区分项目特定参数与可迁移的方法。
4. 记录失败边界、局限和恢复路径。
5. 新经验经过一次真实执行和复盘后再进入本目录。
