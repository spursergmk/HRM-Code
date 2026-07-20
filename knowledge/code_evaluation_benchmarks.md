# 四个代码能力评测：HumanEval、MBPP、SWE-bench 与 SWE-bench Lite

这四个 benchmark 都通过执行代码或测试判断结果，但分成两个任务层级：

```text
函数级程序合成：HumanEval、MBPP
仓库级软件工程：SWE-bench、SWE-bench Lite
```

因此它们可以共享模型调用、沙箱、日志、超时、结果格式和统计工具，但不能共享完全相同的输入构造与执行器。

## 1. HumanEval

### 任务形式

HumanEval 给出一个 Python 函数签名、docstring 和部分代码上下文，模型补全函数实现。评测器将生成内容与 prompt 拼接，并运行隐藏测试。

### 输入与输出

- 输入：函数名、参数、自然语言说明，有时包含简单示例；
- 输出：completion，通常只包含函数体之后需要补充的代码；
- 判定：代码能否执行并通过该题测试。

### 主要指标

`pass@k` 表示在为每题采样多个候选时，前 k 个候选中至少有一个正确解的估计概率。本项目若只生成一个确定性候选，主要报告 `pass@1`。

### 它主要测什么

- 从 docstring 理解局部编程需求；
- 算法和边界条件；
- Python 语法与标准数据结构；
- 生成可执行函数的能力。

### 它不测什么

- 阅读大型仓库；
- 检索相关文件；
- 修改多个模块；
- 安装复杂依赖；
- 理解真实 GitHub issue。

### 对本项目的作用

HumanEval 是最低成本的功能性代码门槛。它能检验 StarCoderData CPT 带来的 next-token 改善是否至少转化为正确函数，但不能证明 SWE-bench 能力。

## 2. MBPP

MBPP 是 Mostly Basic Python Problems。官方说明将其描述为约一千道众包 Python 问题，覆盖基础编程和标准库；每道题包含自然语言任务、参考代码和自动测试，并提供经过人工检查的 sanitized 版本。

### 任务形式

模型根据简短的自然语言描述和测试要求编写完整函数或短程序，再运行测试。

### 与 HumanEval 的差别

- MBPP 更偏基础、短小、众包式题目；
- HumanEval 是手工编写的函数补全集合，prompt 形态更接近 docstring completion；
- MBPP 的题目规模更大、题面风格更多样，但单题通常较基础；
- 两者的数据切分和 prompt 模板不同，不能直接混用官方指标。

### 它主要测什么

- 基础 Python 程序合成；
- 将自然语言要求映射为短代码；
- 常见数据结构、字符串、数学和标准库使用；
- 对测试示例所表达约束的理解。

### 对本项目的作用

MBPP 可作为 HumanEval 的互补验证。如果模型只在 HumanEval 上提升，可能是 prompt 风格、污染或小样本方差；两套函数级 benchmark 同方向变化，证据更可信。

## 3. SWE-bench

### 任务形式

每个实例来自真实 GitHub issue 和对应修复。系统获得：

- 仓库标识和指定 base commit；
- issue/problem statement；
- 可供检索或浏览的仓库内容。

系统必须输出一个补丁。评测器在对应仓库环境中应用补丁并运行测试，判断 issue 是否真正解决。

### 完整系统流程

```text
理解 issue
  → 检索/浏览仓库
  → 定位相关文件和符号
  → 生成 diff
  → 应用 patch
  → 安装/复用依赖环境
  → 运行 repository tests
  → 判断 resolved
```

### 主要指标

- resolved rate：成功解决的实例比例；
- patch generation/application rate；
- 测试执行成功率；
- 可进一步拆分定位失败、生成失败、补丁失败、环境失败和测试失败。

### 它实际测量的是系统，不只是裸模型

结果同时受到以下因素影响：

- 模型代码与推理能力；
- 上下文窗口；
- BM25/embedding/agent 检索；
- prompt 和工具接口；
- patch 格式化；
- Docker/依赖缓存和测试稳定性；
- token、轮数、时间等 agent budget。

因此比较 HRM 和非 HRM 时，必须固定 agent scaffold、检索结果、工具、预算和执行环境，否则不能把差异归因于模型架构。

### 对本项目的作用

SWE-bench 是“HRM-Code 是否能服务真实软件工程”的核心下游证据，也是 retrieval-grounded H3 最自然的最终任务。但它成本高、失败面多，不适合用最终测试集调试。

## 4. SWE-bench Lite

SWE-bench Lite 是 SWE-bench 的低成本子集，而不是一种新的任务。它沿用仓库级 issue repair 的基本输入、patch 输出、环境和 resolved-rate 评测。

### 与完整 SWE-bench 的关系

- 任务定义相同；
- 可以共用同一个 repository-repair adapter；
- 实例更少，运行时间、容器构建和推理成本更低；
- 更适合课程项目和工程调试；
- 子集定义和发布版本可能演进，因此报告必须固定数据集 revision 和 instance IDs。

### 对本项目的作用

先在一个更小的开发子集验证 checkout、检索、patch 和测试链路，再冻结配置运行 SWE-bench Lite。完整 SWE-bench 应放在系统稳定、预算充足之后。

## 横向比较

| 维度 | HumanEval | MBPP | SWE-bench | SWE-bench Lite |
|---|---|---|---|---|
| 层级 | 单函数 | 单函数/短程序 | 真实仓库 | 真实仓库子集 |
| 主要语言 | Python | Python | 仓库决定 | 仓库决定 |
| 输入 | 签名与 docstring | 题目与测试约束 | issue + repository | 同 SWE-bench |
| 输出 | completion | 函数/短程序 | Git patch | Git patch |
| 是否需要检索 | 否 | 否 | 是或使用 agent 浏览 | 是或使用 agent 浏览 |
| 执行成本 | 低 | 低 | 很高 | 较高但更低 |
| 主要指标 | pass@1/pass@k | pass@1/pass@k | resolved rate | resolved rate |
| 适合阶段 | 快速能力门槛 | 函数级互证 | 最终软件工程能力 | 仓库级开发与中期评测 |

## 本项目的推荐顺序

> 当前范围决定：MBPP 作为通用 benchmark 知识保留在本文，但不进入本次
> 暑校实验。Proposal Table 2 要求的是 HumanEval、SWE-bench 和
> SWE-bench Lite。

1. 对 HRM-Text base 和 HRM-Code final 使用完全相同的 HumanEval prompt、解码和执行设置；
2. 用函数级结果判断 CPT 是否产生了功能性迁移；
3. 同时用少量非最终 SWE-bench 实例调通 repository-repair adapter；
4. 固定 BM25/context、agent budget、patch 约束和容器环境；
5. 再运行 SWE-bench Lite；
6. 只有在系统稳定且研究问题需要时，才扩展到完整 SWE-bench。

## 安全要求

四个任务都会执行模型生成的不可信代码。不能直接在保存凭据和重要数据的训练环境中无隔离执行。函数级任务至少需要进程、时间、文件系统和网络限制；SWE-bench 优先使用官方容器化评测环境，并隔离云凭据和宿主目录。

## 主要来源

- HumanEval official repository: https://github.com/openai/human-eval
- MBPP official documentation: https://github.com/google-research/google-research/tree/master/mbpp
- SWE-bench official repository: https://github.com/SWE-bench/SWE-bench
- SWE-bench official dataset guide: https://www.swebench.com/SWE-bench/guides/datasets/
