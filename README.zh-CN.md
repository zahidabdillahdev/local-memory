<p align="center">
  [English](README.md) | <strong>简体中文</strong>
</p>
<p align="center">
  <img src="assets/icon.svg" alt="local-memory 图标" width="104" />
</p>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg" />
    <img src="assets/banner-light.svg" alt="local-memory 字标与神经网络装饰" width="620" />
  </picture>
</p>
<p align="center">
  Hermes Agent 的本地优先持久记忆 · 仅一个 SQLite 文件，本地优先存储，可选 LLM 功能
</p>
<p align="center">
  <img src="https://img.shields.io/badge/RELEASE-V1.5.0-fabd2f?style=for-the-badge&labelColor=282828" alt="Release v1.5.0" />
  <img src="https://img.shields.io/badge/PYTHON-3.10%2B-d5c4a1?style=for-the-badge&labelColor=282828" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/STORAGE-SQLITE-504945?style=for-the-badge&labelColor=282828" alt="SQLite" />
  <img src="https://img.shields.io/badge/LICENSE-MIT-d5c4a1?style=for-the-badge&labelColor=282828" alt="MIT License" />
</p>

<p align="center">
  <a href="#快速安装hermes-用户">快速开始</a> ·
  <a href="#十秒钟选择运行模式">运行模式</a> ·
  <a href="#召回控制">召回</a> ·
  <a href="#评估">评估</a> ·
  <a href="#架构">架构</a> ·
  <a href="#运维">运维</a> ·
  <a href="#隐私安全与披露">安全</a> ·
  <a href="#文档">文档</a>
</p>

**免费开源（MIT），没有云端锁定、配额或遥测。**

`local-memory` 用一个 SQLite 文件为 Hermes Agent 提供持久记忆，保存持久事实、脱敏后的对话轮次、会话摘要、图谱链接、可选向量和检索反馈。召回在进程内完成，热路径不调用 LLM；默认模式不需要云账号、向量数据库、守护进程或模型下载。可选的 LLM 功能只在启用时调用已配置的 Hermes 模型提供商（见[隐私、安全与披露](#隐私安全与披露)）。

## 为什么使用它

| | |
|---|---|
| **默认 7 个 Agent 工具** | 搜索、添加、更新、删除、结果反馈、会话和事件。 |
| **轻量默认安装** | 基础依赖是 `textual`、`rich`、`numpy`。PyTorch、Transformers 和 Sentence-Transformers 属于可选 `local-embeddings` extra。 |
| **可解释召回** | 证据等级、拒绝回答原因、来源、排序信号、token 预算、`trace`、`preview`、`quality` 和 7 标签页 TUI。 |
| **时间与脉络感知** | 查询意图、替代历史、时序评分，以及基于 `fact_links` 的有界图谱遍历。 |
| **可测量** | 可重复的评估框架覆盖召回、排序、负例、过期结果、重复、证据覆盖、token、延迟和内存。 |
| **一个你拥有的文件** | SQLite 使用 WAL 和 `0600` 权限。可导出 JSONL 或 Markdown，用于 Git 和 dotfiles 同步。 |

最近一次实测，全新进程召回约 88 ms，`doctor` 约 61 ms。NumPy 只在向量打分时加载。

## 使用 AI Agent 安装？

如果由 AI Agent 帮你安装 local-memory，请让它先阅读机器可读的安装说明。里面包含模式选择、非交互命令、验证流程、排错和安全规则。

> 阅读 https://raw.githubusercontent.com/zahidabdillahdev/local-memory/main/llms.txt，并按照说明为我的 Hermes Agent 安装、配置并验证 local-memory。除非我明确要求语义召回，否则优先使用零下载的 FTS5 模式。

- [llms.txt](llms.txt)：Agent 安装指导，涵盖命令、验证、排错与安全。
- [CONTRIBUTING.md](CONTRIBUTING.md)：仓库不变量和必需检查。
- [docs/RECIPES.md](docs/RECIPES.md)：离线 FTS5、Ollama、BYOK 云服务、子 Agent 隔离、Git 同步和评估的可复制配方。

## 快速安装（Hermes 用户）

要求：Hermes Agent `>=0.21.6`。插件需要 Python 3.10 或更新版本，运行时由 Hermes 管理。

```bash
# 1. 安装插件
hermes plugins install https://github.com/zahidabdillahdev/local-memory

# 2. 使用零下载默认模式：FTS5 + 时序 + 图谱
hermes local-memory setup --embedding=fts-only --yes

# 3. 验证：全新安装应报告 0 fail
hermes local-memory doctor --json
hermes local-memory stats --json
hermes local-memory status --json
```

`doctor --json` 应报告 `status: ok`。在全新 home 中首次数据库尚不存在，或配置的本地向量缓存没有可导入后端时，可能显示 `warn` 或 `degraded`，但应为 **0 个失败项**。切换模式会保留已有事实，只有新向量会使用新后端。

默认安装保持轻量。本地 Hugging Face 向量属于可选功能，只有你明确选择时才会下载。

## 十秒钟选择运行模式

| 模式 | 下载 | API 密钥 | 离线 | 适合场景 |
|---|---|---|---|---|
| **零下载**<br/>FTS5 + 时序 + 图谱 | 0 MB | 不需要 | 是 | 默认模式。无需配置，快速进行词法和图谱召回。 |
| **BYOK OpenAI 兼容**<br/>`/v1/embeddings` | 0 MB | 服务商密钥 | 否 | 使用 OpenRouter、OpenAI、Gemini、Voyage、Cohere、Jina、Mistral、Together、Fireworks 或本地 Ollama/LM Studio 服务做语义召回。 |
| **本地向量**<br/>可选 Hugging Face 模型 | extra 包 + 模型 | 不需要 | 是 | 词法召回不够时，使用完全离线的语义搜索。 |

`--embedding=none` 与 `fts-only` 都表示只用 FTS5，不会调用任何向量端点。随时可以用 `hermes local-memory setup` 切换模式，事实和历史会保留。

## 可选语义召回

### 使用自己的密钥（BYOK）

BYOK 支持任何 OpenAI 兼容的 `/v1/embeddings` 端点。预设会填入 base URL、建议模型和密钥变量名。Hermes 通过 profile 感知的 secret scope（`agent.secret_scope.get_secret`）解析密钥；插件不会把密钥写进配置，也不会为读取凭据去读 `.env` 文件。

```bash
export OPENROUTER_API_KEY="..."
hermes local-memory setup --embedding=openai-compatible --preset=openrouter --yes
hermes local-memory doctor --json
```

可用预设包括 `openrouter`、`openai`、`gemini`、`voyage`、`cohere`、`jina`、`mistral`、`together`、`fireworks`、`ollama`、`lmstudio` 和 `custom`。任何 OpenAI 兼容端点也可以用 `--base-url`。完整列表和配置形态见 [docs/configuration.md](docs/configuration.md#embeddings)。

如果端点失败或没有密钥，召回会回退到 FTS5 + 时序 + 图谱，`trace` 和 `quality` 会显示原因。模型维度带有指纹；更换模型或维度后运行 `hermes local-memory reindex --force`，事实、历史和链接会保留。

### 本地 Hugging Face 向量

本地向量需要可选的 `local-embeddings` extra。请在运行插件的 Python 环境中安装后再选择该模式：

```bash
python -m pip install -e ".[local-embeddings]"
hermes local-memory setup --embedding=huggingface \
  --model=BAAI/bge-small-en-v1.5 --dimensions=384 --dtype=float32 --yes
hermes local-memory reindex --force
```

测试过的模型矩阵、提示词行为、dtype 规则和受限模型说明在 [docs/configuration.md](docs/configuration.md#local-hugging-face-embeddings)。使用 `reindex --force --all-models` 可以清除旧模型的向量。

## 召回控制

`local_memory_search` 和 `hermes local-memory search` 支持少量可选控制。默认输出保持精简。

| 控制项 | 使用位置 | 作用 |
|---|---|---|
| `diagnostics` | 搜索工具、CLI `--diagnostics` | 为每条结果附加 `signals` 和 `evidence` 元数据。 |
| `memory_kind` | 搜索工具、CLI `--memory-kind` | 按 `identity`、`knowledge`、`context` 或 `instruction` 过滤。 |
| `token_budget` | 搜索工具、CLI `--token-budget N` | 去重后限制返回行的预估 token 总数。 |
| `related_limit` | 搜索工具、CLI `--related N` | 每条结果附加 0 到 5 条关联事实。默认 0。 |
| `historical` | 搜索工具、CLI `--historical` | 过去状态问题包含已替代事实。 |
| `as_of`、`belief_as_of` | 搜索工具、CLI 标志 | 按指定时间读取事实或当时认知。 |
| `temporal_arm_weight` | 配置 | 可选的时序加分，作用于匹配的事实和会话。默认 `0.0`。 |
| `adaptive_weights` | store 选项、CLI `--adaptive-weights` | 可选的按查询类型调整 RRF 权重，用于实验。 |

### 证据与诊断

`local_memory_search` 工具在 JSON 响应顶层增加四个证据字段，与 `ok`、`mode`、`count`、`results` 和 `untrusted_notice` 并列：

- `evidence_tier`：`supported`、`related`、`none` 或 `unjudged`。
- `abstention_reason`：`no_candidates`、`gate_dropped`、`relative_margin` 或 `evidence_floor`。有结果返回时为 `null`。
- `candidate_count`：参与排序的候选数量。
- `top_signal`：最高融合信号；没有任何结果带分数时为 `null`。它是排序启发值，没有经过概率校准。

CLI `search` 输出不包含这些顶层证据字段。需要这层判定时请使用工具或 `trace`。

启用 `diagnostics=true` 后，每条结果行还会包含：

- `signals`：语义排名、关键词排名、图谱排名、时序匹配，以及 vector、BM25、RRF、anchor、graph、temporal 和 match 分数。
- `evidence`：来源、来源类型（`user`、`agent` 或 `other`）、有效性标记（`valid`、`superseded`、`expired`、`flagged_stale`、`quarantined`、`pinned`）、有效日期、来源 id、`memory_kind`、`provenance_kind`、`source_span_start` 和 `source_span_end`。

重复项在排序后移除。不同事实、否定差异和 pinned 人类规则会保留。

### 记忆类型与生命周期

每个事实都带有 `memory_kind`（`identity`、`knowledge`、`context`、`instruction`）和 `provenance_kind`（`turn`、`document`、`upsert`、`reflect`、`elaboration`、`consolidation`）。预取会在不可信记忆提示头下增加 `Instructions:` 和 `Open questions:` 两部分，`local_memory_profile` 返回结构化 `sections`。超过 `context_ttl_days`（默认 7 天）的活动 `context` 事实会被软过期；可选衰减（`lifecycle_decay_enabled`，默认关闭）按类型乘以重要性。`reconciliation_cross_source_policy` 为 `uncertainty` 时，跨来源冲突不会覆盖其他来源的事实。使用 `hermes local-memory lifecycle --status` 查看，`--expire --yes` 或 `--decay --yes` 执行。

### 时序与变更查询

搜索会把每个查询分类为 `general`、`historical`、`change` 或 `date_range`。时序评分使用 `occurred_at`、`learned_at`、`valid_from` 等日期。非法或超出范围的日期表达会被忽略，不会中断搜索。

当变更查询携带 `historical=true` 或 `include_superseded=true` 时，`search_hybrid` 会通过 `superseded_by` 加入被替代的前序事实，并用 `supersession_of` 标记。作用域、信任、隔离和有害反馈检查仍然生效。

## 评估

仓库带有确定性的评估框架和 fixture。请对临时数据库运行，不要指向线上 Hermes profile。

```bash
python3 evals/recall_fixture.py --db ./local-memory-eval.db
python3 -m core.eval_recall --db ./local-memory-eval.db \
  --cases evals/recall_cases.json --warm-latency --json
```

报告覆盖 recall@1/3/5/10、MRR、nDCG@10、负例通过率、过期命中率、重复率、证据覆盖率、每次召回 token、冷热延迟、数据库大小和峰值内存。用例包括精确标识、语义查询、时序问题、更新、多跳链接、冲突、拒绝回答、遗忘、作用域隔离和跨会话召回。操作示例见 [docs/RECIPES.md](docs/RECIPES.md#7-run-the-recall-evaluation-baseline)。

## 架构

<p align="center">
  <img src="assets/architecture.svg" alt="local-memory 架构：一个 SQLite 文件、带作用域的记忆、本地优先存储、可选 LLM 功能" width="900" />
</p>

<p align="center">
  <img src="assets/pipeline.svg" alt="local-memory 检索流水线：FTS5、可选向量、图谱、证据门控" width="900" />
</p>

一个 SQLite 文件保存带作用域的事实、归档轮次、摘要、可选向量、图谱链接和反馈。Hooks 在进程内调用 provider，有界维护任务运行在进程内 job worker 上，因此没有单独的守护进程或调度器。Schema 当前为 v24。完整内部机制和配置表见 [docs/configuration.md](docs/configuration.md) 与 [docs/OPERATIONS.md](docs/OPERATIONS.md)。

### 架构流程图

```mermaid
flowchart TD
    H[Hermes Agent<br/>Hooks + 7 个默认工具]:::entry --> P[local-memory provider<br/>进程内运行]:::core
    P --> C[捕获轮次和事实<br/>脱敏并解析作用域]:::read
    P --> R[召回和搜索<br/>FTS5 + 可选向量 + 图谱]:::read
    P -.-> W[后台 worker<br/>演化、dream、整合、保留策略]:::opt
    P -. 可选 .-> E[向量端点<br/>BYOK 或本地模型]:::opt
    P -. 可选冷路径 .-> L[Hermes 模型提供商<br/>session_summary_llm 和 llm_extraction]:::opt
    C & R & W --> D[(单个 SQLite 文件<br/>schema v24 · WAL · 0600)]:::core
    R --> G[证据门控与诊断<br/>evidence_tier · abstention_reason · signals 和 evidence]:::result
    R --> B[Token 预算与去重<br/>保留 pinned 规则]:::result
    G & B --> O[结果或提示词上下文]:::result
    T[评估框架<br/>evals/recall_fixture.py + core.eval_recall]:::opt
    T -. 临时数据库 .-> D

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

### 检索流水线流程图

```mermaid
flowchart TD
    Q[输入提示词或搜索]:::entry --> M{入口}:::core
    M -->|提示词预取| T{{简单或为空？}}:::core
    T -->|是| Z[跳过预取]:::opt
    T -->|否| S[解析作用域和历史<br/>分类时序意图]:::core
    M -->|显式搜索| S2[解析作用域<br/>分类时序意图]:::core
    S --> L[词法 · FTS5 + LIKE 回退]:::read
    S --> V[混合 · FTS5 + 向量候选]:::opt
    S2 --> L
    S2 --> V
    L & V --> R[RRF 和锚点排序<br/>自适应权重可选启用]:::core
    R --> A[关联图谱扩展<br/>有界 fact_links 跳数]:::opt
    A --> B[时序加分<br/>temporal_arm_weight 可选启用]:::opt
    B --> C[选择事实<br/>作用域、信任、隔离、反馈]:::read
    C -->|提示词预取| SS[加入相关会话摘要和画像<br/>仅预取]:::read
    C -->|显式搜索| H{变更查询}
    SS --> H
    H -->|include_superseded| P[加入被替代的前序事实<br/>supersession_of]:::read
    H -->|当前状态| F[继续]:::read
    P --> F
    F --> E[证据门控与诊断<br/>evidence_tier · abstention_reason]:::core
    E --> D[去重和 token 预算<br/>保留不同事实和 pinned 规则]:::read
    D -->|没有内容适合| N[不返回上下文]:::opt
    D -->|内容适合| O[预取：注入上下文<br/>搜索：返回事实行]:::result

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

提示词预取会在相关时加入会话摘要和 peer 画像。显式搜索会跳过仅预取的步骤，返回事实行和顶层证据元数据。

## Schema v24

Schema v24 为 `facts` 新增 `memory_kind`、`provenance_kind`、`source_span_start`、`source_span_end` 和 `derived_from`，并为 `observations` 新增 `memory_kind`。已有事实会进行确定性回填：`user_pref` 变为 `instruction`，`builtin-memory` 和 `builtin-import` 变为 `document`，直接 CLI 写入（`cli`、`review-merge`、`restore`、`backfill`、`user`）变为 `upsert`，其余默认 `knowledge` / `turn`。下图展示核心表及部分列；另有 `meta`、`schema_migrations`、`jobs`、`recall_metrics`、`scopes`、`session_scopes`、`workspaces`、`consolidation_runs` 和 `pipeline_runs`。

```mermaid
erDiagram
    SESSION_SUMMARIES ||--o{ EVENTS : "session_id"
    EVENTS ||--o{ OBSERVATIONS : "event_id"
    EVENTS ||--o{ FACTS : "source_event_id"
    FACTS ||--o{ FACT_LINKS : "source_fact_id"
    FACTS ||--o{ FACT_LINKS : "target_fact_id"
    FACTS ||--o| FACT_OUTCOMES : "fact_id"
    FACTS ||--o{ FACT_HISTORY : "fact_id"
    FACTS ||--o{ RETRIEVAL_FEEDBACK : "fact_id"
    FACTS ||--o{ EMBEDDINGS : "owner_id"

    SESSION_SUMMARIES {
        int id PK
        text session_id UK
        text title
        text summary
        int message_count
    }
    EVENTS {
        int id PK
        text session_id FK
        text turn_id
        text role
        text content_hash
        text scope_id
    }
    OBSERVATIONS {
        int id PK
        text session_id
        int event_id FK
        text text
        text type
        text status
        text valid_to
        text memory_kind
        int resolved_fact_id
    }
    FACTS {
        int id PK
        text text
        text category
        real importance
        real trust
        text valid_from
        text valid_to
        int superseded_by
        text trust_tier
        text memory_kind
        text provenance_kind
        int source_span_start
        int source_span_end
        text derived_from
    }
    FACT_LINKS {
        int id PK
        int source_fact_id FK
        int target_fact_id FK
        text relation
        real weight
        text valid_to
    }
    FACT_OUTCOMES {
        int fact_id PK
        text outcome_status
        text verified_by
    }
    FACT_HISTORY {
        int id PK
        int fact_id FK
        text action
        text new_text
    }
    RETRIEVAL_FEEDBACK {
        int id PK
        int fact_id FK
        text query
        text signal
    }
    EMBEDDINGS {
        text owner_type PK
        text owner_id PK
        text model PK
        int dim
        blob vector
    }
```

## 作用域与隔离

| 作用域 | 用途 |
|---|---|
| `global` | 所有项目和会话可见的持久事实。 |
| `project:<slug>` | 项目特定的决策和上下文。 |
| `agent:<name>` | 子 Agent 私有记忆。 |
| `task:<id>` | Cron 或任务私有记忆。 |

读取包含 Global、父项目以及当前 agent 或 task 作用域。写入默认隔离。可用 `hermes local-memory promote-scope <fact-id> --to global` 提升作用域；来源记录保留在 `fact_history`。

## 设计上可检查

<p align="center">
  <img src="assets/tui-preview.svg" alt="local-memory TUI Review Center：冲突、待处理 observation、反馈和过期事实及处理按键" width="900" />
</p>

<p align="center">
  <img src="assets/trace-preview.svg" alt="local-memory trace 输出，显示通道和分数" width="900" />
</p>

使用 `trace`、`preview`、`quality`、`stats`、`health`、`review` 和 7 标签页 TUI 查看通道、分数、门控、冲突、预算和健康状态。`preview` 显示精确的下一轮注入块、各段预算和排除原因。

## 运维

```bash
hermes local-memory search "query" --diagnostics --token-budget 400 --json
hermes local-memory trace "query" --json
hermes local-memory preview "query"
hermes local-memory review --limit 60 --json
hermes local-memory maintain --stale --dry-run
hermes local-memory doctor --json
hermes local-memory tui
```

完整命令参考、TUI 按键、Review 队列、过期事实生命周期、演化任务、会话删除和健康不变量见 [docs/OPERATIONS.md](docs/OPERATIONS.md)。配置键、向量配置、维护触发、保留策略和备份见 [docs/configuration.md](docs/configuration.md)。

## 隐私、安全与披露

- 记忆数据保存在 `~/.hermes/local_memory.db`，除非你导出或配置了向量或 LLM 端点。
- 密钥在存储前会被检测并替换。API 密钥只保存变量名，不保存值。
- 可选的向量调用只把你查询或存储的文本发送到你配置的端点。
- **可选 LLM 功能：**`session_summary_llm` 默认 `true`，会话结束时会把已脱敏并截断的会话文本发送给配置的 Hermes 模型提供商。`llm_extraction` 默认 `false`，启用时会发送已脱敏并截断的轮次文本给模型做结构化 observation 抽取。将任一标志设为 `false` 可避免对应调用。
- **事件保留：**`event_retention_days` 和 `max_events` 默认都是 `0`，即永久保留事件。建议从 `90` 天和 `50000` 条事件开始。两者都无上限时，`doctor` 会给出提示。
- 数据库使用 `0600` 权限、WAL、`PRAGMA secure_delete=ON`，并在持久化前脱敏。没有遥测，也没有远程配置。
- 召回路径不调用 LLM；除显式配置的向量端点外，不发起网络请求。
- 默认工具面保持 7 个工具。可选的 `expose_operator_tools` 会增加只读的 `local_memory_explain`、`local_memory_health` 和 `local_memory_review`，以及会写入反馈的 `local_memory_feedback` 和可写入的 `local_memory_improve`（`dry_run` 默认 `false`）。
- 漏洞请按 [SECURITY.md](SECURITY.md) 私下报告。威胁模型见 [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md)。

## 开发检出安装

使用独立检出目录和虚拟环境，测试不要指向线上 `~/.hermes` profile。

```bash
git clone https://github.com/zahidabdillahdev/local-memory.git
cd local-memory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
ruff check .
python -m unittest discover -s tests
pytest -c tests/pytest.ini tests/
python tui.py --smoke-test
```

## 文档

| 文档 | 内容 |
|---|---|
| [llms.txt](llms.txt) | Agent 安装指导和安全规则。 |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | CLI 和 TUI 参考、维护、Review 队列、过期事实、演化、会话删除、健康检查。 |
| [docs/configuration.md](docs/configuration.md) | 配置键、检索、向量、抽取、保留、备份。 |
| [docs/RECIPES.md](docs/RECIPES.md) | 离线 FTS5、Ollama、BYOK、隔离、Git 同步、评估。 |
| [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) | Hermes、Python、Textual、schema 和平台支持。 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 仓库不变量、必需命令、测试规则。 |
| [CHANGELOG.md](CHANGELOG.md) | 发布历史。 |
| [MANIFESTO.md](MANIFESTO.md) | 设计承诺。 |

## 贡献

1. 阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。
2. 使用临时检出目录和虚拟环境。
3. 运行 `ruff check .`、`python -m unittest discover -s tests`、`pytest -c tests/pytest.ini tests/` 和 `python tui.py --smoke-test`。
4. 面向用户的变更请更新 [CHANGELOG.md](CHANGELOG.md)、[llms.txt](llms.txt) 和相关文档。

## 许可证

MIT。见 [LICENSE](LICENSE)。`local-memory` 免费开源，不需要账号、配额或强制云端依赖。
