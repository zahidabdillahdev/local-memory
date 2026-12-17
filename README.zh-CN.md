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
  <img src="https://img.shields.io/badge/RELEASE-V1.3.0-fabd2f?style=for-the-badge&labelColor=282828" alt="Release v1.3.0" />
  <img src="https://img.shields.io/badge/PYTHON-3.10%2B-d5c4a1?style=for-the-badge&labelColor=282828" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/STORAGE-SQLITE-504945?style=for-the-badge&labelColor=282828" alt="SQLite" />
  <img src="https://img.shields.io/badge/LICENSE-MIT-d5c4a1?style=for-the-badge&labelColor=282828" alt="MIT License" />
</p>

<p align="center">
  <a href="#快速安装hermes-用户">快速安装</a> ·
  <a href="#开发检出安装">开发安装</a> ·
  <a href="#十秒钟选择运行模式">运行模式</a> ·
  <a href="#架构">架构</a> ·
  <a href="#检索流水线">流水线</a> ·
  <a href="#cli-与-tui-参考">CLI 与 TUI</a> ·
  <a href="#删除会话">删除会话</a> ·
  <a href="#隐私安全与披露">安全</a>
</p>

**免费开源（MIT）。没有云端锁定，也没有配额和遥测。**

`local-memory` 是 [Hermes Agent](https://github.com/NousResearch/hermes-agent)
的本地优先持久记忆插件。仅一个 SQLite 文件即可保存持久事实、脱敏后的会话轮次、
会话摘要、可选向量、图谱边和检索反馈。召回路径确定且可审计，热路径上不调用 LLM。
本地存储不需要云账号、向量数据库、后台守护进程或模型下载；可选的冷路径 LLM
功能只在启用时使用配置好的 Hermes 模型提供商（见下方披露）。

它面向希望让 Agent 记住信息、又不想把记忆交给厂商的用户。你拥有这个文件，每个
结果都可以追溯，每次写入都会经过重复、冲突和隔离检查。

- **默认 7 个 Agent 工具**：搜索、添加、更新、删除、结果反馈、会话、事件。默认工具面保持在 7 个。
- **冷启动 <100 ms**：在本代码库实测，全新进程召回约 88 ms，`doctor` 约 61 ms；默认 FTS5
  路径不会导入 `torch`、`numpy`、`rich` 或 `textual`，只有在启用语义召回做向量打分时，
  NumPy 才会按需加载。
- **轻量默认安装**：基础安装只声明 `textual`、`rich` 和 `numpy`；PyTorch、Transformers、
  Sentence-Transformers 通过可选 `local-embeddings` extra 安装，因此仅 FTS5 或 BYOK 安装
  不会下载本地向量栈。
- **设计上可检查**：`trace`、`preview`、`quality`、`stats` 与 7 标签页 TUI 展示检索通道、分数、
  过滤条件、冲突和健康状态。
- **可移植**：JSONL/Markdown 导出与幂等导入，适合 Git 和 dotfiles 同步。

## 使用 AI Agent 安装？

把 Agent 指向机器可读的安装说明。其中包含模式选择、确切的非交互命令、验证流程、
`doctor` 输出排查树以及 Agent 安全规则。可直接复制以下提示词：

> 阅读
> https://raw.githubusercontent.com/zahidabdillahdev/local-memory/main/llms.txt
> 并按照说明为我的 Hermes Agent 安装、配置并验证 local-memory。除非我明确要求语义召回，
> 否则优先使用零下载的 FTS5 模式。

- [llms.txt](llms.txt)：Agent 安装指导，涵盖模式、命令、验证、排错与安全。
- [CONTRIBUTING.md](CONTRIBUTING.md)：仓库不变量及编码 Agent 所需命令。
- [docs/RECIPES.md](docs/RECIPES.md)：离线 FTS5、Ollama、BYOK 云服务、子 Agent/定时任务
  隔离和 Git/dotfiles 同步的可复制配方。

## 快速安装（Hermes 用户）

**要求：** Hermes Agent `>=0.21.6`。插件使用 Python 3.10+；运行时由 Hermes 管理。

```bash
# 1. 从公开仓库安装插件
hermes plugins install https://github.com/zahidabdillahdev/local-memory

# 2. 使用零下载默认模式：FTS5 + 时序 + 图谱
hermes local-memory setup --embedding=fts-only --yes

# 3. 验证：全新安装应报告 0 fail
hermes local-memory doctor --json
hermes local-memory stats --json
hermes local-memory status --json
```

`doctor --json` 应报告 `status: ok`（全新的 home 中首次数据库尚不存在时可能为
`warn`；本地向量缓存存在但后端不可导入时可能为 `degraded`），
且 **0 个失败项**。切换模式不会重写已有事实；只有新向量会使用新后端。

默认安装保持轻量：Hermes 只安装插件声明的基础依赖（`textual`、`rich` 和 `numpy`）。
本地 Hugging Face 向量属于可选 extra，仅在明确选择时才会额外安装。

### 可选：使用自己的密钥进行语义召回（BYOK）

BYOK 支持任何 OpenAI 兼容的 `/v1/embeddings` 端点。预设会填充 base URL、建议模型和
密钥环境变量名；密钥由 Hermes 的 profile 感知 secret scope
（`agent.secret_scope.get_secret`）解析。插件本身不读取 `.env` 文件或裸环境变量，
密钥绝不会写入配置文件。

```bash
export OPENROUTER_API_KEY="..."   # 或你所用服务商的环境变量
hermes local-memory setup --embedding=openai-compatible --preset=openrouter --yes
hermes local-memory doctor --json
hermes local-memory stats --json
```

如果端点不可达、超时或没有密钥，召回会自动回退到 FTS5 + 时序 + 图谱，`trace` 和
`quality` 会报告确切原因。向量维度带指纹校验：更换模型是安全的，维度不匹配时会提示
运行 `hermes local-memory reindex --force`，同时保留事实、历史和链接。

### 可选：本地 Hugging Face 向量

本模式需要可选 `local-embeddings` extra；默认安装和 Hermes 插件启用不会安装
PyTorch、Transformers 或 Sentence-Transformers。选择本地向量前，请在运行插件的
Python 环境中安装该 extra：

```bash
# 从检出目录 / 自管环境
python -m pip install -e ".[local-embeddings]"

# 或已安装的发行包
python -m pip install "hermes-local-memory[local-embeddings]"
```

Hermes 托管安装只准备插件声明的基础依赖，插件管理器不会选择插件专属 extra。
因此本地向量需要由运行 Hermes 的 Python 环境提供这组可选依赖（例如自管部署），
否则请使用 FTS5/BYOK。`doctor` 和 `setup` 只报告缺失的可选包，不会自动安装；
FTS5/BYOK 模式在没有它们时仍可正常使用。

```bash
hermes local-memory setup --embedding=huggingface \
  --model=BAAI/bge-small-en-v1.5 --dimensions=384 --dtype=float32 --yes
hermes local-memory reindex --force
```

## 开发检出安装

使用独立检出目录和虚拟环境；测试绝不要指向真实的 `~/.hermes` 配置。

```bash
# 1. 克隆
git clone https://github.com/zahidabdillahdev/local-memory.git
cd local-memory

# 2. 创建开发环境
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
# 可选本地向量栈：python -m pip install -e ".[dev,local-embeddings]"

# 3. 运行与 CI 相同的检查
ruff check .
python -m unittest discover -s tests
pytest -c tests/pytest.ini tests/
python tui.py --smoke-test

# 4. 可选：从检出目录验证插件
hermes plugins validate /path/to/local-memory --json
```

所有测试都使用临时目录和临时 `HERMES_HOME`，不会接触真实配置数据库。

## 十秒钟选择运行模式

| 模式 | 下载量 | API 密钥 | 可离线 | 最适合 |
|---|---|---|---|---|
| **零下载**<br/>FTS5 + 时序 + 图谱 | 0 MB | 无 | ✅ 100% | 默认模式：快速、私密的词法 + 图谱召回，零配置。 |
| **BYOK OpenAI 兼容**<br/>`/v1/embeddings` | 0 MB | 你的服务商密钥 | ❌（需要端点） | 使用 OpenRouter、OpenAI、Gemini、Voyage、Cohere、Jina、Mistral、Together 或本地 Ollama 的语义召回；也支持任何 OpenAI 兼容端点。 |
| **本地离线向量**<br/>可选 Hugging Face 模型 | 可选 `local-embeddings` extra + 模型下载 | 无 | ✅ 100% | 词法召回不够时的完全离线语义搜索。 |

`none` 表示仅 FTS5：完全不会调用 embedding 端点。随时可用
`hermes local-memory setup` 切换模式；已有事实和历史保持不变。

## 架构

<p align="center">
  <img src="assets/architecture.svg" alt="local-memory 架构：一个 SQLite 文件、作用域记忆、本地优先存储、可选 LLM 功能" width="900" />
</p>

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    curve: bumpY
    nodeSpacing: 26
    rankSpacing: 32
    wrappingWidth: 270
---
flowchart TD
    H["Hermes Agent<br/>Hooks + 7 个默认工具"]:::entry --> P["local-memory<br/>进程内 provider"]:::core
    P --> W["捕获轮次<br/>归档事件并应用规则"]:::read
    P --> M["记忆工具<br/>读写作用域内事实"]:::read
    P -.-> J["后台 worker<br/>排队抽取与维护"]:::opt
    W & M & J --> D[("单个 SQLite 文件<br/>WAL · 0600 · schema v22")]:::core
    D --> R["在作用域内读取<br/>Global · project · agent · task"]:::read
    R --> A["自动预取<br/>事实、会话与画像"]:::read
    R --> S["local_memory_search<br/>词法或混合事实搜索"]:::read
    A --> C["提示上下文<br/>受字符预算限制"]:::result
    S --> E["结果与证据层级<br/>无匹配时说明原因"]:::result

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

插件没有守护进程，也没有后台服务。Hook 在进程内调用；所有持久状态只有一个带 WAL
和 `0600` 权限的 SQLite 文件。只有你配置了 embedding 时才产生外部 HTTP 请求。

### 检索流水线

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    curve: bumpY
    nodeSpacing: 26
    rankSpacing: 32
    wrappingWidth: 270
---
flowchart TD
    Q["收到的提示"]:::entry --> T{{"无意义或为空?"}}:::core
    T -->|"是"| Z["跳过预取"]:::opt
    T -->|"否"| S["解析作用域与历史<br/>如已启用则尝试本地或 BYOK 向量"]:::core
    S --> L["词法 · 无查询向量<br/>FTS5 加 LIKE 回退"]:::read
    S --> V["混合 · 有查询向量<br/>FTS5 + 向量候选"]:::opt
    V --> F["RRF 与锚点排序<br/>应用信号过滤"]:::opt
    F --> G["可选图谱扩展<br/>应用相对余量"]:::opt
    L & G --> A["选择事实<br/>检查历史、信任与镜像"]:::read
    S --> U["查找会话摘要<br/>相关时加载画像"]:::read
    A & U --> K{{"有事实、会话或画像吗?"}}:::core
    K -->|"否"| N["不返回上下文"]:::opt
    K -->|"是"| B["加入 pinned 与链接事实<br/>去重并适配预算"]:::read
    B -->|"没有内容能装下"| N
    B -->|"内容能装下"| C["注入上下文<br/>画像、事实与会话证据"]:::result

    classDef entry fill:#fabd2f,stroke:#282828,color:#282828,font-weight:bold
    classDef core fill:#282828,stroke:#fabd2f,color:#fabd2f,stroke-width:2px
    classDef read fill:#3c3836,stroke:#83a598,color:#ebdbb2,stroke-width:2px
    classDef opt fill:#282828,stroke:#d3869b,color:#d3869b,stroke-width:2px
    classDef result fill:#b8bb26,stroke:#282828,color:#282828,font-weight:bold
    linkStyle default stroke:#a89984,stroke-width:2px
```

<p align="center">
  <img src="assets/pipeline.svg" alt="local-memory 检索流水线：FTS5、可选向量、图谱、证据过滤" width="900" />
</p>

更多内部细节见 [docs/RECIPES.md](docs/RECIPES.md)、[docs/configuration.md](docs/configuration.md)
和 [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)。

## 证据层级与放弃回答

`search_hybrid` 与 `local_memory_search` 工具会返回基于检索阶段已计算信号的、确定性的
附加元数据：

| 字段 | 取值 | 含义 |
|---|---|---|
| `evidence_tier` | `supported` | 有结果，且最高融合信号足以支持该回答。 |
|  | `related` | 有结果但证据较弱；应作为相关上下文，而非高置信回答。 |
|  | `none` | 没有任何结果通过过滤；查看 `abstention_reason`。 |
|  | `unjudged` | 查询为空或仅用于加载上下文；未做出证据判断。 |
| `abstention_reason` | `no_candidates` | 查询词没有匹配到任何候选。 |
|  | `gate_dropped` | 有候选，但全部被信任、反馈或分数阈值过滤。 |
|  | `relative_margin` | 候选因落后于更强结果而被相对余量裁剪。 |
|  | `evidence_floor` | 看到了候选，但没有任何候选达到证据下限。 |
| `candidate_count` | 整数 | 最终过滤前考虑的候选数。 |
| `top_signal` | 浮点数或 null | 返回结果中最高的融合排序信号。**这是启发式排序信号，不是校准后的概率。** |

这些字段都是附加字段：既有结果键和 7 个工具 schema 均不改变。`trace` 展示底层通道和
过滤决策；`quality` 汇总空结果、过滤、回退和延迟统计。

## BYOK 向量预设

`hermes local-memory setup --embedding=openai-compatible --preset=<名称>` 会填充已知端点、
建议模型和密钥变量名。显式传入的值始终优先；密钥由 Hermes 的 profile 感知 secret
scope 解析，不会写入配置文件。

| 预设 | 端点 | 建议模型 | 密钥环境变量 |
|---|---|---|---|
| `openrouter` | `https://openrouter.ai/api/v1` | `openai/text-embedding-3-small` | `OPENROUTER_API_KEY` |
| `openai` | `https://api.openai.com/v1` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-embedding-001` | `GEMINI_API_KEY` |
| `voyage` | `https://api.voyageai.com/v1` | `voyage-3.5` | `VOYAGE_API_KEY` |
| `cohere` | `https://api.cohere.ai/compatibility/v1` | `embed-v4.0` | `COHERE_API_KEY` |
| `jina` | `https://api.jina.ai/v1` | `jina-embeddings-v3` | `JINA_API_KEY` |
| `mistral` | `https://api.mistral.ai/v1` | `mistral-embed` | `MISTRAL_API_KEY` |
| `together` | `https://api.together.xyz/v1` | `BAAI/bge-large-en-v1.5` | `TOGETHER_API_KEY` |
| `ollama` | `http://127.0.0.1:11434/v1` | `nomic-embed-text` | *（无需密钥）* |

`--embedding=none` 选择离线 FTS5。Fireworks、LM Studio、自定义 OpenAI 兼容端点以及旧版
BytePlus ModelArk 路径仍可通过同一套 setup/config 接口使用，但不作为主要引导路径。

## 作用域与隔离

| 作用域 | 用途 |
|---|---|
| `global` | 对每个项目和会话都可见的持久事实。 |
| `project:<slug>` | 项目特定的决策和上下文。 |
| `agent:<name>` | 子 Agent 私有记忆。 |
| `task:<id>` | 定时任务/计划任务私有记忆。 |

读取会继承 Global + 父项目 + 当前 agent/task 作用域；写入默认保持隔离。使用
`hermes local-memory promote-scope <fact-id> --to global`（或 `project:<slug>`）提升有用
的作用域事实；来源信息保留在 `fact_history` 中。

## 设计上可检查

TUI 和 trace 输出由带种子数据的演示数据库通过无头方式生成，使用真实组件与渲染路径。

<p align="center">
  <img src="assets/tui-preview.svg" alt="local-memory TUI Review Center：冲突、待处理观察、反馈和过期事实" width="900" />
</p>

<p align="center">
  <img src="assets/trace-preview.svg" alt="local-memory trace 输出，包含通道与分数" width="900" />
</p>

## CLI 与 TUI 参考

| 命令 | 功能 |
|---|---|
| `doctor [--json] [--fix] [--fix-orphans]` | 只读诊断；检查外键/孤立 chunk、向量后端与发布元数据。`--fix` 修复权限/校验和/侧表；`--fix-orphans` 显式清理孤立 `event_chunks`。 |
| `stats [--json]` | 存储/schema 大小、记忆构成、作用域、向量覆盖率、反馈、最常召回事实，以及只读健康不变量；`--json` 包含顶层 `evolution` 计数。 |
| `compact [--dry-run] [--vacuum] [--json]` | 清理孤立向量、优化 FTS5、checkpoint WAL、`PRAGMA optimize`，可选 `VACUUM`。 |
| `maintain [--jobs] [--events] [--provenance] [--observations] [--resolve-exact-duplicates] [--stale] [--by ACTOR] [--reason TEXT] [--links-backfill] [--limit N] [--drift-audit] [--dry-run] [--yes] [--json]` | 预览（默认）或执行显式保留/清理：裁剪已完成 job、按时间或上限裁剪事件（保留会话摘要）、清理目标行已被清除的来源引用、重新校验待处理观察的冲突标注（仅清除过期目标）、可选地解析完全重复观察（`--observations --resolve-exact-duplicates`）、以 dry-run 预览或软归档过期事实（`--stale`，跳过 pinned 事实；`--by`/`--reason` 指定审计操作者与原因）、幂等回填仅 FTS 的演化链接，并运行只读版本/schema 漂移审计。`--by`/`--reason` 仅适用于 `--stale` 或 `--observations --resolve-exact-duplicates`。 |
| `session list\|show\|purge` | 列出/检查归档会话。`purge` 默认只读 dry-run；`--yes` 执行硬删除，`--include-facts` 同时删除来自或引用该会话的事实，`--json` 报告每张受影响表的计数。 |
| `trace <query> [--json]` | 各通道分数、过滤决策、回退/embedding 状态。 |
| `preview [query] [--scope SCOPE] [--budget CHARS] [--session ID] [--historical] [--json] [--raw]` | 只读、按终端宽度换行的下一轮精确 prefetch 预览，含分区预算条、历史门、活动/退休计数、排除与省略原因。空查询预览基线 Profile + Pinned；`--raw` 输出发送给 LLM 的逐字块。 |
| `quality [--json]` | 召回质量指标、当前模式的采样/延迟/冷热指标、历史回退率、反馈计数、事实层面的未结冲突，以及待处理观察冲突。 |
| `review [--limit N] [--facts-limit N] [--max-pairs N] [--json]` | 只读 Review Center 队列：带确定性 triage 分组的待处理观察/学习项、冲突对、有害反馈和过期事实。`--limit` 最多 5000 条（默认 60），`--facts-limit` 最多 2000；冲突对审计有自动上限，也可用 `--max-pairs` 显式截断。`--merge ITEM_ID --text-file PATH` 预览（默认）或配合 `--yes` 原子地把待处理观察合并成一个新事实并替代其目标；操作者记为 `cli-review`。 |
| `backup [--force] [--list] [--verify [FILE]] [--restore FILE] [--to PATH\|--replace] [--dry-run] [--yes]` | 创建、列出、校验或恢复经校验的 SQLite 备份。恢复默认是 dry-run；`--replace` 需要 `--yes` 且会先生成经校验的安全备份。 |
| `search <query> [--related N] [--json]` | 支持作用域、时间过滤和证据元数据的混合搜索。`--related N` 为每条命中附加 0 到 5 条受限的关联事实（可选；默认 0）。 |
| `export [--format jsonl\|markdown] [--output PATH] [--redact-secrets] [--redact-pii]` | 确定性的 0600 导出，适合 Git/dotfiles 同步。`--redact-pii` 只在导出输出和日志中掩码个人标识，绝不改写数据库。 |
| `import PATH [--dry-run] [--conflict-policy POLICY]` | 幂等 JSONL 导入，冲突策略显式可控（`skip`、`stage`、`overwrite`；默认 `stage`）。 |
| `tui` | 7 标签页终端界面：Review、Facts、Sessions、Pending、Health、Trash、Context Preview。 |
| `setup [--embedding ...] [--preset ...]` | 配置 FTS5/BYOK/本地向量模式。 |
| `scopes`、`promote-scope`、`list`、`reindex`、`forget`、`restore` | 运维工作流。 |

TUI 打开时位于 Facts，共有 7 个编号标签页：`1` Review、`2` Facts、`3` Sessions、
`4` Pending、`5` Health、`6` Trash、`7` Context Preview。使用方向键移动，`/` 搜索，
`?` 打开帮助，`q` 退出。在 Review 中，`k`/`K` 保留左侧/右侧事实，`b` 标记两者有效，
`A` 归档过期或有害事实，`a`/`x` 批准或拒绝待处理观察。在 Context 标签页输入查询后
按 Enter（或 `ctrl+r`）渲染下一轮精确 prefetch 块、预算条、历史门和选择/排除原因；
预算字段默认取 `prefetch_char_limit`，可按次预览修改。Review 详情面板会展示 triage
元数据与完全重复目标，Health 标签页包含后台演化作业、链接、历史与最新活动的
`Evolution` 区块。Review 与 Pending 标签页保留显式 200 行渲染上限；更大队列请使用
CLI `review --limit N`。

### Review 队列完整性与完全重复清理

`hermes local-memory review --limit N` 最多返回 5000 条队列项（默认 60）。例如队列里有
235 条待处理观察时，使用 `--limit 500` 可以完整返回。`--facts-limit` 仍以 2000 为上限，
冲突对审计保留自动上限，也可以用 `--max-pairs` 显式截断。`review --json` 增加顶层
`limits` 区块（`item_limit`、`requested_item_limit`、`item_limit_capped`、
`max_item_limit`、`facts_limit`、`requested_facts_limit`、`max_facts_limit`、
`facts_limit_capped`），`coverage.partial` 继续报告任何未完成的扫描或呈现，人类可读
输出会在请求的上限被截断时给出提示。TUI 仍保留显式的 200 行渲染上限。

Review 输出包含由 `revalidate_observation_conflicts` 得出的确定性 `triage` 分组：
`stale_annotation`、`exact_duplicate`、`annotated_conflict_candidate` 和
`unannotated_pending_observation`。分组遵守 peer/workspace/scope 过滤，并划分扫描到的
每条待处理观察；未标注观察如果规范化文本与自身边界内的活跃事实完全一致，就属于完全
重复。过期标注与完全重复的重叠会记在 `overlap` 中，完全重复清理资格也包含这部分重叠。
待处理观察项会带上 `triage_group`、`classification`、`cleanup_eligible` 与
`duplicate_fact_id`，如果存在完全重复，人类可读输出会打印 triage 行和清理提示。候选
triage 最多扫描最新的 5000 条观察，达到上限时会报告 `partial`；Review 的条目上限和
清理资格分别报告。

完全重复的观察可以通过显式选择性清理来解析：

```bash
hermes local-memory maintain --observations --resolve-exact-duplicates --dry-run
hermes local-memory maintain --observations --resolve-exact-duplicates --yes \
  --by operator --reason "cleaned duplicate candidates"
```

默认是 dry-run，只有 `--yes` 才会修改，且 `--dry-run` 优先于 `--yes`；使用
`--resolve-exact-duplicates` 时必须同时指定 `--observations`，否则以退出码 2 结束。
执行时只解析观察自身 peer/workspace/scope 边界内、规范化文本与活跃事实完全一致的候选：
状态变为 `resolved`，`resolved_fact_id` 指向该活跃事实，`resolved_by`、
`resolution_reason` 与 `resolved_at` 记录操作者（默认 `cli-maintain`）和原因（自定义
`--reason` 会与追加的活跃事实 id 一起保留，形式为
`exact duplicate of active fact #<id>`）。它不会创建、替代、修改或删除事实，不会批准
或拒绝观察，不会写入冲突解决记录，并会清除已解析重复项上的冲突标注。既有的过期标注
清理行为保持不变：不带新标志的 `maintain --observations --yes` 仍只清理过期标注；同时
请求两者时，两套清理会一起运行。observations 动作会报告 `duplicate_cleanup` 与
`resolved_duplicates`，人类可读输出显示符合条件数、已解析数和操作者。

### 过期事实生命周期

dream、review 与 `maintain --stale` 共用 `core/stale.py` 中的一套确定性过期判定：
事实类别不属于 `user_pref`、`decision`、`outcome`，`recall_count` 为 `0`，距
`created_at` 至少 180 天，且 `importance` 低于 `0.35`。pinned 事实不会被过期归档流程
归档：review 仍会把 pinned 的过期事实列为 stale 项，但只提供 `inspect` 动作；dream 的
只读过期候选中不包含 pinned 事实。新的过期归档流程不会由 dream、review 加载、后台任务
或启动自动触发；仅当显式执行 `maintain --stale --yes` 时才会软归档事实。

默认先预览；dry-run 是默认行为，且 `--dry-run` 优先于 `--yes`：

```bash
hermes local-memory maintain --stale --dry-run
hermes local-memory maintain --stale --dry-run --json
```

每次扫描最多 5000 条活跃事实（按 id 从小到大），并明确报告 `facts_scanned`、
`facts_total` 与 `partial`；如果扫描受限，`partial` 会把它标出来。符合条件的活跃事实会列出短原因（从未被召回、
年龄、importance）；人类可读输出包含扫描覆盖、符合条件与已归档数量、跳过原因计数
（可读标签）、pinned 事实 id、逐条符合条件事实，以及 `partial` 标记；dry-run 以
标准 `dry run` 页脚结束。其余事实通过
`skipped_counts` 与 `skipped_ids_by_reason` 按 `pinned`、`protected_category`、
`too_young`、`recalled`、`importance_too_high` 分组，阈值为 180 天 / 0.35。JSON 报告
位于 `actions.stale`，包含 `ok`、`thresholds`、`scan_limit`、`eligible`、
`eligible_ids`、`eligible_count`、`skipped`、`skipped_counts`、`skipped_total`、
`skipped_ids_by_reason`、`archived`、`archived_ids`、`archived_count`、
`skipped_at_apply`、`errors`、`actor`、`reason`、`would_archive` 以及
`dry_run`/`apply`/`applied`/`read_only`。

显式确认归档：

```bash
hermes local-memory maintain --stale --yes
hermes local-memory maintain --stale --yes --by operator --reason "quarterly cleanup"
```

执行时会在存储锁和 `BEGIN IMMEDIATE` 事务内逐条重新校验资格，扫描后已不再符合条件的
事实会记入 `skipped_at_apply`。只有符合条件且非 pinned 的事实会通过现有软遗忘路径
（`forget_fact(hard=False, allow_pinned_override=False)`）归档：设置 `valid_to`
（不硬删除，仍可恢复）、删除事实向量，并在 `fact_history` 中记录
`action="forget"` 以及 `actor`（默认 `cli-maintain`）和 `reason`（默认
`stale archive`，自定义 `--reason` 会记录在元数据中）。不符合条件的事实保持不变，
重复执行幂等，schema 仍为 v22。执行归档时，人类可读输出还会列出已归档 id，并将
扫描后发生变化而跳过的事实打印为 `stale changed #<id>:<reason>`。归档后可用
`hermes local-memory restore <fact_id>` 恢复：事实回到活跃状态，记录 `restore` 历史，
并在配置了 embedder 时刷新其向量
（`embedding_queued`；未配置 embedder 时报告 `needs_embedding: true`）。

不传 `--stale` 时，`maintain` 的既有行为不变。`--by`/`--reason` 只用于 `--stale`
或既有的 `--observations --resolve-exact-duplicates`；否则以退出码 2 结束。

### 写入后演化覆盖与可观测性

provider、CLI 与核心层的事实创建/替代写入路径共用同一个后台入队助手
`core/evolution.py: enqueue_fact_evolution`。它遵循 `proactive_evolution_enabled`
（默认 `true`），只为活跃、非 pinned 且未被隔离的新事实入队一个 `evolve_fact` 作业，
保持 payload 为 `{fact_id, source_session_id, scope}`，并保持演化在后台执行：写入路径
不会在行内生成演化链接，作业处理器仍会跳过 pinned、已退休或已隔离的事实。入队失败只记录
警告并返回 `False`，已经提交的事实写入不会失败。覆盖范围包括 provider 的 add/update、
record-outcome、自动捕获、内置 `MEMORY.md` 添加/替换、抽取与 Mem0 决策、批准流程，
CLI 的 `add`、`record-outcome`、`resolve` 学习提升、`approve`、`import-builtin`、
`review --merge --yes`、`import`，以及核心层的 outcome、learning、merge 与 import 助手。
重复项、空操作、dry-run、只读命令、被拒绝/待处理/被隔离观察、已退休的导入事实、pinned
事实、review keep/coexist、consolidation 矛盾替代（退役较旧事实、保留既有胜者）、
restore/unsupersede，以及显式
`maintain --links-backfill` 都不会入队新作业；不会自动回填旧事实的演化。
`import --json` 与已应用的 `review --merge --yes --json` 结果会附带
`evolution_queued` 计数。

TUI 中的 `proactive_evolution_enabled` 控制添加、编辑、批准观察、会话学习提升和 Review
操作。使用默认值或 `true` 时，每个新的活跃事实入队一个演化作业；设为 `false` 时不会
入队。pinned 事实始终跳过。Review 详情面板在存在时显示 triage 元数据与完全重复目标；
Health 面板新增 `Evolution` 区块，展示 `evolve_fact` 作业计数、链接总数、
`facts_with_history` 和最新时间戳，缺失值显示为 `-`。原有 Review 操作、按键、空/部分
覆盖状态、健康行、缓存行为与 200 行上限保持不变。

演化健康检查是只读的，不新增 schema 或配置键（schema 仍为 v22）：

```bash
hermes local-memory stats --json    # 顶层 evolution
hermes local-memory health --json   # evolution + job_health.evolve_fact
```

`evolution` 包含 `jobs`（`evolve_fact` 的 `{queued, running, done, failed}`）、
`links_by_relation`（活跃 `origin="evolution"` 链接按关系计数，始终包含 `related`、
`refines`、`supports`、`mitigates`）、`facts_with_history`
（`fact_history.action="evolve"` 的去重事实 id 数）、`latest_at`（历史记录与已完成
`done` 作业时间戳中的最新值；没有则为 `null`），以及 `latest_history_at` /
`latest_job_finished_at`。`local_memory_stats`（向后兼容处理器）与可选的
`local_memory_health` operator 工具也包含 `evolution`，`local_memory_stats` 还包含
`job_health.evolve_fact`。既有键和人类可读输出保持不变。

## 删除会话

删除前先检查归档内容：

```bash
hermes local-memory session list
hermes local-memory session show <session_id>
```

`session purge` 默认是只读 dry-run，会报告所有受影响表的行数并直接退出，不写入数据库：

```bash
hermes local-memory session purge <session_id>
hermes local-memory session purge <session_id> --json
```

添加 `--yes` 才会执行删除，移除该会话的 events、event chunks、summary、observations、
session scopes、learnings、learning watermarks、会话关联 jobs、embeddings 及匹配的 FTS 行：

```bash
hermes local-memory session purge <session_id> --yes
```

默认保留持久事实。`--include-facts` 还会删除来自该会话、或通过
`session_learnings.fact_id` 关联的事实，以及它们的历史、链接、结果、向量、FTS 行和
retrieval feedback：

```bash
hermes local-memory session purge <session_id> --yes --include-facts
```

`recall_metrics` 行会保留：它们只包含查询哈希、长度、耗时、计数和模式，不包含原始查询文本
或会话标识。`retrieval_feedback` 没有会话标识，只会在 `--include-facts` 删除相关事实时
一并清理。大量删除后运行 `hermes local-memory compact` 回收磁盘空间。

### 删除会话故障排查

Hermes Desktop 生命周期守卫等宿主会扫描命令和引用脚本中的数据库路径。请使用官方
`hermes local-memory session ...` 命令，不要在临时 Python heredoc 或一次性脚本中直接
打开 `local_memory.db`。官方 CLI 会解析当前 profile、默认 dry-run，并保留可审计的操作记录。

### `stats` 健康不变量

`hermes local-memory stats` 在 JSON 和人类可读输出中包含快速、只读的 `health` 段：

- `orphaned_embeddings`：所属事实已不存在的向量行（由 `compact` 修复）。
- `dangling_links`：指向缺失或非活跃事实的活跃图谱边。
- `duplicate_active_facts`：同一作用域内规范化文本完全相同的活跃事实。
- `fts_row_mismatch`：事实行数与 FTS5 索引文档数的差值。
- `dangling_source_events`、`dangling_observation_facts`、`dangling_observation_events`：目标事件/事实已被清除的来源引用；可用 `maintain --provenance --dry-run` 预览清理。
- `healthy`：以上全部计数都为 0 时才为 true。

## 安全与性能保证

- **单文件、`0600`：** SQLite WAL、`PRAGMA secure_delete=ON`，持久化前脱敏。
- **零遥测：** 无分析、远程配置、账号或任何 phone-home 行为。
- **零 LLM 热路径：** 召回不调用 LLM，也不发起网络请求（明确配置的 embedding 端点除外）。
- **可选 LLM 冷路径：** 会话摘要默认使用配置好的 Hermes 模型提供商（`session_summary_llm: true`）；LLM 提取默认关闭（`llm_extraction: false`）。两者都设为 `false` 可完全避免 LLM 调用。
- **默认 7 个 Agent 工具：** 不新增默认 LLM 工具或上下文开销；运维能力留在 CLI/TUI。
- **轻量导入：** 插件、记忆或状态路径不导入重型 ML/TUI 库，默认 FTS5 召回路径同样不导入；
  只有人类可读的 Rich CLI 渲染会延迟加载 Rich，NumPy 只在语义召回做向量打分时加载。
- **冷启动 <100 ms：** 近期 QC 在本代码库实测，全新进程召回约 88 ms，`doctor` 约 61 ms；单 SQLite 文件，无守护进程。
- **可移植：** 提交文件中不包含厂商身份、绝对路径或基准数据。

## 隐私、安全与披露

- 除非你导出或配置 embedding / LLM 端点，记忆数据保留在 `~/.hermes/local_memory.db`。
- 存储前会检测并替换密钥；API key 绝不会写入 `local_memory.json`。
- 可选的 embedding 调用只会把你查询/存储的文本发送到你配置的端点。
- **可选 LLM 功能：** `session_summary_llm`（默认 `true`）会在会话结束时把脱敏/限长的会话记录发送给配置好的 Hermes 模型提供商；`llm_extraction`（默认 `false`）会把脱敏/限长的单轮文本发送给模型做结构化提取。把任一开关设为 `false` 即可避免对应调用。
- **事件保留：** `event_retention_days` 与 `max_events` 默认都是 `0`，即永久保留事件。推荐值为 `90` 天和 `50000` 条；两者都为无界时 `doctor` 会给出提示。
- 没有后台上传、分析或远程配置。
- 安全策略与威胁模型：[SECURITY.md](SECURITY.md)、[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md)。
- 按 [SECURITY.md](SECURITY.md) 私下报告漏洞；不要在 issue 中包含真实密钥或记忆内容。

## 贡献

1. 阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 了解仓库不变量、必需命令和测试规则。
2. 使用临时检出/虚拟环境；绝不要让测试指向 `~/.hermes`。
3. 运行 `ruff check .`、`python -m unittest discover -s tests`、`pytest -c tests/pytest.ini tests/`
   和 `python tui.py --smoke-test`。
4. 发布/打包变更还需运行 `python -m build`，并做干净虚拟环境的 wheel 安装冒烟测试。
5. 面向用户的变更请同步更新 [CHANGELOG.md](CHANGELOG.md)、[llms.txt](llms.txt) 和相关文档。

贡献者安装说明：[CONTRIBUTING.md](CONTRIBUTING.md)。兼容性：[docs/COMPATIBILITY.md](docs/COMPATIBILITY.md)。
配置：[docs/configuration.md](docs/configuration.md)。

## 许可证

MIT。见 [LICENSE](LICENSE)。`local-memory` 免费开源，不需要账号、配额或强制云依赖。
