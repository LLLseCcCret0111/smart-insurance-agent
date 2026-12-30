# Smart Insurance Agent

面向保险咨询场景的智能顾问系统。项目将保险产品浏览、条款问答、需求收集、候选方案初筛和用户确认保存接入同一套对话流程，支持多轮会话与流式响应。

## 核心功能

- **保险商城**　展示保险产品，支持按险种浏览及查询候选产品。
- **智能顾问**　基于 LangGraph 编排意图识别、画像补全、条款问答、产品对比、方案推荐与确认流程。
- **条款问答**　使用 MinerU 解析 PDF，按章节组织父子块，基于 Milvus 支持向量、BM25、混合检索与重排，返回章节来源。
- **会话管理**　通过 PostgreSQL Checkpoint 保存图状态，对较早对话生成摘要，保留近期消息与结构化画像。
- **方案管理**　根据险种和最低保费初筛候选，用户确认后在事务内保存方案，通过幂等键处理重复提交。
- **评测与追踪**　支持 JSONL 离线评测及 LangGraph 在线评测，统计分类、检索和延迟指标，通过请求编号关联日志。
- **后台入库**　通过 PostgreSQL 任务队列和独立工作进程处理条款解析、切分、索引与版本发布。

## 技术栈

| 模块 | 技术 |
| --- | --- |
| 前端 | React、TypeScript、Vite、Ant Design |
| 后端 | Python、FastAPI、SQLAlchemy、Pydantic、SSE |
| Agent | LangChain、LangGraph、DeepSeek |
| 数据与检索 | PostgreSQL、Milvus、MinerU |
| 工程工具 | uv、npm |

## 系统架构

```mermaid
flowchart TD
    UI[React 保险商城与顾问页面] --> API[FastAPI]
    API --> Graph[LangGraph 顾问工作流]
    API --> Biz[产品 会话 方案服务]
    Graph --> LLM[大语言模型]
    Graph --> RAG[条款检索与引用]
    Graph --> Biz
    Graph --> PG[(PostgreSQL)]
    Biz --> PG
    RAG --> MV[(Milvus)]
    Worker[入库工作进程] --> MinerU[MinerU]
    Worker --> MV
    Worker --> PG
```

## 目录结构

```text
.
├── agent-service/
│   ├── app/
│   │   ├── agents/         # 顾问工作流与对话服务
│   │   ├── routing/        # 意图路由
│   │   ├── rag/            # 条款入库、检索、引用与任务
│   │   ├── modules/        # 账户、产品、会话、方案
│   │   ├── infra/          # 数据库、检查点与请求追踪
│   │   └── evaluation/     # 评测指标
│   ├── scripts/           # 入库、路由与评测脚本
│   ├── migrations/        # 增量数据库迁移
│   ├── evals/             # 评测样例
│   ├── tests/
│   ├── pyproject.toml
│   └── uv.lock
└── frontend/
    ├── src/               # 商城、登录与顾问页面
    ├── package.json
    └── vite.config.ts
```

## 本地启动

### 1. 准备环境

后端使用 Python 3.13 或更高版本和 uv。前端需要 Node.js 与 npm。准备 PostgreSQL、Milvus 和可用的模型服务。正式条款入库还需要 MinerU、Embedding 服务及相应的检索配置。

当前仓库提供增量迁移脚本。首次启动前需准备与项目模型一致的基础业务库，包括用户、产品、会话、方案、方案明细和条款父块表。增量脚本依赖已有表结构，不能直接用于空数据库。

### 2. 配置后端

在 `agent-service/.env` 中填写本地环境配置。以下仅为字段示意，按实际环境填写。

```dotenv
APP_NAME=Smart Insurance Agent
APP_HOST=127.0.0.1
APP_PORT=8001
DB_HOST=localhost
DB_PORT=5432
DB_NAME=insurance
DB_USER=your_database_user
DB_PASSWORD=your_database_password
DEEPSEEK_API_KEY=your_model_api_key
CHAT_MODEL=your_chat_model
MINERU_TOKEN=your_mineru_token
JWT_SECRET=your_local_jwt_secret
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
```

后端从该目录下的 `.env` 读取配置。实际服务地址、模型名称和凭据需与所用环境一致。

### 3. 执行增量迁移

备份已有业务库后，按顺序执行尚未应用的脚本。以下命令使用 PostgreSQL 的 `psql`，请将连接参数替换为本地数据库信息。

```powershell
Set-Location agent-service
psql -h localhost -p 5432 -U your_database_user -d insurance -v ON_ERROR_STOP=1 -f migrations/001_agent_upgrade.sql
psql -h localhost -p 5432 -U your_database_user -d insurance -v ON_ERROR_STOP=1 -f migrations/002_rag_quality.sql
psql -h localhost -p 5432 -U your_database_user -d insurance -v ON_ERROR_STOP=1 -f migrations/003_rag_jobs.sql
psql -h localhost -p 5432 -U your_database_user -d insurance -v ON_ERROR_STOP=1 -f migrations/004_plan_operations.sql
```

### 4. 启动后端

在项目根目录打开 PowerShell。

```powershell
Set-Location agent-service
uv sync
uv run python -m app.main
```

默认访问 [API 文档](http://127.0.0.1:8001/docs)，健康检查地址为 [健康检查](http://127.0.0.1:8001/health)。

### 5. 启动前端

在另一个终端从项目根目录执行。

```powershell
Set-Location frontend
npm ci
npm run dev
```

打开 [http://localhost:5173](http://localhost:5173)。前端默认将 API 请求代理到 `127.0.0.1:8001`。如需调整，可参考 `frontend/.env.example` 配置本地覆盖文件。

## 使用流程

1. 注册或登录，浏览保险产品。
2. 进入智能顾问页面，咨询险种或指定产品条款。
3. 输入年龄、年预算和希望配置的险种，系统生成候选方案。
4. 查看条款来源及方案说明，确认后保存方案。
5. 在会话列表中重新打开历史咨询，继续补充需求。

推荐目前按险种和最低保费进行初筛。个人报价、投保资格及核保结果需要进一步核实。

## 条款入库

准备好产品数据、对应 PDF 和所需服务后，在 `agent-service` 目录提交任务，并在独立终端启动工作进程。

```powershell
uv run python -m scripts.ingest_rag --product-id 7
uv run python -m scripts.rag_worker
```

查询任务状态

```powershell
uv run python -m scripts.rag_worker --status
```

可省略 `--product-id` 提交全部有效产品。入库会调用解析和模型服务，并写入索引。只有完成发布的构建才用于正式条款查询。

## 主要接口

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| POST | `/api/v1/auth/register` | 注册 |
| POST | `/api/v1/auth/login` | 登录 |
| GET | `/api/v1/products` | 产品列表 |
| GET | `/api/v1/products/candidates` | 候选产品查询 |
| POST / GET | `/api/v1/chat-threads` | 创建或列出会话 |
| GET | `/api/v1/chat-threads/{thread_id}/messages` | 会话历史 |
| POST | `/api/v1/chat` | SSE 对话与方案确认 |
| POST / GET | `/api/v1/insurance-plans` | 保存或查询方案 |
| GET | `/api/v1/insurance-plans/{plan_id}` | 方案详情 |

接口字段以运行后的 OpenAPI 文档为准。聊天请求包含 `thread_id` 和 `message`，确认方案时提交同一会话的 `confirmation_id`。

## 评测

在 `agent-service` 目录使用演示数据检查离线指标计算。

```powershell
uv run python -m scripts.evaluate_agent --cases evals/demo_cases.jsonl --predictions evals/demo_predictions.jsonl
```

准备真实标注集并完成知识库发布后，可对比不同检索模式。

```powershell
uv run python -m scripts.evaluate_agent --cases evals/real_cases.jsonl --split test --live --mode all --k 4 --report evals/report.json
```

在线评测会调用模型及相关服务，可能产生费用。演示样本为合成数据，不能代表真实效果。正式评测需标注意图、产品、版本与相关条款，结合 Recall@K、MRR、引用准确率、P50 和 P95 延迟分析结果。

## 当前验证范围

已有单篇文档的 Milvus 只读 BM25 检索与引用验证。旧集合的产品与条款映射尚未核验。正式多产品知识库、重排效果和向量路由效果需在目标环境完成联调并使用独立标注集评估。
