# homework3

数据智能体作业，可基于课程提供的
单体版 Config Agent 模板进行修改。

## 快速启动

首先启动后端：

```bash
cp .env.example .env
# 编辑 .env，填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
conda create/activate
pip install -r requirements.txt
python main.py
```

填入课程提供的LLM API_KEY等内容

服务默认监听 `http://localhost:5000`。

后端启动后启动前端，进入 agent-frontend 文件夹：

```bash
npm install
npm run start
```


## LLM 配置

`.env` 使用 OpenAI-compatible Chat Completions 配置：

```env
LLM_BASE_URL=
LLM_API_KEY=sk-your-api-key
LLM_MODEL=
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=
```

DeepSeek 等兼容接口可直接替换 `LLM_BASE_URL` 和 `LLM_MODEL`。

## 通用 Skills

把本地通用 Skill 放到 `skills/` 下，每个 Skill 一个目录，并包含 `SKILL.md`：

```text
skills/
  my_skill/
    SKILL.md
    scripts/
      main.py
```

每次会话执行时，Agent 会把 `EXTERNAL_SKILLS_DIR` 中的本地 Skills 同步到当前 workspace 的 `.skills/` 目录。模型需要运行脚本时会调用 `run_external_skill_script`。

## 会话持久化

会话历史会写入本地 JSON 文件：

```env
WORKSPACE_BASE_DIR=./workspaces
# SESSION_STORE_PATH=./workspaces/sessions.json
```

不设置 `SESSION_STORE_PATH` 时默认使用 `WORKSPACE_BASE_DIR/sessions.json`。

## 常用接口

- `GET /health`
- `GET /v1/agent/config`
- `POST /v1/agent/execute`
- `POST /api/v1/chat/stream`

## Docker

```bash
docker build -t homework3 .
docker run --env-file .env -p 5000:5000 homework3
```

## 作业需完成内容

#### 记忆模块
模板的记忆系统由 MemoryManager 统一调度。修改记忆系统方式如下：

本仓库当前已实现一套面向作业二的多层上下文机制，默认策略为 `hierarchical_file`，核心设计如下：

- 短期记忆层：当前 session 最近若干轮对话，直接注入 LLM。
- 工作记忆层：当前轮目标、约束、最新决策、最近工具观察。
- 会话记忆层：当前 session 的目标、已确认要求、开放线程与 compact 摘要。
- 长期记忆层：跨 session 的 preferences / procedures / facts / profile。
- 历史案例层：自动沉淀当前问题、工具路径、答案摘要到 `session_cases.jsonl` 与 `agent_cases.jsonl`，并按相似问题召回。
- 知识层：自动扫描 `workspace/`、agent 目录、`.skills/` 下的 `knowledge / metadata / schema / docs` 等文件，压缩后作为知识上下文参与召回。

推荐流程已经实现为：上下文召回 -> 压缩与排序 -> prompt 拼接 -> 交付 LLM 推理。

#### 数据湖知识层

仓库已内置本地 Skill：

- `skills/energy_datalake/SKILL.md`
- `skills/energy_datalake/docs/query_playbook.md`
- `skills/energy_datalake/metadata/table_catalog.json`
- `skills/energy_datalake/metadata/variable_catalog.json`
- `skills/energy_datalake/metadata/endpoint_catalog.json`

它会在会话启动时同步到 `.skills/energy_datalake/`，并被多层上下文机制自动扫描。该知识层主要提供：

- 数据湖表族与字段角色
- 变量命名规则与语义映射
- 作业二平台 API 到数据域的路由关系
- 面向查询、统计、对比、趋势、异常、业务解释的选路规则

现有记忆模式定义在 models/config_agent.py 中：

```python
class MemoryStrategy(str, Enum):
    NONE = "none"
    FULL = "full"
    SLIDING_WINDOW = "sliding_window"
    SUMMARY = "summary"
    BUFFER = "buffer"
    HIERARCHICAL_FILE = "hierarchical_file"
```

当前实际配置在 config.py 的 _RAW_MEMORY_CONFIG：

```python
_RAW_MEMORY_CONFIG: Dict[str, Any] = {
    "strategy": "full",
    ...
}
```

所以，要切换记忆系统，首先，需要在 MemoryStrategy 中配置一个新的记忆，如：

```python
OPENAI = "openai"
```

而后在记忆模式文件夹中新建记忆策略文件，如：
engine/memory/strategies/openai_strategy.py

```python
from typing import List
from models.config_session import Message
from engine.memory.base_memory import BaseMemoryStrategy


class OpenAIMemoryStrategy(BaseMemoryStrategy):
    def add_message(self, messages: List[Message], message: Message, config):
        messages.append(message)
        return messages

    def get_context(self, messages: List[Message], config) -> List[Message]:
        # 这里决定哪些历史消息进入 LLM 上下文
        return messages[-20:]

    async def prepare_async(self, messages: List[Message], config, llm_client=None, llm_id=None):
        # 如果你的记忆模式需要调用 LLM 做压缩/摘要，就在这里做
        return messages
```

而后在_RAW_MEMORY_CONFIG中进行修改：

```python
_RAW_MEMORY_CONFIG: Dict[str, Any] = {
    "strategy": "openai",
    # 传入的其他参数，如：
    "max_turns": 10,
    "window_size": 10,
    ...
}
```


#### 上下文装配器

智能体的上下文装配器在 engine/context_assembler.py

它主要负责把系统提示词、工具说明、外部 skills、文件信息、执行状态、历史记忆等内容拼进最终给 LLM 的上下文里。

核心入口是这个类：

```python
class ContextAssembler:
    ...
```

你需要重点关注它的主方法：

```python
def assemble_system_prompt(self, context_vars: Dict[str, Any], tools: List[Dict] = None) -> str:
    ...
```

以及将许多section拼起来的内容：

```python
sections = [
    self.agent.prompt_config.system_prompt,
    ...
]
```

然后：

```python
return "\n\n".join(section for section in sections if section)
```

如果你想改上下文里，额外塞什么东西，通常就在这里加一个 section。

比如你想给每次 LLM 调用额外加一段固定说明：

```python
def _build_homework3_section(self) -> str:
    return """---
当前运行环境：homework3 单体智能体
请优先使用本地上下文和已上传文件回答。
---"""
```

然后在组装系统 prompt 的地方加进去：

```python
sections.append(self._build_homework3_section())
```

如果你想注入 context_vars 里的东西，比如：

```python
context_vars = {
    "course_name": "智能体作业三",
    "student_name": "xxx"
}
```

可以加：

```python
def _build_custom_context_section(self, context_vars: Dict[str, Any]) -> str:
    course_name = context_vars.get("course_name")
    student_name = context_vars.get("student_name")

    if not course_name and not student_name:
        return ""

    return f"""---
自定义上下文：
课程：{course_name or "未提供"}
学生：{student_name or "未提供"}
---"""
```

然后在主装配函数里：

```python
custom_section = self._build_custom_context_section(context_vars)
if custom_section:
    sections.append(custom_section)
```

它被调用的位置一般在策略基类里：
engine/strategies/base_strategy.py

```python
assembler = ContextAssembler(...)
system_prompt = assembler.assemble_system_prompt(context_vars, tools)
```

整体的调用链路为：

```python
ReactStrategy / CoTStrategy
  -> BaseExecutionStrategy._prepare_context()
  -> BaseExecutionStrategy._build_messages()
  -> ContextAssembler
  -> 生成 system prompt
  -> 发给 LLM
```

#### 其他可更改内容
```python
homework3/
├─ main.py
├─ config.py
├─ requirements.txt
├─ Dockerfile
├─ README.md
├─ .env
├─ .env.example
│
├─ agent-frontend/
│  ├─ package.json
│  ├─ package-lock.json
│  ├─ public/
│  │  ├─ index.html
│  │  └─ agent-icon.svg
│  └─ src/
│     ├─ index.js
│     ├─ index.css
│     ├─ App.js
│     ├─ AgentDebug/
│     │  ├─ index.js
│     │  └─ index.module.scss
│     ├─ apis/
│     │  ├─ config-agent.js
│     │  └─ llm.js
│     └─ utils/
│        ├─ auth.js
│        ├─ base.js
│        └─ time.js
│
├─ engine/
│  ├─ config_agent_engine.py
│  ├─ context_assembler.py
│  ├─ llm_client.py
│  ├─ external_skill_runtime.py
│  ├─ workspace_manager.py
│  ├─ confirmation_manager.py
│  ├─ strategies/
│  │  ├─ __init__.py
│  │  ├─ base_strategy.py
│  │  ├─ react_strategy.py
│  │  ├─ cot_strategy.py
│  │  └─ plan_execute_strategy.py
│  └─ memory/
│     ├─ memory_manager.py
│     ├─ base_memory.py
│     ├─ utils.py
│     ├─ hierarchical_file_store.py
│     └─ strategies/
│        ├─ __init__.py
│        ├─ none_strategy.py
│        ├─ full_strategy.py
│        ├─ sliding_window_strategy.py
│        ├─ buffer_strategy.py
│        ├─ summary_strategy.py
│        └─ hierarchical_file_strategy.py
│
├─ models/
│  ├─ config_agent.py
│  ├─ config_execution.py
│  ├─ config_session.py
│  └─ database.py
│
├─ builtin_tools/
│  ├─ __init__.py
│  ├─ base_tool.py
│  ├─ tool_registry.py
│  └─ tools/
│     ├─ __init__.py
│     ├─ file_operation_tool.py
│     ├─ workspace_tool.py
│     ├─ text_tool.py
│     ├─ csv_tool.py
│     ├─ excel_tool.py
│     ├─ word_tool.py
│     ├─ pdf_tool.py
│     ├─ pdf_generator_tool.py
│     ├─ archive_tool.py
│     ├─ search_tool.py
│     └─ a2a_file_tool.py
│
├─ skills/
│  └─ .gitkeep
│
└─ utils/
   ├─ file_storage.py
   ├─ logger.py
   └─ a2a_tools.py
```

若有其他需要修改的，亦可一并更改
