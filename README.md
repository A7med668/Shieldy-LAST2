# Shieldy AI Assistant

 A professional multi-agent cybersecurity assistant that supports chat, image analysis, RAG over local documents, report generation, artifact export, email drafting, memory-aware follow-ups, and safe command/code guidance.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Main Topics](#main-topics)
- [Project Evolution](#project-evolution)
- [High-Level Architecture](#high-level-architecture)
- [Agent Flow](#agent-flow)
- [Fast Route vs Long Path](#fast-route-vs-long-path)
- [Core Files](#core-files)
- [7-Member Team Division](#7-member-team-division)
- [Setup](#setup)
- [Run the Project](#run-the-project)
- [Environment Variables](#environment-variables)
- [Development Notes](#development-notes)

---

## Project Overview

**Shieldy** is a flexible AI assistant designed for cybersecurity-focused workflows. It can answer general security questions, analyze uploaded images, retrieve knowledge from local documents, create reports, export artifacts, draft and send emails after confirmation, and remember useful turn context across a chat session.

The project is currently in **Version 3**, which combines:

1. The original **Long Path** LangGraph multi-agent workflow.
2. The optimized **Fast Route** workflow for faster responses.
3. A hybrid orchestration layer that chooses the best route depending on the request.

The goal of Version 3 is to keep the quality and control of the long multi-agent pipeline while reducing response latency for simple or repeated tasks.

---

## Main Topics

The project is organized around these main areas:

| Topic | Description |
|---|---|
| API Backend | FastAPI server that receives chat requests, manages sessions, streams responses, handles RAG indexing, artifact routes, and vision uploads. |
| Frontend UI | Streamlit UI and static HTML interface for chatting with Shieldy, uploading images, building RAG indexes, and viewing route status. |
| Long Path | Full LangGraph workflow with safety, normalization, context, orchestration, planning, specialist agents, output safety, critic, response composer, and memory writer. |
| Fast Route | Lightweight router that detects direct/simple workflows and executes them without entering the full LangGraph pipeline. |
| Agents | Specialist agents for vision, RAG, web research, reports, command/code, artifacts, email, explanation, safety, critic, composer, and memory. |
| RAG | Local document ingestion, text extraction, chunking, embeddings, Qdrant storage, and retrieval. |
| Artifacts | Markdown, PDF, DOCX, text, command, report, and email-related file generation. |
| Memory | Working memory for previous answers, artifacts, reports, image analysis, email drafts, and active tasks. |
| Safety | Input safety, output safety, defensive cybersecurity scope, prompt-injection protection, and critic review. |
| Observability | Optional Langfuse tracing for backend and graph workflows. |

---

## Project Evolution

### Version 1 — Long Path Only

The first version used the complete LangGraph workflow for nearly every request.

**Flow:**

```text
User Request
  -> Pre Safety Gate
  -> Input Normalizer
  -> Context Builder
  -> Safety Gate
  -> Smart Orchestrator
  -> Context Resolver
  -> Task Planner
  -> Specialist Agent
  -> Output Safety Gate
  -> Critic Agent
  -> Response Composer
  -> Memory Writer
  -> Final Response
```

**Problem:**

This version was strong in control, context handling, safety, and quality, but it had a major performance issue:

- Every request passed through many nodes.
- Multiple LLM calls were used even for simple questions.
- Simple greetings, short follow-ups, exports, and direct cybersecurity questions could take too long.
- The user experience felt slow because even easy tasks used the full long pipeline.

### Version 2 — Fast Route Added

To solve the latency problem, the second version introduced a **Fast Route**.

The Fast Route checks the request early and sends simple or common tasks directly to lightweight workflows.

Examples handled by Fast Route:

- Simple greetings and acknowledgements.
- General educational cybersecurity questions.
- Follow-up explanations.
- Context follow-ups using previous useful output.
- Image workflow.
- Report/artifact workflow.
- Email draft workflow.
- Safe command/code workflow.
- Direct answer workflow.

**Benefit:**

- Fewer LLM calls.
- Faster response time.
- Less waiting for simple requests.
- Better user experience.

### Version 3 — Hybrid Fast Route + Long Path

The current version combines both approaches.

**Main idea:**

- Use **Fast Route** when the request is clear, simple, or already has enough context.
- Use the **Long Path** when the request needs deeper planning, context resolution, specialist agents, safety checks, or critic review.
- Keep the Long Path as the reliable fallback for complex tasks.

This version gives the project both speed and robustness.

---

## High-Level Architecture

```mermaid
flowchart TD
    User[User] --> UI[Streamlit UI / Static HTML UI]
    UI --> API[FastAPI Backend]

    API --> Session[Session State]
    API --> Safety[Deterministic Safety Check]
    API --> FastRouter[Fast Router]

    FastRouter -->|Fast decision| FastWorkflow[Fast Workflow Engine]
    FastRouter -->|Complex or fallback| LangGraph[Long Path LangGraph]

    FastWorkflow --> Tools[Tools / RAG / Artifacts / Email / LLMs]
    LangGraph --> Agents[Specialist Agents]
    Agents --> OutputSafety[Output Safety Gate]
    OutputSafety --> Critic[Critic Agent]
    Critic --> Composer[Response Composer]

    FastWorkflow --> Final[Final Response]
    Composer --> Memory[Memory Writer]
    Memory --> Final

    Final --> API
    API --> UI
```

---

## Agent Flow

### 1. API Entry Flow

The backend receives requests through the FastAPI server.

```text
/chat/stream
  -> Read question, chat_id, chat_history, image_path
  -> Build or restore session state
  -> Check simple ultra-fast paths
  -> Run safety evaluation
  -> Ask fast_router for a RouteDecision
  -> Execute fast workflow if possible
  -> Otherwise run graph.stream(...) through the LangGraph long path
  -> Stream status + final answer back to the frontend
```

### 2. Fast Route Flow

```text
User Request
  -> SafetyDecision
  -> RouteDecision
  -> execute_fast_workflow()
  -> Direct route:
       - direct_answer
       - context_followup_fast
       - explanation_agent_fast
       - vision_workflow
       - rag_answer
       - report_artifact
       - artifact_export
       - email_draft
       - command_code_agent_fast
  -> Final Response
```

The fast route is used to avoid unnecessary long-path latency.

### 3. Long Path Flow

```text
START
  -> pre_safety_gate
  -> input_normalizer
  -> context_builder
  -> safety_gate
  -> orchestrator
  -> context_resolver
  -> task_planner
  -> specialist agent
  -> output_safety_gate
  -> critic_agent
  -> approval_gate
  -> response_composer
  -> memory_writer
  -> END
```

Specialist agents include:

| Agent | Purpose |
|---|---|
| `vision_agent` | Analyze images and screenshots. |
| `rag_agent` | Answer using retrieved local documents. |
| `web_research_agent` | Research external/current sources when needed. |
| `report_agent` | Generate structured reports. |
| `command_code_agent` | Generate safe commands or code guidance. |
| `email_agent` | Create email drafts and send only after confirmation. |
| `artifact_agent` | Export content into PDF, DOCX, Markdown, or text. |
| `explanation_agent` | Explain previous answers or complex concepts more clearly. |
| `critic_agent` | Verify correctness, safety, completeness, grounding, language, and approval requirements. |
| `response_composer` | Produce the final user-facing response. |
| `memory_writer` | Store useful working context for follow-up turns. |

---

## Fast Route vs Long Path

| Area | Fast Route | Long Path |
|---|---|---|
| Goal | Speed | Robust multi-step reasoning |
| Best for | Simple questions, known workflows, follow-ups, exports | Complex planning, ambiguous requests, deeper context |
| Main files | `fast_router.py`, `workflow_engine.py` | `agent.py`, `nodes.py`, `prompts.py`, `state.py` |
| LLM calls | Fewer | More |
| Safety | Uses deterministic safety and optional critic | Full safety + output safety + critic |
| User experience | Faster | More controlled and comprehensive |
| Current role | First-choice path when safe and clear | Fallback and complex-task engine |

---

## Core Files

| File | Responsibility |
|---|---|
| `api.py` | FastAPI backend, streaming chat endpoint, session state, RAG endpoints, vision upload handling, artifact/email follow-ups, frontend/static serving. |
| `main.py` | CLI runner for local terminal chat, RAG commands, image input syntax, LangGraph invocation. |
| `streamlit_app.py` | Professional Streamlit UI, chat rendering, image upload, RAG index controls, backend status, memory status, streaming response parsing. |
| `index.html` | Static HTML/CSS/JS frontend alternative with sidebar, chat history UI, image upload, theme control, and composer. |
| `agent.py` | LangGraph graph definition and long-path node routing. |
| `nodes.py` | Core agent node implementations: safety, orchestration, planning, RAG, web, report, command/code, artifacts, email, critic, composer, and memory. |
| `fast_router.py` | Fast route classifier and `RouteDecision` logic. |
| `workflow_engine.py` | Executes fast workflows, direct answers, reports, RAG answers, web answers, image analysis, command/code workflows, artifacts, emails, and fallbacks. |
| `state.py` | Typed state schema for messages, safety, context, task planning, sources, artifacts, image analysis, email drafts, critic results, and agent outputs. |
| `prompts.py` | System and agent prompts for policy, normalization, context, safety, orchestration, planning, RAG, web, reports, email, critic, composer, and memory. |
| `models.py` | OpenRouter model configuration for orchestrator, critic, general, report, command, vision, and fast models. |
| `rag.py` | Local RAG pipeline: extract files, split text, embed with Ollama, store in Qdrant, retrieve chunks, report index status. |
| `tools.py` | Shared utilities for artifacts, PDF/DOCX export, markdown saving, email drafts, SMTP sending, filenames, source formatting, and image conversion. |
| `memory.py` | Working memory helpers, secret redaction, recent messages, artifact summaries, active task inference, and turn finalization. |
| `security_gate.py` | Deterministic safety decision logic for prompt injection, unsafe cyber requests, safe defensive tasks, and scope clarification. |
| `language_manager.py` | Language detection and localization helpers for Arabic/English/mixed input. |
| `requirements.txt` | Python dependencies. |
| `.env.example` | Environment variable template. |
| `.gitattributes` | Text normalization settings. |

---

## 7-Member Team Division

The project can be divided between **7 team members**. Each member should own one area and learn the files listed for that area.

### Team Responsibility Matrix

| Member | Role | Main Responsibility | Files to Learn |
|---|---|---|---|
| Member 1 | Backend/API Engineer | Own the FastAPI backend, request/response streaming, sessions, status endpoints, RAG build endpoint, vision upload endpoint, artifact serving, and backend integration. | `api.py`, `main.py`, `.env.example`, `requirements.txt` |
| Member 2 | Long Path / LangGraph Engineer | Own the original long path workflow, graph transitions, node order, fallback behavior, critic retry loop, and final graph compilation. | `agent.py`, `nodes.py`, `state.py`, `prompts.py` |
| Member 3 | Fast Route Engineer | Own the fast routing logic, route classification, direct workflows, fast fallbacks, output cleanup, fast explanation/context follow-ups, and speed optimization. | `fast_router.py`, `workflow_engine.py`, `language_manager.py` |
| Member 4 | RAG / Knowledge Engineer | Own document ingestion, text extraction, chunking, embeddings, Qdrant vector store, retrieval quality, RAG status, and source-grounded answers. | `rag.py`, `tools.py`, `api.py`, `requirements.txt` |
| Member 5 | Frontend/UI Engineer | Own the Streamlit UI, static HTML UI, chat experience, image upload UI, route display, theme/design, and frontend-backend communication. | `streamlit_app.py`, `index.html` |
| Member 6 | Safety, QA & Critic Engineer | Own input safety, output safety, defensive cybersecurity scope, prompt-injection protection, critic prompt behavior, tests, and quality checks. | `security_gate.py`, `prompts.py`, `nodes.py`, `workflow_engine.py`, `models.py` |
| Member 7 | Artifacts, Email & Memory Engineer | Own report/file export, PDF/DOCX/Markdown generation, email draft/send workflow, pending approval handling, memory summaries, and follow-up context. | `tools.py`, `memory.py`, `workflow_engine.py`, `api.py`, `state.py` |

### Suggested Learning Order per Member

#### Member 1 — Backend/API Engineer

1. Understand `ChatRequest`, `ChatMessage`, and session state in `api.py`.
2. Study `/status`, `/memory/status`, `/build-index`, `/chat/stream`, and `/chat/stream/vision`.
3. Learn how the backend chooses between fast route and LangGraph.
4. Learn how artifacts are served and how vision uploads are saved.
5. Review `main.py` to understand CLI execution.

#### Member 2 — Long Path / LangGraph Engineer

1. Start from `agent.py`.
2. Follow the graph from `START` to `END`.
3. Learn each node imported from `nodes.py`.
4. Study `route_after_task_planner()` and `route_after_critic()`.
5. Learn `state.py` because the graph passes one shared `AgentState`.

#### Member 3 — Fast Route Engineer

1. Start from `fast_router.py`.
2. Understand `RouteDecision`.
3. Study how route detection works for web, RAG, code, report, artifact, email, image, direct answer, and follow-up requests.
4. Move to `workflow_engine.py`.
5. Study `execute_fast_workflow()` and the functions it calls.

#### Member 4 — RAG / Knowledge Engineer

1. Start from `rag.py`.
2. Understand the flow: files → extraction → chunks → embeddings → Qdrant → retrieval.
3. Study supported extensions: PDF, DOCX, CSV, TXT, MD, JSON.
4. Learn how `/build-index` in `api.py` calls `build_index_from_folder()`.
5. Study how retrieved context is passed into `rag_agent`.

#### Member 5 — Frontend/UI Engineer

1. Start from `streamlit_app.py`.
2. Understand session state and rendering.
3. Study how text and vision requests are sent to the backend.
4. Study `index.html` as the static frontend alternative.
5. Keep UI route labels, memory status, and RAG status understandable for the user.

#### Member 6 — Safety, QA & Critic Engineer

1. Start from `security_gate.py`.
2. Learn safe vs blocked vs needs-scope decisions.
3. Study safety prompts in `prompts.py`.
4. Study critic behavior in `prompts.py` and `nodes.py`.
5. Add tests for unsafe requests, prompt injection, email confirmation, and safe defensive workflows.

#### Member 7 — Artifacts, Email & Memory Engineer

1. Start from `tools.py`.
2. Learn artifact creation, Markdown saving, PDF export, DOCX export, and email draft/send helpers.
3. Study memory helpers in `memory.py`.
4. Study pending approvals in `state.py`.
5. Follow artifact/email fast workflows in `workflow_engine.py` and API follow-ups in `api.py`.

---

## Setup

### 1. Create Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

If your file is named differently after download, rename it to:

```bash
requirements.txt
```

### 3. Create `.env`

Copy the example file:

```bash
cp .env.example .env
```

Then add your own keys and configuration values.

---

## Run the Project

### Run FastAPI Backend

```bash
uvicorn api:app --reload --port 8000
```

Backend endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /status` | Check backend and RAG status. |
| `GET /memory/status` | Check session memory status. |
| `POST /build-index` | Build the local RAG index. |
| `POST /chat/stream` | Stream text chat responses. |
| `POST /chat/stream/vision` | Stream image + text responses. |
| `/artifacts/...` | Serve generated artifacts. |

### Run Streamlit Frontend

```bash
streamlit run streamlit_app.py
```

### Run CLI Chat

```bash
python main.py
```

CLI commands:

```text
/ingest or /build-index
/rag-status
/clear-rag
image:/path/to/image.png your message
exit
quit
```

---

## Environment Variables

Common variables:

| Variable | Purpose |
|---|---|
| `OPENROUTER_API_KEY` | Required key for OpenRouter models. |
| `OPENROUTER_BASE_URL` | OpenRouter API base URL. |
| `ORCHESTRATOR_MODEL` | Model used by orchestrator/context/task planner. |
| `CRITIC_MODEL` | Model used by critic/output verification. |
| `GENERAL_MODEL` | General model for response, safety, explanation. |
| `REPORT_MODEL` | Report-writing model. |
| `COMMAND_MODEL` | Command/code generation model. |
| `VISION_MODEL` | Vision-capable model. |
| `FAST_MODEL` | Optional cheaper/faster model for fast path tasks. |
| `TAVILY_API_KEY` | Optional web search key. |
| `LANGFUSE_PUBLIC_KEY` | Optional Langfuse tracing public key. |
| `LANGFUSE_SECRET_KEY` | Optional Langfuse tracing secret key. |
| `LANGFUSE_HOST` | Optional Langfuse host. |
| `OUTPUT_DIR` | Directory for generated artifacts. |
| `VECTORSTORE_DIR` | Vector store base directory. |
| `RAW_PDFS_DIR` / `FILES_DIR` | Local documents folder for RAG. |
| `QDRANT_PATH` | Local Qdrant database path. |
| `OLLAMA_BASE_URL` | Local Ollama endpoint for embeddings. |
| `EMBEDDING_MODEL_NAME` | Embedding model name, usually `nomic-embed-text:latest`. |

---

## Development Notes

### Why the Long Path Still Exists

The long path is important because it provides:

- Better context handling.
- Better safety control.
- Better multi-step planning.
- Better critic and output validation.
- More reliable handling of complex workflows.

### Why the Fast Route Exists

The fast route is important because it improves:

- Response speed.
- User experience.
- Cost efficiency.
- Handling of common repeated workflows.
- Direct answers without unnecessary graph traversal.

### Recommended Rule

Use the Fast Route for clear/simple workflows and keep the Long Path for complex or uncertain tasks.

```text
Clear and simple request -> Fast Route
Complex, ambiguous, high-risk, multi-step request -> Long Path
```

---

## Current Version Summary

**Current architecture:** Hybrid Fast Route + Long Path.

**Best description:**

Shieldy started as a full long-path multi-agent assistant. The first version was powerful but slow because every request passed through many LLM-driven graph nodes. The second version introduced a fast route to reduce latency for simple and common tasks. The third version combines both designs: fast route for speed, long path for complex workflows, and a shared state/memory system so the assistant can continue context across turns.

---

## License

Add your project license here.

