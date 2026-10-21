# Medrik Support Assistant 🤖

A customer support assistant for the Medrik ERP ecosystem, built with Python, Flask and SQL Server.

The project aims to reduce repetitive support requests through FAQ search and knowledge management.

## Screenshot

![Medrik Support Assistant screenshot](https://github.com/user-attachments/assets/184ed0d4-0875-401b-aae6-e2ebd6e52646)

## Features

- FAQ-based customer support
- Question matching using RapidFuzz
- SQL Server database integration
- User authentication and role management
- Admin panel for knowledge management
- Unanswered question tracking
- Feedback collection
- Per-user access to accounting, inventory, sales, payroll and system modules
- Offline knowledge mode with an online-AI integration boundary
- Per-user AI token accounts
- One-month, three-month and annual packages priced in USD
- Sales/admin commerce reporting

Online AI calls and checkout are disabled by default. They become available only
after API usage accounting and a payment provider are configured and verified.

## Technology Stack

| Area | Technologies |
| --- | --- |
| Backend | Python, Flask, SQLAlchemy |
| Database | Microsoft SQL Server, PyODBC |
| Question matching | RapidFuzz |
| Frontend | HTML, CSS, JavaScript |

## Offline and online modes

Use `AI_MODE=local` with Ollama for the free assistant. The local model analyzes
and decomposes questions, while answers about Medrik remain grounded in approved
FAQ and knowledge records. The default local endpoint is
`http://127.0.0.1:11434/v1` and the default model is `gemma3:4b-it-q4_K_M`.

`AI_MODE=offline` keeps the rule-based fallback only. `AI_MODE=auto` uses paid
OpenAI when the request is authorized and otherwise falls back to local Ollama.
`AI_MODE=online` is reserved for authorized paid OpenAI requests. Keep
`AI_BILLING_READY=0` until real token usage is recorded and deducted atomically.

Install Ollama from its official distribution, start it, and download the local
model before starting Flask:

```bash
ollama pull gemma3:4b-it-q4_K_M
ollama serve
```

The free local provider never consumes a user's paid AI credit. If Ollama is
temporarily unavailable, the approved-knowledge rule fallback remains active.
Ungrounded general-accounting answers are disabled by default with
`GENERAL_ACCOUNTING_AI_ENABLED=0`; enable them only after the selected model has
passed an accounting evaluation. Medrik-specific answers always require approved
knowledge evidence, and time-sensitive regulations are not answered from model
memory.

Each user has separate offline and online permissions for every product module.
The backend filters knowledge retrieval by these permissions, so hiding a module
in the interface is not the only access control.

## Commerce preparation

Admins can define time-based token packages priced in USD. Payment creation and
verification remain disabled until a gateway implementation replaces the
unavailable provider in `payment_provider.py`.

## Main Files and Folders

- `app.py` — Application entry point
- `templates/` — HTML templates
- `static/images/` — Image assets
- `requirements.txt` — Python dependencies
- `README.md` — Project overview
