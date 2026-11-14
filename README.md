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
- Automatic logout after 45 minutes without user activity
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
`http://127.0.0.1:11434/v1` and the default model is `qwen3.5:4b`.

`AI_MODE=offline` keeps the rule-based fallback only. `AI_MODE=auto` uses paid
OpenAI when the request is authorized and otherwise falls back to local Ollama.
`AI_MODE=online` is reserved for authorized paid OpenAI requests. Keep
`AI_BILLING_READY=0` until real token usage is recorded and deducted atomically.

Install Ollama from its official distribution, start it, and download the local
model before starting Flask:

```bash
ollama pull qwen3.5:4b
ollama serve
```

The free local provider never consumes a user's paid AI credit. If Ollama is
temporarily unavailable, the approved-knowledge rule fallback remains active.
With `STRICT_KNOWLEDGE_MODE=1`, the first knowledge-search stage copies strongly
matched approved records. If the online agent is disabled, unresolved questions
use the clarification/support flow. When enabled, the agent below handles gaps
before referral. Medrik-specific answers always require approved knowledge.
Ungrounded general-accounting answers are disabled by default with
`GENERAL_ACCOUNTING_AI_ENABLED=0`; enable them only after the selected model has
passed an accounting evaluation. This switch is separate from strict grounding:
an eligible general-accounting concept can be answered after an FAQ miss while
Medrik-specific answers still require approved evidence. `OLLAMA_NUM_CTX=2048`
limits local context memory use. Time-sensitive regulations are not answered
from model memory.

`FREE_ONLINE_AI_ENABLED=1` enables the bounded support agent after an FAQ miss or
partial answer. It uses the server's API key and works independently of `AI_MODE`;
`AI_MODE=offline` with this flag enabled still allows the metered agent. The free
allowance is 100 **agent requests**, not model calls, per user per UTC month. The
company-wide budget is hard-capped at $10 per UTC month in SQL Server. Paid token
packages remain disabled and do not fund this company-paid pilot.

## Support agent

1. A complete reliable FAQ/knowledge answer is returned without calling the agent.
2. Broad questions receive a relevant clarification. Other knowledge gaps enter
   the agent only after an atomic budget/quota reservation.
3. The model calls the read-only `search_knowledge` tool, with up to three focused
   queries. The backend supplies the user's permitted module IDs, searches active
   FAQ and approved documents, and returns up to six bounded excerpts.
4. The model drafts a grounded answer, a topic-specific clarification, or a known
   knowledge gap. General stable accounting concepts may use model knowledge for
   users with accounting access. Product workflows and current tax rules cannot
   be invented. Compound questions must cover every requested part.
5. A separate model call reviews relevance, evidence support and policy compliance.
   Invalid IDs, unauthorized sources, malformed output and failed review are not
   displayed as answers. Source identifiers remain private.
6. The app settles total usage before displaying the result. Known answers from a
   partial FAQ result are retained if the agent cannot complete the missing part.

The implementation is `support_agent.py`, with a maximum of three model calls per
request, no automatic retries, 1,000 output tokens per call, and a 32,000-byte
request cap including prompts, tools and excerpts. It uses the fixed, priced
`gpt-6-luna` model. Each request reserves $0.02 before any call, then settles the
sum of usage at $0.10/M input and $0.50/M output tokens, conservatively charging
cached input as uncached. Prices verified on 2026-11-13 against
[OpenAI's model page](https://developers.openai.com/api/docs/models/gpt-6-luna).
Changing the model requires updating prices, reservation bounds and tests first.

If a call times out or lacks valid usage, the full reservation stays charged to
the internal budget. This is a conservative budget hold, not a claim about the
provider's final bill. Reconcile it with provider usage before manually restoring
quota. A crashed process can leave a pending reservation; do not automatically
release it without reconciliation. Logs record request ID, outcome, private source
IDs and token totals, not the API key or full documents.

Teach the assistant by adding accurate FAQ records or reviewing and approving
documents in **مدیریت دانش دستیار**. This is retrieval from approved knowledge,
not permanent training of model weights. Unanswered questions are not automatically
trusted knowledge. The independent review reduces errors but does not prove factual
correctness; domain experts must review source quality and release examples.

The agent cannot create invoices, change accounts, send tickets or browse arbitrary
websites. Those actions require a separate authenticated tool and approval design.
For online testing, use a server-side `OPENAI_API_KEY`, set
`FREE_ONLINE_AI_ENABLED=1`, and restart the application. Do not paste keys in chat.
Run automated checks with `python -m unittest discover -s tests`.

Each user has separate offline and online permissions for every product module.
The backend filters knowledge retrieval by these permissions, so hiding a module
in the interface is not the only access control.

## Commerce preparation

Admins can define time-based token packages priced in USD. Payment creation and
verification remain disabled until a gateway implementation replaces the
unavailable provider in `payment_provider.py`.

## Session security

Set a unique `APP_SECRET_KEY` of at least 32 characters before starting the app.
The development server starts with debug mode off unless `FLASK_DEBUG=1` is
explicitly set. For HTTPS deployment set `SESSION_COOKIE_SECURE=1`. A fresh
database also requires a unique `DEFAULT_ADMIN_PASSWORD` of at least 12
characters before its first administrator is created.

Authenticated requests recheck the user's active status, role and password
hash. Deactivation, role changes and password resets end existing sessions on
their next request. All authenticated POST requests require a CSRF token;
browser forms include it automatically. JSON clients should send the token
returned by JSON login in the `X-CSRF-Token` header.

## Main Files and Folders

- `app.py` — Application entry point
- `templates/` — HTML templates
- `static/images/` — Image assets
- `requirements.txt` — Python dependencies
- `README.md` — Project overview
