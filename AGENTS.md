# Tech Content Agent — Project Rules

## Environment & Commands
- **Repo root:** `d:\Personal_agents\tech_content_agent` (workspace root may be `d:\Personal_agents`; `cd d:\Personal_agents\tech_content_agent` first).
- **Shell:** Windows PowerShell 5.1 — use `;` instead of `&&` / `||`, and check `$LASTEXITCODE`.
- **Python venv:** Always run via `.\.venv\Scripts\python.exe` (never assume global `python` has project deps).
- **Quick checks:**
  - Compile: `.\.venv\Scripts\python.exe -m py_compile <files>`
  - System check: `.\.venv\Scripts\python.exe -m src.cli verify`
  - Tests: `.\.venv\Scripts\python.exe -m pytest -v` (or run specific `tests\test_*.py` modules).

## Architecture Overview
- `src/config.py` + `config/settings.yaml`: Pydantic settings loaded with `.env` secrets.
- `src/database/models.py`: SQLite schema (`init_database`, `run_v2_migration`, `run_phase2_migration` — all migrations must remain idempotent).
- `src/agents/`:
  - `editorial.py`: Editorial V2/V3 script & timing loop, `visual_hook_banner`, attribution.
  - `researcher.py`: Web research (`GEMINI_API_KEY` search grounding -> `ddgs` fallback) + official product URL extraction (`official_product_url`).
  - `publishers/`: `youtube.py`, `linkedin.py`, `tiktok.py`, and shared official-link first-comment helpers in `__init__.py`.
  - `optimizer.py`: Strategy Optimizer (`agent_metadata` cache, weekly digest, prompt feedback injection).
- `src/review/`: Automated QA gates (`Gate A–D`).
- `src/scheduler/publish_scheduler.py`: Optimal posting slots + background queue (`scheduled_posts`).
- `src/analytics/collector.py`: Post tracking, YouTube (`videos.list` -> `YOUTUBE_API_KEY` -> `yt-dlp`) & TikTok collection, LinkedIn Telegram check-ins (`analytics_tasks`).
- `src/telegram_bot/`: Handlers, callbacks, job state machine transitions, global `_on_error` handler, 4-choice first-comment review flow.

## Guardrails & Hygiene
- **Tests:** Always use `tmp_path` SQLite DBs and mock external network/API/LLM calls; never mutate `data/db/tech_content_agent.db` or post to real social accounts from tests.
- **Secrets:** Never commit `.env`, `config/*_token.json`, `config/*_secret.json`, or `data/`.
- **Telegram Formatting:** Escape dynamic strings with `html.escape(...)` whenever `parse_mode="HTML"` is used, and clear stale `waiting_for_*` states via `clear_waiting_states(...)` when entering new interactive flows.
- **Non-Destructive Git:** Develop new features/milestones cleanly on feature branches unless explicitly told to merge.
