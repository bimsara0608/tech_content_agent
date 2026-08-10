# Tech Content Agent V1

AI-assisted content production agent for a robotics/mechatronics/technology-focused personal brand.

## System Overview

A **human-in-the-loop, local-first, provenance-aware** content production pipeline that:

1. Accepts source URLs (Facebook, Instagram, LinkedIn, TikTok) via **Telegram**
2. Extracts source metadata and context
3. Generates factual summaries and short-form video scripts using a **local LLM** (Ollama)
4. Enables iterative revision through natural-language conversation
5. Renders **9:16 short-form videos** with narration, captions, and attribution (FFmpeg + Edge TTS)
6. Runs automated quality gates
7. Publishes to YouTube Shorts and LinkedIn after explicit user approval

**Nothing is published without explicit final approval.**

## Architecture

```
USER → Telegram Bot → Source Adapters → Source Understanding (LLM)
    → Editorial Agent → [USER APPROVAL #1] → Media Planner
    → Media Renderer (FFmpeg) → Review Engine → [USER APPROVAL #2]
    → Publishers (YouTube, LinkedIn) → Provenance DB
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| LLM | Ollama + Phi-4-mini (local) |
| TTS | Edge TTS (free) |
| Video | FFmpeg |
| Interface | Telegram Bot |
| Database | SQLite |
| Container | Docker + Docker Compose |

## Quick Start

### Prerequisites
- Docker + Docker Compose
- NVIDIA GPU drivers + NVIDIA Container Toolkit (for Ollama GPU acceleration)
- Telegram Bot token (from [@BotFather](https://t.me/BotFather))

### Setup

1. **Clone and configure:**
   ```bash
   git clone <your-repo-url>
   cd tech_content_agent
   cp .env.example .env
   # Edit .env with your Telegram bot token and user ID
   ```

2. **Start with Docker:**
   ```bash
   docker compose up -d
   ```

3. **Pull the LLM model:**
   ```bash
   docker exec tech-content-ollama ollama pull phi4-mini
   ```

4. **Verify setup:**
   ```bash
   docker exec tech-content-agent python -m src.cli verify
   ```

### Local Development (without Docker)

1. **Create virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   pip install -e ".[dev]"
   ```

2. **Initialize database:**
   ```bash
   python -m src.cli init-db
   ```

3. **Run verification:**
   ```bash
   python -m src.cli verify
   ```

## Project Structure

```
tech_content_agent/
├── config/settings.yaml     # Application configuration
├── src/
│   ├── config.py            # Configuration loader
│   ├── logger.py            # Structured logging
│   ├── cli.py               # CLI entry point
│   ├── database/models.py   # SQLite schema (8 tables)
│   ├── state/machine.py     # Job state machine
│   ├── adapters/            # Source platform adapters (Stage 2)
│   ├── agents/              # LLM agents (Stage 3)
│   ├── media/               # Video rendering (Stage 4)
│   ├── review/              # QA gates (Stage 5)
│   ├── publishers/          # Platform publishers (Stage 6)
│   └── telegram_bot/        # Telegram interface (Stage 2)
├── data/                    # Runtime data (gitignored)
├── brand/                   # Brand assets
├── tests/                   # Test suite
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Development Stages

| Stage | Description | Status |
|---|---|---|
| 1 | Foundation & Infrastructure | 🟡 In Progress |
| 2 | Telegram Bot + Source Ingestion | ⬜ Not Started |
| 3 | LLM + Editorial Agent | ⬜ Not Started |
| 4 | Video Rendering Pipeline | ⬜ Not Started |
| 5 | Review Engine + Approval | ⬜ Not Started |
| 6 | Publishing (YouTube + LinkedIn) | ⬜ Not Started |
| 7 | Polish & Testing | ⬜ Not Started |

## License

Private project — All rights reserved.

## Author

**Bimsara Gunawardana** — Mechatronics/Instrumentation Engineer
