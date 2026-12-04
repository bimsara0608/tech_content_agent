# Tech Content Agent V1

AI-assisted short-form video content production agent controlled through **Telegram**.  
Send a link from YouTube, TikTok, Instagram, Facebook, or LinkedIn (or upload a video directly), refine the script and voiceover interactively, render a captioned video with FFmpeg, and publish to **YouTube Shorts** or **TikTok** only after your explicit approval.

---

## Key Features

- **Telegram-first workflow** — Control the entire pipeline from chat with inline approval buttons.
- **Multi-platform ingestion** — Extracts metadata and media via `yt-dlp` from Facebook, Instagram, LinkedIn, TikTok, and YouTube, with a manual video/caption upload fallback when a platform blocks scraping.
- **Live Web Research Grounding** — Automatically searches the web (`ddgs` zero-key search, or Gemini API Google Search Grounding when `GEMINI_API_KEY` is set) before drafting scripts to pull verified specs, manufacturer names, and capabilities.
- **Duration-aware Editorial Agent (V2/V3)** — Generates structured stories, first-3-second scroll-stopping hook banners, and word-timed scripts tailored to the source video's length using any OpenAI-compatible LLM endpoint (**Groq Cloud**, **Local Ollama**, **Gemini**, or **OpenAI**), with automatic JSON retries, model fallback, and natural-language revisions.
- **Interactive TTS Narration** — Synthesizes voiceovers via `edge-tts` with live voice switching directly inside Telegram (`Steffan`, `Christopher`, `Michelle`, `Ryan`, `Sonia`, `William`).
- **FFmpeg Rendering & Loudnorm** — Mixes narration with ducked original audio, normalizes loudness to `-14 LUFS` (`loudnorm`), burns in dynamic captions and 2.5s top hook banners using `brand/font.ttf`, generates dark-slate Title Cards, animates still images with Ken Burns zoom/pan, and stitches multi-clip B-roll sequences with smooth crossfades.
- **Automated QA Review Engine (`src/review/`)** — Executes Gates A–D (source integrity, editorial originality/anti-hype check, `ffprobe` SAR/resolution + `volumedetect` loudness check, and platform compliance) before presenting the video preview.
- **Smart Publish Scheduler & SEO Publishers** — Generates front-loaded SEO titles + search tags for **YouTube Shorts** (`publishAt`), zero-link bodies + automatic first comment links for **LinkedIn**, and configurable **TikTok** `inbox` or `direct` mode, with `/queue` management.
- **Analytics Ingestion & Self-Improving Loop (`src/analytics/`, `src/agents/optimizer.py`)** — Tracks checkpoint analytics (`T+6h`, `T+24h`, `T+72h`, `T+7d`), sends 1-tap LinkedIn metric check-ins (`/logstats`), delivers weekly Monday digests (`/analytics`), and feeds top-performing hooks/timings back into future prompts.
- **Daily Trend Scout (`src/agents/scout.py`)** — Scans arXiv (`cs.RO`), GitHub, Hacker News, and optional YouTube RSS channels daily, delivering top ranked video ideas to Telegram (`/scout`) with 1-tap Draft + multi-clip B-roll support.
- **Human-in-the-loop Publishing** — Uploads to **YouTube Shorts**, **TikTok**, and **LinkedIn** only after explicit approval.
- **SQLite Provenance Tracking** — Tracks every job, state transition, revision, and asset locally in `data/db/tech_content_agent.db`.

---

## Architecture

```text
Telegram Bot ──▶ Source Adapters (yt-dlp / Manual Upload)
      │
      ▼
Editorial Agent (LLM: Groq / Ollama / OpenAI) ──▶ [Approve / Revise Script]
      │
      ▼
Edge TTS Narration ──▶ [Approve Audio / Revise / Change Voice]
      │
      ▼
Media Planner + FFmpeg Renderer ──▶ [Approve Video]
      │
      ▼
Platform Caption Agent ──▶ [Approve & Post] ──▶ YouTube Shorts / TikTok
```

---

## Pack-and-Go Setup (New PC)

### Prerequisites

1. **Git**
2. **Python 3.12+** (for local runs) — *or* **Docker + Docker Compose**
3. **FFmpeg & FFprobe** installed and available in `PATH` (automatically included if using Docker):
   - **Windows:** `winget install Gyan.FFmpeg` (then restart your terminal)
   - **macOS:** `brew install ffmpeg`
   - **Ubuntu/Debian:** `sudo apt update && sudo apt install -y ffmpeg`
4. **Telegram Bot Token & User ID:**
   - Create a bot via [@BotFather](https://t.me/BotFather) to get `TELEGRAM_BOT_TOKEN`.
   - Get your numeric Telegram user ID via [@userinfobot](https://t.me/userinfobot) for `AUTHORIZED_USER_IDS`.
5. **LLM Provider** (pick one):
   - **Groq Cloud (fastest setup, no GPU needed):** Free API key from [console.groq.com](https://console.groq.com).
   - **Local Ollama:** Install [Ollama](https://ollama.com) and run `ollama pull phi4-mini` (or use the Docker Compose `ollama` service).

---

### Option A: One-Command Local Run (Recommended)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/bimsara0608/tech_content_agent.git
   cd tech_content_agent
   ```

2. **Create and edit `.env`:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in at minimum:
   - `TELEGRAM_BOT_TOKEN`
   - `AUTHORIZED_USER_IDS`
   - `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (configured for Groq by default, or switch to `http://localhost:11434/v1` for local Ollama)

3. **Run the launcher:**
   - **Windows (PowerShell):**
     ```powershell
     .\start.ps1
     ```
     *(Or double-click `start.bat`)*
   - **Linux / macOS:**
     ```bash
     chmod +x start.sh
     ./start.sh
     ```

   The launcher automatically creates `.venv`, installs all Python dependencies (`pip install -e .`), initializes the SQLite database on first run, and starts the Telegram bot.

> **Manual Python alternative** (if you prefer running steps yourself):
> ```bash
> python -m venv .venv
> .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
> pip install -e .
> python -m src.cli init-db
> python -m src.cli verify
> python -m src.cli run
> ```

---

### Option B: Docker Compose

1. **Clone and configure `.env`:**
   ```bash
   git clone https://github.com/bimsara0608/tech_content_agent.git
   cd tech_content_agent
   cp .env.example .env
   # Edit .env with your Telegram & LLM credentials
   ```
   > If using the bundled `ollama` container instead of Groq, set `LLM_BASE_URL=http://ollama:11434/v1`, `LLM_API_KEY=ollama`, and `LLM_MODEL=phi4-mini` in `.env`. (Note: the `ollama` service in `docker-compose.yml` reserves an NVIDIA GPU; remove the `deploy.resources` block if running CPU-only or using Groq.)

2. **Build and start:**
   ```bash
   docker compose up -d --build
   ```

3. *(If using local Ollama container)* **Pull the model:**
   ```bash
   docker exec tech-content-ollama ollama pull phi4-mini
   ```

4. **Check logs / verify:**
   ```bash
   docker compose logs -f app
   docker exec tech-content-agent python -m src.cli verify
   ```

---

## Optional: Publishing & Platform Auth Setup

Credentials and OAuth tokens are **never stored in Git**. On a new PC, run these one-time setup scripts only for the platforms you want to publish to:

### 1. YouTube Shorts (`python -m src.setup_youtube`)
1. Create OAuth 2.0 Desktop credentials in Google Cloud Console (enable **YouTube Data API v3**).
2. Download the JSON file and save it as `config/youtube_client_secret.json`.
3. Run:
   ```bash
   python -m src.setup_youtube
   ```
4. Sign in via the browser window. This generates `config/youtube_token.json` (auto-refreshed on future uploads).

### 2. TikTok (`python -m src.setup_tiktok`)
1. Create an app in the TikTok Developer Portal with scopes `video.upload,video.publish,user.info.basic` and redirect URI `https://example.com/callback`.
2. Save your credentials to `config/tiktok_client_secret.json`:
   ```json
   {
     "client_key": "YOUR_CLIENT_KEY",
     "client_secret": "YOUR_CLIENT_SECRET"
   }
   ```
3. Run:
   ```bash
   python -m src.setup_tiktok
   ```
4. Authorize in the browser, copy the redirected URL containing `?code=...`, and paste it back into the terminal to save `config/tiktok_token.json`.

### 3. LinkedIn Personal Profile (`python -m src.setup_linkedin`)
1. Create an app in the [LinkedIn Developer Portal](https://www.linkedin.com/developers/apps) (LinkedIn requires linking a Company Page as app owner even when posting to your personal profile).
2. Under the **Products** tab, enable:
   - **Share on LinkedIn** (`w_member_social`)
   - **Sign In with LinkedIn using OpenID Connect** (`openid`, `profile`)
3. Under the **Auth** tab, add `http://localhost:8765/callback` under **Authorized redirect URLs**.
4. Either put `LINKEDIN_CLIENT_ID` and `LINKEDIN_CLIENT_SECRET` in `.env` (or enter them when prompted) and run:
   ```bash
   python -m src.setup_linkedin
   ```
5. Sign in with your personal LinkedIn account in the browser. This saves your access token and personal `urn:li:person:...` URN to `config/linkedin_token.json`.

---

## How to Use the Bot (Telegram Workflow)

1. **Start the bot** on your PC (`.\start.ps1`, `./start.sh`, or `docker compose up -d`).
2. Open your bot in Telegram and send `/start`.
3. **Send a video URL** from YouTube, TikTok, Instagram, Facebook, or LinkedIn.
   - If a site blocks automated extraction, the bot enters **Manual Fallback** mode — reply with the caption text and upload the video file directly in Telegram.
4. **Provide your angle/insights** when prompted (e.g., *"focus on the actuator design"*), or type `skip` to auto-generate.
5. **Review the Script** — Click **✅ Approve** or **✏️ Revise** (and send revision instructions in chat).
6. **Review the Voiceover** — Listen to the generated MP3, then click **✅ Approve Audio**, **✏️ Revise Audio**, or **🗣️ Change Voice**.
7. **Review the Rendered Video** — Watch the final FFmpeg render and click **✅ Approve Video**.
8. **Publish or Schedule** — Choose **🩳 YT Shorts**, **🎵 TikTok**, or **📎 LinkedIn**, review/revise the generated platform caption, then tap **🚀 Post Now**, **⏰ Best Time** (auto-picks the next open peak window for that platform), or **🗓️ Pick Time** (`in 2h`, `08:30`, `tomorrow 9am`, `2026-12-03 18:00`).

### Telegram Bot Commands

| Command | Description |
|---|---|
| `/start` | Verify authorization and display welcome message |
| `/status` | Show the latest job ID, source platform, and current state |
| `/history` | List the last 5 jobs and their states |
| `/queue` | View upcoming scheduled posts across platforms with cancel buttons |
| `/analytics` | View performance digest, platform stats, and learned optimization rules |
| `/logstats` | Log LinkedIn post impressions, reactions, and comments manually |
| `/scout` | Scan robotics/engineering feeds on demand and pick 1-tap Draft leads |
| `/cancel` | Cancel an active manual-fallback, schedule, metrics, or B-roll input flow |

---

## CLI Reference

Once installed (`pip install -e .`), you can run commands via `tca` or `python -m src.cli`:

```bash
python -m src.cli run       # Start the Telegram bot
python -m src.cli verify    # Check config, directories, SQLite DB, FFmpeg, and Ollama
python -m src.cli init-db   # Initialize or verify the SQLite database schema
python -m src.cli version   # Print version, Python runtime, and project root
```

---

## Configuration & Customization

- **`config/settings.yaml`** — Persona prompt (`editorial.persona`), tone, word limits, default TTS voice, video dimensions/encoding, brand colors, and publishing defaults.
- **`brand/font.ttf`** — Font used by FFmpeg `drawtext` for burned-in video captions (included in repo).
- **`.env`** — Secrets, API keys, Telegram bot token, authorized user IDs, and LLM endpoint overrides.

---

## Project Structure

```text
tech_content_agent/
├── brand/
│   └── font.ttf                 # Caption font used by FFmpeg
├── config/
│   └── settings.yaml            # Non-secret app & editorial configuration
├── data/                        # Runtime DB, downloaded assets, rendered videos (gitignored)
├── src/
│   ├── adapters/                # Platform URL extraction (yt-dlp)
│   ├── agents/                  # LLM client, editorial V2 agent, platform caption agents
│   ├── database/                # SQLite schema & initialization
│   ├── media/                   # Asset downloader, Edge TTS, media planner, FFmpeg renderer
│   ├── publishers/              # YouTube Shorts, TikTok & LinkedIn uploaders
│   ├── scheduler/               # Smart time-slot optimizer & SQLite publish queue worker
│   ├── state/                   # Job state machine
│   ├── telegram_bot/            # Bot polling, command/message/callback handlers, job manager
│   ├── cli.py                   # CLI entry point (tca)
│   ├── config.py                # YAML + .env settings loader
│   ├── setup_youtube.py         # One-time YouTube OAuth setup
│   ├── setup_tiktok.py          # One-time TikTok OAuth setup
│   └── setup_linkedin.py        # One-time LinkedIn personal-profile OAuth setup
├── tests/                       # Unit & editorial V2 test suite
├── .env.example                 # Environment variable template
├── .dockerignore                # Excludes secrets/venv/runtime data from Docker builds
├── Dockerfile                   # Python 3.12 + FFmpeg container image
├── docker-compose.yml           # App + optional GPU Ollama sidecar
├── pyproject.toml               # Package metadata & dependencies
├── start.ps1 / start.bat        # Windows one-command pack-and-go launcher
└── start.sh                     # Linux/macOS one-command pack-and-go launcher
```

---

## Troubleshooting

- **FFmpeg not found:** Ensure `ffmpeg` and `ffprobe` are in your system `PATH` (`ffmpeg -version`). On Windows, run `winget install Gyan.FFmpeg` and open a new terminal.
- **Extraction fails for a link:** Social platforms update anti-bot protections frequently. Update `yt-dlp` inside `.venv` (`pip install -U yt-dlp`) or use the bot's built-in manual fallback by sending the caption + video directly in Telegram.
- **TTS fails with HTTP 403:** Microsoft updates Edge ReadAloud tokens periodically. Upgrade `edge-tts` inside `.venv` (`pip install -U edge-tts`).
- **Secrets safety:** Never commit `.env`, `config/*_secret.json`, `config/*_token.json`, `data/*.db`, or `data/linkedin_state.json`. All of these are already excluded in `.gitignore`. When moving to a new PC, either copy those files securely offline or re-run `.env` / `setup_*.py`.

---

## Author

**Bimsara Gunawardana** — Mechatronics / Instrumentation Engineer
