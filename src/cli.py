"""
CLI entry point for Tech Content Agent.

Commands:
    run         Start the Telegram bot
    verify      Check system setup (DB, config, FFmpeg, Ollama)
    init-db     Initialize the database
    version     Show version info
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import click

from src import __version__
from src.config import PROJECT_ROOT, ensure_directories, load_settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration, verify_database
from src.logger import get_logger, setup_logging

logger = get_logger(__name__)


@click.group()
@click.version_option(version=__version__, prog_name="Tech Content Agent")
def main():
    """Tech Content Agent V1 — AI-assisted content production."""
    pass


@main.command()
def run():
    """Start the Telegram bot and content pipeline."""
    settings = load_settings()
    setup_logging(
        level=settings.app.log_level,
        log_format=settings.app.log_format,
        log_file=Path(settings.paths.data_dir) / "logs" / "app.log",
    )
    ensure_directories(settings)

    # Initialize database & idempotent migrations if needed
    init_database(settings.paths.db_file)
    run_v2_migration(settings.paths.db_file)
    run_phase2_migration(settings.paths.db_file)

    logger.info(
        "Starting Tech Content Agent",
        extra={"version": __version__, "debug": settings.app.debug},
    )

    click.echo(f"🚀 Tech Content Agent v{__version__}")
    click.echo("   Telegram bot starting... (not yet implemented)")
    click.echo("   Press Ctrl+C to stop.")

    # Start telegram bot
    from src.telegram_bot.bot import start_bot
    start_bot(settings)


@main.command("init-db")
def init_db():
    """Initialize the SQLite database with the full schema."""
    settings = load_settings()
    ensure_directories(settings)

    click.echo(f"📦 Initializing database at: {settings.paths.db_file}")
    init_database(settings.paths.db_file)
    run_v2_migration(settings.paths.db_file)
    run_phase2_migration(settings.paths.db_file)
    click.echo("✅ Database initialized successfully!")

    # Verify
    info = verify_database(settings.paths.db_file)
    click.echo(f"   Schema version: {info.get('schema_version', 'unknown')}")
    click.echo(f"   Tables: {len(info.get('tables', {}))}")
    for table, count in info.get("tables", {}).items():
        click.echo(f"     - {table}: {count} rows")
    click.echo(f"   Integrity: {info.get('integrity', 'unknown')}")


@main.command()
def verify():
    """Verify system setup: config, database, FFmpeg, Ollama."""
    click.echo("=" * 60)
    click.echo(f"  Tech Content Agent v{__version__} - System Verification")
    click.echo("=" * 60)
    click.echo()

    all_ok = True

    # --- 1. Configuration ---
    click.echo("[1] Configuration")
    try:
        settings = load_settings()
        click.echo(f"   [OK] Config loaded from: {PROJECT_ROOT / 'config' / 'settings.yaml'}")
        click.echo(f"   [OK] App name: {settings.app.name}")
        click.echo(f"   [OK] LLM model: {settings.llm.model}")
        click.echo(f"   [OK] TTS voice: {settings.tts.voice}")

        if settings.telegram_bot_token:
            click.echo("   [OK] Telegram bot token: configured")
        else:
            click.echo("   [WARN] Telegram bot token: NOT SET (set in .env)")
            all_ok = False

        if settings.authorized_user_ids:
            click.echo(f"   [OK] Authorized users: {len(settings.authorized_user_ids)}")
        else:
            click.echo("   [WARN] No authorized user IDs configured (set in .env)")

    except Exception as e:
        click.echo(f"   [FAIL] Config error: {e}")
        all_ok = False

    click.echo()

    # --- 2. Directories ---
    click.echo("[2] Directories")
    ensure_directories(settings)
    dirs_to_check = {
        "Data": settings.paths.data_dir,
        "Assets": settings.paths.assets_dir,
        "Renders": settings.paths.renders_dir,
        "Database": settings.paths.db_dir,
        "Brand": settings.paths.brand_dir,
    }
    for name, path in dirs_to_check.items():
        if Path(path).exists():
            click.echo(f"   [OK] {name}: {path}")
        else:
            click.echo(f"   [FAIL] {name}: {path} (MISSING)")
            all_ok = False

    click.echo()

    # --- 3. Database ---
    click.echo("[3] Database")
    db_path = settings.paths.db_file
    if Path(db_path).exists():
        info = verify_database(db_path)
        if info["status"] == "ok":
            click.echo(f"   [OK] Database: {db_path}")
            click.echo(f"   [OK] Schema version: {info['schema_version']}")
            click.echo(f"   [OK] Tables: {len(info['tables'])}")
            click.echo(f"   [OK] Integrity: {info['integrity']}")
        else:
            click.echo(f"   [FAIL] Database error: {info}")
            all_ok = False
    else:
        click.echo(f"   [WARN] Database not created yet. Run: tca init-db")
        click.echo(f"      Expected at: {db_path}")

    click.echo()

    # --- 4. FFmpeg ---
    click.echo("[4] FFmpeg")
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            version_line = result.stdout.split("\n")[0]
            click.echo(f"   [OK] {version_line}")
        else:
            click.echo("   [FAIL] FFmpeg returned error")
            all_ok = False
    except FileNotFoundError:
        click.echo("   [FAIL] FFmpeg NOT FOUND - install it or use Docker")
        click.echo("      Download: https://ffmpeg.org/download.html")
        all_ok = False
    except Exception as e:
        click.echo(f"   [FAIL] FFmpeg check failed: {e}")
        all_ok = False

    click.echo()

    # --- 5. Ollama ---
    click.echo("[5] Ollama")
    try:
        import httpx
        response = httpx.get(
            f"{settings.ollama_host}/api/tags",
            timeout=5.0,
        )
        if response.status_code == 200:
            data = response.json()
            models = [m["name"] for m in data.get("models", [])]
            click.echo(f"   [OK] Ollama server: {settings.ollama_host}")
            if models:
                click.echo(f"   [OK] Available models: {', '.join(models)}")
                if settings.llm.model in " ".join(models):
                    click.echo(f"   [OK] Target model '{settings.llm.model}' is available")
                else:
                    click.echo(
                        f"   [WARN] Target model '{settings.llm.model}' not found. "
                        f"Pull it: ollama pull {settings.llm.model}"
                    )
            else:
                click.echo(
                    f"   [WARN] No models downloaded. "
                    f"Pull one: ollama pull {settings.llm.model}"
                )
        else:
            click.echo(f"   [FAIL] Ollama returned status {response.status_code}")
            all_ok = False
    except Exception as e:
        click.echo(f"   [WARN] Ollama not reachable at {settings.ollama_host}")
        click.echo(f"      Error: {e}")
        click.echo("      This is OK if using Docker (Ollama runs as a sidecar)")

    click.echo()

    # --- 6. State Machine ---
    click.echo("[6] State Machine")
    try:
        from src.state.machine import JobState, VALID_TRANSITIONS, get_valid_next_states
        click.echo(f"   [OK] States defined: {len(JobState)}")
        click.echo(f"   [OK] Valid transitions: {len(VALID_TRANSITIONS)}")
        # Test a transition
        next_from_received = get_valid_next_states(JobState.RECEIVED)
        click.echo(f"   [OK] From RECEIVED -> {[s.value for s in next_from_received[:5]]}...")
    except Exception as e:
        click.echo(f"   [FAIL] State machine error: {e}")
        all_ok = False

    click.echo()

    # --- Summary ---
    click.echo("=" * 60)
    if all_ok:
        click.echo("  [OK] ALL CHECKS PASSED - System is ready!")
    else:
        click.echo("  [WARN] Some checks failed - see warnings above")
    click.echo("=" * 60)


@main.command()
def version():
    """Show version and system information."""
    click.echo(f"Tech Content Agent v{__version__}")
    click.echo(f"Python: {sys.version}")
    click.echo(f"Project root: {PROJECT_ROOT}")


if __name__ == "__main__":
    main()
