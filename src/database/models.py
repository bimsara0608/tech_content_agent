"""
Database models for Tech Content Agent.

Implements the full data model from the system specification (Section 9):
- ContentJob: Core job tracking
- EditorialIteration: User/assistant conversation history
- StorySpec: Versioned editorial specifications
- Asset: Media assets with rights tracking
- Render: Rendered video artifacts
- Publication: Platform publication records
- Approval: Explicit approval audit trail
- Analytics: Post-publication metrics (V1.1)

Uses SQLite via aiosqlite for async operations.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src.logger import get_logger

logger = get_logger(__name__)

# =============================================================================
# Schema Definition
# =============================================================================

SCHEMA_VERSION = 1

# Phase 2 migration — idempotent scheduler table creation
MIGRATION_PHASE2_SCHEDULER_SQL = """
CREATE TABLE IF NOT EXISTS scheduled_posts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id           TEXT NOT NULL REFERENCES content_jobs(id) ON DELETE CASCADE,
    platform         TEXT NOT NULL,
    chat_id          INTEGER NOT NULL,
    caption_json     TEXT NOT NULL,
    video_path       TEXT NOT NULL,
    scheduled_at_utc TEXT NOT NULL,
    local_display    TEXT,
    mode             TEXT NOT NULL DEFAULT 'local_queue',
    status           TEXT NOT NULL DEFAULT 'queued',
    platform_url     TEXT,
    error_message    TEXT,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    published_at     TEXT
);

CREATE INDEX IF NOT EXISTS idx_scheduled_posts_due
    ON scheduled_posts(status, scheduled_at_utc);
CREATE INDEX IF NOT EXISTS idx_scheduled_posts_job
    ON scheduled_posts(job_id);
"""

# Phase 2 Milestone 4 migration — analytics checkpoints + optimizer cache
MIGRATION_PHASE2_ANALYTICS_SQL = """
CREATE TABLE IF NOT EXISTS analytics_tasks (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    publication_id    INTEGER NOT NULL REFERENCES publications(id) ON DELETE CASCADE,
    job_id            TEXT NOT NULL REFERENCES content_jobs(id) ON DELETE CASCADE,
    platform          TEXT NOT NULL,
    checkpoint_label  TEXT NOT NULL,
    checkpoint_hours  INTEGER NOT NULL,
    due_at_utc        TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'pending',
    attempts          INTEGER NOT NULL DEFAULT 0,
    last_error        TEXT,
    completed_at      TEXT,
    created_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE(publication_id, checkpoint_label)
);

CREATE INDEX IF NOT EXISTS idx_analytics_tasks_due
    ON analytics_tasks(status, due_at_utc);
CREATE INDEX IF NOT EXISTS idx_analytics_tasks_job
    ON analytics_tasks(job_id);

CREATE TABLE IF NOT EXISTS agent_metadata (
    key         TEXT PRIMARY KEY,
    value_json  TEXT NOT NULL,
    updated_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
"""

# Phase 2 Milestone 5 migration — Daily Trend Scout leads
MIGRATION_PHASE2_SCOUT_SQL = """
CREATE TABLE IF NOT EXISTS scout_leads (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_date      TEXT NOT NULL,
    source_kind      TEXT NOT NULL,
    title            TEXT NOT NULL,
    summary          TEXT,
    source_url       TEXT NOT NULL,
    media_url        TEXT,
    media_type       TEXT DEFAULT 'article',
    score            REAL DEFAULT 0.0,
    pitch            TEXT,
    status           TEXT NOT NULL DEFAULT 'new',
    job_id           TEXT REFERENCES content_jobs(id) ON DELETE SET NULL,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE(digest_date, source_url)
);

CREATE INDEX IF NOT EXISTS idx_scout_leads_date
    ON scout_leads(digest_date, status);
"""

# V2 migration — adds columns without breaking existing data
MIGRATION_V2_SQL = """
-- Add video duration to content_jobs (editorial agent needs this)
ALTER TABLE content_jobs ADD COLUMN video_duration_seconds REAL;

-- Add V2 editorial fields to story_specs (stored as JSON blobs)
ALTER TABLE story_specs ADD COLUMN attribution TEXT;     -- JSON: AttributionSpec
ALTER TABLE story_specs ADD COLUMN narration_spec TEXT;  -- JSON: NarrationSpec
ALTER TABLE story_specs ADD COLUMN source_duration REAL;
ALTER TABLE story_specs ADD COLUMN target_output_duration REAL;
ALTER TABLE story_specs ADD COLUMN loop_count INTEGER DEFAULT 1;
ALTER TABLE story_specs ADD COLUMN visual_hook_banner TEXT;
"""

SCHEMA_SQL = """
-- ============================================================================
-- ContentJob: Core job entity tracking the full lifecycle
-- ============================================================================
CREATE TABLE IF NOT EXISTS content_jobs (
    id                  TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    
    -- Source information
    source_url          TEXT NOT NULL,
    source_platform     TEXT,          -- facebook, instagram, linkedin, tiktok
    source_author       TEXT,
    source_caption      TEXT,
    source_metadata     TEXT,          -- JSON blob
    source_media_refs   TEXT,          -- JSON array of asset IDs
    extraction_status   TEXT DEFAULT 'pending',  -- pending, success, partial, failed
    
    -- State management
    current_state       TEXT NOT NULL DEFAULT 'RECEIVED',
    previous_state      TEXT,
    state_changed_at    TEXT,
    
    -- Story spec reference
    story_spec_version  INTEGER DEFAULT 0,
    
    -- User session
    user_session_id     TEXT,
    telegram_chat_id    INTEGER,
    telegram_message_id INTEGER,
    
    -- Correlation
    correlation_id      TEXT UNIQUE,
    
    -- Error tracking
    error_message       TEXT,
    retry_count         INTEGER DEFAULT 0,
    
    -- Archival
    archived_at         TEXT
);

CREATE INDEX IF NOT EXISTS idx_content_jobs_state ON content_jobs(current_state);
CREATE INDEX IF NOT EXISTS idx_content_jobs_url ON content_jobs(source_url);
CREATE INDEX IF NOT EXISTS idx_content_jobs_correlation ON content_jobs(correlation_id);
CREATE INDEX IF NOT EXISTS idx_content_jobs_created ON content_jobs(created_at);

-- ============================================================================
-- EditorialIteration: Conversation history for revision loop
-- ============================================================================
CREATE TABLE IF NOT EXISTS editorial_iterations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id          TEXT NOT NULL REFERENCES content_jobs(id) ON DELETE CASCADE,
    iteration_id    INTEGER NOT NULL,  -- Sequential per job
    
    -- Conversation content
    user_message    TEXT,              -- What the user said
    assistant_draft TEXT,              -- What the agent responded with
    
    -- Metadata
    timestamp       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    approved        INTEGER DEFAULT 0, -- 0 = not approved, 1 = approved
    
    UNIQUE(job_id, iteration_id)
);

CREATE INDEX IF NOT EXISTS idx_editorial_job ON editorial_iterations(job_id);

-- ============================================================================
-- StorySpec: Versioned editorial specification
-- ============================================================================
CREATE TABLE IF NOT EXISTS story_specs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id              TEXT NOT NULL REFERENCES content_jobs(id) ON DELETE CASCADE,
    version             INTEGER NOT NULL,
    
    -- Source-derived facts
    source_facts        TEXT,          -- JSON array
    inferred_facts      TEXT,          -- JSON array
    
    -- User editorial input
    user_observations   TEXT,          -- JSON array
    
    -- Generated content
    topic               TEXT,
    novelty             TEXT,
    editorial_angle     TEXT,
    audience            TEXT,
    hook                TEXT,
    script              TEXT,          -- JSON array of script segments
    visual_beats        TEXT,          -- JSON array of visual beat descriptions
    
    -- Metadata
    attribution         TEXT,          -- JSON object
    risk_flags          TEXT,          -- JSON array
    confidence          REAL DEFAULT 0.0,
    technical_domain    TEXT,          -- robotics, AI, drones, etc.
    
    -- Timestamps
    created_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    
    UNIQUE(job_id, version)
);

CREATE INDEX IF NOT EXISTS idx_story_specs_job ON story_specs(job_id);

-- ============================================================================
-- Asset: Media assets with provenance and rights tracking
-- ============================================================================
CREATE TABLE IF NOT EXISTS assets (
    id              TEXT PRIMARY KEY,
    job_id          TEXT REFERENCES content_jobs(id) ON DELETE SET NULL,
    
    -- Asset information
    type            TEXT NOT NULL,     -- source_video, source_image, generated_graphic, 
                                      -- branding, stock, user_uploaded
    origin          TEXT,              -- URL or description of where it came from
    
    -- Rights management
    rights_status   TEXT DEFAULT 'unknown',  -- unknown, permitted, restricted, 
                                             -- public_domain, user_owned, generated
    rights_notes    TEXT,
    
    -- File information
    checksum        TEXT,              -- SHA-256
    local_path      TEXT,
    file_size       INTEGER,
    mime_type       TEXT,
    duration_seconds REAL,             -- For video/audio
    width           INTEGER,
    height          INTEGER,
    
    -- Platform permissions
    allowed_platforms TEXT,             -- JSON array, null = all
    
    -- Timestamps
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_assets_job ON assets(job_id);
CREATE INDEX IF NOT EXISTS idx_assets_type ON assets(type);

-- ============================================================================
-- Render: Rendered video artifacts
-- ============================================================================
CREATE TABLE IF NOT EXISTS renders (
    id                  TEXT PRIMARY KEY,
    job_id              TEXT NOT NULL REFERENCES content_jobs(id) ON DELETE CASCADE,
    
    -- Version tracking
    story_spec_version  INTEGER NOT NULL,
    render_version      INTEGER NOT NULL,
    
    -- Target platform
    platform            TEXT NOT NULL,  -- master, youtube, linkedin, instagram, 
                                       -- facebook, tiktok
    
    -- File information
    file_path           TEXT,
    file_size           INTEGER,
    checksum            TEXT,           -- SHA-256 of rendered file
    
    -- Technical metadata
    duration_seconds    REAL,
    width               INTEGER,
    height              INTEGER,
    fps                 INTEGER,
    video_codec         TEXT,
    audio_codec         TEXT,
    
    -- Review results (JSON)
    review_results      TEXT,           -- JSON object with gate results
    review_passed       INTEGER DEFAULT 0,
    
    -- Timestamps
    created_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    
    UNIQUE(job_id, render_version, platform)
);

CREATE INDEX IF NOT EXISTS idx_renders_job ON renders(job_id);

-- ============================================================================
-- Publication: Platform publication records
-- ============================================================================
CREATE TABLE IF NOT EXISTS publications (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id          TEXT NOT NULL REFERENCES content_jobs(id) ON DELETE CASCADE,
    render_id       TEXT REFERENCES renders(id),
    
    -- Platform information
    platform        TEXT NOT NULL,     -- youtube, linkedin, instagram, facebook, tiktok
    account         TEXT,              -- Account/channel identifier
    
    -- Platform response
    platform_post_id TEXT,             -- Post/video ID from the platform
    platform_url    TEXT,              -- Direct URL to the published post
    
    -- Status tracking
    status          TEXT NOT NULL DEFAULT 'pending',  -- pending, uploading, processing,
                                                     -- published, failed, rolled_back
    error_message   TEXT,
    
    -- Metadata sent to platform
    title           TEXT,
    description     TEXT,
    tags            TEXT,              -- JSON array
    privacy_status  TEXT,
    
    -- Timestamps
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    published_at    TEXT,
    
    -- Idempotency
    idempotency_key TEXT UNIQUE        -- Prevents duplicate publications
);

CREATE INDEX IF NOT EXISTS idx_publications_job ON publications(job_id);
CREATE INDEX IF NOT EXISTS idx_publications_platform ON publications(platform);
CREATE INDEX IF NOT EXISTS idx_publications_status ON publications(status);

-- ============================================================================
-- Approval: Explicit approval audit trail
-- ============================================================================
CREATE TABLE IF NOT EXISTS approvals (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id              TEXT NOT NULL REFERENCES content_jobs(id) ON DELETE CASCADE,
    
    -- Approval details
    type                TEXT NOT NULL,  -- content, video, publication
    actor               TEXT NOT NULL DEFAULT 'user',
    
    -- What was approved
    artifact_version    INTEGER,        -- StorySpec version or render version
    artifact_type       TEXT,           -- story_spec, render
    artifact_id         TEXT,           -- Reference to the specific artifact
    
    -- Confirmation
    explicit_confirmation INTEGER NOT NULL DEFAULT 1,
    confirmation_message TEXT,          -- e.g., "APPROVE", "PUBLISH"
    
    -- Timestamps
    timestamp           TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_approvals_job ON approvals(job_id);
CREATE INDEX IF NOT EXISTS idx_approvals_type ON approvals(type);

-- ============================================================================
-- Analytics: Post-publication metrics (populated in V1.1)
-- ============================================================================
CREATE TABLE IF NOT EXISTS analytics (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    publication_id  INTEGER REFERENCES publications(id),
    job_id          TEXT REFERENCES content_jobs(id),
    
    -- Platform info
    platform        TEXT NOT NULL,
    post_id         TEXT,
    
    -- Metrics
    timestamp       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    views           INTEGER DEFAULT 0,
    likes           INTEGER DEFAULT 0,
    comments        INTEGER DEFAULT 0,
    shares          INTEGER DEFAULT 0,
    saves           INTEGER DEFAULT 0,
    followers_delta INTEGER DEFAULT 0,
    profile_views_delta INTEGER DEFAULT 0,
    
    -- Raw response from platform
    raw_data        TEXT               -- JSON blob
);

CREATE INDEX IF NOT EXISTS idx_analytics_publication ON analytics(publication_id);
CREATE INDEX IF NOT EXISTS idx_analytics_platform ON analytics(platform);

-- ============================================================================
-- Schema version tracking
-- ============================================================================
CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER PRIMARY KEY,
    applied_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    description TEXT
);
"""


# =============================================================================
# Database Initialization
# =============================================================================

def init_database(db_path: str | Path) -> None:
    """
    Initialize the SQLite database with the full schema.

    Creates the database file and all tables if they don't exist.
    Tracks schema version for future migrations.

    Args:
        db_path: Path to the SQLite database file.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Initializing database",
        extra={"db_path": str(db_path), "schema_version": SCHEMA_VERSION},
    )

    conn = sqlite3.connect(str(db_path))
    try:
        # Enable WAL mode for better concurrent read performance
        conn.execute("PRAGMA journal_mode=WAL")
        # Enable foreign key constraints
        conn.execute("PRAGMA foreign_keys=ON")

        # Execute schema
        conn.executescript(SCHEMA_SQL)

        # Record schema version
        conn.execute(
            "INSERT OR IGNORE INTO schema_version (version, description) VALUES (?, ?)",
            (SCHEMA_VERSION, "Initial schema - all 8 core tables"),
        )
        conn.commit()

        logger.info(
            "Database initialized successfully",
            extra={"tables_created": 8, "schema_version": SCHEMA_VERSION},
        )
    finally:
        conn.close()


def _apply_alter_statements(conn: sqlite3.Connection, statements: list[str]) -> None:
    """Run ALTER TABLE statements individually, ignoring already-existing columns."""
    for stmt in statements:
        try:
            conn.execute(stmt)
            logger.info(f"Migration applied: {stmt[:60]}...")
        except sqlite3.OperationalError as e:
            if "duplicate column name" in str(e).lower():
                pass  # Column already exists — idempotent skip
            else:
                raise


def run_v2_migration(db_path: str | Path) -> None:
    """
    Apply the V2 schema migration to an existing database.

    Uses individual ALTER TABLE statements wrapped in try/except so that
    columns which already exist are silently skipped. This makes the migration
    fully idempotent and safe to run on existing production data.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        logger.warning(f"DB not found at {db_path}, skipping V2 migration")
        return

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        _apply_alter_statements(
            conn,
            [
                "ALTER TABLE content_jobs ADD COLUMN video_duration_seconds REAL",
                "ALTER TABLE story_specs ADD COLUMN attribution TEXT",
                "ALTER TABLE story_specs ADD COLUMN narration_spec TEXT",
                "ALTER TABLE story_specs ADD COLUMN source_duration REAL",
                "ALTER TABLE story_specs ADD COLUMN target_output_duration REAL",
                "ALTER TABLE story_specs ADD COLUMN loop_count INTEGER DEFAULT 1",
                "ALTER TABLE story_specs ADD COLUMN visual_hook_banner TEXT",
            ],
        )
        conn.commit()
        logger.info("V2 migration complete")
    finally:
        conn.close()


def run_phase2_migration(db_path: str | Path) -> None:
    """
    Apply Phase 2 scheduler, analytics, and Milestone 3 editorial schema updates
    to an existing or newly initialized database. Fully idempotent.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        logger.warning(f"DB not found at {db_path}, skipping Phase 2 migration")
        return

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(MIGRATION_PHASE2_SCHEDULER_SQL)
        conn.executescript(MIGRATION_PHASE2_ANALYTICS_SQL)
        conn.executescript(MIGRATION_PHASE2_SCOUT_SQL)
        _apply_alter_statements(
            conn,
            [
                "ALTER TABLE story_specs ADD COLUMN visual_hook_banner TEXT",
            ],
        )
        conn.commit()
        logger.info("Phase 2 migration complete")
    finally:
        conn.close()


def verify_database(db_path: str | Path) -> dict:
    """
    Verify database integrity and return table information.

    Returns:
        Dict with table names, row counts, and schema version.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        return {"status": "not_found", "path": str(db_path)}

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON")

        # Get all tables
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name != 'sqlite_sequence' ORDER BY name"
        ).fetchall()
        table_names = [t[0] for t in tables]

        # Get row counts
        table_info = {}
        for table_name in table_names:
            count = conn.execute(f"SELECT COUNT(*) FROM [{table_name}]").fetchone()[0]
            table_info[table_name] = count

        # Get schema version
        version = 0
        if "schema_version" in table_names:
            row = conn.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone()
            version = row[0] if row and row[0] else 0

        # Integrity check
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]

        return {
            "status": "ok",
            "path": str(db_path),
            "schema_version": version,
            "tables": table_info,
            "integrity": integrity,
        }
    finally:
        conn.close()
