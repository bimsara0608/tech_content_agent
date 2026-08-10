"""
Stage 1 Foundation Tests.

Verifies:
- Configuration loading
- Database initialization and schema
- State machine transitions
- Logging framework
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


class TestConfig:
    """Test configuration loading."""

    def test_load_settings_defaults(self):
        """Settings should load with sensible defaults even without files."""
        from src.config import Settings
        settings = Settings()
        assert settings.app.name == "Tech Content Agent"
        assert settings.llm.model == "phi4-mini"
        assert settings.tts.voice == "en-US-GuyNeural"
        assert settings.video.width == 1080
        assert settings.video.height == 1920

    def test_paths_resolve(self):
        """Paths should resolve relative to project root."""
        from src.config import PathsConfig
        config = PathsConfig()
        resolved = config.resolve(Path("/test/root"))
        assert resolved.data_dir == str(Path("/test/root/data"))
        assert resolved.db_file == str(Path("/test/root/data/db/tech_content_agent.db"))

    def test_load_settings_from_yaml(self, tmp_path):
        """Settings should load from a YAML file."""
        import yaml
        from src.config import load_settings

        yaml_content = {
            "app": {"name": "Test Agent", "debug": True},
            "llm": {"model": "test-model"},
        }
        yaml_path = tmp_path / "settings.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(yaml_content, f)

        settings = load_settings(yaml_path=yaml_path, project_root=tmp_path)
        assert settings.app.name == "Test Agent"
        assert settings.app.debug is True
        assert settings.llm.model == "test-model"

    def test_ensure_directories(self, tmp_path):
        """ensure_directories should create all required dirs."""
        from src.config import Settings, ensure_directories

        settings = Settings()
        settings.paths = settings.paths.resolve(tmp_path)
        ensure_directories(settings)

        assert Path(settings.paths.data_dir).exists()
        assert Path(settings.paths.assets_dir).exists()
        assert Path(settings.paths.renders_dir).exists()
        assert Path(settings.paths.db_dir).exists()


class TestDatabase:
    """Test database initialization and schema."""

    def test_init_database(self, tmp_path):
        """Database should be created with all tables."""
        from src.database.models import init_database, verify_database

        db_path = tmp_path / "test.db"
        init_database(db_path)

        info = verify_database(db_path)
        assert info["status"] == "ok"
        assert info["schema_version"] == 1
        assert info["integrity"] == "ok"

        # Check all 9 tables exist (8 data + 1 schema_version)
        expected_tables = {
            "content_jobs",
            "editorial_iterations",
            "story_specs",
            "assets",
            "renders",
            "publications",
            "approvals",
            "analytics",
            "schema_version",
        }
        assert set(info["tables"].keys()) == expected_tables

    def test_init_database_idempotent(self, tmp_path):
        """Running init twice should not cause errors."""
        from src.database.models import init_database, verify_database

        db_path = tmp_path / "test.db"
        init_database(db_path)
        init_database(db_path)  # Second call should be fine

        info = verify_database(db_path)
        assert info["status"] == "ok"

    def test_verify_missing_database(self, tmp_path):
        """Verifying a non-existent DB should return not_found."""
        from src.database.models import verify_database

        info = verify_database(tmp_path / "nonexistent.db")
        assert info["status"] == "not_found"

    def test_foreign_keys_work(self, tmp_path):
        """Foreign key constraints should be enforced."""
        import sqlite3
        from src.database.models import init_database

        db_path = tmp_path / "test.db"
        init_database(db_path)

        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA foreign_keys=ON")

        # Inserting an editorial iteration for a non-existent job should fail
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO editorial_iterations (job_id, iteration_id, user_message) "
                "VALUES ('nonexistent-job', 1, 'test')"
            )
        conn.close()


class TestStateMachine:
    """Test state machine transitions."""

    def test_happy_path_transitions(self):
        """All happy-path transitions should be valid."""
        from src.state.machine import JobState, can_transition

        happy_path = [
            (JobState.RECEIVED, JobState.INGESTING),
            (JobState.INGESTING, JobState.SOURCE_READY),
            (JobState.SOURCE_READY, JobState.ANALYZING),
            (JobState.ANALYZING, JobState.DRAFT_READY),
            (JobState.DRAFT_READY, JobState.WAITING_CONTENT_APPROVAL),
            (JobState.WAITING_CONTENT_APPROVAL, JobState.CONTENT_APPROVED),
            (JobState.CONTENT_APPROVED, JobState.MEDIA_PLANNING),
            (JobState.MEDIA_PLANNING, JobState.RENDERING),
            (JobState.RENDERING, JobState.AUTOMATED_REVIEW),
            (JobState.AUTOMATED_REVIEW, JobState.VIDEO_READY_FOR_USER),
            (JobState.VIDEO_READY_FOR_USER, JobState.FINAL_APPROVED),
            (JobState.FINAL_APPROVED, JobState.PUBLISHING),
            (JobState.PUBLISHING, JobState.PUBLISHED),
            (JobState.PUBLISHED, JobState.ARCHIVED),
        ]

        for from_state, to_state in happy_path:
            assert can_transition(from_state, to_state), (
                f"Expected valid: {from_state} → {to_state}"
            )

    def test_revision_loop(self):
        """Content revision loop should work."""
        from src.state.machine import JobState, can_transition

        assert can_transition(
            JobState.WAITING_CONTENT_APPROVAL, JobState.CONTENT_REVISION
        )
        assert can_transition(JobState.CONTENT_REVISION, JobState.ANALYZING)

    def test_video_revision_loop(self):
        """Video revision should allow re-render or full re-draft."""
        from src.state.machine import JobState, can_transition

        assert can_transition(
            JobState.VIDEO_READY_FOR_USER, JobState.VIDEO_REVISION
        )
        # Re-render only
        assert can_transition(JobState.VIDEO_REVISION, JobState.RENDERING)
        # Core story change — go back to content revision
        assert can_transition(JobState.VIDEO_REVISION, JobState.CONTENT_REVISION)

    def test_no_publish_without_final_approval(self):
        """Publishing should only be possible from FINAL_APPROVED."""
        from src.state.machine import JobState, validate_transition, InvalidTransitionError

        # These should all fail
        for invalid_source in [
            JobState.DRAFT_READY,
            JobState.CONTENT_APPROVED,
            JobState.VIDEO_READY_FOR_USER,
            JobState.RECEIVED,
        ]:
            with pytest.raises(InvalidTransitionError):
                validate_transition(invalid_source, JobState.PUBLISHING)

        # This should succeed
        validate_transition(JobState.FINAL_APPROVED, JobState.PUBLISHING)

    def test_failure_transitions(self):
        """Any non-terminal state should transition to failure states."""
        from src.state.machine import JobState, can_transition

        for failure_state in [
            JobState.CANCELLED,
            JobState.FAILED_RETRYABLE,
            JobState.BLOCKED,
            JobState.NEEDS_USER_INPUT,
        ]:
            assert can_transition(JobState.RENDERING, failure_state)
            assert can_transition(JobState.ANALYZING, failure_state)

    def test_invalid_transitions_rejected(self):
        """Invalid transitions should be rejected."""
        from src.state.machine import JobState, can_transition

        # Can't go backwards in happy path
        assert not can_transition(JobState.SOURCE_READY, JobState.RECEIVED)
        # Can't skip states
        assert not can_transition(JobState.RECEIVED, JobState.CONTENT_APPROVED)

    def test_terminal_state_detection(self):
        """Terminal states should be correctly identified."""
        from src.state.machine import JobState, is_terminal_state

        assert is_terminal_state(JobState.ARCHIVED)
        assert is_terminal_state(JobState.CANCELLED)
        assert not is_terminal_state(JobState.PUBLISHED)

    def test_user_action_required_detection(self):
        """States requiring user action should be identified."""
        from src.state.machine import JobState, is_user_action_required

        assert is_user_action_required(JobState.WAITING_CONTENT_APPROVAL)
        assert is_user_action_required(JobState.VIDEO_READY_FOR_USER)
        assert not is_user_action_required(JobState.RENDERING)


class TestLogging:
    """Test logging framework."""

    def test_structured_json_formatter(self):
        """JSON formatter should produce valid JSON."""
        import json
        import logging
        from io import StringIO

        from src.logger import StructuredJsonFormatter, set_correlation_id

        set_correlation_id("test-job-123")

        handler = logging.StreamHandler(StringIO())
        handler.setFormatter(StructuredJsonFormatter())

        test_logger = logging.getLogger("test.json_format")
        test_logger.addHandler(handler)
        test_logger.setLevel(logging.DEBUG)

        test_logger.info("Test message", extra={"platform": "youtube"})

        output = handler.stream.getvalue()
        parsed = json.loads(output.strip())

        assert parsed["level"] == "INFO"
        assert parsed["message"] == "Test message"
        assert parsed["correlation_id"] == "test-job-123"
        assert parsed["extra"]["platform"] == "youtube"

        # Cleanup
        test_logger.removeHandler(handler)

    def test_correlation_id_context(self):
        """Correlation ID should work with context variables."""
        from src.logger import set_correlation_id, get_correlation_id

        set_correlation_id("job-abc")
        assert get_correlation_id() == "job-abc"

        set_correlation_id("job-xyz")
        assert get_correlation_id() == "job-xyz"
