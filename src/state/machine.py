"""
State machine for ContentJob lifecycle.

Implements the state transitions defined in the system specification (Section 8).
Every state transition is validated, logged, and persisted.

States:
    RECEIVED → INGESTING → SOURCE_READY → ANALYZING → DRAFT_READY →
    WAITING_CONTENT_APPROVAL → CONTENT_APPROVED → MEDIA_PLANNING →
    RENDERING → AUTOMATED_REVIEW → VIDEO_READY_FOR_USER → FINAL_APPROVED →
    PUBLISHING → PUBLISHED → ARCHIVED

Failure branches:
    ANY_STATE → NEEDS_USER_INPUT
    ANY_STATE → BLOCKED
    ANY_STATE → FAILED_RETRYABLE
    ANY_STATE → CANCELLED

Rules:
    - No publish from DRAFT_READY
    - No publish from CONTENT_APPROVED
    - No publish from VIDEO_READY_FOR_USER
    - Only FINAL_APPROVED can enter PUBLISHING
    - Core-story change after CONTENT_APPROVED → CONTENT_REVISION
    - Media-only change after VIDEO_READY → RENDERING (without invalidating StorySpec)
"""

from __future__ import annotations

from enum import StrEnum
from typing import NamedTuple

from src.logger import get_logger

logger = get_logger(__name__)


class JobState(StrEnum):
    """All possible states for a ContentJob."""

    # Happy path
    RECEIVED = "RECEIVED"
    INGESTING = "INGESTING"
    SOURCE_READY = "SOURCE_READY"
    ANALYZING = "ANALYZING"
    DRAFT_READY = "DRAFT_READY"
    WAITING_CONTENT_APPROVAL = "WAITING_CONTENT_APPROVAL"
    CONTENT_REVISION = "CONTENT_REVISION"
    CONTENT_APPROVED = "CONTENT_APPROVED"
    MEDIA_PLANNING = "MEDIA_PLANNING"
    WAITING_AUDIO_APPROVAL = "WAITING_AUDIO_APPROVAL"
    AUDIO_APPROVED = "AUDIO_APPROVED"
    RENDERING = "RENDERING"
    AUTOMATED_REVIEW = "AUTOMATED_REVIEW"
    VIDEO_READY_FOR_USER = "VIDEO_READY_FOR_USER"
    VIDEO_REVISION = "VIDEO_REVISION"
    FINAL_APPROVED = "FINAL_APPROVED"
    WAITING_PLATFORM_SELECTION = "WAITING_PLATFORM_SELECTION"
    WAITING_CAPTION_APPROVAL = "WAITING_CAPTION_APPROVAL"
    PUBLISHING = "PUBLISHING"
    PUBLISHED = "PUBLISHED"
    ARCHIVED = "ARCHIVED"

    # Failure / interruption states
    NEEDS_USER_INPUT = "NEEDS_USER_INPUT"
    BLOCKED = "BLOCKED"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    CANCELLED = "CANCELLED"


class Transition(NamedTuple):
    """A valid state transition."""
    from_state: JobState
    to_state: JobState
    description: str


# =============================================================================
# Valid Transitions
# =============================================================================

VALID_TRANSITIONS: set[tuple[JobState, JobState]] = set()

_TRANSITIONS: list[Transition] = [
    # --- Happy path ---
    Transition(JobState.RECEIVED, JobState.INGESTING, "Start source ingestion"),
    Transition(JobState.INGESTING, JobState.SOURCE_READY, "Source extraction complete"),
    Transition(JobState.SOURCE_READY, JobState.ANALYZING, "Start LLM analysis"),
    Transition(JobState.ANALYZING, JobState.DRAFT_READY, "Draft generated"),
    Transition(JobState.DRAFT_READY, JobState.WAITING_CONTENT_APPROVAL, "Present draft to user"),
    Transition(
        JobState.WAITING_CONTENT_APPROVAL,
        JobState.CONTENT_APPROVED,
        "User approved content",
    ),
    Transition(
        JobState.WAITING_CONTENT_APPROVAL,
        JobState.CONTENT_REVISION,
        "User requested revision",
    ),
    Transition(JobState.CONTENT_REVISION, JobState.ANALYZING, "Re-analyze with revisions"),
    Transition(JobState.CONTENT_APPROVED, JobState.MEDIA_PLANNING, "Start media planning"),
    Transition(JobState.MEDIA_PLANNING, JobState.WAITING_AUDIO_APPROVAL, "Wait for audio preview approval"),
    Transition(JobState.WAITING_AUDIO_APPROVAL, JobState.AUDIO_APPROVED, "Audio approved by user"),
    Transition(JobState.WAITING_AUDIO_APPROVAL, JobState.CONTENT_REVISION, "Audio rejected, user requested revision"),
    Transition(JobState.AUDIO_APPROVED, JobState.RENDERING, "Start video rendering"),
    Transition(JobState.RENDERING, JobState.AUTOMATED_REVIEW, "Render complete, checking duration"),
    Transition(
        JobState.AUTOMATED_REVIEW,
        JobState.VIDEO_READY_FOR_USER,
        "Review passed, present to user",
    ),
    Transition(
        JobState.AUTOMATED_REVIEW,
        JobState.RENDERING,
        "Review failed, re-render",
    ),
    Transition(
        JobState.VIDEO_READY_FOR_USER,
        JobState.FINAL_APPROVED,
        "User approved final video",
    ),
    Transition(
        JobState.VIDEO_READY_FOR_USER,
        JobState.VIDEO_REVISION,
        "User requested video revision",
    ),
    Transition(
        JobState.VIDEO_REVISION,
        JobState.RENDERING,
        "Re-render after video revision (StorySpec unchanged)",
    ),
    Transition(
        JobState.VIDEO_REVISION,
        JobState.CONTENT_REVISION,
        "Core story change during video revision",
    ),
    Transition(JobState.FINAL_APPROVED, JobState.WAITING_PLATFORM_SELECTION, "Prompt user to select a platform"),
    Transition(JobState.WAITING_PLATFORM_SELECTION, JobState.WAITING_CAPTION_APPROVAL, "Generate caption and wait for user approval"),
    Transition(JobState.WAITING_CAPTION_APPROVAL, JobState.WAITING_CAPTION_APPROVAL, "Caption revision requested"),
    Transition(JobState.WAITING_CAPTION_APPROVAL, JobState.PUBLISHING, "Caption approved, start publishing to selected platform"),
    Transition(JobState.PUBLISHING, JobState.WAITING_PLATFORM_SELECTION, "Upload successful, loop back to allow cross-posting"),
    Transition(JobState.WAITING_PLATFORM_SELECTION, JobState.PUBLISHED, "User clicked Finish Publishing"),
    Transition(JobState.PUBLISHED, JobState.ARCHIVED, "Job archived"),

    # --- Failure transitions (from any non-terminal state) ---
    # These are registered dynamically below
]

# Register happy-path transitions
for t in _TRANSITIONS:
    VALID_TRANSITIONS.add((t.from_state, t.to_state))

# All non-terminal states can transition to failure states
_NON_TERMINAL_STATES = {
    s for s in JobState
    if s not in {JobState.ARCHIVED, JobState.CANCELLED}
}

_FAILURE_STATES = {
    JobState.NEEDS_USER_INPUT,
    JobState.BLOCKED,
    JobState.FAILED_RETRYABLE,
    JobState.CANCELLED,
}

for from_state in _NON_TERMINAL_STATES:
    for fail_state in _FAILURE_STATES:
        VALID_TRANSITIONS.add((from_state, fail_state))

# Recovery: failure states can return to certain states
_RECOVERY_TARGETS = {
    JobState.RECEIVED,
    JobState.INGESTING,
    JobState.ANALYZING,
    JobState.RENDERING,
    JobState.PUBLISHING,
}

for fail_state in {JobState.NEEDS_USER_INPUT, JobState.BLOCKED, JobState.FAILED_RETRYABLE}:
    for target in _RECOVERY_TARGETS:
        VALID_TRANSITIONS.add((fail_state, target))


# =============================================================================
# State Machine
# =============================================================================

class InvalidTransitionError(Exception):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, from_state: JobState, to_state: JobState, job_id: str = ""):
        self.from_state = from_state
        self.to_state = to_state
        self.job_id = job_id
        super().__init__(
            f"Invalid transition: {from_state} → {to_state}"
            + (f" (job: {job_id})" if job_id else "")
        )


def can_transition(from_state: JobState, to_state: JobState) -> bool:
    """Check if a state transition is valid."""
    return (from_state, to_state) in VALID_TRANSITIONS


def validate_transition(
    from_state: JobState,
    to_state: JobState,
    job_id: str = "",
) -> None:
    """
    Validate a state transition, raising InvalidTransitionError if invalid.

    Also enforces business rules:
    - Only FINAL_APPROVED can enter PUBLISHING
    - No publish from DRAFT_READY, CONTENT_APPROVED, or VIDEO_READY_FOR_USER
    """
    # Rule: Only WAITING_CAPTION_APPROVAL can enter PUBLISHING
    if to_state == JobState.PUBLISHING and from_state != JobState.WAITING_CAPTION_APPROVAL:
        raise InvalidTransitionError(from_state, to_state, job_id)

    if not can_transition(from_state, to_state):
        raise InvalidTransitionError(from_state, to_state, job_id)


def get_valid_next_states(current_state: JobState) -> list[JobState]:
    """Get all valid states that can be transitioned to from the current state."""
    return sorted([
        to_state for (from_state, to_state) in VALID_TRANSITIONS
        if from_state == current_state
    ], key=lambda s: s.value)


def is_terminal_state(state: JobState) -> bool:
    """Check if a state is terminal (no further transitions possible)."""
    return state in {JobState.ARCHIVED, JobState.CANCELLED}


def is_failure_state(state: JobState) -> bool:
    """Check if a state represents a failure or interruption."""
    return state in _FAILURE_STATES


def is_user_action_required(state: JobState) -> bool:
    """Check if the current state requires user input to proceed."""
    return state in {
        JobState.WAITING_CONTENT_APPROVAL,
        JobState.VIDEO_READY_FOR_USER,
        JobState.NEEDS_USER_INPUT,
        JobState.CONTENT_REVISION,
        JobState.VIDEO_REVISION,
        JobState.WAITING_PLATFORM_SELECTION,
        JobState.WAITING_CAPTION_APPROVAL,
    }
