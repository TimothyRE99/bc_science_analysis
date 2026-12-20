"""Generic constants used in more than one place."""

from datetime import datetime, UTC

HEASARC_DT_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"
MISSION_OFFSET_SECONDS = datetime(2025, 1, 1, tzinfo=UTC).timestamp()
