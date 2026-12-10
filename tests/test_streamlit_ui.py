"""Streamlit AppTest tests verifying UI rendering, error handling, and real YouTube display."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from vidscope.core.config import Settings

_APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.mark.integration
def test_streamlit_app_renders_handles_errors_and_displays_real_video() -> None:
    settings = Settings()
    if settings.database_url is None and settings.database_url_unpooled is None:
        pytest.skip("DATABASE_URL not configured in .env or environment")

    at = AppTest.from_file(_APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert any("Neon PostgreSQL: Connected" in s.value for s in at.sidebar.success)
    assert any("pgvector Extension: Enabled" in s.value for s in at.sidebar.success)

    # 1. Submit invalid YouTube URL and verify meaningful UI error
    at.text_input[0].input("https://vimeo.com/not-youtube")
    at.button[0].click().run()

    assert not at.exception
    assert any("Unsupported host" in e.value for e in at.error)

    # 2. Submit real accessible YouTube URL and verify video info + timestamped transcript display
    at.text_input[0].input("https://youtu.be/aircAruvnKk")
    at.button[0].click().run()

    assert not at.exception
    assert any("But what is a neural network?" in s.value for s in at.success)
    assert any(m.value == "3Blue1Brown" for m in at.metric)
    assert len(at.dataframe) >= 1
