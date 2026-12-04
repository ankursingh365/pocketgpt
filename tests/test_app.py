from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent          # tests/ -> repo root
APP = ROOT / "app.py"

NEEDS_MODELS = pytest.mark.skipif(not (ROOT / "checkpoints/scale_xl/final_fp16.pt").exists(),
                                  reason="needs the trained checkpoints from step 11")


@NEEDS_MODELS
def test_app_starts_and_generates_a_story(monkeypatch):
    monkeypatch.chdir(ROOT)                             # the app opens assets/, checkpoints/, results/
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception                             # every tab rendered without errors
    at.button[0].click().run()                          # press "Generate" on the first tab
    assert not at.exception
    assert "last_story" in at.session_state