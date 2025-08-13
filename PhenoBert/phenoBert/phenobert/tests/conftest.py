# bert/phenoBert-zy/phenobert/tests/conftest.py
import sys, types, importlib
from pathlib import Path
import pytest

# Let Python import to utils/gui.py 
TEST_DIR = Path(__file__).resolve().parent
UTILS_DIR = TEST_DIR.parent / "utils"
sys.path.insert(0, str(UTILS_DIR))

# Pre-inject a fake api.annotate_text
fake_api = types.ModuleType("api")
fake_api.annotate_text = lambda text: f"[MOCK-ANNOTATION] {text[:20]}"
sys.modules["api"] = fake_api

@pytest.fixture
def gui_module(monkeypatch):
    # mock gradio component
    class _DummyBlocks:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def launch(self, *a, **k): return None
    class _DummyRow:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
    class _Component:
        def __init__(self, *a, **k): pass
        def click(self, *a, **k): return None

    dummy_gr = types.SimpleNamespace(
        Blocks=_DummyBlocks,
        Row=_DummyRow,
        Markdown=_Component,
        Button=_Component,
        Textbox=_Component,
    )
    monkeypatch.setitem(sys.modules, "gradio", dummy_gr)

    # mock nltk
    try:
        import nltk
    except Exception:
        nltk = types.SimpleNamespace()
        sys.modules["nltk"] = nltk
    nltk.data = types.SimpleNamespace(find=lambda *a, **k: True, path=[])
    nltk.download = lambda *a, **k: None

    import gui  # from utils/gui.py
    importlib.reload(gui)
    gui.history_list.clear()
    return gui
