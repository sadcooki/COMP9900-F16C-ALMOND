import os
import sys
import types
import importlib
from pathlib import Path
import pytest

THIS_DIR = Path(__file__).resolve().parent          
TAGGER_ROOT = THIS_DIR.parent                        
CANDIDATES = [
    TAGGER_ROOT,                                     
    TAGGER_ROOT / "src",                             
    TAGGER_ROOT / "PhenoTagger",                     
    TAGGER_ROOT / "PhenoTagger" / "src",             
]
for p in CANDIDATES:
    if (p / "tagui.py").exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
        break
# ----------1) Global Environment: Disable UI Startup & NLTK Download ---------
os.environ.setdefault("DISABLE_GRADIO_LAUNCH", "1")
os.environ.setdefault("PHENOTAGGER_SKIP_NLTK", "1")

#---------2) Inject "fake grado" before any module import grado --------
if os.environ.get("USE_REAL_GRADIO_FOR_TESTS") != "1":
    class _DummyUI:
        def __init__(self, *a, **k): pass
        # Simulate the launch() of gradio.Interface /TabbedInterface
        def launch(self, *a, **k): return None

    class _Component:
        def __init__(self, *a, **k): pass

    dummy_gradio = types.SimpleNamespace(
        Interface=_DummyUI,
        TabbedInterface=lambda *a, **k: _DummyUI(),
        # Commonly used components
        Textbox=_Component,
        Dropdown=_Component,
        Checkbox=_Component,
        Number=_Component,
    )
    sys.modules.setdefault("gradio", dummy_gradio)

# ----------3) Lightweight mock NLTK ---------
try:
    import nltk 
except Exception:
    nltk = types.SimpleNamespace()
    sys.modules["nltk"] = nltk
if not hasattr(nltk, "data"):
    class _NLTKData:
        def __init__(self):
            self.path = []
        def find(self, *a, **k): return True 
    nltk.data = _NLTKData()
if not hasattr(nltk, "download"):
    nltk.download = lambda *a, **k: None

# ----------4) Provide a fixture: import tagui and make false implementations on heavy dependencies --------
@pytest.fixture
def tagui_module(monkeypatch):
    import tagui 
    importlib.reload(tagui)

    def fake_phenotagger_tag(infolder, para_set, outfolder):
        assert "model_type" in para_set
        assert "ML_Threshold" in para_set

    class DummyModel:
        def __init__(self, vocabfiles=None): self.loaded = False
        def load_model(self, path): self.loaded = True

    def fake_dic_ont(ontfiles): return {"_fake": True}

    def fake_bioTag(sentence, biotag_dic, model, onlyLongest=True, abbrRecog=True, Threshold=0.95):
        if not sentence.strip():
            return []
        end = min(5, len(sentence))
        return [(0, end, "HP:0000118", 0.987)]

    monkeypatch.setattr(tagui, "phenotagger_tag", fake_phenotagger_tag, raising=True)
    monkeypatch.setattr(tagui, "bioTag_BERT", DummyModel, raising=True)
    monkeypatch.setattr(tagui, "dic_ont", fake_dic_ont, raising=True)
    monkeypatch.setattr(tagui, "bioTag", fake_bioTag, raising=True)
# Clear history before each test
    if hasattr(tagui, "history_list"):
        tagui.history_list.clear()

    return tagui
