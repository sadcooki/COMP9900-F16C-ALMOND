# PhenoTagger/tests/conftest.py
import sys, types, importlib
from pathlib import Path
import pytest


CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent / "src"
sys.path.insert(0, str(SRC_DIR)) 

@pytest.fixture
def tagui_module(monkeypatch):
    # 1) mock gradio
    class _DummyUI:
        def __init__(self, *a, **k): pass
        def launch(self, *a, **k): return None

    class _Component:
        def __init__(self, *a, **k): pass
    dummy_gradio = types.SimpleNamespace(
        Interface=_DummyUI,
        TabbedInterface=lambda *a, **k: _DummyUI(),
        Textbox=_Component,
        Dropdown=_Component,
        Checkbox=_Component,
        Number=_Component,
    )
    monkeypatch.setitem(sys.modules, "gradio", dummy_gradio)
    # 2) mock NLTK
    try:
        import nltk
    except ImportError:
        nltk = types.SimpleNamespace()
        sys.modules["nltk"] = nltk
    nltk.data = types.SimpleNamespace(find=lambda *a, **k: True, path=[])
    nltk.download = lambda *a, **k: None

    # 3) import tagui.py
    import tagui
    importlib.reload(tagui)

    # 4)mock redependence
    def fake_phenotagger_tag(infolder, para_set, outfolder):
        assert "model_type" in para_set and "ML_Threshold" in para_set

    class DummyModel:
        def __init__(self, vocabfiles=None): self.loaded = False
        def load_model(self, path): self.loaded = True

    def fake_dic_ont(ontfiles): return {"_fake": True}

    def fake_bioTag(sentence, biotag_dic, model, onlyLongest=True, abbrRecog=True, Threshold=0.95):
        if not sentence.strip():
            return []
        return [(0, min(5, len(sentence)), "HP:0000118", 0.987)]

    monkeypatch.setattr(tagui, "phenotagger_tag", fake_phenotagger_tag, raising=True)
    monkeypatch.setattr(tagui, "bioTag_BERT", DummyModel, raising=True)
    monkeypatch.setattr(tagui, "dic_ont", fake_dic_ont, raising=True)
    monkeypatch.setattr(tagui, "bioTag", fake_bioTag, raising=True)

    tagui.history_list.clear()
    return tagui
