# PhenoTagger/tests/test_history_and_cache.py
import re

def test_history_order_and_limit(tagui_module):
    for i in range(12):
        tagui_module.run_interactive_ner(f"sent {i}", "bioformer", False, 0.9)

    assert len(tagui_module.history_list) == 10

    hist = tagui_module.show_history()
    assert re.search(r"【INPUT】sent 0\b", hist) is None
    assert re.search(r"【INPUT】sent 1\b", hist) is None
    assert re.search(r"【INPUT】sent 11\b", hist)
    assert re.search(r"【INPUT】sent 2\b", hist)
    assert hist.find("【INPUT】sent 11") < hist.find("【INPUT】sent 10")




def test_load_model_cached(monkeypatch, tagui_module):
    calls = {"n": 0}
    real_ctor = tagui_module.bioTag_BERT

    class CountingModel(real_ctor):
        def __init__(self, *a, **k):
            calls["n"] += 1
            super().__init__(*a, **k)

    monkeypatch.setattr(tagui_module, "bioTag_BERT", CountingModel, raising=True)
    m1 = tagui_module.load_model("cnn")
    m2 = tagui_module.load_model("pubmedbert")
    assert calls["n"] == 1 and m1 is m2
