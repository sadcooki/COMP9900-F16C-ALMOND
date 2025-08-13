# test_interactive_ner.py
def test_run_interactive_ner_empty(tagui_module):
    out = tagui_module.run_interactive_ner("", False, 0.95)
    assert "empty" in out.lower()

def test_run_interactive_ner_basic(tagui_module):
    text = "patient has fever"
    out = tagui_module.run_interactive_ner(text, True, 0.80)
    assert "HP:0000118" in out
    assert "[" in out and "]" in out
    assert len(tagui_module.history_list) == 1
