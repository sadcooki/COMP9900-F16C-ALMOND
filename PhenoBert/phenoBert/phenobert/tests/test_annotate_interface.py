# bert/phenoBert-zy/phenobert/tests/test_annotate_interface.py
def test_annotate_empty(gui_module):
    out, log = gui_module.annotate_interface("")
    assert out == ""
    assert "valid" in log.lower()

def test_annotate_success_and_history(gui_module):
    out, log = gui_module.annotate_interface("patient has fever")
    assert "[MOCK-ANNOTATION]" in out
    assert "success" in log.lower()
    assert len(gui_module.history_list) == 1

def test_history_cap_10(gui_module):
    for i in range(12):
        gui_module.annotate_interface(f"text {i}")
    assert len(gui_module.history_list) == 10
    # Only the last 10 items (2..11)
    inputs = [item[0] for item in gui_module.history_list]
    assert "text 0" not in inputs and "text 1" not in inputs
    assert "text 2" in inputs and "text 11" in inputs
