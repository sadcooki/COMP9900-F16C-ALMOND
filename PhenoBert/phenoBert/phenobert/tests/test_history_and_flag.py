# bert/phenoBert-zy/phenobert/tests/test_history_and_flag.py
import csv, re

def test_show_history(gui_module):
    gui_module.annotate_interface("AAA")
    gui_module.annotate_interface("BBB")
    s = gui_module.show_history()
    # The latest one is on, and the format includes [INPUT] and [OUTPUT]
    assert re.search(r"^【INPUT】BBB", s, flags=re.M)
    assert "【OUTPUT】" in s

def test_flag_callback_creates_csv(gui_module, tmp_path):
# Point flagged_dir to a temporary directory to avoid writing to the source directory
    gui_module.flagged_dir = tmp_path
    msg = gui_module.flag_callback("inp", "out", "log")
    assert "Flagged" in msg
    files = list(tmp_path.glob("flag-*.csv"))
    assert len(files) == 1
    with files[0].open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["input", "output", "log"]
    assert rows[1] == ["inp", "out", "log"]
