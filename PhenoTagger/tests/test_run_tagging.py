# tests/test_run_tagging.py
def test_run_tagging_success(tagui_module, tmp_path):
    msg = tagui_module.run_tagging(
        infolder=str(tmp_path / "in"),
        outfolder=str(tmp_path / "out"),
        model_type="pubmedbert",
        negation=True,
        threshold=0.9,
    )
    assert "Success!" in msg

def test_run_tagging_error_branch(monkeypatch, tagui_module, tmp_path):
    def boom(*a, **k): raise RuntimeError("boom")
    monkeypatch.setattr(tagui_module, "phenotagger_tag", boom, raising=True)
    msg = tagui_module.run_tagging(
        infolder=str(tmp_path / "in"),
        outfolder=str(tmp_path / "out"),
        model_type="cnn",
        negation=False,
        threshold=0.5,
    )
    assert msg.startswith("Error:")
