import pytest

from tc_analogs import final_run


def test_test_split_needs_explicit_flag():
    with pytest.raises(SystemExit, match="final-test-run"):
        final_run.check_mode("test", False)
    with pytest.raises(SystemExit):
        final_run.check_mode("train", True)
    final_run.check_mode("val", False)
    final_run.check_mode("test", True)


def test_main_refuses_test_before_reading_anything(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("test IDs read")
    monkeypatch.setattr(final_run, "query_ids", boom)
    monkeypatch.setattr(final_run, "preflight", boom)
    with pytest.raises(SystemExit, match="final-test-run"):
        final_run.main(["--split", "test"])


def test_the_committed_record_refuses_a_second_test_run(tmp_path, monkeypatch):
    """Even where <exports> has no results.json: a fresh clone, or another TC_ANALOGS_PATHS."""
    def boom(*a, **k):
        raise AssertionError("test IDs read")
    assert final_run.TEST_RECORD.is_file()
    monkeypatch.setattr(final_run, "query_ids", boom)
    with pytest.raises(SystemExit, match="has been spent"):
        final_run.preflight("test", {"checkpoints": {}}, tmp_path)
    with pytest.raises(KeyError):  # validation goes on to the checkpoints
        final_run.preflight("val", {"checkpoints": {}}, tmp_path)
