"""Version 1 safety rules: the RAM stop and the one-queue lock (no data, no GPU)."""
import importlib.util
import os
import sys
from collections import namedtuple
from pathlib import Path

import pytest

from tc_analogs import v1

Mem = namedtuple("Mem", "percent")


def test_ram_check_stops_above_88(monkeypatch, tmp_path):
    log = tmp_path / "events.log"
    monkeypatch.setattr(v1.psutil, "virtual_memory", lambda: Mem(87.9))
    assert v1.ram_check("x", log) == 87.9 and not log.exists()
    monkeypatch.setattr(v1.psutil, "virtual_memory", lambda: Mem(88.5))
    with pytest.raises(v1.RamStop, match="88.5%"):
        v1.ram_check("epoch 3 step 20", log)
    assert "epoch 3 step 20" in log.read_text()


def load_queue():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_v1_queue.py"
    spec = importlib.util.spec_from_file_location("run_v1_queue", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lock_refuses_a_live_queue_and_replaces_a_stale_one(monkeypatch, tmp_path):
    q = load_queue()
    monkeypatch.setattr(q, "LOCK", tmp_path / "queue.lock")
    monkeypatch.setattr(q, "LOG", tmp_path / "queue.log")
    q.LOCK.write_text(str(os.getpid()))  # this python process is alive
    with pytest.raises(SystemExit, match="refusing to start"):
        q.acquire_lock()
    q.LOCK.write_text("999999999")  # no such process
    q.acquire_lock()
    assert q.LOCK.read_text() == str(os.getpid()) and "stale" in q.LOG.read_text()


def test_workers_and_threshold():
    assert v1.WORKERS == 2 and v1.RAM_STOP_PERCENT == 88.0
    assert "test" not in v1.splits.__code__.co_consts  # only the train and val lists are read
    assert sys.modules["tc_analogs.v1"] is v1
