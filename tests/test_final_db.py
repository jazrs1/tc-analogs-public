import numpy as np
import pytest

from tc_analogs import final_db


def tables():
    rng = np.random.default_rng(0)
    TR = {"storm": np.array([f"AL0{i}2020" for i in range(1, 7)]), "I": np.arange(6) * 10.0 + 40,
          "dI": np.array([0, 5, 10, 35, -10, 0], float)}
    VA = {"storm": np.array(["AL012023", "AL012023", "AL022023"]), "I": np.array([100.0, 110, 50]),
          "dI": np.array([40.0, 30, -5])}
    run = {"tr_emb": rng.normal(size=(6, 4)) + 5, "val_emb": np.zeros((3, 4))}
    run["val_emb"][1] += 0.01  # the two AL012023 windows sit together at the origin
    return run, TR, VA


def test_train_db_is_train_only():
    run, TR, VA = tables()
    db = final_db.database(run, TR, VA, "train")
    assert len(db["emb"]) == 6 and set(db["source"]) == {"train"}


def test_operational_db_appends_val_and_dedupes_storms():
    run, TR, VA = tables()
    db = final_db.database(run, TR, VA, "train+val")
    assert len(db["emb"]) == 9 and list(db["source"][-3:]) == ["val"] * 3
    assert db["dI"][6] == 40 and db["I"][8] == 50
    out = final_db.forecast(np.zeros((1, 4)), db, k=3)
    # nearest three storms: AL012023 (once, its nearest window), AL022023, then a train storm
    top = out["top3"][0]
    assert list(db["storm"][top[:2]]) == ["AL012023", "AL022023"] and db["source"][top[2]] == "train"
    assert out["frac_val_neighbours"][0] == pytest.approx(2 / 3)
    assert out["p_ri"][0] > 0  # AL012023's +40 kt counts as RI


def test_rejects_mismatch_and_shared_storms():
    run, TR, VA = tables()
    with pytest.raises(ValueError):
        final_db.database(run, TR, VA, "val")
    bad = dict(VA, storm=np.array(["AL012020", "AL012023", "AL022023"]))
    with pytest.raises(ValueError, match="share"):
        final_db.database(run, TR, bad, "train+val")
    with pytest.raises(ValueError, match="embeddings"):
        final_db.database(dict(run, val_emb=np.zeros((2, 4))), TR, VA, "train+val")
