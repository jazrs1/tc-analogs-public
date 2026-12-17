"""OFCL a-deck parsing and matching on a synthetic a-deck (no network)."""
import gzip

import numpy as np

from tc_analogs import ofcl

LINES = [
    "AL, 13, 2023090706, 03, OFCL,   0, 166N,  497W,  75,  985, HU,  34, NEQ,  100,   80,   60,   90,",
    "AL, 13, 2023090706, 03, OFCL,   0, 166N,  497W,  75,  985, HU,  50, NEQ,   40,   30,   20,   30,",
    "AL, 13, 2023090706, 03, OFCL,  24, 180N,  530W, 115,    0, HU,  34, NEQ,  120,  100,   80,  110,",
    "AL, 13, 2023090706, 03, OFCL,  12, 175N,  515W,  95,    0, HU,  34, NEQ,  120,  100,   80,  110,",
    "AL, 13, 2023090706, 03, HWRF,  24, 180N,  530W, 140,    0, HU,  34, NEQ,  120,  100,   80,  110,",
    "AL, 13, 2023090712, 03, OFCL,   0, 170N,  505W,  90,  975, HU,  34, NEQ,  100,   80,   60,   90,",
]


def test_url():
    assert ofcl.adeck_url("AL132023") == "https://ftp.nhc.noaa.gov/atcf/archive/2023/aal132023.dat.gz"
    assert ofcl.adeck_url("EP052023") == "https://ftp.nhc.noaa.gov/atcf/archive/2023/aep052023.dat.gz"


def test_parse_and_match(tmp_path):
    df = ofcl.parse(LINES)
    assert len(df) == 3  # tau 0 deduplicated, tau 12 and HWRF dropped
    with gzip.open(tmp_path / "aal132023.dat.gz", "wt") as f:
        f.write("\n".join(LINES) + "\n")
    v0, v24 = ofcl.match(["AL132023"] * 3, ["2023-09-07T06:00:00Z", "2023-09-07T12:00:00Z", "2023-09-08T00:00:00Z"],
                         cache=tmp_path)
    assert v0[0] == 75 and v24[0] == 115 and v0[1] == 90 and np.isnan(v24[1]) and np.isnan(v0[2])
