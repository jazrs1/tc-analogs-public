#!/usr/bin/env python
"""Prepare the NHC OFCL a-decks for the 2024-2025 test storms (final test run only).

    .venv\\Scripts\\python.exe scripts\\fetch_test_adecks.py                      # dry run: list the URLs only
    .venv\\Scripts\\python.exe scripts\\fetch_test_adecks.py --download --final-test-run

Dry run (default): reads only the test storm IDs from configs/analog_splits.json and prints each a-deck URL
(tc_analogs.ofcl.adeck_url); nothing is downloaded and no test window, image or label is read. Writes the list to
<exports>/final_test/adeck_urls.txt.

--download needs --final-test-run as well, and is for the single final test run:
it fetches each file into the a-deck cache (<scratch>/adeck/) with tc_analogs.ofcl.fetch. Storms whose file is
missing from the archive are listed, not guessed; each is then fetched by hand from
https://ftp.nhc.noaa.gov/atcf/ (the archive or, for a season not yet archived, aid_public).
"""
from __future__ import annotations

import argparse
import json
import urllib.error

from tc_analogs import ofcl
from tc_analogs.paths import CONFIGS, PATHS


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--final-test-run", action="store_true")
    a = ap.parse_args()
    if a.download and not a.final_test_run:
        raise SystemExit("--download is for the final test run only: add --final-test-run once it is approved")
    storms = json.loads((CONFIGS / "analog_splits.json").read_text())["test"]
    urls = [ofcl.adeck_url(s) for s in storms]
    out = PATHS.exports / "final_test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "adeck_urls.txt").write_text("\n".join(urls) + "\n")
    print(f"{len(urls)} test storms ({sum(s.startswith('AL') for s in storms)} AL, "
          f"{sum(s.startswith('EP') for s in storms)} EP); URL list in {out / 'adeck_urls.txt'}")
    if not a.download:
        print("dry run: nothing downloaded")
        return
    missing = []
    for s in storms:
        try:
            ofcl.fetch(s)
        except urllib.error.HTTPError as e:
            missing.append((s, e.code))
    print(f"fetched {len(storms) - len(missing)}; missing {missing}")


if __name__ == "__main__":
    main()
