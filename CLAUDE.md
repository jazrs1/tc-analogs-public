# tc-analogs-public

The public, finished snapshot of one study: whether the most similar past storms forecast 24 h intensity change better
than direct regression. README.md has the results, setup and commands. hurricane.johnazer.com/#v2 summarizes it.

- Everything in `docs/results/` is the record. Rule files were committed before their results: never edit one.
- The 2024–2025 test split is spent and `final_run.py` refuses it. No tuning or new tests on it.
- Every number in the README and `report/` must appear in a `docs/results/` file; `report/SOURCES.md` maps the report's.
  Rebuild the PDF with `python report/build_report.py`.
- The tests (`python -m pytest -q`, about 10 s) use synthetic data. They need hurricane-intensity at 3e8d038 next to
  this repo. That commit is only on its `feature/pdal-v1` branch, not on `main`.
- Changes arrive by copying chosen files, never by merging another repo's history.
