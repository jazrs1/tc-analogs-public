"""OFCL coverage of the 2017-2023 storms: for each eval window anchor (synoptic times), is there an OFCL a-deck
record issued at that time with TAU 12 and TAU 24 carrying lat/lon and VMAX? Coverage only; nothing is joined."""
import collections, gzip, json, sys
from pathlib import Path

D, J, OUT = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
per_storm, recs = {}, {}
for sid in J["ids"]:
    f = D / f"a{sid[:2].lower()}{sid[2:4]}{sid[4:]}.dat.gz"
    have = collections.defaultdict(dict)  # issue time -> tau -> (has_pos, has_vmax)
    n_ofcl = 0
    for line in gzip.open(f, "rt", errors="replace"):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 9 or p[4] != "OFCL":
            continue
        n_ofcl += 1
        try:
            tau = int(p[5])
        except ValueError:
            continue
        if tau not in (12, 24):
            continue
        pos = bool(p[6]) and bool(p[7])
        vmax = len(p) > 8 and p[8] not in ("", "0")
        cur = have[p[2]].get(tau, (False, False))
        have[p[2]][tau] = (cur[0] or pos, cur[1] or vmax)
    recs[sid] = have
    per_storm[sid] = {"ofcl_lines": n_ofcl, "issue_times_with_12_and_24": sum(
        1 for t, d in have.items() if all(d.get(k, (0, 0))[0] and d.get(k, (0, 0))[1] for k in (12, 24)))}
win = {}
for S, ws in J["eval_windows"].items():
    n = ok = 0
    for sid, t in ws:
        key = t[0:4] + t[5:7] + t[8:10] + t[11:13]
        d = recs[sid].get(key, {})
        n += 1
        ok += all(d.get(k, (0, 0))[0] and d.get(k, (0, 0))[1] for k in (12, 24))
    win[S] = {"eval_windows": n, "with_ofcl_12_24": ok}
res = {"storms": len(J["ids"]), "storms_with_file": len(recs),
       "storms_with_any_ofcl": sum(v["ofcl_lines"] > 0 for v in per_storm.values()),
       "storms_with_ofcl_12_24": sum(v["issue_times_with_12_and_24"] > 0 for v in per_storm.values()),
       "storms_without_ofcl_12_24": sorted(s for s, v in per_storm.items() if v["issue_times_with_12_and_24"] == 0),
       "per_season_windows": win,
       "by_basin": {b: {"storms": sum(s.startswith(b) for s in J["ids"]),
                        "with_ofcl_12_24": sum(s.startswith(b) and v["issue_times_with_12_and_24"] > 0
                                               for s, v in per_storm.items())} for b in ("AL", "EP")}}
json.dump({"summary": res, "per_storm": per_storm}, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
