"""AUDIT A16: stale-cache / provenance checks. For every val JSON with synthetic_set_md5 (= the cache's code_md5 at
training time): (1) the cache's current info.json code_md5 equals it; (2) the cache files' mtime precedes the run's
checkpoint mtime; (3) md5 of the CURRENT code files listed in that builder's CODE tuple vs the cache's code_md5
(differs => code edited after the build; the cache itself is what was trained on)."""
import json, glob, hashlib, os, re, importlib, sys
from pathlib import Path
REPO = Path("/truenas/home/arigra/permuter/ariGranevich/realness"); sys.path.insert(0, str(REPO))
SIM = Path("/truenas/home/arigra/permuter/ariGranevich/radar data/simulations")
infos = {}
for f in glob.glob(str(SIM / "**/rd_task/info.json"), recursive=True):
    j = json.load(open(f)); infos.setdefault(j.get("code_md5"), []).append(f)
rows = []
for f in sorted(glob.glob(str(REPO / "results/*/val/*.json"))):
    j = json.load(open(f)); m = j.get("synthetic_set_md5")
    if not m: continue
    caches = infos.get(m, [])
    ck = Path(j.get("checkpoint", ""))
    r = {"val_json": str(Path(f).relative_to(REPO)), "source": j.get("source"), "md5": m, "cache_found": [str(Path(c).parent.parent.relative_to(SIM)) for c in caches]}
    src = str(j.get("source")); mft = re.match(r"ft_.*_n(\d+)$", src)
    want = {src, src.removeprefix("rev_"), src.removeprefix("swap_"), src.removeprefix("eng_"), "tuned_best" if src == "tuned" else src} | ({f"real_n{mft.group(1)}"} if mft else set())
    named = [c for c in caches if Path(c).parent.parent.name in want]
    r["cache_named_match"] = [str(Path(c).parent.parent.relative_to(SIM)) for c in named]
    if named and ck.exists():
        tz = os.path.getmtime(Path(named[0]).parent / "train.npz"); r["cache_older_than_ckpt"] = tz < os.path.getmtime(ck)
    rows.append(r)
bad = [r for r in rows if not r.get("cache_named_match") or r.get("cache_older_than_ckpt") is False]
# current code md5 vs cache code_md5 for the builder modules
mods = {"rd_step5": "coherent_step5", "rd_step6": "coherent_step6", "rd_step7": "coherent_step7", "rd_step8": "coherent_step8", "rd_gapladder": "gap_ladder"}
code = {}
for mod, sub in mods.items():
    M = importlib.import_module(f"src.{mod}")
    cur = hashlib.md5(b"".join((REPO / p).read_bytes() for p in M.CODE)).hexdigest()
    for info in glob.glob(str(SIM / "current/carrada" / sub / "*/rd_task/info.json")):
        code[str(Path(info).parent.parent.relative_to(SIM))] = {"cache_md5": json.load(open(info))["code_md5"], "current_code_md5": cur,
                                                               "match": json.load(open(info))["code_md5"] == cur}
out = {"runs_checked": len(rows), "runs_without_matching_cache_or_cache_newer_than_ckpt": bad, "builder_code_vs_cache": code}
(REPO / "audit/out/a16_staleness.json").write_text(json.dumps(out, indent=1))
print("runs checked", len(rows), "problems", len(bad)); [print(" ", b["val_json"], b.get("cache_named_match"), b.get("cache_older_than_ckpt")) for b in bad]
for k, v in code.items(): print(k, v["match"])
