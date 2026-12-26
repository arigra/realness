"""AUDIT A11: FID/KID formula check. Independent FID via eigendecomposition (sqrt of S1^1/2 S2 S1^1/2) vs the repo's
scripts/rd_realism.fid / kid on Gaussian data with an analytic answer (diagonal covariances)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/truenas/home/arigra/permuter/ariGranevich/realness")
from scripts.rd_realism import fid as repo_fid, kid as repo_kid   # black box under test


def my_fid(a, b):
    m1, m2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    w, V = np.linalg.eigh(s1); r1 = V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T
    w2 = np.linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(w2, 0, None)).sum())


rng = np.random.default_rng(0); d = 64; n = 20000
sa, sb = rng.uniform(0.5, 2, d), rng.uniform(0.5, 2, d); mu = rng.normal(0, 1, d)
a = rng.normal(0, 1, (n, d)) * np.sqrt(sa); b = mu + rng.normal(0, 1, (n, d)) * np.sqrt(sb)
analytic = float((mu ** 2).sum() + sa.sum() + sb.sum() - 2 * np.sqrt(sa * sb).sum())
res = {"analytic": analytic, "audit": my_fid(a, b), "repo": repo_fid(a, b)}
c = rng.normal(0, 1, (n, d)); e = rng.normal(0, 1, (n, d))
res["same_dist_repo_kid"] = list(map(float, repo_kid(c, e))) if hasattr(repo_kid(c, e), "__len__") else float(repo_kid(c, e))
print(res)
json.dump(res, open(Path(__file__).resolve().parents[1] / "out/a11_fid_formula.json", "w"), indent=1)
