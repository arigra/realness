# Mini truth test: a proxy for the truth score (pre-registration)

Written and committed before any proxy number is computed. Inference only, on the session's GPU.

## Proxy
- For each of the 36 sets of metric v4/v5, take the seed-1 truth-test run's existing checkpoints:
  - ckpt_010.pt (10% of training, 5,000 steps)
  - ckpt_020.pt (20%, 10,000 steps)
- Score each checkpoint on the **real CARRADA train split**, all samples:
  - with the same code as the truth test: scripts/rd_train.predict, src/rd_metric.evaluate, the gate's top_k;
  - the primary score is the class-mean centre AP over radii 1/2/4.
- These detectors never saw real data, so real train is not leakage. Real val is never used for the proxy; test is never used.
- **proxy10** = the 10% checkpoint's score; **proxy20** = the 20% checkpoint's score.

## Target and report
- Target: the final truth score on real val, the mean over seeds, the same numbers as v4/v5.
- Spearman ρ of proxy10 and of proxy20 against the target, with p, over the 36 sets, next to coverage (v4a ρ = +0.39).
- Also reported: ρ with each family left out, and ρ over the 26 sets not flagged for leakage in v5.
- **Cost:** the proxy is a 10% run, 5,000 steps at 0.148 s per step on an A6000, plus the job's set loading.

## Pass rule
A proxy passes if ρ ≥ 0.7 over the 36 sets. proxy10 and proxy20 are judged separately.

**Result:**
- proxy10: ρ = +0.606 (p 0.0001) over 36 sets; +0.333 (p 0.096) without the 10 leakage-flagged sets.
- proxy20: ρ = +0.542 over 36 sets; +0.215 without them.
- Coverage alone: ρ = +0.385.

Both proxies fail the ρ ≥ 0.7 rule (results/rd_metric/minitruth.json, minitruth_vs_truth.png).
