# Does the pedestrian scatterer swap change the supervision? (eng_obj_ped vs coherent, 2026-12-26)

Check: `audit/scripts/a19_engped_boxes.py` → `audit/out/a19_engped_boxes.json`. It is CPU-only, uses numpy only and reads the cached
labels and maps. Objects are matched per frame and class by optimal assignment on box-centre distance (gate: 8 cells).

**Mechanism:** boxes are spread boxes (`src/rd_synth.spread_box`): every scatterer with SNR ≥ 0 dB, widened by its window-leakage reach.
Labels exist only for objects visible above the threshold. The scatterer model therefore sets the box size, the box
centre **and which objects are labelled at all**.

## Result: yes, the supervision changes, for pedestrians only

| | coherent | eng_obj_ped |
|---|---|---|
| pedestrian labels (train / val) | 1,726 / 192 | **1,994 / 240** (+270 / +48 added, 2 / 0 dropped) |
| added labels: in-box peak above frame median (train) | – | median **6.1 dB** (p10–p90 2.8–11.0); median extent 3×3 cells |
| matched pedestrians: in-box peak above frame median | 23.0 dB | 23.3 dB |
| matched pedestrians: identical box | – | **13%** |
| matched pedestrians: centre shift median / p95 | – | 0.5 / 2.5 cells (> 1 cell: 11%; > 2 cells: 6%) |
| matched pedestrians: box extent, median (mean) range × Doppler | 5×7 (5.2×10.8) | 4×5 (4.9×7.6) |
| cyclist and car labels | – | 100% identical |

The swap therefore does three things to pedestrian supervision:
- It adds 15.6% more pedestrian labels. These are weak objects, about 6 dB, that coherent's model leaves below the threshold.
- It narrows the boxes by about 30% in Doppler, which gives smaller Gaussian radii in the heatmap targets.
- It moves centres slightly: under 1 cell for 89% of objects.

## What this means for the −0.10 result (coherent → eng_obj_ped, 3 seeds each)

- **The drop is not a localisation artefact.** Pedestrian AP falls at every radius:
  - radius 1: 0.12 → 0.02
  - radius 2: 0.40 → 0.09
  - radius 4: 0.58 → 0.15
  - Cyclist and car APs change little (cyclist 0.068 → 0.057, car 0.059 → 0.049).
  - The box changes are far smaller than in the patch sets (audit F1.1: median shifts of 1.5–3.5 cells), so a
    centre-convention effect cannot explain a drop at radius 4.
- **It is not attributable to scatterer appearance alone.** The set differs from coherent in the pedestrian signal
  and in the pedestrian labels together: +15.6% weak labels, narrower boxes.
  - The weak added labels are a plausible contributor. Training to fire on 6 dB blobs as "pedestrian" can lower
    precision on real val.
  - The correct reading is "the old pedestrian point model, together with the labels it generates, costs about
    0.10 primary".
- **Statistics:** Δ = −0.101, Welch p = 0.0039. Holm over the full 16-contrast family gives p = **0.058** on the
  inputs of the original audit run (0.054 with the current results). So it is **suggestive, not established** at
  α = 0.05 (it was reported as established with Holm over 12 contrasts; audit F6.3, corrected in
  `audit/scripts/a8b_stats_holm16.py`).
- **Control that would separate the two** (one GPU run set; not queued):
  - eng_obj_ped maps with coherent's pedestrian labels: drop the 270 added labels and give matched objects coherent's boxes.
  - Optionally the reverse.
  - This is the E1/E2 logic applied to the engine step.
