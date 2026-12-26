# Supervision ablation: build check and target-to-signal alignment (2026-12-26)

Sets built by `src/rd_ablation.py` from cached datasets only (no simulation, no paste, no renormalisation), per
`docs/notes/supervision_ablation_prereg.md` (committed 6eabc94, before this build). Independent check:
`scripts/rd_ablation_verify.py` (does not import the builder) → `results/rd_ablation/build_check.json`. Alignment:
`scripts/rd_ablation_alignment.py` → `results/rd_ablation/alignment.json`. Training wrapper: `scripts/rd_ablation_train.py`.

## Build check: **ALL PASS** (True)

| Set | maps (bit-for-bit) | boxes | split | samples | objects ped/cyc/car | boxes changed vs map source ped/cyc/car | multi-object frames with identity correspondence | all checks |
|---|---|---|---|---|---|---|---|---|
| abl_E1 | real_scene_simobj | real_scene_patch_all | train | 8016 | 1292/1142/2240 | 99.7% / 99.7% / 100.0% | 809/809 | PASS |
| abl_E1 | real_scene_simobj | real_scene_patch_all | val | 800 | 96/110/253 | 100.0% / 100.0% / 100.0% | 78/78 | PASS |
| abl_E2 | real_scene_patch_all | real_scene_simobj | train | 8016 | 1292/1142/2240 | 99.7% / 99.7% / 100.0% | 809/809 | PASS |
| abl_E2 | real_scene_patch_all | real_scene_simobj | val | 800 | 96/110/253 | 100.0% / 100.0% / 100.0% | 78/78 | PASS |
| abl_patch_simboxes | real_scene_patch | real_scene_simobj | train | 8016 | 1292/1142/2240 | 0.0% / 99.7% / 100.0% | 809/809 | PASS |
| abl_patch_simboxes | real_scene_patch | real_scene_simobj | val | 800 | 96/110/253 | 0.0% / 100.0% / 100.0% | 78/78 | PASS |

Checks per set and split: rd bitwise-equal to the map source (array_equal and md5); box columns exactly equal to
the box source; classes, object counts, sample order, `<seq>/<frame>` keys and scene ids (`<seq>`) identical to both
sources; optimal same-class assignment of box-source boxes to map-source boxes (centre distance) = identity order in
every multi-object frame; md5 fingerprints recomputed and equal to `info.json`. The few unchanged boxes (0.3% of
pedestrians and cyclists) are boxes that happen to coincide; patch_simboxes pedestrians are unchanged because step 6
never pasted pedestrians (their boxes already were simobj's).

### Data fingerprints (md5)

| Set | split | rd | objs | keys |
|---|---|---|---|---|
| abl_E1 | train | `09fb5053a3e594fe7f88a66e614ea145` | `8d6d6b054b48a4e410675334ef2305e3` | `028cbbe10d27eac6f9a146a5e3896e30` |
| abl_E1 | val | `c0a54fd69d40e8edaf64db93f307cf3a` | `2335efdcf4956c9ee5c9f1abe4657489` | `3222ee723c2e3b7adb6f88c8e232e6a1` |
| abl_E2 | train | `0a88add614d2003777c3072f4d32b8f3` | `f6863febcdc03fedf47100bd1c05155c` | `9a72329f2a4c341cb701229a6267ebc5` |
| abl_E2 | val | `33dc8cc44d3cb94ad95b8d0042586cfb` | `d9098c885fd6cafda5b33a678dd976c3` | `b61a456f61bc6724e6912b7e1b39c5f1` |
| abl_patch_simboxes | train | `c50d85430eab520e30295fc46a5e2675` | `f6863febcdc03fedf47100bd1c05155c` | `2e0f746a6376e90bcaa1e0240842b5fe` |
| abl_patch_simboxes | val | `987c04a4d1488be1e36b64bccdc88a4c` | `d9098c885fd6cafda5b33a678dd976c3` | `1b98b4ff80640500933bcf12f9aa5c34` |

`info.json` `code_md5` (what truth runs store as `synthetic_set_md5`) is a data fingerprint: md5 of the builder
and of every input and output array.

## Target-to-signal alignment (train, labelled frame; 2,000 samples)

dist = box centre → in-box peak (cells, median); energy = share of above-floor linear energy inside the box
(median); outside = share of boxes whose maximum within the box grown by 3 cells lies outside the box.

| Condition | ped dist / energy / outside | cyc dist / energy / outside | car dist / energy / outside | box median (r×d) ped, cyc, car |
|---|---|---|---|---|
| real_train | 1.12 / 0.29 / 37% | 1.41 / 0.36 / 36% | 3.64 / 0.94 / 5% | 5×5, 7×7, 15×9 |
| simobj | 0.71 / 0.29 / 40% | 1.00 / 0.56 / 17% | 6.00 / 0.93 / 5% | 6×12, 7×11, 21×6 |
| patch | 0.71 / 0.30 / 39% | 1.50 / 0.32 / 34% | 4.53 / 0.94 / 8% | 6×12, 7×7, 16×9 |
| patch_all | 1.50 / 0.21 / 49% | 1.50 / 0.32 / 35% | 4.53 / 0.94 / 8% | 5×6, 7×7, 16×9 |
| E1 | 1.58 / 0.16 / 45% | 1.58 / 0.49 / 21% | 5.02 / 0.67 / 28% | 5×6, 7×7, 16×9 |
| E2 | 1.00 / 0.29 / 43% | 1.12 / 0.38 / 28% | 3.54 / 0.90 / 9% | 6×12, 7×11, 21×6 |
| patch_simboxes | 0.71 / 0.30 / 39% | 1.12 / 0.39 / 28% | 3.54 / 0.90 / 9% | 6×12, 7×11, 21×6 |

### Flags (pre-registered rule: median dist > real + 1 cell, or outside share > real + 5 points)

- **simobj / car**: dist +2.36 cells, outside +0.2% vs real train
- **patch_all / pedestrian**: dist +0.38 cells, outside +12.3% vs real train
- **E1 / pedestrian**: dist +0.46 cells, outside +8.5% vs real train
- **E1 / car**: dist +1.39 cells, outside +23.6% vs real train
- **E2 / pedestrian**: dist -0.12 cells, outside +5.9% vs real train

### Reading (no change to the pre-registered runs)

- **E1 cars are the one clear misalignment.** Donor car boxes placed for the real patch's peak put the simulated car's
  peak outside the box in 28% of cases (real 5%), with 0.67 of the energy inside (real 0.94). F1.3 (supervision
  given simulator appearance) therefore measures, for cars, "real-convention boxes that partly miss the simulated
  signal", not only the convention. Report F1.3 per class; for cars, read it together with this table.
- **E2 / patch_simboxes cyclists:** simulator boxes on real cyclist patches have a long tail (mean distance 3.5,
  p90 9.8 cells, vs real 1.9 / 4.3), but the median and the outside share are within the rule.
- **Pedestrian flags (patch_all, E1, E2)** are small in distance (≤ 0.5 cells) and come from the outside share. That
  share is high even for real pedestrians (37%: boxes of ~5×5 cells next to speckle and clutter), so this measure is
  noisy for small objects.
- **simobj cars** (dist +2.4 cells) reproduce the audit's finding: simulator spread boxes put the car centre ~5 cells
  beyond the peak in range.
