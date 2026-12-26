# Gap ladder: what each rung changes and what is held fixed (2026-12-26)

Rungs (truth score = real-val primary, 3-seed mean unless n given; docs/notes/uncertainty.md):

| rung | set | scenes (object lists) | object appearance | background | truth |
|---|---|---|---|---|---|
| 0 | coherent | coherent's own sampler | coherent's object models | coherent's simulated background | 0.165 |
| 1 | real_scene_simobj (step 7) | **real train labels** | coherent's object models | simulated | 0.228 |
| 1b | real_bg_simobj (step 8) | real train labels | coherent's object models | **real empty train windows** | 0.172 (n = 1; seeds 2–3 queued) |
| 2 | real_scene_patch (step 6) | real train labels | **real patches for cars and cyclists**, simulated pedestrians | simulated | 0.165 (n = 1; seeds 2–3 in batch 2) |
| 3 | real_scene_patch_all (step 7) | real train labels | **real patches, all 3 classes** | simulated | 0.326 (SD 0.052) |
| 3s | real_patch_shuffled (journal d) | real train labels | real patches, all classes, **permuted across objects within class** | simulated | 0.264 |
| 4 | real_bg_patch_all (journal d) | real train labels | real patches, all 3 classes | **real empty train windows** | 0.362 |
| 5 | real | real | real | real | 0.473 (gate recipe seeds 1–3) |

## Held fixed across rungs 1–4 (and 1b, 3s)

- **Sample count and format:** 1,002 train sequences × 12 frames → 8,016 five-frame samples (t = 4..11); 100 val
  sequences → 800 monitoring samples. Same sequence seeds (rd_synth.SEED0 + i) in every rung.
- **Scenes:** src/rd_step6.scene_table(): one scene per real TRAIN sample (frame t), its labelled objects (class, range
  and Doppler of the box centre; at most 8, rd_swaps' `_from_label`), drawn by a second generator (SWAP_SEED + seed);
  azimuth, speed (≥ the radial one), side and RCS drawn as coherent draws them; objects without a safe trajectory are
  dropped (train 46, val 6, identical in every rung). Hence the **same objects, classes and positions** in every rung:
  train 4,674 objects (pedestrian 1,292 / cyclist 1,142 / car 2,240), 48.2% of samples with objects; val 459
  (96 / 110 / 253). Coherent (rung 0) has its own scenes: 5,328 objects (1,726 / 1,145 / 2,457), 49.8% with objects.
- **Labels/boxes:** for pasted classes the box is the donor's own box offsets around the label position (rounded),
  clipped to the grid; for simulated classes the simulator's SNR-based box (rd_synth.spread_box).
- **Input scaling:** simulated-background rungs are standardised to the real train input mean/std (as every synthetic
  set); real-background rungs (1b, 4) are already in the real input's units and are not rescaled.

## Real patch donors (src/rd_step5.real_windows, real TRAIN only)

A donor is a 12-frame run of one labelled CARRADA instance whose peak stays ≥ 15 range cells from the grid edge and
whose 31 × 21 patch overlaps no other labelled box (windows every 4 frames along each instance's continuous run).

| class | instances | recordings | usable 12-frame windows | windows used (train / val sets) | pasted frames (train / val) |
|---|---|---|---|---|---|
| pedestrian | 10 | 4 | 294 | 103 / 12 | 1,929 / 144 |
| cyclist | 11 | 8 | 213 | 82 / 13 | 1,714 / 166 |
| car | 28 | 14 | 449 | 185 / 31 | 3,385 / 385 |

The pedestrian donors come from only 10 instances in 4 recordings: real pedestrian appearance in rungs 3–4 has
little diversity, which limits what "real patches" can mean for that class.

**Matching (placement rule):** per simulated object track, its mean range and circular-mean Doppler; the donor is the
one, among the 20 windows nearest in mean range, with the nearest mean Doppler (S5.choose). In real_patch_shuffled
the chosen donors are then permuted within class across all objects of the split (fixed generator, seeds 4e9 /
4e9 + 1), so a patch lands at another object's range and Doppler; boxes follow the pasted patch.

## Compositing (src/rd_step5.paste, unchanged in every pasting rung)

For each pasted frame: the donor's 31 range × 21 Doppler patch around its peak (Doppler circular) is shifted to the
target position, re-levelled (patch − donor floor + median of the target region), and blended with a separable
raised-cosine taper (4 cells each side; weight 1 inside). Columns within 1 cell of zero Doppler on the source or the
target are not pasted (weight 0, except within 1 cell of the peak), so neither the donor's static clutter nor the
target's static ridge is carried over. The simulator's own render of a pasted object is removed first (the object is
rendered without that class), so the pasted patch replaces it rather than adding to it.

## Backgrounds (rungs 1b and 4)

src/rd_step8: 3,214 object-free 12-frame real TRAIN windows (no labelled box in any of the 12 frames). Each sequence
takes one window (Generator(BG_SEED + seed)), the same draw in 1b and 4. Train backgrounds come from all 18 train
recordings (from 4 to 205 sequences each; see results' info.json), val from 16.
