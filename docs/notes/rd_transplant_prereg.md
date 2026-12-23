# Arm e: physics-consistent transplant (N = 25, 100), pre-registration

Written and committed before any number. Real val only for truth scores, never test. One seed (1).

## Set: transplant_nN (scripts/rd_transplant.py)
- **Signature bank:**
  - Source: 5-frame object tracks cut only from N's real train windows (radSeq data/carrada_seq_nN, the same N sequences as real_nN; true dB = 10 log10 of the raw RD map).
  - Tracks: every labelled instance present in 5 consecutive frames of a window (window starts 0–3).
  - Per frame (rd_step5's rule):
    - the peak is the maximum inside the box;
    - the patch is 31 range × 21 Doppler cells around the peak;
    - the floor is the patch median.
  - A track is rejected if a patch leaves the range axis or contains another labelled box.
- **Backgrounds:** the coherent simulator's own scenes (seeds rd_synth.SEED0 + i) rendered with the objects removed. 1,002 twelve-frame sequences give 8,016 five-frame windows (t − 4..t, t = 4..11).
- **Situations:**
  - Per sample, the list of object classes is copied from a random real sample of N (empty frames included).
  - Per object, (range, radial speed) is drawn from N's real labels of that class, plus jitter: N(0, 0.5 m) on range and N(0, 0.2 m/s) on speed.
  - Speed is clipped to the class's real minimum–maximum in N.
  - Each object's track is drawn at random among the 20 bank tracks of its class nearest in last-frame range.
  - A draw is retried, up to 50 times, if a patch would leave the range axis, the label box would cross the Doppler edge, or the patch would overlap another placed object.
- **Physics of a move** from (R0, v0) to (R1, v1). R0 and v0 are the track's box centre in its last frame; R1 and v1 are the target situation.
  - **Range:** one integer shift Δr = round(R1/0.195 − r0) for all 5 frames, so the track's own range motion is kept. Range extent is unchanged.
  - **Doppler:** an integer shift Δd = round((v1 − v0)/0.42), with wrap.
  - **Power:** per frame k, the signal is shifted by −40 log10(R1k/R0k) dB, where R0k and R1k are frame k's box-centre range before and after the move. The shift is applied in dB, before any normalisation.
  - **Noise floor re-inserted.** The real signal above its floor, in linear units relative to that floor, is s = max(10^((x − floor)/10) − 1, 0). It is added to the background in linear units at the background's own local floor (patch median):
    x' = 10 log10(10^(bg/10) + w · s · 10^(shift/10) · 10^(floor_bg/10)).
  - w is rd_step5's taper (4 cells). It is 0 on the source's zero-Doppler columns (bins 31–33) that are 2 or more cells from the peak column, so the real static stripe is not moved.
- **Labels:** the moved real box at the last frame, with the real class.
- **Size:** 8,016 train samples, each its own 5-frame stack. Monitoring val: 800 samples from coherent's 100 val sequences, drawn the same way with another seed.
- **Normalisation:** as every set: standardised by its own mean/std, then mapped to the real training input's mean/std.

## Runs (per N)
- **Synthetic only:** the standard truth run (50,000 steps), on transplant_nN.
- **Arm e:** that detector fine-tuned on real-N for 5,000 steps, exactly as arms b, c and d (scripts/rd_gencurve_ft.py --arm e).
- Both are reported in scripts/rd_gencurve_report.py as columns "transplant only" and "e".

## Reading
- e vs a (real-N only) and e vs b (coherent): does physics-consistent reuse of N's own real signatures help beyond N alone and beyond the simulator?
- A difference counts if it is above 0.042 (primary score, final checkpoint).

**Amendment, 2026-12-23, before any number:**
1. **Tracks:** the bank track is drawn at random among the 5 tracks of the class whose original last-frame range is nearest the target range, instead of 20, so power shifts stay small; only then is the −40 log10(R1/R0) rule applied.
2. **Visibility:** after the move, an object whose last-frame peak inside its box is less than 3 dB above the local noise floor (the background window's median) is dropped, label and paste both, as in CARRADA's visibility rule. The dropped share is recorded in info.json (train_compose/val_compose); estimated before any training at 0.3% for N = 25 and 0.0% for N = 100.

**Result (final checkpoint, real val, seed 1):**

| N | transplant only | arm e | arm a | arm b |
|---|---|---|---|---|
| 25 | 0.046 | 0.149 | 0.170 | 0.206 |
| 100 | 0.150 | 0.205 | 0.228 | 0.269 |

e is below a and b at both N.

**Sanity check** (scripts/rd_transplant_sanity.py; results/rd_transplant/sanity.json):
- Labels sit on the pasted objects: 18/23 objects at N = 25 and 20/23 at N = 100. The misses are faint far objects next to brighter clutter.
- Peak SNR and box extents match real train objects at the same range, within about 1–5 dB.
- Re-composing reproduces the labels exactly.
- The pasted window is only +0.37 dB above its surroundings.

No bug found. The likely cause is low diversity: N = 25 uses all 33 bank tracks about 126 times each, and its situations come from only 56 real objects. N = 100 uses 145 tracks about 30 times each.
