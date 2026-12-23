# gen_simscenes (N = 50, 100): pre-registration

1. **Set:** gen_simscenes_nN uses the curve's DiT fine-tuned on N real sequences (the same snapshot as gen_nN). It draws the coherent simulator's own 8,016 training samples, cut as 2,004 eight-frame windows from its 1,002 twelve-frame scenes, conditioned on their box centres. The labels are coherent's boxes, so they are identical to the coherent set's, sample for sample. scripts/rd_gen_simscenes.py does this.
2. **Runs:** one seed, real val only, the same detector and recipe as always.
   - **Synthetic only:** 50,000 steps on gen_simscenes_nN.
   - **Arm d:** that detector fine-tuned on real-N for 5,000 steps, exactly as arms b and c (scripts/rd_gencurve_ft.py --arm d).
3. **Reading:**
   - d vs b: the two arms share the same scenes and labels, so any difference comes from the generator's maps versus the simulator's maps.
   - d vs c: the two arms share the same generator, so any difference comes from the simulator's scenes versus the N real lists.
   - A difference counts if it is above 0.042 (the "matters" threshold), primary score at the final checkpoint, reported in scripts/rd_gencurve_report.py as columns "gen-sim only" and "d".

**Check before the jobs** ([results/rd_gen/check_simscenes.png](../../results/rd_gen/check_simscenes.png), 20 windows, frame t = 6, 100 steps). Coherent's boxes sit on the DiT's objects at N = 100: the brightest moving cell is in a box in 18 of 20 frames, with a median peak 12.6 dB above the frame median; gen_n100 on its real lists gives 12 of 20 and 10.9 dB. At N = 50 the match is weaker: 13 of 20 and 6.0 dB, against 17 of 20 and 8.4 dB for gen_n50.
The weaker N = 50 adherence was accepted as part of what the test measures. Box sizes are coherent's, while the DiT draws compact blobs at the box centres; this mainly matters for box AP, not for the primary centre AP.

**Result (final checkpoint, real val, seed 1):**

| N | gen-sim only | arm d | arm c | arm b |
|---|---|---|---|---|
| 50 | 0.175 | 0.230 | 0.141 | 0.265 |
| 100 | 0.222 | 0.219 | 0.190 | 0.269 |

- d − c = +0.089 at N = 50 and +0.029 at N = 100: the simulator's scenes beat the N real lists clearly at N = 50 but not beyond the 0.042 threshold at N = 100.
- d − b = −0.035 at N = 50 and −0.050 at N = 100: the generator's maps do not beat the simulator's own maps.
