# gen_simscenes (N = 50, 100): pre-registration

1. **Set:** gen_simscenes_nN uses the curve's DiT fine-tuned on N real sequences (the same snapshot as gen_nN). It draws the coherent simulator's own 8,016 training samples, cut as 2,004 eight-frame windows from its 1,002 twelve-frame scenes, conditioned on their box centres. The labels are coherent's boxes, so they are identical to the coherent set's, sample for sample. scripts/rd_gen_simscenes.py does this.
2. **Runs:** one seed, real val only, the same detector and recipe as always.
   - **Synthetic only:** 50,000 steps on gen_simscenes_nN.
   - **Arm d:** that detector fine-tuned on real-N for 5,000 steps, exactly as arms b and c (scripts/rd_gencurve_ft.py --arm d).
3. **Reading:**
   - d vs b: the two arms share the same scenes and labels, so any difference comes from the generator's maps versus the simulator's maps.
   - d vs c: the two arms share the same generator, so any difference comes from the simulator's scenes versus the N real lists.
   - A difference counts if it is above 0.042 (the "matters" threshold), primary score at the final checkpoint, reported in scripts/rd_gencurve_report.py as columns "gen-sim only" and "d".
