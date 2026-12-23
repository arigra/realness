# Arm f: transplant without physics (N = 25, 100), pre-registration

Written and committed before any number. It is prepared but not submitted. Real val only, never test, one seed.

1. **Set:** transplant_nophys_nN is the same as transplant_nN in every respect except the paste. The bank, situations, 5-nearest track choice, moved positions, visibility rule, backgrounds and seeds are all identical, so the labels are identical (checked on 400 samples). The paste is rd_step5's plain floor-matched paste in dB, x' = (1 − w)·bg + w·(x_real − floor_real + floor_bg): no −40 log10(R1/R0) power shift and no linear noise-floor re-insertion. scripts/rd_transplant_nophys.py does this.
2. **Runs:** synthetic only, the standard 50,000 steps; then arm f, that detector fine-tuned on real-N for 5,000 steps exactly as arms b–e.
3. **Reading:** e − f is the effect of the physics alone, and a difference counts above 0.042.
   - **Reference set:** real_scene_patch_all (step 7) is the "real signals at copied real positions" reference. It is not a same-N reference: its patches and positions come from the full real train split (all 18 sequences), its paste is the same plain paste, and its background is coherent's.
