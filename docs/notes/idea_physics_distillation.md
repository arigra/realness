# Idea: physics-constrained data distillation (feasibility note, 2026-12-23)

**The idea.**
- Each synthetic sample is a physical scene rendered by src/coherent_sim.py. Per object: class, range, radial speed, heading, RCS and gait/micro-Doppler parameters; plus background parameters.
- Optimise these parameters so that the detector-loss gradient on a rendered batch aligns with the gradient on real-train data (Ren et al. 2018 style).
- The detector is trained on simulator data only.

This note covers feasibility only: no training, no jobs.

## 1. Is the render differentiable? Yes, from scatterers to the RD map.
- **Test** (one coherent train scene, seed SEED0; scratch script, not in the repo):
  - The scene has a pedestrian at 17.3 m, 1.6 m/s and −0.9 dBsm, plus 903 static scatterers.
  - Leaf tensors were added to the object's scatterers:
    - dR moves every scatterer along its line of sight;
    - dv adds approaching radial velocity;
    - dRCS shifts rcs_dbsm.
  - The scene was rendered once, and a scalar of the dB map was backpropagated.
- **Result:** the output map has requires_grad = True, and all three gradients are non-zero.
  - Soft-max-weighted map plus total power: dR 1.16, dv −0.0024, dRCS 0.00038.
  - Scalar over a 7 × 7 patch around the object's cell (89, 32): dR −9.3e4, dv 186, dRCS 1.22.
- **Why it works:**
  - The renderer places every return with the analytic windowed-DFT kernel `window_dft_response(idx − rb)`, which is smooth in the fractional range and Doppler bins.
  - The amplitude is smooth in range (−40 log r, beam gain) and RCS.
  - `index_add_`, the complex sum, |·|² and `power_to_db` all pass gradients.
- **Caveat:** dB-domain gradients explode near kernel nulls (−9.3e4 above). Losses should work on linear or soft-clamped power.

## 2. Where gradients break, and the fix for each

| step | problem | fix |
|---|---|---|
| object → scatterers (`RadarObject` fields are Python floats; `math.sin`, `torch.full(.., obj.vx)`, `float(total_rcs_dbsm)` in `_normalize_rcs`) | no graph from the object parameters (heading, speed, RCS, gait phase/Hz) | rewrite `_pedestrian_cloud`, `_bicycle_cloud` and `_vehicle_cloud` in tensors; the operations are elementwise trigonometry, so this is a refactor, not new physics |
| random draws (scintillation, phase0, render noise `torch.randn`, object count `poisson`, class `multinomial`, trajectory kind) | sampling has no gradient | reparameterise: freeze the per-sample noise and scintillation draws as constants; keep count and class discrete and fixed per sample, or search them outside the gradient (Gumbel-softmax or REINFORCE if needed) |
| vehicle template (`int(round(length·density))` point counts; shadowing/incidence `keep` masks; `clamp_min(0)` on incidence) | discrete point sets; aspect-dependent visibility flips | fix the point count per vehicle; replace hard keep masks with a sigmoid of incidence (soft visibility) |
| renderer validity mask (`rng < max_range`, `abs(az) < π/2`) and `floor(rb)` support choice | hard boundaries; support jumps | keep parameters inside the field of view by construction (box constraints or a sigmoid reparameterisation); the support choice is harmless because the kernel is continuous (use full or wide range support) |
| receiver-gain lookup (`floor` + linear interpolation) | piecewise-linear | differentiable almost everywhere; fine |
| DC notch (row median × random jitter on bins 31–33) | median gives a sparse gradient; random values | freeze the jitter; accept the median, or exclude the notch columns from the loss |
| labels and boxes (`_labels_for_frame` SNR existence rule; `spread_box` uses `floor`/`clip`/thresholds) | discrete existence and integer boxes | the label centre is continuous (render the CenterNet heatmap from the continuous centre, which is differentiable); box size by straight-through on the `spread_box` result; existence rule by a soft SNR gate (sigmoid of SNR − threshold) |
| `.cpu()` and output dtype at the end of `render` | none: gradients flow through device transfers | skip the CPU copy when training on the GPU |

## 3. Cost
- **Measured** (session GPU, RTX A5000; one scene of 903 static + 9 object scatterers):
  - 32 scenes × 5 frames, forward and backward through the render: **17.1 s per batch**, 107 ms per frame.
  - The detector's forward/backward on a batch of 32 is about 0.15 s.
  - The real-gradient side, one detector gradient per real batch, is small by comparison.
- **So one distillation step on 32 scenes takes about 17–20 s.** 1,000 steps is about 5–6 GPU hours.
  - Distilling a full 8,016-sample set at 32 per step, with several updates per sample, is days, unless the renderer is batched across scenes. Today it renders one scene at a time, with a Python loop over channels.
  - Batching scenes and channels in `_add_batch` is the main speed-up, plausibly 10× or more.

## Verdict
- **Feasible.** The rendering core is already differentiable with respect to scatterer position, velocity and RCS.
- **The work is:**
  - a tensor rewrite of the object models;
  - frozen noise and scintillation draws;
  - soft visibility and existence gates;
  - continuous label heatmaps;
  - a batched renderer.
- **Main risk:** gradient matching with a simulator-only detector may chase the simulator's own blind spots. Monitoring the real-val score of a model trained on the distilled set is the only honest check.
