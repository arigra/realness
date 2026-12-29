# Detector benchmarks: reproduce each dataset's published detector

Step 1 of the simulator check: train the official detector of each real dataset with the official code and
recipe, and reach (or beat) the published numbers, before any simulator comparison.

| Dataset | Detector (official code) | Published target | Split |
|---|---|---|---|
| RADIal | FFT-RadNet | AP 96.84, AR 82.18 (IoU 0.5); R err 0.11 m, A err 0.17 deg | sequence split 6231 / 986 / 1035 |
| CARRADA | TMVA-Net (MVRSS) | mIoU RD 58.7, RA 41.3 | official 18 / 6 / 6 sequences |
| RADDet | RADDet (RadarResNet + YOLO) | 2D AP 0.796 / 0.727 / 0.516 / 0.205 at IoU 0.1 / 0.3 / 0.5 / 0.7; 3D 0.764 / 0.563 / 0.251 / 0.059 | official random 80/20 |

## Setup
Clone the three repos at the commits in `patches/UPSTREAM.txt` into this folder, apply `patches/*.diff`, and
copy `configs/` into place (`raddet_config.json` -> `RADDet/config.json`, `mvrss_config.ini` ->
`MVRSS/mvrss/config_files/config.ini`, the others to `runs/radial/config.json`, `runs/carrada/tmvanet.json`).
Envs: `.venv` (system torch + pkbar, shapely, polarTransform, mvrss `-e --no-deps`), `.venv_tf` (tensorflow[and-cuda]==2.15.1, numpy<2).

## What we changed in the official code, and why
- **MVRSS**: resume from a per-epoch state (`MVRSS_RESUME`). Optional early stop (`MVRSS_PATIENCE` epochs without a
  better validation precision) is OFF since 2026-11-21: the cluster job runs the official recipe, all 300 epochs,
  model selection by mean validation precision as in the official code.
- **RADDet**, TF 2.15 instead of 2.3 (2.3 does not run on this GPU / Python):
  - `model/layers.py`: their BatchNorm is meant to always run in inference mode. TF 2.3 constant-folded the
    `tf.logical_and(False, trainable)` flag; inside `tf.function` in TF 2.15 it does not, Keras then updates the
    moving statistics and the loss is NaN from step 2. A Python `False` restores the TF 2.3 behaviour.
  - `util/loader.py`, `util/helper.py`: optional local cache of `log10(|RAD|^2 + 1)` (float32, bit-identical to
    their preprocessing; `scripts/cache_raddet_logmag.py`). Reading 33 MB complex files from network storage made
    training I/O-bound (~6 s/step).
  - `train.py`: checkpoint every `RADDET_CKPT_EVERY`=2000 steps (official: only at validation, every 10k).
  - `train.py`, resume-safe schedule (2026-11-28): the official loop runs `.take(total_train_batches)` per process,
    so every resumed job restarted the count. Now the remaining steps come from the global step restored from the
    checkpoint; at the end (1000 epochs × 7,314 train frames // 3 = **2,438,000 steps**) it saves
    `final/ckpt-final` (outside the max_to_keep=3 rotation) and exits 0, and the job writes `runs/raddet.done`.
- **RADIal**: unmodified.

## Notes on the runs
- **RADDet trained past its official schedule.** Because of the resume bug above (fixed 2026-11-28, after the
  fact), the run went to step 4,040,000 instead of ending at 2,438,000. The learning rate had been at its floor
  (1e-5, within 5% from step ~444k), and validation AP was flat at 0.52–0.54 from about step 640k on. The schedule-end
  checkpoint was rotated away (only the last 3 are kept); the test result is for the newest one, `ckpt-2012`
  (step 4,040,000).
- **RADDet memory grows without bound** (official code, not our patches): the `from_generator` input path keeps
  ~70–90 KB per training step plus 150–550 MB per validation pass (every 10k steps), about 50–60 GB per day of
  training. Not a data cache or shuffle/prefetch buffer (the pipeline has none), not `tf.print`, not W&B, not malloc
  fragmentation (measured 2026-11-27, five variants). Two 56G jobs were OOM-killed; jobs now get `--mem=96G`.
- **RADDet test labels**: `raw/test/gt/part_2/` held its 1,000 labels one folder too deep (`gt/part_2/part_2/`,
  an unpacking artefact). Links at the expected paths (2026-11-28) make all 2,032 test frames usable.
- **CARRADA** ran all 300 epochs; resumes skipped 864 iterations of epoch 81. `runs/carrada/final_model.pt`
  (epoch 300) is the checkpoint evaluated on test.

## Running on the cluster (current way, 2026-11-20)
Submit from the login node: `bash /truenas/home/arigra/jobs/submit_all.sh` (3 chained 1-day jobs per model).
Each job runs inside the same Apptainer image as the interactive sessions, resumes from the newest checkpoint,
logs to W&B (project `realness-benchmarks`) and writes `runs/<model>.done` when training is complete.
RADDet reads its input cache from `radar data/real data/RADDet/logmag_cache`, checkpoints every 2000 steps and runs with `--mem=96G`
(train.py patch). Logs: `/truenas/home/arigra/jobs/logs/`.

## Running in a session (old way: dies with the session)
`run_all.sh` starts every job that is neither running nor finished (`runs/<name>.done`); `supervise.sh` calls it
every 5 min (stop with `touch STOP`). Jobs resume from their own checkpoints.

    nohup ./supervise.sh > /dev/null 2>&1 &
