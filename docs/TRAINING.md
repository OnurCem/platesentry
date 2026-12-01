# Training a dedicated model: plan

The zero-shot VLM (`gemma3:4b`) works for "is the part there and does it look normal", but a live test on 2026-12-01 showed its limits (see [DESIGN.md](DESIGN.md#findings-from-a-real-printer)): it copies numbers from the prompt instead of reading the frame, it cannot judge height, and it takes 20–30 s per frame on an M1 with 8 GB. A small model trained on this printer's own camera could answer in well under a second and use frame-to-frame changes that the VLM never sees.

This document plans that work. Its first step, a one-class anomaly detector, has a prototype in [`platesentry/anomaly.py`](../platesentry/anomaly.py).

## Where we are

| Data | Frames | Labels |
|---|---|---|
| `data/dataset/` (live monitor, `record_frames`) | 127, about one per minute, layer 1–599 | all `ok`, checked by hand |
| `data/captures/bedside-phone-holder/` (`index.csv`) | 461, every 10 s, layer 279–599 | all `ok` (same print) |
| `data/captures/test-a-air-printing/` (test A, section 6) | 139, every 10 s, 20 mm cube | 33 `ok`, 21 `air_printing`, 85 `skip` |
| `data/captures/test-b-detached/` (test B, section 7) | 92, every 10 s, same cube | 33 `ok`, 20 `detached`, 39 `skip` |
| `data/captures/test-c-spaghetti/` (test C, section 8) | 109, every 10 s, cube + floating slab | 33 `ok`, 18 `spaghetti`, 58 `skip` |
| `data/captures/test-d-detached-no-strands/` (test D, section 9) | 71, every 10 s, same cube | 34 `ok` (layers 1–49), 37 `skip` |
| `data/captures/test-d2-tipped-idle/` (test D, section 9) | 99, every 10 s, idle printer | 53 `ok`, 32 `detached`, 14 `skip` |

Before test A, all of it was one successful print: white PLA, one 100 mm part, chamber light on, with no failure frames. Tests A–C (sections 6–8) added 59 failure frames (air printing, detachment, spaghetti; three prints of one cube). The frames are highly correlated: a frame 10 s later is almost the same picture.

## 1. Collecting failure frames on the P1S

Principles:

- **White PLA only**, the same filament as the good print, so the model does not learn "other colour = failure".
- **Small and short.** Each test is a small part, sliced for speed, and is stopped as soon as the failure has been visible for about 3–5 minutes (20–30 frames at 10 s). Budget: at most **10 g per test, about 50 g for the whole first round**.
- **Someone stays at the printer** for every test. Stop the print from the printer screen or Bambu Handy; do not rely on PlateSentry for that.
- **Never put a hand in the chamber while the printer moves.** Interventions (removing or knocking over a part) are done while the print is **paused**, with the door open and the nozzle parked.
- Stop immediately if filament starts to wrap around the nozzle or a blob grows on the hotend; that is the one failure that can damage the printer (heater block, thermistor wires).

Planned tests, cheapest first (ready-made STL files and slicer settings: [`tools/test_prints/`](../tools/test_prints/README.md)):

| # | Failure | How | Filament | Stop when |
|---|---|---|---|---|
| A | Air printing (part missing) | Print a small part (e.g. 20×20×15 mm cube, 2 walls, 10 % infill). At ~10 mm, **pause**, lift the part off the plate, **resume**. The printer continues extruding over an empty plate. | ~3 g | 2–3 min of extrusion in the air |
| B | Detachment (part knocked loose) | Same part. At ~10 mm, **pause**, break the part loose and push it 2–3 cm aside (or tip it over), leaving it on the plate, **resume**. | ~3 g | 3 min after resume |
| C | Spaghetti | A 20 mm cube with a 30×10×2 mm shelf that starts in mid-air at 12 mm (an unsupported island), **supports off**. The shelf is printed onto nothing. | ~5 g | 3–5 min of loose strands, or earlier if they touch the nozzle |
| D | Natural detachment | A tall thin pillar (8×8×60 mm), **no brim**, at normal speed. The nozzle eventually catches it. If it survives to 60 mm, it is still useful as an `ok` frame series of a different shape. | ~4 g | 3 min after it falls |
| E | Repeat A–C with the chamber light off and with two parts on the plate | Same | ~15 g | Same |

Tests A and B reuse the same pause/resume trick, which gives clean failures with very little waste and makes the onset time exact (the moment of the pause). The resumed print never needs to finish.

Useful `ok` data from the same tests: frames before the failure starts are `ok` from a different part and plate position, which counters the "one 100 mm part" bias. Ordinary prints the user runs anyway should also be recorded (`record_frames: true`), since they cost no extra filament.

## 2. Labeling with the existing workflow

1. Set `"record_frames": true` and, for denser data, run the 10 s capture alongside the monitor (the same format as `data/captures/*/index.csv`).
2. Write down the wall-clock time of each intervention (pause, resume, part removed) during the test. This is the ground truth for the onset of the failure.
3. In `labels.csv`, label:
   - frames before the intervention: `ok`;
   - frames from about 30 s after resume, once the failure is visible: `failure` with `problem` = `air_printing`, `detached` or `spaghetti`;
   - frames during the pause, with the door open or a hand in view, and the ambiguous first 30 s: `skip`.
4. Keep the VLM's prediction columns as they are; they become the "teacher" labels for distillation (section 3B) and show where the VLM and the human disagree.
5. Keep each test print in its own folder (one print = one group), so evaluation can hold out whole prints.

**Recording ordinary prints unattended.** Ordinary prints of different parts are what the threshold (section 10, step 2) and the bank need. Keep PlateSentry running with `"record_frames": true` and, next to it:

```bash
.venv/bin/python tools/capture_frames.py data/captures --per-job --only-printing
```

It saves a frame every 10 s only while a print is running or paused, in one folder per print (`data/captures/<start>_<job>/`), so each print is its own group. The computer must stay awake (on macOS, for example, `caffeinate -i` in front of the command). Label these folders `ok` after a quick look, and note the time of anything unusual during a print, so those frames can be checked.

## 3. Which model first

### A. One-class anomaly detection on frozen embeddings (first)

Embed each frame with a frozen self-supervised model (DINOv2-small, 22 M parameters; CLIP ViT-B/32 is the alternative), keep the embeddings of `ok` frames as a memory bank, and score a new frame by its mean cosine distance to its *k* nearest good frames. The threshold is a high quantile of the good frames' own scores.

- **Pros:** needs only `ok` frames, which we have and which every normal print adds for free. No training loop, nothing to overfit; "fitting" is storing vectors. Inference is ~50–100 ms per frame on an M1 (measured below). It catches failure types nobody listed.
- **Cons:** it flags *anything new*: a new part shape, filament colour, light off, a different plate. With data from one print, every new print will look anomalous at first. A global embedding may also dilute a small local defect (a few strands of spaghetti in one corner).
- **What it needs:** good frames from many different prints, ideally including the part's own early layers. Patch-level scoring (PatchCore style: compare each image patch, not the whole frame) is the follow-up if small defects are missed.

### B. Small supervised classifier distilled from VLM + human labels (second)

Train a linear head or small MLP on the same frozen embeddings (or fine-tune a MobileNet/EfficientNet-B0) with classes `ok`, `spaghetti`, `detached`, `air_printing`. Labels: human labels where present, VLM predictions (filtered by confidence) where not.

- **Pros:** names the failure type; is directly optimised for the failures we care about; just as fast.
- **Cons:** needs failure examples of every class, from several prints. With zero failure frames today, it cannot be trained at all, and with a handful it will overfit to those specific prints. VLM labels are noisy in exactly the cases that matter (the 4B model's false `air_printing` and `detached` calls).

**Decision:** start with A, because it is the only one that can be built and checked with today's data, and its output (an anomaly score per frame) also helps B: high-scoring frames are the ones worth labeling by hand. Move to B once there are failure frames from at least the tests A–D above, and compare both on held-out *prints*.

### Temporal features (both approaches)

Detachment and air printing are changes over time, not properties of one frame:

- **Detachment:** a large, sudden embedding change between two frames 60 s apart, while the printer reports normal progress.
- **Air printing:** almost no change over several minutes although the layer number keeps advancing (the part should grow), or the region where the part was becomes similar to an empty-plate frame.

The prototype computes the cosine distance between each frame and the frame 60 s and 180 s earlier (`temporal_changes`) and reports its distribution on good prints. That gives the "normal" range of change; the failure tests will show whether detachment and air printing fall outside it. Later, the two-frame feature (difference of embeddings, plus the layer delta) becomes an input to the classifier in B.

## 4. How it will be evaluated

- **Split by time, never at random.** Adjacent frames are near duplicates, so a random split leaks. The prototype holds out contiguous time blocks and drops training frames within 120 s of a held-out frame. Once there are several prints, hold out **whole prints**.
- **Report only what the data supports.** With `ok` frames only: the score distribution on held-out good frames and the share of them above the threshold (an estimate of the false alarm rate, on one print). Recall, precision and per-type accuracy come only after the failure tests.
- **Same metrics as the VLM** ([DESIGN.md](DESIGN.md#evaluation)), including the 3-in-a-row alert rule, so the two can be compared on the same frames.

## 5. Prototype: usage and first numbers

```bash
pip install -e '.[anomaly]'          # numpy, pillow, torch, transformers (optional extra)
python -m platesentry.anomaly report \
    --captures data/captures/bedside-phone-holder --dataset data/dataset --out data/anomaly
python -m platesentry.anomaly score --model data/anomaly/model.npz data/latest.jpg
python -m platesentry.anomaly evaluate --captures data/captures/test-a-air-printing --out data/anomaly/test-a
python -m platesentry.anomaly evaluate --captures data/captures/test-c-spaghetti \
    --bank-extra data/captures/test-a-air-printing --bank-extra data/captures/test-b-detached --out data/anomaly/c-cross
python tools/capture_frames.py data/captures/<test-name>    # 10 s frames + printer state, while PlateSentry runs
```

`report` caches embeddings in `data/anomaly/embeddings.npz`, saves the memory bank and threshold to `model.npz` and the numbers below to `report.json`.

**First run (2026-12-01, M1 8 GB, MPS, DINOv2-small, k = 5).** 588 `ok` frames from the one print: 465 for fitting, 94 held out (two time blocks, layers 137–499), 29 dropped as a 120 s buffer between them. Embedding took 22.8 s in total, **39 ms per frame** (the VLM takes 20–30 s).

| Cosine-distance score | n | p05 | median | p95 | p99 | max |
|---|---|---|---|---|---|---|
| Held-out `ok` frames, kNN score | 94 | 0.028 | 0.043 | 0.072 | 0.082 | 0.085 |
| Change vs. the frame 60 s earlier (captures) | 456 | 0.032 | 0.083 | 0.216 | 0.293 | 0.365 |
| Change vs. the frame 180 s earlier (captures) | 445 | 0.036 | 0.090 | 0.229 | 0.309 | 0.399 |

Threshold (99th percentile of the fitting frames' own scores, each scored without neighbours within 120 s): **0.089**. **0 of 94** held-out good frames are above it.

What this does and does not show:

- It shows that, within one print, unseen good frames stay inside the range of the good frames used for fitting, and that the score is cheap to compute. It is **not** a false alarm rate for other prints: the held-out frames come from the same part, light and camera position, only at other heights.
- It says nothing about detection. Two frames from other days that are not part of this print, a lowered bed with no plate in view and an empty plate before a print, score 0.257 and 0.133, both above the threshold. That is the expected behaviour of a novelty detector and also its main risk: an empty plate at layer 1 of a new print is normal, so the bank needs early-layer frames from many prints before it can be used live.
- Frame-to-frame change over 60 s is often larger than the kNN score, because the toolhead moves through the picture. The temporal feature will need to ignore the toolhead (mask its region or compare the plate area only) before detachment can stand out from it.

## 6. Test A: air printing (2026-12-01)

**What was done.** A 20×20×15 mm cube (75 layers, white PLA) was paused at layer 50 (about 10 mm), the cube was lifted off the plate, and the print was resumed. The printer then extruded over the empty plate until the job ended about 3.5 minutes later, leaving loose strands. Filament used: under 4 g. `tools/capture_frames.py` saved a frame every 10 s together with the printer state, so the pause and resume times come from the printer, not from notes.

**Labels** (`data/captures/test-a-air-printing/index.csv`, `label` and `problem` columns): 33 `ok` (layers 1–48, state RUNNING, stage 0), 21 `failure` / `air_printing` (from the resume to the last printing layer; the part is visibly missing in every one of them), 85 `skip` (idle, preparation, pause, end-of-print moves). In `data/dataset/` the live monitor's frames were labeled the same way: 6 `ok`, 4 `failure`.

A labeling detail: `record_frames` names a frame by the time *after* the VLM call (about 27 s later), so a frame named 20:06:02 was taken before the 20:05:39 pause. Labels by time have to allow for that.

**Live VLM (`gemma3:4b`, with the 3MF reference):** 0 of 4 failure frames flagged, 0 of 6 `ok` frames flagged. On the empty plate it answered "the cube is clearly visible on the plate" at 0.95–1.00 confidence, and on the last frame it called the strands "normal for the final layers". This is the same context-copying seen in the first live test, now on a real failure: **the VLM missed it completely.**

**Anomaly prototype, bank from the 100 mm print only** (threshold 0.089 from section 5):

| | Frames | Flagged | Score median | Score max |
|---|---|---|---|---|
| `ok` (the new cube, layers 1–48) | 33 | 23 (70 %) | 0.092 | 0.122 |
| `failure` (air printing) | 21 | 19 (90 %) | 0.100 | 0.176 |

AUROC (`ok` vs. `failure`, threshold-free): **0.71**. With 3 flags in a row, it would have alerted 20 s after the resume, but it would also have raised 4 alerts during the good part of the print. As expected in section 3A, a bank built from one print does not transfer: a different part on the same plate is already "new" and scores as high as the failure.

**Experiment: add the first minutes of the same print to the bank.** The cube's own `ok` frames from layers 1–29 were added to the bank, and the remaining `ok` frames (layers 31–48, 12 frames) were scored against the 21 failure frames:

| | Frames | Score median | Score max |
|---|---|---|---|
| `ok`, layers 31–48 | 12 | – | 0.056 |
| `failure` | 21 | 0.077 | – |

AUROC **0.99**; 20 of 21 failure frames score above the highest later `ok` frame. This is one print, 12 good frames and one failure type, so it is a direction, not a result. But it is consistent with the idea behind the temporal features: comparing a frame with **earlier frames of the same print** works much better than comparing it with other prints.

## 7. Test B: detachment (2026-12-01)

**What was done.** The same cube, paused at layer 50; the cube was broken off the plate and slid a short distance (about 2–3 cm) away from its original position, still upright; then the print was resumed. The printer kept extruding where the cube had been, so from layer 52 on, loose strands pile up next to the displaced cube. Filament: under 4 g.

**Labels** (`data/captures/test-b-detached/`): 33 `ok` (layers 1–47), 20 `failure` / `detached` (resume to the last printing layer), 39 `skip`. In `data/dataset/`: 5 `ok`, 4 `failure`, 1 `skip` (the frame taken during the pause). The VLM frames were placed in time by subtracting each call's latency from the file name.

**Live VLM:** 0 of 4 failure frames flagged. Every answer was "the cube is clearly visible on the plate", and the strands were called "normal for a 3D print".

**Anomaly prototype**, three ways of building the bank of good frames:

| Bank | Threshold | `ok` flagged | `failure` flagged | AUROC | Alert (3 in a row) after resume | Alerts on `ok` frames |
|---|---|---|---|---|---|---|
| 1. 100 mm print only | 0.089 | 23 / 33 | 12 / 20 | 0.40 | 51 s | 4 |
| 2. 100 mm print + test A's `ok` frames (another print of the same part) | 0.077 (recalibrated) | **0 / 33** | 7 / 20 | **0.97** | 181 s | **0** |
| 3. 100 mm print + this print's own layers 1–30 | – | – | – | 0.90 (12 later `ok` vs. 20 `failure`) | – | – |
| 3b. As 3, plus test A's `ok` frames | – | – | – | 0.97 | – | – |

What this shows:

- Row 2 is the first check on a **held-out print**: the bank had seen the same part in another print, and B's good frames were never in it. No false alarms on 33 good frames, and a clear separation (AUROC 0.97). The p99 threshold is conservative: only 7 of 20 failure frames cross it, and the alert comes 3 minutes after the failure.
- With a bank from a different part (row 1), the score is useless for this test (AUROC 0.40, worse than chance), and adding the print's own early layers (row 3) recovers most of it. The same pattern as in test A.
- The scores show *what* is detected. In row 3, the two frames right after the resume score high (0.16; the toolhead is still in its parked position), the next frames drop to 0.05–0.07 although the cube has already moved, and the score rises again as the strands grow (0.09–0.10 at the end). The global embedding notices the strands much more than the displaced cube, which looks almost the same as before, only a few centimetres away, small and far from the camera. Detachment on its own, without strands, is likely to be missed by this method; a plate-only crop, patch-level scores or the two-frame change are the next things to try for it.
- These are 2 prints, 1 part and 41 failure frames. The numbers describe these tests, not PlateSentry in general.

## 8. Test C: spaghetti, and all three tests together (2026-12-01)

**What was done.** A 20 mm cube with a 30×10×4 mm slab floating 10 mm above the plate (a one-off model generated for this test and not kept in the repository; [`tools/test_prints/C_spaghetti_island.stl`](../tools/test_prints/README.md) is the reusable variant, with the island starting at 12 mm), supports off. The slab starts at layer 50 and has nothing under it. The print was stopped by hand at layer 84, after the slab layers. Filament: about 5 g. A first attempt was cancelled during preparation to fix the model's orientation; its frames are all `skip`.

**Labels** (`data/captures/test-c-spaghetti/`): 33 `ok` (layers 1–49), 18 `failure` / `spaghetti`, 58 `skip`. The first strand is visible only at 20:53:34 (layer 61), although the slab starts at layer 50: for the 11 layers in between, nothing can be seen in the frame. Those frames are `skip`, not `failure`. In `data/dataset/`: 6 `ok`, 3 `failure`, 1 `skip`.

**Live VLM:** 0 of 3 failure frames flagged. At layer 62, with a clump of strands next to the cube, it answered "no signs of spaghetti, detachment, or blobs". **Over tests A–C the VLM flagged 0 of 11 failure frames** (and 0 of 17 `ok` frames).

**Anomaly prototype on all three tests**, reproducible with `python -m platesentry.anomaly evaluate` (`--bank-extra` adds another print's `ok` frames to the bank and recalibrates the threshold the same way; `--self-bank-layers 30` adds the print's own `ok` frames up to layer 30 and leaves them out of the evaluation):

| Test (failure frames) | Bank | `ok` flagged | `failure` flagged | AUROC | Alert after onset | Alerts on `ok` |
|---|---|---|---|---|---|---|
| A, air printing (21) | 100 mm print | 23 / 33 | 19 | 0.71 | 20 s | 4 |
| | + the other two tests | 0 / 33 | 8 | 0.98 | 170 s | 0 |
| | + own layers 1–30 | 0 / 12 | 5 | 0.99 | none | 0 |
| B, detached (20) | 100 mm print | 23 / 33 | 12 | 0.40 | 51 s | 4 |
| | + the other two tests | 0 / 33 | 6 | 0.97 | 181 s | 0 |
| | + own layers 1–30 | 0 / 13 | 5 | 0.91 | none | 0 |
| C, spaghetti (18) | 100 mm print | 30 / 33 | 7 | 0.18 | none | 3 |
| | + the other two tests | 0 / 33 | 5 | 1.00 | none | 0 |
| | + own layers 1–30 | 0 / 12 | 4 | 1.00 | none | 0 |

("+ the other two tests" is a leave-one-print-out check: the evaluated print is never in the bank. Section 6–7 numbers for the same settings were first computed with an ad-hoc script; the command gives the same AUROCs up to rounding, with slightly different thresholds because the bank now holds all other tests.)

What this shows, and what it does not:

- **Ranking works once the bank has seen the part.** With the other prints of the same cube in the bank, every failure type is separated from the good frames of a held-out print (AUROC 0.97–1.00), with no false flags on 99 good frames. With only the 100 mm print in the bank it does not work at all (AUROC 0.18–0.71, 70–90 % of good frames flagged).
- **The threshold is the weak part.** It is the 99th percentile of the bank's own scores, and the 465 frames of the 100 mm print set it. It lets through only 25–40 % of failure frames; the 3-in-a-row alert comes about 3 minutes after onset for A and B, and never for C. The scores suggest a lower threshold would separate these tests, but choosing it from these failure frames would be tuning on the test set. The threshold has to be set on prints that are not evaluated.
- **The VLM missed every failure in these tests**, at every frame, with confident and specific wrong descriptions. On these failures, a small image-embedding model already ranks better, and at 40–160 ms per frame instead of 25–40 s.
- The limits are strong: one part shape (the cube), one filament colour, one camera, three prints, 59 failure frames. "The bank has seen the part" is easy in a test and hard in real use, where every new model is a new part. That is why the per-print bank (own early layers) matters: it does not need the part to have been printed before, and it reaches AUROC 0.91–1.00 here.

## 9. Test D: detachment without strands (2026-12-01)

**Goal.** Test B showed that the score reacted to the strands, not to the moved cube. Test D asks whether the moved part alone is detected.

**First attempt (`data/captures/test-d-detached-no-strands/`).** The cube was paused at layer 50 (so it was 20×20×10 mm), broken loose and tipped. Pausing with the part loose did not work: the cooling fan kept blowing it around, so the print had to be cancelled, and the bed then dropped, which changes the whole camera view. Those frames cannot answer the question; only layers 1–49 (34 `ok` frames) are kept, as this print's own early-layer reference.

**Second attempt (`data/captures/test-d2-tipped-idle/`).** With the printer idle (fans off) and the toolhead parked, the bed was jogged back up by hand (no homing; the nozzle would have hit the part) to about the print height, and the cube was filmed in three phases, each about 2–5 minutes, with the door closed:

| Phase | Cube | Frames | Label |
|---|---|---|---|
| 1 | flat, 20×20 face down, as printed | 39 | `ok` |
| 2 | standing on its 20×10 edge (about 20 mm tall) | 32 | `failure` / `detached` |
| 3 | flat again, slightly moved | 14 | `ok` |

Frames with the bed still moving, the door open or a hand in view are `skip` (14).

**Anomaly prototype, same command and bank variants as section 8:**

| Bank | `ok` flagged | `failure` flagged | AUROC |
|---|---|---|---|
| 100 mm print | 53 / 53 | 32 / 32 | 0.08 |
| + tests A–C | 53 / 53 | 32 / 32 | 0.00 |
| + this print's layers 1–49 | 53 / 53 | 32 / 32 | 0.00 |

Every frame is flagged, and the standing cube scores *lower* than the flat one. Two reasons, both visible in the data:

- **The scene state dominates the score.** A parked toolhead over a still plate does not occur in any bank frame (the toolhead is always moving during a print), so every frame of this test is "new", whatever the cube does.
- **The global embedding does not encode "posture relative to the job".** A tall white block on the plate is normal in the bank: the 100 mm print *was* a tall white part. A part standing on its edge therefore looks more familiar than a flat 10 mm slab.

**Exploratory check, not a CLI option:** with the phase 1 frames themselves as the reference (the same scene a few minutes earlier), the standing cube is separated from the flat-again cube perfectly (AUROC 1.00 on 32 vs. 14 frames). The change from flat to standing is a cosine distance of 0.018–0.024, against 0.006 (median) between consecutive frames within a phase. But during a real print the toolhead moves, and consecutive frames 60 s apart differ by about 0.08 (median, section 5): the change of a moved part is 4× smaller than that noise.

**Conclusion for detachment:** a whole-frame embedding cannot detect a part that has moved or tipped but left no strands. It needs either the plate region without the toolhead (mask or crop, then compare with the same print's earlier frames), or the expected shape from the 3MF. The cases where it did "detect" detachment in test B were the strands.

## 10. Next steps

1. **Per-print reference in the live monitor:** from layer ~5, keep the print's own frame embeddings as they arrive and score each new frame against them plus the cross-print bank. This is what worked best here and needs no earlier print of the same part.
2. **Threshold on held-out prints:** record more ordinary prints (different parts) and set the threshold by leave-one-print-out, never on the evaluated failures.
3. **Detachment without strands** is not detected by the whole-frame score (section 9). Next: mask the toolhead (its position is known from the printer, or it can be segmented as the large moving white block) and compare the plate region with the same print's earlier frames; or render the expected silhouette from the 3MF.
4. **More variety:** a second filament colour, chamber light off, two parts on the plate (test E).
5. ~~**Fix `record_frames` timestamps.**~~ Done: recorded frames are now named after the moment the camera took them, not after the VLM answered (25–40 s later). Frames recorded before this change (all of tests A–D) still carry the late names.
6. With failure frames from more prints, train the classifier (3B) and compare it with the anomaly score and the VLM on the same frames.
