# Training a dedicated model: plan

The zero-shot VLM (`gemma3:4b`) works for "is the part there and does it look normal", but a live test on 2026-12-01 showed its limits (see [DESIGN.md](DESIGN.md#findings-from-a-real-printer)): it copies numbers from the prompt instead of reading the frame, it cannot judge height, and it takes 20–30 s per frame on an M1 with 8 GB. A small model trained on this printer's own camera could answer in well under a second and use frame-to-frame changes that the VLM never sees.

This document plans that work. Its first step, a one-class anomaly detector, has a prototype in [`platesentry/anomaly.py`](../platesentry/anomaly.py).

## Where we are

| Data | Frames | Labels |
|---|---|---|
| `data/dataset/` (live monitor, `record_frames`) | 127, about one per minute, layer 1–599 | all `ok`, checked by hand |
| `data/captures/bedside-phone-holder/` (`index.csv`) | 461, every 10 s, layer 279–599 | all `ok` (same print) |

All of it is one successful print: white PLA, one 100 mm part, chamber light on. **There are no failure frames**, so no method can report recall yet, and the frames are highly correlated (a frame 10 s later is almost the same picture).

## 1. Collecting failure frames on the P1S

Principles:

- **White PLA only**, the same filament as the good print, so the model does not learn "other colour = failure".
- **Small and short.** Each test is a small part, sliced for speed, and is stopped as soon as the failure has been visible for about 3–5 minutes (20–30 frames at 10 s). Budget: at most **10 g per test, about 50 g for the whole first round**.
- **Someone stays at the printer** for every test. Stop the print from the printer screen or Bambu Handy; do not rely on PlateSentry for that.
- **Never put a hand in the chamber while the printer moves.** Interventions (removing or knocking over a part) are done while the print is **paused**, with the door open and the nozzle parked.
- Stop immediately if filament starts to wrap around the nozzle or a blob grows on the hotend; that is the one failure that can damage the printer (heater block, thermistor wires).

Planned tests, cheapest first:

| # | Failure | How | Filament | Stop when |
|---|---|---|---|---|
| A | Air printing (part missing) | Print a small part (e.g. 20×20×15 mm cube, 2 walls, 10 % infill). At ~10 mm, **pause**, lift the part off the plate, **resume**. The printer continues extruding over an empty plate. | ~3 g | 2–3 min of extrusion in the air |
| B | Detachment (part knocked over) | Same part. At ~10 mm, **pause**, tip the part over and leave it lying on the plate (or push it 2–3 cm aside), **resume**. | ~3 g | 3 min after resume |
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

## 6. Next steps

1. Run tests A–C (about 11 g of white PLA) with `record_frames` and the 10 s capture, and label them as in section 2.
2. Score the failure frames with the current bank and report, per type, how many cross the threshold and how many minutes after onset (the first real recall numbers).
3. Record ordinary prints into the bank and re-check the threshold on a held-out *print*.
4. Try a plate-only crop and patch-level scores if spaghetti in a corner or detachment is missed.
5. With failure frames from several prints, train the classifier (3B) and compare both with the VLM on the same frames.
