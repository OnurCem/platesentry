# Design notes

This document explains how PlateSentry works, why it is built this way, and what was learned from running it against a real printer. The user-facing documentation is in the [README](../README.md).

## Goals and constraints

- **No extra hardware.** Use the camera that is already in the printer.
- **Free and private.** No subscription, no cloud inference, no images leaving the user's network.
- **Stock printer setup.** It has to work with the printer in normal cloud mode, so Bambu Handy and Bambu Studio keep working.
- **Runs on a laptop.** The reference machine is an Apple M1 Mac with 8 GB of RAM.
- **Honest about uncertainty.** A missed failure costs a spool; a false alarm costs trust. The system should say "I can't tell" rather than guess.

## Architecture

```mermaid
flowchart LR
    subgraph Printer
        CAM[Camera<br/>JPEG :6000 / RTSPS :322]
        MQTT[MQTT broker :8883]
        FTP[FTPS storage :990]
    end

    subgraph PlateSentry
        C[camera.py<br/>latest frame]
        S[printer.py<br/>state, stage, progress]
        P[project.py<br/>3MF preview, height]
        G{analysis_gate<br/>printing? past min_layer?}
        D[detector.py<br/>prompt + JSON schema]
        T[monitor.py<br/>confidence threshold,<br/>N-in-a-row streak]
        R[dataset.py<br/>frame recorder]
        W[web.py<br/>UI + API]
    end

    O[(Ollama<br/>local VLM)]
    N[Notifications<br/>macOS / ntfy]

    CAM --> C
    MQTT --> S
    FTP --> P
    S --> G
    C --> G
    G -->|frame + context| D
    P -->|preview + expected height| D
    D <--> O
    D --> T
    D --> R
    T --> N
    T --> W
    S --> W
    C --> W
```

Every `check_interval_sec` seconds the monitor reads the printer state. If the printer is actually printing and past the first layers, the latest camera frame is sent to a local vision-language model, together with the slicer preview of the job and the expected part height. The model's structured answer feeds a small temporal filter that decides whether to alert.

## Key decisions

### 1. A general vision-language model instead of a trained detector

The established approach (for example Obico, formerly The Spaghetti Detective) is a purpose-trained object detector for spaghetti. It is fast and accurate for that one failure mode, but it needs labeled training data, and it does not explain itself or generalize to other failures.

PlateSentry uses an off-the-shelf multimodal model (`gemma3:4b` by default) zero-shot, through Ollama:

| | Trained detector | Local VLM (chosen) | Cloud VLM API |
|---|---|---|---|
| Training data needed | Yes | No | No |
| Failure types | The trained ones | Any, described in the prompt | Any |
| Explains its decision | No | Yes (`reason`) | Yes |
| Uses job context (3MF) | Hard | Yes, in the prompt | Yes |
| Cost / privacy | Free / local | Free / local | Per-call / images leave the network |
| Latency per frame | < 1 s | 5–15 s on an M1 | 2–5 s |

A check every 45 seconds makes the VLM's latency irrelevant, and the model can be swapped with one config value. The cost of this choice is that accuracy is not known in advance, which is why the project includes an [evaluation harness](#evaluation).

### 2. Structured output with an abstain option

The model is not asked for free text. The request passes a JSON schema to Ollama's constrained decoding (`format`), with enums for the verdict and the problem type, and runs at temperature 0:

```json
{"verdict": "ok | failure | uncertain",
 "problem": "none | spaghetti | detached | blob | air_printing | other",
 "confidence": 0.0, "reason": "..."}
```

Two consequences:

- The output is always parseable; an unexpected response degrades to `uncertain` instead of crashing or alerting.
- `uncertain` is a first-class answer. The camera often cannot see the part (a thin black part on a black plate, or a part hidden behind the toolhead), and the prompt tells the model to abstain in these cases instead of guessing.

**Changed after the failure tests:** the verdict is no longer the model's. The model now fills in `description`, `solid_part_on_plate` and `loose_tangled_strands`, and `detector.decide()` derives the verdict (strands → `failure`, part → `ok`, otherwise `uncertain`). See [second results](#second-results-the-model-observes-the-code-decides).

### 3. Temporal filtering instead of single-frame decisions

A single frame is never enough to alert. A frame counts as a failure only when `verdict == "failure"` and `confidence >= min_confidence` (0.6). An alert needs `failures_to_alert` (3) such frames in a row. An `ok` resets the streak, and `uncertain` leaves it unchanged, so an unclear frame neither hides a real failure nor creates a false one.

The trade-off is detection delay. With the defaults, a failure is reported about 2–3 minutes after it becomes visible. That is still minutes into a print that can take hours.

### 4. Conditioning the model on the job

"Is something wrong in this picture?" is a hard question without knowing what is being printed. Supports can look like spaghetti, and an empty plate at 40% progress is a failure only if the parts should be visible by then.

When a print starts, PlateSentry downloads the job's 3MF from the printer over FTPS and extracts:

- the slicer's rendered preview of the plate (`Metadata/plate_N.png`),
- the final height and layer count from the G-code header,
- the object names.

The prompt then contains two images, the preview and the live frame, plus text like *"Finished height: 33.96 mm. So the parts should currently be about 13.6 mm tall."* The prompt states explicitly that the preview is a rendering from a different angle, so that the model uses it for shape and placement and does not compare pixels.

The `--ablate-reference` evaluation option measured whether this context helps. **It did not, and it was removed from the prompt:** with it, `gemma3:4b` described "the cube clearly visible on the plate" at 0.95 confidence on an empty plate. The 3MF is still downloaded and its preview shown in the web UI. Since the model no longer receives the reference, `--ablate-reference` now gives the same numbers in both rows.

### 5. Gating on the printer's state machine

Analyzing every frame while the printer is "running" wastes time and produces nonsense verdicts during preparation: during heating, bed leveling or nozzle wiping the plate is empty by design. The printer reports its current stage (`stg_cur`) over MQTT; frames are analyzed only in stage 0 (printing) and after about `min_layer` layers.

### 6. Local web UI with no dependencies

The UI is a single HTML file served by Python's standard library. It shows a live MJPEG stream, progress, the reference preview, the check history with the model's reasons, and the flagged frames. Showing the model's reasoning next to the frame makes it easy to see why it was right or wrong, and that is what drives prompt changes.

![The web UI during a 100 mm print: the reference preview from the 3MF, the expected height at the current layer, and the model's last checks](images/web-ui.png)

## Findings from a real printer

These came from testing against a Bambu Lab P1S in cloud mode, and they changed the design:

| Observation | Consequence |
|---|---|
| The camera (port 6000), MQTT status and FTPS all work in cloud mode. Only the "LAN Only Liveview" setting may be needed for the camera. | LAN Only Mode is not required; users keep Bambu Handy. |
| The printer rejects a third-party `pause` command in cloud mode with `err_code 0x05024007`. | Pausing became opt-in, documented as needing LAN Only Mode + Developer Mode; the command's reply is read and shown to the user instead of assuming success. |
| `layer_num` in incremental MQTT reports lags far behind (layer 1 shown at 58% progress); full status only arrives on request. | Progress is estimated from the percentage as well; a full status refresh is requested every 5 minutes. |
| FTPS passive data connections use ports 2024–2025. | Documented firewall rules; without them, login works but listings hang. |
| During `PREPARE` the 3MF on the printer is still 0 bytes while the printer downloads it from the cloud. | Wait for `gcode_file_prepare_percent == 100`, validate the ZIP, and never cache partial downloads. |
| Some numeric fields arrive as strings (`"100"`). | All numeric fields are normalized when read. |
| The camera sits low and looks across the plate. The first prompt said "from above", and the model was then unsure about thin dark parts. | The prompt describes the real geometry and when to abstain; air printing is only reported when the plate is clearly visible and parts should be at least 10 mm tall. |
| `mc_percent` is time based and already counts preparation: it was 3–5% while the printer heated, cleaned the nozzle and homed, and 5% at layer 1 of 599. Estimating the layer from it opened the gate at layer 1. | A reported layer number is trusted; the percentage is only used when the layer is missing, minus the percentage seen during preparation. |
| With light filament and a 100 mm part, `gemma3:4b` first answered `uncertain` ("blurry", "dark") for every frame although the part was clearly visible. Once the expected height passed 10 mm, it flagged a clearly visible 13 mm part as `air_printing` at 0.95 confidence, copying the prompt's rule ("the parts should already be at least 10 mm tall") word for word, and raised a false alert. | The prompt no longer contains a height threshold the model can copy; air printing is defined as no part on the plate at all. The schema asks for an `observation` of the frame before the verdict, and `ok` is the expected answer when the part is visible. On the frames from that print, this turned the false alarms and abstentions into correct `ok` answers. |
| The same model also copies the expected height into its own description ("the part appears to be about 50 mm tall" for a first layer). | It cannot be trusted to judge height, so air printing detection with a 4B model remains weak; see [limitations](#limitations-and-next-steps). |
| On an M1 Mac (8 GB), `gemma3:4b` takes about 25 s for the first call (model load) and 5–15 s after that, with one or two images. | 45-second check interval by default. |

## Evaluation

Prompt and model changes should be measured, not guessed. PlateSentry has a small evaluation workflow:

1. **Collect.** With `"record_frames": true`, every analyzed frame is saved to `data/dataset/` with its print context, the job's 3MF and the live prediction.
2. **Label.** Fill in the `label` column of `labels.csv` (`ok`, `failure` or `skip`) and optionally the `problem` type.
3. **Evaluate.** Run the frames again through one or more models:

   ```bash
   platesentry --eval data/dataset --models gemma3:4b,qwen2.5vl:3b --ablate-reference
   ```

   This prints a comparison table and saves every prediction to `eval-<timestamp>.json` for error analysis.

Metrics (a frame is "flagged" exactly as in the live monitor):

| Metric | Meaning |
|---|---|
| Precision | Of the flagged frames, how many were real failures |
| Recall | Of the real failures, how many were flagged |
| False alarm rate | Of the good frames, how many were flagged |
| Uncertain rate | How often the model abstained |
| Problem accuracy | Of the correctly flagged failures, how often the failure type was right |
| Latency p95 | Seconds per frame, 95th percentile |

### First results: one successful print

**Dataset:** 127 frames from a single print that succeeded, on a P1S (white PLA, a 100 mm part, 599 layers, chamber light on). Frames were saved by the live monitor about once a minute from layer 1 to the last layer, and every frame was reviewed by hand and labeled `ok`. **There are no failure frames yet**, so precision and recall cannot be measured. This run measures only false alarms and abstention. Model `gemma3:4b` on an M1 Mac (8 GB), temperature 0. The "before" row replays the same frames with the prompt from the previous commit.

| Prompt | 3MF reference | `ok` | `uncertain` | False alarms (flagged frames) | Alerts (3 in a row) | Latency mean / p95 (s) |
|---|---|---|---|---|---|---|
| Before (commit `7d46110`) | yes | 0 (0%) | 121 (95.3%) | 6 (4.7%), all `air_printing` | 1 | 30.0 / 33.8 |
| Current | yes | 119 (93.7%) | 7 (5.5%) | 1 (0.8%), `detached` | 0 | 29.5 / 33.7 |
| Current | no | 123 (96.9%) | 4 (3.1%) | 0 | 0 | 20.2 / 21.8 |

What this shows, and what it does not:

- The old prompt made the model abstain on almost every frame of a clearly visible white part, and the false `air_printing` alert it caused (see [findings](#findings-from-a-real-printer)) is reproduced exactly. The current prompt answers `ok` on 94–97% of the frames, and its single false failure stays alone, so the temporal filter never alerts.
- On this print the 3MF reference did not help: with it, the model abstains slightly more often (it compares a half-printed part with the finished preview) and each check takes about 9 s longer. The cases where the reference is meant to help (supports that look like spaghetti, an empty plate late in a print) do not occur in this dataset, so this is not evidence against the reference in general.
- Temperature 0 makes the runs repeatable: replaying the frames gave the same verdicts as the live monitor.
- One print, one part, one filament color and one lighting setup is a small and highly correlated sample. Failure frames (deliberately failed prints, such as unsupported overhangs or a part without bed adhesion) are needed before recall can be reported.

### Second results: the model observes, the code decides

**Why the failures were missed.** The 11 failure frames from tests A–C were replayed through `gemma3:4b` with one change at a time:

| Variant | Failure frames flagged | Good cube frames flagged |
|---|---|---|
| As in the live monitor: whole frame, 3MF preview and expected height, model chooses the verdict | 0 / 11 | 0 / 17 |
| Whole frame, no job context | 0 / 11 (the confident "cube clearly visible" answers on an empty plate turn into `uncertain`) | 0 / 17 |
| Cropped to the plate, no job context, same prompt | 1 / 11 (7 of 11 observations mention loose filament, but the verdict stays `ok` or `uncertain`) | 0 / 17 |
| Cropped, neutral yes/no question: "are there loose tangled strands?" | **8 / 11** | **0 / 17** |

Three things stacked up: the job context made the model describe what it expected rather than what it saw; on the whole frame a 20 mm part is a few pixels wide after the model's resize; and the verdict instructions ("only report failure when clearly visible", a long list of things that are not failures) overrode what the model had just described. The same model also reported a solid part in every one of the 11 frames, including the empty plates of the air-printing test, so "no part" cannot be used to detect air printing.

**After the change** (crop `[0.28, 0.19, 0.78, 1.0]`, `platesentry --eval data/dataset`, all 155 labeled frames):

| | Earlier detector | Current detector |
|---|---|---|
| Failure frames flagged | 0 / 11 | 7 / 11 (spaghetti 3/3, detachment 2/4, air printing 2/4) |
| Alerts (3 in a row) on a failure test | 0 | 1 (spaghetti, at the third check after the strands appeared) |
| Good frames flagged | 1 / 127 | 5 / 144 (3.5%) |
| Alerts on a good print | 0 | 0 (flags at layers 470–491 of the 100 mm part, never 3 in a row) |
| Latency mean / p95 | 29.5 / 33.7 s | 15 / 17 s |

The five false flags are all on the 100 mm part's folded, draped surface, which the model calls "uneven filament". The crop's bottom edge is at the bottom of the frame because the P1S bed moves down as the print grows (see the README, *Cropping the frame*). The detachment and air-printing frames that are caught are the ones with strands; a part that is missing or moved is still invisible to a single frame. Like everything here, these are a few prints of one part shape and one filament, not a general recall figure.

### Third results: automatic crop

The fixed crop only fits parts near the middle of the plate. The automatic crop (`platesentry/autocrop.py`) computes it per frame:

- **Where the parts are.** The sliced 3MF the printer runs has no meshes, and `plate_N.json`'s boxes cover only the first layer (test C's floating island is missing from it). The extrusion moves in the 3MF's gcode give the real footprint: a 5 mm grid of extruded cells, grouped into parts, plus the exact Z of every layer (`; Z_HEIGHT:`). The purge line, prime tower and start/end gcode are left out.
- **Where that is in the frame.** A pinhole camera with an equidistant fisheye lens (12 parameters), fitted by Levenberg–Marquardt in plain Python to 41 points read off recorded P1S frames: cube corners at several layers, the plate's front-right corner traced over a 100 mm print, and points along the plate's edges (with one coordinate unknown). RMS 8 px. The camera sits about 17 mm left of and 20 mm behind the plate's front-left corner, 14 mm above the nozzle plane. Because the bed moves and the camera does not, a point at height h on the part is at h − Z in camera terms.
- **The crop.** Each part's footprint + 12 mm, from the plate to its printed height + 8 mm, projected and padded; at least 360 px, grown downwards only. Parts far apart get separate crops that the monitor checks in turn, one model call per check.

`platesentry --overlay` draws all of this on recorded frames; the boxes enclosed the parts and the spaghetti on every frame checked, from layer 1 to 100 mm. All 155 labeled frames, `gemma3:4b`:

| | Fixed crop `[0.28, 0.19, 0.78, 1.0]` | Automatic crop |
|---|---|---|
| Failure frames flagged | 7 / 11 (detachment 2/4, air printing 2/4, spaghetti 3/3) | 7 / 11 (detachment 1/4, air printing 3/4, spaghetti 3/3) |
| Good frames flagged | 5 / 144 | 20 / 144 (18 / 144 in a first run whose crop reached up into the toolhead) |
| Alerts (3 in a row) on the good 100 mm print | 0 | 2 |
| Latency mean / p95 | 15 / 17 s | 19 / 22 s |

On the cube tests the automatic crop is smaller than the fixed one (about 430 × 430 px against 640 × 583), and it gives the same recall. The extra false flags are all on the 100 mm part from layer 417 on, where its folded, draped surface fills the crop; the automatic crop there, `[0.21, 0.33, 0.74, 1.0]`, differs from the fixed one by less than a tenth of the frame on each side. So the model's answer on that surface changes with small changes of framing, and the fixed crop's 5 / 144 is partly luck. So the default, `"auto_crop": "when_needed"`, keeps the manual crop while every part printed so far is inside it (its footprint + 3 mm, about the calibration's error, from the plate to the printed height + 8 mm) and switches to the automatic crop only for parts outside it; `"always"` and `"off"` force one or the other. On the recorded prints every frame stays on the manual crop (the 100 mm part's left edge is 4 mm inside it), so the results are the fixed crop's. Next: prints with parts at the edges and far apart (tests F and G in `tools/test_prints/README.md`), where the fixed crop cannot see the parts at all, and more good prints of tall parts with rough surfaces.

## Limitations and next steps

- **Only strands are detected.** With the observe-then-decide detector, 7 of 11 failure frames are flagged, all through strands (see [second results](#second-results-the-model-observes-the-code-decides)). Missing or moved parts need a comparison over time, such as the per-print anomaly bank in [TRAINING.md](TRAINING.md#10-next-steps).
- **Strand look-alikes.** A rough or folded surface was read as strands on 3.5% of good frames. A fast anomaly score that decides when to ask the VLM, or a second frame for comparison, would cut these.
- **Air printing.** Small models repeat the expected height given in the prompt instead of measuring it from the frame, so a missing part late in a print is not reliably detected. Comparing frames over time (next point) is the more promising route.
- **Single-frame input.** The model sees one frame at a time. Feeding two frames a few minutes apart would make detachment and air printing much easier to detect.
- **Distillation.** Once enough frames are labeled, a small image classifier could be trained on VLM-plus-human labels to get sub-second, lower-power checks, with the VLM kept for explanations. The plan, the failure-print tests and a first one-class anomaly prototype (39 ms per frame) are in [TRAINING.md](TRAINING.md).
- **Untested models.** The RTSP camera path for X1/H2/P2S printers is implemented but not yet verified on hardware.
- **Pause in cloud mode** is blocked by the printer firmware; notifications are the supported action.
