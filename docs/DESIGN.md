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

The `--ablate-reference` evaluation option measures whether this context actually helps.

### 5. Gating on the printer's state machine

Analyzing every frame while the printer is "running" wastes time and produces nonsense verdicts during preparation: during heating, bed leveling or nozzle wiping the plate is empty by design. The printer reports its current stage (`stg_cur`) over MQTT; frames are analyzed only in stage 0 (printing) and after about `min_layer` layers.

### 6. Local web UI with no dependencies

The UI is a single HTML file served by Python's standard library. It shows a live MJPEG stream, progress, the reference preview, the check history with the model's reasons, and the flagged frames. Showing the model's reasoning next to the frame makes it easy to see why it was right or wrong, and that is what drives prompt changes.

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

**Status:** the evaluation tooling is complete and tested. A labeled dataset from real prints, including deliberately failed ones, is being collected; results will be added here.

## Limitations and next steps

- **Accuracy is not yet measured** on a representative dataset (see above).
- **Single-frame input.** The model sees one frame at a time. Feeding two frames a few minutes apart would make detachment and air printing much easier to detect.
- **Distillation.** Once enough frames are labeled, a small image classifier could be trained on VLM-plus-human labels to get sub-second, lower-power checks, with the VLM kept for explanations.
- **Untested models.** The RTSP camera path for X1/H2/P2S printers is implemented but not yet verified on hardware.
- **Pause in cloud mode** is blocked by the printer firmware; notifications are the supported action.
