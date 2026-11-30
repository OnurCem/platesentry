# PlateSentry

Local, free print-failure detection for Bambu Lab 3D printers.

PlateSentry reads frames from your printer's built-in camera and has a vision model running on your own computer ([Ollama](https://ollama.com)) check them for spaghetti, detached parts, nozzle blobs and air printing. When it sees a problem several times in a row, it notifies you. Nothing is sent to a cloud service, and there is no subscription.

> PlateSentry is an independent project. It is not affiliated with, endorsed by or supported by Bambu Lab. "Bambu Lab" is a trademark of its owner.

## Features

- Live camera view, print progress and check history in a local web UI
- Failure detection with a local vision model (default: `gemma3:4b`)
- Uses the job's 3MF as a reference: the model sees the slicer preview of the finished parts and how tall they should be by now
- Skips preparation (heating, bed leveling, ...) and the first layers, when there is nothing useful to see
- Notifications through macOS Notification Center and/or [ntfy](https://ntfy.sh) (free push to your phone)
- Works with the printer in normal cloud mode; Bambu Handy and Bambu Studio keep working

## Compatibility

| Printer | Camera | Status |
|---|---|---|
| P1S | JPEG stream, port 6000 | Tested |
| P1P, A1, A1 mini | JPEG stream, port 6000 | Should work, not tested yet |
| X1 series, H2 series, P2S | RTSPS, port 322 (needs ffmpeg and **LAN Only Liveview** on the printer) | Experimental, not tested yet |

Reports for untested models are very welcome. Please open an issue.

What works in each printer mode (tested on a P1S):

| | Cloud mode (default) | LAN Only Mode + Developer Mode |
|---|---|---|
| Camera | Yes | Yes |
| Printer status (MQTT) | Yes | Yes |
| Reading the job's 3MF (FTPS) | Yes | Yes |
| Pausing the print | **No**: the printer rejects it (`0x05024007`) | Yes |
| Bambu Handy remote access | Yes | No |

In cloud mode PlateSentry only **notifies** you; you pause from Bambu Handy or the printer's screen.

## Requirements

- macOS or Linux (Windows should work too but is untested), with Python 3.9 or newer
- [Ollama](https://ollama.com) and a vision model. About 4 GB of free RAM is enough for `gemma3:4b`
- The computer must reach the printer on the local network
- For X1/H2/P2S printers: [ffmpeg](https://ffmpeg.org)

## Setup

### 1. Printer details

On the printer's screen:
- **IP address** and the 8-digit **access code**: Settings → WLAN (or Network)
- **Serial number**: Settings → Device

If the camera does not answer, turn on **LAN Only Liveview** on the printer. You do not need LAN Only Mode for this.

### 2. Ollama

```bash
brew install ollama
```
```bash
brew services start ollama
```
```bash
ollama pull gemma3:4b
```

On Linux, see [ollama.com/download](https://ollama.com/download). Other vision models (e.g. `qwen2.5vl:3b`, or larger ones if you have the memory) can be set with `model` in the config.

### 3. PlateSentry

```bash
git clone https://github.com/OnurCem/platesentry.git && cd platesentry
```
```bash
python3 -m venv .venv && .venv/bin/pip install -e .
```
```bash
cp config.example.json config.json
```

Put your printer's IP address, access code and serial number into `config.json`. That file is listed in `.gitignore`; keep it private.

### 4. Try it

Save one camera frame (connection test):
```bash
.venv/bin/platesentry --snapshot frame.jpg
```

Run the model on a photo (for example a photo of a failed print):
```bash
.venv/bin/platesentry --test-image photo.jpg
```

Start monitoring:
```bash
.venv/bin/platesentry
```

Then open **http://localhost:8080**.

Your computer must stay awake while it monitors a print; PlateSentry does not prevent sleep.

## How it works

Every `check_interval_sec` seconds, while the printer is printing:

1. The latest camera frame is sent to the local model, together with the slicer preview from the job's 3MF and the expected part height at the current progress.
2. The model answers `ok`, `failure` or `uncertain`, with a problem type, a confidence and a short reason.
3. A `failure` with at least `min_confidence` raises the streak; an `ok` resets it; `uncertain` leaves it unchanged. When the streak reaches `failures_to_alert`, you get a notification (and, if enabled and possible, the print is paused).

Checks do not run while the printer is preparing (heating, leveling, homing, ...) or before about `min_layer` layers are printed.

Flagged frames are saved in `data/alerts/`, the latest analyzed frame in `data/latest.jpg`, and downloaded 3MF files in `data/jobs/`.

## Configuration

`config.json` (see `config.example.json`):

| Key | Default | Meaning |
|---|---|---|
| `printer_ip` | | Printer IP address |
| `access_code` | | 8-digit access code from the printer's screen |
| `serial` | | Serial number. Without it, status, 3MF reference and pause are disabled |
| `camera` | `auto` | `auto`, `jpeg` (port 6000) or `rtsp` (port 322) |
| `model` | `gemma3:4b` | Ollama vision model |
| `ollama_url` | `http://localhost:11434` | Ollama server |
| `check_interval_sec` | `45` | Seconds between checks |
| `min_layer` | `2` | Wait until about this many layers are printed |
| `failures_to_alert` | `3` | Failures in a row before alerting |
| `min_confidence` | `0.6` | Minimum model confidence to count a failure |
| `use_reference` | `true` | Download the job's 3MF and use it as a reference |
| `auto_pause` | `false` | Pause on alert. Only works in LAN Only Mode + Developer Mode |
| `ntfy_topic` | | ntfy topic for phone push; pick a long random name, topics are public |
| `ntfy_server` | `https://ntfy.sh` | ntfy server (can be self-hosted) |
| `data_dir` | `data` | Where frames and 3MF files are stored |
| `web_host` / `web_port` | `127.0.0.1` / `8080` | Web UI address |

## Network and firewall

PlateSentry connects to these TCP ports on the printer:

| Port | Used for |
|---|---|
| 6000 | Camera (A1/P1 series) |
| 322 | Camera (X1/H2/P2S series) |
| 8883 | Status and commands (MQTT over TLS) |
| 990 | 3MF download (FTPS) |
| 2024–2030 | FTPS data connection (seen on a P1S) |

If the printer is on a separate Wi-Fi network or VLAN (for example an IoT or guest network), allow these ports from your computer to the printer in your router's firewall.

## Command-line options

```
platesentry [--config FILE] [--no-web] [-v]
platesentry --snapshot FILE                 save one camera frame and exit
platesentry --test-image FILE [--reference 3MF] [--layer N/TOTAL]
platesentry --project JOB_NAME_OR_3MF       read a job's 3MF and save its preview
```

## Security and privacy

- Camera frames are analyzed locally and never leave your computer, unless you enable ntfy, which sends the alert text and frame to your ntfy server.
- The web UI has no password and listens only on `127.0.0.1` by default. If you set `web_host` to `0.0.0.0`, anyone on your network can see the camera and press "Pause print".
- The printer uses self-signed certificates, so PlateSentry does not verify TLS certificates when talking to it. Use it on a network you trust.
- Do not share or commit `config.json`: the access code gives full local access to the printer.

## Limitations

- Small local models make mistakes. Watch a few prints with the history table before trusting alerts, and tune `min_confidence` and `failures_to_alert`.
- Thin or dark parts on a dark plate are hard to see from the camera's low angle; the model then usually answers `uncertain`.
- Keep the chamber light on during prints; the model cannot judge dark frames.

## Development

Run the tests:
```bash
.venv/bin/python -m unittest
```

`tools/fake_printer.py` serves a camera stream (and optionally a fake Ollama) from a JPEG file, so you can work on the UI without a printer:
```bash
.venv/bin/python tools/fake_printer.py --image frame.jpg
```

## License

[MIT](LICENSE)
