# Sight

A local Linux webcam viewer for object detection, hand tracking and body pose. The large amber number adds the extended fingers on up to two visible hands. A fist reads **0**, no hands reads **--**, and **?** means the landmarks are uncertain. Each wrist gets its own count. L and R use the closest confident body wrist when available.

## Install on the Jetson desktop

Connect the USB webcam, open a terminal on the graphical desktop and run

```bash
git clone https://github.com/federiconassi15/sight.git && cd sight && bash install.sh
```

Use Python 3.10–3.12 with venv, Git, libGL and an X11 or XWayland desktop. On Ubuntu, if dependencies are missing, run
`sudo apt install git python3-venv libgl1 libxcb-cursor0`.
Allow several GB for dependencies and pretrained weights. No training or reference images are needed. The installer uses a project virtual environment with access to system packages, downloads YOLOE, checks its checksum, warms up the models on a blank frame and launches when DISPLAY is set. RTMLib caches its own checkpoints under ~/.cache/rtmlib. Start again with `bash run.sh`.

| Control | Action |
|---|---|
| 1 / 2 / 3 | Toggle hands, body or objects independently |
| D | Toggle high-detail 640-pixel object scans |
| L | Begin or cancel optional silent lip reading |
| F | Fullscreen |
| Click a box | Ask local Qwen about the smallest box under the pointer |
| I / C | Inspect the whole frame or clear the answer |
| Q / Esc | Quit |

Qwen is optional. When an Ollama server is installed and running locally the installer pulls [qwen3-vl:2b](https://ollama.com/library/qwen3-vl:2b). Otherwise install Ollama separately and run `ollama pull qwen3-vl:2b` to enable inspection. The app sends only requested images to localhost and asks Ollama to unload afterward. A model guess can be wrong, especially when markings are unreadable. On memory-constrained machines, skip inspection. Sight does not record webcam footage.

## Updating an existing checkout

Close Sight first. Run `git pull --ff-only && bash update.sh` inside the project. Add `--lips` to update.sh to download the optional English visual speech model (about 1 GB, noncommercial research weights). This uses the existing virtual environment and runs the tests before launching.

### Silent clips

Press L and center your lips on the horizontal line. Your mouth should fill roughly half the square width. After two seconds, silently say one short English phrase during the three-second countdown. Keep your head still. L cancels capture, C clears the result. The preview stays live during decoding, but decoding uses additional CPU and RAM. No audio is requested. Only grayscale mouth crops go into a local subprocess via a pipe. They are never saved. An uncertain guess can contain entirely invented words. Never use these guesses to authorize actions.

The optional decoder uses [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al., its English vsr_trlrs3_base checkpoint and a small beam search. It requires modern PyTorch (2.1 or later). Setup verifies SHA-256 for the pinned upstream code archive and weights. If download fails, retry with `.venv/bin/python lips.py --setup`. No clip model loads during normal tracking.

### Tracking

An extended index shows a pointing arrow in image coordinates. The middle-finger gesture works with the thumb in either position. Short forward/backward optical-flow checks move joints for up to three updates between model passes. A failed check triggers a fresh detection. The object worker reuses still scenes briefly and can track moving boxes for two updates. D switches to full 640 scans for finer objects at greater cost. Similar overlapping boxes are merged and coordinates smoothed. The low-latency default can miss small objects. Preview FPS includes tracked frames. It does not measure neural inference throughput.

## What runs

- Green boxes come from [YOLOE-26s prompt-free](https://docs.ultralytics.com/models/yoloe/). Its 4,585 tags include concepts as well as objects. Several scene/action tags are suppressed in vision.py. Lower confidence increases false positives.
- Cyan lines show body and foot connections from RTMW via [RTMLib](https://github.com/Tau-J/rtmlib). The model returns 133 points per person. Face mesh points are omitted to avoid clutter.
- Amber lines connect 21 points per hand from a separate RTMDet + RTMPose pipeline. Finger angles and palm-relative distances produce the count. Hold hands facing the camera with fingers separated. Edge-on poses, overlapping hands and folded thumbs can fool the 2D estimate. If two people are visible, their hands may be combined.
- Each worker processes the latest available frame. Overlays can trail fast motion. The top FPS is preview speed. The bottom times show worker update costs. Cached boxes are marked separately. Pose overlays expire after 1.5 seconds. Slow object results can remain up to 1.5 seconds after completion, with a default four-second capture-age limit. The default object input size is 384 on CPU or 512 on CUDA.

## Jetson GPU

Close the old window and run `cd ~/sight && git pull --ff-only && bash update.sh --gpu`. The update uses your existing environment and JetPack packages, and may ask for sudo to install missing NVIDIA bindings. Keep the Jetson powered during the first build. Subsequent runs use `bash run.sh`.

On Jetson, Sight uses CUDA via TensorRT for the hand detector, hand pose, person detector, whole-body pose and YOLOE, even with CPU-only PyTorch. The updater builds one engine at a time, verifies each with actual inference and caches plans under ~/.cache/sight/trt-v1. Two YOLOE plans cover 512 and 640 (D). The box-only export keeps the best label per candidate. TensorRT 10 can select FP16 tactics. Engines are device-specific. Never copy them from another system.

The live status shows TRT after a worker returns results. Tracked updates can reuse detections. Camera capture, coordinate transforms, filtering, drawing, optical flow and the optional lip decoder use CPU. Ollama manages its own device. A GPU setup failure stops the forced update. A live worker failure shows ERROR. To explicitly use the portable backend, run `bash run.sh --cpu`. On other platforms YOLOE can use CUDA-enabled PyTorch, with CPU ONNX Runtime for pose.

## Troubleshooting

```bash
bash run.sh --camera /dev/video0
bash run.sh --cpu --size 416 --expire 3
bash run.sh --conf 0.50
bash run.sh --camera http://CAMERA_IP:81/stream
```

The last example accepts an OpenCV-readable MJPEG stream. Replace CAMERA_IP with your ESP32 camera's address. Network reads can block during reconnect. For a USB camera check /dev/video* permissions, close other camera apps and try another index. If the window says ERROR, read the terminal traceback. Use a graphical session for live viewing.

## Checks

```bash
.venv/bin/python -m unittest -v
bash run.sh --check blank
.venv/bin/python smoke.py photo.jpg --output annotated.jpg
```

The last command runs all three workers concurrently three times on a local photo and saves the final overlay. Use a new output filename to avoid overwriting an image. Model licenses remain with the upstream projects.
