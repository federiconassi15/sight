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

## Controls

Green switches at the bottom are active. Keys 1 through 5 start enabled.

| Key | Feature |
|---|---|
| 1 | Hand skeletons, finger count, pointing, middle finger |
| 2 | Body skeletons. Also supplies landmarks to 5 and 6 |
| 3 | Objects, tracking and held-item estimates |
| 4 | 3D pointing and surface ring. Needs 1, plus 3 for object names |
| 5 | Face contours, expression cues, head orientation and rough gaze |
| 6 | Local face recognition. E enrolls one consenting person. X twice erases all profiles |
| 7 | Automatic local product inspection, text, barcodes, color and dimensions |
| 8 | Relative depth, desk zones and distance references |
| 9 | Measurements, gesture tools, history and inventory |
| P / Space | Start or cancel pointing calibration / sample the current marker |
| D | Toggle full 640 object scans |
| Click a box / I | Inspect the smallest box clicked / inspect focused object or whole scene |
| Z / R | Click two opposite desk corners / set current target's reference distance |
| F / C / Q or Esc | Fullscreen / clear message and drawing / quit |

### Pointing

Place the camera near the screen, keep your wrist and knuckles visible, and extend just the index finger. Press P, aim naturally at each of the five crosses, pause briefly and press Space once per target. Recalibrate after moving the camera or changing your seating position. Use one pointing hand at a time. The amber arrow shows the inferred direction. Green marks a hit and the label gives one of nine areas within the box. Amber alone means no confirmed object under the cursor.

The [OpenCV Zoo hand model](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe) predicts wrist-relative 3D joints from rotated RTM hand crops. Forward gestures use a calibrated projection of the index ray onto the video. Sideways gestures estimate the middle of the ray's intersection with a foreground region. The tint and ring are drawn on the live video and clipped to a GrabCut foreground estimate when available, otherwise to the box. This is a monocular estimate. A hidden fingertip, clutter, mirrors or overlapping objects can cause misses. The optional relative depth map is a separate visualization. It does not measure a physical ray intersection.

### Object inspection

The detector uses [YOLOE-26s prompt-free](https://docs.ultralytics.com/models/yoloe/) with 4,585 labels. The app merges near-duplicate proposals, smooths votes over recent updates and rescans the original pixels near your hand or target. Generic guesses can appear as unidentified or uncertain. A grip estimate uses palm scale, several finger contacts and a short dwell. The camera cannot prove contact. Pickup, put-down and drop labels are motion estimates.

Key 7 automatically checks candidates, prioritizing the current target. Tesseract reads visible markings, ZXing reads codes, and an optional local vision model suggests a category. With Ollama running, use `ollama pull qwen3-vl:2b`. Alternatively start Sight with `bash run.sh --llama` for an already running multimodal llama-server on localhost port 8080. Inspection sends crops to that local service. I can send the full image when nothing is selected. Keep 7 off to inspect only on demand. Product guesses have a question mark. The brand and model fields are filtered against recognized text. OCR, model output and code contents can all be incorrect. Barcodes are displayed without opening links or querying an external catalog.

Use `bash run.sh --px-cm 15` if a known 10 cm object spans 150 pixels at the desk plane. Dimensions use axis-aligned boxes. R estimates distance changes from the same object's apparent width, assuming fixed orientation. The [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) inset and near percentage are relative within the current frame. The desk rectangle and distance reference last for the session.

### People and tools

Key 5 estimates visible movements such as smiles, frowns, blinks and raised brows from 68 RTMW face points. Gaze is an approximate horizontal pupil offset. These are movement cues with heuristic intensities. Key 6 uses [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) on aligned crops. Enable 2 and 6, have just one consenting person face the camera, then press E. Repeat individually for other people. Profiles are numbered. Unmatched faces show Unknown. Face matching can misidentify people and should never authorize access. No video or face photos are recorded by Sight. Templates are stored unencrypted in `~/.local/share/sight/faces.npy` with owner-only permissions. Calibration and custom poses live in the same directory.

Key 9 shows finger bend, wrist angle, pinch, motion trails, possible snaps, two-hand combinations, joint angles, body motion, nod and shake estimates. Track numbers are temporary. The rotating wireframe and mannequin illustrate bounding proportions and inferred limb depth. They are approximations. G records a static pose by bend angles. A enables pinch drawing. K enables a pinch keyboard with a local text buffer. M enables real pointer movement and pinch clicks on X11 with xdotool installed. Press the same key again or disable 9 to stop. Desktop input starts disabled.

## Update

For the first upgrade, close Sight and run `cd ~/Downloads/sight && git pull --ff-only && bash update.sh --gpu`. Future upgrades use UPDATE then CONFIRM within four seconds. This checks for a clean tracked main checkout and the expected origin, fast-forwards and relaunches through update.sh. Check the launching terminal for installation prompts. Lip reading is removed. Old downloaded weights in ~/.cache/sight/avsr are unused.

## Performance

The default preview target is 45 FPS. Camera capture uses a latest-frame slot, MJPEG on USB, and independent model workers. Preview FPS counts newly displayed frames. Worker timings include optical flow and reused boxes. Inference rates vary independently. A camera delivering 30 FPS limits fresh video to 30 FPS. Use `--fps 30` for a lower cap. Scans, depth and face matching are throttled under detected thermal or GPU load. Keep 6 through 9 off for the lightest configuration with 3D pointing and expressions.

## Jetson GPU

Close the old window and run `cd ~/Downloads/sight && git pull --ff-only && bash update.sh --gpu`. The update uses your existing environment and JetPack packages, and may ask for sudo to install missing NVIDIA bindings. Keep the Jetson powered during the first build. Subsequent runs use `bash run.sh`.

On Jetson, Sight uses CUDA via TensorRT for the hand detector, hand pose, person detector, whole-body pose and YOLOE, even with CPU-only PyTorch. The updater builds one engine at a time, verifies each with actual inference and caches plans under ~/.cache/sight/trt-v1. Two YOLOE plans cover 512 and 640 (D). The box-only export keeps the best label per candidate. TensorRT 10 can select FP16 tactics. Engines are device-specific. Never copy them from another system.

The live status shows TRT after a worker returns results. Tracked updates can reuse detections. Camera capture, coordinate transforms, filtering, drawing, optical flow and the additional 3D hand, face and depth passes use CPU. Ollama manages its own device. A GPU setup failure stops the forced update. A live worker failure shows ERROR. To explicitly use the portable backend, run `bash run.sh --cpu`. On other platforms YOLOE can use CUDA-enabled PyTorch, with CPU ONNX Runtime for pose.

## Troubleshooting

```bash
bash run.sh --camera /dev/video0
bash run.sh --cpu --size 416 --expire 3
bash run.sh --conf 0.50
bash run.sh --camera http://CAMERA_IP:81/stream
bash run.sh --camera 0 --second http://CAMERA_IP:81/stream
```

The last example runs a second independent process with its own model memory and accepts an OpenCV-readable MJPEG stream. Replace CAMERA_IP with your ESP32 camera's address. Network reads can block during reconnect. For a USB camera check /dev/video* permissions, close other camera apps and try another index. If the window says ERROR, read the terminal traceback. Use a graphical session for live viewing.

## Checks

```bash
.venv/bin/python -m unittest -v
bash run.sh --check blank
.venv/bin/python smoke.py photo.jpg --output annotated.jpg
```

The last command runs all three workers concurrently three times on a local photo and saves the final overlay. Use a new output filename to avoid overwriting an image. Model licenses remain with the upstream projects.
