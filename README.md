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

Click the numbered buttons or press the matching keys. Green means active. Keys 1 through 4 start enabled. H opens help. Turning on a dependent feature enables its required tracker. Turning off that tracker disables its dependents.

| Key | Button | Action |
|---|---|---|
| 1 | Hands | Hand joints, finger count, pointing and middle finger gestures |
| 2 | Body | Body skeletons, also supplies face landmarks |
| 3 | Objects | B cycles three stable objects, focus only and eight objects |
| 4 | Point | 3D arrow and ring. P calibrates, Space samples, 0 checks accuracy, V toggles sideways targeting |
| 5 | Expression | Face contours, visible expression cues, head orientation and rough gaze |
| 6 | Face ID | E enrolls one consenting person. X twice erases all profiles |
| 7 | Product | Scan the held, pointed or locked item for text, codes and product markings |
| 8 | Depth | Relative range of the focused item. Z sets desk corners and R sets a distance reference |
| 9 | Tools | T cycles hand confidence, body measurements and inventory |
| O | Read Text | Freeze a clean frame for local OCR |

Right click an object to lock it or left click to lock and inspect. C releases the lock. I inspects the target or the full frame. D toggles 640 object scans. F switches fullscreen. Q quits.

### Read text

Press O or click READ TEXT. Drag over the lettering or press Space to scan the entire frozen image. Use the wheel or J and K to scroll. Y copies the full result with wl-copy, xclip or xsel. If none are available Y prints the text in the launching terminal. R reselects an area. O or Esc returns to the live view. OCR runs locally using RapidOCR with a Tesseract fallback. Results can misread stylized lettering or small print. The preview font has limited Unicode support. Copied text retains the OCR characters.

### Pointing

Each camera source has separate left and right profiles. **Press P after updating.** The new projection uses its own v5 profiles. Earlier profiles stay on disk and are ignored. For best results keep the camera fixed near the display and use the same hand, seating position and window size for calibration and normal use.

1. Press **P**. Extend your index finger toward the cross, with the other fingers curled and wrist in view. Keep your aiming hand still and use the other hand for Space.
2. When the cross turns green press **Space**. Follow nine markers across the video. Backspace repeats the previous marker and P cancels.
3. Aim at three fresh markers the same way. These measure accuracy separately. Sight reports mean miss as a percentage of the video diagonal. It keeps the previous profile if the mean exceeds 5.5%, any check misses by more than 9%, or the initial fit is inconsistent.

4. Press **0** for five new targets. Hold each pose until green and press Space. The ring stays hidden to avoid steering you toward the answer. The mean and worst miss are in video pixels. This check never refits your profile. P cancels. Repeat from a different seating position to check sensitivity.

Sight learns from image position, wrist, palm scale and 3D index direction. It compares prediction errors when leaving each marker out and penalizes shaky signals. Calibration ignores repeated copies of the same hand measurement. The live cursor filters small movements and responds faster to larger ones. The ring location is independent of object detections. Green indicates a matching object. Amber means the cursor has no match. Right click can restrict selection to a single object. C releases it.

**V** switches explicitly between calibrated screen aim and sideways scene targeting. Sideways mode estimates where a finger extended across the camera view meets an object. Screen aim is the default. Profiles are kept locally per camera source. A changed aspect ratio requires recalibration. Press P again after moving the camera.

The [OpenCV Zoo hand model](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe) predicts wrist-relative 3D joints from rotated crops supplied by a dedicated MediaPipe palm detector. Each hand can reacquire independently of the body. Sight checks smaller regions for distant hands and also uses RTMDet and RTMPose for recovery. A separate gesture check can label a raised middle finger even if an uncertain thumb prevents a full count. Each refinement uses the same frame as the 2D joints. A MediaPipe gesture embedding and classifier complement finger bend, reach and thumb spread. Forward gestures use a calibrated projection of the index ray onto the video. Sideways gestures estimate the middle of the ray's intersection with a foreground region. The tint and ring are drawn on the live video and clipped to a neural mask, GrabCut foreground estimate or the box, in that order. This is a monocular estimate. A hidden fingertip, clutter, mirrors or overlapping objects can cause misses. Depth is displayed as a relative range for the selected item. It does not measure a physical ray intersection.

Before calibration the arrow uses an estimated screen intersection. Sight assumes a centered camera, a 53 cm screen and an 8 cm palm unless U supplies physical settings. Sideways rays use the scene. The dashed guide connects the arrow to the projected region. A hit shows the object and its region. An off-screen projection has no ring. Only J enables a fingertip cursor. Press [ or ] to select the anatomical left or right profile manually and backslash to resume automatic selection. P enables hands, body and pointing. Keep your eyes, shoulders, elbow and wrist visible. Sight checks the matched body wrist and timing, then compares hand-only predictions with separate dominant-eye, elbow, wrist, shoulder and physical screen inputs. Only the best qualifying fit is kept. If its cues disappear, Sight uses the hand-only fit. The blend must improve mean check error without increasing the worst miss. Hand-only calibration must also pass so it can take over during body tracking loss. Three checks are a short screening test, not a guarantee of accuracy.

Sight rejects isolated jumps and adapts smoothing to movement. A triangular correction grid is retained only when it reduces validation error. The ring scales with movement and measured error. Shift-click the intended spot while pointing to correct a small consistent bias. Up to 24 adjustments are saved per profile with the strongest effect near the click. Recalibration clears them. Pinch thumb and index together briefly after pointing to lock the last item. Use C to release. In V mode, 8 can use relative depth to estimate the intersection along the ray in a still scene. Keep V off for screen calibration.

H then Tab opens advanced controls. Hold one fully open hand with thumb spread for at least six fresh tracking updates. W saves median proportions from up to 15 updates. The small finger network uses synthetic joint geometry and works alongside anatomical and gesture checks. A second hand network estimates missing joints when its palm landmarks agree with the first. When that fails, short occlusions use palm rotation, movement and scale for up to 105 ms. Bold cyan links and a ~ by the wrist count mark reconstructed joints, including estimated links behind the palm. Sight compares 3D joint depth against the triangles between wrist and knuckles. Sight ignores inferred index joints for aiming and ignores low-confidence pinches. A neural model can also return confident predictions for hidden joints, so the display cannot identify every occlusion. Key 9 exposes temporary hand IDs, swipe direction and per-finger confidence scores. These scores are heuristic.

Optional setup before P

- U accepts six space-separated fields. Enter screen width, height, camera offset right and down from screen center, typical fingertip distance from camera, then left or right for the dominant eye. Use millimeters, for example `530 300 0 -165 380 right`. Press Enter. The physical estimate is an additional calibration input.
- L writes `~/.local/share/sight/checkerboard.png`. Print the full board flat. Press Space in ten different positions and tilts with all corners visible. L cancels. Poor views may need a repeat. Lens correction and focal lengths for screen projection apply only at the calibrated resolution. Repeat P after changes.

### Object inspection

The detector uses [YOLOE-26s prompt-free](https://docs.ultralytics.com/models/yoloe/) with 4,585 labels. The app merges near-duplicate proposals, smooths votes over recent updates and rescans the original pixels near your hand or target. Generic guesses can appear as unidentified or uncertain. A grip estimate uses palm scale, several finger contacts and a short dwell. The camera cannot prove contact. Pickup, put-down and drop labels are motion estimates.

A second YOLO26n segmentation pass checks common objects at a lower rate. When 7 is active, Sight aligns up to five focused crops and reconstructs a larger crop when they agree. Right-click a detected item and press N to name it or Y to save its visible logo. Ctrl-right-click opens a correction directly. Type a name and press Enter. Local matching uses MobileNet features and verified ORB correspondences. Y saves a distinctive logo example. Matching retail codes can retrieve a confirmed item. Sight stores hashed code references with the descriptors. If there is no printed brand, even if a generic category is available, MobileCLIP compares two views against 65 brand prompts and negative examples. Only a clear agreement appears as a possible logo in the evidence line. It cannot verify an exact model. The installer downloads about 90 MB of additional tokenizer and model data from [MobileCLIP S0](https://huggingface.co/Xenova/mobileclip_s0/tree/757d59c9c6870a76a4b0306f05f5061bca15c39f). Its license is cached as ~/.cache/sight/mobileclip-LICENSE. Small, plain or unfamiliar logos may have no match. The latest 96 references are searched. Local descriptors, names and last observed pixel boxes live in `~/.local/share/sight/products/`. Delete that directory to forget them. A match is a suggestion, not proof of an exact model.

Key 7 automatically checks only a focused item. For a stable focus, Sight compares OCR from the reconstructed crop and two camera crops, and flags conflicting readings. RapidOCR and Tesseract read visible markings, ZXing reads codes, and an optional local vision model suggests a category. With Ollama running, use `ollama pull qwen3-vl:2b`. Alternatively start Sight with `bash run.sh --llama` for an already running multimodal llama-server on localhost port 8080. Inspection sends crops to that local service. I can send the full image when nothing is selected. Keep 7 off to inspect only on demand. Product guesses have a question mark. The brand and model fields are filtered against recognized text. OCR, model output and code contents can all be incorrect. Barcodes are displayed without opening links or querying an external catalog.

Use `bash run.sh --px-cm 15` if a known 10 cm object spans 150 pixels at the desk plane. Dimensions use axis-aligned boxes. R estimates distance changes from the same object's apparent width, assuming fixed orientation. The [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) model estimates relative depth. The label compares the object's central region to the current frame and shows Near, Mid-range or Far. The desk rectangle and distance reference last for the session.

### People and tools

Key 5 estimates visible movements such as smiles, frowns, blinks and raised brows from 68 RTMW face points. Gaze is an approximate horizontal pupil offset. These are movement cues with heuristic intensities. Key 6 uses [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) on aligned crops. Enable 2 and 6, have just one consenting person face the camera, then press E. Repeat individually for other people. Profiles are numbered. Unmatched faces show Unknown. Face matching can misidentify people and should never authorize access. No video or face photos are recorded by Sight. Templates are stored unencrypted in `~/.local/share/sight/faces.npy` with owner-only permissions. Calibration and hand profiles live in the same directory.

Key 9 shows temporary hand ID, per-finger confidence, swipes and double pinches. T cycles through hand diagnostics, body motion and object inventory. The previous drawing, keyboard, mouse, custom pose recorder and rotating illustrations have been removed. Older saved files are left untouched.

## Update

Click UPDATE then CONFIRM within four seconds. The first run may download new models and spend several minutes per additional TensorRT engine. Leave the launching terminal open. If your version predates the button, close Sight and run `cd ~/Downloads/sight && git pull --ff-only && bash update.sh --gpu`. This checks for a clean tracked main checkout and the expected origin, fast-forwards and relaunches through update.sh. Check the launching terminal for installation prompts. Lip reading is removed. Old downloaded weights in ~/.cache/sight/avsr are unused.

## Performance

The default preview target is 45 FPS. S shows measured camera and preview rates, frame age since capture, hand age and worker timings. Worker Hz includes successful tracking and reuse. It counts completed updates, including empty results. Motion prioritizes hands and arm updates over object scans. Sight requests automatic exposure, focus and white balance on supported USB webcams and attempts to restore their original modes on exit. USB setup tries 1280x720, 960x540, 848x480, 640x480 and 640x360 to find the requested rate. Camera FPS measures delivered frames. The upper FPS display measures the preview. Camera capture uses a latest-frame slot, MJPEG on USB, and independent model workers. Preview FPS counts newly displayed frames. Worker timings include optical flow and reused boxes. Inference rates vary independently. A camera delivering 30 FPS limits fresh video to 30 FPS. Use `--fps 30` for a lower cap. Scans, depth and face matching are throttled under detected thermal or GPU load. Keep 6 through 9 off for the lightest configuration with 3D pointing and expressions.

## Jetson GPU

Close the old window and run `cd ~/Downloads/sight && git pull --ff-only && bash update.sh --gpu`. The update uses your existing environment and JetPack packages, and may ask for sudo to install missing NVIDIA bindings. Keep the Jetson powered during the first build. Subsequent runs use `bash run.sh`.

Body tracking uses YOLOX-M 640 and RTMW X-L 384×288. Sight runs the body pose model on each body update, checks for head or torso evidence, and gives hand engines higher CUDA stream priority where supported. Expect the first update to build new body engines and a palm engine. The larger models increase GPU load.

On Jetson, Sight uses CUDA via TensorRT for the hand detector, hand pose, person detector, whole-body pose and YOLOE, even with CPU-only PyTorch. The updater builds one engine at a time, verifies each with actual inference and caches plans under ~/.cache/sight/trt-v1. Two YOLOE plans cover 512 and 640 (D). The box-only export keeps the best label per candidate. TensorRT 10 can select FP16 tactics. Engines are device-specific. Never copy them from another system.

The live status shows TRT after a worker returns results. Tracked updates can reuse detections. Camera capture, coordinate transforms, filtering, drawing, optical flow, OCR and the gesture classifier use CPU. Additional TensorRT plans are attempted for YOLO26n segmentation, SFace, MobileNet, MobileCLIP vision and Depth Anything with portable fallbacks. Small tensors can use CUDA mapped memory on Jetson. Set SIGHT_MAPPED=0 to use explicit copies. The 3D hand pass first tries a TensorRT graph with byte input and GPU color conversion and normalization. Standard TensorRT and ONNX Runtime remain fallbacks. A weak hand crop can trigger a rate-limited LiteRT retry on CPU. Brand text embeddings use CPU and are cached in memory. Sight disables ONNX Runtime telemetry when initializing its portable inference sessions. Ollama manages its own device. A GPU setup failure stops the forced update. A live worker failure shows ERROR. To explicitly use the portable backend, run `bash run.sh --cpu`. On other platforms YOLOE can use CUDA-enabled PyTorch, with CPU ONNX Runtime for pose.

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

### Offline accuracy checks

Run `.venv/bin/python benchmark.py samples.json --precision` from the Sight directory. Use your own images at the calibrated camera resolution. Paths are relative to the manifest. Each field except image is optional. Specify total extended fingers, intended aim in video pixels and exhaustive object labels with left, top, right, bottom pixel coordinates.

```json
[
  {"image":"calibration-open.jpg","calibration":true},
  {"image":"point.jpg","fingers":1,"digits":[0,1,0,0,0],"aim":[410,225],"objects":[["cup",362,180,478,324]]}
]
```

Use varied single-hand images marked calibration for INT8 and separate test images. For single-hand rows, digits is an optional thumb-first list of extended fingers. Missing detections count as misses. The command reports per-digit hits, median and 95th percentile hand pipeline latency after startup, label and box matches at IoU 0.5, hand counts, calibrated cursor coverage and mean and 95th percentile pixel error. Precision trials compare the bundled LiteRT landmarker and FP32, FP16 and INT8 convolution variants of the ONNX hand network on single-hand crops. Jetson builds isolated TensorRT plans. Unsupported conversions are reported. With --cpu, ONNX Runtime can promote operations to float. These timings cover crop inference only. They do not predict live FPS. Benchmark variants never replace live models.
