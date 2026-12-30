# Sight guide

Everything in detail. The short version is in the [README](../README.md).

## What runs

- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) supplies MediaPipe palm and 3D hand landmarks, YuNet face detection and SFace matching. The face worker uses OpenCV FaceDetectorYN and aligns each crop with FaceRecognizerSF. It works with body tracking off.
- [RTMLib](https://github.com/Tau-J/rtmlib) supplies body pose and independent hand recovery. The Jetson path reuses its image transforms and runs the pose networks through TensorRT.
- [One Euro Filter](https://github.com/Casiez/OneEuroFilter) smooths measured hand joints and the pointer. Each hand has separate 2D and 3D filters. Lost tracks reset.
- [Ultralytics](https://github.com/ultralytics/ultralytics) supplies YOLO26s boxes and masks for 79 everyday classes plus YOLOE names for everything else. YOLOE may only answer with the physical things listed in [things.txt](../things.txt), so edit that file to add or remove words. On a Jetson the next update rebuilds the engines for a changed list. A name followed by ? is a guess. All looks at the same thing are weighed together: both detectors on the whole picture and, when their engines are ready, two larger detectors that study one part of the picture at a time. [evidence.json](../evidence.json) holds how far each of them can be trusted. Names outside the everyday classes get a second opinion from [SigLIP2](https://huggingface.co/google/siglip2-base-patch32-256) (Apache-2.0), which compares the thing with every word in the list. If it is unsure Sight says the general word, or nothing. Words you add yourself skip this check until `loop/word_vectors.py` is run. Without these optional models Sight works as before. Sight uses OpenCV GrabCut when a selected target needs a mask. Turn **3** off to stop scanning for objects and keep the line.
- While somebody points, a small network estimates what that person looks at, and things there become likelier targets. It is [gazelle-dinov3](https://github.com/PINTO0309/gazelle-dinov3) by Katsuya Hyodo, based on [Gaze-LLE](https://github.com/fkryan/gazelle) by Ryan et al. (CVPR 2025), both under the MIT license, with weights derived from Meta's DINOv3. It runs on the processor with one thread and is left out when its file is missing or the device is hot.
- Something held in a hand gets a close look every few seconds, in the background on one processor thread. [SigLIP 2](https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX) by Google (Apache 2.0) compares it with the words in `names.npz` and decides the name together with the detectors. Two networks of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache 2.0) read what is printed on it. Text is shown after two looks agree. Sight finds the held thing by the hand around it, by the arm when the hand is hidden, or because something large appears right in front of the camera. The thing you point at gets the same look when it is large enough. All of this rests while the device is hot.
- Sight still handles model scheduling, finger counting, gesture decisions, calibration, hand and arm matching, and target selection. OpenCV affine transforms map calibration triangles. One webcam cannot directly measure fully hidden fingers or exact distances to objects.

## Controls

Everything Sight says is in the panel beside the picture. Text there changes only once a new reading has lasted, so single misreadings never flash. Click a switch or use its number. The first four start enabled. Face ID and Motion start off.

| Key | Control | Action |
|---|---|---|
| 1 | Hands | Joints, finger counts and basic gestures. W saves open-hand proportions |
| 2 | Body | Skeletons and optional arm cues |
| 3 | Targets | Focus only by default. B cycles eight boxes, three boxes and focus only. D toggles detail |
| 4 | Point | Line from the finger to the spot it reaches. Aim calibrates itself. V points only into the room, P measures the screen by hand |
| 5 | Face ID | E enrolls one consenting person. X twice erases all profiles |
| 6 | Motion | Short cyan trails with temporary IDs for up to four moving regions at once |

Motion uses [OpenCV MOG2](https://docs.opencv.org/4.x/d1/dc5/tutorial_background_subtraction.html) and OpenCV Kalman filters on a reduced CPU image. Keep the camera still and allow half a second for startup. Motion works without any other toggle. It does not choose pointing targets. Stationary subjects fade into the background. Lighting changes can trigger false detections and crossing regions can exchange IDs.

H opens help, Tab changes page, F toggles fullscreen, S shows timings and Q quits. Right-click a target to lock it. C releases it.

For enrollment, have one consenting person face the camera alone, close enough for a clear face. Repeat individually for other people. Profiles are numbered. Matching can misidentify people and should never authorize access. Templates are stored unencrypted in `~/.local/share/sight/faces.npy`. Older caches and saved profiles are left on disk during upgrades.

## Pointing

Pointing needs no calibration. Pointing into the room is measured from the picture alone. For pointing at the screen Sight reads the monitor size from `xrandr` and follows the position of its window, assuming a camera on top of the monitor. While you point it learns the constant offset of your finger from the items you dwell on, and keeps it between runs. It needs about six dwells before it changes anything. In a simulation with 2 to 8 items on the screen the typical miss fell from 5.5 to 3 cm after 12 dwells.

The manual fit below is optional and measures the screen more exactly. Each camera source has separate left and right profiles. Use **0** to check an existing calibration. For best results keep the camera fixed near the display and use the same hand, seating position and window size for calibration and normal use.

1. Press **P**. Extend your index finger toward the cross, with the other fingers curled and wrist in view. Keep your aiming hand still and use the other hand for Space.
2. When the cross turns green press **Space**. Follow nine markers across the video. Backspace repeats the previous marker and P cancels.
3. Aim at three fresh markers the same way. These measure accuracy separately. Sight reports mean miss as a percentage of the video diagonal. It keeps the previous profile if the mean exceeds 5.5%, any check misses by more than 9%, or the initial fit is inconsistent.

4. Press **0** for five new targets. Hold each pose until green and press Space. The ring stays hidden to avoid steering you toward the answer. The mean and worst miss are in video pixels. This check never refits your profile. P cancels. Repeat from a different seating position to check sensitivity.

Sight estimates the distance of your fingertip from the metric 3D hand, then fits the position, size and tilt of your real screen. Because this describes the screen instead of one hand position, it keeps working when you move. A position-bound fit is used only when it is clearly more accurate on the three check markers. Profiles saved by older versions still load, but press P once to get the new fit. A slightly shaky hold is averaged for up to 0.9 seconds instead of being refused. Calibration ignores repeated copies of the same hand measurement. The live cursor filters small movements and responds faster to larger ones. The ring location is independent of object detections. Green indicates a matching object. Amber means the cursor has no match. Right click can restrict selection to a single object. C releases it.

Sight decides from the 3D direction whether you aim at the screen or at something in the room. For the room it follows the finger through a depth map until it touches a surface, trying many directions around the measured one, and collects evidence over about 0.2 s. A sideways finger therefore passes in front of things that lie meters behind it. The ring marks the spot it reaches even when no object there has a name. Items covering more than a fifth of the picture count as background. With the shoulder in view Sight tries hundreds of arm poses that fit the picture, the known proportions of a body and the depth map. Most people put the fingertip on the line from the eye to the target, so most poses aim along that line at first. Sight then learns by itself which of the two you do and keeps that in ~/.local/share/sight/style.json. The line turns gray while nothing is reached.

A hand across the room covers only a few dozen pixels. Sight then uses the arm: it zooms in where the body model sees a wrist, tries several crops, and takes the slope into the room from the distances of shoulder, elbow and wrist. An outstretched arm with the fingers held together also counts as pointing. The body model therefore keeps running slowly while its overlay is off. **V** forces room pointing only. Profiles are kept locally per camera source. A changed aspect ratio requires recalibration. Press P again after moving the camera.

The [OpenCV Zoo hand model](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe) predicts wrist-relative 3D joints from rotated crops supplied by a dedicated MediaPipe palm detector. Each hand can reacquire independently of the body. Sight checks smaller regions for distant hands and also uses RTMDet and RTMPose for recovery, mainly just after a hand is lost. When a hand hides its palm, for example while holding something, RTMPose places it at the end of the arm. A failed optional hand model is retried automatically. A separate gesture check can label a raised middle finger even if an uncertain thumb prevents a full count. Each refinement uses the same frame as the 2D joints. A MediaPipe gesture embedding and classifier complement finger bend, reach and thumb spread. Forward gestures use a calibrated projection of the index ray onto the video. Gestures into the room use distances from a YOLO26 depth model that runs on the CPU in the background, about every 0.5 s while pointing. On 109 Kinect rooms its object distances were off by roughly 16 percent. The tint and ring are drawn on the live video and clipped to a neural mask, GrabCut foreground estimate or the box, in that order. This is a monocular estimate. A hidden fingertip, clutter, mirrors or overlapping objects can cause misses.

Without a reported monitor size Sight assumes a 53 x 30 cm screen unless U supplies physical settings. Sideways rays use the scene. A line connects the fingertip to the projected region. A hit shows the object and its region. An off-screen projection has no ring. Only J enables a fingertip cursor. Press [ or ] to select the anatomical left or right profile manually and backslash to resume automatic selection. P enables hands, body and pointing. Keep your eyes, shoulders, elbow and wrist visible. When the screen fit is not used, Sight checks the matched body wrist and timing, then compares hand-only predictions with separate dominant-eye, elbow, wrist, shoulder and physical screen inputs. Only the best qualifying fit is kept. If its cues disappear, Sight uses the hand-only fit. The blend must improve mean check error without increasing the worst miss. Hand-only calibration must also pass so it can take over during body tracking loss. Three checks are a short screening test, not a guarantee of accuracy.

Sight rejects isolated jumps and adapts smoothing to movement. A triangular correction grid is retained only when it reduces validation error. The ring scales with movement and measured error. Shift-click the intended spot while pointing to correct a small consistent bias. Up to 24 adjustments are saved per profile with the strongest effect near the click. Recalibration clears them. Pinch thumb and index together briefly after pointing to lock the last item. Use C to release. Keep V off for screen calibration.

H then Tab opens advanced controls. Hold one fully open hand with thumb spread for at least six fresh tracking updates. W saves median proportions from up to 15 updates. Two small networks correct the hand model's 3D joints for the index direction and for four straight or folded fingers. They were trained on [FreiHAND](https://lmb.informatik.uni-freiburg.de/projects/freihand/), which is licensed for research and non-commercial use, with `train_hand3d.py`, including shrunken and blurred copies for distant hands. A third small network, `fingers.onnx`, looks at the picture of the hand together with its joints and scores all five fingers. It was trained with `train_fingers.py` on FreiHAND and on photos from [HaGRIDv2](https://github.com/hukenovs/hagrid) (Nuzhdin et al. 2024, a variant of CC BY-SA 4.0), including shrunken, dark, blurred, recolored and partly covered hands. Its scores add up over a few frames. A finger changes only on clear evidence, and an uncertain one stays as it was. Without the file Sight counts from the joints alone. An older finger network uses synthetic joint geometry and works alongside anatomical and gesture checks. A second hand network estimates missing joints when its palm landmarks agree with the first. When that fails, short occlusions use palm rotation, movement and scale for up to 105 ms. Bold cyan links and a ~ by the wrist count mark reconstructed joints, including estimated links behind the palm. Sight compares 3D joint depth against the triangles between wrist and knuckles. Sight ignores inferred index joints for aiming and ignores low-confidence pinches. A neural model can also return confident predictions for hidden joints, so the display cannot identify every occlusion.

Optional setup before P

- U accepts six space-separated fields. Enter screen width, height, camera offset right and down from screen center, typical fingertip distance from camera, then left or right for the dominant eye. Use millimeters, for example `530 300 0 -165 380 right`. Press Enter. The physical estimate is an additional calibration input.
- L writes `~/.local/share/sight/checkerboard.png`. Print the full board flat. Press Space in ten different positions and tilts with all corners visible. L cancels. Poor views may need a repeat. Lens correction and focal lengths for screen projection apply only at the calibrated resolution. Repeat P after changes.

## Update

`bash run.sh` looks for a newer version on GitHub for at most four seconds and starts as usual without internet. A new version is downloaded and installed before the window opens. That can take several minutes when a TensorRT engine has to be built, so leave the terminal open.

If a new version crashes, cannot be installed or shows no picture with working networks within three minutes, Sight returns to the last version that worked, starts it and skips the failed one until a newer one exists. A version counts as working after 60 seconds of good pictures. Quitting early or a missing camera says nothing about a version.

Click **Update** in the side panel twice within four seconds to update without waiting for the next start. It has the same way back.

- Nothing is updated when tracked files such as things.txt were edited, another branch is checked out, there are own commits or the origin is a different one. Your changes are never overwritten.
- After a power cut in the middle of an update the next start completes it.
- `bash run.sh --no-update` or `SIGHT_UPDATE=0` turns all of this off.
- Notes are kept in `.git/sight`. Calibration, faces, settings and models are not touched.
- To install by hand close Sight and run `git pull --ff-only && bash update.sh --gpu`. This also brings versions that predate the button up to date.

## Performance

45 FPS is a preview target. Press S to compare live camera FPS, preview FPS, worker rates and frame age. A 30 FPS camera can supply at most 30 fresh frames per second. Worker rates include tracking and reuse.

On Jetson, TensorRT runs the main hand, body and object engines. Optional accelerated models include the palm detector, 3D hand landmarks, segmentation and SFace embedding. The everyday detector uses a 640 pixel engine that is built once during the update. Those can fall back to CPU. YuNet detection, calibration, smoothing, gesture logic and drawing use CPU. Keep the terminal open for engine preparation. For a USB device override use `bash run.sh --camera /dev/video0`. For CPU fallback use `bash run.sh --cpu`.

With a GPU, body and objects take turns and start right after the hands are done with a picture, because networks that run together slow each other down (`pace.py`). Sight measures how long each one takes and how busy and warm the device is. The body runs less often while a person is still, objects less often while a hand moves fast or stays on the same spot. LOAD LIMIT appears only when the device is hot or stays overloaded after that. `python loop/speed.py` simulates it.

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
