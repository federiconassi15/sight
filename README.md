<div align="center">

<img src="docs/logo.svg" width="88" height="88" alt="Sight logo">

<sub>POINT AT THINGS / IT KNOWS WHAT YOU MEAN</sub>

# Sight

**Point your finger at something in the room. Sight tells you what it is.**

Hands · Body · Objects · 3D pointing · One cheap webcam, everything local

![Jetson](https://img.shields.io/badge/Jetson-20252d?style=flat-square&logo=nvidia&logoColor=76B900)
![Python](https://img.shields.io/badge/Python-20252d?style=flat-square&logo=python&logoColor=79B8FF)
![OpenCV](https://img.shields.io/badge/OpenCV-20252d?style=flat-square&logo=opencv&logoColor=5EF08A)
![TensorRT](https://img.shields.io/badge/TensorRT-20252d?style=flat-square&logo=nvidia&logoColor=76B900)
![Linux](https://img.shields.io/badge/Linux-20252d?style=flat-square&logo=linux&logoColor=FCC624)

[Install](#install) · [What it does](#what-it-does) · [How pointing works](#how-pointing-works) · [Scores](#honest-scores) · [Full guide](docs/GUIDE.md)

<img src="docs/hero.svg" width="100%" alt="Animated drawing: a person points at a mug, then at a speaker, and Sight names each one">

<sub>Drawing of the interface. The dotted line is the trick: most people aim with their eye, not along their finger.</sub>

</div>

---

## Install

On the Jetson desktop, with a USB webcam plugged in:

```bash
git clone https://github.com/federiconassi15/sight.git && cd sight && bash install.sh
```

That is all. It builds its own Python environment, downloads the models, checks them and starts. Next time run `bash run.sh`.

<details>
<summary><b>What you need</b></summary>

<br>

Python 3.10–3.12 with venv, Git, libGL and an X11 or XWayland desktop, plus several GB for dependencies and weights. If something is missing on Ubuntu:

```bash
sudo apt install git python3-venv libgl1 libxcb-cursor0
```

No training and no reference images. A computer without a Jetson GPU works too, only slower: `bash run.sh --cpu`. Pick a camera with `bash run.sh --camera /dev/video0`.

</details>

## What it does

<table>
<tr>
<td width="50%" valign="top">

### 👉 Points in 3D

Follows your finger into the room through a live distance map and names what it reaches. A sideways finger does not count just because something sits behind it in the picture.

`no calibration` · `learns how you aim`

</td>
<td width="50%" valign="top">

### ✋ Reads hands

Two hands, 21 joints each, finger counts and gestures. Keeps going when the hand is small, turned or half hidden.

`fist` · `open` · `pointing` · `pinch to lock`

</td>
</tr>
<tr>
<td valign="top">

### 🧍 Tracks bodies

Skeletons with shoulders, elbows and eyes, which also tell Sight where a far hand must be.

`up to 3 people`

</td>
<td valign="top">

### 📦 Names objects

Over 2,000 words for everyday things. It zooms into the corners of the picture to find the small ones.

`edit things.txt to change the words`

</td>
</tr>
</table>

> [!NOTE]
> The camera picture never leaves your computer. There is no account and no cloud.

## Controls

Click a switch in the side panel or press its key.

| Key | | Key | |
|:---:|:---|:---:|:---|
| `1` | Hands | `F` | Fullscreen |
| `2` | Body | `H` | Help |
| `3` | Targets | `S` | Speed details |
| `4` | Pointing | `C` | Release a locked target |
| `5` | Face ID | `Q` | Quit |
| `6` | Motion trails | right click | Lock a target |

Pinch thumb and index after pointing to lock what you hit. Every other key is in the [guide](docs/GUIDE.md#controls).

## How pointing works

```mermaid
flowchart LR
    A["Webcam"] --> B["Hand, arm, eye"]
    A --> C["Distance map"]
    A --> D["Objects"]
    B --> E["600 arm poses<br>that fit the picture"]
    C --> E
    E --> F{"What do most<br>of them hit?"}
    D --> F
    F --> G(["mug, 2.4 m"])
```

1. **One camera cannot see depth**, so Sight tries 600 arm poses that match the picture, the proportions of a body and the distance map.
2. **Most people aim with their eye.** They put the fingertip on the line between eye and target. Following the finger itself lands too high. Some do aim along the finger, and Sight learns which one you are.
3. **Every pose votes** for the objects it hits, and the votes add up over a moment. That is why the answer stays calm instead of flickering.

## Honest scores

No cherry-picking. These are the current numbers and the marks they still have to reach.

| | Now | Goal |
|:---|:---:|:---:|
| Right object while pointing, simulated rooms | 75 % | 95 % |
| The same after it learned that you aim by eye, simulated | 85 % | 95 % |
| Names something although you point out of the picture, simulated | 9 % | 0 % |
| Large objects found / named, 100 new photos | 89 / 81 % | 95 % |
| Small objects found / named, 100 new photos | 60 / 56 % | 95 % |
| One finger read correctly | 91 % | 95 % |

How they are measured and what comes next is in [loop/STATE.md](loop/STATE.md).

## Update

Click **Update** in the side panel and click it again within four seconds. The first run may download new models and spend several minutes per additional TensorRT engine. Leave the launching terminal open. If your version predates the button, close Sight and run `cd ~/Downloads/sight && git pull --ff-only && bash update.sh --gpu`. This checks for a clean tracked main checkout and the expected origin, fast-forwards and relaunches through update.sh. Check the launching terminal for installation prompts.

## More

| | |
|:---|:---|
| [Guide](docs/GUIDE.md) | Every feature, optional exact calibration, performance, checks |
| [Accuracy loop](loop/STATE.md) | Pass marks, scores of every round, known limits |
| [things.txt](things.txt) | The words Sight may use for objects |

**Standing on** [OpenCV Zoo](https://github.com/opencv/opencv_zoo) · [RTMLib](https://github.com/Tau-J/rtmlib) · [Ultralytics](https://github.com/ultralytics/ultralytics) · [One Euro Filter](https://github.com/Casiez/OneEuroFilter) · [FreiHAND](https://lmb.informatik.uni-freiburg.de/projects/freihand/). Their licenses apply to their models and data, and FreiHAND is for research and non-commercial use.

<div align="center"><sub>Face ID is a toy. Never use it to unlock anything.</sub></div>
