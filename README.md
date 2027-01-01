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

Over 2,000 words for everyday things. It looks closely at one part of the picture after the other to find the small ones.

`edit things.txt to change the words`

</td>
</tr>
<tr>
<td colspan="2" valign="top">

### 🖐️ Knows what you hold up

Hold something into the camera. Sight takes a close look, names it and reads the words printed on it, so a carton becomes *yoghurt, "Arla Yoghurt Naturell"*. A name with a question mark is a guess.

`exact names come from the print` · `phones only as "iphone" or "cell phone" for now`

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
3. **People look at what they point at.** A small network sees where you look, and that breaks ties between neighbors. Looking at the screen changes nothing.
4. **No finger to see? The arm counts.** A hand can be too small, too blurred or turned away. A stretched arm then points by itself, unless its hand is holding something.
5. **Every pose votes** for the objects it hits, and the votes add up over a moment. That is why the answer stays calm instead of flickering.

## Honest scores

No cherry-picking. These are the current numbers and the marks they still have to reach.

| | Now | Goal |
|:---|:---:|:---:|
| Right object while pointing, photos of strangers in streets, crowds and classrooms | 57 % (31 of 54) | 95 % |
| Wrong object named on the same photos | 15 % (8 of 54) | 5 % |
| A pointing hand is seen as pointing, small hands in room photos | 90 % | 95 % |
| The same in simulated rooms | 73 % | 95 % |
| Hands found on photos of ordinary people | 82 % | 98 % |
| Something held up with the other hand, simulated | 87 % | 95 % |
| A phone on top of the drawers, simulated | 58 % | 95 % |
| Names something although you point out of the picture, simulated | 11 % | 0 % |
| Something in a hand is named right once Sight has found it, photos of strangers | 77 % (108 of 140) | 95 % |
| Names of held things shown without a question mark are right | 100 % (52 of 52) | 98 % |
| Words read from a package are really on it, webcam quality | 98 % (117 of 120) | 95 % |
| Large objects found / named, photos | 97 / 93 % | 95 % |
| Small objects found / named, photos | 60 / 47 % | 95 % |
| Small things in crowded scenes, found / named after looking around for 15 seconds | 30 / 25 % | 95 % |
| Tiny things across the room, found / named in a single close look, 1080p camera | 35 / 30 % | 95 % |
| One finger read correctly | 91 % | 95 % |

How they are measured and what comes next is in [loop/STATE.md](loop/STATE.md).

## Update

Sight updates itself when it starts, and goes back to the last version that worked if a new one fails. To update right away click **Update** in the side panel twice. Your settings and edited files are never touched, and `bash run.sh --no-update` turns it off. [Details](docs/GUIDE.md#update)

## More

| | |
|:---|:---|
| [Guide](docs/GUIDE.md) | Every feature, optional exact calibration, performance, checks |
| [Accuracy loop](loop/STATE.md) | Pass marks, scores of every round, known limits |
| [things.txt](things.txt) | The words Sight may use for objects |

**Standing on** [SigLIP 2](https://huggingface.co/google/siglip2-base-patch32-256) · [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [Gaze-LLE](https://github.com/fkryan/gazelle) and [gazelle-dinov3](https://github.com/PINTO0309/gazelle-dinov3) · [OpenCV Zoo](https://github.com/opencv/opencv_zoo) · [RTMLib](https://github.com/Tau-J/rtmlib) · [Ultralytics](https://github.com/ultralytics/ultralytics) · [One Euro Filter](https://github.com/Casiez/OneEuroFilter) · [FreiHAND](https://lmb.informatik.uni-freiburg.de/projects/freihand/). Their licenses apply to their models and data, and FreiHAND is for research and non-commercial use.

<div align="center"><sub>Face ID is a toy. Never use it to unlock anything.</sub></div>
