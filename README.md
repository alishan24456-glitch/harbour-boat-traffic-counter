# Harbour Boat Traffic Counter

Boats entering and leaving a harbour / marina channel, with a
moored-vs-moving split, from one fixed camera. YOLOv8n boat
detection (OpenCV DNN) plus centroid tracking; no
torch/ultralytics at run time.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-ONNX-orange)

## What it does

- **Boat detection** — YOLOv8n via OpenCV DNN (`yolov8n.onnx`
  shipped in this package), COCO class 8 ("boat"), every 3rd
  frame (10 rounds/s). Confidence threshold `--conf`
  (default 0.25).
- **Counting line** — a configurable segment across the
  channel (`--line "x1,y1;x2,y2"` in the 1280×720 working
  frame; default vertical x=640, y 240–700). A tracked boat
  whose centre crosses the segment is counted once per
  crossing: left-to-right **ENTERING**, right-to-left
  **LEAVING** (`--swap-directions` if your camera faces the
  other way).
- **Moored vs moving** — a track watched ≥3 s that displaced
  <25 px and is slower than 8 px/s is **MOORED**; a track
  displaced >60 px (or >20 px while faster than 15 px/s) is
  **MOVING**. Anything else stays UNDECIDED until it earns a
  label, and a moored boat that gets under way is relabelled.
- Tracking matches on velocity-predicted centres (closest
  pairs first), so a fast ship is not stolen by a stale
  moored-boat track.
- Live board (entering/leaving, moored/moving now and total,
  peak boats in view) plus a timestamped event log and
  end-of-run summary written next to the output video.

Typical use: a fixed camera over a marina entrance or harbour
channel that counts traffic per direction and separates berthed
boats from traffic, for harbour staff — no AIS receiver needed
for small craft that do not broadcast.

## Demo (honest note)

The demo video is this code running in **real mode** on fresh
free-licence stock footage (Mixkit 4301, "Tourist port with
luxury yachts" — a fixed elevated view over a harbour full of
moored yachts, 8.8 s clip looped to 30 s, downloaded for this
build and never used by any earlier project). Result: 900
frames, 300 detection rounds, 809 boat detections, 29 track
segments, peak 6 boats in view, **4 ENTERING crossings, 3
LEAVING crossings, 12 moored track segments, 4 moving track
segments**. Frames were inspected at 2 s and 6 s.

What the clip actually shows, plainly: the "entering" crossings
are a **cruise ship passing offshore behind the harbour in
timelapse** (about 450 px/s in the image, once per loop — hence
4 counts), and the "leaving" crossings are a small boat moving
right-to-left inside the harbour in three of the four loops. No
boat enters or leaves through a marina channel entrance in this
clip; it demonstrates detection, tracking, line crossing and
the moored/moving split on real harbour footage, not a channel
installation. The 12 moored segments are 3 detected yacht groups
re-counted each loop (tracks reset at loop wraps) — the packed
marina rows are detected as a few merged boxes, not one box per
hull, and the large white yacht at centre is only detected
intermittently at this confidence threshold.

Both-direction counting at normal boat speeds was verified in
**simulation mode only** (rendered harbour channel, same
tracking/counting logic judged from pixels): 30 s, 8 tracks,
**2 ENTERING, 2 LEAVING, 4 MOORED, 4 MOVING**, peak 6. The
simulation is an internal logic check, never presented as the
demo. Four other clips were downloaded and rejected first:
Mixkit 4317 (marina at sunset — sun glare, boats merged into
one wide box), 4101 (aerial marina — boats tiny, 5 s), 5363
(single boat in open water, following drone), 5007 (speedboat
almost never detected, 1/11 probe rounds).

## Honest limits

- The camera should be **fixed**, looking across the channel
  entrance so boats travel across the counting line. A panning
  or drone camera makes moored boats look moving.
- Counts are track segments, not distinct boats: a missed
  detection or occlusion can split one boat into two tracks,
  and a boat that turns around on the line is counted once per
  genuine crossing.
- YOLOv8n's "boat" class covers ships, yachts and small craft,
  but misses small, distant or tightly rafted boats — this is
  a channel traffic counter, not a berth census.
- ENTERING/LEAVING are image directions relative to the line
  you draw; check `--swap-directions` once against a boat you
  can see. Speeds are px/s in the image, not knots.

## Run it

```bat
pip install -r requirements.txt
python harbour_boat_traffic_counter.py --source pick
python harbour_boat_traffic_counter.py
python harbour_boat_traffic_counter.py --source 0
python harbour_boat_traffic_counter.py --source harbour.mp4 --loop --out demo.mp4
python harbour_boat_traffic_counter.py --simulate --duration 30 --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a
file-picker dialog. Press **Q** to quit. Output video plus
`<output>_events.log` and `<output>_summary.txt` are written
next to the chosen output path.

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV, YOLO).
