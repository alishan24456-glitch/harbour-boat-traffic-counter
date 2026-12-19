#!/usr/bin/env python3
"""
Harbour boat traffic counter -- boats entering / leaving a
harbour or marina channel, with a moored-vs-moving split.

What it does:
    * Boat detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at run
      time), COCO class 8 ("boat"), every 3rd frame
      (10 rounds/s on a 30 fps working copy).
    * Centroid tracking of every detected boat.
    * Counting line -- a configurable segment across the
      channel (default: vertical line x=640, y 240..700 in
      the 1280x720 working frame). A track whose centre
      crosses the segment is counted once per crossing:
      left-to-right = ENTERING, right-to-left = LEAVING
      (use --swap-directions if your camera faces the other
      way, and --line "x1,y1;x2,y2" to place the line across
      your own channel entrance).
    * Moored vs moving -- a track watched for at least 3 s
      that has displaced under 25 px and is slower than
      8 px/s is classified MOORED; a track faster than
      15 px/s or displaced over 60 px is MOVING. Anything
      else stays UNDECIDED until it earns a label.
    * Live board (in/out counts, moored/moving now, peak
      boats in view) plus a timestamped event log and an
      end-of-run summary next to the output video.

Honest limits -- read before trusting a count:
    * The camera should be FIXED, looking across the channel
      entrance so boats travel across the counting line.
      A panning/drone camera makes moored boats look moving.
    * Counts are track segments, not distinct boats: a missed
      detection or an occlusion can split one boat into two
      tracks, and a boat that turns around on the line can be
      counted twice (once per genuine crossing).
    * YOLOv8n's "boat" class covers ships, yachts and small
      craft, but it misses small, distant or tightly rafted
      boats -- a packed marina row is often detected as one
      or two merged boxes, not one box per hull. This is a
      traffic counter for the channel, not a berth census.
    * ENTERING/LEAVING are image directions relative to the
      line you draw; the code cannot know which side is
      "inside" your harbour. Check --swap-directions once
      against a boat you can see.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered harbour channel: boats
                enter and leave across the line, four boats
                stay moored at the quays -- fed through the
                SAME tracking/counting logic via a colour-blob
                boat source on the rendered pixels; it never
                reads ground truth. Internal logic check only,
                never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python harbour_boat_traffic_counter.py --source pick
    python harbour_boat_traffic_counter.py
    python harbour_boat_traffic_counter.py --source 0
    python harbour_boat_traffic_counter.py --source harbour.mp4 --loop --out demo.mp4
    python harbour_boat_traffic_counter.py --simulate --duration 30 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_H = VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "yolov8n.onnx")
BOAT_CLASS = 8                # COCO "boat"
DEFAULT_LINE = "640,240;640,700"
MOOR_AGE = 3.0                # s watched before MOORED is possible
MOOR_DISP = 25.0              # px max displacement for MOORED
MOOR_SPEED = 8.0              # px/s max speed for MOORED
MOVE_SPEED = 15.0             # px/s that earns MOVING
MOVE_DISP = 60.0              # px displacement that earns MOVING


def parse_line(text):
    (x1, y1), (x2, y2) = [tuple(int(v) for v in part.split(","))
                          for part in text.split(";")]
    return (float(x1), float(y1)), (float(x2), float(y2))


class YoloBoat:
    """YOLOv8n boat detection through OpenCV DNN."""

    def __init__(self, model=MODEL, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]          # 84 x 8400
        scores = out[4 + BOAT_CLASS]
        idx = np.where(scores > self.conf)[0]
        boxes, confs = [], []
        for j in idx:
            cx, cy = out[0, j] / 640 * WORK_W, out[1, j] / 640 * WORK_H
            w, h = out[2, j] / 640 * WORK_W, out[3, j] / 640 * WORK_H
            boxes.append([cx - w / 2, cy - h / 2, w, h])
            confs.append(float(scores[j]))
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, confs, self.conf, 0.45)
        return [tuple(boxes[k]) for k in np.array(keep).flatten()]


def blob_boats(frame):
    """Simulation boat source: saturated-orange hulls, judged
    from rendered pixels only (same box format as YOLO)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (8, 140, 120), (22, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        if cv2.contourArea(c) > 1500:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((float(x), float(y), float(w), float(h)))
    return boxes


class Track:
    _next = 1

    def __init__(self, box, t):
        self.id = Track._next
        Track._next += 1
        self.box = box
        self.centre = self._centre(box)
        self.first_centre = self.centre
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.state = "UNDECIDED"     # MOORED / MOVING once earned
        self.prev_side = None        # sign of line side last round

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    def update(self, box, t, dt):
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.centre, self.last, self.missed = box, c, t, 0

    @property
    def speed(self):
        return math.hypot(*self.vel)

    @property
    def displacement(self):
        return math.hypot(self.centre[0] - self.first_centre[0],
                          self.centre[1] - self.first_centre[1])


class TrafficCounter:
    def __init__(self, line, swap=False):
        self.p1, self.p2 = line
        self.swap = swap
        self.tracks = []
        self.events = []
        self.detections = 0
        self.rounds = 0
        self.peak_in_view = 0
        self.entering = 0
        self.leaving = 0
        self.moored_tracks = 0
        self.moving_tracks = 0
        self.total_tracks = 0
        self._last_t = None

    def side(self, centre):
        """Signed side of the counting line (+1 / -1 / 0), and
        whether the centre projects onto the segment itself."""
        (x1, y1), (x2, y2) = self.p1, self.p2
        dx, dy = x2 - x1, y2 - y1
        cross = dx * (centre[1] - y1) - dy * (centre[0] - x1)
        sign = 1 if cross > 0 else -1 if cross < 0 else 0
        # for a top-to-bottom line, cross>0 is the LEFT side;
        # normalise so +1 always means "right of travel in"
        proj = ((centre[0] - x1) * dx + (centre[1] - y1) * dy) \
            / (dx * dx + dy * dy)
        return sign, 0.0 <= proj <= 1.0

    def update(self, boxes, t):
        self.rounds += 1
        self.detections += len(boxes)
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        # global greedy matching on velocity-predicted centres:
        # closest pairs first, so a stale track cannot steal a
        # fast boat that another track predicts well
        pairs = []
        for tr in self.tracks:
            gap = min(t - tr.last, 1.0)
            px = tr.centre[0] + tr.vel[0] * gap
            py = tr.centre[1] + tr.vel[1] * gap
            for b in boxes:
                c = Track._centre(b)
                d = math.hypot(c[0] - px, c[1] - py)
                if d < 160.0:
                    pairs.append((d, tr, b))
        pairs.sort(key=lambda p: p[0])
        matched_tracks, matched_boxes = set(), set()
        for d, tr, b in pairs:
            if id(tr) in matched_tracks or id(b) in matched_boxes:
                continue
            matched_tracks.add(id(tr))
            matched_boxes.add(id(b))
            tr.update(b, t, dt)
        unmatched = [b for b in boxes if id(b) not in matched_boxes]
        for tr in self.tracks:
            if id(tr) not in matched_tracks:
                tr.missed += 1
        for b in unmatched:
            tr = Track(b, t)
            self.tracks.append(tr)
            self.total_tracks += 1
            self.events.append((t, f"track {tr.id} entered view"))
        self.tracks = [tr for tr in self.tracks if tr.missed <= 15]
        visible = [tr for tr in self.tracks if tr.missed == 0]
        self.peak_in_view = max(self.peak_in_view, len(visible))
        for tr in visible:
            # moored vs moving classification (latched once earned,
            # except MOVING can replace an earlier MOORED label if
            # the boat later gets under way)
            age = t - tr.first
            if tr.state != "MOVING" and (
                    tr.displacement > MOVE_DISP
                    or (age >= 0.5 and tr.displacement > 20.0
                        and tr.speed > MOVE_SPEED)):
                if tr.state == "MOORED":
                    self.moored_tracks -= 1
                tr.state = "MOVING"
                self.moving_tracks += 1
                self.events.append(
                    (t, f"track {tr.id} MOVING "
                        f"({tr.speed:.0f} px/s, displaced "
                        f"{tr.displacement:.0f} px)"))
            elif tr.state == "UNDECIDED" and age >= MOOR_AGE \
                    and tr.displacement < MOOR_DISP \
                    and tr.speed < MOOR_SPEED:
                tr.state = "MOORED"
                self.moored_tracks += 1
                self.events.append(
                    (t, f"track {tr.id} MOORED "
                        f"(watched {age:.0f} s, displaced "
                        f"{tr.displacement:.0f} px)"))
            # counting-line crossing
            sign, on_segment = self.side(tr.centre)
            if sign != 0 and on_segment:
                if tr.prev_side is not None and sign != tr.prev_side:
                    # default line runs top-to-bottom: sign -1 is
                    # the right side, so -1 -> +1 is right-to-left
                    left_to_right = (tr.prev_side == 1 and sign == -1)
                    entering = left_to_right != self.swap
                    if entering:
                        self.entering += 1
                        label = "ENTERING"
                    else:
                        self.leaving += 1
                        label = "LEAVING"
                    self.events.append(
                        (t, f"track {tr.id} crossed line {label} "
                            f"({tr.speed:.0f} px/s)"))
                tr.prev_side = sign
        return visible


def render_sim(t):
    """Rendered harbour channel; boats enter (left-to-right,
    upper lane), leave (right-to-left, lower lane) and four
    stay moored at the quays. Judged from pixels only."""
    img = np.full((WORK_H, WORK_W, 3), (150, 110, 40), np.uint8)
    # quays top and bottom, channel between
    cv2.rectangle(img, (0, 0), (WORK_W, 110), (95, 95, 100), -1)
    cv2.rectangle(img, (0, 610), (WORK_W, WORK_H), (95, 95, 100), -1)
    for x in range(0, WORK_W, 90):           # quay edge marks
        cv2.rectangle(img, (x, 104), (x + 40, 112), (230, 230, 230), -1)
        cv2.rectangle(img, (x, 608), (x + 40, 616), (230, 230, 230), -1)
    # gentle wave dashes in the channel
    for i in range(40):
        x = int((i * 173 + t * 18) % (WORK_W + 60)) - 30
        y = 140 + (i * 67) % 440
        cv2.line(img, (x, y), (x + 26, y), (180, 140, 70), 2)

    def boat(x, y, flip=False):
        # saturated-orange hull + cabin (the blob source finds this)
        s = -1 if flip else 1
        hull = np.array([[x - 65 * s, y + 18], [x + 45 * s, y + 18],
                         [x + 70 * s, y - 6], [x - 45 * s, y - 6]],
                        np.int32)
        cv2.fillPoly(img, [hull], (0, 140, 255))
        cv2.rectangle(img, (int(x - 28), int(y - 34)),
                      (int(x + 22), int(y - 6)), (0, 140, 255), -1)

    # four moored boats at the quays (static all run)
    for x, y in ((240, 150), (980, 150), (420, 578), (1080, 578)):
        boat(x, y)
    # entering boats, upper lane, left-to-right at 110 px/s
    for start in (1.0, 14.0):
        if t >= start:
            x = -80 + (t - start) * 110
            if x < WORK_W + 90:
                boat(x, 300)
    # leaving boats, lower lane, right-to-left at 110 px/s
    for start in (6.0, 20.0):
        if t >= start:
            x = WORK_W + 80 - (t - start) * 110
            if x > -90:
                boat(x, 470, flip=True)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    return img


def draw_canvas(frame, mon, visible, t, title):
    canvas = np.full((CANVAS_H, WORK_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    p1 = (int(mon.p1[0] * sx), int(mon.p1[1] * sy))
    p2 = (int(mon.p2[0] * sx), int(mon.p2[1] * sy))
    cv2.line(small, p1, p2, (0, 220, 255), 3)
    cv2.putText(small, "COUNTING LINE", (p1[0] + 8, p1[1] + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
    in_label = "LEAVING <-" if mon.swap else "ENTERING ->"
    out_label = "ENTERING ->" if mon.swap else "<- LEAVING"
    for text, pos, col in ((in_label, (p1[0] + 10, p1[1] + 48),
                            (60, 220, 60)),
                           (out_label, (p1[0] - 150, p1[1] + 48),
                            (0, 180, 255))):
        cv2.rectangle(small, (pos[0] - 4, pos[1] - 20),
                      (pos[0] + 146, pos[1] + 6), (20, 20, 20), -1)
        cv2.putText(small, text, pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    colours = {"MOORED": (200, 200, 200), "MOVING": (60, 220, 60),
               "UNDECIDED": (0, 180, 255)}
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        x, y, w, h = tr.box
        col = colours[tr.state]
        q1 = (int(x * sx), int(y * sy))
        q2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, q1, q2, col, 2)
        label = f"#{tr.id} {tr.state} {tr.speed:.0f}px/s"
        cv2.rectangle(small, (q1[0], max(0, q1[1] - 26)),
                      (q1[0] + 12 + len(label) * 11, max(26, q1[1])), (20, 20, 20), -1)
        cv2.putText(small, label, (q1[0] + 6, max(20, q1[1] - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        cx, cy = int(tr.centre[0] * sx), int(tr.centre[1] * sy)
        ax, ay = tr.vel[0] * sx, tr.vel[1] * sy
        norm = math.hypot(ax, ay)
        if norm > 90:
            ax, ay = ax / norm * 90, ay / norm * 90
        cv2.arrowedLine(small, (cx, cy),
                        (cx + int(ax), cy + int(ay)),
                        col, 2, tipLength=0.35)
    canvas[:VIDEO_H, :VIDEO_W] = small
    px = VIDEO_W + 14
    cv2.putText(canvas, "HARBOUR TRAFFIC", (px, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (px, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    moored_now = sum(1 for tr in visible if tr.state == "MOORED")
    moving_now = sum(1 for tr in visible if tr.state == "MOVING")
    rows = [(f"ENTERING        {mon.entering}", (60, 220, 60)),
            (f"LEAVING         {mon.leaving}", (0, 180, 255)),
            (f"BOATS IN VIEW   {len(visible)}", (255, 255, 255)),
            (f"MOORED NOW      {moored_now}", (200, 200, 200)),
            (f"MOVING NOW      {moving_now}", (60, 220, 60)),
            (f"MOORED TRACKS   {mon.moored_tracks}", (220, 220, 220)),
            (f"MOVING TRACKS   {mon.moving_tracks}", (220, 220, 220)),
            (f"TRACKS TOTAL    {mon.total_tracks}", (220, 220, 220)),
            (f"PEAK IN VIEW    {mon.peak_in_view}", (220, 220, 220))]
    y = 118
    for text, col in rows:
        cv2.putText(canvas, text, (px, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2)
        y += 40
    by = VIDEO_H + 34
    cv2.putText(canvas, title[:95], (16, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, "Crossing the yellow line counts ENTERING "
                        "(left-to-right) or LEAVING (right-to-left).",
                (16, by + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, f"MOORED = watched {MOOR_AGE:.0f} s, displaced "
                        f"<{MOOR_DISP:.0f} px | MOVING = >{MOVE_SPEED:.0f} "
                        f"px/s or displaced >{MOVE_DISP:.0f} px",
                (16, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--line", default=DEFAULT_LINE,
                    help="'x1,y1;x2,y2' counting line in 1280x720 frame")
    ap.add_argument("--swap-directions", action="store_true",
                    help="swap ENTERING/LEAVING if camera faces "
                         "the other way")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="boat detection confidence threshold")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    mon = TrafficCounter(parse_line(args.line), args.swap_directions)
    cap = None
    detector = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloBoat(conf=args.conf)
        title = ("Harbour boat traffic counter - "
                 f"{os.path.basename(str(src))}")

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    visible = []
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append(
                        (t, f"video loop {loops} (source restarted; "
                            f"tracks reset)"))
                    mon.tracks = []
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            boxes = blob_boats(frame) if args.simulate \
                else detector.detect(frame)
            visible = mon.update(boxes, t)
        canvas = draw_canvas(frame, mon, visible, t, title)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Harbour Boat Traffic Counter", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"boat detections: {mon.detections}",
             f"video loops: {loops}",
             f"tracks total: {mon.total_tracks}",
             f"peak boats in view: {mon.peak_in_view}",
             f"entering crossings: {mon.entering}",
             f"leaving crossings: {mon.leaving}",
             f"moored tracks: {mon.moored_tracks}",
             f"moving tracks: {mon.moving_tracks}"]
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
