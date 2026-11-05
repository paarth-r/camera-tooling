#!/usr/bin/env python3
"""
charuco_intrinsics.py
Single-camera intrinsic calibration using a ChArUco board.

ChArUco (vs a plain chessboard) tolerates a partially-occluded or bent board —
only a subset of markers needs to be visible in any given frame — which makes
capture much easier than a full-chessboard calibration.

Works with any camera cv2 can open (webcam, USB camera, etc.) — just point it
at a device index or a video file. No project-specific setup required.

Usage:
    python charuco_intrinsics.py --device 0
    python charuco_intrinsics.py --device 0 --width 1280 --height 800 --fps 60
    python charuco_intrinsics.py --device 0 --output my_camera.json
    python charuco_intrinsics.py --device 0 --continue   # reuse previously saved frames

Keys during capture:
    SPACE  — force-save the current frame
    C      — compute calibration now (needs >= --min-frames)
    Q/ESC  — quit without calibrating

Board defaults to the calib.io "9x12" ChArUco board (60 mm square, 45 mm
marker, DICT_5X5_100). Override with --squares-x/--squares-y/--square-size/
--marker-size/--dict if your physical board differs — wrong board values
silently corrupt the result. Note OpenCV wants (columns, rows): a "9x12" board
is squares-x=12, squares-y=9; swapping them detects markers but yields 0
ChArUco corners.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

MIN_CORNERS_PER_VIEW = 12    # ChArUco corners per frame; below this the per-view
                             # homography in calibrateCamera goes degenerate
AUTO_CAPTURE_INTERVAL = 1.5  # seconds between auto-captures


def _build_board(squares_x, squares_y, sq, mk, dict_name):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    board = cv2.aruco.CharucoBoard((squares_x, squares_y), sq, mk, dictionary)
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def _detect(gray, detector):
    """Return (charuco_corners, charuco_ids) or (None, None)."""
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    if ch_ids is None or len(ch_ids) < MIN_CORNERS_PER_VIEW:
        return None, None
    return ch_corners, ch_ids


def _save_frame(frames_dir, idx, img):
    path = os.path.join(frames_dir, f"frame_{idx:04d}.png")
    cv2.imwrite(path, img)
    return path


def _load_existing(frames_dir, board, detector):
    """Re-detect ChArUco in previously saved frames → (objpoints, imgpoints, size)."""
    objp, imgp, size = [], [], None
    if not os.path.isdir(frames_dir):
        return objp, imgp, size
    for name in sorted(os.listdir(frames_dir)):
        if not name.endswith(".png"):
            continue
        img = cv2.imread(os.path.join(frames_dir, name))
        if img is None:
            continue
        size = (img.shape[1], img.shape[0])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c, i = _detect(gray, detector)
        if c is None:
            continue
        op, ip = board.matchImagePoints(c, i)
        if op is not None and len(op) >= MIN_CORNERS_PER_VIEW:
            objp.append(op)
            imgp.append(ip)
    return objp, imgp, size


def _calibrate(objpoints, imgpoints, size):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-8)
    # Richest views first; if a sparse/near-collinear view makes the initial
    # per-view homography degenerate (initIntrinsicParams2D assertion), drop the
    # poorest view and retry rather than losing the whole session.
    pairs = sorted(zip(objpoints, imgpoints), key=lambda p: len(p[0]), reverse=True)
    n = len(pairs)
    while n >= 6:
        o = [p[0] for p in pairs[:n]]
        i = [p[1] for p in pairs[:n]]
        try:
            rms, K, D, _, _ = cv2.calibrateCamera(o, i, size, None, None, criteria=criteria)
            if n < len(pairs):
                log.info("dropped %d degenerate view(s); calibrated on %d.", len(pairs) - n, n)
            return rms, K, D
        except cv2.error:
            n -= 1
    raise RuntimeError("Calibration failed: too few non-degenerate views.")


def _write_output(output_path, source, size, K, D, rms, board_args):
    data = {
        "source": source,
        "image_width": size[0],
        "image_height": size[1],
        "camera_matrix": K.flatten().tolist(),
        "distortion_coefficients": D.flatten().tolist(),
        "rmse": float(rms),
        "board": board_args,
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    log.info("Wrote intrinsics to %s (rms=%.4f px)", output_path, rms)


def main():
    p = argparse.ArgumentParser(description="Single-camera ChArUco intrinsic calibration")
    p.add_argument("--device", default=0, help="cv2 device index (int) or video source (path/URL)")
    p.add_argument("--width", type=int, help="Requested capture width (native if omitted)")
    p.add_argument("--height", type=int, help="Requested capture height (native if omitted)")
    p.add_argument("--fps", type=int, help="Requested capture fps (native if omitted)")
    p.add_argument("--output", default="intrinsics.json", help="Where to write the resulting intrinsics JSON")
    p.add_argument("--frames-dir", default="calibration_frames", help="Directory to save/reuse captured frames")
    # OpenCV CharucoBoard wants (columns, rows). A calib.io "9x12" board is
    # 12 columns x 9 rows here — swapping these yields 0 detected corners.
    p.add_argument("--squares-x", type=int, default=12)
    p.add_argument("--squares-y", type=int, default=9)
    p.add_argument("--square-size", type=float, default=0.060, help="metres")
    p.add_argument("--marker-size", type=float, default=0.045, help="metres")
    p.add_argument("--dict", default="DICT_5X5_100", help="ArUco dictionary name")
    p.add_argument("--min-frames", type=int, default=15)
    p.add_argument("--continue", dest="cont", action="store_true", help="Reuse frames already saved in --frames-dir")
    args = p.parse_args()

    # --device may be a plain int (webcam index) or a path/URL (video file/stream).
    try:
        device = int(args.device)
    except ValueError:
        device = args.device

    os.makedirs(args.frames_dir, exist_ok=True)

    board_args = {
        "squares_x": args.squares_x,
        "squares_y": args.squares_y,
        "square_size_m": args.square_size,
        "marker_size_m": args.marker_size,
        "dict": args.dict,
    }
    board, detector = _build_board(args.squares_x, args.squares_y, args.square_size, args.marker_size, args.dict)

    objpoints, imgpoints, size = [], [], None
    if args.cont:
        objpoints, imgpoints, size = _load_existing(args.frames_dir, board, detector)
        log.info("Loaded %d usable frames from %s", len(objpoints), args.frames_dir)

    cap = cv2.VideoCapture(device)
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps:
        cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        log.error("Failed to open device %r.", device)
        sys.exit(1)
    for _ in range(5):
        cap.read()

    win = f"ChArUco intrinsics — {device}  (SPACE save · C calibrate · Q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    saved = len(objpoints)
    frame_idx = saved
    last_auto = 0.0
    # Running coverage map: every corner point from every captured frame, so you
    # can see which regions of the image you've already covered. Seeded from any
    # frames loaded via --continue.
    coverage: list[tuple[int, int]] = []
    for ip in imgpoints:
        coverage.extend((int(x), int(y)) for x, y in ip.reshape(-1, 2))
    log.info("Calibrating device %r. Show the board at varied angles/distances/corners.", device)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ch_corners, ch_ids, mk_corners, mk_ids = detector.detectBoard(gray)
        n = 0 if ch_ids is None else len(ch_ids)
        enough = n >= MIN_CORNERS_PER_VIEW

        now = time.time()
        key = cv2.waitKey(1) & 0xFF
        force = key == ord(" ")
        auto = enough and (now - last_auto) > AUTO_CAPTURE_INTERVAL

        # --- Capture from the CLEAN detection, before any drawing, so no overlay
        #     can sit on a corner used for calibration (and the saved frame is
        #     clean for --continue re-detection). ---
        if enough and (auto or force):
            op, ip = board.matchImagePoints(ch_corners, ch_ids)
            if op is not None and len(op) >= MIN_CORNERS_PER_VIEW:
                objpoints.append(op)
                imgpoints.append(ip)
                size = (frame.shape[1], frame.shape[0])
                _save_frame(args.frames_dir, frame_idx, frame)
                coverage.extend((int(x), int(y)) for x, y in ch_corners.reshape(-1, 2))
                frame_idx += 1
                saved += 1
                last_auto = now
                log.info("captured frame %d (%d corners)", saved, len(op))

        # --- Annotations (display only, drawn AFTER capture) ---
        view = frame.copy()
        for cx, cy in coverage:
            cv2.circle(view, (cx, cy), 2, (255, 0, 255), -1)  # magenta = already covered
        if mk_ids is not None and len(mk_ids) > 0:
            cv2.aruco.drawDetectedMarkers(view, mk_corners, mk_ids)
        if n > 0:
            cv2.aruco.drawDetectedCornersCharuco(view, ch_corners, ch_ids, (0, 0, 255))
        color = (0, 255, 120) if enough else (0, 165, 255)
        cv2.putText(view, f"corners: {n}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        cv2.putText(view, f"frames: {saved}/{args.min_frames}", (12, view.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.imshow(win, view)

        if key in (ord("q"), 27):
            log.info("Quit without calibrating.")
            break
        if key == ord("c"):
            if saved < args.min_frames:
                log.warning("Only %d/%d frames — keep capturing.", saved, args.min_frames)
                continue
            log.info("Running calibrateCamera on %d frames...", saved)
            rms, K, D = _calibrate(objpoints, imgpoints, size)
            log.info("RMS reprojection error: %.4f px", rms)
            if rms > 1.0:
                log.warning("RMS > 1.0 px is high — consider recapturing with better coverage.")
            _write_output(args.output, str(device), size, K, D, rms, board_args)
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
