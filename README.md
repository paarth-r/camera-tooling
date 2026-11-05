# camera-tooling

Standalone camera calibration utilities. No project-specific setup — works
with any camera OpenCV can open.

## Install

```bash
pip install -r requirements.txt
```

## Intrinsic calibration (ChArUco)

`charuco_intrinsics.py` estimates a single camera's lens model (`camera_matrix`,
`distortion_coefficients`) from a ChArUco board.

ChArUco (vs. a plain chessboard) tolerates a partially occluded or bent board —
only a subset of markers needs to be visible in any given frame — which makes
capture much easier.

```bash
python charuco_intrinsics.py --device 0
```

Show the board to the camera at varied angles, distances, and screen regions
(magenta dots mark corners you've already covered). Frames are auto-captured
every ~1.5s once enough ChArUco corners are visible.

Keys during capture:

| Key | Action |
|-----|--------|
| `SPACE` | Force-save the current frame |
| `C` | Compute calibration (needs `--min-frames`, default 15) |
| `Q` / `ESC` | Quit without calibrating |

Results (`camera_matrix`, `distortion_coefficients`, `rmse`) are written to
`--output` (default `intrinsics.json`). Aim for RMS < 1.0 px.

### Useful flags

- `--device` — cv2 device index (e.g. `0`), or a path/URL to a video file/stream.
- `--width` / `--height` / `--fps` — requested capture settings (native if omitted).
- `--output` — output JSON path (default `intrinsics.json`).
- `--frames-dir` — where captured frames are saved (default `calibration_frames/`).
- `--continue` — reuse frames already saved in `--frames-dir` instead of starting over.
- `--min-frames` — minimum frames required before calibrating (default 15).

### Board specification

Defaults to the calib.io **"9x12" ChArUco board**:

- squares-x = **12**, squares-y = **9** *(OpenCV wants (columns, rows);
  swapping them detects markers but yields 0 ChArUco corners)*
- square size **60 mm**, marker size **45 mm**
- dictionary **`DICT_5X5_100`** *(the 54 markers need `_100`, not `_50`)*

Override with `--squares-x/--squares-y/--square-size/--marker-size/--dict` if
your physical board differs. **Wrong board values silently corrupt the
result.**

### Output format

```json
{
  "source": "0",
  "image_width": 1280,
  "image_height": 800,
  "camera_matrix": [fx, 0, cx, 0, fy, cy, 0, 0, 1],
  "distortion_coefficients": [...],
  "rmse": 0.31,
  "board": {
    "squares_x": 12,
    "squares_y": 9,
    "square_size_m": 0.06,
    "marker_size_m": 0.045,
    "dict": "DICT_5X5_100"
  }
}
```
