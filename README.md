# Video-to-Spritesheet Pipeline

Two-stage transparent sprite extraction using Robust Video Matting (RVM).

## Layout

- `input/`: source MP4 files (keep personal footage private; do not commit it)
- `intermediate/<video>/frames_rgba/`: Stage A RGBA frames
- `intermediate/<video>/bounds.json`: global bounds, foot baseline and original video timing
- `output_frames/<video>/<action>/`: spritesheet, per-frame PNGs and export metadata

## Setup

Initialise the RVM submodule and install the Python dependencies:

```bash
git submodule update --init --recursive
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows activation: `.venv\\Scripts\\activate`. Stage A is compute-intensive; a CUDA GPU is recommended. The RVM weights are downloaded on first run.

## Stage A — video matting

Put MP4 files in `input/`, then run the actual script filename in this repository:

```bash
python stage_a_segment.py
```

This writes temporally processed RGBA frames and records source FPS and frame count in `bounds.json`.

## Stage B — sprite export

```bash
python stage_b_postprocess.py --target-fps 12 --max-frames 0
```

Options: `--sprite-size 128`, `--frames-per-row 8`, `--padding-ratio 0.12`, `--pixel-scale 0.25`, `--palette-colors 32`, `--target-fps 12`, `--max-frames 0` (unlimited), and `--motion-threshold 0` (off). Sampling uses the original video's FPS rather than dividing the number of retained frames by a guessed rate. Metadata maps every exported frame to its source-frame index and timestamp.

## Export separate action sequences

Create a local `sequences.json` file:

```json
{
  "sequences": [
    {"name": "seated_idle", "start": 0, "end": 130},
    {"name": "standing_turn", "start": 330, "end": 430}
  ]
}
```

Ranges are inclusive, zero-based source-frame indices. Convert seconds to frame indices using `frame = seconds * source_fps`. Then run:

```bash
python stage_b_postprocess.py --sequences sequences.json --target-fps 12 --max-frames 0
```

Each action is exported to its own folder. Split at camera cuts, major pose changes, and outfit changes; do not blend distinct clothing states into one animation.

## Alignment and quality

The exporter uses one consistent crop and feet baseline across the source clip. If the crop extends beyond the video image, transparent padding is used instead of stretching a smaller edge crop. Pixel-art quantisation is only a stylisation pass: inspect the alpha edges and repair any matting errors before production use.

The RVM submodule is separately licensed. Preserve its attribution and comply with its license when redistributing this tool.
