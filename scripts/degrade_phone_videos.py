"""Write low-quality and darkened copies of the 24 phone executions.

Only the execution videos are degraded. Reference / COIN clips are untouched.

    .venv/bin/python scripts/degrade_phone_videos.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clean_toilet import SPEC as TOILET  # noqa: E402
from make_strawberry_smoothie import SPEC as SMOOTHIE  # noqa: E402
from perform_cpr import SPEC as CPR  # noqa: E402
from replace_battery import SPEC as BATTERY  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SHIFT_ROOT = REPO / "data" / "prepared" / "shift_videos"

PHONE_FILES = {
    "toilet": (
        TOILET,
        (
            "toilet-correct1.mp4",
            "toilet-correct2.mp4",
            "toilet-correct3.mp4",
            "toilet-incorrect1.mp4",
            "toilet-incorrect2.mp4",
            "toilet-incorrect3.mp4",
        ),
    ),
    "cpr": (
        CPR,
        (
            "cpr-correct1.mp4",
            "cpr-correct2.mp4",
            "cpr-correct3.mp4",
            "cpr-incorrect1.mp4",
            "cpr-incorrect2.mp4",
            "cpr-incorrect3.mp4",
        ),
    ),
    "battery": (
        BATTERY,
        (
            "remote-correct1.mp4",
            "remote-correct2.mp4",
            "remote-correct3.mp4",
            "remote-incorrect1.mp4",
            "remote-incorrect2.mp4",
            "remote-incorrect3.mp4",
        ),
    ),
    "smoothie": (
        SMOOTHIE,
        (
            "vid 1 correct.mp4",
            "vid 2 correct.mp4",
            "vid 5 correct.mp4",
            "vid 3 wrong.mp4",
            "vid 6 wrong.mp4",
            "vid_4_wrong.mp4",
        ),
    ),
}

FILTERS = {
    "lowqual": (
        "scale='if(gte(iw,ih),240,-2)':'if(gte(iw,ih),-2,240)',"
        "gblur=sigma=1.5"
    ),
    "dark": "eq=brightness=-0.25:gamma=0.7",
}


def dest_path(condition: str, spec, filename: str) -> Path:
    return SHIFT_ROOT / condition / spec.task / spec.recording_dirname / filename


def transcode(src: Path, dest: Path, vf: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"exists {dest.relative_to(REPO)}", flush=True)
        return
    tmp = dest.with_suffix(".tmp.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        vf,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "28",
        "-preset",
        "ultrafast",
        str(tmp),
    ]
    subprocess.run(command, check=True)
    tmp.replace(dest)
    print(f"wrote {dest.relative_to(REPO)}", flush=True)


def main() -> int:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"ffmpeg {ffmpeg}", flush=True)
    count = 0
    for spec, files in PHONE_FILES.values():
        for filename in files:
            src = spec.recording_dir() / filename
            if not src.exists():
                raise SystemExit(f"missing recording {src}")
            for condition, vf in FILTERS.items():
                transcode(src, dest_path(condition, spec, filename), vf)
                count += 1
    print(f"done {count} copies under {SHIFT_ROOT.relative_to(REPO)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
