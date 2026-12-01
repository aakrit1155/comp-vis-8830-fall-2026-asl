# assignment_07/demo_video.py
from video_loader import render_gdrive_player


def render_demo_video() -> None:
    render_gdrive_player(
        assignment_id="assignment_02",
        title="Assignment 02 — Camera calibration, real-world dimension estimation",
    )
