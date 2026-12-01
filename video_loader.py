# video_loader.py
import re
import tomllib
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

CONFIG_PATH = Path(__file__).parent / "videos.toml"


@st.cache_data(ttl=300)
def load_video_config() -> dict:
    """Loads videos.toml safely. Falls back to disabled if missing."""
    if not CONFIG_PATH.exists():
        return {"show_videos": False, "urls": {}}
    with open(CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def should_show_video_tab(assignment_id: str) -> bool:
    """Returns True only if global show_videos is True AND a valid URL exists."""
    cfg = load_video_config()
    if not cfg.get("show_videos", False):
        return False
    url = cfg.get("urls", {}).get(assignment_id, "").strip()
    return bool(url)


def extract_gdrive_preview_url(url: str) -> str | None:
    """Converts any Google Drive share link into an embeddable /preview URL."""
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"id=([a-zA-Z0-9_-]+)",
        r"/d/([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            file_id = match.group(1)
            return f"https://drive.google.com/file/d/{file_id}/preview"
    return None


def render_gdrive_player(
    assignment_id: str, title: str = "Assignment Walkthrough"
) -> None:
    """Renders a responsive, zero-redirect embedded Google Drive video player."""
    cfg = load_video_config()
    raw_url = cfg.get("urls", {}).get(assignment_id, "").strip()

    if not raw_url:
        st.info("No demonstration video is configured for this module yet.")
        return

    preview_url = extract_gdrive_preview_url(raw_url)

    st.markdown(
        f'<div class="cv-section-title">🎬 {title}</div>', unsafe_allow_html=True
    )
    st.markdown(
        """
        <div class="cv-note">
            Streaming directly from Google Drive. Use the player controls below to toggle 
            fullscreen, playback speed, or resolution without leaving the application.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if preview_url:
        # Responsive 16:9 container centered at ~850px max-width for clean UX
        player_html = f"""
        <div style="max-width: 860px; margin: 0 auto; border-radius: 14px; overflow: hidden; 
                    box-shadow: 0 8px 24px rgba(0,0,0,0.18); background: #000;">
            <div style="position: relative; padding-bottom: 56.25%; height: 0;">
                <iframe 
                    src="{preview_url}" 
                    style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: 0;" 
                    allow="autoplay; fullscreen" 
                    allowfullscreen>
                </iframe>
            </div>
        </div>
        """
        components.html(player_html, height=510)
        st.caption(f"Source: Public Google Drive Stream · Module `{assignment_id}`")
    else:
        st.video(raw_url)
