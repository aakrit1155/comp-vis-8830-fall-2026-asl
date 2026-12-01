import streamlit as st

from video_loader import should_show_video_tab

from .demo_video import render_demo_video
from .optical_flow import render_optical_flow
from .structure_from_motion import render_structure_from_motion
from .styles import inject_styles
from .submission_document import render_submission_document
from .theory import render_theory


def render() -> None:
    inject_styles()
    show_video = should_show_video_tab("assignment_06")

    st.button(
        "← Back to Assignment Hub",
        on_click=lambda: st.session_state.update({"active_assignment": "hub"}),
    )

    st.markdown(
        """
        <div class="cv-hero">
            <h1>📷 Assignment-06 — Module 05/06 —Optical Flow &amp; Structure from Motion</h1>
            <p>
                Motion analysis using dense and sparse optical flow,
                followed by planar multi-view reconstruction and
                camera-pose estimation from four viewpoints.
            </p>
            <span class="pill">🎓 Computer Vision</span>
            <span class="pill">👤 Aakrit Sharma Lamsal · 002865270</span>
            <span class="pill">🧪 2 Experiments and Theory</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tbs = [
        "⏭️➡️ Question 1: Optical Flow",
        "🏔️ Question 2: Structure from Motion",
        "📐 Mathematical Theory",
        "📄 Submission Document",
    ]
    if show_video:
        tbs.append("▶️ Demo Video")
    tabs = st.tabs(tbs)

    with tabs[0]:
        render_optical_flow()

    with tabs[1]:
        render_structure_from_motion()

    with tabs[2]:
        render_theory()

    with tabs[3]:
        render_submission_document()

    if show_video:
        with tabs[4]:
            render_demo_video()
