import streamlit as st

from video_loader import should_show_video_tab

from .calibration import calibration_render
from .demo_video import render_demo_video
from .Implementation_Logic import render_theory
from .projection import projection_render, render_validation_stats
from .styles import inject_styles
from .submission_document import render_submission_document


def render():
    inject_styles()
    show_video = should_show_video_tab("assignment_02")
    st.button(
        "← Back to Assignment Hub",
        on_click=lambda: st.session_state.update({"active_assignment": "hub"}),
    )
    st.markdown(
        """
        <div class="cv-hero">
            <h1>📷 Module 02 — Calibration &amp; Perspective Projection</h1>
            <p>
                Camera calibration, real-world dimension estimation from a single
                view, and empirical validation beyond 2 meters. Work through the
                tabs to explore each task end-to-end.
            </p>
            <span class="pill">🎓 Computer Vision</span>
            <span class="pill">👤 Aakrit Sharma Lamsal · 002865270</span>
            <span class="pill">🧪 4 Tasks</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="cv-note">
            <b>Tip:</b> Complete <b>Question 1</b> first — the intrinsic matrix
            <code>K</code> computed there should be used for the
            projection tasks.
        </div>
        """,
        unsafe_allow_html=True,
    )
    tbs = [
        "🔧 Question 1: Calibration",
        "📐 Question 2: 2D Object Dimensions",
        "📊 Question 3: Validation (>2m)",
        "📖 Question 4: Two-View Derivation",
        "📄 Submission Document",
    ]
    if show_video:
        tbs.append("▶️ Demo Video")
    tabs = st.tabs(tbs)

    # ---------------- TAB 1: CALIBRATION ----------------
    with tabs[0]:
        calibration_render()

    # ---------------- TAB 2: PERSPECTIVE PROJECTION ----------------
    with tabs[1]:
        projection_render()

    # ---------------- TAB 3: VALIDATION STATS ----------------
    with tabs[2]:

        render_validation_stats()

    # ---------------- TAB 4: THEORY ----------------
    with tabs[3]:
        render_theory()

    # ---------------- TAB 5: SUBMISSION DOCUMENT ----------------
    with tabs[4]:
        render_submission_document()

    # ---------------- TAB 6: DEMO VIDEO ----------------
    if show_video:
        with tabs[5]:
            render_demo_video()
