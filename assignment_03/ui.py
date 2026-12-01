import streamlit as st

from assignment_02.styles import inject_styles
from video_loader import should_show_video_tab

from .blurring import render_blurring
from .demo_video import render_demo_video
from .submission_document import render_submission_document
from .theory import render_theory


def render():
    inject_styles()
    show_video = should_show_video_tab("assignment_03")
    st.button(
        "← Back to Assignment Hub",
        on_click=lambda: st.session_state.update({"active_assignment": "hub"}),
    )
    st.markdown(
        """
        <div class="cv-hero">
            <h1>📷 Module 02 — Filtering &amp; Blurring Projection</h1>
            <p>
                Applying Image Processing on digital images for blurring and filtering.
                Showcasing that using spatial filters is same as using the fourier domain equivalent filters.
            </p>
            <span class="pill">🎓 Computer Vision</span>
            <span class="pill">👤 Aakrit Sharma Lamsal · 002865270</span>
            <span class="pill">🧪 2 Tasks</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tbs = [
        "🔧 Question 1: Blurring",
        "📖 Question 2: Theory",
        "📄 Submission Document",
    ]
    if show_video:
        tbs.append("▶️ Demo Video")
    tabs = st.tabs(tbs)

    # ---------------- TAB 1: Blurring ----------------
    with tabs[0]:
        render_blurring()

    # ---------------- TAB 2: Theory ----------------
    with tabs[1]:
        render_theory()

    # ---------------- TAB 3: Submission Document ----------------
    with tabs[2]:
        render_submission_document()

    # ---------------- TAB 4: DEMO VIDEO ----------------
    if show_video:
        with tabs[3]:
            render_demo_video()
