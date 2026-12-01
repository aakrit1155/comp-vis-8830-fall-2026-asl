import streamlit as st

from assignment_02.styles import inject_styles
from video_loader import should_show_video_tab

from .demo_video import render_demo_video
from .submission_document import render_submission_document


def render():
    inject_styles()
    show_video = should_show_video_tab("assignment_08")
    st.button(
        "← Back to Assignment Hub",
        on_click=lambda: st.session_state.update({"active_assignment": "hub"}),
    )
    st.markdown(
        """
        <div class="cv-hero">
            <h1>🎓 Final Project</h1>
            <p>
                Explaining some important concepts and algorithms used in Computer Vision.
                Handwritten formulation and explanation of key techniques.
            </p>
            <span class="pill">🎓 Computer Vision</span>
            <span class="pill">👤 Aakrit Sharma Lamsal · 002865270</span>
            <span class="pill">🧪 5 Tasks</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tbs = [
        "📄 Submission Document",
    ]
    if show_video:
        tbs.append("▶️ Demo Video")
    tabs = st.tabs(tbs)

    # ---------------- TAB 1: Blurring ----------------
    with tabs[0]:
        render_submission_document()

        # ---------------- TAB 2: DEMO VIDEO ----------------
        if show_video:
            with tabs[1]:
                render_demo_video()
