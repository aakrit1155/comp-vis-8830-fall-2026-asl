import streamlit as st

from assignment_02.styles import inject_styles

from .submission_document import render_submission_document


def render():
    inject_styles()
    st.button(
        "← Back to Assignment Hub",
        on_click=lambda: st.session_state.update({"active_assignment": "hub"}),
    )
    st.markdown(
        """
        <div class="cv-hero">
            <h1>📷 Module 01 — Introduction to Computer Vision and Linear Algebra</h1>
            <p>
                Learning the fundamentals of computer vision and linear algebra using math problems.
            </p>
            <span class="pill">🎓 Computer Vision</span>
            <span class="pill">👤 Aakrit Sharma Lamsal · 002865270</span>
            <span class="pill">🧪 10 Tasks</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "📄 Submission Document",
        ]
    )

    # ---------------- TAB 1: Submission Document ----------------
    with tabs[0]:
        render_submission_document()
