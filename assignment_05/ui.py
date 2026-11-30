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
            <h1>📷 Module 05- Video LLMs</h1>
            <p>
                Learning the modern techniques in video analysis and large language models.
                Leveraging the power of deep learning and transformers to understand and annotate video content.
            </p>
            <span class="pill">🎓 Computer Vision</span>
            <span class="pill">👤 Aakrit Sharma Lamsal · 002865270</span>
            <span class="pill">🧪 1 Tasks</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "📄 Submission Document",
        ]
    )

    # ---------------- TAB 1: Blurring ----------------
    with tabs[0]:
        render_submission_document()
