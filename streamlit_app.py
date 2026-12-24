import streamlit as st

from src.predict import route
from src.topics import SUPPORTED_TOPICS

st.set_page_config(
    page_title="Student Doubt Router",
    page_icon="📘",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 860px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }
    .app-intro {
        color: #536174;
        font-size: 1.05rem;
        line-height: 1.6;
        margin-bottom: 1.5rem;
    }
    .topic-indicator {
        align-items: center;
        background: #ffffff;
        border: 1px solid #dce3ed;
        border-radius: 12px;
        color: #344256;
        display: flex;
        font-size: 0.94rem;
        font-weight: 600;
        gap: 0.6rem;
        min-height: 3.2rem;
        padding: 0.75rem;
    }
    .topic-indicator.active {
        background: #edf5ff;
        border-color: #3478c8;
        color: #174e8c;
    }
    .topic-dot {
        background: #a7b3c2;
        border-radius: 50%;
        height: 0.65rem;
        width: 0.65rem;
    }
    .topic-indicator.active .topic-dot {
        background: #3478c8;
    }
    @media (max-width: 640px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1.5rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Student Doubt Router")
st.markdown(
    """
    <p class="app-intro">
        Enter a study question to see which topic it most closely matches.
        This tool classifies questions; it does not generate answers.
    </p>
    """,
    unsafe_allow_html=True,
)

with st.form("question_classifier"):
    question = st.text_area(
        "Your question",
        placeholder="For example: How does binary search reduce the search space?",
        help="Enter one question. Avoid including personal or sensitive information.",
        max_chars=2000,
        height=140,
    )
    submitted = st.form_submit_button(
        "Classify Question",
        type="primary",
        use_container_width=True,
    )

predicted_topic = None
if submitted:
    if not question.strip():
        st.warning("Enter a question before classifying it.")
    else:
        try:
            predicted_topic = route(question)
        except FileNotFoundError:
            st.error(
                "The trained model is unavailable. Ensure "
                "`models/student_doubt_router.joblib` is included in the deployment."
            )
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
            st.error(
                "The question could not be classified. Check that the saved model "
                "and its Python dependencies are available, then try again."
            )
        else:
            st.success(f"Predicted topic: **{predicted_topic}**")

st.subheader("Supported topics")
topic_columns = st.columns(len(SUPPORTED_TOPICS))
for column, topic in zip(topic_columns, SUPPORTED_TOPICS):
    selected_class = " active" if topic == predicted_topic else ""
    with column:
        st.markdown(
            (
                f'<div class="topic-indicator{selected_class}">'
                f'<span class="topic-dot"></span>{topic}</div>'
            ),
            unsafe_allow_html=True,
        )

st.caption(
    "Predictions are produced by a TF-IDF and Logistic Regression classifier. "
    "Results may be incorrect, especially for ambiguous or unfamiliar wording."
)
