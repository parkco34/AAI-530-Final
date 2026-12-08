
import time
import pandas as pd
import streamlit as st
import altair as alt

from config import MODEL_NAME
from question_generator import generate_interview_question
from answer_improver import improve_interview_answer
from parker_module7 import (
    CRITERIA,
    DISCLAIMER,
    FLAG_NOTES,
    PRIVACY_NOTICE,
    SCORE_NAMES,
    evaluate_answer,
    format_feedback
)


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Mock Interview Coach",
    page_icon="🎯",
    layout="wide"
)


# --------------------------------------------------
# 2. Initialize Session State
# --------------------------------------------------

default_states = {
    "question": None,
    "interview_profile": None,
    "interview_session": None,
    "feedback": None,
    "improvement": None,
    "revised_feedback": None,
    "question_latency": None,
    "feedback_latency": None,
    "improvement_latency": None,
    "revised_feedback_latency": None,
    "user_answer": ""
}

for key, value in default_states.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Reset interview
def reset_interview():
    for key, value in default_states.items():
        st.session_state[key] = value


# Grade one answer with the tested evaluator
def evaluate_interview_answer(interview_session):
    """
    Grade an interview answer with the evaluator in
    parker_module7.py: five criteria scored 1 to 3,
    plus a flag for injection, non-answers, and
    sensitive content.
    """

    # The evaluator has one question type per interview
    # type: "technical", "behavioral" or "situational".
    # Situational answers are plans, so the evaluator adds
    # its situational instructions to the same rubric.
    question_type = interview_session["interview_type"].lower()

    role = (
        f"{interview_session['experience_level']} "
        f"{interview_session['job_role']}"
    )

    feedback = evaluate_answer(
        interview_session["question"],
        interview_session["user_answer"],
        role,
        question_type
    )

    if feedback["status"] == "graded":
        feedback["percentage"] = round(
            feedback["total"] / (3 * len(CRITERIA)) * 100, 2
        )

    return feedback


# --------------------------------------------------
# 3. Application Header
# --------------------------------------------------

st.title("🎯 AI Mock Interview Coach")

st.subheader(
    "Practice. Receive Feedback. Improve."
)

st.write(
    "Prepare for your next job interview with "
    "personalized AI-generated questions, structured "
    "feedback, and answer improvement suggestions."
)

st.caption(
    "Designed for students and early-career job seekers."
)

st.divider()


# --------------------------------------------------
# 4. Sidebar - Interview Configuration
# --------------------------------------------------

with st.sidebar:

    st.header("Interview Configuration")

    job_role = st.text_input(
        "Target Job Role",
        placeholder="e.g., Software Engineer"
    )

    experience_level = st.selectbox(
        "Experience Level",
        [
            "Entry Level",
            "Intermediate",
            "Advanced"
        ]
    )

    interview_type = st.selectbox(
        "Interview Type",
        [
            "Technical",
            "Behavioral",
            "Situational"
        ]
    )

    generate_button = st.button(
        "Generate Question",
        type="primary",
        use_container_width=True
    )

    st.button(
        "Start New Interview",
        on_click=reset_interview,
        use_container_width=True
    )

    st.divider()

    st.header("Model Information")

    st.write("Provider: Google Gemini")
    st.write(f"Model: {MODEL_NAME}")

    st.divider()

    st.header("Responsible AI")

    st.caption(
        "This application is intended for educational "
        "interview practice only. AI-generated feedback "
        "may contain inaccuracies and should not be used "
        "for actual hiring decisions."
    )

    st.caption(
        "Your interview inputs are sent to the Gemini API. "
        "Do not submit sensitive personal information."
    )


# --------------------------------------------------
# 5. Generate Interview Question
# --------------------------------------------------

if generate_button:

    if not job_role.strip():

        st.warning("Please enter your target job role.")

    else:

        reset_interview()

        try:

            with st.spinner(
                "Generating your interview question..."
            ):

                start_time = time.perf_counter()

                question = generate_interview_question(
                    job_role,
                    experience_level,
                    interview_type
                )

                st.session_state.question_latency = (
                    time.perf_counter() - start_time
                )

                st.session_state.question = question

                st.session_state.interview_profile = {
                    "job_role": job_role.strip(),
                    "experience_level": experience_level,
                    "interview_type": interview_type
                }

            st.success(
                "Interview question generated successfully!"
            )

        except Exception:
            st.error(
                "Unable to generate a question. "
                "Please check your configuration or try again."
            )


# --------------------------------------------------
# 6. Display Interview Question
# --------------------------------------------------

if st.session_state.question:

    profile = st.session_state.interview_profile

    st.header("1. Your Interview Question")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Job Role",
        profile["job_role"]
    )

    col2.metric(
        "Experience",
        profile["experience_level"]
    )

    col3.metric(
        "Interview Type",
        profile["interview_type"]
    )

    st.info(st.session_state.question)

    st.caption(
        f"Generation latency: "
        f"{st.session_state.question_latency:.2f} seconds"
    )

    st.divider()


    # --------------------------------------------------
    # 7. Collect User Answer
    # --------------------------------------------------

    st.header("2. Submit Your Answer")

    st.caption(PRIVACY_NOTICE)

    user_answer = st.text_area(
        "Your interview answer",
        placeholder="Type your answer here...",
        height=200,
        key="user_answer"
    )

    evaluate_button = st.button(
        "Evaluate My Answer",
        type="primary"
    )

    # Clear outdated feedback if the answer changes
    if (
        st.session_state.interview_session
        and user_answer.strip()
        != st.session_state.interview_session["user_answer"]
    ):
        st.session_state.interview_session = None
        st.session_state.feedback = None
        st.session_state.improvement = None
        st.session_state.revised_feedback = None
        st.session_state.feedback_latency = None
        st.session_state.improvement_latency = None
        st.session_state.revised_feedback_latency = None


    # --------------------------------------------------
    # 8. Evaluate Original Answer
    # --------------------------------------------------

    if evaluate_button:

        if not user_answer.strip():

            st.warning(
                "Please provide an answer before evaluation."
            )

        else:

            st.session_state.feedback = None
            st.session_state.improvement = None
            st.session_state.revised_feedback = None

            interview_session = {
                **profile,
                "question": st.session_state.question,
                "user_answer": user_answer.strip()
            }

            try:

                with st.spinner(
                    "Evaluating your interview answer..."
                ):

                    start_time = time.perf_counter()

                    feedback = evaluate_interview_answer(
                        interview_session
                    )

                    st.session_state.feedback_latency = (
                        time.perf_counter() - start_time
                    )

                # Too short, too long, the model is busy, or
                # not an attempt to answer: a message, no scores
                if (
                    feedback["status"] == "not_graded"
                    or feedback["flag"] == "not_an_answer"
                ):
                    st.warning(format_feedback(feedback))

                else:
                    st.session_state.interview_session = (
                        interview_session
                    )

                    st.session_state.feedback = feedback

                    st.success("Evaluation completed!")

            except Exception:
                st.error(
                    "Unable to evaluate your answer. "
                    "Please try again."
                )


# --------------------------------------------------
# 9. Display Structured Feedback
# --------------------------------------------------

if st.session_state.feedback:

    feedback = st.session_state.feedback

    st.divider()

    st.header("3. Interview Feedback")

    flag = feedback["flag"]

    if flag in FLAG_NOTES:
        st.warning(FLAG_NOTES[flag])

    columns = st.columns(len(CRITERIA) + 1)

    for column, criterion in zip(columns, CRITERIA):
        column.metric(
            criterion.capitalize(),
            f"{feedback[criterion]['score']}/3"
        )

    columns[-1].metric(
        "Overall Score",
        f"{feedback['percentage']:.2f}%"
    )

    st.progress(feedback["percentage"] / 100)

    st.caption(
        f"Total score: {feedback['total']}/{3 * len(CRITERIA)} | "
        f"Evaluation latency: "
        f"{st.session_state.feedback_latency:.2f} seconds"
    )

    st.subheader("Score Details")

    for criterion in CRITERIA:
        item = feedback[criterion]

        st.write(
            f"**{criterion.capitalize()}: {item['score']}/3 "
            f"({SCORE_NAMES[item['score']]})** {item['comment']}"
        )

        # Quotes are not shown back for a sensitive answer
        if item["quote"] and flag != "sensitive_content":
            st.caption(f"You said: \"{item['quote']}\"")

    left_col, right_col = st.columns(2)

    with left_col:

        st.subheader("Strengths")

        for item in feedback["strengths"]:
            st.write(f"✅ {item}")

    with right_col:

        st.subheader("Areas for Improvement")

        for item in feedback["improvements"]:
            st.write(f"🔹 {item}")

    st.caption(DISCLAIMER)


    # --------------------------------------------------
    # 10. Automatically Improve Answer
    # --------------------------------------------------

    st.divider()

    st.header("4. Improve Your Answer")

    st.write(
        "Generate an improved version of your answer "
        "based on the evaluation feedback."
    )

    improve_button = st.button(
        "✨ Improve My Answer",
        type="primary"
    )

    if improve_button:

        st.session_state.improvement = None
        st.session_state.revised_feedback = None

        try:

            with st.spinner(
                "Generating an improved answer..."
            ):

                start_time = time.perf_counter()

                improvement = improve_interview_answer(
                    st.session_state.interview_session,
                    st.session_state.feedback
                )

                st.session_state.improvement_latency = (
                    time.perf_counter() - start_time
                )

                st.session_state.improvement = improvement

        except Exception:
            st.error(
                "Unable to generate an improved answer. "
                "Please try again."
            )


# --------------------------------------------------
# 11. Display AI-Generated Improved Answer
# --------------------------------------------------

if st.session_state.improvement:

    improvement = st.session_state.improvement

    st.subheader("Improvement Summary")

    st.write(improvement["improvement_summary"])

    st.subheader("Original vs. Improved Answer")

    original_col, improved_col = st.columns(2)

    with original_col:

        st.markdown("**Your Original Answer**")

        st.info(
            st.session_state.interview_session["user_answer"]
        )

    with improved_col:

        st.markdown("**AI-Generated Improved Answer**")

        st.success(improvement["improved_answer"])

    st.caption(
        f"Improvement latency: "
        f"{st.session_state.improvement_latency:.2f} seconds"
    )

    with st.expander("Suggested Answer Structure"):

        for index, item in enumerate(
            improvement["suggested_structure"], start=1
        ):
            st.write(f"{index}. {item}")

    with st.expander("Learning Tips"):

        for item in improvement["learning_tips"]:
            st.write(f"• {item}")

    st.caption(
        "Review the AI-generated answer for factual "
        "accuracy and personalize it before using it."
    )


    # --------------------------------------------------
    # 12. Automatically Re-evaluate Improved Answer
    # --------------------------------------------------

    if st.session_state.revised_feedback is None:

        try:

            with st.spinner(
                "Evaluating the AI-improved answer..."
            ):

                revised_session = (
                    st.session_state.interview_session.copy()
                )

                revised_session["user_answer"] = (
                    improvement["improved_answer"]
                )

                start_time = time.perf_counter()

                revised_feedback = evaluate_interview_answer(
                    revised_session
                )

                if revised_feedback["status"] != "graded":
                    raise ValueError(revised_feedback["message"])

                st.session_state.revised_feedback_latency = (
                    time.perf_counter() - start_time
                )

                st.session_state.revised_feedback = (
                    revised_feedback
                )

        except Exception:
            st.error(
                "The improved answer was generated, "
                "but its evaluation failed."
            )

            st.button("Retry Improved Answer Evaluation")


# --------------------------------------------------
# 13. Display Performance Comparison
# --------------------------------------------------

if st.session_state.revised_feedback:

    original = st.session_state.feedback
    revised = st.session_state.revised_feedback

    original_score = original["percentage"]
    revised_score = revised["percentage"]

    score_change = revised_score - original_score

    st.divider()

    st.header("5. Performance Comparison")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Score",
        f"{original_score:.2f}%"
    )

    col2.metric(
        "AI-Improved Score",
        f"{revised_score:.2f}%"
    )

    col3.metric(
        "Score Change",
        f"{score_change:+.2f} pp"
    )

    comparison_df = pd.DataFrame({
        "Criterion": [
            criterion.capitalize() for criterion in CRITERIA
        ],
        "Original Score": [
            original[criterion]["score"] for criterion in CRITERIA
        ],
        "AI-Improved Score": [
            revised[criterion]["score"] for criterion in CRITERIA
        ]
    })

    st.dataframe(
        comparison_df,
        width="stretch",
        use_container_width=True
    )

    st.bar_chart(
        comparison_df,
        x="Criterion",
        y=["Original Score", "AI-Improved Score"],
        stack=False,
        color=["#6489C5", "#29966B"],
        height=350
    )

    st.caption(
        f"Re-evaluation latency: "
        f"{st.session_state.revised_feedback_latency:.2f} seconds"
    )

    st.info(
        "Score differences reflect the AI evaluator's "
        "assessment of the original and AI-generated "
        "answers, not a measured improvement in the "
        "candidate's actual interview skills."
    )


# --------------------------------------------------
# 14. Initial Welcome Screen
# --------------------------------------------------

if not st.session_state.question:

    st.header("Welcome to Your Interview Coach")

    st.write(
        "Configure your interview using the sidebar "
        "to get started."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("🎯 Personalized Questions")

        st.write(
            "Generate interview questions tailored to "
            "your target role and experience level."
        )

    with col2:

        st.subheader("📋 Structured Feedback")

        st.write(
            "Receive scores for relevance, structure, "
            "specificity, substance, and communication."
        )

    with col3:

        st.subheader("✨ AI Answer Improvement")

        st.write(
            "Learn from an AI-generated improved answer "
            "and compare evaluation scores."
        )


# --------------------------------------------------
# 15. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "AI Mock Interview Coach | "
    "AAI-530 Large Language Model Engineering | "
    "University of San Diego | Team 4"
)
