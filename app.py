import os
import tempfile
from datetime import datetime

import pandas as pd
import streamlit as st

from agents import (DIFFICULTY_CHOICES, QUESTION_MODES, ROLE_TOPICS, CoachAgent,
                    EvaluatorAgent, InterviewerAgent, OrchestratorAgent, init_db, save_session)

st.set_page_config(page_title="AI Interview Coach", page_icon="🎤", layout="wide")
st.title("🎤 Agentic AI Interview Practice & Evaluation")

con = init_db()

AGENTS = {
    "Interviewer": "Writes MCQs, descriptive questions and follow-ups",
    "Evaluator": "Scores answers (MCQ key match, or LLM rubric + similarity)",
    "Orchestrator": "Picks topic, question type and difficulty; decides follow-up or finish",
    "Coach": "Writes the final feedback report and study plan",
}


def log(agent, action):
    st.session_state.setdefault("agent_log", []).append(
        {"time": datetime.now().strftime("%H:%M:%S"), "agent": agent, "action": action})


def show_activity():
    """Sidebar panel listing every agent, how many times it acted, and its last action."""
    logs = st.session_state.get("agent_log", [])
    with activity_box.container():
        st.divider()
        st.subheader("🤖 Agent activity")
        for name, desc in AGENTS.items():
            mine = [entry for entry in logs if entry["agent"] == name]
            st.markdown(f"{'🟢' if mine else '⚪'} **{name} Agent** · {len(mine)} action(s)")
            st.caption(f"Last: {mine[-1]['action']}" if mine else desc)
        if logs:
            with st.expander("Activity log"):
                for entry in reversed(logs[-12:]):
                    st.text(f"{entry['time']}  {entry['agent']}: {entry['action']}")


@st.cache_resource
def load_whisper():
    from faster_whisper import WhisperModel
    return WhisperModel("base", compute_type="int8")


def transcribe(audio_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_file.getvalue())
        path = tmp.name
    segments, info = load_whisper().transcribe(path)
    text = " ".join(s.text for s in segments).strip()
    os.remove(path)
    return text, info.duration


# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("Setup")
    role_choice = st.selectbox("Target role", list(ROLE_TOPICS) + ["Custom"])
    if role_choice == "Custom":
        role = st.text_input("Custom role", "Cloud Engineer")
        topics_raw = st.text_input("Topics (comma separated)", "Linux, Networking, Python")
        topics = [t.strip() for t in topics_raw.split(",") if t.strip()]
    else:
        role = role_choice
        options = ROLE_TOPICS[role_choice]
        topics = st.multiselect("Topics", options, default=options[:3])

    difficulty_choice = st.selectbox(
        "Difficulty", DIFFICULTY_CHOICES, index=1,
        help="Easy / Medium / Hard keep the level fixed. Adaptive starts at Medium and "
             "moves up or down based on your scores.")
    qmode = st.selectbox("Question type", QUESTION_MODES)
    n_questions = st.slider("Number of questions", 3, 20, 6)
    model = st.text_input("Ollama model", "qwen2.5:3b")

    if st.button("Start new interview", type="primary"):
        if not topics:
            st.error("Pick at least one topic.")
            st.stop()
        interviewer = InterviewerAgent(role, model)
        orch = OrchestratorAgent(topics, n_questions, difficulty_choice, qmode)
        st.session_state.cfg = dict(role=role, topics=topics, n=n_questions, model=model,
                                    difficulty_choice=difficulty_choice, qmode=qmode)
        st.session_state.history = []
        st.session_state.difficulty = orch.start_difficulty()
        st.session_state.last_was_followup = False
        st.session_state.finished = False
        st.session_state.report = None
        st.session_state.qid = 0
        st.session_state.agent_log = []
        topic0, qtype0 = orch.pick_topic([]), orch.pick_qtype([])
        log("Orchestrator", f"Chose topic '{topic0}', {qtype0} question, "
                            f"{st.session_state.difficulty} level")
        with st.spinner("🤖 Interviewer Agent is preparing the first question..."):
            st.session_state.current = interviewer.next_question(
                topic0, st.session_state.difficulty, qtype0, [])
        log("Interviewer", f"Generated first {st.session_state.current['qtype']} question")
        st.rerun()

activity_box = st.sidebar.empty()
show_activity()

if "cfg" not in st.session_state:
    st.info("Choose your role, topics, difficulty and question type in the sidebar, "
            "then click **Start new interview**.")
    st.stop()

cfg = st.session_state.cfg
interviewer = InterviewerAgent(cfg["role"], cfg["model"])
evaluator = EvaluatorAgent(cfg["role"], cfg["model"])
orch = OrchestratorAgent(cfg["topics"], cfg["n"], cfg["difficulty_choice"], cfg["qmode"])
coach = CoachAgent(cfg["role"], cfg["model"])
history = st.session_state.history

# ---------------------------------------------------------------- Interview
if not st.session_state.finished:
    cur = st.session_state.current
    qid = st.session_state.qid
    st.progress(len(history) / cfg["n"], text=f"Question {len(history) + 1} of {cfg['n']}")
    tags = [f"Topic: {cur['topic']}", f"Difficulty: {st.session_state.difficulty}",
            "MCQ" if cur["qtype"] == "mcq" else "Descriptive"]
    if cur["followup"]:
        tags.append("Follow-up")
    st.caption("  |  ".join(tags))
    st.subheader(cur["question"])

    chosen, typed, audio = None, "", None
    if cur["qtype"] == "mcq":
        labels = [f"{k}. {v}" for k, v in cur["options"].items()]
        picked = st.radio("Select one answer", labels, index=None, key=f"mcq_{qid}")
        chosen = picked[0] if picked else None
    else:
        typed = st.text_area("Your answer (type here, or record below)", height=160,
                             key=f"ans_{qid}")
        audio = st.audio_input("Or record your answer", key=f"aud_{qid}") \
            if hasattr(st, "audio_input") else None

    if st.button("Submit answer"):
        duration = None
        if cur["qtype"] == "mcq":
            if chosen is None:
                st.warning("Please select an option first.")
                st.stop()
            result = evaluator.evaluate_mcq(cur, chosen)
            answer = f"{chosen}. {cur['options'][chosen]}"
            log("Evaluator", f"Checked MCQ answer: {'correct' if result['is_correct'] else 'incorrect'}")
        else:
            answer = typed.strip()
            if audio is not None and not answer:
                with st.spinner("Transcribing..."):
                    answer, duration = transcribe(audio)
            if not answer:
                st.warning("Please type or record an answer first.")
                st.stop()
            with st.spinner("🤖 Evaluator Agent is scoring your answer..."):
                result = evaluator.evaluate(cur["question"], answer, duration)
            log("Evaluator", f"Scored descriptive answer: {result['overall']}/10")

        history.append({
            "topic": cur["topic"], "difficulty": st.session_state.difficulty,
            "qtype": cur["qtype"], "followup": cur["followup"],
            "question": cur["question"], "answer": answer, **result,
        })

        # Orchestrator decides what happens next
        new_diff = orch.next_difficulty(st.session_state.difficulty, result["overall"])
        if new_diff != st.session_state.difficulty:
            log("Orchestrator", f"Difficulty {st.session_state.difficulty} -> {new_diff}")
        st.session_state.difficulty = new_diff
        if orch.is_finished(history):
            st.session_state.finished = True
            log("Orchestrator", "Interview complete, handing over to Coach")
        else:
            follow = orch.needs_followup(history[-1], st.session_state.last_was_followup)
            if follow:
                log("Orchestrator", "Weak answer: requesting a follow-up question")
                with st.spinner("🤖 Interviewer Agent is writing a follow-up..."):
                    st.session_state.current = interviewer.next_question(
                        cur["topic"], st.session_state.difficulty, "descriptive", history,
                        followup_of=history[-1])
                log("Interviewer", "Generated follow-up question")
            else:
                topic = orch.pick_topic(history)
                qtype = orch.pick_qtype(history)
                log("Orchestrator", f"Chose topic '{topic}', {qtype} question, "
                                    f"{st.session_state.difficulty} level")
                with st.spinner("🤖 Interviewer Agent is writing the next question..."):
                    st.session_state.current = interviewer.next_question(
                        topic, st.session_state.difficulty, qtype, history)
                log("Interviewer", f"Generated {st.session_state.current['qtype']} question")
            st.session_state.last_was_followup = follow
            st.session_state.qid += 1
        st.rerun()

    if history:
        last = history[-1]
        with st.expander("Feedback on your previous answer", expanded=True):
            if last["qtype"] == "mcq":
                st.write("✅ Correct" if last["is_correct"] else "❌ Incorrect")
                st.write(f"**Your answer:** {last['answer']}")
                st.write(f"**Correct answer:** {last['reference']}")
                st.write(f"**Why:** {last['feedback']}")
            else:
                st.metric("Score", f"{last['overall']}/10")
                st.write(f"**Strength:** {last['strength']}")
                st.write(f"**To improve:** {last['feedback']}")
                st.write(f"**Speech metrics:** {last['speech']}")

# ------------------------------------------------------------------- Report
else:
    st.success("Interview complete!")
    if st.session_state.report is None:
        with st.spinner("🤖 Coach Agent is writing your report..."):
            st.session_state.report = coach.report(history)
        log("Coach", "Generated final report and study plan")
        save_session(con, cfg["role"], history)
        show_activity()

    df = pd.DataFrame(history)
    mcq, desc = df[df["qtype"] == "mcq"], df[df["qtype"] == "descriptive"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall average", f"{df['overall'].mean():.1f}/10")
    c2.metric("MCQ accuracy",
              f"{(mcq['overall'] == 10).mean() * 100:.0f}%  ({int((mcq['overall'] == 10).sum())}/{len(mcq)})"
              if len(mcq) else "n/a")
    c3.metric("Descriptive average", f"{desc['overall'].mean():.1f}/10" if len(desc) else "n/a")

    st.subheader("Score per question")
    st.bar_chart(df.set_index(df.index + 1)["overall"])
    st.subheader("Average score per topic")
    st.bar_chart(df.groupby("topic")["overall"].mean())
    st.markdown(st.session_state.report)

    with st.expander("Detailed per-question results"):
        for i, h in enumerate(history, 1):
            st.markdown(f"**Q{i} ({h['topic']}, {h['difficulty']}, {h['qtype']}) - {h['overall']}/10**")
            st.write(h["question"])
            st.write(f"*Your answer:* {h['answer']}")
            st.write(f"*Feedback:* {h['feedback']}")
            st.write(f"*{'Correct answer' if h['qtype'] == 'mcq' else 'Model answer'}:* {h['reference']}")
            st.divider()
