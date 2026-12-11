"""Agents for a fully local, API-free interview practice system.

Requires: Ollama running locally with a model pulled (e.g. `ollama pull qwen2.5:3b`).
Supports MCQ and descriptive questions, fixed or adaptive difficulty.
"""
import json
import random
import re
import sqlite3
import time

import ollama

DEFAULT_MODEL = "qwen2.5:3b"
FILLERS = ["um", "uh", "like", "you know", "basically", "actually", "sort of", "kind of"]
LEVELS = ["easy", "medium", "hard"]
DIFFICULTY_CHOICES = ["Easy", "Medium", "Hard", "Adaptive"]
QUESTION_MODES = ["Mixed (MCQ + Descriptive)", "MCQ only", "Descriptive only"]

# Role -> topics shown in the dropdowns. Edit freely.
ROLE_TOPICS = {
    "Machine Learning Engineer": ["Python", "Machine Learning", "Deep Learning", "Statistics",
                                  "SQL", "Behavioural"],
    "Data Scientist": ["Python", "Statistics", "Machine Learning", "SQL",
                       "Data Visualization", "Behavioural"],
    "Data Analyst": ["SQL", "Excel", "Python", "Statistics", "Data Visualization", "Behavioural"],
    "Python Developer": ["Python", "Data Structures", "OOP", "Databases", "Web Frameworks",
                         "Behavioural"],
    "Software Engineer": ["Data Structures", "Algorithms", "OOP", "System Design", "Databases",
                          "Behavioural"],
    "Web Developer": ["HTML/CSS", "JavaScript", "React", "Backend", "Databases", "Behavioural"],
    "Embedded / Electronics Engineer": ["Embedded C", "Microcontrollers", "Digital Electronics",
                                        "Signal Processing", "Sensors", "Behavioural"],
    "HR / Behavioural Round": ["Behavioural", "Situational", "Communication", "Leadership"],
}


# ---------------------------------------------------------------- LLM helpers
def chat(prompt, system="", json_mode=False, model=DEFAULT_MODEL, temperature=0.2):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    kwargs = {"model": model, "messages": messages, "options": {"temperature": temperature}}
    if json_mode:
        kwargs["format"] = "json"
    return ollama.chat(**kwargs)["message"]["content"].strip()


def safe_json(text, default=None):
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
    return default if default is not None else {}


# ----------------------------------------------------------- Interviewer agent
class InterviewerAgent:
    def __init__(self, role, model=DEFAULT_MODEL):
        self.role, self.model = role, model

    def next_question(self, topic, difficulty, qtype, history, followup_of=None):
        """Return a dict: question, qtype, topic, followup (+ options/correct/explanation for MCQ)."""
        asked = [h["question"] for h in history]

        if followup_of is not None:
            q = self._descriptive(topic, difficulty, asked, followup_of)
            return {"question": q, "qtype": "descriptive", "topic": topic, "followup": True}

        if qtype == "mcq":
            mcq = self._mcq(topic, difficulty, asked)
            if mcq:
                return {**mcq, "qtype": "mcq", "topic": topic, "followup": False}
            # fall through to descriptive if the small model fails to produce a valid MCQ

        q = self._descriptive(topic, difficulty, asked)
        return {"question": q, "qtype": "descriptive", "topic": topic, "followup": False}

    def _descriptive(self, topic, difficulty, asked, followup_of=None):
        if followup_of:
            prompt = (
                f"You are interviewing a candidate for a {self.role} position.\n"
                f"Previous question: {followup_of['question']}\n"
                f"Candidate answer: {followup_of['answer']}\n"
                f"Weakness noted: {followup_of['feedback']}\n"
                "Ask ONE short follow-up question that probes the weak or missing part. "
                "Output only the question."
            )
        else:
            prompt = (
                f"You are a professional interviewer hiring a {self.role}.\n"
                f"Topic: {topic}. Difficulty: {difficulty}.\n"
                f"Do NOT repeat these questions: {asked}\n"
                "Ask ONE clear open-ended interview question that needs a written or spoken "
                "explanation. Output only the question."
            )
        return chat(prompt, model=self.model, temperature=0.7)

    def _mcq(self, topic, difficulty, asked):
        prompt = f"""You are a professional interviewer hiring a {self.role}.
Write ONE multiple-choice question on the topic "{topic}" at {difficulty} difficulty.
It must have exactly 4 options (A, B, C, D) and exactly ONE correct answer.
Do NOT repeat these questions: {asked}
Return ONLY JSON in this format:
{{"question": "...", "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}}, "correct": "A", "explanation": "one or two sentences on why it is correct"}}"""
        for _ in range(3):
            data = safe_json(chat(prompt, json_mode=True, model=self.model, temperature=0.7), {})
            opts = data.get("options")
            if isinstance(opts, list) and len(opts) == 4:
                opts = dict(zip("ABCD", opts))
            correct = str(data.get("correct", "")).strip().upper()[:1]
            if (
                data.get("question")
                and isinstance(opts, dict)
                and sorted(opts.keys()) == list("ABCD")
                and all(str(v).strip() for v in opts.values())
                and correct in list("ABCD")
            ):
                return {
                    "question": str(data["question"]).strip(),
                    "options": {k: str(v).strip() for k, v in opts.items()},
                    "correct": correct,
                    "explanation": str(data.get("explanation", "")).strip(),
                }
        return None


# ------------------------------------------------------------- Evaluator agent
_embedder = None


def similarity(a, b):
    """Cosine similarity via sentence-transformers (optional dependency)."""
    global _embedder
    try:
        from sentence_transformers import SentenceTransformer, util

        if _embedder is None:
            _embedder = SentenceTransformer("all-MiniLM-L6-v2")
        ea, eb = _embedder.encode([a, b], convert_to_tensor=True)
        return max(0.0, float(util.cos_sim(ea, eb)))
    except Exception:
        return None


def speech_metrics(answer, duration_sec=None):
    words = answer.split()
    lower = answer.lower()
    filler_count = sum(len(re.findall(rf"\b{re.escape(f)}\b", lower)) for f in FILLERS)
    metrics = {"words": len(words), "fillers": filler_count}
    if duration_sec and duration_sec > 0:
        metrics["wpm"] = round(len(words) / (duration_sec / 60), 1)
    return metrics


class EvaluatorAgent:
    def __init__(self, role, model=DEFAULT_MODEL):
        self.role, self.model = role, model

    # ---- MCQ: deterministic, no LLM needed ----
    def evaluate_mcq(self, q, chosen):
        ok = chosen == q["correct"]
        correct_text = f"{q['correct']}. {q['options'][q['correct']]}"
        prefix = "Correct. " if ok else f"Incorrect (correct answer: {correct_text}). "
        return {
            "overall": 10.0 if ok else 0.0,
            "is_correct": ok,
            "feedback": prefix + q.get("explanation", ""),
            "strength": "Correct answer." if ok else "",
            "reference": correct_text,
            "speech": {},
        }

    # ---- Descriptive: LLM rubric + embedding similarity ----
    def evaluate(self, question, answer, duration_sec=None):
        reference = chat(
            f"Give a concise, correct model answer (max 120 words) to this {self.role} "
            f"interview question:\n{question}",
            model=self.model,
        )
        prompt = f"""You are a strict but fair interview evaluator for a {self.role} role.
Question: {question}
Reference answer: {reference}
Candidate answer: {answer}

Score the candidate answer from 0 to 10 on each criterion.
Return ONLY JSON with exactly these keys:
{{"correctness": int, "depth": int, "clarity": int, "relevance": int,
  "feedback": "one or two sentences on the main weakness",
  "strength": "one sentence on what was good"}}"""
        raw = chat(prompt, json_mode=True, model=self.model, temperature=0.0)
        data = safe_json(raw, {})
        keys = ["correctness", "depth", "clarity", "relevance"]
        scores = {}
        for k in keys:
            try:
                scores[k] = max(0, min(10, int(data.get(k, 0) or 0)))
            except (TypeError, ValueError):
                scores[k] = 0
        llm_avg = sum(scores.values()) / len(keys)

        sim = similarity(answer, reference)
        overall = llm_avg if sim is None else 0.8 * llm_avg + 0.2 * (sim * 10)

        return {
            **scores,
            "similarity": None if sim is None else round(sim, 2),
            "overall": round(overall, 1),
            "feedback": data.get("feedback", "No feedback produced."),
            "strength": data.get("strength", ""),
            "reference": reference,
            "speech": speech_metrics(answer, duration_sec),
        }


# ---------------------------------------------------------- Orchestrator agent
class OrchestratorAgent:
    """Decides topic, question type, difficulty, follow-ups, and when to stop."""

    def __init__(self, topics, total_questions, difficulty_choice="Adaptive",
                 qmode="Mixed (MCQ + Descriptive)"):
        self.topics, self.total = topics, total_questions
        self.difficulty_choice, self.qmode = difficulty_choice, qmode

    def start_difficulty(self):
        return "medium" if self.difficulty_choice == "Adaptive" else self.difficulty_choice.lower()

    def next_difficulty(self, current, score):
        if self.difficulty_choice != "Adaptive":
            return current  # user fixed the level
        i = LEVELS.index(current)
        if score >= 7:
            i = min(i + 1, len(LEVELS) - 1)
        elif score <= 4:
            i = max(i - 1, 0)
        return LEVELS[i]

    def pick_qtype(self, history):
        if self.qmode == "MCQ only":
            return "mcq"
        if self.qmode == "Descriptive only":
            return "descriptive"
        main = [h for h in history if not h.get("followup")]
        n_mcq = sum(h["qtype"] == "mcq" for h in main)
        n_desc = len(main) - n_mcq
        if n_mcq == n_desc:
            return random.choice(["mcq", "descriptive"])
        return "mcq" if n_mcq < n_desc else "descriptive"

    def needs_followup(self, last, last_was_followup):
        return last["qtype"] == "descriptive" and last["overall"] < 5 and not last_was_followup

    def pick_topic(self, history):
        """Prefer the topic with the fewest questions, then the lowest average score."""
        stats = {t: [] for t in self.topics}
        for h in history:
            if h["topic"] in stats:
                stats[h["topic"]].append(h["overall"])
        return min(
            self.topics,
            key=lambda t: (len(stats[t]), sum(stats[t]) / len(stats[t]) if stats[t] else 0),
        )

    def is_finished(self, history):
        return len(history) >= self.total


# ----------------------------------------------------------------- Coach agent
class CoachAgent:
    def __init__(self, role, model=DEFAULT_MODEL):
        self.role, self.model = role, model

    def report(self, history):
        summary = "\n".join(
            f"- [{h['topic']}/{h['difficulty']}/{h['qtype']}] score {h['overall']}: {h['feedback']}"
            for h in history
        )
        prompt = (
            f"You are an interview coach. A candidate for a {self.role} role just finished "
            f"a mock interview. Per-question results:\n{summary}\n\n"
            "Write a short report with: 1) overall assessment, 2) top 3 strengths, "
            "3) top 3 areas to improve, 4) a 5-point study plan. Use plain markdown."
        )
        return chat(prompt, model=self.model, temperature=0.4)


# ------------------------------------------------------------------ Storage
def init_db(path="interviews.db"):
    con = sqlite3.connect(path)
    con.execute(
        """CREATE TABLE IF NOT EXISTS answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_ts REAL, role TEXT, topic TEXT, difficulty TEXT, qtype TEXT,
            question TEXT, answer TEXT, overall REAL, details TEXT)"""
    )
    # Migrate databases created by older versions (no qtype column)
    cols = [row[1] for row in con.execute("PRAGMA table_info(answers)")]
    if "qtype" not in cols:
        con.execute("ALTER TABLE answers ADD COLUMN qtype TEXT")
    con.commit()
    return con


def save_session(con, role, history):
    ts = time.time()
    for h in history:
        con.execute(
            "INSERT INTO answers (session_ts, role, topic, difficulty, qtype, question, answer,"
            " overall, details) VALUES (?,?,?,?,?,?,?,?,?)",
            (ts, role, h["topic"], h["difficulty"], h["qtype"], h["question"], h["answer"],
             h["overall"], json.dumps(h, default=str)),
        )
    con.commit()
