# Agentic AI Interview Practice System (fully local, no API)

## Setup
1. Install Ollama: https://ollama.com and make sure a model is available:
   ```
   ollama pull qwen2.5:3b
   ```
2. Install Python packages:
   ```
   pip install -r requirements.txt
   ```
3. Run:
   ```
   streamlit run app.py
   ```

## Options in the sidebar
- **Target role**: dropdown (edit `ROLE_TOPICS` in `agents.py` to add roles) or Custom.
- **Topics**: multi-select dropdown (Python, Machine Learning, SQL, ...), filtered by role.
- **Difficulty**: Easy / Medium / Hard (fixed) or Adaptive (starts at Medium, moves with your scores).
- **Question type**: Mixed (MCQ + Descriptive), MCQ only, or Descriptive only.
- **Number of questions** and **Ollama model**.

## Files
- `agents.py`: Interviewer, Evaluator, Orchestrator and Coach agents plus SQLite storage.
- `app.py`: Streamlit interface and interview loop.

## How scoring works
- **MCQ**: the model writes the question, options, answer key and explanation. Scoring is
  exact match (10 or 0) with no LLM involved.
- **Descriptive**: LLM rubric (correctness, depth, clarity, relevance) blended with embedding
  similarity to a model answer, plus filler-word and pace metrics for spoken answers.
  Weak descriptive answers trigger one follow-up question.
- The Coach writes a final report; results are saved to `interviews.db`.

## Notes
- Small models can sometimes write a wrong answer key for an MCQ. Check the explanation shown
  after each answer, and use a larger model (e.g. qwen2.5:7b) if this happens often.
- If the model fails to produce a valid MCQ after 3 tries, a descriptive question is asked instead.
- `sentence-transformers` and `faster-whisper` are optional: similarity scoring and voice input
  are skipped if they are not installed.
