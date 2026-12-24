# 🔁 Loop Agent: a self-correcting multi-agent demo

Three small agents work in a loop until the answer is good enough:

```
writer ──► reviewer ──PASS──► done
              │
            REVISE (up to MAX_REVISIONS times)
              ▼
           reviser ──► reviewer ...
```

1. **Writer** explains a topic for beginners (120–160 words, one analogy, one tiny example).
2. **Reviewer** checks four rules and returns a structured `PASS` / `REVISE` with feedback.
3. **Reviser** rewrites the answer using that feedback, then the reviewer checks again.

The loop stops on `PASS` or when the revision limit is reached. Built with
[LangGraph](https://github.com/langchain-ai/langgraph) and a Groq-hosted Llama model,
with a FastAPI web page that shows every step as a timeline.

## Quick start

```bash
git clone https://github.com/FathirAMM/Loop-Agent.git
cd Loop-Agent
cp .env.example .env            # add your Groq key
uv sync                         # or: pip install -r requirements.txt
python app.py                   # open http://127.0.0.1:8000
```

CLI version without the browser:

```bash
python backend.py
```

## Settings (.env)

| Variable | Default | What it does |
|---|---|---|
| `GROQ_API_KEY` | (required) | Your Groq key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Model for all three agents |
| `MAX_REVISIONS` | `2` | How many times the reviser may run |

## Project layout

```
app.py          FastAPI server: page, /api/run, /health
backend.py      LangGraph workflow and Groq model
loop_logic.py   Prompts, state, loop routing, result building (no LLM needed)
templates/ static/   Web page
tests/          Offline unit tests
```

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Ideas to extend

- Stream each step to the page as it happens (Server-Sent Events).
- Let the user edit the review rules in the UI.
- Swap Groq for any LangChain chat model: `build_graph(model=...)` accepts one.
