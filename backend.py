"""Self-correcting multi-agent loop: writer -> reviewer -> (reviser -> reviewer)* -> done.

Uses LangGraph with a Groq-hosted model. Run `python backend.py` for a CLI demo.
"""

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from loop_logic import (MAX_REVISIONS, REVIEWER_PROMPT, REVISER_PROMPT, WRITER_PROMPT,
                        State, collect, initial_state, route_after_review)

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


class Review(BaseModel):
    decision: Literal["PASS", "REVISE"] = Field(
        description="PASS only if the answer satisfies every review rule; otherwise REVISE."
    )
    feedback: str = Field(description="Short, specific feedback. Empty string when decision is PASS.")


@lru_cache(maxsize=1)
def get_model():
    """Create the chat model on first use, with a clear message if the key is missing."""
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    from langchain_groq import ChatGroq

    return ChatGroq(model=MODEL, temperature=0)


def build_graph(model=None):
    """Build the LangGraph workflow. Pass any chat model (e.g. a fake one) to test it."""
    from langgraph.graph import END, START, StateGraph

    model = model or get_model()
    reviewer_model = model.with_structured_output(Review)

    def writer(state: State):
        """Agent 1: create the first answer."""
        response = model.invoke([
            {"role": "system", "content": WRITER_PROMPT},
            {"role": "user", "content": f"Explain: {state['topic']}"},
        ])
        return {"draft": response.content, "feedback": "", "decision": "", "revision_count": 0}

    def reviewer(state: State):
        """Agent 2: check the current answer against the rules."""
        review = reviewer_model.invoke([
            {"role": "system", "content": REVIEWER_PROMPT},
            {"role": "user", "content": f"Topic: {state['topic']}\n\nAnswer:\n{state['draft']}"},
        ])
        return {"decision": review.decision, "feedback": review.feedback}

    def reviser(state: State):
        """Agent 3: improve the answer using the reviewer's feedback."""
        response = model.invoke([
            {"role": "system", "content": REVISER_PROMPT},
            {"role": "user", "content": (
                f"Topic: {state['topic']}\n\nCurrent answer:\n{state['draft']}\n\n"
                f"Reviewer feedback:\n{state['feedback']}"
            )},
        ])
        return {"draft": response.content, "revision_count": state["revision_count"] + 1}

    builder = StateGraph(State)
    builder.add_node("writer", writer)
    builder.add_node("reviewer", reviewer)
    builder.add_node("reviser", reviser)
    builder.add_edge(START, "writer")
    builder.add_edge("writer", "reviewer")
    builder.add_conditional_edges("reviewer", route_after_review, {"revise": "reviser", "done": END})
    builder.add_edge("reviser", "reviewer")
    return builder.compile()


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()


def run_workflow(topic: str, graph=None):
    """Run the graph and return data that both the CLI and the web UI use."""
    graph = graph or get_graph()
    result = collect(graph.stream(initial_state(topic), stream_mode="updates"), topic)
    result.update({"provider": "Groq", "model": MODEL, "max_revisions": MAX_REVISIONS})
    return result


def run_demo(topic: str):
    """Small CLI version, useful for a demo without the browser."""
    result = run_workflow(topic)
    print("\n=== SELF-CORRECTING MULTI-AGENT DEMO ===")
    print(f"Provider: {result['provider']}  Model: {result['model']}")
    print(f"Topic: {topic}\n")
    for event in result["events"]:
        print(f"\n--- {event['agent'].upper()} ---")
        if event["agent"] in {"writer", "reviser"}:
            print(event["draft"])
        else:
            print("Decision:", event["decision"])
            print("Feedback:", event["feedback"] or "No changes needed")
    print("\n=== FINAL ANSWER ===")
    print(result["final_answer"])
    note = " (stopped at the revision limit)" if result["stopped_by_limit"] else ""
    print(f"\nFinal decision: {result['final_decision']}{note}")
    print(f"Revisions used: {result['revision_count']}")


if __name__ == "__main__":
    topic = input("Enter a topic (example: What is an AI agent?): ").strip() or "What is an AI agent?"
    run_demo(topic)
