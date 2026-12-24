"""The parts of the loop that don't need an LLM: state, prompts, routing and event logging.

Kept separate from backend.py so they can be tested without API keys or LangGraph.
"""

from __future__ import annotations

import os
from typing import Dict, List, TypedDict

MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))

WRITER_PROMPT = (
    "You are a beginner-friendly teacher. Explain the topic in 120-160 words. "
    "Use simple language, one everyday analogy, and one tiny example."
)
REVIEWER_PROMPT = (
    "You are a strict reviewer. Check the answer using ONLY these rules:\n"
    "1. It is easy for a beginner.\n"
    "2. It contains an everyday analogy.\n"
    "3. It contains a tiny concrete example.\n"
    "4. It stays focused on the requested topic.\n"
    "If any rule fails, choose REVISE and give one or two precise improvements."
)
REVISER_PROMPT = (
    "You are a reviser. Improve the answer using the reviewer feedback. "
    "Keep it beginner-friendly and concise. Return only the improved answer."
)


class State(TypedDict):
    topic: str
    draft: str
    feedback: str
    decision: str
    revision_count: int


def initial_state(topic: str) -> State:
    return {"topic": topic, "draft": "", "feedback": "", "decision": "", "revision_count": 0}


def route_after_review(state: State, max_revisions: int = MAX_REVISIONS) -> str:
    """The loop controller: stop on PASS or when the revision budget is used up."""
    if state.get("decision") == "PASS":
        return "done"
    if state.get("revision_count", 0) >= max_revisions:
        return "done"
    return "revise"


def collect(updates, topic: str) -> Dict:
    """Fold LangGraph 'updates' stream chunks into the result the CLI and UI use."""
    final = dict(initial_state(topic))
    events: List[Dict] = []
    for update in updates:
        for node_name, values in update.items():
            final.update(values)
            events.append({
                "agent": node_name,
                "draft": values.get("draft", ""),
                "decision": values.get("decision", ""),
                "feedback": values.get("feedback", ""),
                "revision_count": final["revision_count"],
            })
    stopped_by_limit = final["decision"] != "PASS" and final["revision_count"] > 0
    return {
        "topic": topic,
        "events": events,
        "final_answer": final["draft"],
        "final_decision": final["decision"],
        "revision_count": final["revision_count"],
        "stopped_by_limit": stopped_by_limit,
    }
