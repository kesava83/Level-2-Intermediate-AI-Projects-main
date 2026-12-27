"""graph.py — LangGraph pipeline definition"""
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, END
from nodes import JDCriteria, CandidateScore, analyse_jd, score_resume, draft_outreach
from airtable_client import save_candidates


class ScreeningState(TypedDict):
    jd_text: str
    company: str
    resumes: list[dict]           # [{"name": str, "text": str}]
    criteria: JDCriteria
    scores: Annotated[list, operator.add]
    outreach_drafts: Annotated[list, operator.add]
    top_candidates: list


# ── Node functions ────────────────────────────────────────────

def node_analyse_jd(state: ScreeningState) -> dict:
    criteria = analyse_jd(state["jd_text"])
    return {"criteria": criteria}


def node_score_resumes(state: ScreeningState) -> dict:
    scores = []
    for resume in state["resumes"]:
        score = score_resume(resume["text"], resume["name"], state["criteria"])
        scores.append(score)
    top = sorted(scores, key=lambda x: x.score, reverse=True)
    return {"scores": scores, "top_candidates": top}


def node_draft_outreach(state: ScreeningState) -> dict:
    drafts = []
    for candidate in state["top_candidates"]:
        if candidate.recommend_outreach:
            email = draft_outreach(candidate, state["criteria"].role_title, state.get("company", "Us"))
            drafts.append({"candidate": candidate.name, "score": candidate.score, "email": email})
    return {"outreach_drafts": drafts}


def node_save_results(state: ScreeningState) -> dict:
    save_candidates(state["scores"], state["outreach_drafts"])
    return {}


# ── Build graph ───────────────────────────────────────────────

def build_screening_graph():
    g = StateGraph(ScreeningState)
    g.add_node("analyse_jd",      node_analyse_jd)
    g.add_node("score_resumes",   node_score_resumes)
    g.add_node("draft_outreach",  node_draft_outreach)
    g.add_node("save_results",    node_save_results)

    g.set_entry_point("analyse_jd")
    g.add_edge("analyse_jd",     "score_resumes")
    g.add_edge("score_resumes",  "draft_outreach")
    g.add_edge("draft_outreach", "save_results")
    g.add_edge("save_results",   END)

    return g.compile()
