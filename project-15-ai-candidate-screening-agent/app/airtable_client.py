"""airtable_client.py — Airtable read/write"""
import os
from pyairtable import Api
from dotenv import load_dotenv

load_dotenv()

def get_table():
    api   = Api(os.getenv("AIRTABLE_TOKEN"))
    base  = api.base(os.getenv("AIRTABLE_BASE_ID"))
    return base.table(os.getenv("AIRTABLE_TABLE_NAME", "Candidates"))


def save_candidates(scores: list, outreach_drafts: list):
    table      = get_table()
    draft_map  = {d["candidate"]: d["email"] for d in outreach_drafts}

    for candidate in scores:
        table.create({
            "Name":        candidate.name,
            "Score":       candidate.score,
            "JD Match":    ", ".join(candidate.matched_skills),
            "Missing":     ", ".join(candidate.missing_skills),
            "Reasoning":   candidate.reasoning,
            "Email Draft": draft_map.get(candidate.name, ""),
            "Status":      "Shortlisted" if candidate.recommend_outreach else "Not progressed",
        })
