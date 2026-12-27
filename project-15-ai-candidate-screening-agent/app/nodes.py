"""nodes.py — LangGraph node functions"""
import json, os
from openai import OpenAI
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class JDCriteria(BaseModel):
    required_skills: list[str]
    nice_to_have: list[str]
    min_years_experience: Optional[int]
    role_title: str
    key_responsibilities: list[str]


class CandidateScore(BaseModel):
    name: str
    score: int          # 0-100
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str
    recommend_outreach: bool


def analyse_jd(jd_text: str) -> JDCriteria:
    """Node 1: Extract structured criteria from job description."""
    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{
            "role": "user",
            "content": f"""Extract the key hiring criteria from this job description.
Return JSON matching: {{required_skills:[...], nice_to_have:[...],
min_years_experience:int_or_null, role_title:"...", key_responsibilities:[...]}}

JD:
{jd_text}"""
        }],
        temperature=0.1,
    )
    return JDCriteria(**json.loads(resp.choices[0].message.content))


def score_resume(resume_text: str, candidate_name: str, criteria: JDCriteria) -> CandidateScore:
    """Node 2: Score a single resume against JD criteria."""
    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{
            "role": "user",
            "content": f"""Score this candidate's resume against the job criteria.

JD CRITERIA:
Role: {criteria.role_title}
Required skills: {criteria.required_skills}
Min experience: {criteria.min_years_experience} years
Responsibilities: {criteria.key_responsibilities}

RESUME:
{resume_text}

Return JSON: {{name:"{candidate_name}", score:0-100, matched_skills:[...],
missing_skills:[...], reasoning:"2-3 sentences", recommend_outreach:true_if_score>=70}}"""
        }],
        temperature=0.1,
    )
    return CandidateScore(**json.loads(resp.choices[0].message.content))


def draft_outreach(candidate: CandidateScore, role_title: str, company: str = "our company") -> str:
    """Node 3: Draft a personalised outreach email for a qualified candidate."""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"""Draft a personalised recruiter outreach email.

Candidate: {candidate.name}
Role: {role_title} at {company}
Their matched skills: {candidate.matched_skills}
Score: {candidate.score}/100

Write a 3-paragraph email: (1) why we noticed them, (2) what makes the role exciting,
(3) clear call to action. Warm, professional tone. 150-200 words."""
        }],
        temperature=0.6,
        max_tokens=400,
    )
    return resp.choices[0].message.content
