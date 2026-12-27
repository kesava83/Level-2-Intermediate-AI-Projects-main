"""test_nodes.py — unit tests"""
import sys; sys.path.insert(0,"app")
from nodes import CandidateScore, JDCriteria

def test_candidate_score_model():
    s = CandidateScore(
        name="Alice Smith", score=85,
        matched_skills=["Python","SQL"], missing_skills=["Spark"],
        reasoning="Strong data engineering background.", recommend_outreach=True
    )
    assert s.score == 85
    assert s.recommend_outreach is True

def test_recommend_threshold():
    s = CandidateScore(name="Bob",score=65,matched_skills=[],missing_skills=[],
                       reasoning="",recommend_outreach=False)
    assert s.recommend_outreach is False

def test_jd_criteria_model():
    jd = JDCriteria(required_skills=["Python","AWS"],nice_to_have=["Spark"],
                    min_years_experience=3, role_title="Data Engineer",
                    key_responsibilities=["Build pipelines"])
    assert "Python" in jd.required_skills
