"""test_quiz_engine.py"""
import sys; sys.path.insert(0,"app")
from quiz_engine import get_difficulty

def test_low_score_easy():     assert get_difficulty(40) == "Easy"
def test_mid_score_medium():   assert get_difficulty(70) == "Medium"
def test_high_score_hard():    assert get_difficulty(85) == "Hard"
def test_zero_score_easy():    assert get_difficulty(0) == "Easy"
def test_exact_boundary():     assert get_difficulty(60) == "Medium"
