"""test_gap_analysis.py — tests for prompt templates"""

def test_summarise_prompt_has_placeholder():
    with open("prompts/summarise_regulation.txt") as f:
        content = f.read()
    assert "{document_text}" in content

def test_gap_analysis_prompt_has_placeholders():
    with open("prompts/gap_analysis.txt") as f:
        content = f.read()
    assert "{regulation_summary}" in content
    assert "{current_policy}" in content

def test_gap_structure():
    gap = {"requirement":"AI transparency","current_policy":"Not addressed",
           "action_needed":"Build AI register","urgency":"high","deadline":"1 July 2024"}
    assert gap["urgency"] in ["high","medium","low"]
    assert "requirement" in gap
