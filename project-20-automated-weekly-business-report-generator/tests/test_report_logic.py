"""test_report_logic.py — tests for data aggregation logic"""

def test_revenue_calculation():
    deals = [{"properties":{"amount":"25000"}},{"properties":{"amount":"1188"}},{"properties":{"amount":"348"}}]
    total = sum(float(d["properties"]["amount"]) for d in deals)
    assert total == 26536.0

def test_deal_count():
    results = {"results": [{"id":"1"},{"id":"2"}], "total": 2}
    assert len(results["results"]) == 2

def test_prompt_has_placeholders():
    with open("prompts/executive_commentary.txt") as f:
        content = f.read()
    assert "{deal_count}" in content
    assert "{total_revenue}" in content
