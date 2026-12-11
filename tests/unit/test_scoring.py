from receipts.infrastructure.benchmark.scoring import aggregate, score_receipt

TRUTH = {
    "items": [{"name": "COFFEE", "qty": 2, "unit_price": 15000, "amount": 30000}],
    "subtotal": 30000,
    "tax": 3000,
    "total": 33000,
    "payment": {"cash": 50000, "change": 17000, "card": None},
}


def test_perfect_prediction_is_core_exact():
    score = score_receipt(TRUTH, dict(TRUTH))
    assert score["json_ok"] is True
    assert score["item_f1"] == 1.0
    assert score["core_exact"] is True
    assert aggregate([score])["core_exact_count"] == 1


def test_wrong_total_is_not_core_exact():
    pred = {**TRUTH, "total": 99999}
    score = score_receipt(TRUTH, pred)
    assert score["core_exact"] is False
    assert score["total_ok"] is False
