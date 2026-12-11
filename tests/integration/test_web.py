from __future__ import annotations


def _upload(client, sample_image):
    response = client.post(
        "/receipts",
        files={"file": ("0001.jpg", sample_image, "image/jpeg")},
        data={"engine": "mock", "precision": "fp32", "resize_policy": "adaptive"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    location = response.headers["location"]
    receipt_id = location.rsplit("/", 1)[-1]
    return receipt_id


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_mock_ocr_and_export(client, sample_image):
    receipt_id = _upload(client, sample_image)
    detail = client.get(f"/receipts/{receipt_id}")
    assert detail.status_code == 200
    assert "COFFEE" in detail.text
    assert "completed" in detail.text

    exported = client.get(f"/receipts/{receipt_id}/export.json")
    assert exported.status_code == 200
    payload = exported.json()
    assert len(payload["items"]) == 2
    assert payload["total"] == 46200.0

    original = client.get(f"/receipts/{receipt_id}/artifact/original")
    assert original.status_code == 200
    assert original.content[:2] == b"\xff\xd8"


def test_table_edit_and_stale_version(client, sample_image):
    receipt_id = _upload(client, sample_image)
    form = {
        "version": "1",
        "item_name": ["EDITED ITEM"],
        "item_qty": ["1"],
        "item_unit_price": ["1000"],
        "item_amount": ["1000"],
        "subtotal": "1000",
        "tax": "0",
        "total": "1000",
        "payment_cash": "2000",
        "payment_change": "1000",
        "payment_card": "",
    }
    response = client.post(f"/receipts/{receipt_id}", data=form, follow_redirects=False)
    assert response.status_code == 303
    assert "message=" in response.headers["location"]

    exported = client.get(f"/receipts/{receipt_id}/export.json").json()
    assert exported["version"] == 2
    assert exported["items"] == [
        {"name": "EDITED ITEM", "qty": 1.0, "unit_price": 1000.0, "amount": 1000.0}
    ]

    stale = dict(form)
    stale["version"] = "1"
    response = client.post(f"/receipts/{receipt_id}", data=stale, follow_redirects=False)
    assert response.status_code == 303
    assert "changed%20by%20someone%20else" in response.headers["location"]
