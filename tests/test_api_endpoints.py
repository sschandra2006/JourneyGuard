"""
API Verification Script for JourneyGuard AI FastAPI Server.
"""

import urllib.request
import urllib.parse
import json
import os
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_CSV = ROOT_DIR / "person 4" / "ecommerce_customer_journey_500.csv"


def encode_multipart_formdata(fields, files):
    boundary = b"----WebKitFormBoundary7MA4YWxkTrZu0gW"
    body = []

    for key, value in fields.items():
        body.append(b"--" + boundary)
        body.append(f'Content-Disposition: form-data; name="{key}"'.encode("utf-8"))
        body.append(b"")
        body.append(str(value).encode("utf-8"))

    for key, filename, content in files:
        body.append(b"--" + boundary)
        body.append(f'Content-Disposition: form-data; name="{key}"; filename="{filename}"'.encode("utf-8"))
        body.append(b"Content-Type: text/csv")
        body.append(b"")
        body.append(content)

    body.append(b"--" + boundary + b"--")
    body.append(b"")
    content_type = f"multipart/form-data; boundary={boundary.decode('utf-8')}"
    return content_type, b"\r\n".join(body)


def test_api():
    print("--- 1. Testing Health Check ---")
    req = urllib.request.urlopen(f"{BASE_URL}/api/health")
    res = json.loads(req.read().decode("utf-8"))
    print("Health response:", res)
    assert res["status"] == "online"

    print("\n--- 2. Testing /api/upload with real CSV ---")
    with open(SAMPLE_CSV, "rb") as f:
        file_bytes = f.read()

    content_type, body = encode_multipart_formdata({}, [("file", "ecommerce_customer_journey_500.csv", file_bytes)])
    req = urllib.request.Request(f"{BASE_URL}/api/upload", data=body, headers={"Content-Type": content_type})
    res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
    print("Upload response:", res)
    assert res["valid"] is True
    upload_id = res["upload_id"]

    print("\n--- 3. Testing /api/analyze with upload_id ---")
    content_type, body = encode_multipart_formdata({"upload_id": upload_id}, [])
    req = urllib.request.Request(f"{BASE_URL}/api/analyze", data=body, headers={"Content-Type": content_type})
    res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
    print("Analyze response:", res)
    assert res["status"] == "COMPLETE"
    analysis_id = res["analysis_id"]

    print("\n--- 4. Testing /api/results/{analysis_id} ---")
    req = urllib.request.urlopen(f"{BASE_URL}/api/results/{analysis_id}")
    res = json.loads(req.read().decode("utf-8"))
    data = res["data"]
    kpis = data["analytics"]["kpis"]
    print("KPI Summary:", kpis)
    print("Friction Overview Top 3:", data["analytics"]["friction_overview"][:3])
    print("Insights Top 2:", data["analytics"]["business_insights"][:2])

    assert kpis["customers_analyzed"] == 500
    assert kpis["high_risk_customers"] > 0
    assert kpis["revenue_at_risk"] > 0

    first_cust_id = data["customers"][0]["customer_id"]

    print(f"\n--- 5. Testing /api/customer/{{analysis_id}}/{first_cust_id} ---")
    req = urllib.request.urlopen(f"{BASE_URL}/api/customer/{analysis_id}/{first_cust_id}")
    cust_res = json.loads(req.read().decode("utf-8"))
    print("Customer Detail:", {
        "customer_id": cust_res["customer_id"],
        "friction": cust_res["friction"]["type"],
        "risk": cust_res["risk"],
        "root_cause": cust_res["ai_analysis"]["root_cause"],
        "recovery": cust_res["recovery"]["action"]
    })

    print(f"\n--- 6. Testing /api/simulate-recovery for {first_cust_id} ---")
    sim_payload = json.dumps({"analysis_id": analysis_id, "customer_id": first_cust_id}).encode("utf-8")
    req = urllib.request.Request(f"{BASE_URL}/api/simulate-recovery", data=sim_payload, headers={"Content-Type": "application/json"})
    sim_res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
    print("Simulated Recovery Outcome:", sim_res)
    assert sim_res["after"]["risk_score"] < sim_res["before"]["risk_score"]
    assert sim_res["status"] in ["RECOVERED", "PARTIALLY RECOVERED"]

    print("\n--- 7. Testing CSV Export ---")
    req = urllib.request.urlopen(f"{BASE_URL}/api/export/{analysis_id}")
    csv_bytes = req.read()
    print(f"Exported CSV size: {len(csv_bytes)} bytes")
    assert len(csv_bytes) > 5000

    print("\n[SUCCESS] ALL API ENDPOINT TESTS PASSED CLEANLY!")

if __name__ == "__main__":
    test_api()
