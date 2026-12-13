"""End-to-end FastAPI integration tests across all 11 application feature domains."""

from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.services.ml_store import get_ml_store

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def ensure_artifacts_ready():
    store = get_ml_store()
    if not store.is_ready():
        pytest.skip("Trained artifacts not present yet; run backend/scripts/train_pipeline.py first.")


def test_health_and_dataset_endpoints():
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    data = r.json()
    assert data["models_ready"] is True

    r_ds = client.get("/api/v1/dataset/summary")
    assert r_ds.status_code == 200
    assert r_ds.json()["validation_report"]["row_count"] == 11896

    r_eda = client.get("/api/v1/dataset/eda")
    assert r_eda.status_code == 200
    assert len(r_eda.json()["split_stats"]) == 3


def test_customers_and_segments_endpoints():
    r = client.get("/api/v1/customers?page=1&page_size=10")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 11896
    assert len(body["items"]) == 10

    r_seg = client.get("/api/v1/customers/segments/summary")
    assert r_seg.status_code == 200
    assert len(r_seg.json()["segments"]) == 4

    r_one = client.get("/api/v1/customers/1")
    assert r_one.status_code == 200
    assert r_one.json()["customer_index"] == 1

    r_missing = client.get("/api/v1/customers/999999")
    assert r_missing.status_code == 404


def test_models_causal_and_uplift_endpoints():
    r_m = client.get("/api/v1/models")
    assert r_m.status_code == 200
    assert len(r_m.json()["churn_models"]) == 4
    assert len(r_m.json()["uplift_models"]) == 5

    r_c = client.get("/api/v1/causal/overview")
    assert r_c.status_code == 200
    assert "ate_uplift" in r_c.json()["causal_forest_details"]

    r_u = client.get("/api/v1/uplift/comparison?split=test")
    assert r_u.status_code == 200
    assert len(r_u.json()["models"]) == 5
    assert len(r_u.json()["qini_chart_data"]) >= 5


def test_predictions_unseen_and_batch():
    # Existing customer with override + unseen factor level
    r = client.post(
        "/api/v1/predictions/churn",
        json={"customer_index": 5, "features": {"PC1": 3.5, "FACTOR1": "UNSEEN_CAT"}},
    )
    assert r.status_code == 200
    p = r.json()
    assert 0.0 <= p["churn_probability"] <= 1.0
    assert len(p["model_probabilities"]) == 4
    assert p["segmentation"]["segment"] in {"Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"}
    assert len(p["churn_shap"]["contributions"]) > 0
    assert len(p["cate_explanation"]["drivers"]) > 0

    # Batch prediction with missing features
    r_b = client.post(
        "/api/v1/predictions/batch",
        json={"records": [{"PC1": 0.5, "FACTOR1": "V1"}, {"PC2": -2.0}]},
    )
    assert r_b.status_code == 200
    assert r_b.json()["count"] == 2


def test_retention_simulator_explainability_monitoring_and_reports():
    r_ret = client.post(
        "/api/v1/retention/optimize",
        json={"budget": 5000.0, "intervention_cost": 15.0, "customer_ltv": 350.0, "split_filter": "test"},
    )
    assert r_ret.status_code == 200
    assert r_ret.json()["total_targeted"] <= 333

    r_sim = client.post(
        "/api/v1/simulator/run",
        json={"budget": 5000.0, "intervention_cost": 15.0, "customer_ltv": 350.0, "split_filter": "test"},
    )
    assert r_sim.status_code == 200
    assert len(r_sim.json()["budget_sweep_curve"]) == 9

    r_xai = client.get("/api/v1/explainability/global")
    assert r_xai.status_code == 200
    assert len(r_xai.json()["churn_shap"]["top_features"]) > 0

    r_xai_c = client.get("/api/v1/explainability/customer/1")
    assert r_xai_c.status_code == 200

    r_mon = client.get("/api/v1/monitoring/status")
    assert r_mon.status_code == 200
    assert "retrain_status" in r_mon.json()["monitoring"]

    r_csv = client.get("/api/v1/reports/predictions.csv?split=test")
    assert r_csv.status_code == 200
    assert b"customer_index,split" in r_csv.content

    r_rec = client.get("/api/v1/reports/recommendations.csv")
    assert r_rec.status_code == 200
    assert b"priority_rank,customer_index" in r_rec.content

    r_pdf = client.get("/api/v1/reports/executive.pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")
