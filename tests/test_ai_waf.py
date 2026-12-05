import json
import random

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai_waf.app import create_app
from ai_waf.model import LogisticModel, MLPModel, StandInWaf, extract_features, model_from_json
from benchmarks import workloads as w


@pytest.fixture(params=["logistic", "mlp"])
def waf(request):
    return StandInWaf.load(request.param)


def rate_above(waf, generator, theta=0.8, count=200, seed=1):
    rng = random.Random(seed)
    blocked = 0
    for _ in range(count):
        r = generator(rng)
        blocked += waf.score_features(r.method, r.path, r.body, r.endpoint_rate, r.principal_rate, not r.claims) >= theta
    return blocked / count


def test_scores_are_probabilities(waf):
    score = waf.score("POST", "/x", b'{"a": 1}', "p")
    assert 0.0 <= score <= 1.0


def test_model_shows_the_false_positive_the_research_doc_describes(waf):
    assert rate_above(waf, w.legit_ordinary) < 0.05
    assert rate_above(waf, w.legit_surge) > 0.5  # a legitimate surge is mistaken for an attack
    assert rate_above(waf, w.stolen_token_flood) > 0.95
    assert rate_above(waf, w.injection_anonymous) > 0.95


def test_training_data_has_no_legitimate_surge():
    kinds = {r.kind for r in w.training_set(500, seed=3)}
    assert "legit_surge" not in kinds and "stolen_token_flood" in kinds


def test_features_see_query_and_body_injection():
    clean = extract_features("GET", "/a?q=shoes", b"", 1, 1, False)
    query = extract_features("GET", "/a?q=%27%20UNION%20SELECT%20x%20FROM%20y", b"", 1, 1, False)
    body = extract_features("POST", "/a", b"<script>alert(1)</script>", 1, 1, False)
    assert clean[3] == 0 and query[3] >= 1 and body[3] >= 1


def test_models_survive_a_json_round_trip():
    x = np.random.default_rng(1).normal(size=(40, 3))
    y = (x[:, 0] > 0).astype(float)
    for model in (LogisticModel.fit(x, y, epochs=20), MLPModel.fit(x, y, hidden=4, epochs=20)):
        again = model_from_json(json.loads(json.dumps(model.to_json())))
        assert np.allclose(model.predict(x), again.predict(x))


def test_rate_counter_is_bounded():
    waf = StandInWaf.load("logistic")
    waf.rates.max_keys = 5
    for index in range(50):
        waf.score("GET", f"/r{index}", b"", f"p{index}")
    assert len(waf.rates._counts) == 5


def test_service_scores_and_simulation_needs_opting_in():
    client = TestClient(create_app(allow_simulation=False))
    assert client.get("/health").json()["stand_in"] is True
    body = client.post("/v1/score", content=b"{}", headers={"x-waf-method": "POST", "x-waf-path": "/x"}).json()
    assert 0.0 <= body["score"] <= 1.0
    assert client.post("/v1/simulate-load", json={"route": "/x", "rps": 100}).status_code == 403
    enabled = TestClient(create_app(allow_simulation=True))
    assert enabled.post("/v1/simulate-load", json={"route": "/x", "rps": 100}).status_code == 200
