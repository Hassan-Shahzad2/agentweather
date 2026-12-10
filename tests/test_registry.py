from src.training.registry import Artifact, LocalRegistry, decide


def test_decide_rule():
    assert decide("x", 9.0, 10.0, None, 0.01)[0] == "replaced"
    assert decide("x", 11.0, 10.0, None, 0.01)[0] == "kept"            # worse than naive
    assert decide("x", 8.0, 10.0, 8.05, 0.01)[0] == "kept"             # under 1 % better
    assert decide("x", 7.9, 10.0, 8.0, 0.01)[0] == "replaced"
    assert decide("x", 8.0, 10.0, 8.0, 0.01)[0] == "kept"              # tie keeps current


def test_local_registry_versions_and_production(tmp_path):
    reg = LocalRegistry(tmp_path)
    a = Artifact("temp_c", "ridge", {"temp_c": {"w": 1}}, {"metric": "temp_c", "family": "ridge"})
    v1 = reg.register(a)
    v2 = reg.register(Artifact("temp_c", "gbm", {"temp_c": {"w": 2}}, {"metric": "temp_c", "family": "gbm"}))
    assert (v1, v2) == (1, 2) and reg.production("temp_c") is None
    reg.log_decisions([{"metric": "temp_c", "version": 1, "decision": "replaced", "decided_ts": 1}])
    reg.log_decisions([{"metric": "temp_c", "version": 2, "decision": "kept", "decided_ts": 2}])
    assert reg.production_version("temp_c") == 1
    assert reg.production("temp_c").models["temp_c"] == {"w": 1}


def test_loaded_model_knows_its_version(tmp_path):
    reg = LocalRegistry(tmp_path)
    reg.register(Artifact("uv_index", "gbm", {"uv_index": 1}, {"metric": "uv_index", "family": "gbm"}))
    reg.log_decisions([{"metric": "uv_index", "version": 1, "decision": "replaced", "decided_ts": 1}])
    assert reg.production("uv_index").meta["version"] == 1
