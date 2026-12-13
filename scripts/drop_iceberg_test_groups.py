"""One-off cleanup: delete the ICEBERG feature groups from the failed 2026-12-13 test.

Hopsworks wrote them through the paid materialization job after all, so they were replaced by
DELTA versions. Only groups whose format is ICEBERG are deleted; everything else is kept.
"""

from src.features.store import HopsworksStore

TEST_GROUPS = [("raw_observations", 3), ("weather_features", 3), ("weather_targets", 2),
               ("forecasts", 2), ("agent_state", 2), ("alerts", 2), ("reports", 2),
               ("agent_call_log", 2), ("drift_log", 2), ("model_promotions", 2)]

fs = HopsworksStore().fs
try:
    fv = fs.get_feature_view("weather_training", version=2)
    if fv is not None:
        fv.delete()
        print("deleted Feature View weather_training v2 (built on the ICEBERG test groups)")
except Exception as e:  # noqa: BLE001
    print(f"weather_training v2: {type(e).__name__}")
for name, version in TEST_GROUPS:
    try:
        fg = fs.get_feature_group(name, version=version)
    except Exception:  # noqa: BLE001
        fg = None
    if fg is None:
        print(f"{name} v{version}: not found")
    elif str(fg.time_travel_format).upper() != "ICEBERG":
        print(f"{name} v{version}: {fg.time_travel_format}, kept")
    else:
        fg.delete()
        print(f"{name} v{version}: ICEBERG test group deleted")
