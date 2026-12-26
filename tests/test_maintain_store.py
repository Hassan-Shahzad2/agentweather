from pipelines import maintain_store as m


class FakeFG:
    def __init__(self):
        self.calls = []

    def delta_optimize(self):
        self.calls.append("optimize")

    def delta_checkpoint(self):
        self.calls.append("checkpoint")

    def delta_cleanup_metadata(self):
        self.calls.append("cleanup")

    def delta_vacuum(self, retention_hours):
        self.calls.append(("vacuum", retention_hours))


class FakeTable:
    def __init__(self, conf):
        self.conf, self.set = conf, []
        self.alter = self

    def metadata(self):
        return type("M", (), {"configuration": self.conf})()

    def set_table_properties(self, props, raise_if_not_exists=True):
        self.set.append(props)
        self.conf = {**self.conf, **props}


def test_every_written_table_is_maintained():
    names = {n for n, _ in m.tables()}
    assert {"raw_observations", "weather_features", "weather_targets", "model_promotions",
            "forecasts", "agent_state", "alerts", "reports", "agent_call_log", "drift_log"} <= names


def test_upkeep_order_and_safe_retention():
    fg, table = FakeFG(), FakeTable({})
    out = m.maintain(fg, report_only=False, open_table=lambda f: table)
    # checkpoint first (stops the log replay), compact, checkpoint again before the log is
    # pruned, vacuum last with a week kept
    assert fg.calls == ["checkpoint", "optimize", "checkpoint", "cleanup", ("vacuum", 168)]
    assert out["files_after"] is None and "seconds" in out
    assert table.set == [{"delta.logRetentionDuration": "interval 2 days",
                          "delta.checkpointInterval": "10"}] and out["retention_changed"]


def test_table_properties_are_only_set_when_missing():
    table = FakeTable({"delta.logRetentionDuration": "interval 2 days"})
    assert m.set_table_properties(object(), open_table=lambda f: table) is True
    assert table.set == [{"delta.checkpointInterval": "10"}]          # only the missing one
    assert m.set_table_properties(object(), open_table=lambda f: table) is False
    assert len(table.set) == 1


def test_report_only_changes_nothing():
    fg = FakeFG()
    m.maintain(fg, report_only=True)
    assert fg.calls == []
