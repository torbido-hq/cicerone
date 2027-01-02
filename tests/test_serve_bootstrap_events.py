from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from support.events import event_payload
from support.fakes import FakeReader, raising
from support.settings import local_output
from support.waits import wait_until

from cicerone.config import EventsIncrementalSettings, EventsSettings, IOSettings, make_settings
from cicerone.config.constants import ALLOCATION_THOMPSON, DEFAULT_EVENTS_RETRAIN_PROBE_TTL_SECONDS
from cicerone.config.events import load_events_settings
from cicerone.config.settings import ExperimentSettings, TrackSettings, VariantSettings
from cicerone.events import registry
from cicerone.events.base import EventSourceHealth
from cicerone.events.normalize import normalize_event
from cicerone.events.webhook import WebhookEventSource
from cicerone.experiment.store import ExperimentStore, experiment_state
from cicerone.feature_config import EligibilityRule, FeatureConfig
from cicerone.publish import PublishError
from cicerone.serve.bootstrap_events import (
    EventsRuntime,
    _assign_incremental_variant,
    _input_users_provider,
    start_events_runtime,
)


class _Pub:
    def __init__(self, close_error: Exception | None = None) -> None:
        self.closed = 0
        self.connected = 0
        self._close_error = close_error

    def connect(self) -> None:
        self.connected += 1

    def publish(self, df: pd.DataFrame, *, user_ids=None) -> None:
        return None

    def close(self) -> None:
        self.closed += 1
        if self._close_error is not None:
            raise self._close_error


def test_start_events_runtime_defers_publisher_connect(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pub = _Pub()

    from cicerone.serve import bootstrap_events as bootstrap

    original = bootstrap.build_publisher
    bootstrap.build_publisher = lambda _settings: pub  # type: ignore[assignment]
    try:
        runtime = start_events_runtime(
            make_settings(
                output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                events=EventsSettings(
                    enabled=True,
                    kind="webhook",
                    incremental=EventsIncrementalSettings(
                        batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                    ),
                ),
            ),
            feature_config=feature_config,
            reader=FakeReader(pd.DataFrame()),
        )
        runtime.stop()
    finally:
        bootstrap.build_publisher = original  # type: ignore[assignment]
    assert pub.connected == 0


@pytest.mark.usefixtures("worker_without_thread")
def test_start_events_runtime_disabled_and_webhook(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)

    reader = FakeReader(pd.DataFrame())
    disabled = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)})
        ),
        feature_config=feature_config,
        reader=reader,
    )
    assert disabled.webhook_source is None
    assert disabled.worker is None
    disabled.stop()

    enabled = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
        ),
        feature_config=feature_config,
        reader=reader,
    )
    assert isinstance(enabled.webhook_source, WebhookEventSource)
    assert enabled.worker is not None
    assert enabled.worker._buffer._batch_size == 1
    assert enabled.worker._poll_interval_seconds == 0.05
    enabled.webhook_source.ingest(
        {
            "user_id": "u1",
            "item_id": "i9",
            "event_type": "purchase",
            "occurred_at": "2026-08-13T12:00:00Z",
            "event_id": "rt-1",
        }
    )
    assert enabled.worker.tick() == 1
    assert reader.refresh_calls == 1
    assert reader.get_items_calls == 1
    enabled.stop()


def test_start_events_runtime_wires_input_users_provider(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    inp = tmp_path / "in"
    out.mkdir()
    inp.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pd.DataFrame([{"user_id": "u1", "region_slug": "lazio"}]).to_parquet(inp / "users.parquet", index=False)

    runtime = start_events_runtime(
        make_settings(
            input=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(inp)}),
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
        ),
        feature_config=replace(
            feature_config,
            eligibility=[
                EligibilityRule(
                    name="region",
                    op="eq",
                    item_column="region_slug",
                    user_column="region_slug",
                )
            ],
        ),
        reader=FakeReader(pd.DataFrame()),
    )
    try:
        assert runtime.worker is not None
        users = runtime.worker._updater._users_provider()
        assert users is not None
        assert list(users["user_id"].astype(str)) == ["u1"]
    finally:
        runtime.stop()


def test_start_events_runtime_skips_users_provider_without_user_scoped_rules(
    tmp_path, feature_config: FeatureConfig, monkeypatch
):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)

    def _fail_build(_input):
        raise AssertionError("input users must not be read without user-scoped eligibility")

    monkeypatch.setattr("cicerone.serve.bootstrap_events.build_input_source", _fail_build)
    runtime = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
        ),
        feature_config=feature_config,
        reader=FakeReader(pd.DataFrame()),
    )
    try:
        assert runtime.worker is not None
        assert runtime.worker._updater._users_provider is None
    finally:
        runtime.stop()


def test_start_events_runtime_skips_users_when_variants_are_not_user_scoped(
    tmp_path, feature_config: FeatureConfig, monkeypatch
):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)

    def _fail_build(_input):
        raise AssertionError("input users must not be read when experiment arms are not user-scoped")

    monkeypatch.setattr("cicerone.serve.bootstrap_events.build_input_source", _fail_build)
    scoped = replace(
        feature_config,
        eligibility=[
            EligibilityRule(
                name="region",
                op="eq",
                item_column="region_slug",
                user_column="region_slug",
            )
        ],
    )
    runtime = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
            experiment=ExperimentSettings(
                enabled=True,
                id="ab",
                variants=(
                    VariantSettings(name="control", traffic=0.5, eligibility=False),
                    VariantSettings(name="treatment", traffic=0.5, eligibility=False),
                ),
            ),
        ),
        feature_config=scoped,
        reader=FakeReader(pd.DataFrame()),
    )
    try:
        assert runtime.worker is not None
        assert runtime.worker._updater._users_provider is None
    finally:
        runtime.stop()


def test_input_users_provider_uses_bootstrap_snapshot_only(monkeypatch) -> None:
    reads = {"n": 0}

    class _Src:
        def read_users(self) -> pd.DataFrame | None:
            reads["n"] += 1
            return pd.DataFrame([{"user_id": "u1", "region_slug": "lazio"}])

    monkeypatch.setattr("cicerone.serve.bootstrap_events.build_input_source", lambda _input: _Src())
    provider = _input_users_provider(make_settings())
    first = provider()
    second = provider()
    assert reads["n"] == 1
    assert first is not None and second is not None
    assert list(first["user_id"].astype(str)) == ["u1"]
    assert list(second["user_id"].astype(str)) == ["u1"]


def test_start_events_runtime_wires_variant_feature_configs(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)

    runtime = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
            experiment=ExperimentSettings(
                enabled=True,
                id="ab",
                variants=(
                    VariantSettings(name="control", traffic=0.5),
                    VariantSettings(name="treatment", traffic=0.5),
                ),
            ),
        ),
        feature_config=feature_config,
        reader=FakeReader(pd.DataFrame()),
    )
    try:
        assert runtime.worker is not None
        assert set(runtime.worker._updater._variant_feature_configs) == {"control", "treatment"}
    finally:
        runtime.stop()


def test_start_events_runtime_wires_automl_challenger_variant_feature_configs(
    tmp_path, feature_config: FeatureConfig
):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)

    runtime = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
            experiment=ExperimentSettings(enabled=True, id="ab", automl_challenger=True),
        ),
        feature_config=feature_config,
        reader=FakeReader(pd.DataFrame()),
    )
    try:
        assert runtime.worker is not None
        configs = runtime.worker._updater._variant_feature_configs
        assert set(configs) == {"control", "treatment"}
    finally:
        runtime.stop()


def test_start_events_runtime_wires_custom_automl_variant_policy_names(
    tmp_path, feature_config: FeatureConfig
):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)

    runtime = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
            experiment=ExperimentSettings(
                enabled=True,
                id="ab",
                automl_challenger=True,
                variants=(
                    VariantSettings(name="champion", traffic=0.5, eligibility=False),
                    VariantSettings(name="challenger", traffic=0.5),
                ),
            ),
        ),
        feature_config=feature_config,
        reader=FakeReader(pd.DataFrame()),
    )
    try:
        assert runtime.worker is not None
        configs = runtime.worker._updater._variant_feature_configs
        assert set(configs) == {"champion", "challenger"}
        assert configs["champion"].eligibility == []
        assert configs["champion"].merge_item_availability is False
    finally:
        runtime.stop()


def test_start_events_runtime_connects_source(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    connected = {"n": 0}

    class _Source:
        ephemeral_event_ids = False

        def connect(self) -> None:
            connected["n"] += 1

        def poll(self, max_events: int = 100) -> list:
            if connected["n"] == 0:
                raise RuntimeError("connect() required before poll")
            return []

        def ack(self, event_ids):
            return tuple(event_ids)

        def nack(self, events):
            return ()

        def health(self):
            from cicerone.events.base import EventSourceHealth

            return EventSourceHealth(connected=connected["n"] > 0, lag=0)

        def close(self) -> None:
            return None

    from cicerone.serve import bootstrap_events as bootstrap

    original = bootstrap.build_event_source
    bootstrap.build_event_source = lambda _kind, _options: _Source()  # type: ignore[assignment]
    runtime = None
    try:
        runtime = start_events_runtime(
            make_settings(
                output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                events=EventsSettings(
                    enabled=True,
                    kind="db",
                    options={"database_url": "sqlite+pysqlite:///:memory:"},
                    incremental=EventsIncrementalSettings(
                        batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                    ),
                ),
            ),
            feature_config=feature_config,
            reader=FakeReader(pd.DataFrame()),
        )
        assert connected["n"] == 1
        assert runtime.worker is not None
        assert runtime.worker._thread.is_alive()
        assert runtime.worker.tick() == 0
    finally:
        bootstrap.build_event_source = original
        if runtime is not None:
            runtime.stop()


def test_start_events_runtime_closes_publisher(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pub = _Pub(RuntimeError("close failed"))

    from cicerone.serve import bootstrap_events as bootstrap

    original = bootstrap.build_publisher
    bootstrap.build_publisher = lambda _settings: pub  # type: ignore[assignment]
    try:
        runtime = start_events_runtime(
            make_settings(
                output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                events=EventsSettings(
                    enabled=True,
                    kind="webhook",
                    incremental=EventsIncrementalSettings(
                        batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                    ),
                ),
            ),
            feature_config=feature_config,
            reader=FakeReader(pd.DataFrame()),
        )
        with pytest.raises(RuntimeError, match="close failed"):
            runtime.stop()
        assert runtime.publisher is None
    finally:
        bootstrap.build_publisher = original  # type: ignore[assignment]
    assert pub.closed == 1


def test_stop_swallows_publisher_publish_error(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pub = _Pub(PublishError("close failed"))

    from cicerone.serve import bootstrap_events as bootstrap

    original = bootstrap.build_publisher
    bootstrap.build_publisher = lambda _settings: pub  # type: ignore[assignment]
    try:
        runtime = start_events_runtime(
            make_settings(
                output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                events=EventsSettings(
                    enabled=True,
                    kind="webhook",
                    incremental=EventsIncrementalSettings(
                        batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                    ),
                ),
            ),
            feature_config=feature_config,
            reader=FakeReader(pd.DataFrame()),
        )
        assert runtime.stop() is True
        assert runtime.publisher is None
    finally:
        bootstrap.build_publisher = original  # type: ignore[assignment]
    assert pub.closed == 1


def test_stop_closes_publisher_when_worker_hangs(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pub = _Pub()

    from cicerone.serve import bootstrap_events as bootstrap

    original = bootstrap.build_publisher
    bootstrap.build_publisher = lambda _settings: pub  # type: ignore[assignment]
    try:
        runtime = start_events_runtime(
            make_settings(
                output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                events=EventsSettings(
                    enabled=True,
                    kind="webhook",
                    incremental=EventsIncrementalSettings(
                        batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                    ),
                ),
            ),
            feature_config=feature_config,
            reader=FakeReader(pd.DataFrame()),
        )
        assert runtime.worker is not None
        real_stop = runtime.worker.stop
        runtime.worker.stop = lambda **_kwargs: False  # type: ignore[method-assign]
        try:
            assert runtime.stop() is False
        finally:
            runtime.worker.stop = real_stop  # type: ignore[method-assign]
            runtime.worker.stop()
        assert pub.closed == 1
        assert runtime.publisher is None
    finally:
        bootstrap.build_publisher = original  # type: ignore[assignment]


def test_start_events_runtime_closes_publisher_on_startup_error(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pub = _Pub()

    from cicerone.events.worker import EventWorker
    from cicerone.serve import bootstrap_events as bootstrap

    original_pub = bootstrap.build_publisher
    original_start = EventWorker.start

    def _boom(self) -> None:
        raise RuntimeError("start fail")

    bootstrap.build_publisher = lambda _settings: pub  # type: ignore[assignment]
    EventWorker.start = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="start fail"):
            start_events_runtime(
                make_settings(
                    output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                    events=EventsSettings(
                        enabled=True,
                        kind="webhook",
                        incremental=EventsIncrementalSettings(
                            batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                        ),
                    ),
                ),
                feature_config=feature_config,
                reader=FakeReader(pd.DataFrame()),
            )
    finally:
        bootstrap.build_publisher = original_pub  # type: ignore[assignment]
        EventWorker.start = original_start  # type: ignore[method-assign]
    assert pub.closed == 1


@pytest.mark.parametrize("error", [RuntimeError("start fail"), KeyboardInterrupt("start fail")])
def test_startup_error_survives_publisher_close_failure(
    tmp_path, feature_config: FeatureConfig, error: BaseException
):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pub = _Pub(PublishError("close failed"))

    from cicerone.events.worker import EventWorker
    from cicerone.serve import bootstrap_events as bootstrap

    original_pub = bootstrap.build_publisher
    original_start = EventWorker.start

    def _boom(self) -> None:
        raise error

    bootstrap.build_publisher = lambda _settings: pub  # type: ignore[assignment]
    EventWorker.start = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(type(error), match="start fail"):
            start_events_runtime(
                make_settings(
                    output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                    events=EventsSettings(
                        enabled=True,
                        kind="webhook",
                        incremental=EventsIncrementalSettings(
                            batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                        ),
                    ),
                ),
                feature_config=feature_config,
                reader=FakeReader(pd.DataFrame()),
            )
    finally:
        bootstrap.build_publisher = original_pub  # type: ignore[assignment]
        EventWorker.start = original_start  # type: ignore[method-assign]
    assert pub.closed == 1


def test_startup_error_is_chained_to_a_worker_stop_failure(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    stopped = {"n": 0}

    from cicerone.events.worker import EventWorker

    original_start = EventWorker.start
    original_stop = EventWorker.stop

    def _boom_start(self) -> None:
        raise RuntimeError("start fail")

    def _boom_stop(self, *, join_timeout_seconds: float = 5.0) -> bool:
        del join_timeout_seconds
        stopped["n"] += 1
        raise RuntimeError("stop fail")

    EventWorker.start = _boom_start  # type: ignore[method-assign]
    EventWorker.stop = _boom_stop  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="stop fail") as caught:
            start_events_runtime(
                make_settings(
                    output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                    events=EventsSettings(
                        enabled=True,
                        kind="webhook",
                        incremental=EventsIncrementalSettings(
                            batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                        ),
                    ),
                ),
                feature_config=feature_config,
                reader=FakeReader(pd.DataFrame()),
            )
    finally:
        EventWorker.start = original_start  # type: ignore[method-assign]
        EventWorker.stop = original_stop  # type: ignore[method-assign]
    assert stopped["n"] == 1
    assert str(caught.value.__context__) == "start fail"


def test_unexpected_publisher_close_error_is_chained_to_the_worker_stop_error():
    worker = SimpleNamespace(stop=raising(RuntimeError("stop fail")))
    runtime = EventsRuntime(webhook_source=None, worker=worker, publisher=_Pub(TypeError("close bug")))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="close bug") as caught:
        runtime.stop()
    assert str(caught.value.__context__) == "stop fail"


def test_publisher_close_does_not_replace_worker_stop_error(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    pub = _Pub(PublishError("close failed"))

    from cicerone.serve import bootstrap_events as bootstrap

    original = bootstrap.build_publisher
    bootstrap.build_publisher = lambda _settings: pub  # type: ignore[assignment]
    try:
        runtime = start_events_runtime(
            make_settings(
                output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
                events=EventsSettings(
                    enabled=True,
                    kind="webhook",
                    incremental=EventsIncrementalSettings(
                        batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                    ),
                ),
            ),
            feature_config=feature_config,
            reader=FakeReader(pd.DataFrame()),
        )
        assert runtime.worker is not None
        real_stop = runtime.worker.stop

        def _boom_stop(**_kwargs: object) -> bool:
            raise RuntimeError("stop fail")

        runtime.worker.stop = _boom_stop  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="stop fail"):
                runtime.stop()
            assert pub.closed == 1
            assert runtime.publisher is None
        finally:
            runtime.worker.stop = real_stop  # type: ignore[method-assign]
            runtime.worker.stop()
    finally:
        bootstrap.build_publisher = original  # type: ignore[assignment]


def test_start_events_runtime_without_feature_config(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)

    runtime = start_events_runtime(
        make_settings(
            output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
            events=EventsSettings(
                enabled=True,
                kind="webhook",
                incremental=EventsIncrementalSettings(
                    batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
                ),
            ),
        ),
        feature_config=None,
        reader=FakeReader(pd.DataFrame()),
    )
    assert runtime.worker is not None
    runtime.stop()


def _experiment_settings(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    return make_settings(
        output=IOSettings(kind="dataset", options={"storage_backend": "local", "path": str(out)}),
        events=EventsSettings(
            enabled=True,
            kind="webhook",
            incremental=EventsIncrementalSettings(
                batch_size=1, batch_window_seconds=60.0, poll_interval_seconds=0.05
            ),
        ),
        experiment=ExperimentSettings(
            enabled=True,
            id="exp-1",
            variants=(
                VariantSettings(name="control", traffic=0.5),
                VariantSettings(name="treatment", traffic=0.5),
            ),
        ),
    )


def test_assign_incremental_variant_caches_promote_read_and_follows_live_winner(
    tmp_path, monkeypatch, refresh_clock
):
    settings = _experiment_settings(tmp_path)
    store = ExperimentStore(settings.output)
    store.write_state(experiment_state("exp-1", promoted_variant="treatment"))
    reads = {"n": 0}
    original = ExperimentStore.assignment_overlay

    def counting(self, experiment_id: str):
        reads["n"] += 1
        return original(self, experiment_id)

    monkeypatch.setattr(ExperimentStore, "assignment_overlay", counting)
    assigned = _assign_incremental_variant(settings)
    assert assigned is not None
    assert assigned("u1") == "treatment"
    assert assigned("u2") == "treatment"
    assert reads["n"] == 1
    store.write_state(experiment_state("exp-1", promoted_variant="control"))
    assert assigned("u1") == "treatment"
    refresh_clock.now += DEFAULT_EVENTS_RETRAIN_PROBE_TTL_SECONDS
    assert assigned("u1") == "control"
    assert assigned("u2") == "control"
    assert reads["n"] == 2


def test_assign_incremental_variant_hashes_config_names_without_pair(tmp_path):
    settings = _experiment_settings(tmp_path)
    settings = make_settings(
        output=settings.output,
        events=settings.events,
        experiment=ExperimentSettings(
            enabled=True,
            id="exp-1",
            allocation=ALLOCATION_THOMPSON,
            variants=(
                VariantSettings(name="control", traffic=0.5),
                VariantSettings(name="treatment", traffic=0.5),
            ),
        ),
        track=TrackSettings(enabled=True),
    )
    assigned = _assign_incremental_variant(settings)
    assert assigned is not None
    seen = {assigned(f"u{i}") for i in range(40)}
    assert seen == {"control", "treatment"}


def test_start_events_runtime_assign_variant_caches_winner_within_ttl(tmp_path, feature_config):
    settings = _experiment_settings(tmp_path)
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "i0", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(Path(settings.output.options["path"]) / "recommendations.parquet", index=False)
    ExperimentStore(settings.output).write_state(experiment_state("exp-1", promoted_variant="treatment"))

    runtime = start_events_runtime(
        settings,
        feature_config=feature_config,
        reader=FakeReader(pd.DataFrame()),
    )
    assert runtime.worker is not None
    assigned = runtime.worker._updater._assign_variant
    assert assigned is not None
    assert assigned("u1") == "treatment"
    ExperimentStore(settings.output).write_state(experiment_state("exp-1", promoted_variant="control"))
    assert assigned("u1") == "treatment"
    runtime.stop()


@pytest.mark.parametrize("extra", [{}, {"close": "not callable"}])
def test_registered_custom_source_needs_only_the_required_members(
    tmp_path, feature_config: FeatureConfig, monkeypatch, extra
):
    """A source registered from user code: duck-typed, optional members missing or not callable."""
    monkeypatch.setattr(registry, "_EVENT_SOURCES", dict(registry._EVENT_SOURCES))
    acked: list[str] = []

    class CustomSource:
        heartbeat = "not callable"

        def __init__(self, options) -> None:  # type: ignore[no-untyped-def]
            self.pending = [normalize_event(event_payload(item_id=options["item"]))]

        def connect(self) -> None:
            return None

        def poll(self, max_events: int = 100):  # type: ignore[no-untyped-def]
            events, self.pending = self.pending[:max_events], self.pending[max_events:]
            return events

        def ack(self, event_ids):  # type: ignore[no-untyped-def]
            acked.extend(event_ids)
            return list(event_ids)

        def nack(self, events):  # type: ignore[no-untyped-def]
            return list(events)

        def health(self) -> EventSourceHealth:
            return EventSourceHealth(connected=True)

    for name, value in extra.items():
        setattr(CustomSource, name, value)
    registry.register_event_source("custom", CustomSource)
    events = load_events_settings(
        {
            "enabled": True,
            "kind": "custom",
            "options": {"item": "i9"},
            "incremental": {"batch_size": 1, "poll_interval_seconds": 0.05},
        },
        mode="serve",
        serve_auth_token="token",
    )
    out = tmp_path / "out"
    out.mkdir()
    runtime = start_events_runtime(
        make_settings(output=local_output(out), events=events),
        feature_config=feature_config,
        reader=FakeReader(pd.DataFrame()),
    )
    try:
        assert wait_until(lambda: acked == ["e1"])
    finally:
        runtime.stop()
    stored = pd.read_parquet(out / "recommendations.parquet")
    assert stored.loc[stored["user_id"] == "u1", "item_id"].tolist() == ["i9"]
