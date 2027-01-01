from __future__ import annotations

import inspect
import json
import traceback

import pandas as pd
import pytest
from support.events import dataset_updater, event_payload
from support.fake_kafka import FakeProducer, install_fake_kafka
from support.fake_rabbitmq import FakeChannel, FakeConnection, install_fake_rabbitmq
from support.fakes import FakePublisher, hide_module, raising
from support.settings import local_output

from cicerone.config import ConfigError, PublishSettings, make_settings
from cicerone.events.errors import AMQPError, KafkaException
from cicerone.events.normalize import normalize_event
from cicerone.events.rabbitmq import RabbitMQEventSource
from cicerone.events.store import load_recommendations_frame
from cicerone.events.updater import IncrementalUpdater
from cicerone.feature_config import FeatureConfig
from cicerone.io.factory import build_output_sink
from cicerone.publish.base import PublishError, publish_recommendations
from cicerone.publish.factory import build_publisher
from cicerone.publish.kafka import KafkaPublisher, validate_kafka_publish_options
from cicerone.publish.payload import user_recommendation_messages
from cicerone.publish.rabbitmq import RabbitMQPublisher, validate_rabbitmq_publish_options
from cicerone.publish.sidecar import log_sidecar_generation_skip, sidecar_generation_current


def _recs_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"user_id": "u1", "item_id": "i1", "rank": 1, "score": 0.9, "source": "popular"},
            {"user_id": "u1", "item_id": "i2", "rank": 2, "score": 0.8, "source": "latest"},
            {"user_id": "u2", "item_id": "i1", "rank": 1, "score": 0.7, "source": "popular"},
        ]
    )


def test_user_recommendation_messages_one_per_user():
    messages = user_recommendation_messages(_recs_frame())
    assert [user_id for user_id, _body, _message_id in messages] == ["u1", "u2"]
    first = json.loads(messages[0][1])
    assert first["user_id"] == "u1"
    assert first["message_id"] == messages[0][2]
    assert first["message_id"] == user_recommendation_messages(_recs_frame())[0][2]
    assert len(first["recommendations"]) == 2
    assert first["recommendations"][0]["item_id"] == "i1"
    assert b"message_id" not in repr(vars(messages)).encode()


def test_user_recommendation_messages_empty():
    assert list(user_recommendation_messages(pd.DataFrame())) == []
    assert list(user_recommendation_messages(pd.DataFrame({"item_id": ["i1"]}))) == []


def test_publish_recommendations_wraps_typeerror() -> None:
    calls: list[tuple[pd.DataFrame, object]] = []

    class _RaisingPublisher:
        def connect(self) -> None:
            return None

        def publish(self, df: pd.DataFrame, *, user_ids=None) -> None:
            calls.append((df, user_ids))
            raise TypeError("payload invalid after send")

        def close(self) -> None:
            return None

    frame = _recs_frame()
    with pytest.raises(PublishError, match="payload invalid after send") as raised:
        publish_recommendations(_RaisingPublisher(), frame, user_ids=["u1", "u2"])
    assert isinstance(raised.value.__cause__, TypeError)
    assert len(calls) == 1
    published, user_ids = calls[0]
    assert published is frame
    assert user_ids == ["u1", "u2"]


def test_user_recommendation_messages_user_ids_emit_empty_lists():
    messages = user_recommendation_messages(pd.DataFrame(), user_ids=["u1", "u2"])
    assert [user_id for user_id, _body, _message_id in messages] == ["u1", "u2"]
    for user_id, body, message_id in messages:
        payload = json.loads(body)
        assert payload["user_id"] == user_id
        assert payload["recommendations"] == []
        assert payload["message_id"] == message_id


def test_user_recommendation_messages_rejects_nan():
    frame = pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": float("nan"), "source": "popular"}]
    )
    with pytest.raises(ValueError, match="not JSON compliant"):
        list(user_recommendation_messages(frame))


def test_user_recommendation_messages_rejects_numpy_nan():
    import numpy as np

    frame = pd.DataFrame(
        [{"user_id": "u1", "item_id": "i1", "rank": 1, "score": np.float64("nan"), "source": "popular"}]
    )
    frame["score"] = frame["score"].astype(object)
    frame.at[0, "score"] = np.float64("nan")
    with pytest.raises(ValueError, match="not JSON compliant"):
        list(user_recommendation_messages(frame))


def test_user_recommendation_messages_encodes_optional_missing_as_null():
    frame = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "item_id": "i1",
                "rank": 1,
                "score": 0.9,
                "source": "popular",
                "reasons": pd.NA,
                "variant": pd.NaT,
            }
        ]
    )
    _user_id, body, _message_id = user_recommendation_messages(frame)[0]
    rec = json.loads(body)["recommendations"][0]
    assert rec["reasons"] is None
    assert rec["variant"] is None


def test_user_recommendation_messages_keeps_reasons_and_variant():
    frame = pd.DataFrame(
        [
            {
                "user_id": "u1",
                "item_id": "i1",
                "rank": 1,
                "score": 0.9,
                "source": "popular",
                "reasons": "popular",
                "variant": "control",
            }
        ]
    )
    _user_id, body, _message_id = user_recommendation_messages(frame)[0]
    rec = json.loads(body)["recommendations"][0]
    assert rec["reasons"] == "popular"
    assert rec["variant"] == "control"


def test_build_publisher_rejects_unknown_kind():
    with pytest.raises(ConfigError, match=r"publish.kind must be one of \['kafka', 'rabbitmq'\], got 'sqs'"):
        build_publisher(PublishSettings(enabled=True, kind="sqs"))


def test_validate_kafka_publish_options():
    with pytest.raises(ConfigError, match="bootstrap_servers"):
        validate_kafka_publish_options({"topic": "t"})
    with pytest.raises(ConfigError, match="topic"):
        validate_kafka_publish_options({"bootstrap_servers": "h:9092"})
    with pytest.raises(ConfigError, match="timeout_seconds"):
        validate_kafka_publish_options({"bootstrap_servers": "h:9092", "topic": "t", "timeout_seconds": 0})
    with pytest.raises(ConfigError, match="timeout_seconds"):
        validate_kafka_publish_options(
            {"bootstrap_servers": "h:9092", "topic": "t", "timeout_seconds": 1e308}
        )
    with pytest.raises(ConfigError, match="timeout_seconds"):
        validate_kafka_publish_options(
            {"bootstrap_servers": "h:9092", "topic": "t", "timeout_seconds": 0.005}
        )


def test_validate_rabbitmq_publish_options():
    with pytest.raises(ConfigError, match="amqp_url"):
        validate_rabbitmq_publish_options({"queue": "q"})
    with pytest.raises(ConfigError, match="queue"):
        validate_rabbitmq_publish_options({"amqp_url": "amqp://localhost/"})
    with pytest.raises(ConfigError, match="timeout_seconds"):
        validate_rabbitmq_publish_options(
            {"amqp_url": "amqp://localhost/", "queue": "q", "timeout_seconds": 0}
        )
    with pytest.raises(ConfigError, match="timeout_seconds"):
        validate_rabbitmq_publish_options(
            {"amqp_url": "amqp://localhost/", "queue": "q", "timeout_seconds": 1e308}
        )
    validate_rabbitmq_publish_options({"amqp_url": "amqp://localhost/", "exchange": "recs"})


def test_kafka_publisher_emits_per_user(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()
    publisher.publish(_recs_frame())
    keys = [key.decode() if isinstance(key, bytes) else key for _, key, _ in broker.produced]
    assert keys == ["u1", "u2"]
    body = json.loads(broker.produced[0][2])
    assert body["user_id"] == "u1"
    publisher.close()


def test_kafka_publisher_serves_delivery_callbacks_per_message(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()
    publisher.publish(_recs_frame())
    assert broker.poll_calls == [0, 0]


def test_kafka_publisher_uses_timeout_seconds(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher(
        {"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs", "timeout_seconds": 4}
    )
    publisher.connect()
    assert publisher._producer.config["socket.timeout.ms"] == 4000
    assert publisher._producer.config["request.timeout.ms"] == 4000
    assert publisher._producer.config["enable.idempotence"] is True
    assert publisher._producer.config["acks"] == "all"
    assert broker.list_topics_timeouts[-1] == 4.0
    publisher.publish(pd.DataFrame())
    assert broker.flush_calls[-1] == 4.0
    publisher.close()


@pytest.mark.parametrize("error", [AttributeError, SyntaxError, TypeError, ValueError])
@pytest.mark.parametrize(
    ("backend", "prefix"), [(RabbitMQPublisher, "publish"), (RabbitMQEventSource, "events")]
)
def test_rabbitmq_bad_amqp_url_is_a_config_error_without_the_url(monkeypatch, backend, prefix, error):
    url = "amqp://u:secret@h/?tcp_options=5"
    install_fake_rabbitmq(monkeypatch).url_error = error(url)
    with pytest.raises(ConfigError, match=rf"{prefix}\.options\.amqp_url is not a valid AMQP URL") as caught:
        backend({"amqp_url": url, "queue": "q"}).connect()
    shown = "".join(traceback.format_exception(caught.value))
    assert "secret" not in shown
    assert "tcp_options" not in shown


def test_rabbitmq_publisher_applies_timeouts(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q", "timeout_seconds": 2.5})
    publisher.connect()
    params = broker.last_url_params
    assert params is not None
    assert params.socket_timeout == 2.5
    assert params.blocked_connection_timeout == 2.5
    assert params.stack_timeout == 2.5
    publisher.close()


def test_kafka_publisher_flush_timeout(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()
    publisher._producer.flush_remaining = 2
    with pytest.raises(RuntimeError, match="timed out"):
        publisher.publish(_recs_frame())


def test_rabbitmq_publisher_close_tolerates_failure(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    publisher.connect()

    def _boom() -> None:
        raise RuntimeError("close fail")

    broker.connection.channel_obj.close = _boom  # type: ignore[method-assign]
    broker.connection.close = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="close fail"):
        publisher.close()


def test_rabbitmq_publisher_close_runtime_error_still_closes_connection(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    publisher.connect()

    def _boom() -> None:
        raise RuntimeError("close fail")

    broker.connection.channel_obj.close = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="close fail"):
        publisher.close()
    assert broker.connection.closed is True


def test_rabbitmq_publisher_close_channel_error_wins_over_connection_close_error(monkeypatch, caplog):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    publisher.connect()
    broker.connection.channel_obj.close = raising(TypeError("channel close bug"))  # type: ignore[method-assign]
    broker.connection.close = raising(ValueError("connection close bug"))  # type: ignore[method-assign]
    with pytest.raises(TypeError, match="channel close bug"):
        publisher.close()
    assert broker.connection.close.calls == 1
    assert "Failed to close RabbitMQ connection after a channel close error" in caplog.text


def test_rabbitmq_publisher_close_wraps_os_error(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    publisher.connect()

    def _boom() -> None:
        raise OSError("close fail")

    broker.connection.channel_obj.close = _boom  # type: ignore[method-assign]
    broker.connection.close = _boom  # type: ignore[method-assign]
    with pytest.raises(PublishError, match="close fail"):
        publisher.close()


def test_build_publisher_disabled():
    settings = make_settings()
    assert settings.publish.enabled is False
    assert build_publisher(settings.publish) is None
    assert build_publisher(PublishSettings()) is None


def test_build_publisher_kafka(monkeypatch):
    install_fake_kafka(monkeypatch)
    settings = make_settings(
        publish=PublishSettings(
            enabled=True,
            kind="kafka",
            options={"bootstrap_servers": "localhost:9092", "topic": "recs"},
        )
    )
    publisher = build_publisher(settings.publish)
    assert publisher is not None
    assert publisher._producer is None
    publisher.connect()
    assert publisher._producer is not None
    publisher.close()


_PUBLISH_OPTIONS = {
    "kafka": {"bootstrap_servers": "localhost:9092", "topic": "recs"},
    "rabbitmq": {"amqp_url": "amqp://localhost/", "queue": "recs"},
}


@pytest.mark.parametrize("kind", sorted(_PUBLISH_OPTIONS))
def test_every_built_publisher_accepts_user_ids(kind):
    publisher = build_publisher(PublishSettings(enabled=True, kind=kind, options=_PUBLISH_OPTIONS[kind]))
    assert publisher is not None
    param = inspect.signature(publisher.publish).parameters["user_ids"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


def test_missing_kafka_extra(monkeypatch):
    hide_module(monkeypatch, "confluent_kafka")
    publisher = build_publisher(
        PublishSettings(enabled=True, kind="kafka", options={"bootstrap_servers": "h:9092", "topic": "t"})
    )
    with pytest.raises(ConfigError, match=r"cicerone-recommender\[kafka\]"):
        publisher.connect()


def test_missing_rabbitmq_extra(monkeypatch):
    hide_module(monkeypatch, "pika")
    publisher = build_publisher(
        PublishSettings(
            enabled=True, kind="rabbitmq", options={"amqp_url": "amqp://localhost/", "queue": "q"}
        )
    )
    with pytest.raises(ConfigError, match=r"cicerone-recommender\[rabbitmq\]"):
        publisher.connect()


def test_updater_publishes_after_replace(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "old", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    settings = make_settings(
        output=local_output(out),
        top_k=5,
    )
    publisher = FakePublisher()
    updater = IncrementalUpdater(
        sink=build_output_sink(settings.output),
        output_settings=settings.output,
        feature_config=feature_config,
        top_k=5,
        publisher=publisher,
    )
    events = [normalize_event(event_payload(user_id="u1", item_id="i9", event_id="n1"))]
    assert updater.apply(events) == 1
    assert len(publisher.published) == 1
    assert "u1" in set(publisher.published[0]["user_id"].astype(str))


def test_updater_does_not_nack_after_publish_typeerror(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "old", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    settings = make_settings(
        output=local_output(out),
        top_k=5,
    )
    calls: list[object] = []

    class _Pub:
        def connect(self) -> None:
            return None

        def publish(self, df: pd.DataFrame, *, user_ids=None) -> None:
            calls.append((df.copy(), user_ids))
            raise TypeError("payload invalid after send")

        def close(self) -> None:
            return None

    updater = IncrementalUpdater(
        sink=build_output_sink(settings.output),
        output_settings=settings.output,
        feature_config=feature_config,
        top_k=5,
        publisher=_Pub(),
    )
    events = [normalize_event(event_payload(user_id="u1", item_id="i9", event_id="n1"))]
    assert updater.apply(events) == 1
    assert len(calls) == 1
    written = load_recommendations_frame(settings.output)
    assert "i9" in set(written[written["user_id"] == "u1"]["item_id"].astype(str))


def test_updater_does_not_nack_after_sidecar_connect_type_error(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "old", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    settings = make_settings(
        output=local_output(out),
        top_k=5,
    )
    publisher = FakePublisher(connect_error=TypeError("connect bug"))
    updater = IncrementalUpdater(
        sink=build_output_sink(settings.output),
        output_settings=settings.output,
        feature_config=feature_config,
        top_k=5,
        publisher=publisher,
    )
    events = [normalize_event(event_payload(user_id="u1", item_id="i9", event_id="n1"))]
    assert updater.apply(events) == 1
    assert publisher.published == []
    written = load_recommendations_frame(settings.output)
    assert "i9" in set(written[written["user_id"] == "u1"]["item_id"].astype(str))


def test_a_bad_amqp_url_does_not_fail_an_incremental_write(
    tmp_path, monkeypatch, feature_config: FeatureConfig
):
    install_fake_rabbitmq(monkeypatch).url_error = SyntaxError("bad option")
    publisher = RabbitMQPublisher({"amqp_url": "amqp://h/?tcp_options=[", "queue": "q"})
    _settings, _sink, updater = dataset_updater(tmp_path, feature_config, publisher=publisher)
    assert updater.apply([normalize_event(event_payload())]) == 1
    assert updater.last_publish_failed


def test_kafka_publisher_not_connected():
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    with pytest.raises(RuntimeError, match="not connected"):
        publisher.publish(_recs_frame())
    publisher.close()


def test_rabbitmq_publisher_not_connected():
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    with pytest.raises(RuntimeError, match="not connected"):
        publisher.publish(_recs_frame())


def test_rabbitmq_publisher_exchange(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher(
        {
            "amqp_url": "amqp://guest:guest@localhost:5672/",
            "exchange": "recs",
            "routing_key": "recommendations",
        }
    )
    publisher.connect()
    publisher.publish(_recs_frame())
    assert broker.published[0][0] == "recs"
    assert broker.published[0][1] == "recommendations"
    publisher.close()


def test_rabbitmq_publisher_queue_uses_queue_as_routing_key(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    publisher.publish(_recs_frame())
    assert [key for _exchange, key, _body in broker.published] == ["recs", "recs"]
    publisher.close()


def test_rabbitmq_publisher_exchange_empty_routing_key(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "exchange": "recs"})
    publisher.connect()
    publisher.publish(_recs_frame())
    assert [(exchange, key) for exchange, key, _body in broker.published] == [
        ("recs", ""),
        ("recs", ""),
    ]
    publisher.close()


def test_kafka_publisher_connect_failure(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    broker.list_topics_error = KafkaException("down")
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t", "timeout_seconds": 2})
    with pytest.raises(ConfigError, match="unreachable"):
        publisher.connect()
    assert broker.flush_calls == [2.0]


def test_kafka_publisher_connect_unexpected_error_propagates(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    broker.list_topics_error = RuntimeError("bug")
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    with pytest.raises(RuntimeError, match="bug"):
        publisher.connect()
    assert broker.flush_calls == [10.0]


def test_kafka_publisher_connect_flush_failure_keeps_original_error(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    broker.list_topics_error = KafkaException("down")

    def _boom(self, timeout=None):  # type: ignore[no-untyped-def]
        self.broker.flush_calls.append(timeout)
        raise RuntimeError("flush bug")

    monkeypatch.setattr(FakeProducer, "flush", _boom)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t", "timeout_seconds": 2})
    with pytest.raises(ConfigError, match="unreachable"):
        publisher.connect()
    assert broker.flush_calls == [2.0]


def test_kafka_publisher_producer_constructor_failure(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    broker.producer_error = KafkaException("bad client")
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    with pytest.raises(ConfigError, match="unreachable"):
        publisher.connect()
    assert broker.flush_calls == []


def test_kafka_publisher_producer_constructor_unexpected_error_propagates(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    broker.producer_error = RuntimeError("bad client")
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    with pytest.raises(RuntimeError, match="bad client"):
        publisher.connect()
    assert broker.flush_calls == []


def test_rabbitmq_publisher_connect_failure(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    broker.connect_error = AMQPError("down")
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    with pytest.raises(ConfigError, match="unreachable"):
        publisher.connect()


def test_rabbitmq_publisher_connect_unexpected_error_propagates(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    broker.connect_error = RuntimeError("bug")
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    with pytest.raises(RuntimeError, match="bug"):
        publisher.connect()


def test_rabbitmq_publisher_closes_connection_when_declare_fails(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    broker.queue_declare_error = AMQPError("no queue")
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    with pytest.raises(ConfigError, match="unreachable"):
        publisher.connect()
    assert broker.connection.closed is True


def test_rabbitmq_publisher_declare_unexpected_error_propagates(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    broker.queue_declare_error = RuntimeError("bug")
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    with pytest.raises(RuntimeError, match="bug"):
        publisher.connect()
    assert broker.connection.closed is True


def test_rabbitmq_publisher_connect_close_failure_keeps_original_error(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    broker.queue_declare_error = AMQPError("no queue")

    def _boom(self) -> None:
        del self
        raise RuntimeError("close bug")

    monkeypatch.setattr(FakeConnection, "close", _boom)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    with pytest.raises(ConfigError, match="no queue"):
        publisher.connect()


def test_build_publisher_unknown_kind():
    with pytest.raises(ConfigError, match="publish.kind"):
        build_publisher(PublishSettings(enabled=True, kind="sns"))


def test_kafka_publisher_close_flush_failure(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    publisher.connect()

    def _boom(_timeout=None):
        raise RuntimeError("flush fail")

    publisher._producer.flush = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="flush fail"):
        publisher.close()


def test_kafka_publisher_close_wraps_client_error(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    publisher.connect()

    def _boom(_timeout=None):
        raise KafkaException("flush fail")

    publisher._producer.flush = _boom  # type: ignore[method-assign]
    with pytest.raises(PublishError, match="flush fail"):
        publisher.close()


def test_kafka_publisher_close_os_error_propagates(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    publisher.connect()

    def _boom(_timeout=None):
        raise OSError("flush fail")

    publisher._producer.flush = _boom  # type: ignore[method-assign]
    with pytest.raises(OSError, match="flush fail") as caught:
        publisher.close()
    assert not isinstance(caught.value, PublishError)


def test_kafka_publisher_close_reraises_runtime_error_subclass(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    publisher.connect()

    class _FlushBug(RuntimeError):
        pass

    def _boom(_timeout=None):
        raise _FlushBug("flush fail")

    publisher._producer.flush = _boom  # type: ignore[method-assign]
    with pytest.raises(_FlushBug, match="flush fail"):
        publisher.close()


def test_publish_empty_frame_is_noop(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    publisher.connect()
    publisher.publish(pd.DataFrame())
    assert broker.produced == []
    publisher.close()


def test_kafka_publisher_user_ids_emit_empty_lists(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "t"})
    publisher.connect()
    publisher.publish(pd.DataFrame(), user_ids=["u1"])
    assert len(broker.produced) == 1
    _topic, key, value = broker.produced[0]
    assert key == b"u1"
    payload = json.loads(value)
    assert payload["user_id"] == "u1"
    assert payload["recommendations"] == []
    publisher.close()


def test_updater_publish_failure_does_not_unsucceed(tmp_path, feature_config: FeatureConfig):
    out = tmp_path / "out"
    out.mkdir()
    pd.DataFrame(
        [{"user_id": "u1", "item_id": "old", "rank": 1, "score": 1.0, "source": "personalized"}]
    ).to_parquet(out / "recommendations.parquet", index=False)
    settings = make_settings(
        output=local_output(out),
        top_k=5,
    )
    publisher = FakePublisher(
        publish_error=PublishError("broker down"),
        close_error=AssertionError("close should not run"),
    )
    updater = IncrementalUpdater(
        sink=build_output_sink(settings.output),
        output_settings=settings.output,
        feature_config=feature_config,
        top_k=5,
        publisher=publisher,
    )
    events = [normalize_event(event_payload(user_id="u1", item_id="i9", event_id="n1"))]
    assert updater.apply(events) == 1
    assert publisher.publish_attempts == 1


def test_kafka_publisher_fails_on_delivery_error(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    broker.delivery_error = "broker reject"
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()
    with pytest.raises(PublishError, match="delivery failed"):
        publisher.publish(_recs_frame())
    publisher.close()


def test_kafka_publisher_produce_error_is_publish_error(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()

    def _boom(*_args, **_kwargs):
        raise BufferError("queue full")

    publisher._producer.produce = _boom  # type: ignore[method-assign]
    with pytest.raises(PublishError, match="queue full"):
        publisher.publish(_recs_frame())
    publisher.close()


def test_kafka_publisher_flush_error_is_publish_error(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()

    def _boom(_timeout=None):
        raise KafkaException("flush fail")

    publisher._producer.flush = _boom  # type: ignore[method-assign]
    with pytest.raises(PublishError, match="flush fail"):
        publisher.publish(_recs_frame())
    with pytest.raises(PublishError, match="flush fail"):
        publisher.close()


def test_kafka_publisher_flush_bug_after_produce_propagates(monkeypatch):
    broker = install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()

    def _boom(_timeout=None):
        raise RuntimeError("flush bug")

    publisher._producer.flush = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="flush bug") as caught:
        publisher.publish(_recs_frame())
    assert not isinstance(caught.value, PublishError)
    assert len(broker.produced) == 2


def test_kafka_publisher_produce_unexpected_error_propagates(monkeypatch):
    install_fake_kafka(monkeypatch)
    publisher = KafkaPublisher({"bootstrap_servers": "localhost:9092", "topic": "cicerone.recs"})
    publisher.connect()

    def _boom(*_args, **_kwargs):
        raise RuntimeError("produce bug")

    publisher._producer.produce = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="produce bug"):
        publisher.publish(_recs_frame())


def test_rabbitmq_publisher_recovers_after_channel_error(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None
    assert channel.confirm_delivery_calls == 1
    calls = {"n": 0}
    original = channel.basic_publish

    def boom(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise AMQPError("channel closed")
        return original(*args, **kwargs)

    channel.basic_publish = boom  # type: ignore[method-assign]
    publisher.publish(_recs_frame())
    assert [key for _exchange, key, _body in broker.published] == ["recs", "recs"]
    assert all(getattr(item, "message_id", None) for item in broker.publish_properties)
    publisher.close()


def test_rabbitmq_publisher_retries_unsent_users_only(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None
    calls = {"n": 0}
    original = channel.basic_publish

    def boom(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise AMQPError("channel closed")
        return original(*args, **kwargs)

    channel.basic_publish = boom  # type: ignore[method-assign]
    publisher.publish(_recs_frame())
    users = [json.loads(body)["user_id"] for _exchange, _key, body in broker.published]
    assert users == ["u1", "u2"]
    publisher.close()


def test_rabbitmq_publisher_second_failure_is_publish_error(monkeypatch):
    install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()

    def boom(self, *args, **kwargs):
        del self, args, kwargs
        raise AMQPError("channel closed")

    monkeypatch.setattr(FakeChannel, "basic_publish", boom)
    with pytest.raises(PublishError, match="channel closed"):
        publisher.publish(_recs_frame())
    publisher.close()


def test_rabbitmq_publisher_reconnects_after_failed_recover(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None

    def boom(*args, **kwargs):
        broker.connect_error = AMQPError("down")
        raise AMQPError("channel closed")

    channel.basic_publish = boom  # type: ignore[method-assign]
    with pytest.raises(PublishError, match="unreachable or setup failed"):
        publisher.publish(_recs_frame())
    assert publisher._channel is None
    broker.connect_error = None
    publisher.publish(_recs_frame())
    users = [json.loads(body)["user_id"] for _exchange, _key, body in broker.published]
    assert users == ["u1", "u2"]
    publisher.close()


def test_rabbitmq_publisher_recover_runtime_error_is_not_publish_error(monkeypatch):
    install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None

    def boom_publish(*args, **kwargs):
        del args, kwargs
        raise AMQPError("channel closed")

    def boom_close() -> None:
        raise RuntimeError("close bug")

    channel.basic_publish = boom_publish  # type: ignore[method-assign]
    channel.close = boom_close  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="close bug"):
        publisher.publish(_recs_frame())
    publisher.close()


def test_rabbitmq_publisher_publish_unexpected_error_propagates(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None

    def boom(*_args, **_kwargs):
        raise RuntimeError("publish bug")

    channel.basic_publish = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="publish bug"):
        publisher.publish(_recs_frame())
    assert broker.published == []
    assert publisher._channel is channel


def test_rabbitmq_publisher_type_error_after_partial_send_propagates_without_retry(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None
    calls = {"n": 0}
    original = channel.basic_publish

    def boom(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise TypeError("publish bug")
        return original(*args, **kwargs)

    channel.basic_publish = boom  # type: ignore[method-assign]
    with pytest.raises(TypeError, match="publish bug"):
        publisher.publish(_recs_frame())
    users = [json.loads(body)["user_id"] for _exchange, _key, body in broker.published]
    assert users == ["u1"]
    assert calls["n"] == 2
    assert publisher._channel is channel


def test_rabbitmq_publisher_recover_failure_after_confirm_raises_publish_error(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None
    calls = {"n": 0}
    original = channel.basic_publish

    def boom(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return original(*args, **kwargs)
        broker.connect_error = AMQPError("down")
        raise AMQPError("channel closed")

    channel.basic_publish = boom  # type: ignore[method-assign]
    with pytest.raises(PublishError, match="unreachable or setup failed"):
        publisher.publish(_recs_frame())
    users = [json.loads(body)["user_id"] for _exchange, _key, body in broker.published]
    assert users == ["u1"]
    assert publisher._channel is None


def test_rabbitmq_publisher_unexpected_recover_failure_after_partial_send_propagates(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    channel = publisher._channel
    assert channel is not None
    calls = {"n": 0}
    original = channel.basic_publish

    def boom(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return original(*args, **kwargs)
        raise AMQPError("channel closed")

    def boom_close() -> None:
        raise RuntimeError("close bug")

    channel.basic_publish = boom  # type: ignore[method-assign]
    channel.close = boom_close  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="close bug") as caught:
        publisher.publish(_recs_frame())
    assert not isinstance(caught.value, PublishError)
    users = [json.loads(body)["user_id"] for _exchange, _key, body in broker.published]
    assert users == ["u1"]
    assert broker.connection.closed is True


def test_rabbitmq_publisher_retry_unexpected_error_propagates(monkeypatch):
    install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "recs"})
    publisher.connect()
    calls = {"n": 0}

    def boom(self, *args, **kwargs):
        del self, args, kwargs
        calls["n"] += 1
        if calls["n"] == 1:
            raise AMQPError("channel closed")
        raise RuntimeError("publish bug")

    monkeypatch.setattr(FakeChannel, "basic_publish", boom)
    with pytest.raises(RuntimeError, match="publish bug"):
        publisher.publish(_recs_frame())


def test_rabbitmq_publisher_close_propagates_unexpected_error(monkeypatch):
    broker = install_fake_rabbitmq(monkeypatch)
    publisher = RabbitMQPublisher({"amqp_url": "amqp://localhost/", "queue": "q"})
    publisher.connect()

    def _boom() -> None:
        raise ValueError("close bug")

    broker.connection.channel_obj.close = _boom  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="close bug"):
        publisher.close()
    assert broker.connection.closed is True


def test_sidecar_generation_current_matches_latest_manifest(tmp_path):
    generated_at = "2026-09-17T12:00:00+00:00"
    (tmp_path / "manifest.json").write_text(json.dumps({"generated_at": generated_at}))
    settings = local_output(tmp_path)
    assert sidecar_generation_current(settings, generated_at) is True
    assert sidecar_generation_current(settings, "2099-01-01T00:00:00+00:00") is False


def test_sidecar_generation_current_none_when_manifest_missing(tmp_path):
    settings = local_output(tmp_path)
    assert sidecar_generation_current(settings, "2026-09-17T12:00:00+00:00") is None


def test_sidecar_generation_current_none_when_manifest_unreadable(tmp_path, caplog):
    (tmp_path / "manifest.json").write_text("not-json")
    settings = local_output(tmp_path)
    with caplog.at_level("ERROR", logger="cicerone.publish.sidecar"):
        assert sidecar_generation_current(settings, "2026-09-17T12:00:00+00:00") is None
    assert any(record.name == "cicerone.publish.sidecar" for record in caplog.records)


def test_sidecar_generation_current_reraises_unexpected_error(tmp_path, monkeypatch):
    settings = local_output(tmp_path)

    class _Reader:
        def read_latest(self):
            raise RuntimeError("reader bug")

    monkeypatch.setattr("cicerone.publish.sidecar.build_manifest_reader", lambda _output: _Reader())
    with pytest.raises(RuntimeError, match="reader bug"):
        sidecar_generation_current(settings, "2026-09-17T12:00:00+00:00")


def test_log_sidecar_generation_skip_distinguishes_unknown_from_superseded(caplog):
    with caplog.at_level("INFO", logger="cicerone.publish.sidecar"):
        log_sidecar_generation_skip(False)
        log_sidecar_generation_skip(None)
        log_sidecar_generation_skip(None, incremental=True)
    messages = [record.getMessage() for record in caplog.records]
    assert "Skipping publish: recommendations were superseded" in messages
    assert "Skipping publish: could not confirm sidecar generation" in messages
    assert "Skipping incremental publish: could not confirm sidecar generation" in messages
