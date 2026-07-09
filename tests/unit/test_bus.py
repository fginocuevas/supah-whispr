import threading

from whispr.events.bus import EventBus
from whispr.events.types import DeviceLost, RecordStarted, RecordStopped


def make_bus():
    bus = EventBus()
    bus.start()
    return bus


def test_subscriber_receives_published_event():
    bus = make_bus()
    got = []
    bus.subscribe(RecordStarted, got.append)
    bus.publish(RecordStarted())
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted()]


def test_events_route_by_type():
    bus = make_bus()
    started, stopped = [], []
    bus.subscribe(RecordStarted, started.append)
    bus.subscribe(RecordStopped, stopped.append)
    bus.publish(RecordStopped())
    bus.wait_idle()
    bus.stop()
    assert started == []
    assert stopped == [RecordStopped()]


def test_handler_exception_does_not_stop_dispatch():
    bus = make_bus()
    got = []

    def bad(event):
        raise RuntimeError("boom")

    bus.subscribe(DeviceLost, bad)
    bus.subscribe(DeviceLost, got.append)
    bus.publish(DeviceLost(detail="x"))
    bus.wait_idle()
    bus.stop()
    assert got == [DeviceLost(detail="x")]


def test_stop_drains_pending_events():
    bus = make_bus()
    got = []
    bus.subscribe(RecordStarted, got.append)
    for _ in range(50):
        bus.publish(RecordStarted())
    bus.stop()
    assert len(got) == 50


def test_wait_idle_after_stop_returns_immediately():
    bus = make_bus()
    bus.stop()

    thread = threading.Thread(target=bus.wait_idle, daemon=True)
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_publish_after_stop_is_dropped_and_wait_idle_safe():
    bus = make_bus()
    got = []
    bus.subscribe(RecordStarted, got.append)
    bus.stop()

    bus.publish(RecordStarted())

    thread = threading.Thread(target=bus.wait_idle, daemon=True)
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert got == []


def test_subscribe_while_running_receives_subsequent_events():
    bus = make_bus()
    got = []
    bus.publish(RecordStarted())
    bus.wait_idle()

    bus.subscribe(RecordStarted, got.append)
    bus.publish(RecordStarted())
    bus.wait_idle()
    bus.stop()

    assert got == [RecordStarted()]
