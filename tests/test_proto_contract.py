from __future__ import annotations

from atcd.v1 import control_pb2


def test_protobuf_roundtrip_telemetry_and_policy() -> None:
    win = control_pb2.TelemetryWindow(
        seq_id=42,
        window_end_unix_ms=1700000000000,
        window_duration_ms=200,
        arrivals_total=250,
        admitted_total=200,
        fast_shed_total=50,
        completed_on_slo=195,
        completed_late=5,
        timeouts_and_errors=0,
        critical_on_slo=50,
        critical_shed=0,
        p50_latency_ms=21.5,
        p95_latency_ms=48.2,
        p99_latency_ms=72.0,
        ewma_service_ms=20.4,
        mean_queue_wait_ms=3.1,
        util_min=0.40,
        util_p50=0.65,
        util_p90=0.80,
        util_max=0.90,
        active_ready_replicas=4,
        warming_bucket_short=1,
        warming_bucket_mid=2,
        warming_bucket_long=0,
    )
    raw = win.SerializeToString()
    decoded = control_pb2.TelemetryWindow()
    decoded.ParseFromString(raw)
    assert decoded.seq_id == 42
    assert decoded.arrivals_total == 250
    assert decoded.fast_shed_total == 50
    assert decoded.warming_bucket_mid == 2

    snap = control_pb2.PolicySnapshot(
        epoch=9,
        issued_unix_ms=1700000000100,
        lease_ttl_ms=1000,
        per_replica_concurrency_limit=15,
        target_replicas=6,
        max_wait_queue_per_replica=4,
        mode=control_pb2.CONTROL_MODE_RL,
        reason="ok",
    )
    raw_s = snap.SerializeToString()
    decoded_s = control_pb2.PolicySnapshot()
    decoded_s.ParseFromString(raw_s)
    assert decoded_s.epoch == 9
    assert decoded_s.per_replica_concurrency_limit == 15
    assert decoded_s.target_replicas == 6
    assert decoded_s.mode == control_pb2.CONTROL_MODE_RL
