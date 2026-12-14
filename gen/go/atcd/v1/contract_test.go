package atcdv1

import (
	"testing"

	"google.golang.org/protobuf/proto"
)

func TestProtobufRoundTrip(t *testing.T) {
	win := &TelemetryWindow{
		SeqId:                42,
		WindowEndUnixMs:      1700000000000,
		WindowDurationMs:     200,
		ArrivalsTotal:        250,
		AdmittedTotal:        200,
		FastShedTotal:        50,
		CompletedOnSlo:       195,
		CompletedLate:        5,
		TimeoutsAndErrors:    0,
		CriticalOnSlo:        50,
		CriticalShed:         0,
		P50LatencyMs:         21.5,
		P95LatencyMs:         48.2,
		P99LatencyMs:         72.0,
		EwmaServiceMs:        20.4,
		MeanQueueWaitMs:      3.1,
		UtilMin:              0.40,
		UtilP50:              0.65,
		UtilP90:              0.80,
		UtilMax:              0.90,
		ActiveReadyReplicas:  4,
		WarmingBucketShort:   1,
		WarmingBucketMid:     2,
		WarmingBucketLong:    0,
	}

	raw, err := proto.Marshal(win)
	if err != nil {
		t.Fatalf("marshal TelemetryWindow: %v", err)
	}
	var gotWin TelemetryWindow
	if err := proto.Unmarshal(raw, &gotWin); err != nil {
		t.Fatalf("unmarshal TelemetryWindow: %v", err)
	}
	if gotWin.SeqId != 42 || gotWin.FastShedTotal != 50 || gotWin.WarmingBucketMid != 2 {
		t.Fatalf("unexpected decoded TelemetryWindow: %+v", &gotWin)
	}

	snap := &PolicySnapshot{
		Epoch:                      9,
		IssuedUnixMs:               1700000000100,
		LeaseTtlMs:                 1000,
		PerReplicaConcurrencyLimit: 15,
		TargetReplicas:             6,
		MaxWaitQueuePerReplica:     4,
		Mode:                       ControlMode_CONTROL_MODE_RL,
		Reason:                     "ok",
	}
	rawSnap, err := proto.Marshal(snap)
	if err != nil {
		t.Fatalf("marshal PolicySnapshot: %v", err)
	}
	var gotSnap PolicySnapshot
	if err := proto.Unmarshal(rawSnap, &gotSnap); err != nil {
		t.Fatalf("unmarshal PolicySnapshot: %v", err)
	}
	if gotSnap.Epoch != 9 || gotSnap.PerReplicaConcurrencyLimit != 15 || gotSnap.Mode != ControlMode_CONTROL_MODE_RL {
		t.Fatalf("unexpected decoded PolicySnapshot: %+v", &gotSnap)
	}
}
