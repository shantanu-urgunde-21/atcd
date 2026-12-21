package inference

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	atcdv1 "github.com/shantanu-urgunde-21/atcd/gen/go/atcd/v1"
)

type parityFile struct {
	Vectors []struct {
		RawObs      []float32 `json:"raw_obs"`
		NormObs     []float32 `json:"norm_obs"`
		LogitsAlpha []float32 `json:"logits_alpha"`
		LogitsR     []float32 `json:"logits_r"`
	} `json:"vectors"`
}

func TestParityAgainstPyTorchVectors(t *testing.T) {
	bundlePath := filepath.Join("..", "..", "..", "artifacts", "policy_residual_ppo.json")
	parityPath := filepath.Join("..", "..", "..", "artifacts", "parity_vectors.json")

	if _, err := os.Stat(bundlePath); os.IsNotExist(err) {
		t.Skip("artifacts/policy_residual_ppo.json not generated yet")
	}
	if _, err := os.Stat(parityPath); os.IsNotExist(err) {
		t.Skip("artifacts/parity_vectors.json not generated yet")
	}

	actor, err := LoadBundle(bundlePath)
	if err != nil {
		t.Fatalf("LoadBundle failed: %v", err)
	}
	rawBytes, err := os.ReadFile(parityPath)
	if err != nil {
		t.Fatalf("read parity_vectors.json: %v", err)
	}
	var pf parityFile
	if err := json.Unmarshal(rawBytes, &pf); err != nil {
		t.Fatalf("unmarshal parity_vectors.json: %v", err)
	}
	if len(pf.Vectors) < 1000 {
		t.Fatalf("expected >= 1000 parity vectors, got %d", len(pf.Vectors))
	}

	maxErr := 0.0
	for idx, v := range pf.Vectors {
		var raw [ObsDim]float32
		copy(raw[:], v.RawObs)
		norm, _ := actor.NormalizeAndMaxZ(&raw)
		la, lr := actor.Forward(&norm)

		for j := 0; j < NumAlpha; j++ {
			d := math.Abs(float64(la[j] - v.LogitsAlpha[j]))
			if d > maxErr {
				maxErr = d
			}
		}
		for j := 0; j < NumDeltaR; j++ {
			d := math.Abs(float64(lr[j] - v.LogitsR[j]))
			if d > maxErr {
				maxErr = d
			}
		}
		if maxErr >= 1e-5 {
			t.Fatalf("vector %d exceeded 1e-5 parity threshold: maxErr=%.8f", idx, maxErr)
		}
	}
	t.Logf("Verified 1000-vector PyTorch vs Go parity: max_abs_diff = %.3e", maxErr)
}

func TestShieldBoundsAndFallback(t *testing.T) {
	sh := NewSimplexShield(DefaultShieldConfig(), 15, 4)
	win := &atcdv1.TelemetryWindow{
		SeqId:               1,
		WindowDurationMs:    200,
		ArrivalsTotal:       200,
		AdmittedTotal:       180,
		CompletedOnSlo:      175,
		P99LatencyMs:        70.0,
		EwmaServiceMs:       22.0,
		ActiveReadyReplicas: 4,
	}

	// NaN action triggers immediate deterministic fallback.
	snap, _, _ := sh.Step(1000, win, math.NaN(), 6.0, 14, 5, 400.0, 22.0, 0.5, 0.0, 0.0, false)
	if sh.State != StateFallbackBaseline || snap.Mode != atcdv1.ControlMode_CONTROL_MODE_FALLBACK {
		t.Fatalf("expected FALLBACK_BASELINE on NaN, got state=%s mode=%v", sh.State, snap.Mode)
	}
	if snap.PerReplicaConcurrencyLimit != 14 {
		t.Fatalf("expected anchor C=14 during fallback, got %d", snap.PerReplicaConcurrencyLimit)
	}

	// 10 consecutive healthy ticks restore NORMAL_RL.
	for i := 1; i <= 9; i++ {
		snap, _, _ = sh.Step(int64(1000+i*2000), win, 18.0, 5.0, 14, 5, 400.0, 22.0, 0.5, 0.0, 0.0, false)
		if sh.State != StateRecoveryProbe {
			t.Fatalf("tick %d expected RECOVERY_PROBE, got %s", i, sh.State)
		}
	}
	snap, _, _ = sh.Step(21000, win, 18.0, 5.0, 14, 5, 400.0, 22.0, 0.5, 0.0, 0.0, false)
	if sh.State != StateNormalRL || snap.PerReplicaConcurrencyLimit != 18 {
		t.Fatalf("expected recovery to NORMAL_RL C=18, got state=%s C=%d", sh.State, snap.PerReplicaConcurrencyLimit)
	}
}

func TestNativeControllerMonotonicEpochOnFastTicks(t *testing.T) {
	actor := &MLPActor{Mode: "residual", RMSCount: 100.0}
	for i := 0; i < ObsDim; i++ {
		actor.InvStd[i] = 1.0
		actor.InvOOD[i] = 1.0
	}
	ctrl := NewNativeController(actor, 4)
	win := &atcdv1.TelemetryWindow{
		SeqId:               1,
		WindowDurationMs:    200,
		ArrivalsTotal:       100,
		AdmittedTotal:       100,
		CompletedOnSlo:      100,
		P99LatencyMs:        40.0,
		EwmaServiceMs:       20.0,
		ActiveReadyReplicas: 4,
	}

	snap1 := ctrl.OnTelemetry(win, 1000)
	win.SeqId = 2
	snap2 := ctrl.OnTelemetry(win, 1200)
	if snap2.Epoch <= snap1.Epoch {
		t.Fatalf("expected strictly increasing epoch on fast inner tick, got snap1=%d snap2=%d", snap1.Epoch, snap2.Epoch)
	}
}

func BenchmarkMLPForward(b *testing.B) {
	bundlePath := filepath.Join("..", "..", "..", "artifacts", "policy_residual_ppo.json")
	actor, err := LoadBundle(bundlePath)
	if err != nil {
		b.Skipf("bundle unavailable: %v", err)
	}
	var raw [ObsDim]float32
	for i := 0; i < ObsDim; i++ {
		raw[i] = 0.5
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		norm, _ := actor.NormalizeAndMaxZ(&raw)
		a, r := actor.ActDeterministic(&norm)
		if a < 0 || r < 0 {
			b.Fatal("invalid action")
		}
	}
}
