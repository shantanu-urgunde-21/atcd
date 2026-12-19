package orchestrator

import (
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

type recordedCmd struct {
	name string
	args []string
}

type mockRunner struct {
	mu   sync.Mutex
	cmds []recordedCmd
}

func (m *mockRunner) Run(_ context.Context, name string, args ...string) ([]byte, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cmds = append(m.cmds, recordedCmd{name: name, args: append([]string(nil), args...)})
	return []byte("cid-123\n"), nil
}

func (m *mockRunner) snapshot() []recordedCmd {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]recordedCmd(nil), m.cmds...)
}

type mockProber struct {
	ready atomicBool
}

type atomicBool struct {
	mu sync.Mutex
	v  bool
}

func (a *atomicBool) set(b bool) {
	a.mu.Lock()
	a.v = b
	a.mu.Unlock()
}

func (a *atomicBool) get() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.v
}

func (m *mockProber) Probe(_ context.Context, _ string) bool {
	return m.ready.get()
}

func TestBuildRunArgsContainsCgroupsAndFlags(t *testing.T) {
	cfg := DockerConfig{
		Image:         "atcd-worker:test",
		Network:       "atcd-net",
		CPUs:          "0.5",
		Memory:        "256m",
		WorkerMode:    "cpu-lock-real",
		BaseServiceMS: 20.0,
		DBPoolSize:    12,
		BootDelay:     8 * time.Second,
	}
	args := BuildRunArgs(cfg, "atcd-worker-0", 18100)
	for _, want := range []string{
		"--cpus=0.5",
		"--memory=256m",
		"--network", "atcd-net",
		"127.0.0.1:18100:8081",
		"atcd-worker:test",
		"cpu-lock-real",
		"8000",
	} {
		if !slices.Contains(args, want) {
			t.Fatalf("missing expected arg %q in %v", want, args)
		}
	}
}

func TestDockerOrchestratorScaleLifecycle(t *testing.T) {
	runner := &mockRunner{}
	prober := &mockProber{}

	cfg := DockerConfig{
		RMin:      1,
		RMax:      5,
		RInit:     2,
		BootDelay: 900 * time.Millisecond,
		BasePort:  18200,
	}
	do, err := newDockerOrchestratorWithDeps(cfg, runner, prober, http.DefaultClient)
	if err != nil {
		t.Fatalf("init orchestrator: %v", err)
	}
	defer do.Shutdown()

	snap := do.PoolSnapshot()
	totalWarming := snap.WarmingBucketShort + snap.WarmingBucketMid + snap.WarmingBucketLong
	if len(snap.ReadyWorkers) != 0 || totalWarming != 2 {
		t.Fatalf("expected 0 ready and 2 warming, got ready=%d warming=%d", len(snap.ReadyWorkers), totalWarming)
	}

	// Mark containers healthy -> should become Ready within ~250ms.
	prober.ready.set(true)
	deadline := time.Now().Add(2 * time.Second)
	for len(do.ReadySnapshot()) < 2 && time.Now().Before(deadline) {
		time.Sleep(25 * time.Millisecond)
	}
	if len(do.ReadySnapshot()) != 2 {
		t.Fatalf("expected 2 ready workers after probe healthy, got %d", len(do.ReadySnapshot()))
	}

	// Scale up to 4 (2 new warming), then scale down to 1.
	snap = do.ScaleTo(4)
	if len(runner.snapshot()) < 4 {
		t.Fatalf("expected >=4 docker run calls, got %d", len(runner.snapshot()))
	}
	snap = do.ScaleTo(1)
	if len(snap.ReadyWorkers) > 1 {
		t.Fatalf("expected at most 1 ready worker after scale down, got %d", len(snap.ReadyWorkers))
	}
}

func TestDockerOrchestratorInjectFault(t *testing.T) {
	var hitPath string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hitPath = r.URL.RequestURI()
		w.WriteHeader(http.StatusOK)
	}))
	defer ts.Close()

	runner := &mockRunner{}
	prober := &mockProber{}
	prober.ready.set(true)
	do, _ := newDockerOrchestratorWithDeps(DockerConfig{RMin: 1, RMax: 2, RInit: 1, BootDelay: 100 * time.Millisecond}, runner, prober, ts.Client())
	defer do.Shutdown()

	deadline := time.Now().Add(2 * time.Second)
	for len(do.ReadySnapshot()) < 1 && time.Now().Before(deadline) {
		time.Sleep(25 * time.Millisecond)
	}
	do.mu.Lock()
	do.workers[0].Addr = strings.TrimPrefix(ts.URL, "http://")
	do.mu.Unlock()

	if err := do.InjectFault(0, 3.0, 5*time.Second); err != nil {
		t.Fatalf("InjectFault failed: %v", err)
	}
	if hitPath != "/fault?factor=3.00&dur_ms=5000" {
		t.Fatalf("unexpected fault URI: %q", hitPath)
	}
}
