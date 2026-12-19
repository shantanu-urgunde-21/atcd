package orchestrator

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"os/exec"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

// DockerConfig configures container-backed workers enforced by Linux cgroups v2.
type DockerConfig struct {
	Image         string
	Network       string
	CPUs          string
	Memory        string
	WorkerMode    string
	BaseServiceMS float64
	DBPoolSize    int
	BootDelay     time.Duration
	BasePort      int
	RMin          int
	RMax          int
	RInit         int
	NamePrefix    string
}

func (c DockerConfig) withDefaults() DockerConfig {
	if c.Image == "" {
		c.Image = "atcd-worker:latest"
	}
	if c.CPUs == "" {
		c.CPUs = "0.5"
	}
	if c.Memory == "" {
		c.Memory = "256m"
	}
	if c.WorkerMode == "" {
		c.WorkerMode = "cpu-lock-real"
	}
	if c.BaseServiceMS <= 0 {
		c.BaseServiceMS = 20.0
	}
	if c.DBPoolSize <= 0 {
		c.DBPoolSize = 12
	}
	if c.BasePort <= 0 {
		c.BasePort = 18100
	}
	if c.NamePrefix == "" {
		c.NamePrefix = "atcd-worker"
	}
	return c
}

// CommandRunner abstracts `docker` CLI execution for deterministic testing.
type CommandRunner interface {
	Run(ctx context.Context, name string, args ...string) ([]byte, error)
}

type execRunner struct{}

func (execRunner) Run(ctx context.Context, name string, args ...string) ([]byte, error) {
	return exec.CommandContext(ctx, name, args...).CombinedOutput()
}

// HealthProber checks whether a warming container is ready to serve requests.
type HealthProber interface {
	Probe(ctx context.Context, healthURL string) bool
}

type httpProber struct {
	client *http.Client
}

func (p httpProber) Probe(ctx context.Context, healthURL string) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, healthURL, nil)
	if err != nil {
		return false
	}
	resp, err := p.client.Do(req)
	if err != nil {
		return false
	}
	_ = resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// BuildRunArgs constructs the `docker run` CLI flags for a worker replica.
func BuildRunArgs(cfg DockerConfig, containerName string, hostPort int) []string {
	cfg = cfg.withDefaults()
	args := []string{
		"run", "-d", "--rm",
		"--name", containerName,
		"--cpus=" + cfg.CPUs,
		"--memory=" + cfg.Memory,
		"-p", fmt.Sprintf("127.0.0.1:%d:8081", hostPort),
	}
	if cfg.Network != "" {
		args = append(args, "--network", cfg.Network)
	}
	args = append(args,
		cfg.Image,
		"-addr", ":8081",
		"-mode", cfg.WorkerMode,
		"-base-ms", strconv.FormatFloat(cfg.BaseServiceMS, 'f', 2, 64),
		"-db-pool-size", strconv.Itoa(cfg.DBPoolSize),
		"-boot-ms", strconv.FormatInt(cfg.BootDelay.Milliseconds(), 10),
	)
	return args
}

// buildPoolSnapshot partitions workers into ready slice and 3 warming-time buckets.
func buildPoolSnapshot(workers []*ManagedWorker, bootDelay time.Duration, now time.Time) PoolState {
	var ps PoolState
	t1 := bootDelay / 3
	t2 := (2 * bootDelay) / 3
	for _, mw := range workers {
		switch mw.Status {
		case StatusReady:
			ps.ReadyWorkers = append(ps.ReadyWorkers, mw)
		case StatusWarming:
			rem := mw.BootDone.Sub(now)
			if rem < 0 {
				rem = 0
			}
			if rem <= t1 {
				ps.WarmingBucketShort++
			} else if rem <= t2 {
				ps.WarmingBucketMid++
			} else {
				ps.WarmingBucketLong++
			}
		}
	}
	return ps
}

// DockerOrchestrator manages containerized workers with hard cgroups v2 CPU limits.
type DockerOrchestrator struct {
	mu         sync.Mutex
	cfg        DockerConfig
	runner     CommandRunner
	prober     HealthProber
	httpClient *http.Client
	nextID     int
	workers    []*ManagedWorker
	names      map[int]string
	readyCache atomic.Pointer[[]*ManagedWorker]
}

// NewDockerOrchestrator validates Docker connectivity and launches initial replicas.
func NewDockerOrchestrator(cfg DockerConfig) (*DockerOrchestrator, error) {
	return newDockerOrchestratorWithDeps(
		cfg,
		execRunner{},
		httpProber{client: &http.Client{Timeout: 500 * time.Millisecond}},
		&http.Client{Timeout: 2 * time.Second},
	)
}

func newDockerOrchestratorWithDeps(
	cfg DockerConfig,
	runner CommandRunner,
	prober HealthProber,
	httpClient *http.Client,
) (*DockerOrchestrator, error) {
	cfg = cfg.withDefaults()
	do := &DockerOrchestrator{
		cfg:        cfg,
		runner:     runner,
		prober:     prober,
		httpClient: httpClient,
		names:      make(map[int]string),
	}
	do.mu.Lock()
	for i := 0; i < cfg.RInit; i++ {
		if err := do.spawnLocked(false); err != nil {
			do.mu.Unlock()
			do.Shutdown()
			return nil, err
		}
	}
	do.refreshReadyCacheLocked()
	do.mu.Unlock()
	return do, nil
}

func (do *DockerOrchestrator) spawnLocked(readyNow bool) error {
	wid := do.nextID
	do.nextID++

	port := do.cfg.BasePort + wid
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	u, _ := url.Parse("http://" + addr)
	cname := fmt.Sprintf("%s-%d", do.cfg.NamePrefix, wid)

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	args := BuildRunArgs(do.cfg, cname, port)
	if out, err := do.runner.Run(ctx, "docker", args...); err != nil {
		return fmt.Errorf("docker run %s failed: %w (%s)", cname, err, string(out))
	}

	now := time.Now()
	st := StatusWarming
	bootDone := now.Add(do.cfg.BootDelay)
	if readyNow {
		st = StatusReady
		bootDone = now
	}
	mw := &ManagedWorker{
		ID:        wid,
		Addr:      addr,
		TargetURL: u,
		Status:    st,
		BootStart: now,
		BootDone:  bootDone,
	}
	do.workers = append(do.workers, mw)
	do.names[wid] = cname

	if !readyNow {
		go do.pollUntilReady(mw, "http://"+addr+"/healthz")
	}
	return nil
}

func (do *DockerOrchestrator) pollUntilReady(mw *ManagedWorker, healthURL string) {
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for range ticker.C {
		do.mu.Lock()
		stillWarming := mw.Status == StatusWarming
		do.mu.Unlock()
		if !stillWarming {
			return
		}
		ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
		ok := do.prober.Probe(ctx, healthURL)
		cancel()
		if ok {
			do.mu.Lock()
			if mw.Status == StatusWarming {
				mw.Status = StatusReady
				do.refreshReadyCacheLocked()
			}
			do.mu.Unlock()
			return
		}
	}
}

func (do *DockerOrchestrator) refreshReadyCacheLocked() {
	var ready []*ManagedWorker
	for _, mw := range do.workers {
		if mw.Status == StatusReady {
			ready = append(ready, mw)
		}
	}
	do.readyCache.Store(&ready)
}

func (do *DockerOrchestrator) ReadySnapshot() []*ManagedWorker {
	if ptr := do.readyCache.Load(); ptr != nil {
		return *ptr
	}
	return nil
}

func (do *DockerOrchestrator) ScaleTo(target int) PoolState {
	do.mu.Lock()
	defer do.mu.Unlock()

	if target < do.cfg.RMin {
		target = do.cfg.RMin
	} else if do.cfg.RMax > 0 && target > do.cfg.RMax {
		target = do.cfg.RMax
	}

	curr := 0
	readyCount := 0
	for _, mw := range do.workers {
		if mw.Status == StatusReady || mw.Status == StatusWarming {
			curr++
		}
		if mw.Status == StatusReady {
			readyCount++
		}
	}

	if target > curr {
		for i := 0; i < target-curr; i++ {
			_ = do.spawnLocked(false)
		}
	} else if target < curr {
		toRemove := curr - target
		for i := len(do.workers) - 1; i >= 0 && toRemove > 0; i-- {
			mw := do.workers[i]
			if mw.Status == StatusWarming {
				mw.Status = StatusStopped
				cname := do.names[mw.ID]
				go do.stopContainer(cname)
				toRemove--
			}
		}
		for i := len(do.workers) - 1; i >= 0 && toRemove > 0 && readyCount > do.cfg.RMin; i-- {
			mw := do.workers[i]
			if mw.Status == StatusReady {
				mw.Status = StatusDraining
				readyCount--
				toRemove--
				go do.drainAndStop(mw, do.names[mw.ID])
			}
		}
	}
	do.refreshReadyCacheLocked()
	return buildPoolSnapshot(do.workers, do.cfg.BootDelay, time.Now())
}

func (do *DockerOrchestrator) drainAndStop(mw *ManagedWorker, cname string) {
	deadline := time.Now().Add(5 * time.Second)
	for mw.Gate.Load() > 0 && time.Now().Before(deadline) {
		time.Sleep(25 * time.Millisecond)
	}
	do.stopContainer(cname)
	do.mu.Lock()
	mw.Status = StatusStopped
	do.refreshReadyCacheLocked()
	do.mu.Unlock()
}

func (do *DockerOrchestrator) stopContainer(cname string) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_, _ = do.runner.Run(ctx, "docker", "rm", "-f", cname)
}

func (do *DockerOrchestrator) PoolSnapshot() PoolState {
	do.mu.Lock()
	defer do.mu.Unlock()
	return buildPoolSnapshot(do.workers, do.cfg.BootDelay, time.Now())
}

func (do *DockerOrchestrator) InjectFault(workerIdx int, factor float64, dur time.Duration) error {
	do.mu.Lock()
	var addrs []string
	for _, mw := range do.workers {
		if mw.Status == StatusReady {
			addrs = append(addrs, mw.Addr)
		}
	}
	do.mu.Unlock()
	if workerIdx < 0 || workerIdx >= len(addrs) {
		return fmt.Errorf("worker index %d out of range [0,%d)", workerIdx, len(addrs))
	}
	faultURL := fmt.Sprintf("http://%s/fault?factor=%.2f&dur_ms=%d", addrs[workerIdx], factor, dur.Milliseconds())
	resp, err := do.httpClient.Get(faultURL)
	if err != nil {
		return err
	}
	_ = resp.Body.Close()
	if resp.StatusCode >= 400 {
		return fmt.Errorf("fault endpoint returned HTTP %d", resp.StatusCode)
	}
	return nil
}

func (do *DockerOrchestrator) Shutdown() {
	do.mu.Lock()
	cnames := make([]string, 0, len(do.workers))
	for _, mw := range do.workers {
		if mw.Status != StatusStopped {
			mw.Status = StatusStopped
			cnames = append(cnames, do.names[mw.ID])
		}
	}
	do.refreshReadyCacheLocked()
	do.mu.Unlock()
	for _, cname := range cnames {
		do.stopContainer(cname)
	}
}
