package orchestrator

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"sync"
	"sync/atomic"
	"time"

	"github.com/shantanu-urgunde-21/atcd/gateway/internal/queue"
	"github.com/shantanu-urgunde-21/atcd/gateway/internal/worker"
)

type WorkerStatus int

const (
	StatusWarming WorkerStatus = iota
	StatusReady
	StatusDraining
	StatusStopped
)

type ManagedWorker struct {
	ID        int
	Addr      string
	TargetURL *url.URL
	Status    WorkerStatus
	Gate      queue.WorkerGate
	Handler   *worker.Handler
	Server    *http.Server
	BootStart time.Time
	BootDone  time.Time
}

type PoolState struct {
	ReadyWorkers       []*ManagedWorker
	WarmingBucketShort uint32
	WarmingBucketMid   uint32
	WarmingBucketLong  uint32
}

// Orchestrator defines the minimal 3-method lifecycle contract shared by
// ProcessOrchestrator (Phase 4) and DockerOrchestrator (Phase 5).
type Orchestrator interface {
	ScaleTo(target int) PoolState
	PoolSnapshot() PoolState
	InjectFault(workerIdx int, factor float64, dur time.Duration) error
}

type ProcessOrchestrator struct {
	mu         sync.Mutex
	rMin       int
	rMax       int
	bootDelay  time.Duration
	workerCfg  worker.Config
	nextID     int
	workers    []*ManagedWorker
	readyCache atomic.Pointer[[]*ManagedWorker]
}

func NewProcessOrchestrator(
	rMin, rMax, rInit int,
	bootDelay time.Duration,
	workerCfg worker.Config,
) (*ProcessOrchestrator, error) {
	po := &ProcessOrchestrator{
		rMin:      rMin,
		rMax:      rMax,
		bootDelay: bootDelay,
		workerCfg: workerCfg,
	}
	for i := 0; i < rInit; i++ {
		if err := po.spawnLocked(true); err != nil {
			po.Shutdown()
			return nil, err
		}
	}
	po.refreshReadyCacheLocked()
	return po, nil
}

func (po *ProcessOrchestrator) spawnLocked(readyNow bool) error {
	wid := po.nextID
	po.nextID++

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	addr := ln.Addr().String()
	u, _ := url.Parse("http://" + addr)
	h := worker.NewHandler(po.workerCfg, readyNow)
	srv := &http.Server{
		Handler:           h.Routes(),
		ReadHeaderTimeout: 2 * time.Second,
	}
	go func() {
		_ = srv.Serve(ln)
	}()

	now := time.Now()
	st := StatusReady
	bootDone := now
	if !readyNow {
		st = StatusWarming
		bootDone = now.Add(po.bootDelay)
	}
	mw := &ManagedWorker{
		ID:        wid,
		Addr:      addr,
		TargetURL: u,
		Status:    st,
		Handler:   h,
		Server:    srv,
		BootStart: now,
		BootDone:  bootDone,
	}
	po.workers = append(po.workers, mw)

	if !readyNow {
		time.AfterFunc(po.bootDelay, func() {
			po.mu.Lock()
			defer po.mu.Unlock()
			if mw.Status == StatusWarming {
				mw.Status = StatusReady
				mw.Handler.SetReady(true)
				po.refreshReadyCacheLocked()
			}
		})
	}
	return nil
}

func (po *ProcessOrchestrator) refreshReadyCacheLocked() {
	var ready []*ManagedWorker
	for _, mw := range po.workers {
		if mw.Status == StatusReady {
			ready = append(ready, mw)
		}
	}
	po.readyCache.Store(&ready)
}

// ReadySnapshot returns the immutable ready worker slice lock-free (0 allocs/op).
func (po *ProcessOrchestrator) ReadySnapshot() []*ManagedWorker {
	if ptr := po.readyCache.Load(); ptr != nil {
		return *ptr
	}
	return nil
}

func (po *ProcessOrchestrator) ScaleTo(target int) PoolState {
	po.mu.Lock()
	defer po.mu.Unlock()

	if target < po.rMin {
		target = po.rMin
	} else if target > po.rMax {
		target = po.rMax
	}

	var alloc []*ManagedWorker
	for _, mw := range po.workers {
		if mw.Status == StatusReady || mw.Status == StatusWarming {
			alloc = append(alloc, mw)
		}
	}

	curr := len(alloc)
	if target > curr {
		for i := 0; i < target-curr; i++ {
			_ = po.spawnLocked(false)
		}
	} else if target < curr {
		toRemove := curr - target
		// Cancel newest warming workers before draining ready workers.
		for i := len(po.workers) - 1; i >= 0 && toRemove > 0; i-- {
			mw := po.workers[i]
			if mw.Status == StatusWarming {
				mw.Status = StatusStopped
				go func(s *http.Server) {
					ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
					defer cancel()
					_ = s.Shutdown(ctx)
				}(mw.Server)
				toRemove--
			}
		}
		readyCount := 0
		for _, mw := range po.workers {
			if mw.Status == StatusReady {
				readyCount++
			}
		}
		for i := len(po.workers) - 1; i >= 0 && toRemove > 0 && readyCount > po.rMin; i-- {
			mw := po.workers[i]
			if mw.Status == StatusReady {
				mw.Status = StatusDraining
				mw.Handler.SetReady(false)
				readyCount--
				toRemove--
				go po.drainAndClose(mw)
			}
		}
	}
	po.refreshReadyCacheLocked()
	return po.snapshotLocked()
}

func (po *ProcessOrchestrator) drainAndClose(mw *ManagedWorker) {
	deadline := time.Now().Add(5 * time.Second)
	for mw.Gate.Load() > 0 && time.Now().Before(deadline) {
		time.Sleep(25 * time.Millisecond)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_ = mw.Server.Shutdown(ctx)
	po.mu.Lock()
	mw.Status = StatusStopped
	po.refreshReadyCacheLocked()
	po.mu.Unlock()
}

func (po *ProcessOrchestrator) PoolSnapshot() PoolState {
	po.mu.Lock()
	defer po.mu.Unlock()
	return po.snapshotLocked()
}

func (po *ProcessOrchestrator) snapshotLocked() PoolState {
	var ps PoolState
	now := time.Now()
	t1 := po.bootDelay / 3
	t2 := (2 * po.bootDelay) / 3
	for _, mw := range po.workers {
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

func (po *ProcessOrchestrator) InjectFault(workerIdx int, factor float64, dur time.Duration) error {
	po.mu.Lock()
	defer po.mu.Unlock()
	var ready []*ManagedWorker
	for _, mw := range po.workers {
		if mw.Status == StatusReady {
			ready = append(ready, mw)
		}
	}
	if workerIdx < 0 || workerIdx >= len(ready) {
		return fmt.Errorf("worker index %d out of range [0,%d)", workerIdx, len(ready))
	}
	ready[workerIdx].Handler.InjectFault(factor, dur)
	return nil
}

func (po *ProcessOrchestrator) Shutdown() {
	po.mu.Lock()
	defer po.mu.Unlock()
	for _, mw := range po.workers {
		if mw.Status != StatusStopped {
			mw.Status = StatusStopped
			ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
			_ = mw.Server.Shutdown(ctx)
			cancel()
		}
	}
}
