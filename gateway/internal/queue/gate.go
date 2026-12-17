package queue

import (
	"context"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Priority uint8

const (
	PriorityCritical  Priority = 0
	PriorityHigh      Priority = 1
	PrioritySheddable Priority = 2
)

// ParsePriority maps explicit X-ATCD-Priority header or URL path prefixes.
func ParsePriority(headerVal, path string) Priority {
	if headerVal != "" {
		switch strings.ToLower(strings.TrimSpace(headerVal)) {
		case "critical", "0":
			return PriorityCritical
		case "high", "1":
			return PriorityHigh
		case "sheddable", "low", "batch", "2":
			return PrioritySheddable
		}
	}
	if strings.HasPrefix(path, "/checkout") || strings.HasPrefix(path, "/auth") || strings.HasPrefix(path, "/pay") {
		return PriorityCritical
	}
	if strings.HasPrefix(path, "/analytics") || strings.HasPrefix(path, "/batch") || strings.HasPrefix(path, "/telemetry") {
		return PrioritySheddable
	}
	return PriorityHigh
}

// TierLimit computes 3-tier criticality watermarks from per-replica C_t.
func TierLimit(maxConc int64, prio Priority) int64 {
	if maxConc < 1 {
		maxConc = 1
	}
	switch prio {
	case PriorityCritical:
		return maxConc
	case PriorityHigh:
		lim := (maxConc*9 + 9) / 10
		if lim < 1 {
			return 1
		}
		return lim
	default:
		lim := (maxConc*7 + 9) / 10
		if lim < 1 {
			return 1
		}
		return lim
	}
}

type waiter struct {
	enqueuedNs int64
	tierLimit  int64
	ch         chan bool
}

// WorkerGate enforces per-worker concurrency watermarks and a bounded LIFO-CoDel micro-queue.
// Hot atomic counters are padded to 64-byte cache lines to avoid cross-core false sharing.
type WorkerGate struct {
	inFlight atomic.Int64
	_pad0    [56]byte
	queued   atomic.Int64
	_pad1    [56]byte

	mu      sync.Mutex
	waiters []waiter
}

func (g *WorkerGate) InFlight() int64 {
	return g.inFlight.Load()
}

func (g *WorkerGate) Load() int64 {
	return g.inFlight.Load() + g.queued.Load()
}

// TryAcquireImmediate performs a lock-free, zero-allocation CAS slot acquisition.
func (g *WorkerGate) TryAcquireImmediate(tierLimit int64) bool {
	for {
		cur := g.inFlight.Load()
		if cur >= tierLimit {
			return false
		}
		if g.inFlight.CompareAndSwap(cur, cur+1) {
			return true
		}
	}
}

// Acquire tries lock-free admission first, falling back to the bounded LIFO-CoDel micro-queue.
func (g *WorkerGate) Acquire(
	ctx context.Context,
	prio Priority,
	maxConc int64,
	maxQueue int64,
	sojournLimitNs int64,
) (queueWaitNs int64, acquired bool) {
	tierLimit := TierLimit(maxConc, prio)
	if g.TryAcquireImmediate(tierLimit) {
		return 0, true
	}

	if maxQueue <= 0 || prio == PrioritySheddable {
		return 0, false
	}

	nowNs := time.Now().UnixNano()
	w := waiter{
		enqueuedNs: nowNs,
		tierLimit:  tierLimit,
		ch:         make(chan bool, 1),
	}

	g.mu.Lock()
	// Re-check immediate availability under lock to avoid lost wakeups.
	if g.TryAcquireImmediate(tierLimit) {
		g.mu.Unlock()
		return 0, true
	}
	// Purge expired head entries past CoDel sojourn deadline.
	if sojournLimitNs > 0 {
		cut := 0
		for cut < len(g.waiters) && (nowNs-g.waiters[cut].enqueuedNs) > sojournLimitNs {
			g.waiters[cut].ch <- false
			cut++
		}
		if cut > 0 {
			g.waiters = g.waiters[cut:]
		}
	}
	// Evict oldest entry if micro-queue is full.
	for int64(len(g.waiters)) >= maxQueue && len(g.waiters) > 0 {
		g.waiters[0].ch <- false
		g.waiters = g.waiters[1:]
	}
	g.waiters = append(g.waiters, w)
	g.queued.Store(int64(len(g.waiters)))
	g.mu.Unlock()

	var timer *time.Timer
	var timerCh <-chan time.Time
	if sojournLimitNs > 0 {
		timer = time.NewTimer(time.Duration(sojournLimitNs))
		defer timer.Stop()
		timerCh = timer.C
	}

	select {
	case ok := <-w.ch:
		if !ok {
			return time.Now().UnixNano() - nowNs, false
		}
		return time.Now().UnixNano() - nowNs, true
	case <-timerCh:
		g.removeWaiter(w.ch)
		return time.Now().UnixNano() - nowNs, false
	case <-ctx.Done():
		g.removeWaiter(w.ch)
		return time.Now().UnixNano() - nowNs, false
	}
}

func (g *WorkerGate) removeWaiter(target chan bool) {
	g.mu.Lock()
	for i := range g.waiters {
		if g.waiters[i].ch == target {
			g.waiters = append(g.waiters[:i], g.waiters[i+1:]...)
			g.queued.Store(int64(len(g.waiters)))
			break
		}
	}
	g.mu.Unlock()
}

// Release frees one worker slot and wakes the newest fresh LIFO waiter if eligible.
func (g *WorkerGate) Release(sojournLimitNs int64) {
	g.inFlight.Add(-1)
	if g.queued.Load() == 0 {
		return
	}

	nowNs := time.Now().UnixNano()
	g.mu.Lock()
	defer g.mu.Unlock()

	for len(g.waiters) > 0 {
		// LIFO: pop newest request from tail so fresh arrivals stay within SLO.
		idx := len(g.waiters) - 1
		w := g.waiters[idx]
		g.waiters = g.waiters[:idx]
		g.queued.Store(int64(len(g.waiters)))

		if sojournLimitNs > 0 && (nowNs-w.enqueuedNs) > sojournLimitNs {
			select {
			case w.ch <- false:
			default:
			}
			continue
		}
		if g.TryAcquireImmediate(w.tierLimit) {
			select {
			case w.ch <- true:
			default:
				g.inFlight.Add(-1)
			}
			return
		}
		select {
		case w.ch <- false:
		default:
		}
	}
}
