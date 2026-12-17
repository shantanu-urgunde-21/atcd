package worker

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

type Config struct {
	Mode       string  // "usl-synthetic" | "cpu-lock-real"
	BaseMs     float64 // baseline single-request service time in ms (e.g., 20.0)
	USLSigma   float64
	USLKappa   float64
	DBPoolSize int64 // >0 enables shared pool semaphore in cpu-lock-real mode
	CPURounds  int   // calibrated sha256 iterations per ms (auto-calibrated if <= 0)
}

type Handler struct {
	cfg         Config
	inFlight    atomic.Int64
	ready       atomic.Bool
	faultFactor atomic.Uint64 // float64 bits
	faultUntil  atomic.Int64  // unix nano
	dbSem       chan struct{}
	cpuRounds   int
	mu          sync.Mutex
}

func NewHandler(cfg Config, startReady bool) *Handler {
	if cfg.BaseMs <= 0 {
		cfg.BaseMs = 20.0
	}
	if cfg.Mode == "" {
		cfg.Mode = "usl-synthetic"
	}
	rounds := cfg.CPURounds
	if cfg.Mode == "cpu-lock-real" && rounds <= 0 {
		rounds = CalibrateCPURounds(cfg.BaseMs)
	}
	var sem chan struct{}
	if cfg.DBPoolSize > 0 {
		sem = make(chan struct{}, cfg.DBPoolSize)
	}
	h := &Handler{
		cfg:       cfg,
		dbSem:     sem,
		cpuRounds: rounds,
	}
	h.ready.Store(startReady)
	h.faultFactor.Store(math.Float64bits(1.0))
	return h
}

func CalibrateCPURounds(targetMs float64) int {
	var buf [64]byte
	t0 := time.Now()
	const probe = 5000
	for i := 0; i < probe; i++ {
		binary.LittleEndian.PutUint64(buf[:8], uint64(i))
		sum := sha256.Sum256(buf[:])
		copy(buf[:32], sum[:])
	}
	elapsedMs := float64(time.Since(t0).Nanoseconds()) / 1e6
	if elapsedMs < 0.01 {
		elapsedMs = 0.01
	}
	rounds := int(math.Round((targetMs / elapsedMs) * probe))
	if rounds < 100 {
		rounds = 100
	}
	return rounds
}

func (h *Handler) SetReady(ready bool) {
	h.ready.Store(ready)
}

func (h *Handler) InjectFault(factor float64, dur time.Duration) {
	if factor <= 0 {
		factor = 0.25
	}
	h.faultFactor.Store(math.Float64bits(factor))
	h.faultUntil.Store(time.Now().Add(dur).UnixNano())
}

func (h *Handler) activeFaultFactor() float64 {
	until := h.faultUntil.Load()
	if until == 0 || time.Now().UnixNano() > until {
		return 1.0
	}
	return math.Float64frombits(h.faultFactor.Load())
}

func (h *Handler) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if !h.ready.Load() {
			http.Error(w, "warming", http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	mux.HandleFunc("/fault", func(w http.ResponseWriter, r *http.Request) {
		f := 0.25
		if q := r.URL.Query().Get("factor"); q != "" {
			if parsed, err := strconv.ParseFloat(q, 64); err == nil && parsed > 0 {
				f = parsed
			}
		}
		durMs := 10000
		if q := r.URL.Query().Get("dur_ms"); q != "" {
			if parsed, err := strconv.Atoi(q); err == nil && parsed > 0 {
				durMs = parsed
			}
		}
		h.InjectFault(f, time.Duration(durMs)*time.Millisecond)
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprintf(w, "fault factor=%.3f dur_ms=%d\n", f, durMs)
	})
	mux.HandleFunc("/", h.serveWork)
	return mux
}

func (h *Handler) serveWork(w http.ResponseWriter, r *http.Request) {
	if !h.ready.Load() {
		http.Error(w, "warming", http.StatusServiceUnavailable)
		return
	}
	n := h.inFlight.Add(1)
	defer h.inFlight.Add(-1)

	factor := h.activeFaultFactor()

	if h.cfg.Mode == "cpu-lock-real" {
		if h.dbSem != nil {
			select {
			case h.dbSem <- struct{}{}:
				defer func() { <-h.dbSem }()
			case <-r.Context().Done():
				http.Error(w, "client canceled", http.StatusRequestTimeout)
				return
			}
		}
		rounds := int(float64(h.cpuRounds) / math.Max(factor, 0.05))
		var buf [64]byte
		for i := 0; i < rounds; i++ {
			if i&255 == 0 && r.Context().Err() != nil {
				http.Error(w, "canceled", http.StatusRequestTimeout)
				return
			}
			binary.LittleEndian.PutUint64(buf[:8], uint64(i))
			sum := sha256.Sum256(buf[:])
			copy(buf[:32], sum[:])
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
		return
	}

	// usl-synthetic mode: compute exact Gunther USL per-slot service duration.
	nf := float64(n)
	denom := 1.0 + h.cfg.USLSigma*(nf-1.0) + h.cfg.USLKappa*nf*(nf-1.0)
	// Effective per-slot multiplier relative to single-slot mu_0
	slowdown := denom / math.Max(factor, 0.05)
	workNs := int64(h.cfg.BaseMs * 1e6 * slowdown)
	if workNs < 100_000 {
		workNs = 100_000
	}
	timer := time.NewTimer(time.Duration(workNs))
	defer timer.Stop()
	select {
	case <-timer.C:
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	case <-r.Context().Done():
		// Zombie execution note: in live testbed client disconnects on timeout;
		// respond 499/408 cleanly.
		http.Error(w, "timeout", http.StatusRequestTimeout)
	}
}
