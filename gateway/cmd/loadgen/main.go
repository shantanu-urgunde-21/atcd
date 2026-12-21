package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand/v2"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/shantanu-urgunde-21/atcd/gateway/internal/hist"
)

type summaryJSON struct {
	TargetURL       string  `json:"target_url"`
	DurationS       float64 `json:"duration_s"`
	PrimaryArrivals uint64  `json:"primary_arrivals"`
	TotalAttempts   uint64  `json:"total_attempts"`
	FastShed        uint64  `json:"fast_shed"`
	Timeouts        uint64  `json:"timeouts"`
	CompletedOnSLO  uint64  `json:"completed_on_slo"`
	CompletedLate   uint64  `json:"completed_late"`
	SLOGoodputRPS   float64 `json:"slo_goodput_rps"`
	CriticalOnSLO   uint64  `json:"critical_on_slo"`
	CriticalTotal   uint64  `json:"critical_total"`
	CriticalPct     float64 `json:"critical_slo_pct"`
	P50Ms           float64 `json:"p50_ms"`
	P95Ms           float64 `json:"p95_ms"`
	P99Ms           float64 `json:"p99_ms"`
	P999Ms          float64 `json:"p999_ms"`
}

func rateAt(tS, baseRps, burstRps, burstStart, burstEnd float64) float64 {
	if tS >= burstStart && tS <= burstEnd {
		return burstRps
	}
	return baseRps
}

func main() {
	target := flag.String("target", "http://127.0.0.1:8080", "gateway base URL")
	durationS := flag.Float64("duration-s", 25.0, "test duration in seconds")
	baseRps := flag.Float64("base-rps", 400.0, "baseline arrival rate")
	burstRps := flag.Float64("burst-rps", 1800.0, "burst arrival rate")
	burstStart := flag.Float64("burst-start-s", 5.0, "burst start time in seconds")
	burstEnd := flag.Float64("burst-end-s", 18.0, "burst end time in seconds")
	sloMs := flag.Float64("slo-ms", 150.0, "SLO latency threshold in ms")
	timeoutMs := flag.Float64("timeout-ms", 500.0, "client request timeout in ms")
	maxRetries := flag.Int("max-retries", 2, "max client retries after timeout")
	retryBaseMs := flag.Float64("retry-base-ms", 80.0, "exponential full-jitter retry base in ms")
	critFrac := flag.Float64("crit-frac", 0.20, "fraction of critical priority requests")
	shedFrac := flag.Float64("shed-frac", 0.30, "fraction of sheddable priority requests")
	seed := flag.Uint64("seed", 42, "CRN seed")
	flag.Parse()

	rng := rand.New(rand.NewPCG(*seed, *seed^0x9e3779b97f4a7c15))
	maxRate := math.Max(*baseRps, *burstRps)

	type schedReq struct {
		offsetNs int64
		prio     string
		path     string
	}
	var schedule []schedReq
	tS := 0.0
	for tS < *durationS {
		tS += rng.ExpFloat64() / math.Max(maxRate, 1e-6)
		if tS >= *durationS {
			break
		}
		if rng.Float64()*maxRate <= rateAt(tS, *baseRps, *burstRps, *burstStart, *burstEnd) {
			u := rng.Float64()
			prio, path := "high", "/api"
			if u < *critFrac {
				prio, path = "critical", "/checkout"
			} else if u >= 1.0-*shedFrac {
				prio, path = "sheddable", "/analytics"
			}
			schedule = append(schedule, schedReq{
				offsetNs: int64(tS * 1e9),
				prio:     prio,
				path:     path,
			})
		}
	}

	client := &http.Client{
		Transport: &http.Transport{
			MaxIdleConns:        2048,
			MaxIdleConnsPerHost: 2048,
			IdleConnTimeout:     90 * time.Second,
			DisableCompression:  true,
		},
	}

	var latHist hist.Histogram
	var attempts, shed, timeouts, onSLO, late, critTotal, critOnSLO atomic.Uint64
	sloNs := int64(*sloMs * 1e6)
	timeoutDur := time.Duration(*timeoutMs * 1e6)

	var wg sync.WaitGroup
	// Bounded goroutine pool fed strictly at open-loop monotonic schedule timestamps
	// so stalled responses never pause future arrivals (zero Coordinated Omission).
	t0 := time.Now()
	var dispatchAttempt func(schedTime time.Time, prio, path string, attempt int, resolved *atomic.Bool)
	dispatchAttempt = func(schedTime time.Time, prio, path string, attempt int, resolved *atomic.Bool) {
		defer wg.Done()
		attempts.Add(1)
		ctx, cancel := context.WithTimeout(context.Background(), timeoutDur)
		defer cancel()

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, *target+path, nil)
		if err != nil {
			timeouts.Add(1)
			return
		}
		req.Header.Set("X-ATCD-Priority", prio)
		resp, err := client.Do(req)
		doneTime := time.Now()
		latNs := doneTime.Sub(schedTime).Nanoseconds()

		if err != nil {
			latHist.RecordNs(latNs)
			timeouts.Add(1)
			if attempt < *maxRetries && time.Since(t0) < time.Duration(*durationS*1e9) {
				backoffMs := *retryBaseMs * float64(int(1)<<attempt) * rand.Float64()
				wg.Add(1)
				time.AfterFunc(time.Duration(backoffMs*1e6), func() {
					// Next attempt schedules from its own wakeup timestamp.
					dispatchAttempt(time.Now(), prio, path, attempt+1, resolved)
				})
			}
			return
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()

		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusServiceUnavailable {
			shed.Add(1)
			return
		}
		if resp.StatusCode >= 500 {
			latHist.RecordNs(latNs)
			timeouts.Add(1)
			return
		}

		latHist.RecordNs(latNs)
		if latNs <= sloNs {
			if resolved.CompareAndSwap(false, true) {
				onSLO.Add(1)
				if prio == "critical" {
					critOnSLO.Add(1)
				}
			}
		} else {
			late.Add(1)
		}
	}

	for _, item := range schedule {
		targetTime := t0.Add(time.Duration(item.offsetNs))
		if d := time.Until(targetTime); d > 0 {
			time.Sleep(d)
		}
		if item.prio == "critical" {
			critTotal.Add(1)
		}
		var resolved atomic.Bool
		wg.Add(1)
		go dispatchAttempt(targetTime, item.prio, item.path, 0, &resolved)
	}
	wg.Wait()

	var counts [hist.NumBuckets]uint64
	totalSamples, _ := latHist.SnapshotAndReset(&counts)
	ct := critTotal.Load()
	cos := critOnSLO.Load()
	critPct := 0.0
	if ct > 0 {
		critPct = 100.0 * float64(cos) / float64(ct)
	}

	out := summaryJSON{
		TargetURL:       *target,
		DurationS:       *durationS,
		PrimaryArrivals: uint64(len(schedule)),
		TotalAttempts:   attempts.Load(),
		FastShed:        shed.Load(),
		Timeouts:        timeouts.Load(),
		CompletedOnSLO:  onSLO.Load(),
		CompletedLate:   late.Load(),
		SLOGoodputRPS:   float64(onSLO.Load()) / *durationS,
		CriticalOnSLO:   cos,
		CriticalTotal:   ct,
		CriticalPct:     critPct,
		P50Ms:           hist.QuantileMs(&counts, totalSamples, 0.50),
		P95Ms:           hist.QuantileMs(&counts, totalSamples, 0.95),
		P99Ms:           hist.QuantileMs(&counts, totalSamples, 0.99),
		P999Ms:          hist.QuantileMs(&counts, totalSamples, 0.999),
	}
	raw, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(raw))
}
