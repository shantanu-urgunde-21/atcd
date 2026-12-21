package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand/v2"
	"net/http"
	"sort"
	"strconv"
	"sync/atomic"
	"time"

	atcdv1 "github.com/shantanu-urgunde-21/atcd/gen/go/atcd/v1"
	"github.com/shantanu-urgunde-21/atcd/gateway/internal/hist"
	"github.com/shantanu-urgunde-21/atcd/gateway/internal/orchestrator"
	"github.com/shantanu-urgunde-21/atcd/gateway/internal/queue"
	"github.com/shantanu-urgunde-21/atcd/gateway/internal/worker"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

type PolicyState struct {
	Epoch          uint64
	ReceivedMonoNs int64
	LeaseTTLNs     int64
	MaxConc        int64
	MaxQueue       int64
	TargetReplicas uint32
	Mode           atcdv1.ControlMode
}

type TelemetryBank struct {
	arrivals       atomic.Uint64
	admitted       atomic.Uint64
	fastShed       atomic.Uint64
	completedOnSLO atomic.Uint64
	completedLate  atomic.Uint64
	timeouts       atomic.Uint64
	critOnSLO      atomic.Uint64
	critShed       atomic.Uint64
	queueWaitNs    atomic.Uint64
	queueWaitCount atomic.Uint64
	latHist        hist.Histogram
	svcHist        hist.Histogram
}

type Gateway struct {
	policy     atomic.Pointer[PolicyState]
	fallback   *PolicyState
	orch       orchestrator.Orchestrator
	transport  *http.Transport
	sloNs      int64
	sojournNs  int64
	activeBank atomic.Uint32
	banks      [2]TelemetryBank

	// Global cumulative Prometheus counters
	reqTotal          atomic.Uint64
	shedTotal         atomic.Uint64
	onSLOCumulative   atomic.Uint64
	leaseExpiredTotal atomic.Uint64
	ewmaSvcMsBits     atomic.Uint64 // float64 bits
}

func (g *Gateway) activePolicy(nowNs int64) (*PolicyState, bool) {
	snap := g.policy.Load()
	if snap == nil || (nowNs-snap.ReceivedMonoNs) > snap.LeaseTTLNs {
		return g.fallback, true
	}
	return snap, false
}

func pickP2C(ready []*orchestrator.ManagedWorker) *orchestrator.ManagedWorker {
	m := len(ready)
	if m == 0 {
		return nil
	}
	if m == 1 {
		return ready[0]
	}
	if m == 2 {
		if ready[0].Gate.Load() <= ready[1].Gate.Load() {
			return ready[0]
		}
		return ready[1]
	}
	i := rand.IntN(m)
	j := rand.IntN(m - 1)
	if j >= i {
		j++
	}
	a, b := ready[i], ready[j]
	if a.Gate.Load() <= b.Gate.Load() {
		return a
	}
	return b
}

func (g *Gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	reqStart := time.Now()
	nowNs := reqStart.UnixNano()
	bank := &g.banks[g.activeBank.Load()&1]

	g.reqTotal.Add(1)
	bank.arrivals.Add(1)

	prio := queue.ParsePriority(r.Header.Get("X-ATCD-Priority"), r.URL.Path)
	pol, expired := g.activePolicy(nowNs)
	if expired {
		g.leaseExpiredTotal.Add(1)
	}
	ready := g.orch.ReadySnapshot()

	target := pickP2C(ready)
	if target == nil {
		bank.fastShed.Add(1)
		g.shedTotal.Add(1)
		if prio == queue.PriorityCritical {
			bank.critShed.Add(1)
		}
		http.Error(w, "no ready workers", http.StatusServiceUnavailable)
		return
	}

	waitNs, ok := target.Gate.Acquire(r.Context(), prio, pol.MaxConc, pol.MaxQueue, g.sojournNs)
	if !ok {
		bank.fastShed.Add(1)
		g.shedTotal.Add(1)
		if prio == queue.PriorityCritical {
			bank.critShed.Add(1)
		}
		http.Error(w, "overloaded", http.StatusTooManyRequests)
		return
	}
	defer target.Gate.Release(g.sojournNs)

	bank.admitted.Add(1)
	if waitNs > 0 {
		bank.queueWaitNs.Add(uint64(waitNs))
	}
	bank.queueWaitCount.Add(1)

	outReq := r.Clone(r.Context())
	outReq.URL.Scheme = target.TargetURL.Scheme
	outReq.URL.Host = target.TargetURL.Host
	outReq.RequestURI = ""

	beStart := time.Now()
	resp, err := g.transport.RoundTrip(outReq)
	beNs := time.Since(beStart).Nanoseconds()
	totalNs := time.Since(reqStart).Nanoseconds()

	bank.svcHist.RecordNs(beNs)
	bank.latHist.RecordNs(totalNs)

	if err != nil || resp.StatusCode >= 500 {
		if resp != nil {
			_ = resp.Body.Close()
		}
		bank.timeouts.Add(1)
		http.Error(w, "upstream error", http.StatusGatewayTimeout)
		return
	}
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.Copy(io.Discard, resp.Body)

	if resp.StatusCode >= 400 {
		bank.timeouts.Add(1)
		w.WriteHeader(resp.StatusCode)
		return
	}

	if totalNs <= g.sloNs {
		bank.completedOnSLO.Add(1)
		g.onSLOCumulative.Add(1)
		if prio == queue.PriorityCritical {
			bank.critOnSLO.Add(1)
		}
	} else {
		bank.completedLate.Add(1)
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

func (g *Gateway) buildWindow(seq uint64, windowMs uint32) *atcdv1.TelemetryWindow {
	// Flip active telemetry bank offline so ServeHTTP never waits on snapshot reads.
	prevIdx := g.activeBank.Swap(1 - (g.activeBank.Load() & 1)) & 1
	b := &g.banks[prevIdx]

	var latCounts, svcCounts [hist.NumBuckets]uint64
	latTotal, _ := b.latHist.SnapshotAndReset(&latCounts)
	svcTotal, svcSum := b.svcHist.SnapshotAndReset(&svcCounts)

	p50 := hist.QuantileMs(&latCounts, latTotal, 0.50)
	p95 := hist.QuantileMs(&latCounts, latTotal, 0.95)
	p99 := hist.QuantileMs(&latCounts, latTotal, 0.99)

	if svcTotal > 0 {
		meanSvcMs := (float64(svcSum) / float64(svcTotal)) / 1e6
		prev := math.Float64frombits(g.ewmaSvcMsBits.Load())
		if prev <= 0 {
			prev = meanSvcMs
		}
		next := 0.80*prev + 0.20*meanSvcMs
		g.ewmaSvcMsBits.Store(math.Float64bits(next))
	}

	pool := g.orch.PoolSnapshot()
	pol := g.policy.Load()
	denomConc := float64(g.fallback.MaxConc)
	if pol != nil && pol.MaxConc > 0 {
		denomConc = float64(pol.MaxConc)
	}
	var utils []float64
	for _, mw := range pool.ReadyWorkers {
		utils = append(utils, float64(mw.Gate.InFlight())/denomConc)
	}
	uMin, uP50, uP90, uMax := quantiles(utils)

	qwSum := b.queueWaitNs.Swap(0)
	qwCnt := b.queueWaitCount.Swap(0)
	meanQwMs := 0.0
	if qwCnt > 0 {
		meanQwMs = (float64(qwSum) / float64(qwCnt)) / 1e6
	}

	return &atcdv1.TelemetryWindow{
		SeqId:                seq,
		WindowEndUnixMs:      time.Now().UnixMilli(),
		WindowDurationMs:     windowMs,
		ArrivalsTotal:        b.arrivals.Swap(0),
		AdmittedTotal:        b.admitted.Swap(0),
		FastShedTotal:        b.fastShed.Swap(0),
		CompletedOnSlo:       b.completedOnSLO.Swap(0),
		CompletedLate:        b.completedLate.Swap(0),
		TimeoutsAndErrors:    b.timeouts.Swap(0),
		CriticalOnSlo:        b.critOnSLO.Swap(0),
		CriticalShed:         b.critShed.Swap(0),
		P50LatencyMs:         p50,
		P95LatencyMs:         p95,
		P99LatencyMs:         p99,
		EwmaServiceMs:        math.Float64frombits(g.ewmaSvcMsBits.Load()),
		MeanQueueWaitMs:      meanQwMs,
		UtilMin:              uMin,
		UtilP50:              uP50,
		UtilP90:              uP90,
		UtilMax:              uMax,
		ActiveReadyReplicas:  uint32(len(pool.ReadyWorkers)),
		WarmingBucketShort:   pool.WarmingBucketShort,
		WarmingBucketMid:     pool.WarmingBucketMid,
		WarmingBucketLong:    pool.WarmingBucketLong,
	}
}

func quantiles(xs []float64) (float64, float64, float64, float64) {
	if len(xs) == 0 {
		return 0, 0, 0, 0
	}
	sort.Float64s(xs)
	n := len(xs)
	p50 := xs[(n-1)*50/100]
	p90 := xs[(n-1)*90/100]
	return xs[0], p50, p90, xs[n-1]
}

func (g *Gateway) runControlClient(ctx context.Context, addr string, tickMs uint32) {
	var seq atomic.Uint64
	var lastEpoch uint64

	for ctx.Err() == nil {
		conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
		if err != nil {
			time.Sleep(500 * time.Millisecond)
			continue
		}
		client := atcdv1.NewTrafficControlServiceClient(conn)
		stream, err := client.ControlStream(ctx)
		if err != nil {
			_ = conn.Close()
			time.Sleep(500 * time.Millisecond)
			continue
		}

		recvDone := make(chan struct{})
		go func() {
			defer close(recvDone)
			for {
				snap, rerr := stream.Recv()
				if rerr != nil {
					return
				}
				if snap.Epoch <= lastEpoch {
					continue
				}
				lastEpoch = snap.Epoch
				next := &PolicyState{
					Epoch:          snap.Epoch,
					ReceivedMonoNs: time.Now().UnixNano(),
					LeaseTTLNs:     int64(snap.LeaseTtlMs) * int64(time.Millisecond),
					MaxConc:        int64(snap.PerReplicaConcurrencyLimit),
					MaxQueue:       int64(snap.MaxWaitQueuePerReplica),
					TargetReplicas: snap.TargetReplicas,
					Mode:           snap.Mode,
				}
				g.policy.Store(next)
				g.orch.ScaleTo(int(snap.TargetReplicas))
			}
		}()

		ticker := time.NewTicker(time.Duration(tickMs) * time.Millisecond)
		sendFailed := false
		for !sendFailed {
			select {
			case <-ctx.Done():
				sendFailed = true
			case <-recvDone:
				sendFailed = true
			case <-ticker.C:
				win := g.buildWindow(seq.Add(1), tickMs)
				if serr := stream.Send(win); serr != nil {
					sendFailed = true
				}
			}
		}
		ticker.Stop()
		_ = stream.CloseSend()
		<-recvDone
		_ = conn.Close()
		time.Sleep(250 * time.Millisecond)
	}
}

func main() {
	listenAddr := flag.String("listen", ":8080", "gateway HTTP listen address")
	metricsAddr := flag.String("metrics-addr", ":9091", "Prometheus /metrics HTTP address")
	atcdAddr := flag.String("atcd-addr", "unix:///tmp/atcd.sock", "gRPC ATCD daemon address")
	tickMs := flag.Uint("tick-ms", 200, "telemetry window cadence in ms")
	sloMs := flag.Float64("slo-ms", 150.0, "SLO latency threshold in ms")
	bootMs := flag.Int("boot-ms", 8000, "worker cold-start delay in ms")
	rMin := flag.Int("r-min", 2, "minimum replicas")
	rInit := flag.Int("r-init", 4, "initial replicas")
	rMax := flag.Int("r-max", 20, "maximum replicas")
	workerMode := flag.String("worker-mode", "usl-synthetic", "worker mode: usl-synthetic | cpu-lock-real")
	baseMs := flag.Float64("worker-base-ms", 20.0, "worker single-slot latency in ms")
	orchKind := flag.String("orchestrator", "process", "worker orchestrator: process | docker")
	dockerImage := flag.String("docker-image", "deploy-worker:latest", "worker container image for -orchestrator=docker")
	dockerCPUs := flag.String("docker-cpus", "0.5", "per-container CPU limit for -orchestrator=docker")
	flag.Parse()

	var (
		orch orchestrator.Orchestrator
		err  error
	)
	if *orchKind == "docker" {
		orch, err = orchestrator.NewDockerOrchestrator(orchestrator.DockerConfig{
			Image:         *dockerImage,
			CPUs:          *dockerCPUs,
			Memory:        "256m",
			WorkerMode:    *workerMode,
			BaseServiceMS: *baseMs,
			DBPoolSize:    12,
			BootDelay:     time.Duration(*bootMs) * time.Millisecond,
			RMin:          *rMin,
			RInit:         *rInit,
			RMax:          *rMax,
		})
	} else {
		orch, err = orchestrator.NewProcessOrchestrator(
			*rMin,
			*rMax,
			*rInit,
			time.Duration(*bootMs)*time.Millisecond,
			worker.Config{
				Mode:     *workerMode,
				BaseMs:   *baseMs,
				USLSigma: 0.02,
				USLKappa: 0.004,
			},
		)
	}
	if err != nil {
		log.Fatalf("init orchestrator (%s): %v", *orchKind, err)
	}
	defer orch.Shutdown()

	fallback := &PolicyState{
		Epoch:          0,
		ReceivedMonoNs: time.Now().UnixNano(),
		LeaseTTLNs:     int64(time.Hour),
		MaxConc:        15,
		MaxQueue:       4,
		TargetReplicas: uint32(*rInit),
		Mode:           atcdv1.ControlMode_CONTROL_MODE_FALLBACK,
	}

	gw := &Gateway{
		fallback: fallback,
		orch:     orch,
		transport: &http.Transport{
			MaxIdleConns:        2048,
			MaxIdleConnsPerHost: 512,
			IdleConnTimeout:     90 * time.Second,
			DisableCompression:  true,
		},
		sloNs:     int64(*sloMs * 1e6),
		sojournNs: int64(0.20 * (*sloMs) * 1e6),
	}
	gw.ewmaSvcMsBits.Store(math.Float64bits(*baseMs))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go gw.runControlClient(ctx, *atcdAddr, uint32(*tickMs))

	go func() {
		mux := http.NewServeMux()
		mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			pool := orch.PoolSnapshot()
			pol, isFallback := gw.activePolicy(time.Now().UnixNano())
			fbGauge := 0
			if isFallback {
				fbGauge = 1
			}
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_requests_total counter\natcd_gateway_requests_total %d\n", gw.reqTotal.Load())
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_fast_shed_total counter\natcd_gateway_fast_shed_total %d\n", gw.shedTotal.Load())
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_on_slo_total counter\natcd_gateway_on_slo_total %d\n", gw.onSLOCumulative.Load())
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_lease_expired_total counter\natcd_gateway_lease_expired_total %d\n", gw.leaseExpiredTotal.Load())
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_concurrency_limit gauge\natcd_gateway_concurrency_limit %d\n", pol.MaxConc)
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_ready_replicas gauge\natcd_gateway_ready_replicas %d\n", len(pool.ReadyWorkers))
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_warming_replicas gauge\natcd_gateway_warming_replicas %d\n", pool.WarmingBucketShort+pool.WarmingBucketMid+pool.WarmingBucketLong)
			_, _ = fmt.Fprintf(w, "# TYPE atcd_gateway_fallback_active gauge\natcd_gateway_fallback_active %d\n", fbGauge)
		})
		mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("ok"))
		})
		mux.HandleFunc("/fault", func(w http.ResponseWriter, r *http.Request) {
			factor := 0.20
			if q := r.URL.Query().Get("factor"); q != "" {
				if parsed, perr := strconv.ParseFloat(q, 64); perr == nil && parsed > 0 {
					factor = parsed
				}
			}
			durMs := 3000
			if q := r.URL.Query().Get("dur_ms"); q != "" {
				if parsed, perr := strconv.Atoi(q); perr == nil && parsed > 0 {
					durMs = parsed
				}
			}
			dur := time.Duration(durMs) * time.Millisecond
			ready := orch.ReadySnapshot()
			injected := 0
			for i := 0; i < len(ready); i++ {
				if ierr := orch.InjectFault(i, factor, dur); ierr == nil {
					injected++
				}
			}
			w.WriteHeader(http.StatusOK)
			_, _ = fmt.Fprintf(w, "injected=%d factor=%.3f dur_ms=%d\n", injected, factor, durMs)
		})
		log.Printf("gateway metrics listening on %s", *metricsAddr)
		log.Fatal(http.ListenAndServe(*metricsAddr, mux))
	}()

	srv := &http.Server{
		Addr:              *listenAddr,
		Handler:           gw,
		ReadHeaderTimeout: 2 * time.Second,
	}
	log.Printf("gateway HTTP listening on %s -> daemon %s (r_init=%d boot_ms=%d)", *listenAddr, *atcdAddr, *rInit, *bootMs)
	log.Fatal(srv.ListenAndServe())
}
