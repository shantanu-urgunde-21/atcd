package main

import (
	"flag"
	"log"
	"net/http"
	"time"

	"github.com/shantanu-urgunde-21/atcd/gateway/internal/worker"
)

func main() {
	addr := flag.String("addr", ":8081", "HTTP listen address")
	mode := flag.String("mode", "usl-synthetic", "worker mode: usl-synthetic | cpu-lock-real")
	baseMs := flag.Float64("base-ms", 20.0, "baseline request latency in ms")
	sigma := flag.Float64("usl-sigma", 0.02, "Gunther USL sigma contention")
	kappa := flag.Float64("usl-kappa", 0.004, "Gunther USL kappa coherency penalty")
	dbPool := flag.Int64("db-pool-size", 12, "shared DB pool semaphore in cpu-lock-real mode (0=disabled)")
	bootMs := flag.Int("boot-ms", 0, "simulated cold-start readiness delay in ms")
	flag.Parse()

	h := worker.NewHandler(worker.Config{
		Mode:       *mode,
		BaseMs:     *baseMs,
		USLSigma:   *sigma,
		USLKappa:   *kappa,
		DBPoolSize: *dbPool,
	}, *bootMs <= 0)

	if *bootMs > 0 {
		go func() {
			time.Sleep(time.Duration(*bootMs) * time.Millisecond)
			h.SetReady(true)
			log.Printf("worker ready after %dms cold start", *bootMs)
		}()
	}

	srv := &http.Server{
		Addr:              *addr,
		Handler:           h.Routes(),
		ReadHeaderTimeout: 2 * time.Second,
	}
	log.Printf("worker listening on %s (mode=%s base_ms=%.1f)", *addr, *mode, *baseMs)
	log.Fatal(srv.ListenAndServe())
}
