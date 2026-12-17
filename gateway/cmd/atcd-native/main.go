package main

import (
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"time"

	atcdv1 "github.com/shantanu-urgunde-21/atcd/gen/go/atcd/v1"
	"github.com/shantanu-urgunde-21/atcd/gateway/internal/inference"
	"google.golang.org/grpc"
)

type daemonServer struct {
	atcdv1.UnimplementedTrafficControlServiceServer
	actor      *inference.MLPActor
	initR      int
	decisions  atomic.Uint64
	fallbacks  atomic.Uint64
	lastConc   atomic.Uint64
	lastReplicas atomic.Uint64
}

func (s *daemonServer) ControlStream(stream atcdv1.TrafficControlService_ControlStreamServer) error {
	ctrl := inference.NewNativeController(s.actor, s.initR)
	for {
		win, err := stream.Recv()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		nowMs := time.Now().UnixMilli()
		snap := ctrl.OnTelemetry(win, nowMs)
		s.decisions.Add(1)
		s.lastConc.Store(uint64(snap.PerReplicaConcurrencyLimit))
		s.lastReplicas.Store(uint64(snap.TargetReplicas))
		if snap.Mode == atcdv1.ControlMode_CONTROL_MODE_FALLBACK {
			s.fallbacks.Add(1)
		}
		if err := stream.Send(snap); err != nil {
			return err
		}
	}
}

func listenAddr(addr string) (net.Listener, error) {
	if strings.HasPrefix(addr, "unix://") {
		sock := strings.TrimPrefix(addr, "unix://")
		_ = os.Remove(sock)
		return net.Listen("unix", sock)
	}
	return net.Listen("tcp", addr)
}

func main() {
	grpcAddr := flag.String("grpc-addr", "unix:///tmp/atcd.sock", "gRPC listen address (unix://... or host:port)")
	metricsAddr := flag.String("metrics-addr", ":9092", "Prometheus /metrics HTTP address")
	policyPath := flag.String("policy", "artifacts/policy_residual_ppo.json", "path to exported policy JSON")
	initR := flag.Int("init-r", 4, "initial replica count")
	flag.Parse()

	actor, err := inference.LoadBundle(*policyPath)
	if err != nil {
		log.Fatalf("load policy bundle %s: %v", *policyPath, err)
	}

	srv := &daemonServer{actor: actor, initR: *initR}

	go func() {
		mux := http.NewServeMux()
		mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			_, _ = fmt.Fprintf(w, "# TYPE atcd_daemon_decisions_total counter\natcd_daemon_decisions_total %d\n", srv.decisions.Load())
			_, _ = fmt.Fprintf(w, "# TYPE atcd_daemon_fallbacks_total counter\natcd_daemon_fallbacks_total %d\n", srv.fallbacks.Load())
			_, _ = fmt.Fprintf(w, "# TYPE atcd_daemon_concurrency_limit gauge\natcd_daemon_concurrency_limit %d\n", srv.lastConc.Load())
			_, _ = fmt.Fprintf(w, "# TYPE atcd_daemon_target_replicas gauge\natcd_daemon_target_replicas %d\n", srv.lastReplicas.Load())
		})
		mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("ok"))
		})
		log.Printf("atcd-native metrics listening on %s", *metricsAddr)
		log.Fatal(http.ListenAndServe(*metricsAddr, mux))
	}()

	lis, err := listenAddr(*grpcAddr)
	if err != nil {
		log.Fatalf("listen %s: %v", *grpcAddr, err)
	}
	grpcSrv := grpc.NewServer()
	atcdv1.RegisterTrafficControlServiceServer(grpcSrv, srv)
	log.Printf("atcd-native gRPC listening on %s (policy=%s mode=%s)", *grpcAddr, *policyPath, actor.Mode)
	log.Fatal(grpcSrv.Serve(lis))
}
