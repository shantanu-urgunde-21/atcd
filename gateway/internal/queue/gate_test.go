package queue

import (
	"context"
	"testing"
	"time"
)

func TestTierLimitsAndPriorityParsing(t *testing.T) {
	if ParsePriority("", "/checkout") != PriorityCritical {
		t.Fatal("expected /checkout to be critical")
	}
	if ParsePriority("sheddable", "/checkout") != PrioritySheddable {
		t.Fatal("expected header override to sheddable")
	}
	if TierLimit(10, PriorityCritical) != 10 {
		t.Fatalf("expected critical limit 10, got %d", TierLimit(10, PriorityCritical))
	}
	if TierLimit(10, PriorityHigh) != 9 {
		t.Fatalf("expected high limit 9, got %d", TierLimit(10, PriorityHigh))
	}
	if TierLimit(10, PrioritySheddable) != 7 {
		t.Fatalf("expected sheddable limit 7, got %d", TierLimit(10, PrioritySheddable))
	}
}

func TestLIFOMicroQueueAndSojournExpiry(t *testing.T) {
	var g WorkerGate
	ctx := context.Background()

	// Fill C_t = 1 active slot.
	if _, ok := g.Acquire(ctx, PriorityCritical, 1, 2, int64(50*time.Millisecond)); !ok {
		t.Fatal("expected first slot to succeed")
	}

	// Sheddable never enters micro-queue.
	if _, ok := g.Acquire(ctx, PrioritySheddable, 1, 2, int64(50*time.Millisecond)); ok {
		t.Fatal("expected sheddable to fast-shed when full")
	}

	res1 := make(chan bool, 1)
	res2 := make(chan bool, 1)
	go func() {
		_, ok := g.Acquire(ctx, PriorityHigh, 1, 2, int64(200*time.Millisecond))
		res1 <- ok
	}()
	time.Sleep(5 * time.Millisecond)
	go func() {
		_, ok := g.Acquire(ctx, PriorityHigh, 1, 2, int64(200*time.Millisecond))
		res2 <- ok
	}()
	time.Sleep(10 * time.Millisecond)

	// Releasing once should wake the NEWEST waiter (res2) via LIFO.
	g.Release(int64(200 * time.Millisecond))
	if !<-res2 {
		t.Fatal("expected newest LIFO waiter res2 to acquire")
	}
	g.Release(int64(200 * time.Millisecond))
	if !<-res1 {
		t.Fatal("expected res1 to acquire after second release")
	}
	g.Release(int64(200 * time.Millisecond))
}

func BenchmarkGateAcquireRelease(b *testing.B) {
	var g WorkerGate
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if !g.TryAcquireImmediate(15) {
			b.Fatal("unexpected acquire failure")
		}
		g.Release(0)
	}
}
