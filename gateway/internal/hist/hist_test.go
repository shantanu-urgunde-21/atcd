package hist

import (
	"math"
	"testing"
)

func TestHistogramAccuracyAndReset(t *testing.T) {
	var h Histogram
	// Record 1000 samples linearly spaced from 1ms to 100ms
	for i := 1; i <= 1000; i++ {
		h.RecordNs(int64(i) * 100_000) // 0.1ms .. 100.0ms
	}

	var snap [NumBuckets]uint64
	total, sumNs := h.SnapshotAndReset(&snap)
	if total != 1000 {
		t.Fatalf("expected total=1000, got %d", total)
	}
	if sumNs == 0 {
		t.Fatalf("expected non-zero sumNs")
	}

	p50 := QuantileMs(&snap, total, 0.50)
	p99 := QuantileMs(&snap, total, 0.99)
	if math.Abs(p50-50.0) > 1.5 {
		t.Fatalf("p50 out of expected range: got %.2f ms", p50)
	}
	if math.Abs(p99-99.0) > 2.5 {
		t.Fatalf("p99 out of expected range: got %.2f ms", p99)
	}

	total2, _ := h.SnapshotAndReset(&snap)
	if total2 != 0 {
		t.Fatalf("expected reset histogram to have 0 samples, got %d", total2)
	}
}

func BenchmarkHistogramRecord(b *testing.B) {
	var h Histogram
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		h.RecordNs(int64((i%500)+1) * 100_000)
	}
}
