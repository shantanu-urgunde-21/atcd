package hist

import (
	"math/bits"
	"sync/atomic"
)

const (
	NumBuckets   = 2048
	LinearCount  = 100
	LinearStepNs = int64(10_000)    // 10 us
	LogBaseNs    = int64(1_000_000) // 1 ms
	SubBits      = 6
	SubBins      = 1 << SubBits // 64 sub-bins per octave
)

// Histogram is a lock-free, zero-allocation log-linear latency histogram
// matching Python's sim.metrics.LogLinearHistogram.
type Histogram struct {
	buckets [NumBuckets]atomic.Uint64
	_       [56]byte
	total   atomic.Uint64
	_       [56]byte
	sumNs   atomic.Uint64
}

func bucketIndex(latNs int64) int {
	if latNs <= 0 {
		return 0
	}
	if latNs < LogBaseNs {
		return int(latNs / LinearStepNs)
	}
	scaled := uint64(latNs / LogBaseNs)
	octave := bits.Len64(scaled) - 1
	base := LogBaseNs << octave
	sub := int(((latNs - base) * SubBins) / base)
	idx := LinearCount + octave*SubBins + sub
	if idx >= NumBuckets {
		return NumBuckets - 1
	}
	return idx
}

func bucketBoundsNs(idx int) (int64, int64) {
	if idx < LinearCount {
		lo := int64(idx) * LinearStepNs
		return lo, lo + LinearStepNs
	}
	rel := idx - LinearCount
	octave := rel / SubBins
	sub := rel % SubBins
	base := LogBaseNs << octave
	step := base / SubBins
	if step < 1 {
		step = 1
	}
	lo := base + int64(sub)*step
	return lo, lo + step
}

// RecordNs records a single latency observation with zero heap allocations.
func (h *Histogram) RecordNs(latNs int64) {
	if latNs < 0 {
		latNs = 0
	}
	idx := bucketIndex(latNs)
	h.buckets[idx].Add(1)
	h.total.Add(1)
	h.sumNs.Add(uint64(latNs))
}

// SnapshotAndReset swaps out all bucket counters into dst and resets the histogram.
func (h *Histogram) SnapshotAndReset(dst *[NumBuckets]uint64) (total uint64, sumNs uint64) {
	var seen uint64
	for i := 0; i < NumBuckets; i++ {
		c := h.buckets[i].Swap(0)
		dst[i] = c
		seen += c
	}
	h.total.Store(0)
	sum := h.sumNs.Swap(0)
	return seen, sum
}

// QuantileMs interpolates quantile q in [0, 1] from a snapshotted bucket array.
func QuantileMs(counts *[NumBuckets]uint64, total uint64, q float64) float64 {
	if total == 0 {
		return 0.0
	}
	if q < 0.0 {
		q = 0.0
	} else if q > 1.0 {
		q = 1.0
	}
	target := q * float64(total)
	if target < 1.0 {
		target = 1.0
	}
	var cum uint64
	for i := 0; i < NumBuckets; i++ {
		c := counts[i]
		if c == 0 {
			continue
		}
		prev := cum
		cum += c
		if float64(cum) >= target {
			lo, hi := bucketBoundsNs(i)
			frac := (target - float64(prev)) / float64(c)
			estNs := float64(lo) + frac*float64(hi-lo)
			return estNs / 1_000_000.0
		}
	}
	lo, hi := bucketBoundsNs(NumBuckets - 1)
	return 0.5 * float64(lo+hi) / 1_000_000.0
}
