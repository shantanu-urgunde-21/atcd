package inference

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

const (
	ObsDim      = 20
	HiddenDim   = 64
	NumAlpha    = 7
	NumDeltaR   = 6
)

var (
	DeltaAlpha = [NumAlpha]float64{-0.40, -0.25, -0.10, 0.0, 0.10, 0.25, 0.50}
	DeltaR     = [NumDeltaR]int{-2, -1, 0, 1, 2, 4}
	DirectAlpha = [NumAlpha]float64{0.40, 0.60, 0.80, 1.00, 1.20, 1.50, 1.80}
)

type bundleJSON struct {
	Meta struct {
		Mode              string `json:"mode"`
		ZeroPipelineState bool   `json:"zero_pipeline_state"`
	} `json:"meta"`
	ObsRMS struct {
		Mean  []float64 `json:"mean"`
		Var   []float64 `json:"var"`
		Count float64   `json:"count"`
	} `json:"obs_rms"`
	Weights struct {
		FC1Weight       [][]float32 `json:"fc1_weight"`
		FC1Bias         []float32   `json:"fc1_bias"`
		FC2Weight       [][]float32 `json:"fc2_weight"`
		FC2Bias         []float32   `json:"fc2_bias"`
		HeadAlphaWeight [][]float32 `json:"head_alpha_weight"`
		HeadAlphaBias   []float32   `json:"head_alpha_bias"`
		HeadRWeight     [][]float32 `json:"head_r_weight"`
		HeadRBias       []float32   `json:"head_r_bias"`
	} `json:"weights"`
}

// MLPActor stores the exported 20 -> 64 -> 64 -> (7, 6) Tanh MLP in fixed value arrays
// so Forward executes completely on the stack with zero heap allocations.
type MLPActor struct {
	Mode              string
	ZeroPipelineState bool

	Mean     [ObsDim]float64
	InvStd   [ObsDim]float64
	InvOOD   [ObsDim]float64
	RMSCount float64

	W1 [HiddenDim][ObsDim]float32
	B1 [HiddenDim]float32
	W2 [HiddenDim][HiddenDim]float32
	B2 [HiddenDim]float32
	WA [NumAlpha][HiddenDim]float32
	BA [NumAlpha]float32
	WR [NumDeltaR][HiddenDim]float32
	BR [NumDeltaR]float32
}

func LoadBundle(path string) (*MLPActor, error) {
	rawBytes, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var b bundleJSON
	if err := json.Unmarshal(rawBytes, &b); err != nil {
		return nil, err
	}
	if len(b.ObsRMS.Mean) != ObsDim || len(b.ObsRMS.Var) != ObsDim {
		return nil, fmt.Errorf("invalid obs_rms dimensions")
	}
	if len(b.Weights.FC1Weight) != HiddenDim || len(b.Weights.FC2Weight) != HiddenDim ||
		len(b.Weights.HeadAlphaWeight) != NumAlpha || len(b.Weights.HeadRWeight) != NumDeltaR {
		return nil, fmt.Errorf("invalid actor weight dimensions")
	}

	m := &MLPActor{
		Mode:              b.Meta.Mode,
		ZeroPipelineState: b.Meta.ZeroPipelineState,
		RMSCount:          b.ObsRMS.Count,
	}
	if m.Mode == "" {
		m.Mode = "residual"
	}
	for i := 0; i < ObsDim; i++ {
		m.Mean[i] = b.ObsRMS.Mean[i]
		v := b.ObsRMS.Var[i]
		m.InvStd[i] = 1.0 / math.Sqrt(v+1e-8)
		vFloor := v
		if vFloor < 1e-2 {
			vFloor = 1e-2
		}
		m.InvOOD[i] = 1.0 / math.Sqrt(vFloor)
	}
	for i := 0; i < HiddenDim; i++ {
		copy(m.W1[i][:], b.Weights.FC1Weight[i])
		m.B1[i] = b.Weights.FC1Bias[i]
		copy(m.W2[i][:], b.Weights.FC2Weight[i])
		m.B2[i] = b.Weights.FC2Bias[i]
	}
	for i := 0; i < NumAlpha; i++ {
		copy(m.WA[i][:], b.Weights.HeadAlphaWeight[i])
		m.BA[i] = b.Weights.HeadAlphaBias[i]
	}
	for i := 0; i < NumDeltaR; i++ {
		copy(m.WR[i][:], b.Weights.HeadRWeight[i])
		m.BR[i] = b.Weights.HeadRBias[i]
	}
	return m, nil
}

// NormalizeAndMaxZ normalizes raw state into [-5, 5] and computes the OOD max |z| score.
func (m *MLPActor) NormalizeAndMaxZ(raw *[ObsDim]float32) (norm [ObsDim]float32, maxZ float64) {
	for i := 0; i < ObsDim; i++ {
		x := float64(raw[i])
		if math.IsNaN(x) || math.IsInf(x, 0) {
			maxZ = math.Inf(1)
			norm[i] = 0
			continue
		}
		z := (x - m.Mean[i]) * m.InvStd[i]
		if z > 5.0 {
			z = 5.0
		} else if z < -5.0 {
			z = -5.0
		}
		norm[i] = float32(z)

		if m.RMSCount >= 2.0 {
			oz := math.Abs((x - m.Mean[i]) * m.InvOOD[i])
			if oz > maxZ {
				maxZ = oz
			}
		}
	}
	return norm, maxZ
}

// Forward runs the 20 -> 64 -> 64 -> (7, 6) Tanh MLP strictly on the stack (0 allocs/op).
func (m *MLPActor) Forward(norm *[ObsDim]float32) (logitsAlpha [NumAlpha]float32, logitsR [NumDeltaR]float32) {
	var h1 [HiddenDim]float32
	for i := 0; i < HiddenDim; i++ {
		acc := m.B1[i]
		row := &m.W1[i]
		for j := 0; j < ObsDim; j++ {
			acc += row[j] * norm[j]
		}
		h1[i] = float32(math.Tanh(float64(acc)))
	}

	var h2 [HiddenDim]float32
	for i := 0; i < HiddenDim; i++ {
		acc := m.B2[i]
		row := &m.W2[i]
		for j := 0; j < HiddenDim; j++ {
			acc += row[j] * h1[j]
		}
		h2[i] = float32(math.Tanh(float64(acc)))
	}

	for i := 0; i < NumAlpha; i++ {
		acc := m.BA[i]
		row := &m.WA[i]
		for j := 0; j < HiddenDim; j++ {
			acc += row[j] * h2[j]
		}
		logitsAlpha[i] = acc
	}
	for i := 0; i < NumDeltaR; i++ {
		acc := m.BR[i]
		row := &m.WR[i]
		for j := 0; j < HiddenDim; j++ {
			acc += row[j] * h2[j]
		}
		logitsR[i] = acc
	}
	return logitsAlpha, logitsR
}

func (m *MLPActor) ActDeterministic(norm *[ObsDim]float32) (int, int) {
	la, lr := m.Forward(norm)
	bestA := 0
	for i := 1; i < NumAlpha; i++ {
		if la[i] > la[bestA] {
			bestA = i
		}
	}
	bestR := 0
	for i := 1; i < NumDeltaR; i++ {
		if lr[i] > lr[bestR] {
			bestR = i
		}
	}
	return bestA, bestR
}
