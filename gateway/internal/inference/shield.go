package inference

import (
	"fmt"
	"math"
	"strings"
	"time"

	atcdv1 "github.com/shantanu-urgunde-21/atcd/gen/go/atcd/v1"
)

type AnchorConfig struct {
	RhoTarget       float64
	CNom            int
	SRefMs          float64
	LambdaNomRps    float64
	WaitQueueRatio  float64
	SLOMs           float64
	FastTickMs      int
	SlowTickMs      int
}

func DefaultAnchorConfig() AnchorConfig {
	return AnchorConfig{
		RhoTarget:      0.75,
		CNom:           15,
		SRefMs:         42.4,
		LambdaNomRps:   1400.0,
		WaitQueueRatio: 0.25,
		SLOMs:          150.0,
		FastTickMs:     200,
		SlowTickMs:     2000,
	}
}

type StateAggregator struct {
	Cfg               AnchorConfig
	LambdaOffered1s   float64
	LambdaOffered10s  float64
	LambdaAdmitted1s  float64
	EwmaServiceMs     float64
	initialized       bool
}

func NewStateAggregator(cfg AnchorConfig) *StateAggregator {
	return &StateAggregator{
		Cfg:           cfg,
		EwmaServiceMs: 20.0,
	}
}

func (a *StateAggregator) Observe(win *atcdv1.TelemetryWindow) {
	dtS := float64(win.WindowDurationMs) / 1000.0
	if dtS < 1e-3 {
		dtS = 1e-3
	}
	offeredRps := float64(win.ArrivalsTotal) / dtS
	admittedRps := float64(win.AdmittedTotal) / dtS
	alpha1s := 1.0 - math.Exp(-dtS/1.0)
	alpha10s := 1.0 - math.Exp(-dtS/10.0)

	if !a.initialized {
		a.LambdaOffered1s = offeredRps
		a.LambdaOffered10s = offeredRps
		a.LambdaAdmitted1s = admittedRps
		if win.EwmaServiceMs > 0 {
			a.EwmaServiceMs = win.EwmaServiceMs
		}
		a.initialized = true
		return
	}
	a.LambdaOffered1s += alpha1s * (offeredRps - a.LambdaOffered1s)
	a.LambdaOffered10s += alpha10s * (offeredRps - a.LambdaOffered10s)
	a.LambdaAdmitted1s += alpha1s * (admittedRps - a.LambdaAdmitted1s)
	if win.EwmaServiceMs > 0 {
		a.EwmaServiceMs = win.EwmaServiceMs
	}
}

func (a *StateAggregator) ConcurrencyFromAlpha(alpha float64, cMin, cMax int) int {
	denom := a.EwmaServiceMs
	if denom < a.Cfg.SRefMs {
		denom = a.Cfg.SRefMs
	}
	scale := a.Cfg.SRefMs / denom
	cVal := int(math.Floor(alpha * float64(a.Cfg.CNom) * scale))
	if cVal < cMin {
		return cMin
	}
	if cVal > cMax {
		return cMax
	}
	return cVal
}

func (a *StateAggregator) AnchorProposal(rMin, rMax, cMin, cMax int) (int, int) {
	sHat := a.EwmaServiceMs
	if sHat < 1.0 {
		sHat = 1.0
	}
	sHatS := sHat / 1000.0
	cBase := a.ConcurrencyFromAlpha(1.0, cMin, cMax)

	neededConc := a.LambdaOffered1s * sHatS
	denom := a.Cfg.RhoTarget * float64(a.Cfg.CNom)
	if denom < 1.0 {
		denom = 1.0
	}
	rAnchor := int(math.Ceil(neededConc / denom))
	if rAnchor < rMin {
		rAnchor = rMin
	} else if rAnchor > rMax {
		rAnchor = rMax
	}
	return cBase, rAnchor
}

func (a *StateAggregator) BuildState(
	win *atcdv1.TelemetryWindow,
	prevC, cMax, rMax int,
	cooldownRemS, scaleDownCooldownS, stalenessMs float64,
) [ObsDim]float32 {
	lamNom := math.Max(a.Cfg.LambdaNomRps, 1.0)
	slo := math.Max(a.Cfg.SLOMs, 1.0)
	rmax := math.Max(float64(rMax), 1.0)
	arrivals := math.Max(float64(win.ArrivalsTotal), 1.0)
	admitted := math.Max(float64(win.AdmittedTotal), 1.0)

	return [ObsDim]float32{
		float32(a.LambdaOffered1s / lamNom),
		float32((a.LambdaOffered1s - a.LambdaOffered10s) / lamNom),
		float32(float64(win.FastShedTotal) / arrivals),
		float32(float64(win.TimeoutsAndErrors) / admitted),
		float32(win.P50LatencyMs / slo),
		float32(win.P95LatencyMs / slo),
		float32(win.P99LatencyMs / slo),
		float32(a.EwmaServiceMs / slo),
		float32(win.MeanQueueWaitMs / slo),
		float32(win.UtilMin),
		float32(win.UtilP50),
		float32(win.UtilP90),
		float32(win.UtilMax),
		float32(float64(win.ActiveReadyReplicas) / rmax),
		float32(float64(win.WarmingBucketShort) / rmax),
		float32(float64(win.WarmingBucketMid) / rmax),
		float32(float64(win.WarmingBucketLong) / rmax),
		float32(float64(prevC) / math.Max(float64(cMax), 1.0)),
		float32(cooldownRemS / math.Max(scaleDownCooldownS, 1.0)),
		float32(stalenessMs / math.Max(float64(a.Cfg.SlowTickMs), 1.0)),
	}
}

type ShieldConfig struct {
	CMin                    int
	CMax                    int
	RMin                    int
	RMax                    int
	MaxScaleUpStep          int
	MaxScaleDownStep        int
	ScaleDownCooldownS      float64
	MaxInferenceMs          float64
	MaxStalenessTicks       int
	FastTickMs              int
	SlowTickMs              int
	LeaseTTLMs              int
	SLOMs                   float64
	WaitQueueRatio          float64
	OODZWarn                float64
	OODZHard                float64
	DBLockLatencyJump       float64
	DBLockHoldTicks         int
	RecoveryHysteresisTicks int
	CollapseP99Mult         float64
	CollapseTimeoutRate     float64
	CollapseConsecTicks     int
}

func DefaultShieldConfig() ShieldConfig {
	return ShieldConfig{
		CMin:                    2,
		CMax:                    80,
		RMin:                    2,
		RMax:                    20,
		MaxScaleUpStep:          4,
		MaxScaleDownStep:        1,
		ScaleDownCooldownS:      20.0,
		MaxInferenceMs:          15.0,
		MaxStalenessTicks:       3,
		FastTickMs:              200,
		SlowTickMs:              2000,
		LeaseTTLMs:              1000,
		SLOMs:                   150.0,
		WaitQueueRatio:          0.25,
		OODZWarn:                3.5,
		OODZHard:                5.5,
		DBLockLatencyJump:       0.30,
		DBLockHoldTicks:         5,
		RecoveryHysteresisTicks: 10,
		CollapseP99Mult:         2.0,
		CollapseTimeoutRate:     0.15,
		CollapseConsecTicks:     3,
	}
}

const (
	StateNormalRL         = "NORMAL_RL"
	StateShieldClamped    = "SHIELD_CLAMPED"
	StateFallbackBaseline = "FALLBACK_BASELINE"
	StateRecoveryProbe    = "RECOVERY_PROBE"
)

type SimplexShield struct {
	Cfg           ShieldConfig
	State         string
	Epoch         uint64
	PrevC         int
	PrevR         int
	CooldownRemS  float64
	healthyStreak int
	collapseStreak int
	dbLockTicks   int

	hasPrevMacro       bool
	prevMacroReady     int
	prevMacroGoodput   float64
	prevMacroServiceMs float64
}

func NewSimplexShield(cfg ShieldConfig, initC, initR int) *SimplexShield {
	if initC < cfg.CMin {
		initC = cfg.CMin
	} else if initC > cfg.CMax {
		initC = cfg.CMax
	}
	if initR < cfg.RMin {
		initR = cfg.RMin
	} else if initR > cfg.RMax {
		initR = cfg.RMax
	}
	return &SimplexShield{
		Cfg:   cfg,
		State: StateNormalRL,
		PrevC: initC,
		PrevR: initR,
	}
}

func (s *SimplexShield) OODTrustFactor(zMax float64) float64 {
	if math.IsNaN(zMax) || math.IsInf(zMax, 0) {
		return 0.0
	}
	if zMax <= s.Cfg.OODZWarn {
		return 1.0
	}
	if zMax >= s.Cfg.OODZHard {
		return 0.0
	}
	span := math.Max(s.Cfg.OODZHard-s.Cfg.OODZWarn, 1e-6)
	return 1.0 - (zMax-s.Cfg.OODZWarn)/span
}

func (s *SimplexShield) updateDBLock(win *atcdv1.TelemetryWindow) bool {
	dtS := math.Max(float64(win.WindowDurationMs)/1000.0, 1e-3)
	goodput := float64(win.CompletedOnSlo) / dtS
	ready := int(win.ActiveReadyReplicas)
	svc := win.EwmaServiceMs

	if s.hasPrevMacro {
		scaledUp := ready > s.prevMacroReady
		noGain := goodput <= s.prevMacroGoodput*1.01
		latJump := svc >= s.prevMacroServiceMs*(1.0+s.Cfg.DBLockLatencyJump)
		if scaledUp && noGain && latJump && win.AdmittedTotal > 0 && svc > 5.0 {
			if s.dbLockTicks < s.Cfg.DBLockHoldTicks {
				s.dbLockTicks = s.Cfg.DBLockHoldTicks
			}
		}
	}
	s.hasPrevMacro = true
	s.prevMacroReady = ready
	s.prevMacroGoodput = goodput
	s.prevMacroServiceMs = svc

	if s.dbLockTicks > 0 {
		s.dbLockTicks--
		return true
	}
	return false
}

func (s *SimplexShield) Step(
	nowMs int64,
	win *atcdv1.TelemetryWindow,
	propC, propR float64,
	anchorC, anchorR int,
	lambdaAdmittedRps, ewmaServiceMs float64,
	inferenceMs, stalenessMs, zMax float64,
	enableDBDetector bool,
) (*atcdv1.PolicySnapshot, float64, bool) {
	dtS := float64(s.Cfg.SlowTickMs) / 1000.0
	s.CooldownRemS = math.Max(0.0, s.CooldownRemS-dtS)
	s.Epoch++

	maxStaleMs := float64(s.Cfg.MaxStalenessTicks * s.Cfg.FastTickMs)
	admitted := math.Max(float64(win.AdmittedTotal), 1.0)
	timeoutRate := float64(win.TimeoutsAndErrors) / admitted
	finiteProp := !math.IsNaN(propC) && !math.IsInf(propC, 0) && !math.IsNaN(propR) && !math.IsInf(propR, 0)
	badInf := math.IsNaN(inferenceMs) || math.IsInf(inferenceMs, 0) || inferenceMs > s.Cfg.MaxInferenceMs
	stale := math.IsNaN(stalenessMs) || math.IsInf(stalenessMs, 0) || stalenessMs > maxStaleMs

	if finiteProp && (propC < float64(anchorC) || propR < float64(anchorR)) {
		if win.P99LatencyMs > s.Cfg.CollapseP99Mult*s.Cfg.SLOMs && timeoutRate > s.Cfg.CollapseTimeoutRate {
			s.collapseStreak++
		} else {
			s.collapseStreak = 0
		}
	} else {
		s.collapseStreak = 0
	}

	dbLocked := false
	if enableDBDetector {
		dbLocked = s.updateDBLock(win)
	}
	hardFault := !finiteProp || badInf || stale || s.collapseStreak >= s.Cfg.CollapseConsecTicks
	healthyTick := finiteProp && !badInf && !stale && !dbLocked &&
		win.P99LatencyMs <= s.Cfg.SLOMs && timeoutRate <= s.Cfg.CollapseTimeoutRate

	var reasons []string
	oodTrust := s.OODTrustFactor(zMax)

	if hardFault {
		s.State = StateFallbackBaseline
		s.healthyStreak = 0
		if !finiteProp {
			reasons = append(reasons, "nan_or_inf_action")
		}
		if badInf {
			reasons = append(reasons, "inference_timeout")
		}
		if stale {
			reasons = append(reasons, "stale_telemetry")
		}
		if s.collapseStreak >= s.Cfg.CollapseConsecTicks {
			reasons = append(reasons, "sustained_slo_collapse")
		}
	} else if s.State == StateFallbackBaseline || s.State == StateRecoveryProbe {
		if healthyTick {
			s.healthyStreak++
			if s.healthyStreak >= s.Cfg.RecoveryHysteresisTicks {
				s.State = StateNormalRL
				s.healthyStreak = 0
				reasons = append(reasons, "recovered_to_rl")
			} else {
				s.State = StateRecoveryProbe
				reasons = append(reasons, fmt.Sprintf("recovery_probe_%d/%d", s.healthyStreak, s.Cfg.RecoveryHysteresisTicks))
			}
		} else {
			s.State = StateFallbackBaseline
			s.healthyStreak = 0
			reasons = append(reasons, "fallback_unhealthy")
		}
	} else {
		s.State = StateNormalRL
	}

	var candC, candR float64
	if s.State == StateFallbackBaseline || s.State == StateRecoveryProbe {
		candC = float64(anchorC)
		candR = float64(anchorR)
	} else if oodTrust < 1.0 {
		candC = float64(anchorC) + oodTrust*(propC-float64(anchorC))
		candR = float64(anchorR) + oodTrust*(propR-float64(anchorR))
		s.State = StateShieldClamped
		reasons = append(reasons, fmt.Sprintf("ood_anneal_%.2f", oodTrust))
	} else {
		candC = propC
		candR = propR
	}

	cOut := int(math.Round(candC))
	rOut := int(math.Round(candR))

	if dbLocked {
		readyNow := int(win.ActiveReadyReplicas)
		if readyNow < s.Cfg.RMin {
			readyNow = s.Cfg.RMin
		}
		if rOut > readyNow {
			rOut = readyNow
		}
		cCapDB := int(math.Floor(0.8 * float64(s.PrevC)))
		if cCapDB < s.Cfg.CMin {
			cCapDB = s.Cfg.CMin
		}
		if cOut > cCapDB {
			cOut = cCapDB
		}
		if s.State == StateNormalRL {
			s.State = StateShieldClamped
		}
		reasons = append(reasons, "downstream_db_lock")
	}

	if cOut < s.Cfg.CMin {
		cOut = s.Cfg.CMin
		if s.State == StateNormalRL {
			s.State = StateShieldClamped
		}
		reasons = append(reasons, "static_bounds")
	} else if cOut > s.Cfg.CMax {
		cOut = s.Cfg.CMax
		if s.State == StateNormalRL {
			s.State = StateShieldClamped
		}
		reasons = append(reasons, "static_bounds")
	}
	if rOut < s.Cfg.RMin {
		rOut = s.Cfg.RMin
		if s.State == StateNormalRL {
			s.State = StateShieldClamped
		}
		reasons = append(reasons, "static_bounds")
	} else if rOut > s.Cfg.RMax {
		rOut = s.Cfg.RMax
		if s.State == StateNormalRL {
			s.State = StateShieldClamped
		}
		reasons = append(reasons, "static_bounds")
	}

	if !dbLocked && win.ArrivalsTotal > 0 && lambdaAdmittedRps > 0 {
		sHatS := math.Max(ewmaServiceMs, 1.0) / 1000.0
		rFloor := int(math.Ceil((lambdaAdmittedRps * sHatS) / math.Max(0.95*float64(s.Cfg.CMax), 1.0)))
		if rFloor < s.Cfg.RMin {
			rFloor = s.Cfg.RMin
		} else if rFloor > s.Cfg.RMax {
			rFloor = s.Cfg.RMax
		}
		if rOut < rFloor {
			rOut = rFloor
			if s.State == StateNormalRL {
				s.State = StateShieldClamped
			}
			reasons = append(reasons, "survival_floor")
		}
	}

	deltaR := rOut - s.PrevR
	if deltaR > s.Cfg.MaxScaleUpStep {
		rOut = s.PrevR + s.Cfg.MaxScaleUpStep
		if s.State == StateNormalRL {
			s.State = StateShieldClamped
		}
		reasons = append(reasons, "scale_up_slew")
	} else if deltaR < 0 {
		if s.CooldownRemS > 0 {
			rOut = s.PrevR
			if s.State == StateNormalRL {
				s.State = StateShieldClamped
			}
			reasons = append(reasons, "cooldown_lock")
		} else if -deltaR > s.Cfg.MaxScaleDownStep {
			rOut = s.PrevR - s.Cfg.MaxScaleDownStep
			if s.State == StateNormalRL {
				s.State = StateShieldClamped
			}
			reasons = append(reasons, "scale_down_slew")
		}
	}

	if rOut != s.PrevR {
		s.CooldownRemS = s.Cfg.ScaleDownCooldownS
	}
	s.PrevC = cOut
	s.PrevR = rOut

	pbMode := atcdv1.ControlMode_CONTROL_MODE_RL
	if s.State == StateFallbackBaseline || s.State == StateRecoveryProbe {
		pbMode = atcdv1.ControlMode_CONTROL_MODE_FALLBACK
	} else if s.State == StateShieldClamped {
		pbMode = atcdv1.ControlMode_CONTROL_MODE_SHIELD_CLAMPED
	}

	qMax := uint32(0)
	if s.Cfg.WaitQueueRatio > 0 {
		qMax = uint32(math.Ceil(s.Cfg.WaitQueueRatio * float64(cOut)))
	}
	reasonStr := "ok"
	if len(reasons) > 0 {
		reasonStr = strings.Join(reasons, ",")
	}
	snap := &atcdv1.PolicySnapshot{
		Epoch:                      s.Epoch,
		IssuedUnixMs:               nowMs,
		LeaseTtlMs:                 uint32(s.Cfg.LeaseTTLMs),
		PerReplicaConcurrencyLimit: uint32(cOut),
		TargetReplicas:             uint32(rOut),
		MaxWaitQueuePerReplica:     qMax,
		Mode:                       pbMode,
		Reason:                     reasonStr,
	}
	return snap, oodTrust, dbLocked
}

// NativeController runs exported Go MLP + StateAggregator + SimplexShield on TelemetryWindow.
type NativeController struct {
	Actor       *MLPActor
	Agg         *StateAggregator
	Shield      *SimplexShield
	lastMacroMs int64
	currAlpha   float64
	currTargetR uint32
	lastSnap    *atcdv1.PolicySnapshot
}

func NewNativeController(actor *MLPActor, initR int) *NativeController {
	acfg := DefaultAnchorConfig()
	shcfg := DefaultShieldConfig()
	return &NativeController{
		Actor:       actor,
		Agg:         NewStateAggregator(acfg),
		Shield:      NewSimplexShield(shcfg, acfg.CNom, initR),
		lastMacroMs: -1,
		currAlpha:   1.0,
		currTargetR: uint32(initR),
	}
}

func (c *NativeController) OnTelemetry(win *atcdv1.TelemetryWindow, nowMs int64) *atcdv1.PolicySnapshot {
	c.Agg.Observe(win)
	stalenessMs := math.Max(0.0, float64(nowMs-win.WindowEndUnixMs))
	cBase, rAnchor := c.Agg.AnchorProposal(c.Shield.Cfg.RMin, c.Shield.Cfg.RMax, c.Shield.Cfg.CMin, c.Shield.Cfg.CMax)

	if c.lastMacroMs < 0 || (nowMs-c.lastMacroMs) >= int64(c.Agg.Cfg.SlowTickMs) {
		c.lastMacroMs = nowMs
		raw := c.Agg.BuildState(
			win,
			c.Shield.PrevC,
			c.Shield.Cfg.CMax,
			c.Shield.Cfg.RMax,
			c.Shield.CooldownRemS,
			c.Shield.Cfg.ScaleDownCooldownS,
			stalenessMs,
		)
		if c.Actor.ZeroPipelineState {
			raw[14], raw[15], raw[16] = 0, 0, 0
		}
		norm, zMax := c.Actor.NormalizeAndMaxZ(&raw)
		t0 := time.Now()
		idxA, idxR := c.Actor.ActDeterministic(&norm)
		infMs := float64(time.Since(t0).Nanoseconds()) / 1e6

		var alphaT, propR float64
		if c.Actor.Mode == "direct" {
			alphaT = DirectAlpha[idxA]
			allocNow := int(win.ActiveReadyReplicas + win.WarmingBucketShort + win.WarmingBucketMid + win.WarmingBucketLong)
			propR = float64(allocNow + DeltaR[idxR])
		} else {
			alphaT = math.Max(0.3, math.Min(2.0, 1.0+DeltaAlpha[idxA]))
			propR = float64(rAnchor + DeltaR[idxR])
		}
		propC := float64(c.Agg.ConcurrencyFromAlpha(alphaT, c.Shield.Cfg.CMin, c.Shield.Cfg.CMax))

		snap, oodTrust, _ := c.Shield.Step(
			nowMs,
			win,
			propC,
			propR,
			cBase,
			rAnchor,
			c.Agg.LambdaAdmitted1s,
			c.Agg.EwmaServiceMs,
			infMs,
			stalenessMs,
			zMax,
			true,
		)
		if c.Shield.State == StateFallbackBaseline || c.Shield.State == StateRecoveryProbe {
			c.currAlpha = 1.0
		} else {
			c.currAlpha = 1.0 + oodTrust*(alphaT-1.0)
		}
		c.currTargetR = snap.TargetReplicas
		c.lastSnap = snap
		return snap
	}

	cFast := c.Agg.ConcurrencyFromAlpha(c.currAlpha, c.Shield.Cfg.CMin, c.Shield.Cfg.CMax)
	qMax := uint32(math.Ceil(c.Agg.Cfg.WaitQueueRatio * float64(cFast)))
	mode := atcdv1.ControlMode_CONTROL_MODE_RL
	var epoch uint64
	if c.lastSnap != nil {
		mode = c.lastSnap.Mode
		epoch = c.lastSnap.Epoch
	}
	return &atcdv1.PolicySnapshot{
		Epoch:                      epoch,
		IssuedUnixMs:               nowMs,
		LeaseTtlMs:                 uint32(c.Shield.Cfg.LeaseTTLMs),
		PerReplicaConcurrencyLimit: uint32(cFast),
		TargetReplicas:             c.currTargetR,
		MaxWaitQueuePerReplica:     qMax,
		Mode:                       mode,
		Reason:                     "rl_fast_inner",
	}
}
