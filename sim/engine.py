from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

import numpy as np

from atcd.v1 import control_pb2
from sim.metrics import EpisodeMetrics, LogLinearHistogram, summarize_episode
from sim.trace import (
    NS_PER_MS,
    NS_PER_S,
    CRNStreams,
    ExogenousTrace,
    FaultSpec,
    Priority,
    ScenarioConfig,
    keyed_retry_backoff_ns,
    keyed_rogue_retry_u01,
)


class WorkerStatus(IntEnum):
    WARMING = 0
    READY = 1
    DRAINING = 2
    STOPPED = 3


class EventKind(IntEnum):
    PRIMARY_ARRIVAL = 0
    RETRY_ARRIVAL = 1
    DEPARTURE = 2
    CLIENT_TIMEOUT = 3
    BOOT_DONE = 4
    FAST_TICK = 5
    CONTROL_DELIVER = 6
    FAULT_UPDATE = 7


@dataclass
class ActiveRequest:
    req_id: int
    attempt: int
    priority: int
    attempt_arrival_ns: int
    primary_arrival_ns: int
    work_units: float
    target_v: float
    timed_out: bool = False
    finished: bool = False


@dataclass
class QueuedRequest:
    req_id: int
    attempt: int
    priority: int
    attempt_arrival_ns: int
    primary_arrival_ns: int
    work_units: float


@dataclass
class WorkerNode:
    worker_id: int
    status: WorkerStatus
    boot_start_ns: int
    boot_done_ns: int
    ready_since_ns: int = 0
    speed_factor: float = 1.0
    virtual_work: float = 0.0
    last_v_ns: int = 0
    last_slot_rate_per_ns: float = 0.0
    sched_gen: int = 0
    active_heap: list[tuple[float, int, ActiveRequest]] = field(default_factory=list)
    active_count: int = 0
    wait_deque: deque[QueuedRequest] = field(default_factory=deque)
    in_flight_peak: int = 0


class Controller(Protocol):
    """Protocol shared by baseline controllers, RL policies, and live gRPC client."""

    def on_telemetry(self, window: control_pb2.TelemetryWindow, now_ms: int) -> control_pb2.PolicySnapshot:
        ...


class SimulatorEngine:
    """Continuous-time min-heap DES with Gunther USL contention, LIFO-CoDel queue,
    criticality watermarks, silent-timeout zombie execution, and split-stream CRN.
    """

    def __init__(
        self,
        cfg: ScenarioConfig,
        trace: ExogenousTrace,
        *,
        fast_tick_ms: int = 200,
        init_concurrency_limit: int | None = None,
        init_wait_queue: int | None = None,
        wait_queue_ratio: float = 0.25,
        sojourn_ratio: float = 0.20,
    ) -> None:
        self.cfg = cfg
        self.trace = trace
        self.fast_tick_ns = int(fast_tick_ms) * NS_PER_MS
        self.wait_queue_ratio = wait_queue_ratio
        self.sojourn_limit_ns = int(round(sojourn_ratio * cfg.slo_ns))

        # Routing & fault streams come from independent CRN child RNGs.
        streams = CRNStreams.from_seed(trace.seed + 10_007)
        self.routing_rng = streams.arrival_rng
        self.fault_rng = streams.fault_rng

        # Active policy snapshot state enforced by gateway.
        c_init = cfg.c_nom if init_concurrency_limit is None else init_concurrency_limit
        q_init = (
            int(math.ceil(wait_queue_ratio * c_init))
            if init_wait_queue is None
            else init_wait_queue
        )
        self.policy_limit = max(1, int(c_init))
        self.policy_wait_queue = max(0, int(q_init))
        self.target_replicas = int(cfg.r_init)

        # Simulation clock and event queue: (time_ns, kind, seq, payload)
        self.now_ns: int = 0
        self._event_seq: int = 0
        self._events: list[tuple[int, int, int, object]] = []

        # Worker pool state
        self._next_worker_id: int = 0
        self._boot_draw_idx: int = 0
        self.workers: dict[int, WorkerNode] = {}
        self.ready_ids: list[int] = []
        self.warming_ids: set[int] = set()
        self.draining_ids: set[int] = set()

        for _ in range(cfg.r_init):
            wid = self._spawn_worker(now_ns=0, ready_immediately=True)
            self.ready_ids.append(wid)

        # Primary request completion tracking (to credit SLO-goodput at most once per primary req)
        self._primary_resolved: bytearray = bytearray(len(trace))

        # Fault state
        self._global_stall_factor: float = 1.0
        self._active_db_cap: float | None = None
        self._straggler_assignments: dict[int, set[int]] = {}

        # Global episode metrics
        self.total_attempts: int = 0
        self.admitted_attempts: int = 0
        self.fast_shed_total: int = 0
        self.completed_on_slo: int = 0
        self.completed_late: int = 0
        self.timeouts_and_errors: int = 0
        self.critical_arrivals: int = int(np.sum(trace.priority == int(Priority.CRITICAL)))
        self.critical_on_slo: int = 0
        self.critical_shed: int = 0
        self.episode_hist = LogLinearHistogram()

        # Resource billing & flap tracking
        self._last_billing_ns: int = 0
        self.billed_replica_seconds: float = 0.0
        self.total_replica_delta_abs: int = 0
        self.macro_ticks: int = 0
        self.shield_clamped_ticks: int = 0
        self.shield_fallback_ticks: int = 0

        # Per-window telemetry accumulators
        self._win_seq: int = 0
        self._win_arrivals: int = 0
        self._win_admitted: int = 0
        self._win_fast_shed: int = 0
        self._win_on_slo: int = 0
        self._win_late: int = 0
        self._win_timeouts: int = 0
        self._win_crit_on_slo: int = 0
        self._win_crit_shed: int = 0
        self._win_queue_wait_ns_sum: int = 0
        self._win_queue_wait_count: int = 0
        self._win_hist = LogLinearHistogram()
        self._ewma_service_ms: float = 1000.0 / max(cfg.mu_0, 1e-6)
        self._last_policy_epoch: int = -1

        # Seed initial events
        self._trace_cursor: int = 0
        if len(trace) > 0:
            self._push_event(int(trace.arrival_ns[0]), EventKind.PRIMARY_ARRIVAL, 0)
        self._push_event(self.fast_tick_ns, EventKind.FAST_TICK, None)

        for idx, fault in enumerate(cfg.faults):
            self._push_event(fault.start_ns, EventKind.FAULT_UPDATE, (idx, True))
            self._push_event(fault.end_ns, EventKind.FAULT_UPDATE, (idx, False))

    def _push_event(self, time_ns: int, kind: EventKind, payload: object) -> None:
        self._event_seq += 1
        heapq.heappush(self._events, (time_ns, int(kind), self._event_seq, payload))

    def _spawn_worker(self, now_ns: int, ready_immediately: bool) -> int:
        wid = self._next_worker_id
        self._next_worker_id += 1
        if ready_immediately:
            node = WorkerNode(
                worker_id=wid,
                status=WorkerStatus.READY,
                boot_start_ns=now_ns,
                boot_done_ns=now_ns,
                ready_since_ns=now_ns,
                last_v_ns=now_ns,
            )
            self.workers[wid] = node
            return wid

        idx = self._boot_draw_idx % len(self.trace.boot_durations_ns)
        self._boot_draw_idx += 1
        boot_dur = int(self.trace.boot_durations_ns[idx])
        boot_done = now_ns + boot_dur
        node = WorkerNode(
            worker_id=wid,
            status=WorkerStatus.WARMING,
            boot_start_ns=now_ns,
            boot_done_ns=boot_done,
            last_v_ns=now_ns,
        )
        self.workers[wid] = node
        self.warming_ids.add(wid)
        self._push_event(boot_done, EventKind.BOOT_DONE, wid)
        return wid

    def _worker_raw_rate(self, w: WorkerNode, now_ns: int) -> float:
        n = w.active_count
        if n <= 0:
            return 0.0
        sigma = self.cfg.usl_sigma
        kappa = self.cfg.usl_kappa
        denom = 1.0 + sigma * (n - 1) + kappa * n * (n - 1)
        rate = (n * self.cfg.mu_0) / max(denom, 1e-9)

        # Warm-up ramp factor
        if self.cfg.warmup_ramp_ns > 0 and w.ready_since_ns > 0:
            elapsed = now_ns - w.ready_since_ns
            if elapsed < self.cfg.warmup_ramp_ns:
                frac = max(0.0, elapsed / float(self.cfg.warmup_ramp_ns))
                ramp = self.cfg.warmup_init_factor + (1.0 - self.cfg.warmup_init_factor) * frac
                rate *= ramp

        rate *= w.speed_factor * self._global_stall_factor
        return max(rate, 1e-9)

    def _sync_all_active_rates(self, now_ns: int, target_wids: list[int] | None = None) -> None:
        """Advance virtual work and reschedule next departure for affected workers."""
        wids = list(self.ready_ids) + list(self.draining_ids) if target_wids is None else target_wids
        if self._active_db_cap is not None and target_wids is not None:
            # Shared DB cap couples rates across all active workers.
            wids = list(self.ready_ids) + list(self.draining_ids)

        raw_rates: dict[int, float] = {}
        total_raw = 0.0
        for wid in wids:
            w = self.workers.get(wid)
            if w is None or w.status in (WorkerStatus.WARMING, WorkerStatus.STOPPED):
                continue
            dt = now_ns - w.last_v_ns
            if dt > 0 and w.last_slot_rate_per_ns > 0.0:
                w.virtual_work += dt * w.last_slot_rate_per_ns
            w.last_v_ns = now_ns
            if w.active_count > 0:
                r = self._worker_raw_rate(w, now_ns)
                raw_rates[wid] = r
                total_raw += r
            else:
                w.last_slot_rate_per_ns = 0.0

        db_scale = 1.0
        if self._active_db_cap is not None and total_raw > self._active_db_cap > 0.0:
            db_scale = self._active_db_cap / total_raw

        for wid, raw_r in raw_rates.items():
            w = self.workers[wid]
            eff_r = raw_r * db_scale
            slot_rate_ns = (eff_r / w.active_count) / float(NS_PER_S)
            w.last_slot_rate_per_ns = slot_rate_ns
            w.sched_gen += 1
            while w.active_heap and w.active_heap[0][2].finished:
                heapq.heappop(w.active_heap)
            if w.active_heap and slot_rate_ns > 0.0:
                head_target_v, _, head_req = w.active_heap[0]
                rem_v = max(0.0, head_target_v - w.virtual_work)
                dep_ns = now_ns + max(1, int(math.ceil(rem_v / slot_rate_ns)))
                self._push_event(dep_ns, EventKind.DEPARTURE, (wid, w.sched_gen, head_req))

    def _update_billing(self, now_ns: int) -> None:
        dt = now_ns - self._last_billing_ns
        if dt > 0:
            allocated = len(self.ready_ids) + len(self.warming_ids)
            self.billed_replica_seconds += allocated * (dt / float(NS_PER_S))
            self._last_billing_ns = now_ns

    def _pick_p2c_worker(self) -> WorkerNode | None:
        m = len(self.ready_ids)
        if m == 0:
            return None
        if m == 1:
            return self.workers[self.ready_ids[0]]
        if m == 2:
            a, b = self.workers[self.ready_ids[0]], self.workers[self.ready_ids[1]]
        else:
            i = int(self.routing_rng.integers(0, m))
            j = int(self.routing_rng.integers(0, m - 1))
            if j >= i:
                j += 1
            a, b = self.workers[self.ready_ids[i]], self.workers[self.ready_ids[j]]
        load_a = a.active_count + len(a.wait_deque)
        load_b = b.active_count + len(b.wait_deque)
        return a if load_a <= load_b else b

    @staticmethod
    def _tier_limit(max_conc: int, priority: int) -> int:
        if priority == int(Priority.CRITICAL):
            return max_conc
        if priority == int(Priority.HIGH):
            return max(1, (max_conc * 9 + 9) // 10)
        return max(1, (max_conc * 7 + 9) // 10)

    def _record_shed(self, req_id: int, attempt: int, priority: int, now_ns: int) -> None:
        self.fast_shed_total += 1
        self._win_fast_shed += 1
        if priority == int(Priority.CRITICAL):
            self.critical_shed += 1
            self._win_crit_shed += 1
        if self.cfg.rogue_retry_prob > 0.0 and attempt < self.cfg.max_retries:
            if keyed_rogue_retry_u01(self.trace.seed, req_id, attempt + 1) < self.cfg.rogue_retry_prob:
                backoff = keyed_retry_backoff_ns(
                    self.trace.seed, req_id, attempt + 1, self.cfg.retry_base_ns
                )
                self._push_event(now_ns + max(1, backoff), EventKind.RETRY_ARRIVAL, (req_id, attempt + 1))

    def _admit_to_worker(
        self,
        w: WorkerNode,
        req_id: int,
        attempt: int,
        priority: int,
        attempt_arrival_ns: int,
        primary_arrival_ns: int,
        work_units: float,
        now_ns: int,
        schedule_timeout: bool = True,
    ) -> None:
        self._sync_all_active_rates(now_ns, [w.worker_id])
        target_v = w.virtual_work + work_units
        req = ActiveRequest(
            req_id=req_id,
            attempt=attempt,
            priority=priority,
            attempt_arrival_ns=attempt_arrival_ns,
            primary_arrival_ns=primary_arrival_ns,
            work_units=work_units,
            target_v=target_v,
        )
        w.active_count += 1
        if w.active_count > w.in_flight_peak:
            w.in_flight_peak = w.active_count
        self._event_seq += 1
        heapq.heappush(w.active_heap, (target_v, self._event_seq, req))
        self._sync_all_active_rates(now_ns, [w.worker_id])

        if schedule_timeout:
            self._push_event(
                attempt_arrival_ns + self.cfg.client_timeout_ns,
                EventKind.CLIENT_TIMEOUT,
                req,
            )

    def _purge_expired_queue(self, w: WorkerNode, now_ns: int) -> None:
        if self.sojourn_limit_ns <= 0:
            return
        while w.wait_deque and (now_ns - w.wait_deque[0].attempt_arrival_ns) > self.sojourn_limit_ns:
            expired = w.wait_deque.popleft()
            self._record_shed(expired.req_id, expired.attempt, expired.priority, now_ns)

    def _handle_arrival(
        self, req_id: int, attempt: int, primary_arrival_ns: int, work_units: float, priority: int, now_ns: int
    ) -> None:
        self.total_attempts += 1
        self._win_arrivals += 1

        w = self._pick_p2c_worker()
        if w is None:
            self._record_shed(req_id, attempt, priority, now_ns)
            return

        self._purge_expired_queue(w, now_ns)
        tier_cap = self._tier_limit(self.policy_limit, priority)

        if w.active_count < tier_cap:
            self.admitted_attempts += 1
            self._win_admitted += 1
            self._win_queue_wait_count += 1
            self._admit_to_worker(
                w, req_id, attempt, priority, now_ns, primary_arrival_ns, work_units, now_ns
            )
            return

        # Try bounded LIFO-CoDel micro-queue if configured and request is not sheddable under overflow.
        if self.policy_wait_queue > 0 and priority <= int(Priority.HIGH):
            if len(w.wait_deque) >= self.policy_wait_queue:
                dropped = w.wait_deque.popleft()
                self._record_shed(dropped.req_id, dropped.attempt, dropped.priority, now_ns)
            w.wait_deque.append(
                QueuedRequest(
                    req_id=req_id,
                    attempt=attempt,
                    priority=priority,
                    attempt_arrival_ns=now_ns,
                    primary_arrival_ns=primary_arrival_ns,
                    work_units=work_units,
                )
            )
            return

        self._record_shed(req_id, attempt, priority, now_ns)

    def _handle_departure(self, wid: int, sched_gen: int, req: ActiveRequest, now_ns: int) -> None:
        w = self.workers.get(wid)
        if w is None or sched_gen != w.sched_gen or req.finished:
            return

        self._sync_all_active_rates(now_ns, [wid])
        req.finished = True
        w.active_count = max(0, w.active_count - 1)

        lat_ns = max(1, now_ns - req.attempt_arrival_ns)
        lat_ms = lat_ns / float(NS_PER_MS)
        self._ewma_service_ms = 0.90 * self._ewma_service_ms + 0.10 * lat_ms

        if not req.timed_out:
            self._win_hist.record_ns(lat_ns)
            self.episode_hist.record_ns(lat_ns)
            if lat_ns <= self.cfg.slo_ns:
                if not self._primary_resolved[req.req_id]:
                    self._primary_resolved[req.req_id] = 1
                    self.completed_on_slo += 1
                    self._win_on_slo += 1
                    if req.priority == int(Priority.CRITICAL):
                        self.critical_on_slo += 1
                        self._win_crit_on_slo += 1
            else:
                self.completed_late += 1
                self._win_late += 1

        # Admitting from bounded LIFO micro-queue if ready and capacity allows.
        if w.status == WorkerStatus.READY:
            self._purge_expired_queue(w, now_ns)
            while w.wait_deque:
                nxt = w.wait_deque.pop()  # LIFO: freshest item enters worker first
                if w.active_count < self._tier_limit(self.policy_limit, nxt.priority):
                    self.admitted_attempts += 1
                    self._win_admitted += 1
                    wait_ns = max(0, now_ns - nxt.attempt_arrival_ns)
                    self._win_queue_wait_ns_sum += wait_ns
                    self._win_queue_wait_count += 1
                    self._admit_to_worker(
                        w,
                        nxt.req_id,
                        nxt.attempt,
                        nxt.priority,
                        nxt.attempt_arrival_ns,
                        nxt.primary_arrival_ns,
                        nxt.work_units,
                        now_ns,
                        schedule_timeout=True,
                    )
                    break
                self._record_shed(nxt.req_id, nxt.attempt, nxt.priority, now_ns)
        elif w.status == WorkerStatus.DRAINING:
            while w.wait_deque:
                rem = w.wait_deque.popleft()
                self._record_shed(rem.req_id, rem.attempt, rem.priority, now_ns)
            if w.active_count == 0:
                w.status = WorkerStatus.STOPPED
                self.draining_ids.discard(wid)

        self._sync_all_active_rates(now_ns, [wid])

    def _handle_client_timeout(self, req: ActiveRequest, now_ns: int) -> None:
        if req.finished or req.timed_out:
            return
        req.timed_out = True
        self.timeouts_and_errors += 1
        self._win_timeouts += 1
        lat_ns = max(1, now_ns - req.attempt_arrival_ns)
        self._win_hist.record_ns(lat_ns)
        self.episode_hist.record_ns(lat_ns)
        if req.attempt < self.cfg.max_retries:
            backoff = keyed_retry_backoff_ns(
                self.trace.seed, req.req_id, req.attempt + 1, self.cfg.retry_base_ns
            )
            self._push_event(now_ns + max(1, backoff), EventKind.RETRY_ARRIVAL, (req.req_id, req.attempt + 1))

    def scale_to(self, target_replicas: int, now_ns: int) -> None:
        """Adjust active + warming worker pool toward target_replicas."""
        self._update_billing(now_ns)
        target = max(self.cfg.r_min, min(self.cfg.r_max, int(target_replicas)))
        prev = self.target_replicas
        self.target_replicas = target
        current_alloc = len(self.ready_ids) + len(self.warming_ids)
        if target == current_alloc:
            return
        self.total_replica_delta_abs += abs(target - prev)

        if target > current_alloc:
            for _ in range(target - current_alloc):
                self._spawn_worker(now_ns, ready_immediately=False)
            return

        to_remove = current_alloc - target
        # Cancel newest warming workers first before draining ready workers.
        if to_remove > 0 and self.warming_ids:
            warming_sorted = sorted(
                self.warming_ids,
                key=lambda wid: self.workers[wid].boot_start_ns,
                reverse=True,
            )
            for wid in warming_sorted:
                if to_remove == 0:
                    break
                self.warming_ids.remove(wid)
                self.workers[wid].status = WorkerStatus.STOPPED
                to_remove -= 1

        if to_remove > 0 and len(self.ready_ids) > self.cfg.r_min:
            # Drain least-loaded ready workers first while preserving r_min.
            ready_sorted = sorted(
                self.ready_ids,
                key=lambda wid: self.workers[wid].active_count + len(self.workers[wid].wait_deque),
            )
            for wid in ready_sorted:
                if to_remove == 0 or len(self.ready_ids) <= self.cfg.r_min:
                    break
                self.ready_ids.remove(wid)
                w = self.workers[wid]
                while w.wait_deque:
                    rem = w.wait_deque.popleft()
                    self._record_shed(rem.req_id, rem.attempt, rem.priority, now_ns)
                if w.active_count == 0:
                    w.status = WorkerStatus.STOPPED
                else:
                    w.status = WorkerStatus.DRAINING
                    self.draining_ids.add(wid)
                to_remove -= 1

    def apply_policy(self, snap: control_pb2.PolicySnapshot, now_ns: int) -> None:
        self.policy_limit = max(self.cfg.c_min, min(self.cfg.c_max, int(snap.per_replica_concurrency_limit)))
        self.policy_wait_queue = max(0, int(snap.max_wait_queue_per_replica))
        self.scale_to(int(snap.target_replicas), now_ns)

        if snap.epoch != self._last_policy_epoch:
            self._last_policy_epoch = int(snap.epoch)
            self.macro_ticks += 1
            if snap.mode == control_pb2.CONTROL_MODE_SHIELD_CLAMPED:
                self.shield_clamped_ticks += 1
            elif snap.mode == control_pb2.CONTROL_MODE_FALLBACK:
                self.shield_fallback_ticks += 1

    def _build_telemetry_window(self, now_ns: int) -> control_pb2.TelemetryWindow:
        self._win_seq += 1
        utils = [
            self.workers[wid].active_count / float(max(self.policy_limit, 1))
            for wid in self.ready_ids
        ]
        if utils:
            u_arr = np.asarray(utils, dtype=np.float64)
            u_min, u_p50, u_p90, u_max = (
                float(np.min(u_arr)),
                float(np.percentile(u_arr, 50)),
                float(np.percentile(u_arr, 90)),
                float(np.max(u_arr)),
            )
        else:
            u_min = u_p50 = u_p90 = u_max = 0.0

        tau_ref_ns = max(1, int(round(self.cfg.boot_median_s * NS_PER_S)))
        t1, t2 = tau_ref_ns / 3.0, 2.0 * tau_ref_ns / 3.0
        b_short = b_mid = b_long = 0
        for wid in self.warming_ids:
            rem = max(0, self.workers[wid].boot_done_ns - now_ns)
            if rem <= t1:
                b_short += 1
            elif rem <= t2:
                b_mid += 1
            else:
                b_long += 1

        mean_qw_ms = (
            (self._win_queue_wait_ns_sum / max(self._win_queue_wait_count, 1)) / float(NS_PER_MS)
        )

        msg = control_pb2.TelemetryWindow(
            seq_id=self._win_seq,
            window_end_unix_ms=now_ns // NS_PER_MS,
            window_duration_ms=self.fast_tick_ns // NS_PER_MS,
            arrivals_total=self._win_arrivals,
            admitted_total=self._win_admitted,
            fast_shed_total=self._win_fast_shed,
            completed_on_slo=self._win_on_slo,
            completed_late=self._win_late,
            timeouts_and_errors=self._win_timeouts,
            critical_on_slo=self._win_crit_on_slo,
            critical_shed=self._win_crit_shed,
            p50_latency_ms=self._win_hist.quantile_ms(0.50),
            p95_latency_ms=self._win_hist.quantile_ms(0.95),
            p99_latency_ms=self._win_hist.quantile_ms(0.99),
            ewma_service_ms=self._ewma_service_ms,
            mean_queue_wait_ms=mean_qw_ms,
            util_min=u_min,
            util_p50=u_p50,
            util_p90=u_p90,
            util_max=u_max,
            active_ready_replicas=len(self.ready_ids),
            warming_bucket_short=b_short,
            warming_bucket_mid=b_mid,
            warming_bucket_long=b_long,
        )

        # Reset per-window accumulators.
        self._win_arrivals = 0
        self._win_admitted = 0
        self._win_fast_shed = 0
        self._win_on_slo = 0
        self._win_late = 0
        self._win_timeouts = 0
        self._win_crit_on_slo = 0
        self._win_crit_shed = 0
        self._win_queue_wait_ns_sum = 0
        self._win_queue_wait_count = 0
        self._win_hist.reset()
        return msg

    def _apply_fault_update(self, idx: int, activate: bool, now_ns: int) -> None:
        fault: FaultSpec = self.cfg.faults[idx]
        if fault.kind == "global_stall":
            self._global_stall_factor = fault.speed_factor if activate else 1.0
        elif fault.kind == "db_bottleneck":
            self._active_db_cap = fault.total_db_mu if activate else None
        elif fault.kind == "straggler":
            if activate:
                pool = list(self.ready_ids)
                k = max(1, int(round(fault.fraction * len(pool))))
                chosen = set(int(x) for x in self.fault_rng.choice(pool, size=min(k, len(pool)), replace=False))
                self._straggler_assignments[idx] = chosen
                for wid in chosen:
                    if wid in self.workers:
                        self.workers[wid].speed_factor = fault.speed_factor
            else:
                for wid in self._straggler_assignments.pop(idx, set()):
                    if wid in self.workers:
                        self.workers[wid].speed_factor = 1.0
        self._sync_all_active_rates(now_ns)

    def step_until(
        self, target_ns: int, controller: Controller | None = None
    ) -> control_pb2.TelemetryWindow | None:
        """Advance DES until target_ns, returning the latest TelemetryWindow if any."""
        latest_window: control_pb2.TelemetryWindow | None = None
        end_ns = min(target_ns, self.cfg.duration_ns)

        while self._events and self._events[0][0] <= end_ns:
            ev_ns, kind_i, _, payload = heapq.heappop(self._events)
            self.now_ns = ev_ns
            kind = EventKind(kind_i)

            if kind == EventKind.PRIMARY_ARRIVAL:
                req_id = int(payload)  # type: ignore[arg-type]
                self._handle_arrival(
                    req_id=req_id,
                    attempt=0,
                    primary_arrival_ns=ev_ns,
                    work_units=float(self.trace.work_units[req_id]),
                    priority=int(self.trace.priority[req_id]),
                    now_ns=ev_ns,
                )
                nxt_id = req_id + 1
                if nxt_id < len(self.trace):
                    self._push_event(int(self.trace.arrival_ns[nxt_id]), EventKind.PRIMARY_ARRIVAL, nxt_id)

            elif kind == EventKind.RETRY_ARRIVAL:
                req_id, attempt = payload  # type: ignore[misc]
                self._handle_arrival(
                    req_id=int(req_id),
                    attempt=int(attempt),
                    primary_arrival_ns=int(self.trace.arrival_ns[req_id]),
                    work_units=float(self.trace.work_units[req_id]),
                    priority=int(self.trace.priority[req_id]),
                    now_ns=ev_ns,
                )

            elif kind == EventKind.DEPARTURE:
                wid, gen, req = payload  # type: ignore[misc]
                self._handle_departure(int(wid), int(gen), req, ev_ns)

            elif kind == EventKind.CLIENT_TIMEOUT:
                self._handle_client_timeout(payload, ev_ns)  # type: ignore[arg-type]

            elif kind == EventKind.BOOT_DONE:
                wid = int(payload)  # type: ignore[arg-type]
                w = self.workers.get(wid)
                if w is not None and w.status == WorkerStatus.WARMING:
                    self._update_billing(ev_ns)
                    self.warming_ids.discard(wid)
                    w.status = WorkerStatus.READY
                    w.ready_since_ns = ev_ns
                    w.last_v_ns = ev_ns
                    self.ready_ids.append(wid)

            elif kind == EventKind.FAST_TICK:
                # Advance warmup ramps and emit lagged telemetry window.
                self._sync_all_active_rates(ev_ns)
                win = self._build_telemetry_window(ev_ns)
                latest_window = win
                if controller is not None:
                    deliver_ns = ev_ns + self.cfg.obs_lag_ns
                    if deliver_ns <= self.cfg.duration_ns:
                        self._push_event(deliver_ns, EventKind.CONTROL_DELIVER, win)
                nxt_tick = ev_ns + self.fast_tick_ns
                if nxt_tick <= self.cfg.duration_ns:
                    self._push_event(nxt_tick, EventKind.FAST_TICK, None)

            elif kind == EventKind.CONTROL_DELIVER:
                if controller is not None:
                    snap = controller.on_telemetry(payload, ev_ns // NS_PER_MS)  # type: ignore[arg-type]
                    self.apply_policy(snap, ev_ns)

            elif kind == EventKind.FAULT_UPDATE:
                idx, activate = payload  # type: ignore[misc]
                self._apply_fault_update(int(idx), bool(activate), ev_ns)

        self.now_ns = end_ns
        return latest_window

    def run(self, controller: Controller | None = None) -> EpisodeMetrics:
        """Run full episode to cfg.duration_ns and return summary metrics."""
        self.step_until(self.cfg.duration_ns, controller=controller)
        self._update_billing(self.cfg.duration_ns)
        return summarize_episode(
            scenario=self.cfg.name,
            seed=self.trace.seed,
            duration_s=self.cfg.duration_s,
            primary_arrivals=len(self.trace),
            total_attempts=self.total_attempts,
            admitted_attempts=self.admitted_attempts,
            fast_shed_total=self.fast_shed_total,
            completed_on_slo=self.completed_on_slo,
            completed_late=self.completed_late,
            timeouts_and_errors=self.timeouts_and_errors,
            critical_arrivals=self.critical_arrivals,
            critical_on_slo=self.critical_on_slo,
            critical_shed=self.critical_shed,
            latency_hist=self.episode_hist,
            billed_replica_seconds=self.billed_replica_seconds,
            total_replica_delta_abs=self.total_replica_delta_abs,
            macro_ticks=self.macro_ticks,
            shield_clamped_ticks=self.shield_clamped_ticks,
            shield_fallback_ticks=self.shield_fallback_ticks,
        )
