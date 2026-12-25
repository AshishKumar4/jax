import Mathlib.Tactic

/-!
# A program's graphs prepared only between its executions' rendezvous never hold the driver lock against a peer

Preparing a command buffer, a CUDA graph instantiated (`cuGraphInstantiate`) or a module loaded as one is recorded
(`cuModuleLoadData`), takes the CUDA driver's process-wide lock and may wait there for work in flight on the devices,
as XLA's `RendezvousAfterExecution` (xla/service/gpu/gpu_executable.cc) says of it. A collective in flight on a device
ends only once every rank has started it, and a rank's host starts it through the driver, under the same lock. So a
preparation made while some rank has started a collective that another has not deadlocks: the preparing host holds
the lock and waits for the devices, whose collective waits for the other rank, whose host waits for the lock.

An execution of a program with collectives initializes its thunks, joins `RendezvousAfterInitialization`, submits its
work, and joins `RendezvousAfterExecution`. The stack's `third_party/xla/command_buffer_first_record.patch` records a
command buffer only as `Initialize` does, never as it executes (a while loop's next iteration after the warmup of a
buffer holding a custom call or a collective did), and `command_buffer_kernels_held.patch` loads the kernels a
graph's conditionals launch as the first command buffer is made, in `Initialize`, never as a graph is recorded.

Modelled here: `n` ranks run `E` executions, each starting one collective. A rank's place in its run is a number: of
execution `e`, `7 * e` plus its phase: initializing (0), preparing in `Initialize` (1), at the rendezvous after
initialization (2), starting its collective (3), after it (4), preparing as it executes (5), at the rendezvous after
execution (6); `7 * E` once it ran them all. Whether execution `e` prepares in `Initialize` (`init e`), whether it
prepares as it executes (`mid e`), and whether each rendezvous is joined (`meetInit`, `meetExec`) are given. A
preparation takes the lock and gives it back once every collective started has every rank's start. Proved:
- `idle_preparing`: with both rendezvous and no preparation as an execution executes, a rank preparing finds every
  collective started started by every rank;
- `deadlock_free`: then every reachable state but the final one has a step enabled;
- `mid_preparation_deadlocks`: preparing as an execution executes, what the two patches remove, deadlocks two ranks;
- `unmet_execution_deadlocks`: without the rendezvous after execution, a preparation in the next execution's
  `Initialize` deadlocks two ranks;
- `unmet_initialization_deadlocks`: without the rendezvous after initialization, one rank's preparation in
  `Initialize` deadlocks against a peer that already started its collective.
-/

namespace ForkFormal.GraphPreparation

/-- Where each rank is in its run, and which rank holds the driver lock. -/
structure State (n : Nat) where
  pos : Fin n → Nat
  lock : Option (Fin n)

/-- No rank started, the lock free. -/
def State.init (n : Nat) : State n := ⟨fun _ => 0, none⟩

/-- Two states are one where every rank is at the same place and the same rank holds the lock. -/
theorem State.ext' {n : Nat} {st st' : State n} (hp : ∀ r, st.pos r = st'.pos r) (hl : st.lock = st'.lock) :
    st = st' := by
  cases st
  cases st'
  simp only [State.mk.injEq]
  exact ⟨funext hp, hl⟩

/-- The program: its executions, which prepare in `Initialize` and which as they execute, and which rendezvous its
ranks join. -/
structure Program where
  E : Nat
  init : Nat → Bool
  mid : Nat → Bool
  meetInit : Bool
  meetExec : Bool

/-- The collectives a rank at `p` has started: one an execution, from its start on. -/
def started (p : Nat) : Nat := (p + 3) / 7

/-- Every collective started has every rank's start: the devices' work in flight ends without the hosts. -/
def idle {n : Nat} (st : State n) : Prop := ∀ r s, started (st.pos r) = started (st.pos s)

variable {n : Nat} (P : Program)

/-- One step of a rank `r` at `p = st.pos r`, in execution `p / 7`, phase `p % 7`. -/
inductive Step : State n → State n → Prop
  /-- It initializes, taking the lock to prepare where the execution prepares then. -/
  | initPrepare (st : State n) (r : Fin n) (hp : st.pos r % 7 = 0) (hE : st.pos r < 7 * P.E)
      (hi : P.init (st.pos r / 7) = true) (hl : st.lock = none) :
      Step st ⟨Function.update st.pos r (st.pos r + 1), some r⟩
  | initSkip (st : State n) (r : Fin n) (hp : st.pos r % 7 = 0) (hE : st.pos r < 7 * P.E)
      (hi : P.init (st.pos r / 7) = false) :
      Step st ⟨Function.update st.pos r (st.pos r + 2), st.lock⟩
  /-- Its preparation done once the devices' work ends, it gives the lock back. -/
  | prepared (st : State n) (r : Fin n) (hp : st.pos r % 7 = 1 ∨ st.pos r % 7 = 5) (hl : st.lock = some r)
      (hidle : idle st) :
      Step st ⟨Function.update st.pos r (st.pos r + 1), none⟩
  /-- It passes the rendezvous after initialization once every rank came to it. -/
  | meetInit (st : State n) (r : Fin n) (hp : st.pos r % 7 = 2)
      (hall : P.meetInit = false ∨ ∀ s, st.pos r ≤ st.pos s) :
      Step st ⟨Function.update st.pos r (st.pos r + 1), st.lock⟩
  /-- It starts its collective, through the driver. -/
  | submit (st : State n) (r : Fin n) (hp : st.pos r % 7 = 3) (hl : st.lock = none) :
      Step st ⟨Function.update st.pos r (st.pos r + 1), st.lock⟩
  /-- After it, it takes the lock to prepare where the execution prepares as it executes. -/
  | midPrepare (st : State n) (r : Fin n) (hp : st.pos r % 7 = 4) (hm : P.mid (st.pos r / 7) = true)
      (hl : st.lock = none) :
      Step st ⟨Function.update st.pos r (st.pos r + 1), some r⟩
  | midSkip (st : State n) (r : Fin n) (hp : st.pos r % 7 = 4) (hm : P.mid (st.pos r / 7) = false) :
      Step st ⟨Function.update st.pos r (st.pos r + 2), st.lock⟩
  /-- It passes the rendezvous after execution once every rank came to it, and goes to the next execution. -/
  | meetExec (st : State n) (r : Fin n) (hp : st.pos r % 7 = 6)
      (hall : P.meetExec = false ∨ ∀ s, st.pos r ≤ st.pos s) :
      Step st ⟨Function.update st.pos r (st.pos r + 1), st.lock⟩

/-- The states a run from `init` reaches. -/
inductive Reach : State n → Prop
  | init : Reach (State.init n)
  | step {st st'} : Reach st → Step P st st' → Reach st'

/-- A step to a state written another way. -/
theorem Reach.to {st st' st'' : State n} (h : Reach P st) (hs : Step P st st') (he : st' = st'') : Reach P st'' :=
  he ▸ Reach.step h hs

/-- The final state: every rank ran every execution. -/
def Final (st : State n) : Prop := ∀ r, st.pos r = 7 * P.E

/-- What a run keeps where both rendezvous are joined and nothing prepares as it executes: a rank is never past the
last execution; the lock is held by the rank preparing, and by it alone; no rank prepares as it executes; no rank is
past a rendezvous another has not come to. -/
def Inv (st : State n) : Prop :=
  (∀ r, st.pos r ≤ 7 * P.E) ∧
  (∀ r, st.lock = some r ↔ st.pos r % 7 = 1) ∧
  (∀ r, st.pos r % 7 ≠ 5) ∧
  (∀ r s e, 7 * e + 3 ≤ st.pos r → 7 * e + 2 ≤ st.pos s) ∧
  (∀ r s e, 7 * e + 7 ≤ st.pos r → 7 * e + 6 ≤ st.pos s)

theorem inv_init : Inv P (State.init n) := by
  refine ⟨fun _ => by simp [State.init], fun r => ?_, fun r => ?_, fun r s e h => ?_, fun r s e h => ?_⟩
  · simp [State.init]
  · simp [State.init]
  · simp [State.init] at h
  · simp [State.init] at h

theorem inv_step (hmid : ∀ e, P.mid e = false) (hmi : P.meetInit = true) (hme : P.meetExec = true)
    {st st' : State n} (hinv : Inv P st) (hs : Step P st st') : Inv P st' := by
  obtain ⟨hle, hlock, hno5, hI, hX⟩ := hinv
  -- Every step moves one rank `r` forward from its place to `q`, and changes no other rank's.
  have moved : ∀ (r : Fin n) (q : Nat) (l : Option (Fin n)), st' = ⟨Function.update st.pos r q, l⟩ →
      st.pos r < q → q ≤ 7 * P.E → q % 7 ≠ 5 →
      (∀ s, l = some s ↔ (Function.update st.pos r q) s % 7 = 1) →
      (∀ e, 7 * e + 3 ≤ q → st.pos r < 7 * e + 3 → ∀ s, 7 * e + 2 ≤ st.pos s) →
      (∀ e, 7 * e + 7 ≤ q → st.pos r < 7 * e + 7 → ∀ s, 7 * e + 6 ≤ st.pos s) → Inv P st' := by
    intro r q l hst hlt hq h5 hl hIq hXq
    subst hst
    refine ⟨fun s => ?_, hl, fun s => ?_, fun a b e ha => ?_, fun a b e ha => ?_⟩
    · by_cases h : s = r
      · subst h; simpa using hq
      · simpa [Function.update_apply, h] using hle s
    · by_cases h : s = r
      · subst h; simpa using h5
      · simpa [Function.update_apply, h] using hno5 s
    · have hb : 7 * e + 2 ≤ st.pos b := by
        by_cases h : a = r
        · subst h
          simp only [Function.update_self] at ha
          by_cases hold : 7 * e + 3 ≤ st.pos a
          · exact hI a b e hold
          · exact hIq e ha (by omega) b
        · exact hI a b e (by simpa [Function.update_apply, h] using ha)
      by_cases h : b = r
      · subst h; simp only [Function.update_self]; omega
      · simpa [Function.update_apply, h] using hb
    · have hb : 7 * e + 6 ≤ st.pos b := by
        by_cases h : a = r
        · subst h
          simp only [Function.update_self] at ha
          by_cases hold : 7 * e + 7 ≤ st.pos a
          · exact hX a b e hold
          · exact hXq e ha (by omega) b
        · exact hX a b e (by simpa [Function.update_apply, h] using ha)
      by_cases h : b = r
      · subst h; simp only [Function.update_self]; omega
      · simpa [Function.update_apply, h] using hb
  -- A step that leaves the lock as it was, from a place and to one that is not preparing in `Initialize`.
  have keep : ∀ (r : Fin n) (q : Nat), st.pos r % 7 ≠ 1 → q % 7 ≠ 1 →
      ∀ s, st.lock = some s ↔ (Function.update st.pos r q) s % 7 = 1 := by
    intro r q hr hq s
    by_cases h : s = r
    · subst h
      simp only [Function.update_self]
      constructor
      · intro hs; exact absurd ((hlock s).1 hs) hr
      · intro hs; exact absurd hs hq
    · simpa [Function.update_apply, h] using hlock s
  cases hs with
  | initPrepare r hp hE _ hl =>
    refine moved r _ _ rfl (by omega) (by omega) (by omega) (fun s => ?_) (fun e h1 h2 s => by omega)
      (fun e h1 h2 s => by omega)
    by_cases h : s = r
    · subst h; simp; omega
    · have hs := hlock s
      rw [hl] at hs
      simp only [reduceCtorEq, false_iff] at hs
      simpa [Function.update_apply, h, Ne.symm h] using hs
  | initSkip r hp hE _ =>
    exact moved r _ _ rfl (by omega) (by omega) (by omega) (keep r _ (by omega) (by omega))
      (fun e h1 h2 s => by omega) (fun e h1 h2 s => by omega)
  | prepared r _ hl _ =>
    have h1 : st.pos r % 7 = 1 := (hlock r).1 hl
    refine moved r _ _ rfl (by omega) (by have := hle r; omega) (by omega) (fun s => ?_)
      (fun e h1 h2 s => by omega) (fun e h1 h2 s => by omega)
    by_cases h : s = r
    · subst h; simp; omega
    · have hs := hlock s
      rw [hl] at hs
      simp only [Option.some.injEq] at hs
      simp [h]
      intro hs1
      exact h (hs.2 hs1).symm
  | meetInit r hp hall =>
    rw [hmi] at hall
    have hall : ∀ s, st.pos r ≤ st.pos s := by simpa using hall
    refine moved r _ _ rfl (by omega) (by have := hle r; omega) (by omega) (keep r _ (by omega) (by omega)) ?_
      (fun e h1 h2 s => by omega)
    intro e h1 h2 s
    have := hall s
    omega
  | submit r hp _ =>
    exact moved r _ _ rfl (by omega) (by have := hle r; omega) (by omega) (keep r _ (by omega) (by omega))
      (fun e h1 h2 s => by omega) (fun e h1 h2 s => by omega)
  | midPrepare _ _ hm _ =>
    rw [hmid] at hm
    exact absurd hm (by decide)
  | midSkip r hp _ =>
    exact moved r _ _ rfl (by omega) (by have := hle r; omega) (by omega) (keep r _ (by omega) (by omega))
      (fun e h1 h2 s => by omega) (fun e h1 h2 s => by omega)
  | meetExec r hp hall =>
    rw [hme] at hall
    have hall : ∀ s, st.pos r ≤ st.pos s := by simpa using hall
    refine moved r _ _ rfl (by omega) (by have := hle r; omega) (by omega) (keep r _ (by omega) (by omega))
      (fun e h1 h2 s => by omega) ?_
    intro e h1 h2 s
    have := hall s
    omega

theorem inv_reach (hmid : ∀ e, P.mid e = false) (hmi : P.meetInit = true) (hme : P.meetExec = true)
    {st : State n} (h : Reach P st) : Inv P st := by
  induction h with
  | init => exact inv_init P
  | step _ hs ih => exact inv_step P hmid hmi hme ih hs

/-- **A preparation finds the devices' work ended**: with both rendezvous and no preparation as an execution
executes, every rank has started what the preparing one has, and no more. -/
theorem idle_preparing (hmid : ∀ e, P.mid e = false) (hmi : P.meetInit = true) (hme : P.meetExec = true)
    {st : State n} (h : Reach P st) (r : Fin n) (hr : st.pos r % 7 = 1) : idle st := by
  obtain ⟨_, _, _, hI, hX⟩ := inv_reach P hmid hmi hme h
  -- Every rank is between the preparing one's last rendezvous after execution and its next after initialization.
  have near : ∀ s, started (st.pos s) = started (st.pos r) := by
    intro s
    have hup : st.pos s ≤ 7 * (st.pos r / 7) + 2 := by
      by_contra hc
      have := hI s r (st.pos r / 7) (by omega)
      omega
    have hdown : 7 * (st.pos r / 7) ≤ st.pos s + 1 := by
      rcases Nat.eq_zero_or_pos (st.pos r / 7) with h0 | hpos
      · omega
      · have := hX r s (st.pos r / 7 - 1) (by omega)
        omega
    unfold started
    omega
  intro a b
  rw [near a, near b]

/-- **No deadlock with both rendezvous and no preparation as an execution executes**: every reachable state but the
final one has a step enabled. -/
theorem deadlock_free (hmid : ∀ e, P.mid e = false) (hmi : P.meetInit = true) (hme : P.meetExec = true)
    {st : State n} (h : Reach P st) (hnf : ¬ Final P st) : ∃ st', Step P st st' := by
  obtain ⟨hle, hlock, hno5, -, -⟩ := inv_reach P hmid hmi hme h
  -- A rank preparing finishes: the devices' work has ended.
  by_cases hprep : ∃ r, st.pos r % 7 = 1
  · obtain ⟨r, hr⟩ := hprep
    exact ⟨_, Step.prepared st r (Or.inl hr) ((hlock r).2 hr) (idle_preparing P hmid hmi hme h r hr)⟩
  push Not at hprep
  have hfree : st.lock = none := by
    cases hl : st.lock with
    | none => rfl
    | some r => exact absurd ((hlock r).1 hl) (hprep r)
  -- The rank furthest behind goes on: none is behind it at a rendezvous, and the lock is free for the rest.
  have hsome : ∃ r0, st.pos r0 ≠ 7 * P.E := by
    by_contra hno
    push Not at hno
    exact hnf hno
  obtain ⟨r0, hr0⟩ := hsome
  obtain ⟨r, -, hmin⟩ := Finset.univ.exists_min_image st.pos ⟨r0, Finset.mem_univ r0⟩
  have hmin' : ∀ s, st.pos r ≤ st.pos s := fun s => hmin s (Finset.mem_univ s)
  have hlt : st.pos r < 7 * P.E := by
    have := hle r0
    have := hmin' r0
    omega
  have hph : st.pos r % 7 = 0 ∨ st.pos r % 7 = 1 ∨ st.pos r % 7 = 2 ∨ st.pos r % 7 = 3 ∨ st.pos r % 7 = 4 ∨
      st.pos r % 7 = 5 ∨ st.pos r % 7 = 6 := by omega
  rcases hph with hph | hph | hph | hph | hph | hph | hph
  · cases hi : P.init (st.pos r / 7)
    · exact ⟨_, Step.initSkip st r hph hlt hi⟩
    · exact ⟨_, Step.initPrepare st r hph hlt hi hfree⟩
  · exact absurd hph (hprep r)
  · exact ⟨_, Step.meetInit st r hph (Or.inr hmin')⟩
  · exact ⟨_, Step.submit st r hph hfree⟩
  · exact ⟨_, Step.midSkip st r hph (hmid _)⟩
  · exact absurd hph (hno5 r)
  · exact ⟨_, Step.meetExec st r hph (Or.inr hmin')⟩

/-! ## Where a preparation holds the lock against a peer -/

/-- Two ranks at `a` and `b`, the lock held by `l`. -/
def at2 (a b : Nat) (l : Option (Fin 2)) : State 2 := ⟨![a, b], l⟩

/-- One execution that prepares as it executes, both rendezvous joined: what the two patches remove. -/
def midProgram : Program := ⟨1, fun _ => false, fun _ => true, true, true⟩

/-- **Preparing as an execution executes deadlocks**: rank 0 started its collective and prepares, holding the lock
while it waits for the devices; rank 1 waits for the lock to start its own. -/
theorem mid_preparation_deadlocks :
    Reach midProgram (at2 5 3 (some 0)) ∧ ¬ Final midProgram (at2 5 3 (some 0)) ∧
      ∀ st', ¬ Step midProgram (at2 5 3 (some 0)) st' := by
  have eq : ∀ {st st' : State 2}, (∀ r, st.pos r = st'.pos r) → st.lock = st'.lock → st = st' := State.ext'
  have r1 := Reach.to midProgram Reach.init (Step.initSkip _ 0 (by decide) (by decide) (by decide))
    (eq (st' := at2 2 0 none) (by decide) rfl)
  have r2 := Reach.to midProgram r1 (Step.initSkip _ 1 (by decide) (by decide) (by decide))
    (eq (st' := at2 2 2 none) (by decide) rfl)
  have r3 := Reach.to midProgram r2 (Step.meetInit _ 0 (by decide) (Or.inr (by decide)))
    (eq (st' := at2 3 2 none) (by decide) rfl)
  have r4 := Reach.to midProgram r3 (Step.meetInit _ 1 (by decide) (Or.inr (by decide)))
    (eq (st' := at2 3 3 none) (by decide) rfl)
  have r5 := Reach.to midProgram r4 (Step.submit _ 0 (by decide) rfl)
    (eq (st' := at2 4 3 none) (by decide) rfl)
  have r6 := Reach.to midProgram r5 (Step.midPrepare _ 0 (by decide) (by decide) rfl)
    (eq (st' := at2 5 3 (some 0)) (by decide) rfl)
  refine ⟨r6, fun hf => absurd (hf 0) (by decide), fun st' hs => ?_⟩
  cases hs with
  | initPrepare r hp => fin_cases r <;> exact absurd hp (by decide)
  | initSkip r hp => fin_cases r <;> exact absurd hp (by decide)
  | prepared _ _ _ hidle => exact absurd (hidle 0 1) (by decide)
  | meetInit r hp => fin_cases r <;> exact absurd hp (by decide)
  | submit _ _ hl => exact absurd hl (by decide)
  | midPrepare r hp => fin_cases r <;> exact absurd hp (by decide)
  | midSkip r hp => fin_cases r <;> exact absurd hp (by decide)
  | meetExec r hp => fin_cases r <;> exact absurd hp (by decide)

/-- Two executions, the second preparing in `Initialize` (a buffer recorded after its warmup), no rendezvous after
execution. -/
def unmetExecution : Program := ⟨2, fun e => e == 1, fun _ => false, true, false⟩

/-- **Without the rendezvous after execution, the next execution's preparation deadlocks**: rank 0 ran on into the
second execution and prepares, holding the lock while it waits for the devices; rank 1, still in the first, waits for
the lock to start its collective. -/
theorem unmet_execution_deadlocks :
    Reach unmetExecution (at2 8 3 (some 0)) ∧ ¬ Final unmetExecution (at2 8 3 (some 0)) ∧
      ∀ st', ¬ Step unmetExecution (at2 8 3 (some 0)) st' := by
  have eq : ∀ {st st' : State 2}, (∀ r, st.pos r = st'.pos r) → st.lock = st'.lock → st = st' := State.ext'
  have r1 := Reach.to unmetExecution Reach.init (Step.initSkip _ 0 (by decide) (by decide) (by decide))
    (eq (st' := at2 2 0 none) (by decide) rfl)
  have r2 := Reach.to unmetExecution r1 (Step.initSkip _ 1 (by decide) (by decide) (by decide))
    (eq (st' := at2 2 2 none) (by decide) rfl)
  have r3 := Reach.to unmetExecution r2 (Step.meetInit _ 0 (by decide) (Or.inr (by decide)))
    (eq (st' := at2 3 2 none) (by decide) rfl)
  have r4 := Reach.to unmetExecution r3 (Step.meetInit _ 1 (by decide) (Or.inr (by decide)))
    (eq (st' := at2 3 3 none) (by decide) rfl)
  have r5 := Reach.to unmetExecution r4 (Step.submit _ 0 (by decide) rfl)
    (eq (st' := at2 4 3 none) (by decide) rfl)
  have r6 := Reach.to unmetExecution r5 (Step.midSkip _ 0 (by decide) (by decide))
    (eq (st' := at2 6 3 none) (by decide) rfl)
  have r7 := Reach.to unmetExecution r6 (Step.meetExec _ 0 (by decide) (Or.inl rfl))
    (eq (st' := at2 7 3 none) (by decide) rfl)
  have r8 := Reach.to unmetExecution r7 (Step.initPrepare _ 0 (by decide) (by decide) (by decide) rfl)
    (eq (st' := at2 8 3 (some 0)) (by decide) rfl)
  refine ⟨r8, fun hf => absurd (hf 0) (by decide), fun st' hs => ?_⟩
  cases hs with
  | initPrepare r hp => fin_cases r <;> exact absurd hp (by decide)
  | initSkip r hp => fin_cases r <;> exact absurd hp (by decide)
  | prepared _ _ _ hidle => exact absurd (hidle 0 1) (by decide)
  | meetInit r hp => fin_cases r <;> exact absurd hp (by decide)
  | submit _ _ hl => exact absurd hl (by decide)
  | midPrepare r hp => fin_cases r <;> exact absurd hp (by decide)
  | midSkip r hp => fin_cases r <;> exact absurd hp (by decide)
  | meetExec r hp => fin_cases r <;> exact absurd hp (by decide)

/-- One execution preparing in `Initialize`, no rendezvous after initialization. -/
def unmetInitialization : Program := ⟨1, fun _ => true, fun _ => false, false, true⟩

/-- **Without the rendezvous after initialization, a late rank's preparation deadlocks**: rank 0 prepared, started
its collective and waits at the rendezvous after execution; rank 1 prepares, holding the lock while it waits for the
devices, whose collective waits for its start. -/
theorem unmet_initialization_deadlocks :
    Reach unmetInitialization (at2 6 1 (some 1)) ∧ ¬ Final unmetInitialization (at2 6 1 (some 1)) ∧
      ∀ st', ¬ Step unmetInitialization (at2 6 1 (some 1)) st' := by
  have eq : ∀ {st st' : State 2}, (∀ r, st.pos r = st'.pos r) → st.lock = st'.lock → st = st' := State.ext'
  have r1 := Reach.to unmetInitialization Reach.init
    (Step.initPrepare _ 0 (by decide) (by decide) (by decide) rfl)
    (eq (st' := at2 1 0 (some 0)) (by decide) rfl)
  have r2 := Reach.to unmetInitialization r1
    (Step.prepared _ 0 (by decide) rfl (fun a b => by fin_cases a <;> fin_cases b <;> decide))
    (eq (st' := at2 2 0 none) (by decide) rfl)
  have r3 := Reach.to unmetInitialization r2 (Step.meetInit _ 0 (by decide) (Or.inl rfl))
    (eq (st' := at2 3 0 none) (by decide) rfl)
  have r4 := Reach.to unmetInitialization r3 (Step.submit _ 0 (by decide) rfl)
    (eq (st' := at2 4 0 none) (by decide) rfl)
  have r5 := Reach.to unmetInitialization r4 (Step.midSkip _ 0 (by decide) (by decide))
    (eq (st' := at2 6 0 none) (by decide) rfl)
  have r6 := Reach.to unmetInitialization r5 (Step.initPrepare _ 1 (by decide) (by decide) (by decide) rfl)
    (eq (st' := at2 6 1 (some 1)) (by decide) rfl)
  refine ⟨r6, fun hf => absurd (hf 0) (by decide), fun st' hs => ?_⟩
  cases hs with
  | initPrepare r hp => fin_cases r <;> exact absurd hp (by decide)
  | initSkip r hp => fin_cases r <;> exact absurd hp (by decide)
  | prepared _ _ _ hidle => exact absurd (hidle 0 1) (by decide)
  | meetInit r hp => fin_cases r <;> exact absurd hp (by decide)
  | submit _ _ hl => exact absurd hl (by decide)
  | midPrepare r hp => fin_cases r <;> exact absurd hp (by decide)
  | midSkip r hp => fin_cases r <;> exact absurd hp (by decide)
  | meetExec r hp hall =>
    fin_cases r
    · rcases hall with hall | hall
      · exact absurd hall (by decide)
      · exact absurd (hall 1) (by decide)
    · exact absurd hp (by decide)

end ForkFormal.GraphPreparation
