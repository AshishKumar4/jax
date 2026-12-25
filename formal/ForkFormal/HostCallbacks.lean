import Mathlib.Tactic

/-!
# A CPU program's host callbacks each get a thread, however they wait for each other

A synchronous CPU execution runs its host callbacks off the thread pool that runs its other thunks: the stack's
`third_party/xla/cpu_host_callback_caller_runner.patch` (`CallerHostCallbackRunner`) queues each one, and the calling
thread, parked in `WaitUntilReady`'s pump, takes them. Where the calling thread is busy, walking the program or blocked
in a thunk that is no host callback (a synchronous collective), or running a callback, and more are queued, workers run
them: `EnsureWorkersLocked` starts workers until as many are idle as the queue needs, one for each queued callback, but
for one the calling thread takes where it is parked; an idle worker takes a callback only where the calling thread is
busy or more than one is queued.

Modelled here: the number of callbacks queued, of idle workers and of callbacks running on workers, and where the
calling thread is. A callback may wait for every callback queued to have started before it finishes, and the calling
thread's work away for every callback to have finished: the most either may wait for of the others, as callbacks that
meet each other, or a collective that waits for one, do. Proved:
- `idle_enough`: every reachable state has as many idle workers as the queue needs;
- `progress`: every reachable state with a callback queued or running, or the calling thread not parked, has a step
  enabled, so no callback waits for a thread it is not given;
- `away_caller_hangs`: were the queue to count on the calling thread whatever it does, one worker short, a callback
  queued while the calling thread is blocked away for it reaches a state with no step enabled.
-/

namespace ForkFormal.HostCallbacks

/-- Where the calling thread is: busy away from the queue, parked in its pump, or running a callback it took. -/
inductive Caller
  | away | parked | running
  deriving DecidableEq

/-- The runner: callbacks queued, workers idle, callbacks running on workers, and the calling thread. -/
structure State where
  queued : Nat
  idle : Nat
  working : Nat
  caller : Caller

/-- Nothing queued, no worker, the calling thread walking the program. -/
def State.init : State := ⟨0, 0, 0, .away⟩

/-- The idle workers the queue needs (`EnsureWorkersLocked`): one for each queued callback, but for one the calling
thread takes where it is parked. -/
def needed (queued : Nat) : Caller → Nat
  | .parked => queued - 1
  | .away => queued
  | .running => queued

/-- A thunk queues a callback, and workers are started until as many are idle as `need` says. -/
def enqueued (need : Nat → Caller → Nat) (st : State) : State :=
  ⟨st.queued + 1, max st.idle (need (st.queued + 1) st.caller), st.working, st.caller⟩

/-- One step of a thread of the runner, where workers are started until as many are idle as `need` says. -/
inductive Step (need : Nat → Caller → Nat) : State → State → Prop
  /-- An idle worker takes a callback, where the calling thread is busy or more than one is queued. -/
  | work (st : State) (hi : 0 < st.idle) (hq : 0 < st.queued) (hc : st.caller ≠ .parked ∨ 1 < st.queued) :
      Step need st ⟨st.queued - 1, st.idle - 1, st.working + 1, st.caller⟩
  /-- The parked calling thread takes a callback, and workers are started for the rest. -/
  | take (st : State) (hc : st.caller = .parked) (hq : 0 < st.queued) :
      Step need st ⟨st.queued - 1, max st.idle (need (st.queued - 1) .running), st.working, .running⟩
  /-- A worker's callback finishes, every callback queued having started, and the worker is idle again. -/
  | finish (st : State) (hw : 0 < st.working) (hq : st.queued = 0) :
      Step need st ⟨st.queued, st.idle + 1, st.working - 1, st.caller⟩
  /-- The calling thread's callback finishes, every callback queued having started, and it parks. -/
  | ran (st : State) (hc : st.caller = .running) (hq : st.queued = 0) :
      Step need st ⟨st.queued, st.idle, st.working, .parked⟩
  /-- Its work away finishes, every callback having finished, and it parks. -/
  | back (st : State) (hc : st.caller = .away) (hq : st.queued = 0) (hw : st.working = 0) :
      Step need st ⟨st.queued, st.idle, st.working, .parked⟩

/-- The states the runner reaches, callbacks queued at any time. -/
inductive Reach (need : Nat → Caller → Nat) : State → Prop
  | init : Reach need State.init
  | queue {st} : Reach need st → Reach need (enqueued need st)
  | step {st st'} : Reach need st → Step need st st' → Reach need st'

/-- **The queue always has the idle workers it needs**: one for each queued callback, but for one the parked calling
thread takes. -/
theorem idle_enough {st : State} (h : Reach needed st) : needed st.queued st.caller ≤ st.idle := by
  induction h with
  | init => simp [State.init, needed]
  | queue _ _ => exact le_max_right _ _
  | @step s _ _ hs ih =>
    cases hs with
    | work hi hq hc =>
      show needed (s.queued - 1) s.caller ≤ s.idle - 1
      cases e : s.caller with
      | parked =>
        rw [e] at ih hc
        simp only [needed] at ih ⊢
        have : 1 < s.queued := hc.resolve_left (fun h => h rfl)
        omega
      | away =>
        rw [e] at ih
        simp only [needed] at ih ⊢
        omega
      | running =>
        rw [e] at ih
        simp only [needed] at ih ⊢
        omega
    | take hc hq => exact le_max_right _ _
    | finish hw hq =>
      show needed s.queued s.caller ≤ s.idle + 1
      omega
    | ran hc hq =>
      show needed s.queued .parked ≤ s.idle
      simp only [needed]
      omega
    | back hc hq hw =>
      show needed s.queued .parked ≤ s.idle
      simp only [needed]
      omega

/-- The runner has work: a callback queued or running, or the calling thread not parked. -/
def Busy (st : State) : Prop := 0 < st.queued ∨ 0 < st.working ∨ st.caller ≠ .parked

/-- **No callback waits for a thread it is not given**: every reachable state with work has a step enabled. -/
theorem progress {st : State} (h : Reach needed st) (hb : Busy st) : ∃ st', Step needed st st' := by
  have hinv := idle_enough h
  by_cases hq : 0 < st.queued
  · cases e : st.caller with
    | parked => exact ⟨_, Step.take st e hq⟩
    | away =>
      rw [e] at hinv
      simp only [needed] at hinv
      exact ⟨_, Step.work st (by omega) hq (Or.inl (by rw [e]; decide))⟩
    | running =>
      rw [e] at hinv
      simp only [needed] at hinv
      exact ⟨_, Step.work st (by omega) hq (Or.inl (by rw [e]; decide))⟩
  · have hq0 : st.queued = 0 := by omega
    by_cases hw : 0 < st.working
    · exact ⟨_, Step.finish st hw hq0⟩
    · have hw0 : st.working = 0 := by omega
      cases e : st.caller with
      | running => exact ⟨_, Step.ran st e hq0⟩
      | away => exact ⟨_, Step.back st e hq0 hw0⟩
      | parked =>
        exfalso
        rcases hb with hb | hb | hb
        · omega
        · omega
        · exact hb e

/-- Counting on the calling thread whatever it does: a worker for each queued callback but one. -/
def fewer (queued : Nat) (_ : Caller) : Nat := queued - 1

/-- **Counting on a calling thread that is away hangs its callback**: were the queue to count on the calling thread
whatever it does, a callback queued while it walks the program, blocked away until that callback has run, reaches a
state with no step enabled. -/
theorem away_caller_hangs :
    Reach fewer (enqueued fewer State.init) ∧ Busy (enqueued fewer State.init) ∧
      ∀ st', ¬ Step fewer (enqueued fewer State.init) st' := by
  refine ⟨Reach.queue Reach.init, Or.inl (by decide), ?_⟩
  intro st' hs
  cases hs with
  | work hi hq hc => exact absurd hi (by decide)
  | take hc hq => exact absurd hc (by decide)
  | finish hw hq => exact absurd hw (by decide)
  | ran hc hq => exact absurd hc (by decide)
  | back hc hq hw => exact absurd hq (by decide)

end ForkFormal.HostCallbacks
