import Mathlib.Tactic

/-!
# Compiles awaiting their tasks on a shared pool, and the LLVM options lock

XLA's GPU compiles set LLVM's command-line options under one process-wide lock (`LLVMCommandLineOptionsLock`), which
any number of holders share where they set the same options and which excludes holders of others. A compile emits its
thunks holding the lock with its options, hands tasks to the compile thread pool (its backend's kernels, a custom
call's instantiation) and awaits them; each task, run by a pool worker in the order handed over, takes the lock with
its compile's options before compiling to target code. The stack's `third_party/xla/instantiate_concurrently.patch`
releases the lock across every such wait (`TemporarilyReleaseLock` around the `Await`) and instantiates the custom
calls that may run concurrently on a pool of their own.

Modelled here: `m` compiles, compile `c` with options `opt c`, handing `k c` tasks to a FIFO queue that `P` workers
serve; a compile with `keep c` holds the lock while it awaits, one without releases it and takes it again to finish.
Proved:
- `deadlock_free`: where no compile keeps the lock while it awaits, every reachable state but the final one, all
  compiles done and every worker free, has a step enabled;
- `kept_lock_deadlocks`: where one compile keeps it, two compiles of different options and one worker reach a state
  with no step enabled: the worker spins on the lock for the first-queued task, the other compile's, which the
  waiting compile holds against it while its own task sits queued behind.
-/

namespace ForkFormal.OptionsLock

/-- Where a compile is: not started, emitting under the lock, awaiting its tasks, finishing under the lock, done. -/
inductive Phase
  | idle | emitting | awaiting | finishing | done
  deriving DecidableEq

/-- What a worker does: nothing, or a task of a compile, taking the lock or holding it. -/
inductive Work (m : Nat)
  | free
  | acquiring (c : Fin m)
  | holding (c : Fin m)
  deriving DecidableEq

/-- The compiles' phases, the queue of handed-over tasks (each its compile's), and the workers. -/
structure State (m P : Nat) where
  phase : Fin m → Phase
  queue : List (Fin m)
  worker : Fin P → Work m

/-- Every compile idle, no task, every worker free. -/
def State.init (m P : Nat) : State m P := ⟨fun _ => .idle, [], fun _ => .free⟩

/-- The compiles, their options, their tasks' counts and whether each keeps the lock while it awaits. -/
structure Compiles (m : Nat) where
  opt : Fin m → Nat
  tasks : Fin m → Nat
  keep : Fin m → Bool

variable {m P : Nat} (C : Compiles m)

/-- Whether compile `c` holds the lock in `st`. -/
def holdsLock (st : State m P) (c : Fin m) : Prop :=
  st.phase c = .emitting ∨ st.phase c = .finishing ∨ (st.phase c = .awaiting ∧ C.keep c = true)

/-- Whether the lock may be taken with options `o`: every holder holds it with `o`. -/
def freeFor (st : State m P) (o : Nat) : Prop :=
  (∀ c, holdsLock C st c → C.opt c = o) ∧ (∀ w c, st.worker w = .holding c → C.opt c = o)

/-- Whether any of compile `c`'s tasks is left, queued or with a worker. -/
def pending (st : State m P) (c : Fin m) : Prop :=
  c ∈ st.queue ∨ ∃ w, st.worker w = .acquiring c ∨ st.worker w = .holding c

/-- One step of a compile or a worker. -/
inductive Step : State m P → State m P → Prop
  /-- A compile takes the lock with its options and emits. -/
  | start (st : State m P) (c : Fin m) (h : st.phase c = .idle) (hf : freeFor C st (C.opt c)) :
      Step st { st with phase := Function.update st.phase c .emitting }
  /-- It hands its tasks over and awaits them, releasing the lock unless it keeps it. -/
  | handOver (st : State m P) (c : Fin m) (h : st.phase c = .emitting) :
      Step st { st with phase := Function.update st.phase c .awaiting,
                        queue := st.queue ++ List.replicate (C.tasks c) c }
  /-- Its tasks done, it finishes under the lock: still held where it kept it, else taken again. -/
  | resume (st : State m P) (c : Fin m) (h : st.phase c = .awaiting) (hdone : ¬ pending st c)
      (hf : C.keep c = true ∨ freeFor C st (C.opt c)) :
      Step st { st with phase := Function.update st.phase c .finishing }
  /-- It releases the lock and is done. -/
  | finish (st : State m P) (c : Fin m) (h : st.phase c = .finishing) :
      Step st { st with phase := Function.update st.phase c .done }
  /-- A free worker takes the first queued task. -/
  | take (st : State m P) (w : Fin P) (c : Fin m) (rest : List (Fin m)) (h : st.worker w = .free)
      (hq : st.queue = c :: rest) :
      Step st { st with queue := rest, worker := Function.update st.worker w (.acquiring c) }
  /-- It takes the lock with its task's compile's options. -/
  | acquire (st : State m P) (w : Fin P) (c : Fin m) (h : st.worker w = .acquiring c)
      (hf : freeFor C st (C.opt c)) :
      Step st { st with worker := Function.update st.worker w (.holding c) }
  /-- It compiles the task, releases the lock and is free. -/
  | complete (st : State m P) (w : Fin P) (c : Fin m) (h : st.worker w = .holding c) :
      Step st { st with worker := Function.update st.worker w .free }

/-- The states a run from `init` reaches. -/
inductive Reach : State m P → Prop
  | init : Reach (State.init m P)
  | step {st st'} : Reach st → Step C st st' → Reach st'

/-- The final state: every compile done, no task queued, every worker free. -/
def Final (st : State m P) : Prop :=
  (∀ c, st.phase c = .done) ∧ st.queue = [] ∧ ∀ w, st.worker w = .free

/-- **No deadlock where every compile releases the lock while it awaits**: with a worker at least, every state but
the final one has a step enabled. -/
theorem deadlock_free (hkeep : ∀ c, C.keep c = false) (hP : 0 < P) (st : State m P) (hnot : ¬ Final st) :
    ∃ st', Step C st st' := by
  -- A holder of the lock goes on: an emitting compile hands over, a finishing one finishes, a worker completes.
  by_cases he : ∃ c, st.phase c = .emitting
  · obtain ⟨c, hc⟩ := he; exact ⟨_, Step.handOver st c hc⟩
  by_cases hfin : ∃ c, st.phase c = .finishing
  · obtain ⟨c, hc⟩ := hfin; exact ⟨_, Step.finish st c hc⟩
  by_cases hh : ∃ w c, st.worker w = .holding c
  · obtain ⟨w, c, hw⟩ := hh; exact ⟨_, Step.complete st w c hw⟩
  simp only [not_exists] at he hfin hh
  -- No one holds the lock, so it may be taken with any options.
  have free : ∀ o, freeFor C st o := by
    intro o
    refine ⟨fun c hc => ?_, fun w c hw => absurd hw (hh w c)⟩
    rcases hc with hc | hc | ⟨-, hk⟩
    · exact absurd hc (he c)
    · exact absurd hc (hfin c)
    · rw [hkeep c] at hk; exact absurd hk (by decide)
  by_cases hi : ∃ c, st.phase c = .idle
  · obtain ⟨c, hc⟩ := hi; exact ⟨_, Step.start st c hc (free _)⟩
  by_cases ha : ∃ w c, st.worker w = .acquiring c
  · obtain ⟨w, c, hw⟩ := ha; exact ⟨_, Step.acquire st w c hw (free _)⟩
  simp only [not_exists] at hi ha
  -- Every worker is free: one takes a queued task, or the queue is empty.
  have hfree : ∀ w, st.worker w = .free := by
    intro w
    cases hw : st.worker w with
    | free => rfl
    | acquiring c => exact absurd hw (ha w c)
    | holding c => exact absurd hw (hh w c)
  cases hq : st.queue with
  | cons c rest => exact ⟨_, Step.take st ⟨0, hP⟩ c rest (hfree _) hq⟩
  | nil =>
    -- Nothing is pending: an awaiting compile resumes, or every compile is done and the state is final.
    by_cases hw : ∃ c, st.phase c = .awaiting
    · obtain ⟨c, hc⟩ := hw
      refine ⟨_, Step.resume st c hc ?_ (Or.inr (free _))⟩
      rintro (hmem | ⟨w, hw' | hw'⟩)
      · rw [hq] at hmem; simp at hmem
      · rw [hfree w] at hw'; exact absurd hw' (by simp)
      · rw [hfree w] at hw'; exact absurd hw' (by simp)
    · simp only [not_exists] at hw
      exfalso
      apply hnot
      refine ⟨fun c => ?_, hq, hfree⟩
      cases hc : st.phase c with
      | idle => exact absurd hc (hi c)
      | emitting => exact absurd hc (he c)
      | awaiting => exact absurd hc (hw c)
      | finishing => exact absurd hc (hfin c)
      | done => rfl

/-- Two compiles of options 0 and 1, one task each; compile 0 keeps the lock while it awaits. -/
def twoCompiles : Compiles 2 := ⟨fun c => c.val, fun _ => 1, fun c => decide (c = 0)⟩

/-- The deadlocked state: compile 1 hands its task over and awaits, releasing the lock; compile 0 then takes it,
hands its task over behind compile 1's and awaits, keeping it; the worker takes compile 1's task and spins on the
lock compile 0 holds, while compile 0's task sits in the queue. -/
def stuck : State 2 1 :=
  ⟨fun _ => .awaiting, [0], fun _ => .acquiring 1⟩

theorem stuck_reachable : Reach twoCompiles stuck := by
  -- The run, step by step.
  let s0 := State.init 2 1
  let s1 : State 2 1 := { s0 with phase := Function.update s0.phase 1 .emitting }
  let s2 : State 2 1 := { s1 with phase := Function.update s1.phase 1 .awaiting, queue := s1.queue ++ [1] }
  let s3 : State 2 1 := { s2 with phase := Function.update s2.phase 0 .emitting }
  let s4 : State 2 1 := { s3 with phase := Function.update s3.phase 0 .awaiting, queue := s3.queue ++ [0] }
  have r1 : Reach twoCompiles s1 := Reach.step Reach.init (Step.start s0 1 rfl ⟨fun c hc => by
    rcases hc with hc | hc | ⟨hc, -⟩ <;> simp [s0, State.init] at hc, fun w c hw => by simp [s0, State.init] at hw⟩)
  have r2 : Reach twoCompiles s2 := Reach.step r1 (Step.handOver s1 1 (by simp [s1]))
  have r3 : Reach twoCompiles s3 := Reach.step r2 (Step.start s2 0 (by simp [s2, s1, s0, State.init]) ⟨fun c hc => by
    fin_cases c <;> simp [holdsLock, s2, s1, s0, State.init, twoCompiles, Function.update] at hc ⊢,
    fun w c hw => by simp [s2, s1, s0, State.init] at hw⟩)
  have r4 : Reach twoCompiles s4 := Reach.step r3 (Step.handOver s3 0 (by simp [s3]))
  have r5 := Reach.step r4 (Step.take s4 0 1 [0] (by simp [s4, s3, s2, s1, s0, State.init])
    (by simp [s4, s3, s2, s1, s0, State.init]))
  convert r5 using 1
  simp only [stuck, s4, s3, s2, s1, s0, State.init]
  congr 1
  · funext c; fin_cases c <;> rfl
  · funext w; fin_cases w; rfl

/-- **A compile keeping the lock while it awaits deadlocks**: the reachable state `stuck` is not final and has no
step enabled. -/
theorem kept_lock_deadlocks : Reach twoCompiles stuck ∧ ¬ Final stuck ∧ ∀ st', ¬ Step twoCompiles stuck st' := by
  refine ⟨stuck_reachable, fun h => by simpa [stuck] using h.1 0, fun st' hs => ?_⟩
  cases hs with
  | start c h _ => simp [stuck] at h
  | handOver c h => simp [stuck] at h
  | resume c _ hdone hf =>
    apply hdone
    fin_cases c
    · exact Or.inl (by simp [stuck])
    · exact Or.inr ⟨0, Or.inl rfl⟩
  | finish c h => simp [stuck] at h
  | take w c rest h _ => simp [stuck] at h
  | acquire w c h hf =>
    have hc : c = 1 := by simpa [stuck] using h.symm
    subst hc
    have := hf.1 0 (Or.inr (Or.inr ⟨rfl, by decide⟩))
    simp [twoCompiles] at this
  | complete w c h => simp [stuck] at h

end ForkFormal.OptionsLock
