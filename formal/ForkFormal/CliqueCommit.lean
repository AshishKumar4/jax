import Mathlib.Tactic

/-!
# A clique's ranks commit their preparation before a step a failed rank would never join

A collective kernel's ranks each do fallible local work first (their scratch, their kernel, their metadata), then a
collective step every rank must join (their parameters' pointers exchanged, symmetric memory registered with NCCL). A
rank whose preparation fails returns its error; were the others to go on, they would wait in that step for it forever.
The stack's `third_party/xla/collective_peer_failure.patch` has a local clique's ranks commit first
(`GpuCliqueRendezvous::Commit`): each states its preparation's outcome in a rendezvous, and each returns OK only where
every one prepared, else its peer's failure.

Modelled here: `n` ranks, rank `r`'s preparation succeeding where `ok r`. With the commit, a rank posts its outcome,
then once every rank has posted it decides: the step where all prepared, failure otherwise. Without it, a rank goes to
the step where its own preparation succeeded and fails otherwise. A rank in the step passes once every rank is in it
or past it. Proved:
- `agrees`: with the commit, no reachable state has one rank in the step or past it and another failed;
- `deadlock_free`: with the commit, every reachable state but a final one, each rank done or failed, has a step
  enabled;
- `uncommitted_hangs`: without it, two ranks, the first failing, reach a state with no step enabled, the second in the
  step for good.
-/

namespace ForkFormal.CliqueCommit

/-- Where a rank is: preparing, its outcome posted, in the collective step, past it, or failed. -/
inductive Phase
  | prep | posted | stepping | done | failed
  deriving DecidableEq

/-- Every rank's phase. -/
structure State (n : Nat) where
  phase : Fin n → Phase

/-- No rank started. -/
def State.init (n : Nat) : State n := ⟨fun _ => .prep⟩

/-- Whether every rank's preparation succeeds. -/
abbrev allOk {n : Nat} (ok : Fin n → Bool) : Prop := ∀ s, ok s = true

/-- Whether rank `s` is in the step or past it. -/
abbrev joined {n : Nat} (st : State n) (s : Fin n) : Prop := st.phase s = .stepping ∨ st.phase s = .done

/-- One step of a rank under the commit. -/
inductive Step {n : Nat} (ok : Fin n → Bool) : State n → State n → Prop
  | post (st : State n) (r : Fin n) (h : st.phase r = .prep) :
      Step ok st ⟨Function.update st.phase r .posted⟩
  | decide (st : State n) (r : Fin n) (h : st.phase r = .posted) (hall : ∀ s, st.phase s ≠ .prep) :
      Step ok st ⟨Function.update st.phase r (if allOk ok then .stepping else .failed)⟩
  | pass (st : State n) (r : Fin n) (h : st.phase r = .stepping) (hall : ∀ s, joined st s) :
      Step ok st ⟨Function.update st.phase r .done⟩

/-- One step of a rank without the commit. -/
inductive UStep {n : Nat} (ok : Fin n → Bool) : State n → State n → Prop
  | prepare (st : State n) (r : Fin n) (h : st.phase r = .prep) :
      UStep ok st ⟨Function.update st.phase r (if ok r then .stepping else .failed)⟩
  | pass (st : State n) (r : Fin n) (h : st.phase r = .stepping) (hall : ∀ s, joined st s) :
      UStep ok st ⟨Function.update st.phase r .done⟩

/-- The states a run under the commit reaches. -/
inductive Reach {n : Nat} (ok : Fin n → Bool) : State n → Prop
  | init : Reach ok (State.init n)
  | step {st st'} : Reach ok st → Step ok st st' → Reach ok st'

/-- The states a run without the commit reaches. -/
inductive UReach {n : Nat} (ok : Fin n → Bool) : State n → Prop
  | init : UReach ok (State.init n)
  | step {st st'} : UReach ok st → UStep ok st st' → UReach ok st'

/-- What the commit keeps: a rank in the step or past it only where every rank prepared, a failed one only where
some rank did not. -/
def Inv {n : Nat} (ok : Fin n → Bool) (st : State n) : Prop :=
  (∀ r, joined st r → allOk ok) ∧ (∀ r, st.phase r = .failed → ¬ allOk ok)

theorem inv_reach {n : Nat} (ok : Fin n → Bool) {st : State n} (h : Reach ok st) : Inv ok st := by
  induction h with
  | init => exact ⟨fun r hr => by simp [joined, State.init] at hr, fun r hr => by simp [State.init] at hr⟩
  | step _ hs ih =>
    obtain ⟨hj, hf⟩ := ih
    cases hs with
    | post r h =>
      refine ⟨fun s hs => ?_, fun s hs => ?_⟩
      · by_cases e : s = r
        · subst e; simp [joined] at hs
        · exact hj s (by simpa [joined, Function.update_apply, e] using hs)
      · by_cases e : s = r
        · subst e; simp at hs
        · exact hf s (by simpa [Function.update_apply, e] using hs)
    | decide r h hall =>
      refine ⟨fun s hs => ?_, fun s hs => ?_⟩
      · by_cases e : s = r
        · subst e
          by_contra hno
          simp [joined, hno] at hs
        · exact hj s (by simpa [joined, Function.update_apply, e] using hs)
      · by_cases e : s = r
        · subst e
          intro hyes
          simp [hyes] at hs
        · exact hf s (by simpa [Function.update_apply, e] using hs)
    | pass r h hall =>
      refine ⟨fun s hs => ?_, fun s hs => ?_⟩
      · by_cases e : s = r
        · subst e; exact hj s (Or.inl h)
        · exact hj s (by simpa [joined, Function.update_apply, e] using hs)
      · by_cases e : s = r
        · subst e; simp at hs
        · exact hf s (by simpa [Function.update_apply, e] using hs)

/-- **The ranks agree**: under the commit, no rank is in the step or past it while another has failed. -/
theorem agrees {n : Nat} (ok : Fin n → Bool) {st : State n} (h : Reach ok st) (r s : Fin n) (hr : joined st r) :
    st.phase s ≠ .failed := fun hs => (inv_reach ok h).2 s hs ((inv_reach ok h).1 r hr)

/-- A final state: every rank done or failed. -/
def Final {n : Nat} (st : State n) : Prop := ∀ r, st.phase r = .done ∨ st.phase r = .failed

/-- **Under the commit no run deadlocks**: every reachable state but a final one has a step enabled. -/
theorem deadlock_free {n : Nat} (ok : Fin n → Bool) {st : State n} (h : Reach ok st)
    (hnf : ¬ Final st) : ∃ st', Step ok st st' := by
  by_cases hp : ∃ r, st.phase r = .prep
  · obtain ⟨r, hr⟩ := hp
    exact ⟨_, Step.post st r hr⟩
  · push Not at hp
    by_cases hq : ∃ r, st.phase r = .posted
    · obtain ⟨r, hr⟩ := hq
      exact ⟨_, Step.decide st r hr hp⟩
    · push Not at hq
      have hstep : ∃ r, st.phase r = .stepping := by
        by_contra hno
        push Not at hno
        apply hnf
        intro r
        cases e : st.phase r with
        | prep => exact absurd e (hp r)
        | posted => exact absurd e (hq r)
        | stepping => exact absurd e (hno r)
        | done => exact Or.inl rfl
        | failed => exact Or.inr rfl
      obtain ⟨r, hr⟩ := hstep
      refine ⟨_, Step.pass st r hr fun s => ?_⟩
      have hnot := agrees ok h r s (Or.inl hr)
      cases e : st.phase s with
      | prep => exact absurd e (hp s)
      | posted => exact absurd e (hq s)
      | stepping => exact Or.inl e
      | done => exact Or.inr e
      | failed => exact absurd e hnot

/-- Two ranks, the first failing its preparation. -/
def firstFails : Fin 2 → Bool := fun r => r = 1

/-- The first rank prepared without the commit, and failed. -/
def afterFirst : State 2 := ⟨Function.update (State.init 2).phase 0 (if firstFails 0 then .stepping else .failed)⟩

/-- Both ranks prepared without the commit: the first failed, the second in the step. -/
def hung : State 2 := ⟨Function.update afterFirst.phase 1 (if firstFails 1 then .stepping else .failed)⟩

/-- **Without the commit, a failed peer hangs the step**: two ranks, the first failing its preparation, reach a
state with no step enabled, the second in the step for good. -/
theorem uncommitted_hangs :
    UReach firstFails hung ∧ hung.phase 1 = .stepping ∧ ∀ st', ¬ UStep firstFails hung st' := by
  refine ⟨UReach.step (UReach.step UReach.init (UStep.prepare _ 0 rfl)) (UStep.prepare _ 1 (by decide)),
    by decide, ?_⟩
  intro st' hs
  cases hs with
  | prepare r h =>
    revert h
    fin_cases r <;> decide
  | pass r h hall => exact absurd (hall 0) (by decide)

end ForkFormal.CliqueCommit
