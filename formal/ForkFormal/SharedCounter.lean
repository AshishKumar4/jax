import Mathlib.Tactic

/-!
# Two barriers on one counter, run concurrently, deadlock every rank

The ragged all-to-all's one-shot barrier (`Ra2aBarrier`) takes its value from a counter each rank keeps for its
communicator: a barrier kernel reads the counter, uses one more as its value, and writes that value back once it passes.
Two such kernels on one rank that both read the counter before either writes it take the same value; that rank then
issues one value fewer than its peers, who wait for a value it never stores. The stack's
`third_party/xla/command_buffer_nested_async_order.patch` makes a recorded loop or conditional whose body starts an
async collective wait for the async work its enclosing sequence has in flight on that stream, as stream order runs them
when they run as thunks, so a ragged all-to-all in a loop body runs after an enclosing one not yet joined, and their
barrier kernels never overlap.

Modelled here: each rank runs barriers whose values are a list it is given (`vals r`, in order: an ordered rank's are
`1, 2, …`, those `Ra2aBarrier` runs, which its `deadlock_free` covers; one whose two kernels overlapped repeats a
value); a barrier stores its value into its slot of every rank's pad and passes once every slot of its own pad holds at
least its value. Proved:
- `pad_le_max`: a slot never holds more than the largest value its writer issues;
- `blocked`: a rank never passes a barrier whose value exceeds the largest another rank issues;
- `overlapped_pair_deadlocks`: of two ranks running two barriers, one with its pair overlapped (values `1, 1`), the
  other ordered (`1, 2`), the ordered one never passes its second barrier.
-/

namespace ForkFormal.SharedCounter

/-- The ranks' state: each one's barriers passed, whether it is inside its next one, which ranks it has stored to in it,
and each rank's pad (`pad r s`: the slot rank `s` writes on rank `r`). -/
structure State (n : Nat) where
  idx : Fin n → Nat
  inside : Fin n → Bool
  stored : Fin n → Fin n → Bool
  pad : Fin n → Fin n → Nat

/-- Zeroed pads, no barrier passed or entered. -/
def State.init (n : Nat) : State n := ⟨fun _ => 0, fun _ => false, fun _ _ => false, fun _ _ => 0⟩

/-- The value of rank `r`'s current barrier. -/
def value {n : Nat} (vals : Fin n → List Nat) (st : State n) (r : Fin n) : Nat := (vals r).getD (st.idx r) 0

/-- One step of a rank running the barriers `vals r`. -/
inductive Step {n : Nat} (vals : Fin n → List Nat) : State n → State n → Prop
  | enter (st : State n) (r : Fin n) (hout : st.inside r = false) (hleft : st.idx r < (vals r).length) :
      Step vals st { st with inside := Function.update st.inside r true,
                              stored := Function.update st.stored r (fun _ => false) }
  | store (st : State n) (r t : Fin n) (hin : st.inside r = true) (hnot : st.stored r t = false) :
      Step vals st { st with stored := Function.update st.stored r (Function.update (st.stored r) t true),
                              pad := Function.update st.pad t (Function.update (st.pad t) r (value vals st r)) }
  | pass (st : State n) (r : Fin n) (hin : st.inside r = true) (hall : ∀ t, st.stored r t = true)
      (hseen : ∀ t, value vals st r ≤ st.pad r t) :
      Step vals st { st with idx := Function.update st.idx r (st.idx r + 1),
                              inside := Function.update st.inside r false }

/-- The states a run from `init` reaches. -/
inductive Reach {n : Nat} (vals : Fin n → List Nat) : State n → Prop
  | init : Reach vals (State.init n)
  | step {st st'} : Reach vals st → Step vals st st' → Reach vals st'

/-- The largest value a rank issues. -/
def top (l : List Nat) : Nat := l.foldr max 0

theorem getD_le_top (l : List Nat) (i : Nat) : l.getD i 0 ≤ top l := by
  induction l generalizing i with
  | nil => simp [top]
  | cons x xs ih =>
    cases i with
    | zero => simp [top]
    | succ i => exact (ih i).trans (by simp [top])

/-- **A slot never holds more than the largest value its writer issues.** -/
theorem pad_le_max {n : Nat} (vals : Fin n → List Nat) {st : State n} (h : Reach vals st) :
    ∀ r s, st.pad r s ≤ top (vals s) := by
  induction h with
  | init => intro r s; simp [State.init]
  | @step st st' _ hs ih =>
    cases hs with
    | enter r _ _ => exact ih
    | pass r _ _ _ => exact ih
    | store r t _ _ =>
      intro a b
      by_cases h1 : a = t
      · by_cases h2 : b = r
        · rw [h1, h2]
          simpa [Function.update_apply, value] using getD_le_top (vals r) (st.idx r)
        · simpa [Function.update_apply, h1, h2] using ih t b
      · simpa [Function.update_apply, h1] using ih a b

/-- **A rank never passes a barrier whose value exceeds the largest another rank issues.** -/
theorem blocked {n : Nat} (vals : Fin n → List Nat) {st : State n} (h : Reach vals st) (p r : Fin n)
    (hv : top (vals r) < value vals st p) : ¬ ∀ t, value vals st p ≤ st.pad p t := by
  intro hall
  have := hall r
  have := pad_le_max vals h p r
  omega

/-- The two ranks' barriers: rank 0's pair overlapped on one counter read, rank 1's ordered. -/
def overlapped : Fin 2 → List Nat := fun r => if r = 0 then [1, 1] else [1, 2]

/-- **An overlapped pair deadlocks**: rank 1 never passes its second barrier, whose value 2 rank 0 never stores. -/
theorem overlapped_pair_deadlocks {st : State 2} (h : Reach overlapped st) : st.idx 1 ≤ 1 := by
  induction h with
  | init => simp [State.init]
  | @step st st' hr hs ih =>
    cases hs with
    | enter r _ _ => exact ih
    | store r t _ _ => exact ih
    | pass r hin hall hseen =>
      simp only [Function.update_apply]
      split_ifs with h1
      · subst h1
        by_contra hgt
        have hidx : st.idx 1 = 1 := Nat.le_antisymm ih (by omega)
        have hval : value overlapped st 1 = 2 := by simp [value, hidx, overlapped]
        exact blocked overlapped hr 1 0 (by rw [hval]; simp [top, overlapped]) hseen
      · exact ih

end ForkFormal.SharedCounter
