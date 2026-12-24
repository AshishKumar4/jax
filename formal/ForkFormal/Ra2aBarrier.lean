import Mathlib.Tactic
import Mathlib.Data.Fintype.Card

/-!
# The ragged all-to-all's one-shot barrier, and the hang of a loop around it

XLA's multi-GPU barrier (`MultiGpuBarrierKernelImpl`, `SyncRemoteBlocks`) synchronizes `n` ranks through signal pads in
symmetric memory: rank `r` keeps a counter `c r` (its `sync_counter`, the barriers it has passed); its next barrier
takes the value `v = c r + 1`, stores `v` into its slot of every rank's pad (`PutSignalFlag`, a system-scope release),
spins until every slot of its own pad holds at least `v` (`WaitSignalFlag`, acquire loads, `< expected` loops), and
sets `c r := v`. The stack's `third_party/xla/ragged_all_to_all_thunk_barrier.patch` zeroes the pads and the counter
when the thunk initializes and registers them only after every rank committed its preparation;
`third_party/xla/command_buffer_ra2a_control_flow_on_host.patch` keeps control flow around a ragged all-to-all on the
host.

Modelled here (one block's pads; the others' are alike and independent): each rank runs `K r` barriers, a step being a
rank entering its next barrier, one of its stores, or its passing the barrier once it stored to every rank and every
slot of its pad holds its value. Proved, from zeroed pads and counters:
- `pad_eq`: every reachable state's slots hold exactly what their writers' progress says;
- `synchronizes`: no rank passes its barrier `v` before every rank has entered its barrier `v`;
- `deadlock_free`: where every rank runs the same number of barriers, some step is enabled in every reachable state but
  the final one, in which all passed all;
- `passes_at_most_the_fewest`: no rank passes more barriers than the rank running fewest runs; so where a rank runs
  more barriers than another, it never finishes, and a run that ends leaves it spinning in a barrier no peer enters. A loop around the barrier whose trip count each rank decides
  on its own device (a CUDA graph conditional node) is such a divergence the moment two ranks' counts differ.
- `stale_pad_passes_early`: a pad not zeroed lets a rank pass a barrier no peer has entered, which is why the patch
  zeroes them at initialization.

Values are natural numbers: the `uint32_t` counters wrap after `2^32` barriers, which no run reaches.
-/

namespace ForkFormal.Ra2aBarrier

/-- The ranks' state: each one's counter, whether it is inside its next barrier, which ranks it has stored to in it,
and each rank's pad (`pad r s`: the slot rank `s` writes on rank `r`). -/
structure State (n : Nat) where
  c : Fin n → Nat
  inside : Fin n → Bool
  stored : Fin n → Fin n → Bool
  pad : Fin n → Fin n → Nat

/-- Zeroed pads and counters, no rank inside a barrier. -/
def State.init (n : Nat) : State n :=
  ⟨fun _ => 0, fun _ => false, fun _ _ => false, fun _ _ => 0⟩

/-- One step of rank `r` running `K r` barriers. -/
inductive Step {n : Nat} (K : Fin n → Nat) : State n → State n → Prop
  /-- `r` enters its next barrier, its stores not yet made. -/
  | enter (s : State n) (r : Fin n) (hout : s.inside r = false) (hleft : s.c r < K r) :
      Step K s { s with inside := Function.update s.inside r true,
                        stored := Function.update s.stored r (fun _ => false) }
  /-- `r`, inside its barrier, stores its value `c r + 1` into its slot on rank `t`. -/
  | store (s : State n) (r t : Fin n) (hin : s.inside r = true) (hnot : s.stored r t = false) :
      Step K s { s with stored := Function.update s.stored r (Function.update (s.stored r) t true),
                        pad := Function.update s.pad t (Function.update (s.pad t) r (s.c r + 1)) }
  /-- `r` passes its barrier: it stored to every rank, and every slot of its pad holds at least its value. -/
  | pass (s : State n) (r : Fin n) (hin : s.inside r = true) (hall : ∀ t, s.stored r t = true)
      (hseen : ∀ t, s.c r + 1 ≤ s.pad r t) :
      Step K s { s with c := Function.update s.c r (s.c r + 1), inside := Function.update s.inside r false }

/-- The states a run from `init` reaches. -/
inductive Reach {n : Nat} (K : Fin n → Nat) : State n → Prop
  | init : Reach K (State.init n)
  | step {s s'} : Reach K s → Step K s s' → Reach K s'

/-- What rank `s` has stored to rank `r`: its counter, and one more where it stored its current barrier's value. -/
def written {n : Nat} (st : State n) (r s : Fin n) : Nat :=
  st.c s + if st.inside s = true ∧ st.stored s r = true then 1 else 0

/-- Every reachable state's slots hold what their writers' progress says, no rank passed more barriers than it runs,
and a rank inside a barrier has one left. -/
theorem pad_eq {n : Nat} (K : Fin n → Nat) {st : State n} (h : Reach K st) :
    (∀ r s, st.pad r s = written st r s) ∧ (∀ r, st.c r ≤ K r) ∧ (∀ r, st.inside r = true → st.c r < K r) := by
  induction h with
  | init =>
    refine ⟨fun _ _ => ?_, fun _ => Nat.zero_le _, fun _ h => ?_⟩
    · simp [State.init, written]
    · simp [State.init] at h
  | step _ hs ih =>
    obtain ⟨hpad, hle, hlt⟩ := ih
    cases hs with
    | enter r hout hleft =>
      refine ⟨fun a b => ?_, hle, fun a ha => ?_⟩
      · rw [hpad a b]
        simp only [written, Function.update_apply]
        split_ifs <;> simp_all
      · simp only [Function.update_apply] at ha
        split_ifs at ha with h1
        · subst h1; exact hleft
        · exact hlt a ha
    | store r t hin hnot =>
      refine ⟨fun a b => ?_, hle, hlt⟩
      simp only [written, Function.update_apply]
      split_ifs with h1 h2 <;> simp_all [written]
    | pass r hin hall hseen =>
      refine ⟨fun a b => ?_, fun a => ?_, fun a ha => ?_⟩
      · rw [hpad a b]
        simp only [written, Function.update_apply]
        split_ifs with h1 <;> simp_all
      · simp only [Function.update_apply]
        split_ifs with h1
        · subst h1; exact hlt a hin
        · exact hle a
      · simp only [Function.update_apply] at ha ⊢
        split_ifs at ha ⊢ with h1
        exact hlt a ha

/-- What a rank has stored to another is at most the barriers it runs. -/
theorem written_le {n : Nat} (K : Fin n → Nat) {st : State n} (h : Reach K st) (r t : Fin n) :
    written st r t ≤ K t := by
  obtain ⟨-, hle, hlt⟩ := pad_eq K h
  simp only [written]
  split_ifs with hc
  · have := hlt t hc.1; omega
  · simpa using hle t

/-- **The barrier synchronizes**: a rank passing its barrier `v` finds every rank inside its barrier `v` or past it. -/
theorem synchronizes {n : Nat} (K : Fin n → Nat) {st : State n} (h : Reach K st) (r : Fin n)
    (hseen : ∀ t, st.c r + 1 ≤ st.pad r t) (t : Fin n) :
    st.c r + 1 ≤ st.c t + if st.inside t = true then 1 else 0 := by
  have := hseen t
  rw [(pad_eq K h).1 r t] at this
  simp only [written] at this
  by_cases h1 : st.inside t = true
  · by_cases h2 : st.stored t r = true
    · simp only [h1, h2, and_self, ↓reduceIte] at this ⊢; omega
    · simp only [h1, h2, Bool.false_eq_true, and_false, ↓reduceIte] at this ⊢; omega
  · simp only [h1, Bool.false_eq_true, false_and, ↓reduceIte] at this ⊢; omega

/-- **No rank passes more barriers than the rank running fewest runs.** Where a rank runs more barriers than another,
it never finishes: every run that ends leaves it spinning in a barrier its peer never enters. -/
theorem passes_at_most_the_fewest {n : Nat} (K : Fin n → Nat) {st : State n} (h : Reach K st) (r t : Fin n) :
    st.c r ≤ K t := by
  induction h with
  | init => simp [State.init]
  | step hr hs ih =>
    cases hs with
    | enter a _ _ => exact ih
    | store a b _ _ => exact ih
    | pass a hin hall hseen =>
      simp only [Function.update_apply]
      split_ifs with h1
      · subst h1
        have hw := written_le K hr r t
        have := hseen t
        rw [(pad_eq K hr).1 r t] at this
        omega
      · exact ih

/-- **No deadlock where every rank runs the same barriers**: in every reachable state but the one in which all passed
all `k`, some step is enabled. -/
theorem deadlock_free {n : Nat} (k : Nat) {st : State n} (h : Reach (fun _ => k) st) (hnot : ∃ r, st.c r < k) :
    ∃ st', Step (fun _ => k) st st' := by
  obtain ⟨hpad, hle, -⟩ := pad_eq _ h
  -- A rank outside its barrier with barriers left enters.
  by_cases hfree : ∃ r, st.inside r = false ∧ st.c r < k
  · obtain ⟨r, hr, hc⟩ := hfree
    exact ⟨_, Step.enter st r hr hc⟩
  simp only [not_exists, not_and, not_lt] at hfree
  -- A rank inside its barrier with a store left stores.
  by_cases hst : ∃ r t, st.inside r = true ∧ st.stored r t = false
  · obtain ⟨r, t, hr, ht⟩ := hst
    exact ⟨_, Step.store st r t hr ht⟩
  simp only [not_exists, not_and, Bool.not_eq_false] at hst
  -- Otherwise a rank of least counter among those with barriers left is inside its barrier, every rank at its
  -- counter has stored its value, and it passes.
  obtain ⟨r0, hr0⟩ := hnot
  have hne : (Finset.univ.filter fun r => st.c r < k).Nonempty := ⟨r0, by simp [hr0]⟩
  obtain ⟨r, hrmem, hmin⟩ := Finset.exists_min_image _ st.c hne
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hrmem
  have inside_of : ∀ u, st.c u < k → st.inside u = true := by
    intro u hu
    by_contra hc
    simp only [Bool.not_eq_true] at hc
    exact absurd hu (not_lt.mpr (hfree u hc))
  have stored_of : ∀ u v, st.inside u = true → st.stored u v = true := fun u v hu => hst u v hu
  refine ⟨_, Step.pass st r (inside_of r hrmem) (fun t => stored_of r t (inside_of r hrmem)) (fun t => ?_)⟩
  rw [hpad r t]
  simp only [written]
  by_cases htk : st.c t < k
  · have hmt := hmin t (by simp [htk])
    simp [inside_of t htk, stored_of t r (inside_of t htk)]
    omega
  · have hkt : k ≤ st.c t := not_lt.mp htk
    have hrk : st.c r < k := hrmem
    split_ifs <;> omega

/-- **A stale pad passes early**: with a slot left from an earlier run, rank 0 passes its first barrier while rank 1
has entered none. -/
theorem stale_pad_passes_early :
    ∃ st : State 2, st.c 1 = 0 ∧ st.inside 1 = false ∧ st.inside 0 = true ∧ (∀ t, st.stored 0 t = true) ∧
      (∀ t, st.c 0 + 1 ≤ st.pad 0 t) :=
  ⟨⟨fun _ => 0, fun r => decide (r = 0), fun _ _ => true, fun _ _ => 1⟩, rfl, rfl, rfl, fun _ => rfl,
    fun _ => le_refl _⟩

end ForkFormal.Ra2aBarrier
