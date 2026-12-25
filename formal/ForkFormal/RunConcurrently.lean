import Mathlib.Tactic

/-!
# The calling thread claims its compile's tasks beside the pool's, so they finish however busy the pool is

The stack's `third_party/xla/instantiate_concurrently.patch` runs a compile's `count` tasks on its thread pool through
`CubinCustomKernelCompiler::RunConcurrently`: it schedules `min(count - 1, threads)` helpers on the pool and claims
tasks itself beside them, each claimer taking the next index from one atomic counter until it passes `count` and
counting every task it ran under a mutex; the calling thread returns once that count is `count`. A pool whose threads
are all busy, its own included where the calling thread is one of them, runs no helper until much later, or never:
were the calling thread to wait for the helpers alone, it would wait for good.

Modelled here: the calling thread and `H` helpers, each ready to claim, holding a task, or out of tasks; the next index
to hand out, the count of tasks run, and how many times each task ran. A claimer takes the next index and holds it
where it is below `count`, else is out; it runs what it holds and is ready again; the calling thread, out, returns
once the count is `count`. A helper the pool never starts takes no step. Proved:
- `runs_once`: no task runs twice, and none runs that is not below `count`;
- `returns_after_all`: the calling thread returns only once every task ran;
- `progress`: until it returns, the calling thread has a step, or a helper holds a task and has one; so no run waits
  on a helper that never starts;
- `alone_returns`: with no helper ever started, the calling thread runs every task and returns;
- `waiting_alone_hangs`: a calling thread that only waits, with no helper started, never returns.
-/

namespace ForkFormal.RunConcurrently

/-- A claimer: ready to claim, holding task `i`, or out of tasks. -/
inductive Agent
  | ready
  | holding (i : Nat)
  | out
  deriving DecidableEq

/-- The calling thread, the helpers, the next index, the tasks counted as run, each task's runs, and whether the
calling thread returned. -/
structure State (H : Nat) where
  caller : Agent
  helper : Fin H → Agent
  next : Nat
  done : Nat
  runs : Nat → Nat
  returned : Bool

/-- As `RunConcurrently` starts: every claimer ready, nothing handed out or run. -/
def State.init (H : Nat) : State H := ⟨.ready, fun _ => .ready, 0, 0, fun _ => 0, false⟩

/-- What a claimer becomes as it claims index `i` of `count`. -/
def claimed (count i : Nat) : Agent := if i < count then .holding i else .out

variable {H : Nat} (count : Nat)

/-- One step of the calling thread or of a helper. -/
inductive Step : State H → State H → Prop
  | callerClaim (st : State H) (h : st.caller = .ready) :
      Step st { st with caller := claimed count st.next, next := st.next + 1 }
  | callerRun (st : State H) (i : Nat) (h : st.caller = .holding i) :
      Step st { st with caller := .ready, done := st.done + 1, runs := Function.update st.runs i (st.runs i + 1) }
  | callerReturn (st : State H) (h : st.caller = .out) (hdone : st.done = count) (hr : st.returned = false) :
      Step st { st with returned := true }
  | helperClaim (st : State H) (a : Fin H) (h : st.helper a = .ready) :
      Step st { st with helper := Function.update st.helper a (claimed count st.next), next := st.next + 1 }
  | helperRun (st : State H) (a : Fin H) (i : Nat) (h : st.helper a = .holding i) :
      Step st { st with helper := Function.update st.helper a .ready, done := st.done + 1,
                        runs := Function.update st.runs i (st.runs i + 1) }

/-- The states a run from `start` reaches. -/
inductive Reach (start : State H) : State H → Prop
  | init : Reach start start
  | step {st st'} : Reach start st → Step count st st' → Reach start st'

/-- Whether some claimer holds task `i`. -/
def held (st : State H) (i : Nat) : Prop := st.caller = .holding i ∨ ∃ a, st.helper a = .holding i

/-- The tasks run, below `count`. -/
def ran (st : State H) : Finset Nat := (Finset.range count).filter fun i => st.runs i = 1

/-- What `RunConcurrently` keeps: a task held is handed out, below `count`, not yet run, and held by one claimer
alone; a task ran at most once, and only once handed out; every task handed out below `count` is run or held; the
count of tasks run is how many ran; the calling thread is out or returned only once every index is handed out, and
returned only once the count is `count`. -/
def Inv (st : State H) : Prop :=
  (∀ i, held st i → i < count ∧ i < st.next ∧ st.runs i = 0) ∧
  (∀ i a, st.caller = .holding i → st.helper a ≠ .holding i) ∧
  (∀ i a b, st.helper a = .holding i → st.helper b = .holding i → a = b) ∧
  (∀ i, st.runs i ≤ 1 ∧ (st.runs i = 1 → i < count ∧ i < st.next)) ∧
  (∀ i, i < count → i < st.next → st.runs i = 1 ∨ held st i) ∧
  st.done = (ran count st).card ∧
  (st.caller = .out ∨ st.returned = true → count ≤ st.next) ∧
  (st.returned = true → st.caller = .out ∧ st.done = count)

theorem inv_init : Inv count (State.init H) := by
  refine ⟨fun i hi => ?_, fun i a h => by simp [State.init] at h, fun i a b h => by simp [State.init] at h,
    fun i => by simp [State.init], fun i _ h => by simp [State.init] at h, ?_, fun h => ?_, fun h => ?_⟩
  · rcases hi with h | ⟨a, h⟩ <;> simp [State.init] at h
  · simp [State.init, ran]
  · rcases h with h | h <;> simp [State.init] at h
  · simp [State.init] at h

/-- The tasks run once `i`, held and so not run, runs. -/
theorem ran_run (st st' : State H) (i : Nat) (hi : i < count) (h0 : st.runs i = 0)
    (hr : st'.runs = Function.update st.runs i (st.runs i + 1)) : ran count st' = insert i (ran count st) := by
  ext j
  by_cases hj : j = i
  · subst hj; simp [ran, hi, h0, hr]
  · simp [ran, hr, Function.update_apply, hj]

theorem not_mem_ran (st : State H) (i : Nat) (h0 : st.runs i = 0) : i ∉ ran count st := by
  simp [ran, h0]

theorem inv_step {st st' : State H} (hinv : Inv count st) (hs : Step count st st') : Inv count st' := by
  obtain ⟨hheld, hcu, hhu, hruns, hcover, hdone, hout, hret⟩ := hinv
  cases hs with
  | callerClaim h =>
    dsimp only [Inv, held]
    refine ⟨fun i hi => ?_, fun i a hc => ?_, fun i a b ha hb => hhu i a b ha hb, fun i => ?_, fun i hi hn => ?_,
      hdone, fun ho => ?_, fun hr => ?_⟩
    · rcases hi with hc | ⟨a, ha⟩
      · simp only [claimed] at hc
        split_ifs at hc with hlt
        · cases hc
          refine ⟨hlt, by omega, ?_⟩
          by_contra hne
          have := (hruns st.next).1
          have := ((hruns st.next).2 (by omega)).2
          omega
      · obtain ⟨h1, h2, h3⟩ := hheld i (Or.inr ⟨a, ha⟩)
        exact ⟨h1, by omega, h3⟩
    · simp only [claimed] at hc
      split_ifs at hc with hlt
      cases hc
      intro ha
      have := (hheld st.next (Or.inr ⟨a, ha⟩)).2.1
      omega
    · obtain ⟨h1, h2⟩ := hruns i
      exact ⟨h1, fun h => ⟨(h2 h).1, by have := (h2 h).2; omega⟩⟩
    · by_cases hlast : i = st.next
      · subst hlast
        right; left
        simp [claimed, hi]
      · rcases hcover i hi (by omega) with hr | hr
        · exact Or.inl hr
        · right
          rcases hr with hc | hh
          · rw [h] at hc; cases hc
          · exact Or.inr hh
    · rcases ho with ho | ho
      · simp only [claimed] at ho
        split_ifs at ho with hlt
        omega
      · obtain ⟨hc, -⟩ := hret ho
        rw [h] at hc; cases hc
    · obtain ⟨hc, -⟩ := hret hr
      rw [h] at hc; cases hc
  | callerRun i h =>
    obtain ⟨hic, hin, hi0⟩ := hheld i (Or.inl h)
    dsimp only [Inv, held]
    refine ⟨fun j hj => ?_, fun j a hc => by simp at hc, fun j a b ha hb => hhu j a b ha hb, fun j => ?_,
      fun j hj hn => ?_, ?_, fun ho => ?_, fun hr => ?_⟩
    · rcases hj with hc | ⟨a, ha⟩
      · simp at hc
      · obtain ⟨h1, h2, h3⟩ := hheld j (Or.inr ⟨a, ha⟩)
        have hji : j ≠ i := fun e => hcu i a h (e ▸ ha)
        exact ⟨h1, h2, by simpa [Function.update_apply, hji] using h3⟩
    · by_cases hji : j = i
      · subst hji; simp [hi0, hic, hin]
      · simpa [Function.update_apply, hji] using hruns j
    · by_cases hji : j = i
      · subst hji; left; simp [hi0]
      · rcases hcover j hj hn with hr | hr
        · left; simpa [Function.update_apply, hji] using hr
        · right
          rcases hr with hc | hh
          · rw [h] at hc; cases hc; exact absurd rfl hji
          · exact Or.inr hh
    · rw [ran_run count st _ i hic hi0 rfl, Finset.card_insert_of_notMem (not_mem_ran count st i hi0), hdone]
    · rcases ho with ho | ho
      · simp at ho
      · exact absurd (hret ho).1 (by rw [h]; simp)
    · exact absurd (hret hr).1 (by rw [h]; simp)
  | callerReturn h hd _ =>
    dsimp only [Inv, held]
    refine ⟨fun i hi => hheld i (by simpa [held] using hi), fun i a hc => by simp [h] at hc,
      fun i a b ha hb => hhu i a b ha hb, hruns, fun i hi hn => by simpa [held] using hcover i hi hn, hdone,
      fun _ => hout (Or.inl h), fun _ => ⟨h, hd⟩⟩
  | helperClaim a h =>
    dsimp only [Inv, held]
    refine ⟨fun i hi => ?_, fun i b hc => ?_, fun i b c hb hc => ?_, fun i => ?_, fun i hi hn => ?_, hdone,
      fun ho => ?_, fun hr => hret hr⟩
    · rcases hi with hc | ⟨b, hb⟩
      · obtain ⟨h1, h2, h3⟩ := hheld i (Or.inl hc)
        exact ⟨h1, by omega, h3⟩
      · by_cases hba : b = a
        · subst hba
          simp only [Function.update_self, claimed] at hb
          split_ifs at hb with hlt
          cases hb
          refine ⟨hlt, by omega, ?_⟩
          by_contra hne
          have := (hruns st.next).1
          have := ((hruns st.next).2 (by omega)).2
          omega
        · obtain ⟨h1, h2, h3⟩ := hheld i (Or.inr ⟨b, by simpa [Function.update_apply, hba] using hb⟩)
          exact ⟨h1, by omega, h3⟩
    · by_cases hba : b = a
      · subst hba
        simp only [Function.update_self, claimed]
        split_ifs with hlt
        · intro he
          cases he
          have := (hheld st.next (Or.inl hc)).2.1
          omega
        · simp
      · simpa [Function.update_apply, hba] using hcu i b hc
    · -- A helper that claimed holds the index just handed out, which no other holds.
      have fresh : ∀ d, d ≠ a → st.helper d ≠ .holding st.next := by
        intro d _ hd
        have := (hheld st.next (Or.inr ⟨d, hd⟩)).2.1
        omega
      by_cases hba : b = a <;> by_cases hca : c = a
      · rw [hba, hca]
      · subst hba
        simp only [Function.update_self, claimed] at hb
        rw [Function.update_of_ne hca] at hc
        split_ifs at hb with hlt
        cases hb
        exact absurd hc (fresh c hca)
      · subst hca
        simp only [Function.update_self, claimed] at hc
        rw [Function.update_of_ne hba] at hb
        split_ifs at hc with hlt
        cases hc
        exact absurd hb (fresh b hba)
      · rw [Function.update_of_ne hba] at hb
        rw [Function.update_of_ne hca] at hc
        exact hhu i b c hb hc
    · obtain ⟨h1, h2⟩ := hruns i
      exact ⟨h1, fun h => ⟨(h2 h).1, by have := (h2 h).2; omega⟩⟩
    · by_cases hlast : i = st.next
      · subst hlast
        right; right
        exact ⟨a, by simp [claimed, hi]⟩
      · rcases hcover i hi (by omega) with hr | hr
        · exact Or.inl hr
        · right
          rcases hr with hc | ⟨b, hb⟩
          · exact Or.inl hc
          · refine Or.inr ⟨b, ?_⟩
            by_cases hba : b = a
            · subst hba; rw [h] at hb; cases hb
            · simpa [Function.update_apply, hba] using hb
    · have := hout ho
      omega
  | helperRun a i h =>
    obtain ⟨hic, hin, hi0⟩ := hheld i (Or.inr ⟨a, h⟩)
    dsimp only [Inv, held]
    refine ⟨fun j hj => ?_, fun j b hc => ?_, fun j b c hb hc => ?_, fun j => ?_, fun j hj hn => ?_, ?_,
      fun ho => hout ho, fun hr => ⟨(hret hr).1, ?_⟩⟩
    · have hji : j ≠ i := by
        intro e
        rw [e] at hj
        rcases hj with hc | ⟨b, hb⟩
        · exact hcu i a hc h
        · by_cases hba : b = a
          · subst hba; simp at hb
          · rw [Function.update_of_ne hba] at hb
            exact hba (hhu i b a hb h)
      have hj' : held st j := by
        rcases hj with hc | ⟨b, hb⟩
        · exact Or.inl hc
        · by_cases hba : b = a
          · subst hba; simp at hb
          · exact Or.inr ⟨b, by rwa [Function.update_of_ne hba] at hb⟩
      obtain ⟨h1, h2, h3⟩ := hheld j hj'
      exact ⟨h1, h2, by simpa [Function.update_apply, hji] using h3⟩
    · by_cases hba : b = a
      · subst hba; simp
      · rw [Function.update_of_ne hba]; exact hcu j b hc
    · by_cases hba : b = a
      · subst hba; simp at hb
      · by_cases hca : c = a
        · subst hca; simp at hc
        · rw [Function.update_of_ne hba] at hb
          rw [Function.update_of_ne hca] at hc
          exact hhu j b c hb hc
    · by_cases hji : j = i
      · subst hji; simp [hi0, hic, hin]
      · simpa [Function.update_apply, hji] using hruns j
    · by_cases hji : j = i
      · subst hji; left; simp [hi0]
      · rcases hcover j hj hn with hr | hr
        · left; simpa [Function.update_apply, hji] using hr
        · right
          rcases hr with hc | ⟨b, hb⟩
          · exact Or.inl hc
          · refine Or.inr ⟨b, ?_⟩
            by_cases hba : b = a
            · subst hba; rw [h] at hb; cases hb; exact absurd rfl hji
            · rwa [Function.update_of_ne hba]
    · rw [ran_run count st _ i hic hi0 rfl, Finset.card_insert_of_notMem (not_mem_ran count st i hi0), hdone]
    · -- The calling thread returned only once every task ran, so no helper still held one.
      exfalso
      obtain ⟨-, hd⟩ := hret hr
      have hsub : ran count st ⊆ Finset.range count := Finset.filter_subset _ _
      have heq : ran count st = Finset.range count :=
        Finset.eq_of_subset_of_card_le hsub (by rw [Finset.card_range, ← hdone, hd])
      have hmem : i ∈ ran count st := by rw [heq]; exact Finset.mem_range.2 hic
      exact not_mem_ran count st i hi0 hmem

theorem inv_reach {start st : State H} (h0 : Inv count start) (h : Reach count start st) : Inv count st := by
  induction h with
  | init => exact h0
  | step _ hs ih => exact inv_step count ih hs

/-- **No task runs twice**, and none runs that is not below `count`. -/
theorem runs_once {st : State H} (h : Reach count (State.init H) st) (i : Nat) :
    st.runs i ≤ 1 ∧ (st.runs i = 1 → i < count) := by
  obtain ⟨-, -, -, hruns, -⟩ := inv_reach count (inv_init count) h
  exact ⟨(hruns i).1, fun h1 => ((hruns i).2 h1).1⟩

/-- **The calling thread returns only once every task ran.** -/
theorem returns_after_all {st : State H} (h : Reach count (State.init H) st) (hr : st.returned = true) (i : Nat)
    (hi : i < count) : st.runs i = 1 := by
  obtain ⟨-, -, -, -, -, hdone, -, hret⟩ := inv_reach count (inv_init count) h
  have hsub : ran count st ⊆ Finset.range count := Finset.filter_subset _ _
  have heq : ran count st = Finset.range count :=
    Finset.eq_of_subset_of_card_le hsub (by rw [Finset.card_range, ← hdone, (hret hr).2])
  have hmem : i ∈ ran count st := by rw [heq]; exact Finset.mem_range.2 hi
  exact (Finset.mem_filter.1 hmem).2

/-- **Progress**: until the calling thread returns, it has a step, or a helper holds a task and has a step; no run
waits on a helper that never starts. -/
theorem progress {st : State H} (h : Reach count (State.init H) st) (hr : st.returned = false) :
    (∃ st', Step count st st' ∧ st'.helper = st.helper) ∨ ∃ a i, st.helper a = .holding i := by
  obtain ⟨hheld, -, -, -, hcover, hdone, hout, -⟩ := inv_reach count (inv_init count) h
  cases hc : st.caller with
  | ready => exact Or.inl ⟨_, Step.callerClaim st hc, rfl⟩
  | holding i => exact Or.inl ⟨_, Step.callerRun st i hc, rfl⟩
  | out =>
    have hnext := hout (Or.inl hc)
    by_cases hd : st.done = count
    · exact Or.inl ⟨_, Step.callerReturn st hc hd hr, rfl⟩
    · -- Some task below `count` has not run, and the calling thread, out, does not hold it: a helper does.
      right
      have hsub : ran count st ⊆ Finset.range count := Finset.filter_subset _ _
      have hne : ran count st ≠ Finset.range count := by
        intro heq
        apply hd
        rw [hdone, heq, Finset.card_range]
      obtain ⟨i, hi, hni⟩ := Finset.exists_of_ssubset (Finset.ssubset_iff_subset_ne.2 ⟨hsub, hne⟩)
      have hic := Finset.mem_range.1 hi
      rcases hcover i hic (by omega) with hr1 | hheld'
      · exact absurd (by simp [ran, hic, hr1]) hni
      · rcases hheld' with hcall | ⟨a, ha⟩
        · rw [hc] at hcall; cases hcall
        · exact ⟨a, i, ha⟩

/-- **Alone, the calling thread runs every task and returns**: two tasks, no helper started. -/
theorem alone_returns : ∃ st, Reach 2 (State.init 0) st ∧ st.returned = true :=
  ⟨_, Reach.step (Reach.step (Reach.step (Reach.step (Reach.step (Reach.step Reach.init
      (Step.callerClaim _ rfl)) (Step.callerRun _ 0 rfl)) (Step.callerClaim _ rfl)) (Step.callerRun _ 1 rfl))
      (Step.callerClaim _ rfl)) (Step.callerReturn _ rfl rfl rfl), rfl⟩

/-- A calling thread that only waits: out from the start, every task left to the helpers. -/
def waiting (H : Nat) : State H := { State.init H with caller := .out }

/-- **Waiting alone hangs**: a calling thread that only waits for its helpers, none of which is ever started, has no
step, though a task is left. -/
theorem waiting_alone_hangs : ¬ ∃ st', Step 1 (waiting 0) st' := by
  rintro ⟨st', hs⟩
  cases hs with
  | callerClaim h => simp [waiting] at h
  | callerRun i h => simp [waiting] at h
  | callerReturn _ hd _ => simp [waiting, State.init] at hd
  | helperClaim a _ => exact a.elim0
  | helperRun a _ _ => exact a.elim0

end ForkFormal.RunConcurrently
