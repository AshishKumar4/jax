import Mathlib.Logic.Relation
import Mathlib.Tactic

/-!
# A multi-process program's processes agree on their persistent caches, and share one compile

Every process of a multi-process program must read it from its persistent cache, or every one compile it: one reading
it while its peers compile would leave them waiting inside a compile it never enters. The stack's `jax/_src/compiler.py`
has them vote (`_Agreement.holding`): in a round numbered by the program's occurrence in the session, each process
states over the coordination service its key and whether it holds the entry, reads every peer's statement, and counts
itself done with the round; the one whose count completes it deletes the round. Each then reads where every one holds
the entry under one key, and compiles otherwise. Where every one would share a binary under one key, the program's
leader (the process of its lowest device) answers the round (`_compile_and_share_module`): with the binary it compiles
in it, or, where it holds an earlier round's binary, that round's number, or its failure. Its followers load the
binary, or the earlier round's, or raise the failure. An answer is written once and stays.

Modelled here, the vote: `n` processes in one round, a statement once written there until the round is deleted, a
process reading every statement once each is written and the round is not deleted. Proved:
- `deleted_once_all_read`: the round is deleted only once every process is done, every statement read;
- `reads_every_statement`: a process that has read the round has read every process's statement, so all decide alike;
- `deadlock_free`: every reachable state but the final one, every process done, has a step enabled;
- `deleted_by_its_reader_hangs`: were each process to delete the round once it has read it, two processes reach a
  state with no step enabled, the second never having read.

And the shared compile: the rounds of one shared program, its leader's threads, each looking at the round whose binary
the leader holds as it begins one, and a follower's, each looking at its own. Proved:
- `chases_a_binary`: an answer naming an earlier round names one answered with its binary, so a follower that holds
  another fetches that binary, never another round's number or nothing;
- `follower_moves`: a follower's round whose answer is written always has a step enabled, so no follower waits on an
  answered round;
- `forgotten_hangs`: were a round's answer deleted once its follower is done, the leader holding round 1's binary and
  the follower round 2's (their threads having finished in other orders), the follower's round 3 waits forever for
  round 1's answer.
-/

namespace ForkFormal.CacheVote

/-! ## The vote -/

/-- Where a process is in a vote round: its statement not written, written, every statement read, or counted done. -/
inductive Phase
  | idle | stated | read | done
  deriving DecidableEq

/-- A vote round among `n` processes: where each one is, and whether the round is deleted. -/
structure Vote (n : Nat) where
  phase : Fin n → Phase
  deleted : Bool

/-- No process has stated. -/
def Vote.init (n : Nat) : Vote n := ⟨fun _ => .idle, false⟩

/-- Whether process `s` has written its statement. -/
abbrev Vote.stated {n : Nat} (v : Vote n) (s : Fin n) : Prop := v.phase s ≠ .idle

/-- One step of a process in the round. -/
inductive Step {n : Nat} : Vote n → Vote n → Prop
  /-- It writes its statement. -/
  | state (v : Vote n) (r : Fin n) (h : v.phase r = .idle) :
      Step v ⟨Function.update v.phase r .stated, v.deleted⟩
  /-- It reads every statement, each there once written, while the round is not deleted. -/
  | read (v : Vote n) (r : Fin n) (h : v.phase r = .stated) (hall : ∀ s, v.stated s) (hd : v.deleted = false) :
      Step v ⟨Function.update v.phase r .read, v.deleted⟩
  /-- It counts itself done; the one whose count completes the round, every other done, deletes it. -/
  | count (v : Vote n) (r : Fin n) (h : v.phase r = .read) :
      Step v ⟨Function.update v.phase r .done, v.deleted || decide (∀ s, s ≠ r → v.phase s = .done)⟩

/-- One step of a process were each to delete the round once it has read it. -/
inductive UStep {n : Nat} : Vote n → Vote n → Prop
  | state (v : Vote n) (r : Fin n) (h : v.phase r = .idle) :
      UStep v ⟨Function.update v.phase r .stated, v.deleted⟩
  | read (v : Vote n) (r : Fin n) (h : v.phase r = .stated) (hall : ∀ s, v.stated s) (hd : v.deleted = false) :
      UStep v ⟨Function.update v.phase r .read, v.deleted⟩
  | drop (v : Vote n) (r : Fin n) (h : v.phase r = .read) :
      UStep v ⟨Function.update v.phase r .done, true⟩

/-- The states a round reaches. -/
inductive Reach {n : Nat} : Vote n → Prop
  | init : Reach (Vote.init n)
  | step {v v'} : Reach v → Step v v' → Reach v'

/-- The states a round reaches where each process deletes it once it has read it. -/
inductive UReach {n : Nat} : Vote n → Prop
  | init : UReach (Vote.init n)
  | step {v v'} : UReach v → UStep v v' → UReach v'

/-- What the count keeps: a deleted round has every process done, and one that has read it every statement written. -/
def Inv {n : Nat} (v : Vote n) : Prop :=
  (v.deleted = true → ∀ s, v.phase s = .done) ∧ (∀ r, (v.phase r = .read ∨ v.phase r = .done) → ∀ s, v.stated s)

/-- A process's statement, once written, stays written whatever it then does. -/
theorem stated_update {n : Nat} {v : Vote n} {r s : Fin n} {p : Phase} (hp : p ≠ .idle) (hs : v.stated s) :
    Function.update v.phase r p s ≠ .idle := by
  by_cases e : s = r
  · subst e; simpa using hp
  · simpa [Function.update_apply, e] using hs

theorem inv_reach {n : Nat} {v : Vote n} (h : Reach v) : Inv v := by
  induction h with
  | init => exact ⟨fun hd => by simp [Vote.init] at hd, fun r hr => by simp [Vote.init] at hr⟩
  | @step w _ _ hs ih =>
    obtain ⟨hdel, hread⟩ := ih
    cases hs with
    | state r h =>
      refine ⟨fun hd _ => absurd (hdel hd r) (by rw [h]; decide), fun r' hr' _ => ?_⟩
      have e : r' ≠ r := by
        rintro rfl
        simp at hr'
      have hold := hread r' (by simpa [Function.update_apply, e] using hr')
      exact absurd h (hold r)
    | read r h hall hd =>
      refine ⟨fun hd' => absurd hd (by rw [show w.deleted = true from hd']; decide), fun _ _ s => ?_⟩
      exact stated_update (by decide) (hall s)
    | count r h =>
      refine ⟨fun hd s => ?_, fun _ _ s => ?_⟩
      · have hnot : w.deleted = false := by
          cases e : w.deleted
          · rfl
          · exact absurd (hdel e r) (by rw [h]; decide)
        simp only [hnot, Bool.false_or, decide_eq_true_eq] at hd
        by_cases e : s = r
        · subst e; simp
        · simpa [Function.update_apply, e] using hd s e
      · exact stated_update (by decide) (hread r (Or.inl h) s)

/-- **The round is deleted only once every process has read it**: a deleted round has every process done, so no
process waits for a statement the deletion took. -/
theorem deleted_once_all_read {n : Nat} {v : Vote n} (h : Reach v) (hd : v.deleted = true) (s : Fin n) :
    v.phase s = .done :=
  (inv_reach h).1 hd s

/-- **Every process decides on every statement**: one that has read the round has read each process's, written once,
so every process takes the path the same statements decide. -/
theorem reads_every_statement {n : Nat} {v : Vote n} (h : Reach v) (r : Fin n)
    (hr : v.phase r = .read ∨ v.phase r = .done) (s : Fin n) : v.stated s :=
  (inv_reach h).2 r hr s

/-- The final state: every process done. -/
def Final {n : Nat} (v : Vote n) : Prop := ∀ r, v.phase r = .done

/-- **No round deadlocks**: every reachable state but the final one has a step enabled. -/
theorem deadlock_free {n : Nat} {v : Vote n} (h : Reach v) (hnf : ¬ Final v) : ∃ v', Step v v' := by
  by_cases hi : ∃ r, v.phase r = .idle
  · obtain ⟨r, hr⟩ := hi
    exact ⟨_, Step.state v r hr⟩
  · push Not at hi
    by_cases hs : ∃ r, v.phase r = .stated
    · obtain ⟨r, hr⟩ := hs
      have hd : v.deleted = false := by
        cases e : v.deleted
        · rfl
        · exact absurd (deleted_once_all_read h e r) (by rw [hr]; decide)
      exact ⟨_, Step.read v r hr hi hd⟩
    · push Not at hs
      have hread : ∃ r, v.phase r = .read := by
        by_contra hno
        push Not at hno
        apply hnf
        intro r
        cases e : v.phase r with
        | idle => exact absurd e (hi r)
        | stated => exact absurd e (hs r)
        | read => exact absurd e (hno r)
        | done => rfl
      obtain ⟨r, hr⟩ := hread
      exact ⟨_, Step.count v r hr⟩

/-- Process 0 stated. -/
def oneStated : Vote 2 := ⟨Function.update (Vote.init 2).phase 0 .stated, false⟩

/-- Both stated. -/
def bothStated : Vote 2 := ⟨Function.update oneStated.phase 1 .stated, false⟩

/-- Process 0 has read the round. -/
def firstRead : Vote 2 := ⟨Function.update bothStated.phase 0 .read, false⟩

/-- Process 0 has deleted the round it read; process 1 has yet to read it. -/
def dropped : Vote 2 := ⟨Function.update firstRead.phase 0 .done, true⟩

/-- **A round its first reader deletes hangs its peer**: were each process to delete the round once it has read it,
two processes reach a state with no step enabled, the second never having read. -/
theorem deleted_by_its_reader_hangs :
    UReach dropped ∧ dropped.phase 1 = .stated ∧ ∀ v', ¬ UStep dropped v' := by
  refine ⟨UReach.step (UReach.step (UReach.step (UReach.step UReach.init (UStep.state _ 0 (by decide)))
    (UStep.state _ 1 (by decide))) (UStep.read _ 0 (by decide) (by decide) rfl)) (UStep.drop _ 0 (by decide)),
    by decide, ?_⟩
  intro v' hs
  cases hs with
  | state r h =>
    revert h
    fin_cases r <;> decide
  | read r h hall hd => exact absurd hd (by decide)
  | drop r h =>
    revert h
    fin_cases r <;> decide

/-! ## The shared compile -/

/-- What the leader answers a round with: the binary it compiled in it, the number of an earlier round whose binary
it holds, or its failure. -/
inductive Answer
  | binary
  | held (m : Nat)
  | failed
  deriving DecidableEq

/-- Where one of the leader's threads is in a round: not begun, begun holding the binary of the round it names (none
where it holds none), or done, having answered. -/
inductive Lead
  | idle
  | looked (holds : Option Nat)
  | answered
  deriving DecidableEq

/-- Where one of a follower's threads is in a round: not begun, waiting for the round's answer holding the binary of
the round it names, fetching the binary of the earlier round an answer names, done, or raised. -/
inductive Follow
  | idle
  | waiting (holds : Option Nat)
  | fetching (m : Nat)
  | done
  | raised
  deriving DecidableEq

/-- A shared program's rounds, by number: each one's answer once written, the leader's thread and the follower's in
each, and the round whose binary the leader holds, and the follower. -/
structure Share where
  answer : Nat → Option Answer
  lead : Nat → Lead
  follow : Nat → Follow
  leader : Option Nat
  follower : Option Nat

/-- No round begun, no binary held. -/
def Share.init : Share := ⟨fun _ => none, fun _ => .idle, fun _ => .idle, none, none⟩

/-- One step of a thread of the leader or of the follower in round `k`. -/
inductive SStep : Share → Share → Prop
  /-- The leader's thread begins round `k`, looking at the binary the leader holds. -/
  | look (st : Share) (k : Nat) (h : st.lead k = .idle) :
      SStep st { st with lead := Function.update st.lead k (.looked st.leader) }
  /-- Holding round `m`'s binary, it answers with that round's number. -/
  | hold (st : Share) (k m : Nat) (h : st.lead k = .looked (some m)) :
      SStep st { st with answer := Function.update st.answer k (some (.held m)),
                         lead := Function.update st.lead k .answered }
  /-- Holding none, it compiles, answers with the binary and holds it. -/
  | compile (st : Share) (k : Nat) (h : st.lead k = .looked none) :
      SStep st { st with answer := Function.update st.answer k (some .binary),
                         lead := Function.update st.lead k .answered, leader := some k }
  /-- Holding none, it fails to compile, and answers with its failure. -/
  | fail (st : Share) (k : Nat) (h : st.lead k = .looked none) :
      SStep st { st with answer := Function.update st.answer k (some .failed),
                         lead := Function.update st.lead k .answered }
  /-- The follower's thread begins round `k`, looking at the binary the follower holds. -/
  | start (st : Share) (k : Nat) (h : st.follow k = .idle) :
      SStep st { st with follow := Function.update st.follow k (.waiting st.follower) }
  /-- Answered with the binary, it loads and holds it. -/
  | load (st : Share) (k : Nat) (s : Option Nat) (h : st.follow k = .waiting s) (ha : st.answer k = some .binary) :
      SStep st { st with follow := Function.update st.follow k .done, follower := some k }
  /-- Answered with the leader's failure, it raises it. -/
  | abort (st : Share) (k : Nat) (s : Option Nat) (h : st.follow k = .waiting s) (ha : st.answer k = some .failed) :
      SStep st { st with follow := Function.update st.follow k .raised }
  /-- Answered with the number of the round whose binary it holds, it keeps that. -/
  | keep (st : Share) (k m : Nat) (h : st.follow k = .waiting (some m)) (ha : st.answer k = some (.held m)) :
      SStep st { st with follow := Function.update st.follow k .done, follower := some m }
  /-- Answered with another round's number, it fetches that round's answer. -/
  | chase (st : Share) (k m : Nat) (s : Option Nat) (h : st.follow k = .waiting s) (hs : s ≠ some m)
      (ha : st.answer k = some (.held m)) :
      SStep st { st with follow := Function.update st.follow k (.fetching m) }
  /-- That round answered with its binary, it loads and holds it. -/
  | fetch (st : Share) (k m : Nat) (h : st.follow k = .fetching m) (ha : st.answer m = some .binary) :
      SStep st { st with follow := Function.update st.follow k .done, follower := some m }

/-- One step were a round's answer deleted once its follower is done. -/
inductive UShareStep : Share → Share → Prop
  | step {st st'} : SStep st st' → UShareStep st st'
  | forget (st : Share) (k : Nat) (h : st.follow k = .done) :
      UShareStep st { st with answer := Function.update st.answer k none }

/-- The states a shared program's rounds reach. -/
inductive SReach : Share → Prop
  | init : SReach Share.init
  | step {st st'} : SReach st → SStep st st' → SReach st'

/-- The states they reach where a round's answer is deleted once its follower is done. -/
inductive UShareReach : Share → Prop
  | init : UShareReach Share.init
  | step {st st'} : UShareReach st → UShareStep st st' → UShareReach st'

/-- What answering keeps: a round not answered has no answer; and the round the leader holds, the one each of its
threads saw it hold, the one an answer names and the one a follower fetches were each answered with their binary. -/
def SInv (st : Share) : Prop :=
  (∀ k, st.lead k ≠ .answered → st.answer k = none) ∧
  (∀ m, st.leader = some m → st.answer m = some .binary) ∧
  (∀ k m, st.lead k = .looked (some m) → st.answer m = some .binary) ∧
  (∀ k m, st.answer k = some (.held m) → st.answer m = some .binary) ∧
  (∀ k m, st.follow k = .fetching m → st.answer m = some .binary)

/-- Answering a round that has no answer leaves every binary answer as it was. -/
theorem binary_stays {answer : Nat → Option Answer} {k m : Nat} {a : Option Answer} (hk : answer k = none)
    (hm : answer m = some .binary) : Function.update answer k a m = some .binary := by
  by_cases e : m = k
  · subst e; simp [hk] at hm
  · simpa [Function.update_apply, e] using hm

theorem sinv_reach {st : Share} (h : SReach st) : SInv st := by
  induction h with
  | init => exact ⟨fun _ _ => rfl, fun _ hm => by simp [Share.init] at hm,
      fun _ _ hk => by simp [Share.init] at hk, fun _ _ hk => by simp [Share.init] at hk,
      fun _ _ hk => by simp [Share.init] at hk⟩
  | step _ hs ih =>
    obtain ⟨hnone, hleader, hlook, hheld, hfetch⟩ := ih
    cases hs with
    | look k h =>
      refine ⟨fun k' hk' => ?_, hleader, fun k' m hk' => ?_, hheld, hfetch⟩
      · by_cases e : k' = k
        · rw [e]; exact hnone k (by rw [h]; decide)
        · exact hnone k' (by simpa [Function.update_apply, e] using hk')
      · by_cases e : k' = k
        · subst e
          simp only [Function.update_self, Lead.looked.injEq] at hk'
          exact hleader m hk'
        · exact hlook k' m (by simpa [Function.update_apply, e] using hk')
    | hold k m0 h =>
      have hk := hnone k (by simp [h])
      refine ⟨fun k' hk' => ?_, fun m hm => binary_stays hk (hleader m hm),
        fun k' m hk' => ?_, fun k' m hk' => ?_, fun k' m hk' => binary_stays hk (hfetch k' m hk')⟩
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        simpa [Function.update_apply, e] using hnone k' (by simpa [Function.update_apply, e] using hk')
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        exact binary_stays hk (hlook k' m (by simpa [Function.update_apply, e] using hk'))
      · by_cases e : k' = k
        · subst e
          simp only [Function.update_self, Option.some.injEq, Answer.held.injEq] at hk'
          subst hk'
          exact binary_stays hk (hlook _ _ h)
        · exact binary_stays hk (hheld k' m (by simpa [Function.update_apply, e] using hk'))
    | compile k h =>
      have hk := hnone k (by rw [h]; decide)
      refine ⟨fun k' hk' => ?_, fun m hm => ?_, fun k' m hk' => ?_, fun k' m hk' => ?_,
        fun k' m hk' => binary_stays hk (hfetch k' m hk')⟩
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        simpa [Function.update_apply, e] using hnone k' (by simpa [Function.update_apply, e] using hk')
      · simp only [Option.some.injEq] at hm
        subst hm
        simp
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        exact binary_stays hk (hlook k' m (by simpa [Function.update_apply, e] using hk'))
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        exact binary_stays hk (hheld k' m (by simpa [Function.update_apply, e] using hk'))
    | fail k h =>
      have hk := hnone k (by rw [h]; decide)
      refine ⟨fun k' hk' => ?_, fun m hm => binary_stays hk (hleader m hm), fun k' m hk' => ?_,
        fun k' m hk' => ?_, fun k' m hk' => binary_stays hk (hfetch k' m hk')⟩
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        simpa [Function.update_apply, e] using hnone k' (by simpa [Function.update_apply, e] using hk')
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        exact binary_stays hk (hlook k' m (by simpa [Function.update_apply, e] using hk'))
      · have e : k' ≠ k := by rintro rfl; simp at hk'
        exact binary_stays hk (hheld k' m (by simpa [Function.update_apply, e] using hk'))
    | start k h =>
      refine ⟨hnone, hleader, hlook, hheld, fun k' m hk' => ?_⟩
      have e : k' ≠ k := by rintro rfl; simp at hk'
      exact hfetch k' m (by simpa [Function.update_apply, e] using hk')
    | load k s h ha =>
      refine ⟨hnone, hleader, hlook, hheld, fun k' m hk' => ?_⟩
      have e : k' ≠ k := by rintro rfl; simp at hk'
      exact hfetch k' m (by simpa [Function.update_apply, e] using hk')
    | abort k s h ha =>
      refine ⟨hnone, hleader, hlook, hheld, fun k' m hk' => ?_⟩
      have e : k' ≠ k := by rintro rfl; simp at hk'
      exact hfetch k' m (by simpa [Function.update_apply, e] using hk')
    | keep k m0 h ha =>
      refine ⟨hnone, hleader, hlook, hheld, fun k' m hk' => ?_⟩
      have e : k' ≠ k := by rintro rfl; simp at hk'
      exact hfetch k' m (by simpa [Function.update_apply, e] using hk')
    | chase k m0 s h hs ha =>
      refine ⟨hnone, hleader, hlook, hheld, fun k' m hk' => ?_⟩
      by_cases e : k' = k
      · subst e
        simp only [Function.update_self, Follow.fetching.injEq] at hk'
        subst hk'
        exact hheld _ _ ha
      · exact hfetch k' m (by simpa [Function.update_apply, e] using hk')
    | fetch k m0 h ha =>
      refine ⟨hnone, hleader, hlook, hheld, fun k' m hk' => ?_⟩
      have e : k' ≠ k := by rintro rfl; simp at hk'
      exact hfetch k' m (by simpa [Function.update_apply, e] using hk')

/-- **A follower fetching an earlier round finds its binary**: the round an answer names was answered with the binary
the leader compiled in it, and that answer stays, so the follower loads it, never another round's number or
nothing. -/
theorem chases_a_binary {st : Share} (h : SReach st) {k m : Nat} (hk : st.follow k = .fetching m) :
    st.answer m = some .binary :=
  (sinv_reach h).2.2.2.2 k m hk

/-- **No follower waits on an answered round**: a follower's thread waiting for a round's answer, or fetching an
earlier round's, has a step enabled once the round is answered. -/
theorem follower_moves {st : Share} (h : SReach st) {k : Nat} (ha : st.answer k ≠ none)
    (hw : (∃ s, st.follow k = .waiting s) ∨ ∃ m, st.follow k = .fetching m) : ∃ st', SStep st st' := by
  rcases hw with ⟨s, hs⟩ | ⟨m, hm⟩
  · obtain ⟨a, hka⟩ := Option.ne_none_iff_exists'.mp ha
    cases a with
    | binary => exact ⟨_, SStep.load st k s hs hka⟩
    | failed => exact ⟨_, SStep.abort st k s hs hka⟩
    | held m =>
      by_cases e : s = some m
      · subst e
        exact ⟨_, SStep.keep st k m hs hka⟩
      · exact ⟨_, SStep.chase st k m s hs e hka⟩
  · exact ⟨_, SStep.fetch st k m hm (chases_a_binary h hm)⟩

/-- What keeps a follower's round 3 fetching round 1 for good where answers are deleted: round 1 answered and its
answer gone. -/
def Stuck (st : Share) : Prop := st.follow 3 = .fetching 1 ∧ st.answer 1 = none ∧ st.lead 1 = .answered

/-- Every step keeps it so: only round 1's own answering writes its answer, and that is done. -/
theorem stuck_stays {st st' : Share} (hs : UShareStep st st') (h : Stuck st) : Stuck st' := by
  obtain ⟨hf, ha, hl⟩ := h
  cases hs with
  | step hs =>
    cases hs with
    | look k hk =>
      have e : (1 : Nat) ≠ k := by rintro rfl; simp [hl] at hk
      exact ⟨hf, ha, by simpa [Function.update_apply, e] using hl⟩
    | hold k m hk =>
      have e : (1 : Nat) ≠ k := by rintro rfl; simp [hl] at hk
      exact ⟨hf, by simpa [Function.update_apply, e] using ha, by simpa [Function.update_apply, e] using hl⟩
    | compile k hk =>
      have e : (1 : Nat) ≠ k := by rintro rfl; simp [hl] at hk
      exact ⟨hf, by simpa [Function.update_apply, e] using ha, by simpa [Function.update_apply, e] using hl⟩
    | fail k hk =>
      have e : (1 : Nat) ≠ k := by rintro rfl; simp [hl] at hk
      exact ⟨hf, by simpa [Function.update_apply, e] using ha, by simpa [Function.update_apply, e] using hl⟩
    | start k hk =>
      have e : (3 : Nat) ≠ k := by rintro rfl; simp [hf] at hk
      exact ⟨by simpa [Function.update_apply, e] using hf, ha, hl⟩
    | load k s hk _ =>
      have e : (3 : Nat) ≠ k := by rintro rfl; simp [hf] at hk
      exact ⟨by simpa [Function.update_apply, e] using hf, ha, hl⟩
    | abort k s hk _ =>
      have e : (3 : Nat) ≠ k := by rintro rfl; simp [hf] at hk
      exact ⟨by simpa [Function.update_apply, e] using hf, ha, hl⟩
    | keep k m hk _ =>
      have e : (3 : Nat) ≠ k := by rintro rfl; simp [hf] at hk
      exact ⟨by simpa [Function.update_apply, e] using hf, ha, hl⟩
    | chase k m s hk _ _ =>
      have e : (3 : Nat) ≠ k := by rintro rfl; simp [hf] at hk
      exact ⟨by simpa [Function.update_apply, e] using hf, ha, hl⟩
    | fetch k m hk hb =>
      have e : (3 : Nat) ≠ k := by
        rintro rfl
        simp only [hf, Follow.fetching.injEq] at hk
        subst hk
        simp [ha] at hb
      exact ⟨by simpa [Function.update_apply, e] using hf, ha, hl⟩
  | forget k hk =>
    refine ⟨hf, ?_, hl⟩
    by_cases e : (1 : Nat) = k
    · subst e; simp
    · simpa [Function.update_apply, e] using ha

/-- And so after any steps. -/
theorem stuck_forever {st st' : Share} (h : Stuck st) (hr : Relation.ReflTransGen UShareStep st st') : Stuck st' := by
  induction hr with
  | refl => exact h
  | tail _ hs ih => exact stuck_stays hs ih

/-- **A round's answer deleted once its follower is done hangs a later round**: the leader compiling rounds 1 and 2
on two threads, holding round 1's binary as the later to finish, and the follower round 2's, the leader answers round
3 with round 1's number, and the follower, holding round 2's binary, waits for round 1's answer for good. -/
theorem forgotten_hangs :
    ∃ st, UShareReach st ∧ ∀ st', Relation.ReflTransGen UShareStep st st' → st'.follow 3 = .fetching 1 := by
  have r1 := UShareReach.step UShareReach.init (.step (SStep.look _ 1 (by decide)))
  have r2 := UShareReach.step r1 (.step (SStep.look _ 2 (by decide)))
  have r3 := UShareReach.step r2 (.step (SStep.compile _ 2 (by decide)))
  have r4 := UShareReach.step r3 (.step (SStep.compile _ 1 (by decide)))
  have r5 := UShareReach.step r4 (.step (SStep.start _ 1 (by decide)))
  have r6 := UShareReach.step r5 (.step (SStep.load _ 1 none (by decide) (by decide)))
  have r7 := UShareReach.step r6 (.step (SStep.start _ 2 (by decide)))
  have r8 := UShareReach.step r7 (.step (SStep.load _ 2 (some 1) (by decide) (by decide)))
  have r9 := UShareReach.step r8 (UShareStep.forget _ 1 (by decide))
  have r10 := UShareReach.step r9 (UShareStep.forget _ 2 (by decide))
  have r11 := UShareReach.step r10 (.step (SStep.look _ 3 (by decide)))
  have r12 := UShareReach.step r11 (.step (SStep.hold _ 3 1 (by decide)))
  have r13 := UShareReach.step r12 (.step (SStep.start _ 3 (by decide)))
  have r14 := UShareReach.step r13 (.step (SStep.chase _ 3 1 (some 2) (by decide) (by decide) (by decide)))
  exact ⟨_, r14, fun st' hr => (stuck_forever ⟨by decide, by decide, by decide⟩ hr).1⟩

end ForkFormal.CacheVote
