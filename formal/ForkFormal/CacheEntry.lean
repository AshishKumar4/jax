import Mathlib.Tactic

/-!
# A persistent cache entry is published whole, and a put never replaces another's

Processes on one host, or on hosts sharing a directory, write the persistent compilation cache's entries concurrently.
The stack's `jax/_src/lru_cache.py` (`LRUCache._write`) has a writer in a local directory write the value to a file of
its own (a short random name, opened exclusively), then publish it at the entry's name in one step: a `put` links it
there, which fails where an entry already is, leaving the winner; a `replace` renames it there. A reader opens the
entry's name.

Modelled here: one entry and writers that each write one value. A writer's own file is written in parts, and no reader
opens it. Proved:
- `reads_whole`: a reader finds no entry or a whole value one writer wrote, never a part;
- `first_put_stays`: where writers only put, the first value published stays the entry;
- `written_in_place_reads_part`: were the writer to write the entry's file itself, a reader would find a part.
-/

namespace ForkFormal.CacheEntry

/-- What a file holds: the whole of writer `w`'s value, or a part of it. -/
inductive Content
  | whole (w : Nat)
  | part (w : Nat)
  deriving DecidableEq

/-- Where a writer is: not begun, writing its own file, its file whole, or done (published, or refused for an entry
already there). -/
inductive Phase
  | idle | writing | written | done
  deriving DecidableEq

/-- The entry's file, and each writer's phase. -/
structure State where
  entry : Option Content
  phase : Nat → Phase

/-- No entry, no writer begun. -/
def State.init : State := ⟨none, fun _ => .idle⟩

/-- One step of writer `w`, whose publishing replaces the entry where `replaces w`. -/
inductive Step (replaces : Nat → Bool) : State → State → Prop
  /-- It creates its own file and writes a part of its value there. -/
  | open_ (st : State) (w : Nat) (h : st.phase w = .idle) :
      Step replaces st { st with phase := Function.update st.phase w .writing }
  /-- It writes the rest. -/
  | write (st : State) (w : Nat) (h : st.phase w = .writing) :
      Step replaces st { st with phase := Function.update st.phase w .written }
  /-- It publishes its whole file at the entry's name: renamed over it where it replaces, else linked where no entry
  is. -/
  | publish (st : State) (w : Nat) (h : st.phase w = .written) (hr : replaces w = true ∨ st.entry = none) :
      Step replaces st { entry := some (.whole w), phase := Function.update st.phase w .done }
  /-- Its link finds an entry there, and it leaves it. -/
  | refused (st : State) (w : Nat) (h : st.phase w = .written) (hr : replaces w = false) (he : st.entry ≠ none) :
      Step replaces st { st with phase := Function.update st.phase w .done }

/-- One step were a writer to write the entry's file itself, a part of its value first. -/
inductive UStep : State → State → Prop
  | open_ (st : State) (w : Nat) (h : st.phase w = .idle) :
      UStep st { entry := some (.part w), phase := Function.update st.phase w .writing }
  | write (st : State) (w : Nat) (h : st.phase w = .writing) :
      UStep st { entry := some (.whole w), phase := Function.update st.phase w .done }

/-- The states writers reach. -/
inductive Reach (replaces : Nat → Bool) : State → Prop
  | init : Reach replaces State.init
  | step {st st'} : Reach replaces st → Step replaces st st' → Reach replaces st'

/-- The states writers of the entry's own file reach. -/
inductive UReach : State → Prop
  | init : UReach State.init
  | step {st st'} : UReach st → UStep st st' → UReach st'

/-- **A reader finds a whole value or none**: the entry's file only ever holds the whole value a writer wrote, one that
has published it. -/
theorem reads_whole {replaces : Nat → Bool} {st : State} (h : Reach replaces st) :
    ∀ c, st.entry = some c → ∃ w, c = .whole w ∧ st.phase w = .done := by
  induction h with
  | init => intro c hc; simp [State.init] at hc
  | step _ hs ih =>
    intro c hc
    cases hs with
    | open_ w hw =>
      obtain ⟨w', hc', hd⟩ := ih c hc
      refine ⟨w', hc', ?_⟩
      have e : w' ≠ w := by rintro rfl; simp [hd] at hw
      simpa [Function.update_apply, e] using hd
    | write w hw =>
      obtain ⟨w', hc', hd⟩ := ih c hc
      refine ⟨w', hc', ?_⟩
      have e : w' ≠ w := by rintro rfl; simp [hd] at hw
      simpa [Function.update_apply, e] using hd
    | publish w hw hr =>
      simp only [Option.some.injEq] at hc
      exact ⟨w, hc.symm, by simp⟩
    | refused w hw hr he =>
      obtain ⟨w', hc', hd⟩ := ih c hc
      refine ⟨w', hc', ?_⟩
      by_cases e : w' = w
      · subst e; simp
      · simpa [Function.update_apply, e] using hd

/-- Writers that only put. -/
def onlyPut : Nat → Bool := fun _ => false

/-- **The first put stays**: where writers only put, once an entry is published every later step leaves it. -/
theorem first_put_stays {st st' : State} (hs : Step onlyPut st st') {c : Content} (hc : st.entry = some c) :
    st'.entry = some c := by
  cases hs with
  | open_ w hw => exact hc
  | write w hw => exact hc
  | publish w hw hr =>
    rcases hr with hr | hr
    · exact absurd hr (by simp [onlyPut])
    · simp [hc] at hr
  | refused w hw hr he => exact hc

/-- Writer 0 has begun writing the entry's own file. -/
def halfWritten : State := ⟨some (.part 0), Function.update State.init.phase 0 .writing⟩

/-- **Writing the entry's file in place shows a reader a part**: a writer that writes the entry's own file leaves a part
of its value there for a reader to find. -/
theorem written_in_place_reads_part : UReach halfWritten ∧ halfWritten.entry = some (.part 0) :=
  ⟨UReach.step UReach.init (UStep.open_ _ 0 (by decide)), rfl⟩

end ForkFormal.CacheEntry
