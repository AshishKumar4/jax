import ForkFormal.CacheEntry
import ForkFormal.CacheVote
import ForkFormal.CliqueCommit
import ForkFormal.GraphPreparation
import ForkFormal.HostCallbacks
import ForkFormal.OptionsLock
import ForkFormal.Ra2aBarrier
import ForkFormal.RunConcurrently
import ForkFormal.SharedCounter

/-!
# The patch stack's concurrent protocols, modelled and checked

Each module models one protocol a patch of the stack (of `jax/_src/` or `third_party/xla/`) adds or relies on, as a
transition system, and proves what the patch needs of it: that it synchronizes, that no run deadlocks, or the run that
does where the patch's condition fails.
-/
