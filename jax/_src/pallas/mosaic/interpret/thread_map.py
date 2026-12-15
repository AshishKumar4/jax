# Copyright 2025 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from concurrent import futures
import functools

import jax
from jax._src import cache_key
from jax._src import callback
from jax._src import config
from jax._src import core
from jax._src import util
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np


TOP_LEVEL_TOKEN_VALUE = 42
NESTED_TOKEN_VALUE = 1337


def _device() -> jax.Device:
  """The device a thread map's threads run their programs on: the CPU
  backend's first, whatever backend calls the map.

  A thread map runs inside a host callback of the computation that calls it,
  and runs its threads' programs from threads of its own, on the caller's CPU
  client. None of them waits for a unit of that client's in-flight semaphore
  held by computations queued behind the one running the callback: XLA:CPU runs
  a program with host callbacks synchronously, taking no unit, and a program
  without completes on its own (openxla/xla 9935144dd3, "Complete synchronous
  executions before returning"). So threads of any number, and thread maps
  nested in a thread's callbacks or running at once from several callers, all
  run there, and a body compiles once for all of them (`_compiled`)."""
  return jax.local_devices(backend="cpu")[0]


# top-level function so that caching works properly
def _run(jaxpr, consts, *args):
  jax_core.eval_jaxpr(jaxpr, consts, *args)


class _Unkeyed:
  """A value a cached call reads that its key leaves out: every one equal."""
  __slots__ = ["value"]

  def __init__(self, value):
    self.value = value

  def __eq__(self, other):
    return isinstance(other, _Unkeyed)

  def __hash__(self):
    return 0


@util.cache(max_size=256, trace_context_in_key=False)
def _executable(identity: bytes, types: tuple, callbacks: tuple,
                lowered: _Unkeyed):
  """The executable of a thread map body of the compiler's structural
  `identity` (its module's location-free digest) for arguments of `types`,
  calling the host `callbacks` its module refers to by position (the
  interpreter's, each closing over its kernel's state, which its text does
  not name), compiled once a key: maps running at once (a sharded caller's,
  those nested in one map's threads) wait for one compile (the cache's single
  flight). A kernel's forward, tangent and transpose traces each make a new
  jaxpr of one structure, compiled once (a recurrence test's 76 bodies were 44
  texts)."""
  del identity, types, callbacks
  return lowered.value.compile()


@util.weakref_lru_cache
def _body(jaxpr: core.Jaxpr, tree, types: tuple):
  """`jaxpr`'s executable for arguments of `types`, lowered once a jaxpr object
  (a kernel's thread map runs its body once a block)."""
  # Every argument kept, so a role body's compiled signature is its jaxpr's:
  # with its unused arguments pruned, a Blackwell causal forward's role thread
  # under Mosaic GPU's interpreter met XLA's verifier with a parameter tuple a
  # leaf short of its shardings (9 leaves against 10, hlo_sharding.cc:819).
  # Which pass drops the leaf is not established; keeping the arguments
  # avoids it, at the cost of passing buffers the body does not read.
  consts, args = jax.tree.unflatten(tree, [
      jax.ShapeDtypeStruct(
          shape, dtype,
          sharding=jax.sharding.make_single_device_sharding(device))
      for shape, dtype, device in types])
  lowered = jax.jit(_run, static_argnums=(0,), keep_unused=True).trace(
      jaxpr, consts, *args).lower()
  identity = cache_key.ComputationDigests(
      lowered.compiler_ir("stablehlo"), True).shared
  callbacks = tuple(lowered._lowering.compile_args.get("host_callbacks", ()))
  return _executable(identity, types, callbacks, _Unkeyed(lowered))


def _compiled(jaxpr, consts, args):
  """`jaxpr`'s executable for `consts` and `args`."""
  leaves, tree = jax.tree.flatten((consts, list(args)))
  return _body(jaxpr, tree, tuple(
      (np.shape(leaf), np.dtype(leaf.dtype), next(iter(leaf.devices())))
      for leaf in leaves))


def _thread_map_callback(jaxpr, token, device_id, num_threads, consts, invals,
                         *, on_exception):
  # Its inputs are the host's NumPy arrays as XLA hands them over
  # (`io_callback_numpy_inputs`), placed on the device once below: no copy to
  # the CPU device and back before that.
  device_id = int(device_id) if device_id is not None else None
  num_threads = int(num_threads)
  threads = []
  device = _device()
  with futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
    # The constants and inputs go to the device once, and every thread reads
    # those arrays rather than transferring them again (about 15% of an
    # interpreted kernel's time in one measured test).
    thread_consts, thread_invals = jax.device_put((consts, invals), device)
    # Compiled before any thread runs: each thread compiling its own raced the
    # others to an empty cache, every one missing.
    try:
      executable = _compiled(jaxpr, thread_consts, jax.tree.leaves(
          (jax.device_put(np.int32(0), device), *thread_invals)))
    except Exception as e:
      on_exception(e, device_id=device_id, token=token)
      raise
    for i in range(num_threads):
      # `jaxpr` is the traced representation of a function whose first argument
      # is the thread ID. Hence,
      #   - prepend the thread ID onto the `invals`; and
      #   - flatten the arguments that are to be passed through to the
      #     evaluation of `jaxpr`.
      # The thread ID is placed there too: a body with no other operand runs
      # where its arguments are committed, which would otherwise be nowhere.
      args = (jax.device_put(np.int32(i), device), *thread_invals)
      flat_args, _ = jax.tree.flatten(args)
      threads.append(executor.submit(executable, thread_consts, *flat_args))
    exceptions = []
    for i in range(num_threads):
      try:
        threads[i].result()
      except Exception as e:
        exceptions.append(e)
  if exceptions:
    on_exception(exceptions[0], device_id=device_id, token=token)
    # TODO(jburnim): Improve exception propagation here.  That is:
    #  - exceptions[0] might be an uninformative exception that just reports
    #    that the computation failed on a different device/core.
    #  - The cause of the exception (which may includes the actual line number
    #    in the user's kernel) is stripped by the XLA runtime.  (Maybe we could
    #    stash the exception in a global in Python somewhere.)
    raise exceptions[0]
  return token


def _call_threadmap_callback(token, device_id, jaxpr, num_threads, consts,
                             invals, use_ordered_callback, on_exception):
  # NOTE: At runtime, _thread_map_callback will lower and compile the
  # given jaxpr.  (JAX's caches should ensure the jaxpr is only lowered and
  # compiled once.)
  #
  # TODO(jburnim): Would it be worth trying to lower/compile the jaxpr at
  # lowering/compilation time?  E.g., by using a custom primitive here, could
  # we lower/compile jaxpr at lowering time, and then pass the compiled
  # function to the callback?
  return callback.io_callback_numpy_inputs(
      functools.partial(_thread_map_callback, jaxpr, on_exception=on_exception),
      jax.ShapeDtypeStruct((), jnp.int32),
      token,
      device_id,
      num_threads,
      consts,
      invals,
      ordered=use_ordered_callback,
  )


def _plain_binders(jaxpr: core.Jaxpr) -> core.Jaxpr:
  """`jaxpr` with its constants and arguments typed as the plain arrays a
  thread map's callback hands it, varying over no manual axes."""
  plain = {
      var: core.Var(core.ShapedArray(var.aval.shape, var.aval.dtype,
                                     weak_type=var.aval.weak_type))
      for var in (*jaxpr.constvars, *jaxpr.invars)
      if isinstance(var.aval, core.ShapedArray)}

  def bound(atom):
    return plain.get(atom, atom) if isinstance(atom, core.Var) else atom

  return jaxpr.replace(
      constvars=[bound(var) for var in jaxpr.constvars],
      invars=[bound(var) for var in jaxpr.invars],
      eqns=[eqn.replace(invars=[bound(atom) for atom in eqn.invars])
            for eqn in jaxpr.eqns],
      outvars=[bound(atom) for atom in jaxpr.outvars])


def thread_map(
    f,
    num_threads,
    token,
    *args,
    use_ordered_callback=False,
    device_id=None,
    on_exception=lambda *args, **kwargs: None):
  """Executes `f(thread_id, token, *args)` for `num_threads` threads."""

  if num_threads == 1:
    # We're running `f` in the same JAX computation as the caller, so we thread
    # the token through.
    return f(jnp.int32(0), token, *args)

  def _f(core_or_thread_index, *args):
    # We are running `f` in sparate JAX computations on different threads from
    # the caller, so there cannot be any jaxpr-level dependencies/ordering
    # between IO callbacks in `f` and in the caller.  We pass a distinct value
    # (instead of the caller's `token`) to make this more clear.
    return f(core_or_thread_index, jnp.int32(NESTED_TOKEN_VALUE), *args)

  # Traced with no variance checked, its binders typed as plain arrays: the
  # threads run `f` on host arrays apart from the caller, outside any shard_map
  # the caller is in, over whose axes the caller's values vary.
  with config._check_vma(False):
    jaxpr = jax.make_jaxpr(_f)(jnp.int32(0), *args)
  jaxpr = jaxpr.replace(jaxpr=_plain_binders(jaxpr.jaxpr))

  # Its constants go as operands, the jaxpr the callback holds bare: inside an
  # outer trace (a warp-specialized kernel's block body) they are that trace's
  # tracers, which a key holding the jaxpr would hold by identity, kept alive
  # and never matching another trace's.
  return _call_threadmap_callback(
      token, device_id, jaxpr.with_consts(()), num_threads, jaxpr.consts, args,
      use_ordered_callback, on_exception)
