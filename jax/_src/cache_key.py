# Copyright 2023 The JAX Authors.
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

import base64
import copy
import functools
import hashlib
import io
import json
import logging
import os
import platform
import sys
from collections.abc import Callable
from typing import Any, cast as type_cast

from jax import version as jax_version_module
from jax._src import config
from jax._src import custom_call_targets
from jax._src import xla_bridge
from jax._src.interpreters import mlir
from jax._src.lib import version_str as jaxlib_version_str
from jax._src.lib import _jax
from jax._src.lib import xla_client
from jax._src.lib.mlir import ir
from jax._src.lib.mlir import passmanager as pm
import numpy as np


logger = logging.getLogger(__name__)

_extra_flag_prefixes: list[str] = []

def add_flag_prefixes(flag_prefixes: list[str]) -> None:
  """Add flag prefixes to include in the cache key. Call prior to get().
  """
  global _extra_flag_prefixes
  _extra_flag_prefixes += flag_prefixes


def clear_flag_prefixes() -> None:
  """Clear flag prefixes added by add_flag_prefixes().
  """
  global _extra_flag_prefixes
  _extra_flag_prefixes = []


def get_flag_prefixes() -> list[str]:
  """Return flag prefixes added by add_flag_prefixes().
  """
  return _extra_flag_prefixes


def custom_hook() -> str:
  """Custom hook for any addition to the cache key.

  The custom hook will be called every time get() is called and can be
  defined to return a string that will be hashed into the cache key.
  """
  return ""


def get(
    module: ir.Module,
    devices: xla_client.DeviceList,
    compile_options: xla_client.CompileOptions,
    backend: xla_client.Client,
    compression_algorithm: str = "zstandard",
    ignore_custom_partitioning: bool = False,
    digests: "ComputationDigests | None" = None,
) -> str:
  """Creates a hashed string to use as a key to the compilation cache.

  Creates a cache key that is a hex-encoded string of a unique hash based on
  the arguments. The hex-encoded string is 256 characters long.

  Args:
    module: the input program
    devices: a DeviceList of accelerator devices that the program will run on
    compile_options: options passed to the XLA compiler
    backend: description of the platform (e.g., TPU version)
    compression_algorithm: a string representing the compression algorithm used
      for the executable before persisting in the cache
    ignore_custom_partitioning: whether to remove custom_partitioning callback
      pointers from the computation.
    digests: the module's digests (`ComputationDigests`), where its caller
      holds them already.

  Typical return value example:
   'jit__psum-14ac577cdb2ef6d986078b4054cc9893a9a14a16dbb0d8f37b89167c1f1aacdf'
  """
  entries = [
      (
          "computation",
          lambda hash_obj: hash_obj.update(
              (digests or ComputationDigests(
                  module, ignore_custom_partitioning)).keyed
          ),
      ),
      (
          "jax_lib version",
          lambda hash_obj: hash_obj.update(
              jaxlib_version_str.encode("utf-8")
          ),
      ),
      ("jax version", lambda hash_obj: _hash_string(hash_obj, jax_version())),
      (
          "backend version",
          lambda hash_obj: _hash_platform(hash_obj, backend)
      ),
      (
          "XLA flags",
          lambda hash_obj: _hash_xla_flags(hash_obj, get_flag_prefixes()),
      ),
      (
          "compile_options",
          lambda hash_obj: _hash_serialized_compile_options(
              hash_obj,
              compile_options,
              # In case of GPU and CPU multi-process tasks we need to strip
              # device assignment to use cache key as invariant between
              # processes.
              strip_device_assignment=(backend.platform in ("gpu", "cpu")),
          ),
      ),
      (
          "accelerator_config",
          lambda hash_obj: _hash_accelerator_config(hash_obj, devices),
      ),
      (
          "compression",
          lambda hash_obj: _hash_string(hash_obj, compression_algorithm),
      ),
      ("custom_hook", lambda hash_obj: _hash_string(hash_obj, custom_hook())),
  ]

  hash_obj = hashlib.sha256()
  for name, hashfn in entries:
    hashfn(hash_obj)
    _log_cache_key_hash(hash_obj, name, hashfn)
  sym_name = module.operation.attributes['sym_name']
  module_name = ir.StringAttr(sym_name).value
  return module_name + "-" + hash_obj.digest().hex()


def _log_cache_key_hash(hash_obj, last_serialized: str, hashfn):
  if logger.isEnabledFor(logging.DEBUG):
    # Log the hash of just this entry
    fresh_hash_obj = hashlib.sha256()
    hashfn(fresh_hash_obj)
    logger.debug(
        "get_cache_key hash of serialized %s: %s",
        last_serialized,
        fresh_hash_obj.digest().hex(),
    )
    # Log the cumulative hash
    logger.debug(
        "get_cache_key hash after serializing %s: %s",
        last_serialized,
        hash_obj.digest().hex(),
    )


def _remove_custom_partitioning_callbacks(m: ir.Module):
  """Removes custom_partitioning callback pointers from precompiled IR.

  Python function pointers are not deterministic across executions.
  """
  def _update_bc_attribute(op: ir.Operation) -> ir.WalkResult:
    if "call_target_name" not in op.attributes:
      return ir.WalkResult.ADVANCE
    call_target_name = op.attributes["call_target_name"]
    assert isinstance(call_target_name, ir.StringAttr)
    if (
        op.name == "stablehlo.custom_call"
        and call_target_name.value == "CustomSPMDPartitioning"
    ):
      op.attributes["backend_config"] = ir.StringAttr.get("REMOVED")
    return ir.WalkResult.ADVANCE

  m.operation.walk(_update_bc_attribute)
  return m


def _strip_mosaic_debug_info(m: ir.Module) -> None:
  """Strips debug info from Mosaic kernel config in tpu_custom_call ops."""
  try:
    from jax._src.lib import tpu
  except ImportError:
    return

  def _strip_kernel(op: ir.Operation) -> ir.WalkResult:
    if (
        op.name != "stablehlo.custom_call"
        or "call_target_name" not in op.attributes
        or op.attributes["call_target_name"]
        != ir.StringAttr.get(custom_call_targets.TPU_CUSTOM_CALL)
    ):
      return ir.WalkResult.ADVANCE
    bc = json.loads(ir.StringAttr(op.attributes["backend_config"]).value)
    custom_call_config = bc["custom_call_config"]
    if "debug_locations" in custom_call_config:
      # We can safely remove debug locations since the module here is a clone of
      # the original module.
      del custom_call_config["debug_locations"]
      op.attributes["backend_config"] = ir.StringAttr.get(
          json.dumps(bc, separators=(",", ":"))
      )
      return ir.WalkResult.ADVANCE

    # Fallback for when debug_locations are still embedded in the kernel bytecode
    # (e.g. when jax_mosaic_unzip_debug_locations is disabled). The kernel is
    # read in a context of its own (`_kernel_context`): the module's context
    # may be another thread's too.
    body = custom_call_config["body"]
    stripped = _stripped_kernel(base64.b64decode(body), tpu.register_dialect)
    if stripped is None:
      return ir.WalkResult.ADVANCE
    custom_call_config["body"] = base64.b64encode(stripped).decode()
    with m.context:
      op.attributes["backend_config"] = ir.StringAttr.get(
          json.dumps(bc, separators=(",", ":"))
      )
    return ir.WalkResult.ADVANCE

  m.operation.walk(_strip_kernel)


# The kernels `_stripped_kernel` read, by their bytes' digest, dialect and
# bytecode version: a kernel is in every program that calls it, and each
# program's key reads it. Emptied past `_MAX_STRIPPED_KERNELS`.
_stripped_kernels: dict[
    tuple[bytes, Callable[[ir.Context], object] | None, int | None],
    bytes | None] = {}
_MAX_STRIPPED_KERNELS = 1024


def _stripped_kernel(serialized: bytes,
                     dialect: Callable[[ir.Context], object] | None = None,
                     version: int | None = None) -> bytes | None:
  """A serialized kernel module without its debug info, at bytecode `version`
  (the writer's default where None); None where it does not parse, or its
  `dialect` cannot be registered (a callable returning False). Each kernel is
  read once a process (`_stripped_kernels`).
  """
  key = (hashlib.sha256(serialized).digest(), dialect, version)
  if key in _stripped_kernels:
    return _stripped_kernels[key]
  if len(_stripped_kernels) >= _MAX_STRIPPED_KERNELS:
    _stripped_kernels.clear()
  stripped = _read_stripped_kernel(serialized, dialect, version)
  _stripped_kernels[key] = stripped
  return stripped


def _read_stripped_kernel(
    serialized: bytes, dialect: Callable[[ir.Context], object] | None,
    version: int | None) -> bytes | None:
  """`_stripped_kernel`'s reading of a kernel it has not read before.

  The kernel is read in a context of its own, unregistered dialects allowed
  there and its `dialect` registered there, never in the program's: a program's
  context is shared with other lowerings on its thread and may be another
  thread's too (`mlir.make_ir_context`), and a setting toggled on it while
  another thread parses there lets that thread's parse fail ("created with
  unregistered dialect") or its key change.
  """
  ctx = ir.Context()
  ctx.allow_unregistered_dialects = True
  if dialect is not None and dialect(ctx) is False:
    return None
  with ctx, ir.Location.unknown():
    try:
      kernel = ir.Module.parse(serialized)
    except ir.MLIRError:
      return None
    return mlir.location_free_bytecode(kernel.operation, version)


def _strip_kernel_debug_info(m: ir.Module, target: str, field: str,
                             digest: str | None = None,
                             dialect: Callable[[ir.Context], bool] | None = None
                             ) -> None:
  """Strips debug info from the kernel each custom call to `target` serializes
  in its `mhlo.backend_config`'s `field`, and takes the kernel's digest in
  `digest` again, where it has one, as the kernel's producer takes it.

  The top-level strip-debuginfo pass does not reach into a kernel serialized in
  an attribute, so a kernel's source locations leak into the cache key: the
  same kernel compiled from two checkouts keyed differently. The kernel is
  read in a context of its own with unregistered dialects allowed
  (`_stripped_kernel`), and only its key is written, at
  bytecode version 0, which holds every operation's properties as attributes.
  A kernel written at a later version holds its operations' properties in a
  form only their dialect reads, so `dialect` registers it first, and a kernel
  whose dialect cannot be registered keeps its call as it is.
  """

  def _strip_kernel(op: ir.Operation) -> ir.WalkResult:
    if (op.name != "stablehlo.custom_call"
        or op.attributes["call_target_name"].value != target  # type: ignore
        or "mhlo.backend_config" not in op.attributes):
      return ir.WalkResult.ADVANCE
    config = ir.DictAttr(op.attributes["mhlo.backend_config"])
    if field not in config:
      return ir.WalkResult.ADVANCE
    body = _stripped_kernel(ir.StringAttr(config[field]).value_bytes, dialect,
                            version=0)
    if body is None:
      return ir.WalkResult.ADVANCE
    with m.context:
      entries = {entry.name: entry.attr for entry in config}
      entries[field] = ir.StringAttr.get(body)
      if digest is not None:
        entries[digest] = ir.StringAttr.get(hashlib.sha256(body).digest())
      op.attributes["mhlo.backend_config"] = ir.DictAttr.get(entries)
    return ir.WalkResult.ADVANCE

  m.operation.walk(_strip_kernel)


def _mosaic_gpu_dialect(ctx: ir.Context) -> bool:
  """Registers Mosaic GPU's dialect in `ctx`, where this jaxlib has it.

  A Mosaic GPU kernel is serialized at the default bytecode version, whose
  operations keep their properties in a form only its dialect reads: read
  without it, the kernel did not parse and kept its source locations in the
  key, so one kernel keyed apart from two places in a file, or from two
  processes that interned its locations in another order.
  """
  try:
    from jax._src.lib import mosaic_gpu_dialect  # pytype: disable=import-error
  except ImportError:
    return False
  mosaic_gpu_dialect.register_dialect(ctx)
  return True


def _triton_dialect(ctx: ir.Context) -> bool:
  """Registers Triton's dialect in `ctx`, where this jaxlib has it.

  Pallas Triton writes its kernels at the default bytecode version, whose
  operations keep their properties (a transpose's order, say) in a form only
  Triton's dialect reads: read unregistered, they would leave the key, and
  kernels that differ only in them would key alike.
  """
  try:
    from jax._src.lib.triton import dialect as tt_dialect  # pytype: disable=import-error
  except ImportError:
    return False
  tt_dialect.register_dialect(ctx)
  return True


def _serialize_ir(m: ir.Module, ignore_custom_partitioning: bool) -> bytes:
  output = io.BytesIO()
  if ignore_custom_partitioning:
    m = _remove_custom_partitioning_callbacks(
        type_cast(ir.Module, m.operation.clone(ip=False))
    )
  m.operation.write_bytecode(file=output)
  return output.getvalue()


def _item(items: Any, i: int) -> ir.Attribute | None:
  """The attribute `items[i]` holds (`items` an operation's attributes, an
  array or a dictionary: a named attribute's value, an array's element), which
  the bindings hand over cast to its own class; None for an
  elements attribute whose element type they cast to none (complex): they
  refuse it with a TypeError, and it references no symbol."""
  try:
    item = items[i]
    return item.attr if isinstance(item, ir.NamedAttribute) else item
  except TypeError:
    return None


def _symbol_references(attr: ir.Attribute | None, names: list[str]) -> None:
  """Appends the symbols `attr` references: a flat symbol reference's, alone
  or in arrays and dictionaries."""
  if isinstance(attr, ir.FlatSymbolRefAttr):
    names.append(attr.value)
  elif isinstance(attr, ir.ArrayAttr):
    for i in range(len(attr)):
      _symbol_references(_item(attr, i), names)
  elif isinstance(attr, ir.DictAttr):
    for i in range(len(attr)):
      _symbol_references(_item(attr, i), names)


def _symbol_table(op: ir.Operation) -> bool:
  """Whether `op` is a symbol table: a scope whose operations' flat symbol
  references name its own symbols, not its parent's."""
  if not len(op.regions):
    return False
  try:
    ir.SymbolTable(op)
  except TypeError:  # The binding's refusal of an operation that is none.
    return False
  return True


def _references(op: ir.Operation) -> list[str]:
  """The symbols `op` and the operations in its scope reference, each once, in
  the order of a walk: of a symbol table, `op` or one in it, its attributes
  alone, as its operations' references name its own symbols."""
  names: list[str] = []

  def visit(inner: ir.Operation) -> ir.WalkResult:
    attributes = inner.attributes
    for i in range(len(attributes)):
      _symbol_references(_item(attributes, i), names)
    if _symbol_table(inner):
      return ir.WalkResult.SKIP
    return ir.WalkResult.ADVANCE

  op.walk(visit, ir.WalkOrder.PRE_ORDER)
  return list(dict.fromkeys(names))


def _symbol_name(op: ir.Operation) -> str:
  return ir.StringAttr(op.attributes["sym_name"]).value


def _private_function(op: ir.Operation) -> bool:
  """Whether `op` is a private function with a body: one named by its module
  alone. A declaration's name is what links it."""
  return (op.name == "func.func"
          and "sym_visibility" in op.attributes
          and ir.StringAttr(op.attributes["sym_visibility"]).value == "private"
          and len(op.regions[0].blocks) > 0)


def _canonical_private_functions(m: ir.Module) -> None:
  """Names `m`'s private functions by their place in its call graph and keeps
  one of each alike set, so that a program states its private functions alike
  whatever its lowering did. A nested jit lowers once per jaxpr traced (the
  lowering caches it by the jaxpr object), so a process that traced one again
  states two alike functions where another states one, each process numbering
  them in the order it made them.

  The unreferenced are dropped (`symbol-dce`). Then each private function, in
  the post order of the call graph from the module's other operations (its
  public functions, in order), has its references renamed to its callees' new
  names and is printed without its own name. The first of each printing
  survives and each later one is erased, its references renamed to the
  first's. The survivors are named `private.<n>` in that order, n counting
  them, with no name a
  symbol that stays has (a public function's, a declaration's), whatever names
  the functions had, through temporary names no symbol had; and they are
  defined in that order, after every other operation of `m`. A
  function is referenced by flat symbol references in operations' attributes,
  alone or in arrays and dictionaries: a call's callee, a custom call's
  `called_computations`, a composite's decomposition. Declarations keep their
  names, which link them. A symbol table nested in `m` is a scope of its own:
  its operations' references name its symbols, and are left as they are, while
  its own attributes' name `m`'s."""
  pm.PassManager.parse("builtin.module(symbol-dce)").run(m.operation)
  tops = [op.operation for op in m.body.operations]
  private = {_symbol_name(op): op for op in tops if _private_function(op)}
  if not private:
    return
  callees = {name: [ref for ref in _references(op) if ref in private]
             for name, op in private.items()}
  roots = [(op, [ref for ref in _references(op) if ref in private])
           for op in tops if not _private_function(op)]

  # The post order of the private functions from the roots' references.
  order: list[str] = []
  entered: set[str] = set()
  for _, refs in roots:
    for ref in refs:
      if ref in entered:
        continue
      entered.add(ref)
      stack = [(ref, iter(callees[ref]))]
      while stack:
        name, pending = stack[-1]
        for callee in pending:
          if callee not in entered:
            entered.add(callee)
            stack.append((callee, iter(callees[callee])))
            break
        else:
          stack.pop()
          order.append(name)

  # The names that stay: every symbol of `m` but the private functions named
  # here, alike in every process of a program.
  names = {_symbol_name(op) for op in tops if "sym_name" in op.attributes}
  staying = names - set(order)
  # The functions named here are first named by temporary names no symbol of
  # `m` starts with, so no reference is renamed to a name another still holds.
  temporary = "canonical."
  while any(name.startswith(temporary) for name in names):
    temporary += "_"

  def scope(op: ir.Operation) -> ir.Operation:
    """Where `op`'s references to private functions are renamed from: `op`,
    or `m` where `op` is a symbol table, as renaming from one renames in its
    body, whose references name its own symbols, too; renamed from `m` its own
    attributes are, its body not."""
    return m.operation if _symbol_table(op) else op

  renamed: dict[str, str] = {}

  def rename_references(op: ir.Operation, refs: list[str]) -> None:
    for ref in refs:
      if ref in renamed:
        ir.SymbolTable.replace_all_symbol_uses(ref, renamed[ref], scope(op))

  firsts: dict[bytes, str] = {}
  survivors: list[tuple[str, ir.Operation]] = []
  for name in order:
    op = private[name]
    rename_references(op, callees[name])
    ir.SymbolTable.set_symbol_name(op, "")
    printing = hashlib.sha256(type_cast(bytes, op.get_asm(
        binary=True, use_local_scope=True, assume_verified=True))).digest()
    first = firsts.get(printing)
    if first is None:
      first = firsts[printing] = f"{temporary}{len(firsts)}"
      ir.SymbolTable.set_symbol_name(op, first)
      survivors.append((name, op))
    else:
      op.erase()
    renamed[name] = first
  for op, refs in roots:
    rename_references(op, refs)

  # Each surviving function's final name, private.<n> by its order (a name no
  # symbol that stays has), its references renamed to it from the temporary
  # one, and the functions defined in that order after every other operation.
  final: dict[str, str] = {}
  for n, (_, op) in enumerate(survivors):
    final_name = f"private.{n}"
    while final_name in staying:
      final_name += "_"
    final[_symbol_name(op)] = final_name

  def finalize_references(op: ir.Operation, refs: list[str]) -> None:
    for temporary_name in dict.fromkeys(
        renamed[ref] for ref in refs if ref in renamed):
      ir.SymbolTable.replace_all_symbol_uses(
          temporary_name, final[temporary_name], scope(op))

  for name, op in survivors:
    finalize_references(op, callees[name])
    ir.SymbolTable.set_symbol_name(op, final[_symbol_name(op)])
  for op, refs in roots:
    finalize_references(op, refs)
  for _, op in survivors:
    op.detach_from_parent()
    ir.InsertionPoint(m.body).insert(op)


def _canonical(m_original: ir.Module) -> ir.Module:
  """A copy of `m_original` without its debug info, its embedded kernels' too,
  its private functions named and merged alike in every process
  (`_canonical_private_functions`); the caller holds its context."""
  m = type_cast(ir.Module, m_original.operation.clone(ip=False))
  pm.PassManager.parse("builtin.module(strip-debuginfo)").run(m.operation)
  _strip_mosaic_debug_info(m)
  _strip_kernel_debug_info(m, custom_call_targets.TRITON, "ir",
                           dialect=_triton_dialect)
  _strip_kernel_debug_info(m, custom_call_targets.MOSAIC_GPU, "module",
                           digest="kernel_hash", dialect=_mosaic_gpu_dialect)
  _canonical_private_functions(m)
  return m


class ComputationDigests:
  """A compile request's digests of its `module`'s IR, each made at its first
  read from at most one canonicalization of the module: `keyed`, as its cache
  key hashes it (without debug info unless the key includes metadata, its
  custom-partitioning callback pointers removed as `ignore_custom_partitioning`
  says), and `shared`, as every process of a multi-process program states it
  alike, without debug info or those pointers, which differ by process and
  host."""

  def __init__(self, module: ir.Module, ignore_custom_partitioning: bool):
    self.module = module
    self.ignore_custom_partitioning = ignore_custom_partitioning

  @functools.cached_property
  def _canonical(self) -> ir.Module:
    with self.module.context:
      return _canonical(self.module)

  @functools.cached_property
  def keyed(self) -> bytes:
    with self.module.context:
      if config.compilation_cache_include_metadata_in_key.value:
        ir_bytes = _serialize_ir(self.module, self.ignore_custom_partitioning)
      elif self.ignore_custom_partitioning:
        return self.shared
      else:
        ir_bytes = _serialize_ir(self._canonical, False)
    return hashlib.sha256(ir_bytes).digest()

  @functools.cached_property
  def shared(self) -> bytes:
    with self.module.context:
      return hashlib.sha256(_serialize_ir(self._canonical, True)).digest()


def _hash_devices(hash_obj, devices: xla_client.DeviceList) -> None:
  for device in devices:
    _hash_string(hash_obj, device.device_kind)


def _hash_accelerator_config(hash_obj, accelerators: xla_client.DeviceList):
  try:
    topology = xla_client.get_topology_for_devices(list(accelerators))
    hash_obj.update(topology.fingerprint().to_bytes(8, byteorder="big"))
  except _jax.JaxRuntimeError as ex:
    # Fall back for those backends that do not support serialized
    # PjRtTopologyDescription as yet.
    logger.info("get (_hash_accelerator_config): unable to hash "
                "accelerator config, falling back to hashing "
                "devices %s (type %s)", ex, type(ex))
    _hash_devices(hash_obj, accelerators)
    # XLA:CPU compiles for the CPU its topology states (its target machine,
    # which the fingerprint holds): with none, the host's, so an executable
    # from a host of another CPU, which need not link or run here, is another
    # key.
    if any(device.platform == "cpu" for device in accelerators):
      _hash_string(hash_obj, host_cpu())

# LINT.IfChange(xla_flags)
xla_flags_to_exclude_from_cache_key = [
    "--xla_dump_compress_protos",
    "--xla_dump_module_metadata",
    "--xla_dump_max_hlo_modules",
    "--xla_dump_include_timestamp",
    "--xla_dump_hlo_pass_re",
    "--xla_dump_hlo_module_re",
    "--xla_dump_hlo_snapshots",
    "--xla_dump_fusion_visualization",
    "--xla_dump_hlo_as_url",
    "--xla_dump_hlo_as_proto",
    "--xla_dump_hlo_as_text",
    "--xla_dump_hlo_as_long_text",
    "--xla_dump_hlo_as_html",
    "--xla_dump_hlo_as_dot",
    "--xla_dump_to",
    "--xla_force_host_platform_device_count",
    "--xla_dump_disable_metadata",
    "--xla_dump_hlo_pipeline_re",
    "--xla_tpu_sdc_checker_streamz_metric",
    "--xla_tpu_sdc_checker_enable_sdc_event_callbacks",
    "--xla_tpu_sdc_checker_enable_coresweep_ng_callbacks",
    "--xla_tpu_sdc_checker_no_logging_if_callbacks_are_present",
    "--xla_gpu_cuda_data_dir",
    "--xla_gpu_experimental_autotune_cache_mode",
    "--xla_gpu_per_fusion_autotune_cache_dir",
    # A compile without a device that requires each autotuned instruction's
    # config from the autotune cache fails where one is missing and otherwise
    # applies the config the device compile stored there: the requirement
    # changes no compile that succeeds, so a host compiling ahead (the option
    # its program's, `compiler_options`) writes the entries its device's run
    # reads.
    "--xla_gpu_require_complete_aot_autotune_results",
    "--xla_tpu_compiler_variant",
    # A GPU compile's memory limit stops a compile whose executable would hold
    # more and changes no compile that finishes; a stopped one is never
    # written to the cache (compiler.py's `_finished`), so a
    # finished one serves every limit it fits.
    "--xla_gpu_memory_limit_early_exit_bytes",
]

env_override_flags_to_exclude_from_cache_key = {
    x.strip("-") for x in xla_flags_to_exclude_from_cache_key
}
# LINT.ThenChange(:debug_options)

def _hash_serialized_compile_options(hash_obj, compile_options_obj,
                                     strip_device_assignment=False):
  # Do not mess with the original CompileOptions object since it is passed to
  # the compiler. Create a deep copy for the purpose of cache key generation.
  compile_options_copy = copy.deepcopy(compile_options_obj)

  # Certain debug options do not affect the compile result and thus, should not
  # be part of the cache key as their inclusion will result in unnecessary cache
  # misses. Clear them here by setting bool values to False, ints to 0, and
  # strings to empty. The exact values used to clear are not relevant as long
  # as the same values are used every time for each field.
  debug_options = compile_options_copy.executable_build_options.debug_options
  # LINT.IfChange(debug_options)
  debug_options.xla_force_host_platform_device_count = 0
  debug_options.xla_dump_to = ""
  debug_options.xla_dump_hlo_module_re = ""
  debug_options.xla_dump_hlo_pass_re = ""
  debug_options.xla_dump_hlo_as_text = False
  debug_options.xla_dump_hlo_as_proto = False
  debug_options.xla_dump_hlo_as_dot = False
  debug_options.xla_dump_hlo_as_url = False
  debug_options.xla_dump_hlo_as_html = False
  debug_options.xla_dump_fusion_visualization = False
  debug_options.xla_dump_hlo_snapshots = False
  debug_options.xla_dump_max_hlo_modules = False
  debug_options.xla_dump_module_metadata = False
  debug_options.xla_dump_compress_protos = False
  debug_options.xla_dump_hlo_as_long_text = False
  debug_options.xla_dump_disable_metadata = False
  debug_options.xla_dump_hlo_pipeline_re = ""
  debug_options.xla_gpu_experimental_autotune_cache_mode = 0

  # Optional way to specify the cuda install path to be used by the compiler.
  # This could possibly affect the cuda version compiled with, but this should
  # already be included in the platform information (and might not be reflected
  # by the cuda path regardless, since this only hashes on the directory name
  # and not the contents). It can also cause spurious cache misses if the cuda
  # path changes across runs despite being the same version, so we clear it
  # here.
  debug_options.xla_gpu_cuda_data_dir = ""
  debug_options.xla_gpu_per_fusion_autotune_cache_dir = ""
  debug_options.xla_gpu_memory_limit_early_exit_bytes = 0
  # LINT.ThenChange(:xla_flags)

  compile_options_copy.env_option_overrides = [
      flag_value
      for flag_value in compile_options_copy.env_option_overrides
      if flag_value[0] not in env_override_flags_to_exclude_from_cache_key
  ]
  if strip_device_assignment and compile_options_copy.device_assignment:
    replica_count = compile_options_copy.device_assignment.replica_count()
    computation_count = compile_options_copy.device_assignment.computation_count()
    compile_options_copy.device_assignment = xla_client.DeviceAssignment.create(
        np.arange(replica_count * computation_count).reshape(
          [replica_count, computation_count])
    )
  return hash_obj.update(compile_options_copy.SerializeAsString())


def _hash_platform(hash_obj, backend):
  _hash_string(hash_obj, backend.platform)
  _hash_string(hash_obj, backend.platform_version)
  _hash_string(hash_obj, xla_bridge.plugin_build(backend))


def jax_version() -> str:
  """This jax's own build, its post-release among it.

  A patch stack's releases over one jaxlib (0.11.2.post10 to post12 over
  jaxlib 0.11.2) are builds of their own, whose programs need not be one
  another's, and jaxlib's version alone does not tell them apart: a cache
  directory one process of each read and wrote failed reads of the other's
  entries ("Invalid metadata payload id"). The key names jax's version too.
  """
  return jax_version_module.__version__


@functools.cache
def host_cpu() -> str:
  """This host's CPU, as XLA:CPU compiles for it.

  On Linux, the first processor's vendor, family, model and feature flags on
  x86, or its implementer, architecture, part and features on Arm, as
  /proc/cpuinfo gives them; elsewhere, the platform's system, machine and
  processor names.
  """
  try:
    with open("/proc/cpuinfo") as f:
      text = f.read()
  except OSError:
    text = ""
  fields = {}
  for line in text.splitlines():
    key, _, value = line.partition(":")
    fields.setdefault(key.strip(), value.strip())
  for keys in (("vendor_id", "cpu family", "model", "flags"),
               ("CPU implementer", "CPU architecture", "CPU part", "Features")):
    if keys[0] in fields:
      return "\n".join(f"{key}: {fields.get(key, '')}" for key in keys)
  return " ".join((platform.system(), platform.machine(), platform.processor()))


def _hash_xla_flags(hash_obj, extra_flag_prefixes: list[str]):
  xla_flags = []

  xla_flags_env_var = os.getenv("XLA_FLAGS")
  if xla_flags_env_var:
    xla_flags.extend(xla_flags_env_var.split())
  libtpu_init_args_env_var = os.getenv("LIBTPU_INIT_ARGS")
  if libtpu_init_args_env_var:
    xla_flags.extend(libtpu_init_args_env_var.split())

  for arg in sys.argv:
    if arg.startswith("--xla") or any(
        arg.startswith(p) for p in extra_flag_prefixes
    ):
      xla_flags.append(arg)

  # N.B. all XLA flags that take an argument must use '=' and not a space
  # (e.g. --xla_force_host_platform_device_count=8) (I think).
  for flag in sorted(xla_flags):
    if flag.split("=")[0] in xla_flags_to_exclude_from_cache_key:
      logger.debug("Not including XLA flag in cache key: %s", flag)
      continue
    logger.debug("Including XLA flag in cache key: %s", flag)
    _hash_string(hash_obj, flag)


def _hash_string(hash_obj, str_var):
  hash_obj.update(str_var.encode("utf-8").strip())
