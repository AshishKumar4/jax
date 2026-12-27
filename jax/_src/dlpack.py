# Copyright 2020 The JAX Authors.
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

from __future__ import annotations

from typing import Any

from jax._src import array
from jax._src import dtypes
from jax._src import xla_bridge
from jax._src.api import device_put
from jax._src.interpreters import pxla
from jax._src.lax.lax import _array_copy
from jax._src.layout import AutoLayoutSingleton, Format
from jax._src.lib import _jax
from jax._src.lib import xla_client
from jax._src.numpy import lax_numpy as jnp
from jax._src.numpy import scalar_types as jnp_types
from jax._src.sharding import Sharding
from jax._src.sharding_impls import SingleDeviceSharding
from jax._src.typing import Array, DLDeviceType, DTypeLike

import numpy as np

DLPACK_VERSION = _jax.dlpack_version
MIN_DLPACK_VERSION = (0, 5)

# A set of dtypes that dlpack supports.
# Note: Make sure to use a "type", not a dtype instance, when looking up this set
# because their hashes are different.
# For example,
# hash(jnp.float32) != hash(jnp.dtype(jnp.float32))
# hash(jnp.float32) == hash(jnp.dtype(jnp.float32).type)

# TODO(vanderplas): remove this set
SUPPORTED_DTYPES: frozenset[DTypeLike] = frozenset({
    jnp_types.int8, jnp_types.int16, jnp_types.int32, jnp_types.int64,
    jnp_types.uint8, jnp_types.uint16, jnp_types.uint32, jnp_types.uint64,
    jnp_types.float16, jnp_types.bfloat16, jnp_types.float32, jnp_types.float64,
    jnp_types.complex64, jnp_types.complex128, jnp_types.bool_})

SUPPORTED_DTYPES_SET: frozenset[np.dtype] = frozenset({np.dtype(dt) for dt in SUPPORTED_DTYPES})


def is_supported_dtype(dtype: DTypeLike) -> bool:
  """Check if dtype is supported by jax.dlpack."""
  if dtype is None:
    # NumPy will silently cast this to float64, which may be surprising.
    raise TypeError(f"Expected a string or dtype-like object; got {dtype=}")
  return np.dtype(dtype) in SUPPORTED_DTYPES_SET


_PINNED_HOST_DL_DEVICES = (
    DLDeviceType.kDLCUDAHost,
    DLDeviceType.kDLROCMHost,
    DLDeviceType.kDLTPUHost,
)

_HOST_DL_DEVICES = (
    DLDeviceType.kDLCPU,
    *_PINNED_HOST_DL_DEVICES,
)


def _target_memory_kind(dl_device_type: DLDeviceType | None) -> str | None:
  if dl_device_type is None or dl_device_type == DLDeviceType.kDLCPU:
    return None
  if dl_device_type in _PINNED_HOST_DL_DEVICES:
    return "pinned_host"
  return "device"


def _to_dlpack(x: Array, stream: int | Any | None,
               src_device: _jax.Device | None = None,
               device: _jax.Device | None = None,
               copy: bool | None = None,
               max_version: tuple[int, int] | None = None,
               target_memory_kind: str | None = None):

  if src_device is None:
    src_device, = x.devices()
  src_memory_kind = x.sharding.memory_kind or "device"
  memory_mismatch = (
      target_memory_kind is not None and src_memory_kind != target_memory_kind
  )
  device_mismatch = device is not None and (
      src_device is None or device != src_device
  )
  copied = False
  if device is not None and (device_mismatch or memory_mismatch):
    if copy is not None and not copy:
      raise ValueError(
        f"Specified {device=} (memory_kind={target_memory_kind!r}) which "
        f"requires a copy since the source is {repr(src_device)} "
        f"(memory_kind={src_memory_kind!r}), however copy=False. Set copy=True "
        "or copy=None to perform the requested operation."
      )
    else:
      target = (
          SingleDeviceSharding(device, memory_kind=target_memory_kind)
          if target_memory_kind is not None
          else device
      )
      arr = device_put(x, target)
      copied = True
  elif copy:
    arr = _array_copy(x)
    copied = True
  else:
    arr = x
  return _jax.buffer_to_dlpack_managed_tensor(
    arr.addressable_data(0), stream=stream, max_version=max_version,
    copied=copied
  )


_DL_DEVICE_TO_PLATFORM = {
    DLDeviceType.kDLCPU: "cpu",
    DLDeviceType.kDLCUDA: "cuda",
    DLDeviceType.kDLCUDAHost: "cuda",
    DLDeviceType.kDLROCM: "rocm",
    DLDeviceType.kDLROCMHost: "rocm",
    DLDeviceType.kDLTPUHost: "tpu",
    DLDeviceType.kDLOneAPI: "oneapi",
}


def _is_cuda_capable_device(device: _jax.Device) -> bool:
  if device.platform == "rime_cuda":
    return True
  return (
      device.platform == "gpu"
      and "cuda" in device.client.platform_version.lower()
  )


def _dlpack_backend(
    dl_device_type: DLDeviceType,
    preferred_device: _jax.Device | None = None,
):
  """Returns the PJRT backend for `dl_device_type`, preferring an explicit
  CUDA-capable client (such as `rime_cuda`) or the active `rime_cuda` backend
  for CUDA device and pinned-host transfers."""
  if dl_device_type in (DLDeviceType.kDLCUDA, DLDeviceType.kDLCUDAHost):
    if preferred_device is not None and _is_cuda_capable_device(preferred_device):
      return preferred_device.client
    if xla_bridge.default_backend() == "rime_cuda":
      return xla_bridge.get_backend("rime_cuda")
  return xla_bridge.get_backend(_DL_DEVICE_TO_PLATFORM[dl_device_type])


def to_dlpack(x: Array, stream: int | Any | None = None,
              src_device: _jax.Device | None = None,
              dl_device: tuple[DLDeviceType, int] | None = None,
              max_version: tuple[int, int] | None = None,
              copy : bool | None = None):
  """Returns a DLPack tensor that encapsulates a :class:`~jax.Array` ``x``.

  Args:
    x: a :class:`~jax.Array`, on either CPU or GPU.
    stream: optional platform-dependent stream to wait on until the buffer is
      ready. This corresponds to the `stream` argument to ``__dlpack__``
      documented in https://dmlc.github.io/dlpack/latest/python_spec.html.
    src_device: either a CPU or GPU :class:`~jax.Device`.
    dl_device: a tuple of ``(dl_device_type, local_hardware_id)`` in DLPack
      format e.g. as produced by ``__dlpack_device__``.
    max_version: the maximum DLPack version that the consumer (i.e. caller of
      ``__dlpack__``) supports in the form of a 2-tuple of ``(major, minor)``.
      This function is not guaranteed to return a capsule of version
      ``max_version``.
    copy: a boolean indicating whether or not to copy the input. If
      ``copy=True`` then the function must always copy. When
      ``copy=False`` then the function must never copy, and must raise an error
      when a copy is deemed necessary. If ``copy=None`` then the function must
      avoid a copy if possible but may copy if needed.

  Returns:
    A DLPack PyCapsule object.

  Note:
    JAX arrays are always immutable, but for DLPack version below v1.0, dlpack
    buffers cannot be marked as immutable and it is possible for processes
    external to JAX to mutate them in-place. If a DLPack buffer derived from a
    JAX array is mutated, it may lead to undefined behavior when using the
    associated JAX array. To prevent this, use DLPack version 1.0 or higher
    (supported by JAX v0.12.0 and higher).
  """
  if not isinstance(x, array.ArrayImpl):
    raise TypeError("Argument to to_dlpack must be a jax.Array, "
                    f"got {type(x)}")

  device = None
  dl_device_type, local_hardware_id = dl_device if dl_device else (None, None)
  if dl_device_type:
    if src_device is None:
      devices = x.devices()
      if len(devices) == 1:
        src_device, = devices
    try:
      backend = _dlpack_backend(dl_device_type, preferred_device=src_device)
      device = backend.device_from_local_hardware_id(local_hardware_id)
    except KeyError:
      # https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack__.html
      # recommends using BufferError.
      raise BufferError(
          "The device specification passed to to_dlpack contains an"
          f" unsupported device type (DLDeviceType: {dl_device_type})"
      ) from None

  target_memory_kind = _target_memory_kind(dl_device_type)

  # As new versions are adopted over time, we can maintain some legacy paths
  # for compatibility mediated through the max_version parameter.
  if max_version is None or max_version >= DLPACK_VERSION:
    # Latest
    return _to_dlpack(
      x, stream=stream,
      src_device=src_device,
      device=device,
      copy=copy,
      max_version=max_version,
      target_memory_kind=target_memory_kind,
    )
  elif max_version >= MIN_DLPACK_VERSION:
    # Oldest supported
    return _to_dlpack(
      x, stream=stream,
      src_device=src_device,
      device=device,
      copy=copy,
      max_version=max_version,
      target_memory_kind=target_memory_kind,
    )
  else:
    raise BufferError(
      f"JAX does not support any version below {MIN_DLPACK_VERSION} but "
      f"version ({max_version}) was requested."
    )

def _check_device(device, dlpack_device, copy):
  if device and dlpack_device != device:
    if copy is not None and not copy:
      raise ValueError(
        f"Specified {device=} which requires a copy since the source device "
        f"is {repr(dlpack_device)}, however copy=False. Set copy=True or "
        "copy=None to perform the requested operation."
      )


def _place_array(
    _arr, device, dlpack_device, copy, target_format=None, target_sharding=None
):
  if target_format is not None:
    same_layout = (
        target_format.layout is None
        or (
            _arr.format.layout is not None
            and pxla.is_user_xla_layout_equal(
                target_format.layout, _arr.format.layout
            )
        )
    )
    same_sharding = (
        target_format.sharding is None
        or target_format.sharding.is_equivalent_to(_arr.sharding, _arr.ndim)
    )
    if not (same_layout and same_sharding):
      if copy is not None and not copy:
        raise ValueError(
            f"Specified device={target_format} which requires a copy since the "
            f"source format is {_arr.format}, however copy=False. Set "
            "copy=True or copy=None to perform the requested operation."
        )
      return device_put(_arr, target_format)
  elif target_sharding is not None and not target_sharding.is_equivalent_to(
      _arr.sharding, _arr.ndim
  ):
    if copy is not None and not copy:
      raise ValueError(
          f"Specified device={target_sharding} which requires a copy since the "
          f"source sharding is {_arr.sharding}, however copy=False. Set "
          "copy=True or copy=None to perform the requested operation."
      )
    return device_put(_arr, target_sharding)
  if device and dlpack_device != device:
    return device_put(_arr, device)
  if copy:
    return _array_copy(_arr)
  return _arr


def _is_tensorflow_tensor(external_array):
  t = type(external_array)
  return (
      t.__qualname__ == "EagerTensor"
      and t.__module__.endswith("tensorflow.python.framework.ops")
  )


def from_dlpack(
    external_array,
    device: _jax.Device | Sharding | Format | None = None,
    copy: bool | None = None,
):
  """Returns a :class:`~jax.Array` representation of a DLPack tensor.

  The returned :class:`~jax.Array` shares memory with ``external_array`` if no
  device transfer or copy was requested.

  Args:
    external_array: An array object that has ``__dlpack__`` and
      ``__dlpack_device__`` methods.
    device: The (optional) :py:class:`Device`, :py:class:`Sharding` (spanning a
      single device), or ``Format`` representing the device and layout on which
      the returned array should be placed. If given, then the result is
      committed to the device. If unspecified, the resulting array will be
      unpacked onto the same device it originated from. When a ``Format`` with
      a concrete device-local ``Layout`` is specified on the same device and
      memory space as ``external_array`` and its ``minor_to_major`` order
      matches the DLPack tensor's strides, the layout is applied directly to the
      imported buffer view; otherwise, or when setting ``device`` to a device or
      format requiring a transfer, a copy will be performed (requiring ``copy``
      to be ``True`` or ``None``). ``Layout.AUTO`` is not supported.
    copy: An (optional) boolean, controlling whether or not a copy is performed.
      If ``copy=True`` then a copy is always performed, even if unpacked onto
      the same device. If ``copy=False`` then the copy is never performed and
      will raise an error if necessary. When ``copy=None`` then a copy may be
      performed if needed for a device or format transfer.

  Returns:
    A jax.Array

  Note:
    While JAX arrays are always immutable, dlpack buffers cannot be marked as
    immutable, and it is possible for processes external to JAX to mutate them
    in-place. If a jax Array is constructed from a dlpack buffer and the buffer
    is later modified in-place, it may lead to undefined behavior when using
    the associated JAX array.
  """
  target_format = None
  target_sharding = None
  if isinstance(device, Format):
    if isinstance(device.layout, AutoLayoutSingleton):
      raise ValueError(
          "`Layout.AUTO` cannot be used in place of a device-local layout when"
          f" calling `jax.dlpack.from_dlpack`. Got {device}"
      )
    target_format = device
    device = target_format.sharding
  if isinstance(device, Sharding):
    target_sharding = device
    device_set = device.device_set
    if len(device_set) > 1:
      raise ValueError(
        "from_dlpack can only unpack a dlpack tensor onto a singular device, but "
        f"a Sharding with {len(device_set)} devices was provided."
      )
    device, = device_set
  if not hasattr(external_array, "__dlpack__") or not hasattr(external_array, "__dlpack_device__"):
    raise TypeError(
        "The array passed to from_dlpack must have __dlpack__ and __dlpack_device__ methods."
    )

  dl_device_type, device_id = external_array.__dlpack_device__()
  try:
    backend = _dlpack_backend(dl_device_type, preferred_device=device)
  except KeyError:
    raise TypeError(
        "Array passed to from_dlpack is on unsupported device type "
        f"(DLDeviceType: {dl_device_type}, array: {external_array}"
    ) from None

  dlpack_device = backend.device_from_local_hardware_id(device_id)
  is_pinned_host = dl_device_type in _PINNED_HOST_DL_DEVICES
  is_host_source = dl_device_type in _HOST_DL_DEVICES
  _check_device(device, dlpack_device, copy)
  same_device_and_memory = device is None or (
      dlpack_device == device
      and (
          target_sharding is None
          or (
              target_sharding.memory_kind == "pinned_host"
              if is_pinned_host
              else target_sharding.memory_kind in (None, "device")
          )
      )
  )
  if (
      target_format is None
      and not same_device_and_memory
      and copy is not None
      and not copy
  ):
    raise ValueError(
        f"Specified device={target_sharding or device} which requires a copy "
        f"since the source is {repr(dlpack_device)} "
        f"(memory_kind={'pinned_host' if is_pinned_host else 'device'!r}), "
        "however copy=False. Set copy=True or copy=None to perform the "
        "requested operation."
    )
  if _is_tensorflow_tensor(external_array):
    # TensorFlow does not support stream=.
    stream = None
  elif is_pinned_host:
    # Some producers (e.g. torch.Tensor with is_pinned()) route pinned tensors
    # through their CPU __dlpack__, which rejects a non-None stream argument.
    stream = None
  else:
    try:
      stream = dlpack_device.get_stream_for_external_ready_events()
    except _jax.JaxRuntimeError as err:
      if "UNIMPLEMENTED" in str(err):
        stream = None
      else:
        raise
  try:
    dlpack = external_array.__dlpack__(stream=stream, max_version=DLPACK_VERSION)
  except TypeError:
    dlpack = external_array.__dlpack__(stream=stream)

  layout = (
      target_format.layout
      if target_format is not None and same_device_and_memory
      else None
  )
  # Device-memory capsules (e.g. kDLCUDA) cannot be passed to BufferFromHostBuffer:
  # import a stream-aware device view first and perform the copy on-device below.
  import_copy = copy if is_host_source else (False if copy else copy)
  try:
    arr = _jax.dlpack_managed_tensor_to_buffer(
        dlpack, dlpack_device, stream, import_copy, int(dl_device_type), layout
    )
  except xla_client.XlaRuntimeError as e:
    se = str(e)
    if "is not aligned to" in se:
      i = se.index("is not aligned to")
      raise ValueError(
        "Specified input which requires a copy since the source data "
        f"buffer {se[i:]} However copy=False. Set copy=True or "
        "copy=None to perform the requested operation."
      )
    else:
      raise
  # TODO(phawkins): when we are ready to support x64 arrays in
  # non-x64 mode, change the semantics to not canonicalize here.
  arr = jnp.asarray(arr, dtype=dtypes.canonicalize_dtype(arr.dtype))
  if copy and is_host_source:
    # copy was already handled by dlpack_managed_tensor_to_buffer.
    copy = None
  return _place_array(
      arr, device, dlpack_device, copy, target_format, target_sharding
  )
