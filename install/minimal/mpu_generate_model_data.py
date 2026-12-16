#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (C) 2026 Renesas Electronics Corp.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# mpu_generate_model_data.py - compiles .tflite models for the Ethos-U55 NPU of the device with Vela, and makes the sample input and the expected output.
# The Vela command line and the test data generation are taken from the
# reference script generate-model-data-host.py (same license).

"""Renesas Ethos-U Model Data Generator for Host PC (MPU).

Follows the reference flow (generate-model-data-host.py). For every model it
  1. optionally quantizes an FP32 model to INT8 (--quantize),
  2. compiles it with Vela (Ethos-U55-256, RZG3E_vela.ini),
  3. writes random inputs (all-inputs.bin) and the expected outputs
     (expected-outputs.bin, from the reference interpreter) and
  4. writes <output_dir>/config.yaml listing the models for the board.

Output layout:
    <output_dir>/config.yaml
    <output_dir>/manifest.json   tool/package versions, arguments, SHA-256 of every file
    <output_dir>/generate.log    console output of the run (without colors)
    <output_dir>/<model>/<model>_vela.tflite, all-inputs.bin, expected-outputs.bin,
    and with --quantize the INT8 model <model>_int8.tflite it was made from
    <output_dir>_work/<model>/   intermediates (quantized model and its statistics, optional reference copy)
"""

__version__ = "3.0.5"      # <family>.<major>.<minor> of this script (README, "Versions")

import os
import sys
import re
import csv
import math
import json
import shutil
import hashlib
import platform
import warnings
import contextlib
import datetime
import secrets
import zlib
import subprocess
import random
import gc
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
from typing import Optional, List, Dict, Any, Tuple
from argparse import SUPPRESS, Action, ArgumentParser, Namespace, RawDescriptionHelpFormatter
def _ruhmi_version() -> Optional[str]:
    """The Ruhmi version of the package this script belongs to: the git tag in the file VERSION at its root; None for a copy of the script elsewhere."""
    try:
        return (Path(__file__).resolve().parent.parent / 'VERSION').read_text(encoding='utf-8').splitlines()[0].strip() or None
    except (OSError, IndexError):
        return None


def _ruhmi_build() -> Optional[Dict[str, str]]:
    """What the file BUILD of the package says (state, commit, date: written by bin/package.sh); None for a source tree or a copy of the script."""
    try:
        text = (Path(__file__).resolve().parent.parent / 'BUILD').read_text(encoding='utf-8')
    except OSError:
        return None
    return {key: value for key, _, value in (line.partition('=') for line in text.splitlines() if '=' in line and not line.startswith('#'))} or None


# TensorFlow is only imported for --quantize. On import it prints about a dozen C++ notices (oneDNN, no CUDA
# driver, cuDNN/cuBLAS/cuFFT factory registration) that look like errors but are harmless here: nothing in this
# tool runs on a GPU. Level 3 hides most of them; Python exceptions and this tool's own messages are not affected. A
# value the user has set is kept (TF_CPP_MIN_LOG_LEVEL=0 shows everything again). Some notices (the "Unable to register
# cuDNN factory" errors and the absl "All log messages before absl::InitializeLog()" warning of TensorFlow 2.18) are
# written before TensorFlow's logging is set up and ignore the level: _quiet_stderr() hides them while TensorFlow is imported.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')


@contextlib.contextmanager
def _quiet_stderr():
    """
    Hides what C code writes to the standard error (file descriptor 2) while the block runs: the registration notices of
    TensorFlow when it is imported. It only does so at TF_CPP_MIN_LOG_LEVEL=3, the default of this tool; whoever asked for
    more (0 to 2) sees everything. The stream is restored before an exception leaves the block, so an ImportError is
    reported as usual.
    """
    if os.environ.get('TF_CPP_MIN_LOG_LEVEL') != '3':
        yield
        return
    saved = null = None
    try:
        try:
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        saved = os.dup(2)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 2)
    except OSError:
        if saved is not None:
            os.close(saved)
        if null is not None:
            os.close(null)
        yield
        return
    try:
        yield
    finally:
        try:
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


def _call_prefix() -> str:
    """
    How this script was called, for TEXTS only (usage lines, examples, hints; nothing is read from the environment for settings):
    RUHMI_CALL_NAME, which ruhmi_mpu.sh exports ("ruhmi mpuCompiler" or "./ruhmi_mpu.sh"), else the two names that the ruhmi launcher
    passes, else nothing (the script was started directly). A value with unexpected characters is ignored.
    """
    call = os.environ.get('RUHMI_CALL_NAME', '').strip()
    if call and re.fullmatch(r'[A-Za-z0-9 ./_-]{1,100}', call):
        return call
    script, token = os.environ.get('RUHMI_SCRIPT_NAME'), os.environ.get('RUHMI_TOKEN_NAME')
    return f"{script} {token}" if script and token else ""


def _command_name(script: str) -> str:
    """The script as the person called it: "ruhmi mpuCompiler mpu_generate_model_data.py", or just the script name."""
    prefix = _call_prefix()
    return f"{prefix} {script}" if prefix else script


def _launcher_name() -> str:
    """How this tool was started, for repair hints: the prefix of the call, or ruhmi_mpu.sh."""
    return _call_prefix() or "ruhmi_mpu.sh"


def _installation_error(problems: List[str], optional: bool = False) -> None:
    """Report an incomplete or wrong installation, say how to repair it, and stop with status 2."""
    launcher = _launcher_name()
    print("Error: this environment is not complete for what was asked:", file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    print("Repair the installation:", file=sys.stderr)
    print(f"  {launcher} --install", file=sys.stderr)
    print(f"  (to see what is wrong first, changing nothing: {launcher} --check)", file=sys.stderr)
    if optional:
        print("  The standard installation includes these packages; an installation made with --minimal leaves them out.",
              file=sys.stderr)
    sys.exit(2)


def _numpy_missing_is_a_direct_start(in_venv: bool, launched: bool) -> bool:
    """A system Python without numpy that was started directly (not through the entry script or the launcher) is no broken installation:
    this script is meant to run in the virtual environment of the installation."""
    return not in_venv and not launched


def _numpy_missing(exc: BaseException) -> None:
    """numpy cannot be imported: for a direct start with a system Python say how to start the script; otherwise the installation is incomplete."""
    in_venv = sys.prefix != getattr(sys, 'base_prefix', sys.prefix)
    if _numpy_missing_is_a_direct_start(in_venv, bool(_call_prefix())):
        print(f"Error: numpy is not installed for this Python ({sys.executable}).", file=sys.stderr)
        print("This script runs in the virtual environment of the Ruhmi installation. Start it through the entry script or the launcher:", file=sys.stderr)
        print("  ./ruhmi_mpu.sh mpu_generate_model_data.py ...      (in the repository or in the installed folder)", file=sys.stderr)
        print("  ruhmi mpuCompiler mpu_generate_model_data.py ...   (after the installation)", file=sys.stderr)
        print("(--version works without numpy. To check the installation: ./ruhmi_mpu.sh --check)", file=sys.stderr)
        sys.exit(2)
    _installation_error([f"numpy is not installed in the Python that runs this script ({exc}). "
                         "Run it through ruhmi_mpu.sh, which uses the virtual environment."])


if '--version' in sys.argv[1:]:
    # The version needs nothing but this file: it is shown before numpy is imported, so that a system Python without numpy can still say which script it has
    print(f"{_command_name('mpu_generate_model_data.py')} {__version__} (Ruhmi {_ruhmi_version() or 'unknown'})")
    sys.exit(0)


try:
    import numpy as np
except ImportError as _exc:
    _numpy_missing(_exc)

# Silence Interpreter deprecation warnings (as in the reference flow)
warnings.filterwarnings(
    "ignore",
    message=r"\s*Warning: tf\.lite\.Interpreter is deprecated.*",
    category=UserWarning,
)

# Force UTF-8 on stdout/stderr so status messages containing symbols (checkmarks,
# warning signs) print correctly regardless of the host console's default
# encoding (e.g. GBK, Shift-JIS) or whether output is piped/redirected.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

# Reproducibility. The run has one seed (--seed, default 42, or 'random'); every
# model is seeded on its own from it, so the data of a model does not depend on
# which other models are part of the run. Both are recorded in manifest.json.
DEFAULT_SEED = 42
RANDOM_SEED = DEFAULT_SEED     # seed of the current run

# Calibration (--quantize): how many samples, and which values when there is no real data.
DEFAULT_CALIB_SAMPLES_REAL = 100    # samples used from --calib-data when --calib-num is not given
DEFAULT_CALIB_SAMPLES_RANDOM = 5    # random noise needs no more: its range is what matters, not the count
DEFAULT_CALIB_RANGE = (-1.0, 1.0)   # range of the random values; --calib-range MIN MAX changes it
SEED_MODE = 'fixed'            # 'fixed' or 'random'


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)


def _resolve_seed(value) -> Tuple[int, str]:
    """Return (seed, mode). 'random' draws a fresh seed from the OS."""
    text = str(value).strip().lower()
    if text == 'random':
        return secrets.randbits(32), 'random'
    try:
        seed = int(text)
    except ValueError:
        raise ValueError(f"--seed must be an integer or 'random', got '{value}'")
    if not 0 <= seed < 2 ** 32:
        raise ValueError(f"--seed must be between 0 and {2 ** 32 - 1}, got {seed}")
    return seed, 'fixed'


def _set_run_seed(seed: int, mode: str) -> None:
    global RANDOM_SEED, SEED_MODE
    RANDOM_SEED, SEED_MODE = seed, mode
    _seed_everything(seed)


def _model_seed(run_seed: int, model_name: str) -> int:
    return zlib.crc32(f"{run_seed}:{model_name}".encode('utf-8')) & 0xFFFFFFFF


_seed_everything(DEFAULT_SEED)

# =============================================================================
# Device profiles
# =============================================================================
# Everything that belongs to one target (the NPU, the Vela settings of the reference flow, the Vela .ini) is in a
# profile file cfg/devices/<name>.conf, not in this script: see cfg/devices/rzg3e.conf. --device NAME selects one.

DEFAULT_DEVICE = 'rzg3e'
VELA_OPTIMIZATIONS = ('Performance', 'Size')
_PROFILE_KEYS = ('description', 'npu', 'accelerator_config', 'system_config', 'vela_ini', 'tensor_allocator',
                 'cop_format', 'memory_modes', 'optimization')


@dataclass
class DeviceProfile:
    """One target device, read from cfg/devices/<name>.conf."""
    name: str
    description: str
    npu: str
    accelerator_config: str
    system_config: str
    tensor_allocator: str
    cop_format: str
    memory_modes: Tuple[str, ...]        # the first one is the default
    optimization: str
    vela_ini: Path                       # the Vela configuration file of this device
    profile_file: Path

    @property
    def default_memory_mode(self) -> str:
        return self.memory_modes[0]

    def summary(self, memory_mode: Optional[str] = None, optimization: Optional[str] = None) -> str:
        return (f"{self.name}: {self.description}; Vela {self.accelerator_config}, system config "
                f"{self.system_config}, memory mode {memory_mode or self.default_memory_mode}, "
                f"optimise {optimization or self.optimization}")


def _profile_locations() -> List[Tuple[Path, Path]]:
    """(folder with the profiles, folder with the Vela .ini they name): inside the tool, and next to a copy of this
    script made by ruhmi_mpu.sh --get-scripts."""
    here = Path(__file__).resolve().parent
    return [(here.parent / 'cfg' / 'devices', here.parent / 'cfg'), (here / 'devices', here)]


def available_devices() -> List[str]:
    names = {p.stem for devices_dir, _ in _profile_locations() if devices_dir.is_dir() for p in devices_dir.glob('*.conf')}
    return sorted(names)


def load_device_profile(name: str) -> DeviceProfile:
    """Read the profile of a device. Raises ValueError with a message for the user."""
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', name or ''):
        raise ValueError(f"'{name}' is not a device name (lower case letters, digits, - and _)")
    for devices_dir, ini_dir in _profile_locations():
        path = devices_dir / f'{name}.conf'
        if path.is_file():
            break
    else:
        known = ', '.join(available_devices()) or 'none found'
        raise ValueError(f"unknown device '{name}' (available: {known})")
    values: Dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, equals, value = line.partition('=')
        key, value = key.strip(), value.strip()
        if not equals or key not in _PROFILE_KEYS:
            raise ValueError(f"{path}, line {number}: '{line}' is not one of {', '.join(_PROFILE_KEYS)}")
        if key in values:
            raise ValueError(f"{path}, line {number}: '{key}' is set twice")
        values[key] = value
    missing = [k for k in _PROFILE_KEYS if not values.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    modes = tuple(m.strip() for m in values['memory_modes'].split(',') if m.strip())
    if not modes:
        raise ValueError(f"{path}: memory_modes is empty")
    if values['optimization'] not in VELA_OPTIMIZATIONS:
        raise ValueError(f"{path}: optimization must be one of {', '.join(VELA_OPTIMIZATIONS)}")
    if '/' in values['vela_ini']:
        raise ValueError(f"{path}: vela_ini is a file name in cfg/, without a path")
    return DeviceProfile(
        name=name, description=values['description'], npu=values['npu'],
        accelerator_config=values['accelerator_config'], system_config=values['system_config'],
        tensor_allocator=values['tensor_allocator'], cop_format=values['cop_format'],
        memory_modes=modes, optimization=values['optimization'],
        vela_ini=ini_dir / values['vela_ini'], profile_file=path)


def _profile_of(args) -> DeviceProfile:
    """The profile of a run (args.profile), or the default device for callers that did not set one."""
    profile = getattr(args, 'profile', None)
    return profile if profile is not None else load_device_profile(DEFAULT_DEVICE)


def _device_from_argv(argv: List[str]) -> str:
    """The --device of the command line, found before the full parser is made (its defaults depend on it)."""
    pre = ArgumentParser(add_help=False)
    pre.add_argument('--device', default=DEFAULT_DEVICE)
    known, _ = pre.parse_known_args(argv)
    return known.device


# =============================================================================
# Data Classes
# =============================================================================

class Status(Enum):
    """Model processing status."""
    IN_PROGRESS = 1
    ERROR_DEPLOY = 5
    ERROR_VALIDATION = 7
    SUCCESS = 8


@dataclass
class CompileResult:
    """Result of compiling a single model."""
    model_name: str
    model_path: Path
    output_dir: Path
    status: Status = Status.IN_PROGRESS
    last_error: str = ''
    config_entry: Optional[Dict[str, Any]] = None   # entry for config.yaml
    # Traceability data for manifest.json
    pre_vela_model: Optional[Path] = None    # model given to Vela (original or quantized)
    quantized_by_tool: bool = False          # True when --quantize produced pre_vela_model
    calibration_used: Optional[int] = None   # how many calibration samples the calibrator got (the set can hold more: --calib-num, default 100)
    vela_model: Optional[Path] = None
    vela_sram_bytes: Optional[int] = None
    seed: Optional[int] = None               # seed used for this model
    failed_dir: Optional[Path] = None        # partial files of a failed model
    io: Optional[Dict[str, Any]] = None      # inputs/outputs of the model and their place in the .bin files
    quantized_copy: Optional[Path] = None    # the INT8 model (made by --quantize, or given), copied next to the Vela model
    float_copy: Optional[Path] = None        # the floating point model, copied with --ship-float
    model_json: Optional[Path] = None        # the model.json written into the model folder

# =============================================================================
# Warning message
# =============================================================================

def print_warning(message):
    RED = "\033[91m"
    RESET = "\033[0m"
    print(f"{RED}{message}{RESET}")

# =============================================================================
# Interpreter
# =============================================================================

# Which interpreter implementation was used ('tflite_runtime' or 'tensorflow').
INTERPRETER_BACKEND: Optional[str] = None


def _load_interpreter(model_path: Path, builtin_ref: bool = False):
    """
    Create a TFLite interpreter for model_path.

    Prefers tflite_runtime (as the reference flow does) and falls back to
    TensorFlow. builtin_ref=True selects the reference (BUILTIN_REF) kernels,
    which is what generates the expected outputs.
    """
    global INTERPRETER_BACKEND
    try:
        from tflite_runtime.interpreter import Interpreter, OpResolverType
        INTERPRETER_BACKEND = 'tflite_runtime'
    except ImportError:
        try:
            with _quiet_stderr():
                import tensorflow as tf
        except ImportError:
            raise RuntimeError(
                "Neither tflite_runtime nor tensorflow is installed; one of them "
                "is needed to run TFLite models (see requirements)."
            )
        Interpreter = tf.lite.Interpreter
        OpResolverType = tf.lite.experimental.OpResolverType
        INTERPRETER_BACKEND = 'tensorflow'

    kwargs = {}
    if builtin_ref:
        kwargs['experimental_op_resolver_type'] = OpResolverType.BUILTIN_REF
    return Interpreter(model_path=str(model_path), **kwargs)


# =============================================================================
# Model Detection
# =============================================================================

def is_tflite_file(path: Path) -> bool:
    """True for a *.tflite file; the extension is matched without regard to case."""
    return path.suffix.lower() == '.tflite'


def is_vela_output(path: Path) -> bool:
    """True for <name>_vela.tflite, the file Vela writes (case-insensitive)."""
    return path.name.lower().endswith('_vela.tflite')


def find_model_files(root: Path) -> List[Path]:
    """All .tflite files below root, sorted. Linux file systems are case sensitive, so
    glob('*.tflite') would miss Model.TFLITE."""
    return sorted(p for p in root.rglob('*') if is_tflite_file(p) and p.is_file())


def get_model_format(model_path: Path) -> str:
    """Validate the TFLite input format from the file extension."""
    suffix = model_path.suffix.lower()
    if suffix == '.tflite':
        return 'tflite'
    else:
        raise ValueError(
            f"Unsupported model format: {suffix}. Only .tflite input is supported; "
            "convert other model formats to TFLite first."
        )


def _all_io_quantized(interpreter) -> bool:
    """True when every model input and output is an INT8/UINT8 tensor (or INT16: the activations of a W8A16 model)."""
    io_details = interpreter.get_input_details() + interpreter.get_output_details()
    return bool(io_details) and all(
        d['dtype'] in [np.int8, np.uint8, np.int16] for d in io_details
    )


def is_model_quantized(model_path: Path) -> bool:
    """
    Check if a model is already quantized: INT8, or W8A16 (8-bit weights and 16-bit activations).
    
    For TFLite: Use TensorFlow Lite interpreter to check tensor dtypes
    """
    model_format = get_model_format(model_path)

    if model_format == 'tflite':
        try:
            interpreter = _load_interpreter(model_path)
            interpreter.allocate_tensors()

            tensor_details = interpreter.get_tensor_details()
            total_count = len(tensor_details)
            int8_count = sum(
                1 for t in tensor_details if t['dtype'] in [np.int8, np.uint8]
            )
            # A W8A16 model keeps its weights as INT8 and its activations as INT16 (the biases are INT64): the INT8
            # tensors alone are then fewer than half of the list, and the model was taken for floating point: no
            # copy of the input model next to the Vela model, the warning "not fully quantized", and --quantize
            # would have tried to quantize it again.
            int16_count = sum(1 for t in tensor_details if t['dtype'] == np.int16)

            # The body of the model is the reliable signal. A genuinely
            # quantized network stores its weights and activations as
            # INT8/UINT8, so they dominate the tensor list even when INT32
            # biases are counted. Hybrid models with float I/O but quantized
            # internals are also caught here.
            #
            # I/O dtype alone is not sufficient: an otherwise-FP32 model can
            # end in a single INT8 output tensor, and treating that as proof of
            # quantization made --quantize a silent no-op and handed raw FP32
            # to Vela, which then left every operator on the CPU.
            if total_count and (int8_count + int16_count) > total_count * 0.5:
                if int16_count:
                    print(f"  Detected 16-bit activations (W8A16): "
                          f"{int16_count}/{total_count} INT16 tensors, {int8_count} INT8 tensors")
                elif not _all_io_quantized(interpreter):
                    print(f"  Detected hybrid quantized model: "
                          f"{int8_count}/{total_count} INT8 tensors")
                return True

            return False
        except Exception as e:
            print(f"  Warning: Could not check TFLite quantization: {e}")
            # Fallback to filename check
            if 'int8' in model_path.name.lower() or 'quant' in model_path.name.lower():
                print(f"  Fallback: Detected INT8 via filename: {model_path.name}")
                return True
            return False
    
    
    return False


# =============================================================================
# Vela NPU Compilation
# =============================================================================

def _vela_launcher() -> List[str]:
    """
    Build the argv prefix used to invoke Vela.

    Prefers the ``vela`` console script when it is on PATH, but falls back to
    ``<this interpreter> -m ethosu.vela`` when it is not. The fallback matters
    because ``ethos-u-vela`` is frequently installed into a virtual environment
    whose ``bin``/``Scripts`` directory is not on PATH — for example when the
    compiler is invoked as ``/path/to/venv/bin/python mpu_generate_model_data.py``
    without activating that environment. Without the fallback that setup fails
    with a misleading "not installed" error even though Vela is importable.
    """
    exe = shutil.which('vela')
    if exe:
        return [exe]
    return [sys.executable, '-m', 'ethosu.vela']


# Vela prints one such line per tensor whose first dimension is not fixed in the model file.
_VELA_DYNAMIC_SIGNATURE = re.compile(
    r"^Tensor '.*' has a dynamic signature in axis (\d+)\. Setting shape axis \1 to 1 and proceeding\.$")


def _print_vela_output(stdout: str) -> None:
    """
    Print Vela's console text, indented. The same "dynamic signature" message is printed by
    Vela once per tensor (18 times for a small ResNet), which buries the network summary:
    those lines are counted and reported as one note per axis. The complete text is still
    written to vela_report.txt.
    """
    kept: List[str] = []
    dynamic: Dict[str, int] = {}
    for line in (stdout or '').strip().splitlines():
        match = _VELA_DYNAMIC_SIGNATURE.match(line.strip())
        if match:
            dynamic[match.group(1)] = dynamic.get(match.group(1), 0) + 1
        else:
            kept.append(line.rstrip())
    for axis, count in sorted(dynamic.items()):
        what = 'the batch axis' if axis == '0' else f'axis {axis}'
        print(f"  Note: {count} tensor(s) have no fixed size in {what}; Vela set it to 1 "
              "(see vela_report.txt).")
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    if kept:
        print("  Vela output:")
        for line in kept:
            print(f"    {line}" if line else "")


def _parse_vela_cpu_op_count(vela_output: str) -> int:
    """
    Return how many operators Vela left on the CPU.

    Vela prints a partition summary such as ``CPU operators = 1 (2.6%)``.
    A non-zero count means the model is only partially offloaded, so the
    reported SRAM figure describes the NPU partition alone.
    """
    import re

    match = re.search(r'CPU operators\s*=\s*(\d+)', vela_output)
    return int(match.group(1)) if match else 0


def _parse_vela_sram_bytes(vela_output: str) -> Optional[int]:
    """Parse Vela's total SRAM summary and return bytes, or None if absent."""
    import re

    match = re.search(
        r'Total\s+SRAM\s+used\s*:?\s+([\d,.]+)\s+([A-Za-z]+)',
        vela_output or '',
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    value = float(match.group(1).replace(',', ''))
    unit = match.group(2).upper()
    multipliers = {
        'B': 1,
        'BYTES': 1,
        'KB': 1024,
        'KIB': 1024,
        'MB': 1024 * 1024,
        'MIB': 1024 * 1024,
    }
    multiplier = multipliers.get(unit)
    if multiplier is None:
        return None
    return int(value * multiplier)


def run_vela(model_path: Path, output_dir: Path, vela_config: Dict[str, Any]) -> Tuple[Path, Optional[int]]:
    """
    Run the Vela compiler on a .tflite to produce an NPU optimised .tflite.

    The command line follows the reference flow (generate-model-data-host.py); the device-specific
    values (accelerator and system config, memory mode, tensor allocator, command-stream format) come
    from the device profile (cfg/devices/<name>.conf). The I/O region is always separate.

    vela_config keys (all but timeout come from the device profile and the options):
        config_file         (required) path to the Vela .ini
        accelerator_config, system_config, tensor_allocator, cop_format   (required)
        optimise            'Size' or 'Performance'
        memory_mode         memory mode defined in the .ini
        timeout             seconds after which Vela is stopped (0 or missing: no limit)

    Returns (path_to_vela_tflite, sram_bytes). sram_bytes is the 'Total SRAM
    used' figure from the Vela summary and is informational only; it is None
    when Vela does not print it (e.g. the whole model stays on the CPU).
    """
    config_file = Path(vela_config['config_file'])
    if not config_file.is_file():
        raise RuntimeError(f"Vela configuration file {config_file} does not exist!")

    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove a previous run's output so a Vela run that writes nothing cannot
    # silently reuse it.
    (output_dir / f"{model_path.stem}_vela.tflite").unlink(missing_ok=True)
    (output_dir / f"{model_path.stem}_summary_{vela_config['system_config']}.csv").unlink(missing_ok=True)   # model.json reads it

    cmd = [
        *_vela_launcher(),
        str(model_path),
        *_vela_arguments(vela_config, str(config_file)),
        '--output-dir', str(output_dir),
    ]

    print(f"  Running Vela: {' '.join(cmd)}")

    try:
        vela_result = subprocess.run(cmd, capture_output=True, text=True, check=True,
                                     timeout=vela_config.get('timeout') or None)
        if vela_result.stdout:
            _print_vela_output(vela_result.stdout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Vela did not finish within {vela_config.get('timeout')} s and was stopped "
            "(see --vela-timeout)."
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Vela compilation failed:\n{e.stderr}")
    except FileNotFoundError:
        raise RuntimeError(
            "Vela not found. Install it into the interpreter running this "
            "script with: python -m pip install ethos-u-vela"
        )

    # Save full Vela report for offline analysis
    vela_report_path = output_dir / "vela_report.txt"
    vela_report_path.write_text(vela_result.stdout or "", encoding='utf-8')
    print(f"  Vela report saved: {vela_report_path}")

    # Informational only: nothing is sized from these figures any more.
    vela_sram_bytes = _parse_vela_sram_bytes(vela_result.stdout)
    cpu_ops = _parse_vela_cpu_op_count(vela_result.stdout or '')
    if vela_sram_bytes is not None:
        print(f"  Vela SRAM requirement: {vela_sram_bytes} bytes (from Vela summary)")
    else:
        print("  Note: 'Total SRAM used' not found in Vela output; this is expected "
              "when Vela leaves the entire model on the CPU. See vela_report.txt.")
    if cpu_ops:
        print(f"  Note: Vela left {cpu_ops} operator(s) on the CPU (partial NPU offload).")

    # Vela always writes <model_stem>_vela.tflite. Never pick another
    # *_vela.tflite: the folder is reused across runs, so any other match
    # would be a stale file from an earlier compile.
    vela_output = output_dir / f"{model_path.stem}_vela.tflite"
    if not vela_output.exists():
        raise RuntimeError(
            f"Vela finished but did not write the expected output {vela_output}"
        )

    return vela_output, vela_sram_bytes


# =============================================================================
# model.json: the description of a model folder (docs/model_json/MODEL_JSON.md)
# =============================================================================

MODEL_JSON_NAME = 'model.json'
_TO_KIB = {'B': 1 / 1024, 'KiB': 1.0, 'MiB': 1024.0, 'GiB': 1024.0 * 1024.0}


def _vela_arguments(vela_config: Dict[str, Any], config_name: str) -> List[str]:
    """The options of a Vela call, in the order of the call, without the model and the output folder. config_name: how the .ini is written."""
    return [
        '--accelerator-config', vela_config['accelerator_config'],
        '--optimise', vela_config['optimise'],
        '--config', config_name,
        '--system-config', vela_config['system_config'],
        '--tensor-allocator', vela_config['tensor_allocator'],
        '--memory-mode', vela_config['memory_mode'],
        '--cop-format', vela_config['cop_format'],
        '--separate-io-region',
    ]


def _number(text: Any) -> Optional[float]:
    try:
        value = float(str(text).strip().replace(',', ''))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _whole(value: Optional[float]) -> Optional[int]:
    return None if value is None else int(round(value))


def parse_vela_summary(output_dir: Path, network: str, system_config: str, report_text: str) -> Dict[str, Any]:
    """
    What Vela reported, for model.json (MODEL_JSON.md, section 6). The main source is the csv that Vela writes into its output folder,
    <network>_summary_<system_config>.csv: a header line and one line of values. The text report (vela_report.txt) supplies what the csv does
    not have (the operator counts) and is the fallback for the rest. A value that neither gives is None; nothing is invented.
    Units: core_clock is Hz, inference_time is seconds, arena_cache_size is KiB in the csv; the memory columns are KiB already.
    """
    row: Dict[str, str] = {}
    csv_path = output_dir / f"{network}_summary_{system_config}.csv"
    if csv_path.is_file():
        try:
            with csv_path.open(newline='', encoding='utf-8') as handle:
                row = next(csv.DictReader(handle), None) or {}
        except (OSError, csv.Error, UnicodeDecodeError):
            row = {}

    def column(name: str) -> Optional[float]:
        return _number(row.get(name))

    def text(pattern: str, group: int = 1) -> Optional[str]:
        found = re.search(pattern, report_text or '', re.M)
        return found.group(group) if found else None

    def text_kib(label: str) -> Optional[float]:
        found = re.search(rf'^{label}\s+([\d.]+)\s*(B|KiB|MiB|GiB)', report_text or '', re.M)
        return float(found.group(1)) * _TO_KIB[found.group(2)] if found else None

    def first(*values):
        return next((v for v in values if v is not None), None)

    clock_hz = column('core_clock')
    arena_kib = column('arena_cache_size')
    seconds = column('inference_time')
    cycles_text = _number(text(r'^Total cycles\s+([\d,]+)\s*cycles/batch'))
    time_text = _number(text(r'^Batch Inference time\s+([\d.]+)\s*ms'))
    cpu, npu = text(r'^CPU operators\s*=\s*(\d+)'), text(r'^NPU operators\s*=\s*(\d+)')
    summary = {
        'network': first(row.get('network') or None, text(r'^Network summary for\s+(.+?)\s*$')),
        'accelerator_config': first(row.get('accelerator_configuration') or None, text(r'^Accelerator configuration\s+(\S+)')),
        'system_config': first(row.get('system_config') or None, text(r'^System configuration\s+(\S+)')),
        'memory_mode': first(row.get('memory_mode') or None, text(r'^Memory mode\s+(\S+)')),
        'accelerator_clock_mhz': first(None if clock_hz is None else clock_hz / 1e6, _number(text(r'^Accelerator clock\s+([\d.]+)\s*MHz'))),
        'operators': ({'cpu': int(cpu), 'npu': int(npu)} if cpu is not None and npu is not None else None),
        'memory': {
            'sram_used_kib': first(column('sram_memory_used'), text_kib('Total SRAM used')),
            'dram_used_kib': first(column('dram_memory_used'), text_kib('Total DRAM used')),
            'on_chip_flash_used_kib': first(column('on_chip_flash_memory_used'), text_kib('Total On-chip Flash used')),
            'off_chip_flash_used_kib': first(column('off_chip_flash_memory_used'), text_kib('Total Off-chip Flash used')),
            'arena_cache_size_bytes': None if arena_kib is None else _whole(arena_kib * 1024),
        },
        'estimate': {
            'macs': first(_whole(column('nn_macs')), _whole(_number(text(r'^Neural network macs\s+(\d+)\s*MACs/batch')))),
            'cycles_total': first(_whole(column('cycles_total')), _whole(cycles_text)),
            'inference_time_ms': first(None if seconds is None else seconds * 1000.0, time_text),
            'inferences_per_second': first(column('inferences_per_second'),
                                           _number(text(r'^Batch Inference time\s+[\d.]+\s*ms,\s*([\d.]+)\s*inferences/s'))),
        },
        'report_file': csv_path.name if row else ('vela_report.txt' if (report_text or '').strip() else None),
    }
    return summary


def _vela_version() -> Optional[str]:
    from importlib import metadata
    try:
        return metadata.version('ethos-u-vela')
    except Exception:  # noqa: BLE001
        return None


def _quantization_granularity(model_path: Path) -> Optional[str]:
    """'per-channel' if a tensor of the INT8 model has several scales (the weights usually do), 'per-tensor' if there are scales and none has several, else None."""
    try:
        interpreter = _load_interpreter(model_path, builtin_ref=True)
        per_channel = per_tensor = False
        for detail in interpreter.get_tensor_details():
            scales = (detail.get('quantization_parameters') or {}).get('scales')
            if scales is None or len(scales) == 0:
                continue
            if len(scales) > 1:
                per_channel = True
            else:
                per_tensor = True
        return 'per-channel' if per_channel else ('per-tensor' if per_tensor else None)
    except Exception:  # noqa: BLE001
        return None


def _calibration_facts(args, quantized_by_tool: bool, used: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """What the calibration data was, for model.json: {'dataset': text, 'samples': what the set holds, 'samples_used': what the calibrator got};
    None when the generator did not quantize. `used` is the number that quantize_tflite_model reports; without it (a caller that does not know it)
    it is worked out with the same rule: at most --calib-num samples, DEFAULT_CALIB_SAMPLES_REAL if that is not given."""
    if not quantized_by_tool:
        return None

    def estimate(held: Optional[int]) -> Optional[int]:
        if used is not None or held is None:
            return used
        return min(held, args.calib_num if args.calib_num is not None else DEFAULT_CALIB_SAMPLES_REAL)

    if args.calib_data:
        folder = Path(args.calib_data)
        info = _read_calibration_info(folder)
        if info:
            mode = info.get('mode', 'samples')
            settings = info.get('settings') or {}
            detail = f", values in [{settings['range'][0]:g}, {settings['range'][1]:g}]" if (mode == 'random' and settings.get('range')) else ''
            held = info.get('samples')
            return {'dataset': f"{mode} set made by {(info.get('tool') or {}).get('name', 'mpu_make_calibration_data.py')}{detail}",
                    'samples': held, 'samples_used': estimate(held if isinstance(held, int) else None)}
        files = sorted(folder.glob('*.npy'))
        return {'dataset': f".npy samples of the folder {folder.name}", 'samples': len(files) or None, 'samples_used': estimate(len(files) or None)}
    low, high = getattr(args, 'calib_range', None) or DEFAULT_CALIB_RANGE
    count = args.calib_num if args.calib_num is not None else DEFAULT_CALIB_SAMPLES_RANDOM
    return {'dataset': f"random uniform values in [{low:g}, {high:g}] (no calibration data given)", 'samples': int(count),
            'samples_used': int(used) if used is not None else int(count)}


def _tensor_entries(rows: Optional[List[Dict[str, Any]]], file_name: str) -> Optional[List[Dict[str, Any]]]:
    """The inputs or the outputs of the model for model.json: one entry per tensor, in the order of the file; several of each are several entries."""
    if not rows:
        return None
    entries = []
    for row in rows:
        quantization = row.get('quantization') or {}
        entries.append({
            'name': row.get('name'), 'shape': list(row.get('shape') or []), 'dtype': row.get('dtype'),
            'scale': quantization.get('scale'), 'zero_point': quantization.get('zero_point'),
            'bytes': row.get('bytes'), 'file': file_name, 'offset': row.get('offset'),
        })
    return entries


def _stage(name: Optional[str], file_name: Optional[str], shipped: bool, folder: Path) -> Dict[str, Any]:
    """One stage of 'models': bytes and sha256 only for a file that is in the folder."""
    stage: Dict[str, Any] = {'name': name, 'file': file_name, 'shipped': bool(shipped), 'bytes': None, 'sha256': None}
    path = folder / file_name if file_name else None
    if shipped and path is not None and path.is_file():
        stage['bytes'] = path.stat().st_size
        stage['sha256'] = _sha256(path)
    return stage


def _carry_unknown(new: Any, old: Any) -> Any:
    """Writers keep what they do not know: every key of the old file that the new one does not have stays, at every level. Lists are replaced."""
    if isinstance(new, dict) and isinstance(old, dict):
        for key, value in old.items():
            new[key] = _carry_unknown(new[key], value) if key in new else value
    return new


def write_model_json(folder: Path, document: Dict[str, Any]) -> Path:
    """
    Write model.json into the model folder (MODEL_JSON.md, section 2): the old file is read first; display_name and short_name that a
    person changed stay, fields that this generator does not know stay, everything else is replaced. The file is written atomically
    (a temporary file in the same folder, then a rename): UTF-8, indent 2, a line break at the end.
    """
    path = folder / MODEL_JSON_NAME
    try:
        old = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    except (OSError, ValueError):
        old = None
    if isinstance(old, dict):
        for key in ('display_name', 'short_name'):
            if isinstance(old.get(key), str) and old[key].strip():
                document[key] = old[key]
        document = _carry_unknown(document, old)
    temporary = folder / f".{MODEL_JSON_NAME}.{os.getpid()}.tmp"
    try:
        temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def build_model_json(result: 'CompileResult', args, folder: Path, summary: Dict[str, Any], input_is_float: bool) -> Dict[str, Any]:
    """The content of model.json for a compiled model (see MODEL_JSON.md for every field)."""
    network = summary.get('network') or (result.pre_vela_model.stem if result.pre_vela_model else None)
    vela_version = _vela_version()
    float_stage = (_stage(result.model_path.stem, result.model_path.name, result.float_copy is not None, folder)
                   if input_is_float else _stage(None, None, False, folder))
    if result.quantized_copy is not None:
        quantized_stage = _stage(network, result.quantized_copy.name, True, folder)
    elif result.pre_vela_model is not None and (result.quantized_by_tool or not input_is_float):
        quantized_stage = _stage(network, result.pre_vela_model.name, False, folder)      # left out (--no-quantized-copy): the name only
    else:
        quantized_stage = _stage(None, None, False, folder)
    vela_stage = _stage(network, result.vela_model.name, True, folder)
    vela_stage['vela_version'] = vela_version
    config_name = Path(args.config).name if getattr(args, 'config', None) else None
    profile = args.profile
    options = ' '.join(_vela_arguments({
        'accelerator_config': profile.accelerator_config, 'optimise': args.optimization, 'system_config': profile.system_config,
        'tensor_allocator': profile.tensor_allocator, 'memory_mode': args.memory_mode, 'cop_format': profile.cop_format},
        config_name or ''))
    quantized_by_tool = result.quantized_by_tool
    return {
        'schema_version': 1,
        'display_name': result.model_name,
        'short_name': result.model_name,
        'models': {'float': float_stage, 'quantized': quantized_stage, 'vela': vela_stage},
        'quantization': {
            'method': 'post-training static' if quantized_by_tool else None,
            'tool': (f"TensorFlow {_package_version('tensorflow')} (TFLite Calibrator)" if quantized_by_tool and _package_version('tensorflow') else None),
            'granularity': _quantization_granularity(result.pre_vela_model) if result.pre_vela_model is not None and quantized_stage['file'] else None,
            'calibration': _calibration_facts(args, quantized_by_tool, getattr(result, 'calibration_used', None)),
        },
        'vela': {
            'version': vela_version,
            'options': options,
            'config_file': config_name,
            'accelerator_config': summary.get('accelerator_config'),
            'system_config': summary.get('system_config'),
            'memory_mode': summary.get('memory_mode'),
            'accelerator_clock_mhz': summary.get('accelerator_clock_mhz'),
            'operators': summary.get('operators'),
            'memory': summary.get('memory'),
            'estimate': summary.get('estimate'),
            'report_file': summary.get('report_file'),
        },
        'inputs': _tensor_entries((result.io or {}).get('inputs'), 'all-inputs.bin'),
        'outputs': _tensor_entries((result.io or {}).get('outputs'), 'expected-outputs.bin'),
        'generated': {
            'by': f"{Path(__file__).name} {__version__} (Ruhmi {_ruhmi_version() or 'unknown'})",
            'at': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        },
    }


def _package_version(name: str) -> Optional[str]:
    from importlib import metadata
    try:
        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


# =============================================================================
# Quantization via TensorFlow Lite Calibrator
# =============================================================================

# Quality metrics of the quantization checkpoint. They take lists of output arrays (one array per model output).
# They used to be nested inside run_tflite_quantization_quality_check; the code is unchanged.
def _flatten_outputs(outputs) -> np.ndarray:
    if outputs is None:
        return np.array([], dtype=np.float32)
    chunks = [np.asarray(o, dtype=np.float32).ravel() for o in outputs]
    return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)

def _paired_vectors(float_outputs, quant_outputs) -> Tuple[np.ndarray, np.ndarray]:
    ref = _flatten_outputs(float_outputs)
    got = _flatten_outputs(quant_outputs)
    if ref.size == 0 or got.size == 0:
        return ref, got
    if ref.size != got.size:
        n = min(ref.size, got.size)
        return ref[:n], got[:n]
    return ref, got

def _mse(float_outputs, quant_outputs) -> float:
    ref, got = _paired_vectors(float_outputs, quant_outputs)
    if ref.size == 0 or got.size == 0:
        return float('inf')
    diff = ref - got
    return float(np.mean(diff ** 2))

def _max_abs(float_outputs, quant_outputs) -> float:
    ref, got = _paired_vectors(float_outputs, quant_outputs)
    if ref.size == 0 or got.size == 0:
        return float('inf')
    return float(np.max(np.abs(ref - got)))

def _cosine_similarity(float_outputs, quant_outputs) -> float:
    ref, got = _paired_vectors(float_outputs, quant_outputs)
    if ref.size == 0 or got.size == 0:
        return 0.0
    n_ref = float(np.linalg.norm(ref))
    n_got = float(np.linalg.norm(got))
    if n_ref == 0.0 and n_got == 0.0:
        return 1.0
    if n_ref == 0.0 or n_got == 0.0:
        return 0.0
    cos = float(np.dot(ref, got) / (n_ref * n_got))
    return max(-1.0, min(1.0, cos))

def _psnr_db(float_outputs, quant_outputs) -> float:
    ref, got = _paired_vectors(float_outputs, quant_outputs)
    if ref.size == 0 or got.size == 0:
        return 0.0
    diff = ref - got
    mse = float(np.mean(diff ** 2))
    if mse == 0.0:
        return float('inf')
    peak = float(np.max(np.abs(ref))) if ref.size else 1.0
    if peak == 0.0:
        peak = 1.0
    return 20.0 * np.log10(peak) - 10.0 * np.log10(mse)


def _output_metrics(ref: np.ndarray, got: np.ndarray) -> Dict[str, float]:
    """The four metrics of ONE output: reference (float model) against the dequantized quantized model."""
    return {
        'mse': _mse([ref], [got]),
        'max_abs_error': _max_abs([ref], [got]),
        'cosine_similarity': _cosine_similarity([ref], [got]),
        'psnr_db': _psnr_db([ref], [got]),
    }


def summarize_outputs(per_sample: List[List[Dict[str, float]]], output_info: List[Dict[str, Any]],
                      thresholds: Dict[str, float]) -> List[Dict[str, Any]]:
    """
    One row per output over all evaluated samples: mean cosine, PSNR and MSE, worst (largest) absolute error,
    and whether the output is below the thresholds. per_sample[i][k] are the metrics of output k for sample i.
    The headline numbers of the checkpoint join all outputs into one vector, so a large output can hide a
    bad small one; these rows do not.
    """
    rows: List[Dict[str, Any]] = []
    for position, info in enumerate(output_info):
        series = [sample[position] for sample in per_sample if position < len(sample)]
        if not series:
            continue
        cosine = float(np.mean([m['cosine_similarity'] for m in series]))
        psnr = float(np.mean([m['psnr_db'] for m in series]))
        rows.append({
            'position': position, 'name': info['name'], 'shape': info['shape'],
            'mse': float(np.mean([m['mse'] for m in series])),
            'max_abs_error': float(np.max([m['max_abs_error'] for m in series])),
            'cosine_similarity': cosine, 'psnr_db': psnr,
            'warn_low_quality': bool(cosine < thresholds['cosine_similarity'] or psnr < thresholds['psnr_db']),
        })
    return rows


def format_output_quality(rows: List[Dict[str, Any]], indent: str = '    ') -> List[str]:
    """Lines for the per-output quality table; an output below the thresholds is marked."""
    lines = []
    for row in rows:
        name = row['name'] if len(row['name']) <= 30 else row['name'][:27] + '...'
        mark = '   <-- below the thresholds' if row['warn_low_quality'] else ''
        lines.append(f"{indent}out {row['position']}  {name:<30} {str(row['shape']):<16} "
                     f"Cosine={row['cosine_similarity']:.4f}, PSNR={row['psnr_db']:.2f} dB{mark}")
    return lines


def run_tflite_quantization_quality_check(
    float_model_content: bytes,
    quantized_model_content: bytes,
    representative_dataset_fn,
    output_dir: Path,
    using_random_data: bool,
    thresholds: Optional[Dict[str, float]] = None,
) -> None:
    """
    Run TFLite QuantizationDebugger after quantization and emit warning-only quality checks.

    This function never raises; on any failure it prints a warning and returns.
    """
    try:
        with _quiet_stderr():
            import tensorflow as tf
    except ImportError:
        print("  Warning: TensorFlow not available, skipping quantization quality checkpoint")
        return

    q_thresholds = {
        'cosine_similarity': 0.997,
        'psnr_db': 30.0,
    }
    if thresholds:
        q_thresholds.update(thresholds)

    output_dir.mkdir(parents=True, exist_ok=True)

    def _reshape_to_detail(arr: np.ndarray, detail: Dict[str, Any]) -> np.ndarray:
        target_shape = [int(d) if int(d) > 0 else 1 for d in detail['shape']]
        if list(arr.shape) != target_shape:
            arr = arr.reshape(target_shape)
        return arr

    def _quantize_input_for_detail(arr: np.ndarray, detail: Dict[str, Any]) -> np.ndarray:
        target_dtype = np.dtype(detail['dtype'])
        if np.issubdtype(target_dtype, np.integer):
            scale, zero_point = detail.get('quantization', (0.0, 0))
            if scale is not None and scale != 0:
                q = np.round(arr.astype(np.float32) / float(scale) + float(zero_point))
                info = np.iinfo(target_dtype)
                q = np.clip(q, info.min, info.max)
                return q.astype(target_dtype)
            return arr.astype(target_dtype)
        return arr.astype(target_dtype)

    def _dequantize_output_for_detail(arr: np.ndarray, detail: Dict[str, Any]) -> np.ndarray:
        arr = np.asarray(arr)
        if np.issubdtype(arr.dtype, np.integer):
            scale, zero_point = detail.get('quantization', (0.0, 0))
            if scale is not None and scale != 0:
                return (arr.astype(np.float32) - float(zero_point)) * float(scale)
            return arr.astype(np.float32)
        return arr.astype(np.float32)

    layer_stats_path = output_dir / 'layer_stats.csv'
    debugger_error = None
    try:
        debug_options = tf.lite.experimental.QuantizationDebugOptions(
            model_debug_metrics={
                'mse': _mse,
                'max_abs_error': _max_abs,
                'cosine_similarity': _cosine_similarity,
                'psnr_db': _psnr_db,
            }
        )
        debugger = tf.lite.experimental.QuantizationDebugger(
            quant_debug_model_content=quantized_model_content,
            float_model_content=float_model_content,
            debug_dataset=representative_dataset_fn,
            debug_options=debug_options,
        )
        debugger.run()
        with open(layer_stats_path, 'w', encoding='utf-8') as f:
            debugger.layer_statistics_dump(f)
    except Exception as e:
        debugger_error = str(e)

    try:
        float_interp = tf.lite.Interpreter(model_content=float_model_content)
        quant_interp = tf.lite.Interpreter(model_content=quantized_model_content)
        float_interp.allocate_tensors()
        quant_interp.allocate_tensors()

        float_inputs = float_interp.get_input_details()
        quant_inputs = quant_interp.get_input_details()
        float_outputs = float_interp.get_output_details()
        quant_outputs = quant_interp.get_output_details()

        sample_count = 0
        per_output_vals: List[List[Dict[str, float]]] = []
        mse_vals = []
        max_abs_vals = []
        cos_vals = []
        psnr_vals = []

        for sample in representative_dataset_fn():
            sample_list = list(sample) if isinstance(sample, (list, tuple)) else [sample]
            if len(sample_list) < len(float_inputs):
                continue

            for i, detail in enumerate(float_inputs):
                arr = np.asarray(sample_list[i])
                arr = _reshape_to_detail(arr, detail).astype(np.dtype(detail['dtype']))
                float_interp.set_tensor(detail['index'], arr)

            for i, detail in enumerate(quant_inputs):
                arr = np.asarray(sample_list[i])
                arr = _reshape_to_detail(arr, detail)
                arr = _quantize_input_for_detail(arr, detail)
                quant_interp.set_tensor(detail['index'], arr)

            float_interp.invoke()
            quant_interp.invoke()

            ref_outs = [float_interp.get_tensor(d['index']) for d in float_outputs]
            got_outs = [_dequantize_output_for_detail(quant_interp.get_tensor(d['index']), d) for d in quant_outputs]

            mse_vals.append(_mse(ref_outs, got_outs))
            max_abs_vals.append(_max_abs(ref_outs, got_outs))
            cos_vals.append(_cosine_similarity(ref_outs, got_outs))
            psnr_vals.append(_psnr_db(ref_outs, got_outs))
            per_output_vals.append([_output_metrics(r, g) for r, g in zip(ref_outs, got_outs)])
            sample_count += 1

        if sample_count == 0:
            raise RuntimeError("No samples available for quality checkpoint")

        model_stats = {
            'samples_evaluated': sample_count,
            'mse': float(np.mean(mse_vals)),
            'max_abs_error': float(np.max(max_abs_vals)),
            'cosine_similarity': float(np.mean(cos_vals)),
            'psnr_db': float(np.mean(psnr_vals)),
            'using_random_calibration_data': using_random_data,
            'thresholds': q_thresholds,
            'debugger_layer_stats_csv': str(layer_stats_path) if layer_stats_path.exists() else '',
            'debugger_error': debugger_error or '',
        }

        output_info = [{'name': str(d['name']), 'shape': [int(x) for x in d['shape']]} for d in float_outputs]
        output_rows = summarize_outputs(per_output_vals, output_info, q_thresholds)
        model_stats['outputs'] = output_rows
        model_stats['worst_output'] = (min(output_rows, key=lambda r: (r['cosine_similarity'], r['psnr_db']))['position']
                                       if output_rows else None)
        low_outputs = [r['position'] for r in output_rows if r['warn_low_quality']]

        low_cos = model_stats['cosine_similarity'] < q_thresholds['cosine_similarity']
        low_psnr = model_stats['psnr_db'] < q_thresholds['psnr_db']
        model_stats['warn_low_quality'] = bool(low_cos or low_psnr or low_outputs)

        summary_path = output_dir / 'model_stats.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(model_stats, f, indent=2)

        if layer_stats_path.exists():
            print(f"  Quantization debug report: {layer_stats_path}")
        elif debugger_error:
            print(f"  Note: Layer debug report unavailable: {debugger_error}")

        print(f"  Quantization debug summary: {summary_path}")
        print(
            "  Quantization quality checkpoint: "
            f"Cosine={model_stats['cosine_similarity']:.4f}, "
            f"PSNR={model_stats['psnr_db']:.2f} dB"
        )

        if len(output_rows) > 1:
            print("  Quantization quality per output (the line above joins all outputs into one vector):")
            for line in format_output_quality(output_rows):
                print(line)

        if using_random_data:
            print("  Note: Quality checkpoint used random calibration data")

        if model_stats['warn_low_quality']:
            where = (f" Output(s) {', '.join(str(p) for p in low_outputs)} are below them."
                     if low_outputs and len(output_rows) > 1 else '')
            print_warning(
                "  ⚠️  WARNING: Quantization quality checkpoint is below thresholds "
                f"(cosine<{q_thresholds['cosine_similarity']} or psnr<{q_thresholds['psnr_db']} dB).{where}"
            )

    except Exception as e:
        print(f"  Warning: Quantization quality checkpoint failed: {e}")

def _pick_spread(items: List[Any], count: int) -> List[Any]:
    """
    Return count items spread evenly over the whole list (first and last included), in order.
    A data set sorted by name is often grouped by class, so its first N items could show a
    single class only.
    """
    total = len(items)
    if count >= total:
        return list(items)
    if count <= 1:
        return [items[total // 2]]
    picks = sorted({int(round(i * (total - 1) / (count - 1))) for i in range(count)})
    return [items[i] for i in picks]


def _split_calibration_array(
    data: np.ndarray,
    input_shape: List[int],
    num_samples: int,
    source: Path,
    explicit: bool = True,
) -> List[np.ndarray]:
    """
    Split one numeric .npy array into samples using the model's input shape.

    The array is one sample when it matches the input shape, with or without its
    leading batch dimension of 1; otherwise its first axis must count samples.
    """
    shape = tuple(int(d) for d in input_shape)
    per_sample = {shape}
    if len(shape) > 1 and shape[0] == 1:
        per_sample.add(shape[1:])

    if data.shape in per_sample:
        return [data]
    if data.ndim >= 1 and data.shape[1:] in per_sample:
        available = int(data.shape[0])
        if explicit and 0 < available < num_samples:
            print(f"  Warning: {source.name} holds {available} calibration sample(s); "
                  f"--calib-num {num_samples} requested, using {available}")
        return [data[i] for i in _pick_spread(list(range(available)), num_samples)]

    expected = ' or '.join(str(s) for s in sorted(per_sample, key=len))
    raise ValueError(
        f"Calibration data {source} has shape {data.shape}; expected one sample "
        f"shaped {expected}, or N samples stacked along a new first axis"
    )


def _load_calibration_npy(path: Path, allow_pickle: bool):
    try:
        return np.load(str(path), allow_pickle=allow_pickle)
    except ValueError as exc:
        if allow_pickle:
            raise
        raise ValueError(
            f"Calibration data {path} contains Python objects; a single-input model "
            "needs a numeric array"
        ) from exc


def _load_calibration_samples(
    calib_data_path: Optional[Path],
    num_samples: Optional[int],
    input_shape: Optional[List[int]] = None,
) -> Optional[List]:
    """
    Load explicit calibration samples from a .npy file or directory.

    num_samples: how many to use (--calib-num); None means DEFAULT_CALIB_SAMPLES_REAL. When there
    are more, they are spread evenly over the data set, not the first ones.

    input_shape: the input shape of a single-input model. When given, a .npy
    file is split with it (see _split_calibration_array) and pickled objects
    are refused, since only multi-input models need object arrays.
    """
    explicit = num_samples is not None
    if num_samples is None:
        num_samples = DEFAULT_CALIB_SAMPLES_REAL
    if num_samples < 1:
        raise ValueError("Calibration sample count (--calib-num) must be at least 1")

    if calib_data_path is None:
        return None

    calib_data_path = Path(calib_data_path)
    if not calib_data_path.exists():
        raise ValueError(f"Calibration data path does not exist: {calib_data_path}")

    allow_pickle = input_shape is None

    if calib_data_path.is_dir():
        npy_files = sorted(calib_data_path.glob("*.npy"))
        if not npy_files:
            raise ValueError(
                f"Calibration data directory contains no .npy files: {calib_data_path}"
            )
        chosen = _pick_spread(npy_files, num_samples)
        if len(chosen) < len(npy_files):
            print(f"  Note: {len(chosen)} of {len(npy_files)} calibration files are used, spread evenly "
                  "over the sorted list (--calib-num)")
        elif explicit and len(npy_files) < num_samples:
            print(f"  Warning: {calib_data_path} holds {len(npy_files)} calibration file(s); "
                  f"--calib-num {num_samples} requested, using {len(npy_files)}")
        return [_load_calibration_npy(sample_path, allow_pickle) for sample_path in chosen]

    if not calib_data_path.is_file():
        raise ValueError(f"Calibration data path is not a file or directory: {calib_data_path}")
    if calib_data_path.suffix.lower() != '.npy':
        raise ValueError(f"Calibration data file must use the .npy extension: {calib_data_path}")

    data = _load_calibration_npy(calib_data_path, allow_pickle)
    if isinstance(data, np.ndarray) and data.dtype == object:
        samples = _pick_spread(list(data), num_samples)
    elif input_shape is not None:
        samples = _split_calibration_array(data, input_shape, num_samples, calib_data_path, explicit)
    elif isinstance(data, np.ndarray) and data.ndim > 0 and int(data.shape[0]) >= num_samples:
        samples = [data[i] for i in _pick_spread(list(range(int(data.shape[0]))), num_samples)]
    else:
        samples = [data]

    if not samples:
        raise ValueError(f"Calibration data file contains no samples: {calib_data_path}")
    return samples


def _read_calibration_info(calib_dir: Path) -> Optional[Dict[str, Any]]:
    """The calibration.json that mpu_make_calibration_data.py writes next to its samples, or None."""
    path = calib_dir / 'calibration.json'
    if not path.is_file():
        return None
    try:
        info = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        print(f"  Warning: {path} cannot be read ({exc}); it is ignored")
        return None
    return info if isinstance(info, dict) else None


def _check_calibration_set(info: Dict[str, Any], calib_dir: Path,
                           model_shape: Optional[List[int]], model_sha256: Optional[str] = None) -> bool:
    """
    Say what the calibration set is, refuse one that was made for another input shape, warn when its
    files differ from the hashes recorded when it was made. Returns True for a synthetic (random) set.
    """
    tool = info.get('tool') or {}
    settings = info.get('settings') or {}
    mode = info.get('mode', '?')
    print(f"  Calibration set: {mode}, {info.get('samples', '?')} sample(s), made by "
          f"{tool.get('name', '?')} {tool.get('version', '')}".rstrip())
    if mode == 'images':
        values = settings.get('values') or {}
        what = (f"range {values.get('min')}..{values.get('max')}" if values.get('kind') == 'range'
                else f"mean {values.get('mean')}, std {values.get('std')}")
        print(f"    pictures: resize {settings.get('resize')}, channels {settings.get('channels')}, {what}")
    elif mode == 'random':
        print(f"    random: kind {settings.get('kind')}, range {settings.get('range')}, seed {settings.get('seed')}")

    declared = (info.get('input') or {}).get('shape')
    if declared and model_shape is not None:
        declared = [int(d) for d in declared]
        if declared != list(model_shape):
            raise ValueError(
                f"the calibration set {calib_dir} was made for an input shaped {declared}, "
                f"but the model input is shaped {list(model_shape)}")

    made_for = (info.get('input') or {}).get('model') or {}
    if made_for.get('sha256') and model_sha256 and made_for['sha256'] != model_sha256:
        print(f"  Note: the calibration set was made for the model file {made_for.get('name', '?')} (SHA-256 {made_for['sha256'][:12]}...), "
              f"not for the model that is quantized now ({model_sha256[:12]}...). The input shape is the same, so it is used.")

    coverage = info.get('coverage')
    if isinstance(coverage, dict) and coverage.get('reached') and coverage.get('mapping_range'):
        print(f"    coverage: reached {coverage['reached'][0]:.6g}..{coverage['reached'][1]:.6g} of "
              f"{coverage['mapping_range'][0]:g}..{coverage['mapping_range'][1]:g} ({coverage.get('fraction', 0):.0%})")
        if coverage.get('warning'):
            print_warning(f"  Warning: {coverage['warning']}")

    changed = missing = 0
    for entry in info.get('sample_files') or []:
        sample = calib_dir / str(entry.get('name', ''))
        if not sample.is_file():
            missing += 1
        elif hashlib.sha256(sample.read_bytes()).hexdigest() != entry.get('sha256'):
            changed += 1
    if changed or missing:
        print_warning(f"  Warning: {changed} calibration file(s) differ from calibration.json and "
                      f"{missing} are missing: the set was changed after it was made")

    synthetic = bool(info.get('synthetic'))
    if synthetic:
        print_warning("  Warning: the calibration set is synthetic (random values). The scale of the INT8 "
                      "input comes from its range, and the quality checkpoint below only compares both "
                      "models on this noise.")
    return synthetic


# What the last quantize_tflite_model() did, for model.json: {'samples_used': n}. Cleared by the caller before the call.
_LAST_CALIBRATION: Dict[str, Any] = {}


def quantize_tflite_model(
    model_path: Path,
    output_dir: Path,
    calib_data_path: Optional[Path] = None,
    num_samples: Optional[int] = None,
    calib_range: Optional[Tuple[float, float]] = None,
) -> Path:
    """
    Quantize a FP32 .tflite model to INT8 using TensorFlow Lite calibrator.

    The number of calibration samples that the calibrator got is left in _LAST_CALIBRATION['samples_used'] (the signature stays as it was: a function that
    replaces this one, as the tests do, only leaves the record empty).

    Without calibration data, random values in calib_range (default -1..1) are used. That range
    decides the scale of the INT8 input, and noise says nothing about the activations of real
    data: use real samples (--calib-data) for a model that is meant to be used.
    num_samples: None means DEFAULT_CALIB_SAMPLES_REAL with real data, DEFAULT_CALIB_SAMPLES_RANDOM
    with random values.

    Returns path to quantized .tflite.
    """
    try:
        with _quiet_stderr():
            import tensorflow as tf
            from tensorflow.lite.python.optimize import calibrator
    except ImportError as exc:
        raise RuntimeError(
            f"--quantize needs TensorFlow, which is not usable in this environment ({exc}).\n"
            "Install it with the installer of this tool: ruhmi_mpu.sh --install (an installation made with\n"
            "--minimal leaves TensorFlow out; through the launcher: ruhmi mpuCompiler --install), or use a "
            "pre-quantized INT8 .tflite model."
        )
    
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_path.stem}_int8.tflite"
    
    print("  Quantizing with TensorFlow Lite calibrator...")

    model_content = model_path.read_bytes()
    interp = tf.lite.Interpreter(model_content=model_content)
    interp.allocate_tensors()
    input_details = interp.get_input_details()

    def _normalize_shape(shape):
        return [int(d) if int(d) > 0 else 1 for d in shape]

    def _to_input_batch(sample):
        """Convert a sample into list of input tensors matching model signature."""
        if len(input_details) == 1:
            d = input_details[0]
            target_shape = _normalize_shape(d['shape'])
            target_dtype = d['dtype']
            arr = np.asarray(sample, dtype=target_dtype)
            if list(arr.shape) != target_shape:
                arr = arr.reshape(target_shape)
            return [arr]

        # Multi-input model: expect list/tuple aligned to inputs
        if not isinstance(sample, (list, tuple)) or len(sample) != len(input_details):
            raise RuntimeError(
                "Calibration sample format mismatch for multi-input model. "
                "Expected list/tuple matching model inputs."
            )

        batch = []
        for s, d in zip(sample, input_details):
            target_shape = _normalize_shape(d['shape'])
            target_dtype = d['dtype']
            arr = np.asarray(s, dtype=target_dtype)
            if list(arr.shape) != target_shape:
                arr = arr.reshape(target_shape)
            batch.append(arr)
        return batch

    single_input_shape = (
        _normalize_shape(input_details[0]['shape']) if len(input_details) == 1 else None
    )
    synthetic_set = False
    if calib_data_path is not None and Path(calib_data_path).is_dir():
        calib_info = _read_calibration_info(Path(calib_data_path))
        if calib_info is not None:
            try:
                model_sha256 = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
            except OSError:
                model_sha256 = None
            synthetic_set = _check_calibration_set(calib_info, Path(calib_data_path), single_input_shape, model_sha256)
    calib_samples = _load_calibration_samples(
        calib_data_path, num_samples, input_shape=single_input_shape)
    random_count = num_samples if num_samples is not None else DEFAULT_CALIB_SAMPLES_RANDOM
    low, high = calib_range if calib_range is not None else DEFAULT_CALIB_RANGE
    _LAST_CALIBRATION['samples_used'] = len(calib_samples) if calib_samples is not None else max(1, int(random_count))
    if calib_samples is not None:
        print(f"  Using calibration data: {calib_data_path} ({len(calib_samples)} samples)")
    else:
        print(f"  Warning: No calibration data provided: {random_count} random samples in [{low:g}, {high:g}] "
              "are used.")
        print("    The scale of the INT8 input comes from this range, so real inputs outside it are clipped,")
        print("    and the quality checkpoint below only compares both models on this noise. Use --calib-data")
        print("    with real samples, or --calib-range MIN MAX if you know the range of the real inputs.")

    def representative_dataset():
        if calib_samples is not None:
            for sample in calib_samples:
                yield _to_input_batch(sample)
            return

        # Fallback representative samples
        for _ in range(max(1, random_count)):
            batch = []
            for d in input_details:
                shape = _normalize_shape(d['shape'])
                dtype = d['dtype']
                if np.issubdtype(dtype, np.floating):
                    arr = np.random.uniform(low, high, size=shape).astype(dtype)
                else:
                    arr = np.zeros(shape, dtype=dtype)
                batch.append(arr)
            yield batch

    cal = calibrator.Calibrator(model_content)
    quantized_model = cal.calibrate_and_quantize(
        representative_dataset,
        input_type=tf.int8,
        output_type=tf.int8,
        allow_float=False,
        activations_type=tf.int8,
        bias_type=tf.int32,
        resize_input=True,
        disable_per_channel=False,
    )

    output_path.write_bytes(quantized_model)

    # What the board has to feed: the scale and zero point of the INT8 input decide which real values fit.
    try:
        for index, detail in enumerate(
                tf.lite.Interpreter(model_content=quantized_model).get_input_details()):
            scale, zero_point = detail['quantization']
            if scale:
                info = np.iinfo(detail['dtype'])
                print(f"  INT8 input {index}: scale={scale:.6g}, zero_point={zero_point}: real values from "
                      f"{(info.min - zero_point) * scale:.6g} to {(info.max - zero_point) * scale:.6g} "
                      "are represented, larger magnitudes are clipped")
    except Exception as exc:  # informational only
        print(f"  Note: could not read the INT8 input quantization: {exc}")

    # Post-quantization quality checkpoint (warning-only).
    run_tflite_quantization_quality_check(
        float_model_content=model_content,
        quantized_model_content=quantized_model,
        representative_dataset_fn=representative_dataset,
        output_dir=output_dir / 'quant_debug',
        using_random_data=(calib_samples is None or synthetic_set),
    )
    
    print(f"  Quantized model saved: {output_path}")
    return output_path


# =============================================================================
# Main Flow
# =============================================================================

def _validate_options(args) -> None:
    """Reject option combinations that are inapplicable."""
    invalid = []
    if not getattr(args, 'quantize', False):
        if getattr(args, 'calib_data', ''):
            invalid.append("--calib-data requires --quantize")
        if getattr(args, 'calib_num', None) is not None:
            invalid.append("--calib-num requires --quantize")
        if getattr(args, 'calib_range', None) is not None:
            invalid.append("--calib-range requires --quantize")
    else:
        calib_range = getattr(args, 'calib_range', None)
        if calib_range is not None:
            if getattr(args, 'calib_data', ''):
                invalid.append("--calib-range only applies to the random values used without "
                               "--calib-data; real samples decide the range themselves")
            elif not calib_range[0] < calib_range[1]:
                invalid.append("--calib-range MIN MAX needs MIN < MAX")

    for text in (getattr(args, 'input_range', None) or []):
        try:
            _parse_input_range(text)
        except ValueError as exc:
            invalid.append(f"--input-range {exc}")

    if invalid:
        details = '\n'.join(f"  - {message}" for message in invalid)
        raise ValueError(f"Invalid option(s):\n{details}")


def _describe_interpreter(interpreter) -> Dict[str, Any]:
    """
    The inputs and outputs of a loaded model in the order the test data uses. all-inputs.bin holds the
    input tensors back to back in get_input_details() order and expected-outputs.bin the output tensors
    in get_output_details() order, with no padding between them. For every tensor: its position, tensor
    index, name, shape, dtype, quantization, size in bytes and offset in its file.
    """
    def table(details) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        offset = 0
        for position, detail in enumerate(details):
            shape = [int(dim) if int(dim) > 0 else 1 for dim in detail['shape']]   # unknown dimension: 1
            dtype = np.dtype(detail['dtype'])
            size = int(np.prod(shape)) * dtype.itemsize
            scale, zero_point = detail.get('quantization', (0.0, 0))
            rows.append({
                'position': position, 'index': int(detail['index']), 'name': str(detail['name']),
                'shape': shape, 'dtype': str(dtype),
                'quantization': ({'scale': float(scale), 'zero_point': int(zero_point)} if scale else None),
                'bytes': size, 'offset': offset,
            })
            offset += size
        return rows

    inputs = table(interpreter.get_input_details())
    outputs = table(interpreter.get_output_details())
    return {
        'inputs': inputs, 'outputs': outputs,
        'all_inputs_bytes': sum(r['bytes'] for r in inputs),
        'expected_outputs_bytes': sum(r['bytes'] for r in outputs),
    }


def describe_model_io(model_path: Path) -> Dict[str, Any]:
    """Inputs and outputs of the model in model_path (see _describe_interpreter)."""
    return _describe_interpreter(_load_interpreter(model_path, builtin_ref=True))


def format_io_table(io: Dict[str, Any], indent: str = '  ') -> List[str]:
    """Lines that show the inputs and outputs and where they sit in the .bin files."""
    lines = [f"{indent}all-inputs.bin: {io['all_inputs_bytes']} bytes, input tensors back to back in this order",
             f"{indent}expected-outputs.bin: {io['expected_outputs_bytes']} bytes, output tensors back to back in this order"]
    for kind, label in (('inputs', 'in '), ('outputs', 'out')):
        for row in io[kind]:
            quant = (f"scale {row['quantization']['scale']:.6g}, zero_point {row['quantization']['zero_point']}"
                     if row['quantization'] else 'not quantized')
            name = row['name'] if len(row['name']) <= 38 else row['name'][:35] + '...'
            lines.append(f"{indent}{label} {row['position']}  {name:<38} {str(row['shape']):<18} {row['dtype']:<8} "
                         f"{row['bytes']:>9} B @ {row['offset']:<9} {quant}")
    return lines


def _parse_input_range(text: str) -> Tuple[str, float, float]:
    """
    One --input-range value, KEY=MIN:MAX. KEY is the position of the input (0, 1, ...) or its tensor name;
    a name may contain a colon (the part before the last '=' is the key).
    """
    key, equals, rest = text.rpartition('=')
    low_text, colon, high_text = rest.partition(':')
    if not equals or not colon or not key.strip():
        raise ValueError(f"'{text}' is not KEY=MIN:MAX (KEY: position or name of an input, e.g. 0=-1:1)")
    try:
        low, high = float(low_text), float(high_text)
    except ValueError:
        raise ValueError(f"'{text}': MIN and MAX must be numbers") from None
    if not (np.isfinite(low) and np.isfinite(high) and low <= high):
        raise ValueError(f"'{text}': MIN and MAX must be finite with MIN <= MAX")
    return key.strip(), low, high


def _input_range_for(ranges: List[Tuple[str, float, float]], position: int, name: str):
    """The (key, MIN, MAX) of --input-range that names this input (by position, name, or name without ':0'), or None."""
    for spec in ranges:
        if spec[0] in (str(position), name, name.split(':')[0]):
            return spec
    return None


# Integer inputs that are usually indices, lengths or masks (int32, int64): a value over the whole range would be
# invalid, so the default is 0..1 and the run says so. 8 and 16 bit integers are activations: the whole range.
_WIDE_INTEGERS = (np.dtype('int32'), np.dtype('int64'), np.dtype('uint32'), np.dtype('uint64'))


def make_random_input(dtype, shape: List[int], value_range: Optional[Tuple[float, float]] = None):
    """
    Random test input for one tensor. Returns (array, (low, high) used, note or None).

    int8, uint8 and float32 without a range give exactly the data they always gave (same calls of the random
    generator), so existing seeds still reproduce the same files. New: float16, float64, int16, uint16, int32,
    int64, ... and bool. value_range is the --input-range of this input: integers inclusive, floats [low, high).
    """
    dtype = np.dtype(dtype)
    if dtype == np.dtype(bool):
        if value_range is not None:
            raise ValueError("a bool input takes no range")
        return np.random.randint(0, 2, size=shape).astype(bool), (False, True), None
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        note = None
        if value_range is None:
            if dtype in _WIDE_INTEGERS:
                low, high = 0, 1
                note = f"{dtype} input: random values in [0, 1] (valid as a mask or index; --input-range changes it)"
            else:
                low, high = int(info.min), int(info.max)
        else:
            low, high = value_range
            if low != int(low) or high != int(high):
                raise ValueError(f"the range of a {dtype} input must be whole numbers, got {low}:{high}")
            low, high = int(low), int(high)
            if low < info.min or high > info.max:
                raise ValueError(f"the range {low}:{high} does not fit {dtype} ({info.min}:{info.max})")
        return np.random.randint(low=low, high=high + 1, size=shape, dtype=str(dtype)), (low, high), note
    if dtype in (np.dtype('float16'), np.dtype('float32'), np.dtype('float64')):
        if value_range is None:
            return np.random.random(size=shape).astype(dtype), (0.0, 1.0), None
        low, high = value_range
        if max(abs(low), abs(high)) > float(np.finfo(dtype).max):
            raise ValueError(f"the range {low}:{high} does not fit {dtype}")
        return (low + np.random.random(size=shape) * (high - low)).astype(dtype), (low, high), None
    raise ValueError(f"Unsupported input data type ({dtype})")


def check_model_runs(model_path: Path) -> None:
    """
    Run an INT8 model once with TensorFlow Lite. The quantizer of TensorFlow can write a model that TensorFlow Lite itself refuses (for example a
    PADV2 with a float constant on an INT8 input, as in ShuffleNetV2 or NanoDet); Vela would still accept it, and the run would end as a success
    with a model that cannot be run. Raises RuntimeError with the reason.
    """
    try:
        interpreter = _load_interpreter(model_path, builtin_ref=True)
        interpreter.allocate_tensors()
        for detail in interpreter.get_input_details():
            interpreter.set_tensor(detail['index'], np.zeros([int(d) if int(d) > 0 else 1 for d in detail['shape']], dtype=detail['dtype']))
        interpreter.invoke()
    except Exception as exc:  # noqa: BLE001
        reason = ' '.join(str(exc).split())
        hint = ""
        if 'pad' in reason.lower():
            hint = (" A PADV2 operator whose constant stays float on an INT8 input is the known case (seen in ShuffleNetV2 and NanoDet): "
                    "use a model that pads with PAD (zero), or quantize it with the tool of the framework it came from.")
        raise RuntimeError(
            f"the INT8 model {model_path.name} cannot be run by TensorFlow Lite, so it would be of no use on the board even though Vela may accept it: "
            f"{reason}. This is usually a limit of the quantizer, not of your calibration data.{hint}") from exc


def generate_model_test_data(model_name: str, model_path: Path, model_deploy_dir: Path,
                             vela_model_file: str,
                             io_info: Optional[Dict[str, Any]] = None,
                             input_ranges: Optional[List[str]] = None) -> Dict[str, str]:
    """
    Generate the model test data (inputs/outputs) and the entry for the
    configuration YAML. Same behaviour as the reference flow.

    The input is random data for every input tensor, written back to back into
    all-inputs.bin. The expected output is produced by running the same data
    through the reference interpreter (BUILTIN_REF) on the model that went into
    Vela, i.e. NOT the Vela output (it contains the Ethos-U custom operator).

    Args:
        model_name: Name of the model (without .tflite); also the directory name.
        model_path: Model that was given to Vela (original or quantized).
        model_deploy_dir: Directory that receives the .bin files.
        vela_model_file: File name Vela wrote for this model.
        io_info: when given, receives the description of the inputs and outputs (see
            _describe_interpreter); it goes into manifest.json, not into config.yaml.
        input_ranges: the --input-range values (KEY=MIN:MAX): the range of the random values of an input.

    Returns:
        The model entry for config.yaml.
    """
    interpreter = _load_interpreter(model_path, builtin_ref=True)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    io = _describe_interpreter(interpreter)
    if io_info is not None:
        io_info.update(io)

    input_file_path = model_deploy_dir / "all-inputs.bin"
    parsed_ranges = [_parse_input_range(text) for text in (input_ranges or [])]
    used_keys = set()
    notes: List[str] = []

    with open(input_file_path, 'wb') as f:
        for position, input_detail in enumerate(input_details):
            shape = input_detail['shape'].tolist()
            dtype = input_detail['dtype']
            name = str(input_detail['name'])

            # Generate randomized input
            spec = _input_range_for(parsed_ranges, position, name)
            if spec is not None:
                used_keys.add(spec[0])
            input_data, used_range, note = make_random_input(dtype, shape, (spec[1], spec[2]) if spec else None)
            io['inputs'][position]['random_range'] = [float(used_range[0]), float(used_range[1])]
            if note:
                notes.append(f"Note: input {position} '{name}' is a {note}")

            # Write input tensor into input file
            f.write(input_data.tobytes())

            interpreter.set_tensor(input_detail['index'], input_data)

    for key in sorted({spec[0] for spec in parsed_ranges} - used_keys):
        print_warning(f"  Warning: --input-range '{key}' matches no input of this model")
    for note in notes:
        print(f"  {note}")
    print(f"  Input data for all tensors has been saved to: {input_file_path}")

    # Run inference and save expected output to the model directory
    interpreter.invoke()

    output_file = model_deploy_dir / "expected-outputs.bin"

    with open(output_file, 'wb') as f:
        for output_tensor in interpreter.get_output_details():
            output_data = interpreter.get_tensor(output_tensor['index'])
            f.write(output_data.tobytes())

    print(f"  Expected output data for all tensors has been saved to: {output_file}")
    print("  Model inputs and outputs (their place in the two files):")
    for line in format_io_table(io, indent='    '):
        print(line)
    for path, expected in ((input_file_path, io['all_inputs_bytes']), (output_file, io['expected_outputs_bytes'])):
        if path.stat().st_size != expected:
            print_warning(f"  Warning: {path.name} has {path.stat().st_size} bytes, the table above says {expected}")

    return {
        'name': model_name,
        'data_directory': f"{model_name}/",
        'model_file': vela_model_file,
        'input_file': "all-inputs.bin",
    }


def process_model(
    model_path: Path,
    deploy_dir: Path,
    work_dir: Path,
    args,
) -> CompileResult:
    """
    Main flow for one model: optional INT8 quantization, Vela compilation for
    the Ethos-U55 and test data generation (reference flow).

    deploy_dir  <output_dir>/<model>: Vela output, all-inputs.bin and
                expected-outputs.bin, and a copy of the INT8 model that
                --quantize made (<model>_int8.tflite). This is what is copied to the board.
    work_dir    <output_dir>_work/<model>: intermediates that are not needed on
                the board (the quantized model and its quality statistics,
                optional reference copy).
    """
    result = CompileResult(
        model_name=model_path.stem,
        model_path=model_path,
        output_dir=deploy_dir
    )
    result.seed = _model_seed(RANDOM_SEED, result.model_name)
    _seed_everything(result.seed)

    print(f"\n{'='*60}")
    profile = _profile_of(args)
    print(f"Compiling (Vela / {profile.npu}): {model_path.name}")
    print(f"{'='*60}")

    try:
        _validate_options(args)
        model_format = get_model_format(model_path)

        is_quantized = is_model_quantized(model_path)
        use_quantize = args.quantize

        print(f"  Format: {model_format}")
        print(f"  Quantized: {is_quantized}")
        print(f"  Target: NPU ({profile.npu}, device {profile.name})")

        deploy_dir.mkdir(parents=True, exist_ok=True)
        # The model folder is reused across runs. A copy of an INT8 model from an earlier run (the name that this tool
        # writes) would no longer belong to the Vela model of this run, so it goes; this run writes its own if it quantizes.
        (deploy_dir / f"{model_path.stem}_int8.tflite").unlink(missing_ok=True)
        stale_input = deploy_dir / model_path.name                 # a copy of the input model from an earlier run (--ship-float, or an INT8 model)
        if stale_input.exists() and not (model_path.exists() and stale_input.samefile(model_path)):
            stale_input.unlink()
        # Only this model's intermediates are cleared, never the whole work root.
        if work_dir.exists():
            shutil.rmtree(work_dir)

        # Optional copy of the original input model for traceability and
        # post-build metrics tooling (e.g. MAC counting from FlatBuffer).
        if args.keep_reference:
            ref_dir = work_dir / "reference"
            ref_dir.mkdir(parents=True, exist_ok=True)
            ref_model_path = ref_dir / model_path.name
            try:
                shutil.copy2(model_path, ref_model_path)
                print(f"  Reference model saved: {ref_model_path}")
            except Exception as e:
                print(f"  Warning: Could not save reference model copy: {e}")

        # Quantize if needed
        active_model_path = model_path
        calibration_report: Dict[str, Any] = {}

        checked_runs = False
        input_is_float = not is_quantized                          # the model that was given: floating point or INT8
        if use_quantize and not is_quantized:
            print("  Quantizing FP32 model to INT8...")
            qtz_dir = work_dir / "quantization"
            calib_path = Path(args.calib_data) if args.calib_data else None
            _LAST_CALIBRATION.clear()
            active_model_path = quantize_tflite_model(
                model_path, qtz_dir, calib_path, args.calib_num,
                getattr(args, 'calib_range', None)
            )
            calibration_report = dict(_LAST_CALIBRATION)
            is_quantized = True
            check_model_runs(active_model_path)                      # before anything is copied or compiled
            checked_runs = True
            if getattr(args, 'quantized_copy', True):
                # next to the Vela model: the folder that goes to the board then says which INT8 model the Vela model was made from
                result.quantized_copy = deploy_dir / active_model_path.name
                shutil.copy2(active_model_path, result.quantized_copy)
                print(f"  Quantized model also copied to: {result.quantized_copy}")

        if not is_quantized:
            print_warning("  \u26a0\ufe0f  WARNING: Model is not fully quantized for Ethos-U acceleration.")
            print("           Vela will keep non-quantized operators on the CPU; NPU acceleration")
            print("           may be partial or zero. Use --quantize for Ethos-U execution.")

        if is_quantized and not checked_runs:
            check_model_runs(active_model_path)                      # a quantized model that was given (INT8 or W8A16): the same test, before Vela
            if getattr(args, 'quantized_copy', True):
                result.quantized_copy = deploy_dir / model_path.name        # the stages of model.json are then all in the folder
                shutil.copy2(model_path, result.quantized_copy)
                print(f"  Quantized input model also copied to: {result.quantized_copy}")          # INT8, or W8A16: the model that was given
        if input_is_float and getattr(args, 'ship_float', False):
            result.float_copy = deploy_dir / model_path.name
            shutil.copy2(model_path, result.float_copy)
            print(f"  Floating point model also copied to: {result.float_copy}")
        # The model that goes into Vela. The reference interpreter runs this
        # one, since the Vela output contains the Ethos-U custom operator.
        pre_vela_model_path = active_model_path

        # Vela writes straight into the model directory, as in the reference flow.
        print(f"  Compiling with Vela for {profile.npu}...")
        vela_config = {
            'config_file': args.config,
            'accelerator_config': profile.accelerator_config,
            'system_config': profile.system_config,
            'tensor_allocator': profile.tensor_allocator,
            'cop_format': profile.cop_format,
            'memory_mode': args.memory_mode,
            'optimise': args.optimization,
            'timeout': getattr(args, 'vela_timeout', 0),
        }
        result.pre_vela_model = pre_vela_model_path
        result.quantized_by_tool = pre_vela_model_path != model_path
        result.calibration_used = calibration_report.get('samples_used') if result.quantized_by_tool else None
        vela_model_path, result.vela_sram_bytes = run_vela(pre_vela_model_path, deploy_dir, vela_config)
        result.vela_model = vela_model_path
        print(f"  Vela model: {vela_model_path}")
        print("  \u2705 Compilation complete")

        print("  Generating model test data...")
        result.io = {}
        result.config_entry = generate_model_test_data(
            result.model_name, pre_vela_model_path, deploy_dir, vela_model_path.name, io_info=result.io,
            input_ranges=getattr(args, 'input_range', None)
        )

        if getattr(args, 'model_json', True):
            try:                                                      # a description never fails the compilation
                report_path = deploy_dir / 'vela_report.txt'
                report_text = report_path.read_text(encoding='utf-8', errors='replace') if report_path.is_file() else ''
                summary = parse_vela_summary(deploy_dir, pre_vela_model_path.stem, profile.system_config, report_text)
                result.model_json = write_model_json(deploy_dir, build_model_json(result, args, deploy_dir, summary, input_is_float))
                print(f"  model.json written: {result.model_json}")
            except Exception as exc:  # noqa: BLE001
                print_warning(f"  Warning: model.json was not written: {exc}")

        result.status = Status.SUCCESS
        print("  SUCCESS")

    except ValueError as e:
        result.status = Status.ERROR_DEPLOY
        result.last_error = str(e)
        print(f"  VALIDATION ERROR: {e}")
    except RuntimeError as e:
        result.status = Status.ERROR_DEPLOY
        result.last_error = str(e)
        print(f"  ERROR: {e}")
    except Exception as e:
        result.status = Status.ERROR_DEPLOY
        result.last_error = str(e)
        print(f"  ERROR: {e}")

    if result.status != Status.SUCCESS:
        result.failed_dir = _set_aside_failed(deploy_dir, work_dir)
        if result.failed_dir is not None:
            print(f"  Partial files of the failed model were moved out of the output "
                  f"folder to: {result.failed_dir}")

    return result


def _set_aside_failed(deploy_dir: Path, work_dir: Path) -> Optional[Path]:
    """
    Move the partial output of a failed model out of the directory that is
    copied to the board. It is kept in the work directory for analysis.
    """
    if not deploy_dir.exists():
        return None
    target = work_dir / "failed"
    try:
        if target.exists():
            shutil.rmtree(target)
        work_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(deploy_dir), str(target))
    except OSError as e:
        print_warning(f"  Warning: could not move the partial output {deploy_dir} away: {e}")
        return None
    return target


def write_config_yaml(output_dir: Path, results: List[CompileResult]) -> Path:
    """Write <output_dir>/config.yaml with one entry per successfully processed model."""
    import yaml

    entries = [r.config_entry for r in results
               if r.status == Status.SUCCESS and r.config_entry]
    config_yaml_path = output_dir / "config.yaml"
    with open(config_yaml_path, 'w') as f:
        yaml.dump({'models': entries}, f, default_flow_style=False, sort_keys=False)
    return config_yaml_path


# =============================================================================
# Run log and manifest
# =============================================================================

_ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


class _Tee:
    """Write to the console and to a log file; colors are removed in the file."""

    def __init__(self, stream, log_file):
        self._stream = stream
        self._log = log_file

    def write(self, data):
        self._stream.write(data)
        self._log.write(_ANSI_RE.sub('', data))
        return len(data)

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextlib.contextmanager
def tee_output(log_path: Path):
    """Copy everything printed inside the block into log_path."""
    original_out, original_err = sys.stdout, sys.stderr
    with open(log_path, 'w', encoding='utf-8') as log_file:
        sys.stdout = _Tee(original_out, log_file)
        sys.stderr = _Tee(original_err, log_file)
        try:
            yield log_path
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = original_out, original_err


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _file_entry(path: Path, base: Path) -> Dict[str, Any]:
    return {
        'path': path.relative_to(base).as_posix(),
        'size': path.stat().st_size,
        'sha256': _sha256(path),
    }


def _package_versions() -> Dict[str, str]:
    """Versions of the packages that influence the generated data."""
    from importlib import metadata
    versions = {}
    for name in ('ethos-u-vela', 'numpy', 'PyYAML', 'tflite-runtime-nightly',
                 'tflite-runtime', 'tensorflow', 'junitparser'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def write_manifest(output_dir: Path, results: List[CompileResult], args,
                   config_yaml_path: Path) -> Path:
    """
    Write <output_dir>/manifest.json: which tool, packages, settings and input
    models produced the data, and the SHA-256 of every generated file.
    """
    models = []
    for r in results:
        entry: Dict[str, Any] = {
            'name': r.model_name,
            'status': 'success' if r.status == Status.SUCCESS else 'error',
            'error': r.last_error or None,
            'source_model': {'path': str(r.model_path), 'sha256': _sha256(r.model_path)},
            'quantized_by_tool': r.quantized_by_tool,
            'random_seed': r.seed,
            'partial_files_kept_in': str(r.failed_dir) if r.failed_dir else None,
        }
        if r.pre_vela_model is not None and r.pre_vela_model.is_file():
            entry['model_given_to_vela'] = {
                'path': str(r.pre_vela_model), 'sha256': _sha256(r.pre_vela_model)}
        entry['vela_model_file'] = r.vela_model.name if r.vela_model else None
        if r.quantized_copy is not None and r.quantized_copy.is_file():
            entry['quantized_model_file'] = r.quantized_copy.name
        if r.model_json is not None and r.model_json.is_file():
            entry['model_json'] = r.model_json.name
        if r.io:
            entry['io'] = r.io
        entry['vela_sram_bytes'] = r.vela_sram_bytes
        entry['files'] = ([_file_entry(f, output_dir)
                           for f in sorted(r.output_dir.rglob('*')) if f.is_file()]
                          if r.output_dir.is_dir() else [])
        models.append(entry)

    config_file = Path(args.config)
    profile = _profile_of(args)
    manifest = {
        'tool': {'name': Path(__file__).name, 'version': __version__, 'ruhmi_version': _ruhmi_version(), 'build': _ruhmi_build()},
        'created_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'command_line': list(sys.argv),
        'host': {
            'python': platform.python_version(),
            'platform': platform.platform(),
            'interpreter_backend': INTERPRETER_BACKEND,
        },
        'packages': _package_versions(),
        'device': {
            'name': profile.name,
            'description': profile.description,
            'profile_file': str(profile.profile_file),
            'profile_sha256': _sha256(profile.profile_file),
        },
        'vela': {
            'config_file': str(config_file),
            'config_sha256': _sha256(config_file) if config_file.is_file() else None,
            'accelerator_config': profile.accelerator_config,
            'system_config': profile.system_config,
            'memory_mode': args.memory_mode,
            'optimise': args.optimization,
            'tensor_allocator': profile.tensor_allocator,
            'cop_format': profile.cop_format,
        },
        'settings': {
            'quantize': bool(args.quantize),
            'calib_data': args.calib_data or None,
            'calib_num': args.calib_num,
            'calib_range': list(args.calib_range) if getattr(args, 'calib_range', None) else None,
            'input_ranges': list(args.input_range) if getattr(args, 'input_range', None) else None,
            'quantized_copy': bool(getattr(args, 'quantized_copy', True)),
            'model_json': bool(getattr(args, 'model_json', True)),
            'ship_float': bool(getattr(args, 'ship_float', False)),
            'random_seed': RANDOM_SEED,
            'seed_mode': SEED_MODE,
            'vela_timeout_seconds': getattr(args, 'vela_timeout', 0) or None,
        },
        'config_yaml': _file_entry(config_yaml_path, output_dir),
        'models': models,
    }
    manifest_path = output_dir / 'manifest.json'
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    return manifest_path


# =============================================================================
# JUnit XML Output
# =============================================================================

def write_junit_xml(results: List[CompileResult], output_path: Path):
    """Write JUnit XML report."""
    try:
        from junitparser import TestCase, TestSuite, JUnitXml, Error
    except ImportError:
        print("Warning: junitparser not installed, skipping XML output")
        return
    
    suite = TestSuite(output_path.stem)
    
    for result in results:
        # Use the model folder name as case name so report consumers can match
        # it directly to the deploy folder.
        case_name = result.output_dir.name + result.model_path.suffix
        test_case = TestCase(case_name)
        if result.status != Status.SUCCESS:
            test_case.result = [Error(result.last_error, result.status.name)]
        suite.add_testcase(test_case)
    
    xml = JUnitXml()
    xml.add_testsuite(suite)
    xml.write(str(output_path))
    print(f"JUnit XML written to: {output_path}")


# =============================================================================
# YAML Configuration Loading
# =============================================================================

YAML_CONFIG_KEYS = frozenset({
    'model_path', 'output_dir', 'quantize',
    'device', 'calib_data', 'calib_num', 'calib_range', 'input_ranges', 'memory_mode',
    'optimization', 'config', 'host_evaluate', 'keep_reference', 'quantized_copy', 'model_json', 'ship_float', 'result',
    'seed', 'force', 'vela_timeout',
    # Optional; only 'npu' is valid (kept so older files still load).
    'target',
})

def _parse_yaml_strings(value: Any, field_name: str) -> Optional[List[str]]:
    """A YAML list of strings (for example input_ranges: ["0=-1:1", "ids=0:100"]), or None."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or any(not isinstance(v, str) for v in value):
        raise ValueError(f"{field_name} must be a list of strings")
    return list(value)


def _parse_yaml_range(value: Any) -> Optional[Tuple[float, float]]:
    """calib_range from a YAML file: None, or a list of two numbers [MIN, MAX]."""
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)):
        raise ValueError("calib_range must be a list of two numbers: [MIN, MAX]")
    return float(value[0]), float(value[1])


def _parse_yaml_bool(value, field_name: str) -> bool:
    """Parse YAML bool values with support for common string/int representations."""
    if isinstance(value, bool):
        return value

    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        print(f"Error: '{field_name}' must be a boolean (true/false), got integer: {value}")
        sys.exit(1)

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ('true', 'yes', 'y', 'on', '1'):
            return True
        if normalized in ('false', 'no', 'n', 'off', '0'):
            return False
        print(f"Error: '{field_name}' must be a boolean, got string: '{value}'")
        sys.exit(1)

    print(f"Error: '{field_name}' must be a boolean, got type: {type(value).__name__}")
    sys.exit(1)


def load_config(config_path: str) -> Namespace:
    """
    Load compile configuration from a YAML file and return an args-compatible Namespace.

    Expected YAML structure:
        model_path: /path/to/model.tflite
        output_dir: /path/to/output
        target: npu          # optional; only 'npu' is accepted
        device: rzg3e         # optional; the target device (cfg/devices/<name>.conf), default rzg3e
        config: /path/to/vela.ini   # optional; default: the Vela .ini of the device
        quantize: false
        calib_data: ''
        calib_num: 100        # optional; default 100 with calib_data, 5 without
        calib_range: [-1, 1]  # optional; range of the random values used without calib_data
        input_ranges: ["0=-1:1", "ids=0:100"]   # optional; range of the random test values of an input
        memory_mode: Dedicated_Sram
        optimization: Size
        host_evaluate: false # no-op; every model is invoked on the host anyway
        keep_reference: false # keep a copy of the input model in <output_dir>_work
        quantized_copy: true  # the INT8 model is copied next to the Vela model (false: only in <output_dir>_work)
        model_json: true      # write model.json into the folder of each model (false: do not)
        ship_float: false     # with a floating point model: copy it into the model folder too
        seed: 42              # integer, or 'random' (the seed used is recorded in manifest.json)
        force: false          # allow moving an existing output directory that is not a previous output
        vela_timeout: 0       # seconds, 0 = no limit
        result: ''
    """
    try:
        import yaml
    except ImportError:
        print("Error: PyYAML is not installed. Install it with: pip install pyyaml")
        sys.exit(1)

    config_file = Path(config_path)
    if not config_file.exists():
        print(f"Error: Config file does not exist: {config_file}")
        sys.exit(1)

    with open(config_file, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        print("Error: Config file is empty.")
        sys.exit(1)

    # Keys this script never reads (e.g. typos) would otherwise be dropped
    # without notice.
    unknown_keys = sorted(str(k) for k in cfg if k not in YAML_CONFIG_KEYS)
    if unknown_keys:
        print_warning(f"Warning: ignoring unknown key(s) in {config_file.name}: "
                      f"{', '.join(unknown_keys)}")

    # -------------------------------------------------------------------------
    # Validate required fields
    # -------------------------------------------------------------------------
    if 'model_path' not in cfg:
        print("Error: 'model_path' is required in the config file.")
        sys.exit(1)
    if 'output_dir' not in cfg:
        print("Error: 'output_dir' is required in the config file.")
        sys.exit(1)

    # The target is always the NPU; a stale 'target: cpu' must not be ignored.
    target = str(cfg.get('target', 'npu')).lower()
    if target != 'npu':
        print(f"Error: 'target: {target}' is not supported; the only target is 'npu'.")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Validate choice fields
    # -------------------------------------------------------------------------
    try:
        profile = load_device_profile(str(cfg.get('device', DEFAULT_DEVICE)))
    except ValueError as exc:
        print(f"Error: 'device': {exc}")
        sys.exit(1)

    memory_mode = cfg.get('memory_mode', profile.default_memory_mode)
    if memory_mode not in profile.memory_modes:
        print(f"Error: 'memory_mode' must be one of {', '.join(profile.memory_modes)} for device {profile.name}, got: '{memory_mode}'")
        sys.exit(1)

    optimization = cfg.get('optimization', profile.optimization)
    if optimization not in VELA_OPTIMIZATIONS:
        print(f"Error: 'optimization' must be 'Performance' or 'Size', got: '{optimization}'")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Build Namespace that mirrors the argparse output
    # -------------------------------------------------------------------------
    args = Namespace(
        model_path=str(cfg['model_path']),
        output_dir=str(cfg['output_dir']),
        # quantization
        quantize=_parse_yaml_bool(cfg.get('quantize', False), 'quantize'),
        # calibration
        calib_data=str(cfg.get('calib_data', '')),
        calib_num=int(cfg['calib_num']) if cfg.get('calib_num') is not None else None,
        calib_range=_parse_yaml_range(cfg.get('calib_range')),
        input_range=_parse_yaml_strings(cfg.get('input_ranges'), 'input_ranges'),
        # Vela configuration
        memory_mode=memory_mode,
        optimization=optimization,
        config=str(cfg.get('config', profile.vela_ini)),
        device=profile.name,
        profile=profile,
        # evaluation
        host_evaluate=_parse_yaml_bool(cfg.get('host_evaluate', False), 'host_evaluate'),
        keep_reference=_parse_yaml_bool(cfg.get('keep_reference', False), 'keep_reference'),
        quantized_copy=_parse_yaml_bool(cfg.get('quantized_copy', True), 'quantized_copy'),
        model_json=_parse_yaml_bool(cfg.get('model_json', True), 'model_json'),
        ship_float=_parse_yaml_bool(cfg.get('ship_float', False), 'ship_float'),
        seed=str(cfg.get('seed', DEFAULT_SEED)),
        force=_parse_yaml_bool(cfg.get('force', False), 'force'),
        vela_timeout=float(cfg.get('vela_timeout', 0)),
        # output
        result=str(cfg.get('result', '')),
    )

    return args


# =============================================================================
# CLI Argument Parser
# =============================================================================

# The calls that the help shows: (arguments, what it does, common). ONE list: the examples at the end of -h are all of them, --list shows
# the common ones. tests/test_help.py parses every entry with the real parser, so a renamed option cannot leave a wrong example behind.
EXAMPLES: List[Tuple[List[str], str, bool]] = [
    (['model_int8.tflite', 'out'], 'compile one INT8 model', True),
    (['./models', 'out'], 'compile every .tflite file of a folder', True),
    (['--describe', 'model_int8.tflite'], 'inputs and outputs of a model, nothing is written', True),
    (['--quantize', '--calib-range', '0', '255', 'model_fp32.tflite', 'out'],
     'float model: quantize it first, with random calibration data in the range of its input (needs TensorFlow)', True),
    (['--quantize', '--calib-data', './calib', 'model_fp32.tflite', 'out'],
     'float model with calibration data (up to 100 samples, made by mpu_make_calibration_data.py)', True),
    (['--input-range', 'ids=0:100', 'model.tflite', 'out'], 'range of the random test values of one input (by name or position)', True),
    (['config.yaml'], 'the same options from a YAML file', True),
    (['--optimization', 'Performance', 'model_int8.tflite', 'out_perf'], 'Vela optimization for speed (default: Size)', False),
    (['--seed', 'random', '--result', 'report.xml', './models', 'out'], 'a new seed on every run, and a JUnit report (--result needs junitparser)', False),
    (['-c', 'my_vela.ini', 'model_int8.tflite', 'out'], 'another Vela configuration', False),
]


def format_calls(prog: str, common_only: bool) -> str:
    """The calls of EXAMPLES as text: the command line, and below it what it does."""
    lines: List[str] = []
    for arguments, note, common in EXAMPLES:
        if common_only and not common:
            continue
        lines.append(f"  {prog} {' '.join(arguments)}")
        lines.append(f"      {note}")
    return '\n'.join(lines)


class _ListLicenses(Action):
    """--list-licenses: the license of this script (its SPDX line) and where to find the licenses of what it uses; then exit."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=SUPPRESS, help=kwargs.get('help'))

    def __call__(self, parser, namespace, values, option_string=None):
        found = re.search(r'SPDX-License-Identifier:\s*(.+?)\s*$', '\n'.join(Path(__file__).read_text(encoding='utf-8').splitlines()[:60]), re.M)
        print(f"{Path(__file__).name}: {found.group(1) if found else '(no SPDX tag)'}   (the SPDX-License-Identifier of this file)")
        prefix = _call_prefix()
        print(f"The packages it uses and what they declare: {prefix + ' ' if prefix else './ruhmi_mpu.sh '}{Path(__file__).name} --list-licenses")
        parser.exit(0)


class _ListCommonCalls(Action):
    """--list: print the common calls and exit, before anything else is checked (like -h)."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=SUPPRESS, help=kwargs.get('help'))

    def __call__(self, parser, namespace, values, option_string=None):
        print(f"Common calls of {parser.prog}   (all options: {parser.prog} -h)\n")
        print(format_calls(parser.prog, common_only=True))
        print("\n  The calibration range must be the one your model was trained with: with a wrong range the INT8 model is wrong.")
        parser.exit(0)

def create_parser(profile: Optional[DeviceProfile] = None) -> ArgumentParser:
    """Create argument parser. Its defaults (Vela .ini, memory modes, optimization) come from the device profile."""
    profile = profile or load_device_profile(DEFAULT_DEVICE)
    prog = _command_name('mpu_generate_model_data.py')
    parser = ArgumentParser(
        prog=prog,
        description='Generates the model data needed to run the Renesas Model Executor application\n'
                    'along with the sample input and expected output (Vela, for the NPU of the chosen --device)',
        formatter_class=RawDescriptionHelpFormatter,
        epilog=f'''examples (--list shows the common ones):
{format_calls(prog, common_only=False)}

Calibration data (real pictures, or better random data) is made by {_command_name('mpu_make_calibration_data.py')}.
--quantize and --result need packages that an installation made with --minimal leaves out;
without them the run is refused at the start and says how to repair the installation.'''
    )
    parser.add_argument('--list', action=_ListCommonCalls, help='show the common calls of this script and exit')
    parser.add_argument('--list-licenses', '--list-license', action=_ListLicenses, help='show the license of this script and exit')

    # Positional arguments (optional if YAML config is used)
    parser.add_argument('model_path', type=str, nargs='?',
                        help='Path to .tflite model file or directory, or path to YAML config file')
    parser.add_argument('output_dir', type=str, nargs='?',
                        help='Output directory: receives one folder per model plus config.yaml. '
                             'A previous output is moved to <output_dir>_backup. The current '
                             'directory, your home directory and their parents are refused.')

    # Quantization (opt-in: without --quantize, model deploys as-is)
    parser.add_argument('--quantize', action='store_true',
                        help='Quantize FP32 model to INT8 before deploy')

    # Quantization options
    parser.add_argument('--calib-data', type=str, default='',
                        help='Path to calibration data (.npy file or directory)')
    parser.add_argument('--calib-num', type=int, default=None,
                        help='Number of calibration samples, spread evenly over --calib-data '
                             f'(default: {DEFAULT_CALIB_SAMPLES_REAL} with --calib-data, '
                             f'{DEFAULT_CALIB_SAMPLES_RANDOM} random samples without)')
    parser.add_argument('--calib-range', type=float, nargs=2, metavar=('MIN', 'MAX'), default=None,
                        help='Range of the random values used when there is no --calib-data '
                             f'(default: {DEFAULT_CALIB_RANGE[0]:g} {DEFAULT_CALIB_RANGE[1]:g}). It decides the scale of '
                             'the INT8 input: give the range of the real inputs, for example 0 255 or 0 1')

    # Vela configuration
    parser.add_argument('--device', type=str, default=profile.name, metavar='NAME',
                        help='Target device: its NPU, Vela settings and Vela .ini come from cfg/devices/NAME.conf '
                             f"(default: %(default)s; available: {', '.join(available_devices())})")
    parser.add_argument('-c', '--config', type=str, default=str(profile.vela_ini),
                        help='Vela configuration file (default: the one of the device, %(default)s)')
    parser.add_argument('--memory-mode', type=str, default=profile.default_memory_mode,
                        choices=list(profile.memory_modes),
                        help='Vela memory mode (default: %(default)s)')
    parser.add_argument('--optimization', type=str, default=profile.optimization,
                        choices=list(VELA_OPTIMIZATIONS),
                        help='Vela optimization target (default: %(default)s)')

    # Evaluation options
    parser.add_argument('--host-evaluate', action='store_true',
                        help='Deprecated, has no effect: every model is always invoked on the host '
                             'to create expected-outputs.bin')

    parser.add_argument('--no-quantized-copy', dest='quantized_copy', action='store_false',
                        help='With --quantize, do not copy the INT8 model into the model folder next to the Vela model '
                             '(it stays in <output_dir>_work/<model>/quantization either way)')
    parser.add_argument('--no-model-json', dest='model_json', action='store_false',
                        help='Do not write model.json (the description of the model: its stages, inputs and outputs, and what Vela reported) '
                             'into the folder of each model')
    parser.add_argument('--ship-float', action='store_true',
                        help='With a floating point model, also copy it into the model folder (model.json then has "shipped": true for it); '
                             'by default only the INT8 model and the Vela model are copied')
    parser.add_argument('--keep-reference', action='store_true',
                        help='Keep a copy of the input model in <output_dir>_work/<model>/reference')
    parser.add_argument('--seed', type=str, default=str(DEFAULT_SEED),
                        help="Seed for the random input data: an integer or 'random' "
                             "(default: %(default)s). Every model is seeded from it on its own; "
                             "the seed is recorded in manifest.json.")
    parser.add_argument('--vela-timeout', type=float, default=0, metavar='SECONDS',
                        help='Stop Vela after this many seconds and skip the model '
                             '(default: 0 = no limit)')
    parser.add_argument('--force', action='store_true',
                        help='Allow moving an existing output directory that does not look like '
                             'a previous output to <output_dir>_backup')

    # Output options
    parser.add_argument('--result', type=str, default='',
                        help='Path for JUnit XML output')
    parser.add_argument('--input-range', action='append', metavar='KEY=MIN:MAX', default=None,
                        help='Range of the random test values (all-inputs.bin) of one input; KEY is its position '
                             '(0, 1, ...) or its tensor name; repeatable. Integers: MIN..MAX inclusive, floats: '
                             'MIN..MAX. Without it int8, uint8, int16 and uint16 inputs use their whole range, '
                             'floats 0..1, bool 0/1, and int32/int64 inputs 0..1 (masks, indices). Example: '
                             '--input-range 0=-1:1 --input-range ids=0:30521')
    parser.add_argument('--describe', metavar='MODEL', default=None,
                        help='Print the inputs and outputs of a .tflite model (names, shapes, types, '
                             'quantization, and where each tensor sits in all-inputs.bin and '
                             'expected-outputs.bin) and exit; nothing is written')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__} (Ruhmi {_ruhmi_version() or "unknown"})')
    return parser


# =============================================================================
# Main
# =============================================================================

def _is_previous_output(path: Path) -> bool:
    return (path / 'config.yaml').is_file() or (path / 'manifest.json').is_file()


def _output_dir_problem(output_dir: Path, force: bool) -> Optional[str]:
    """
    Return why output_dir must not be used, or None. The output directory is
    moved to <name>_backup and an older backup is deleted, so it must not be
    anything the user is working in, and an existing directory must be a
    previous output of this tool unless --force is given.
    """
    if output_dir.parent == output_dir:
        return "it is the root of the file system"

    protected = {'the current directory': Path.cwd().resolve(),
                 'the tool directory': Path(__file__).resolve().parent.parent,
                 'the folder of this script': Path(__file__).resolve().parent}
    try:
        protected['your home directory'] = Path.home().resolve()
    except RuntimeError:
        pass
    for what, path in protected.items():
        if output_dir == path or output_dir in path.parents:
            return f"it is {what} or a parent of it"

    if output_dir.exists():
        if not output_dir.is_dir():
            return "it exists and is not a directory"
        if (any(output_dir.iterdir()) and not _is_previous_output(output_dir)
                and not force):
            return ("it is not empty and does not look like a previous output "
                    "(no config.yaml or manifest.json); use --force to move it to "
                    f"{output_dir.name}_backup anyway")

    # The old backup is only deleted when an existing, non-empty output directory is moved.
    backup = output_dir.with_name(f"{output_dir.name}_backup")
    if backup.exists() and output_dir.is_dir() and any(output_dir.iterdir()):
        if not backup.is_dir():
            return f"{backup} exists and is not a directory"
        if not _is_previous_output(backup) and not force:
            return (f"the old backup {backup} would be deleted, but it does not look like a "
                    "previous output (no config.yaml or manifest.json); remove it yourself "
                    "or use --force")
    return None


# Packages every run needs: (distribution, module this script imports)
_CORE_PACKAGES = (
    ('ethos-u-vela', 'ethosu.vela'),
    ('numpy', 'numpy'),
    ('PyYAML', 'yaml'),
    ('tflite-runtime-nightly', 'tflite_runtime'),
)


def _dist_version(name: str) -> Optional[str]:
    import importlib.metadata as md
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _module_present(module: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _pinned_versions() -> Dict[str, str]:
    """
    The name==version lines of cfg/requirements-mpu*.txt, keyed by normalized name. They are found
    when this script sits in the tool (scripts/..); a copy elsewhere (--get-scripts) has no cfg
    folder, and then versions are simply not compared.
    """
    pins: Dict[str, str] = {}
    cfg_dir = Path(__file__).resolve().parent.parent / 'cfg'
    for file_name in ('requirements-mpu.txt', 'requirements-mpu-optional.txt'):
        path = cfg_dir / file_name
        if not path.is_file():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            match = re.match(r'^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s#;]+)', line)
            if match:
                pins[re.sub(r'[-_.]+', '-', match.group(1)).lower()] = match.group(2)
    return pins


def check_installation(args: Namespace) -> None:
    """
    Check, before any work is done, that the installed packages fit what was asked.

    * A package that every run needs is missing: refused.
    * --quantize (or --calib-data/--calib-num with it) needs TensorFlow, --result needs junitparser.
      Both are left out by an installation made with --minimal: without them the option is refused
      here, not after minutes of Vela work, and the repair is named.
    * A package that is installed but not in the version this tool was tested with is reported as a
      warning only (the environment may be shared); --install makes it match.
    """
    pins = _pinned_versions()
    problems: List[str] = []
    needs_optional = False

    def present(dist: str, module: str) -> bool:
        return _dist_version(dist) is not None and _module_present(module)

    for dist, module in _CORE_PACKAGES:
        if not present(dist, module):
            problems.append(f"{dist} is not installed (every run needs it)")
            continue
        wanted = pins.get(re.sub(r'[-_.]+', '-', dist).lower())
        found = _dist_version(dist)
        if wanted and found != wanted:
            print_warning(f"Warning: {dist} {found} is installed, this tool was tested with "
                          f"{wanted} ('{_launcher_name()} --install' installs that version).")

    if getattr(args, 'quantize', False) and not present('tensorflow', 'tensorflow'):
        problems.append("the option --quantize needs TensorFlow, which is not installed "
                        "(an installation made with --minimal leaves it out because it is large)")
        needs_optional = True
    if getattr(args, 'result', '') and not present('junitparser', 'junitparser'):
        problems.append("the option --result needs junitparser, which is not installed")
        needs_optional = True

    if problems:
        _installation_error(problems, optional=needs_optional)


def main():
    try:
        profile = load_device_profile(_device_from_argv(sys.argv[1:]))
    except ValueError as exc:
        # In YAML mode the device is read from the file; the parser is then only needed for its help
        if len(sys.argv) >= 2 and Path(sys.argv[1]).suffix.lower() in ('.yaml', '.yml'):
            profile = load_device_profile(DEFAULT_DEVICE)
        else:
            print(f"Error: --device: {exc}", file=sys.stderr)
            sys.exit(2)
    parser = create_parser(profile)

    # Check if first argument is a YAML config file
    if len(sys.argv) >= 2 and Path(sys.argv[1]).suffix.lower() in ('.yaml', '.yml'):
        print("Using YAML configuration mode...")
        args = load_config(sys.argv[1])
        input_mode = 'yaml'
    else:
        # Parse CLI arguments. Intermixed parsing allows options between the
        # model path and the output directory (model.tflite --quantize out).
        args = parser.parse_intermixed_args()
        args.profile = profile
        input_mode = 'cli'

        if args.describe:
            check_installation(args)
            model_file = Path(args.describe)
            if not model_file.is_file():
                print(f"Error: model file not found: {model_file}", file=sys.stderr)
                sys.exit(2)
            try:
                described = describe_model_io(model_file)
            except Exception as exc:  # noqa: BLE001
                print(f"Error: cannot read the model {model_file}: {exc}", file=sys.stderr)
                sys.exit(1)
            print(f"Model: {model_file}")
            for line in format_io_table(described, indent='  '):
                print(line)
            return

        # Validate CLI mode: require both model_path and output_dir
        if not args.model_path or not args.output_dir:
            print("Error: model_path and output_dir are required in CLI mode")
            parser.print_help()
            sys.exit(1)

    if not Path(args.config).is_file():
        print(f"Error: Vela configuration file {args.config} does not exist!")
        sys.exit(1)

    check_installation(args)

    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir).resolve()

    try:
        seed, seed_mode = _resolve_seed(args.seed)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    if args.vela_timeout < 0:
        print("Error: --vela-timeout must not be negative")
        sys.exit(1)

    problem = _output_dir_problem(output_dir, args.force)
    if problem:
        print(f"Error: cannot use {output_dir} as output directory: {problem}")
        sys.exit(1)
    output_dir_backup = output_dir.with_name(f"{output_dir.name}_backup")
    work_root = output_dir.with_name(f"{output_dir.name}_work")
    generated_dirs = (output_dir, output_dir_backup, work_root)

    if not model_path.exists():
        print(f"Error: Model path does not exist: {model_path}")
        sys.exit(1)

    if model_path.is_file():
        if is_vela_output(model_path):
            print(f"Error: {model_path.name} is the output of Vela. Give the original model.")
            sys.exit(1)
        model_files = [model_path]
    else:
        # Outputs of earlier runs must not be compiled again.
        model_files = []
        skipped_vela = skipped_generated = 0
        for found in find_model_files(model_path):
            if is_vela_output(found):
                skipped_vela += 1
            elif any(d in found.parents for d in generated_dirs):
                skipped_generated += 1
            else:
                model_files.append(found)
        if skipped_vela:
            print(f"Note: skipped {skipped_vela} *_vela.tflite file(s) (Vela outputs)")
        if skipped_generated:
            print(f"Note: skipped {skipped_generated} file(s) inside the output, backup or work directory")

    if len(model_files) == 0:
        print(f"Error: No models found in: {model_path}")
        sys.exit(1)

    _set_run_seed(seed, seed_mode)
    print(f"Found {len(model_files)} model(s)")
    print(f"Input mode: {input_mode.upper()}")
    print(f"Random seed: {seed} ({seed_mode})")
    print(f"Target: {args.profile.summary(args.memory_mode, args.optimization)}")

    # Every model gets <output_dir>/<model name>/, so names must be unique.
    by_name: Dict[str, List[Path]] = {}
    for model_file in model_files:
        by_name.setdefault(model_file.stem, []).append(model_file)
    duplicates = {n: p for n, p in by_name.items() if len(p) > 1}
    if duplicates:
        print("Error: model names must be unique, found duplicates:")
        for name, paths in sorted(duplicates.items()):
            print(f"  {name}: {', '.join(str(p) for p in paths)}")
        sys.exit(1)

    # Moving the output directory aside (or deleting the old backup) must not take an input with it.
    for model_file in model_files:
        for generated in generated_dirs:
            if generated in model_file.parents:
                print(f"Error: input model {model_file} is inside {generated}, which this run "
                      "moves or replaces")
                sys.exit(1)

    try:
        import yaml  # noqa: F401  (needed for config.yaml; fail before doing any work)
    except ImportError:
        print("Error: PyYAML is not installed. Install it with: pip install pyyaml")
        sys.exit(1)

    if args.host_evaluate:
        print("Note: --host-evaluate has no additional effect; every model is "
              "invoked on the host to create expected-outputs.bin.")

    # Save a backup if the directory already holds something (an empty one is reused)
    if output_dir.is_dir() and any(output_dir.iterdir()):
        print_warning(f"{output_dir} already exists! The directory has now been moved to {output_dir_backup}")

        # Remove the older backup (checked by _output_dir_problem)
        if output_dir_backup.exists():
            print_warning(f"Removing previous backup directory ({output_dir_backup})!")
            shutil.rmtree(output_dir_backup)

        output_dir.rename(output_dir_backup)

    output_dir.mkdir(parents=True, exist_ok=True)

    # From here on everything printed is also kept in <output_dir>/generate.log
    with tee_output(output_dir / "generate.log"):
        results = []
        for model_file in model_files:
            model_name = model_file.stem
            result = process_model(model_file, output_dir / model_name,
                                   work_root / model_name, args)
            results.append(result)

            # Force garbage collection to prevent memory buildup
            gc.collect()

        # Save the configuration YAML to the output directory
        config_yaml_path = write_config_yaml(output_dir, results)
        print(f"\nThe configuration YAML has been saved to: {config_yaml_path}")

        try:
            manifest_path = write_manifest(output_dir, results, args, config_yaml_path)
            print(f"The manifest has been saved to: {manifest_path}")
        except Exception as e:  # the data is still usable; do not fail the run
            print_warning(f"Warning: could not write manifest.json: {e}")

        success_count = sum(1 for r in results if r.status == Status.SUCCESS)
        if success_count == len(results):
            print(f"Please copy the {output_dir} directory to the board!")
        elif success_count:
            print(f"Only {success_count} of {len(results)} model(s) were compiled; the others are "
                  f"not included. If that is enough, copy the {output_dir} directory to the board.")
        else:
            print("No model was compiled, so there is nothing to copy to the board "
                  "(see the errors above and in the summary).")

        # Print summary
        print(f"\n{'='*60}")
        print("Summary")
        print(f"{'='*60}")

        print(f"Success: {success_count}/{len(results)}")

        for result in results:
            status_str = "SUCCESS" if result.status == Status.SUCCESS else f"ERROR: {result.last_error}"
            print(f"  {result.model_name}: {status_str}")

        if args.result:
            write_junit_xml(results, Path(args.result))

        if success_count < len(results):
            sys.exit(1)


if __name__ == '__main__':
    main()
