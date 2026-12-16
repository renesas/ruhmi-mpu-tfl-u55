#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (C) 2026 Renesas Electronics Corp.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
# mpu_make_calibration_data.py - makes calibration data (from pictures or random) for the INT8 quantization of a float model.

"""Makes calibration data for  mpu_generate_model_data.py --quantize --calib-data DIR.

The INT8 model that --quantize makes is only as good as the data it was calibrated with, and the
scale of its input comes from the range of that data. This script writes such a data set as a
directory of .npy files (one sample per file, shaped like the model input), from

  images   a folder of pictures, preprocessed the way the board will feed them
  random   random values in a range you give; "natural" noise has the 1/f spectrum of natural
           images and varies in contrast, which is closer to real pictures than plain noise

It needs only numpy; reading pictures needs Pillow (part of the standard installation).
Every choice is an explicit option and is written to calibration.json next to the samples.
The preprocessing must be the same as on the board: this script cannot know it.
"""

__version__ = "3.0.3"      # <family>.<major>.<minor> of this script (README, "Versions")

import os
import sys
import re
import json
import shutil
import hashlib
import datetime
import secrets
import warnings
from argparse import SUPPRESS, Action, ArgumentParser, RawDescriptionHelpFormatter, Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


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
    """The script as the person called it: "ruhmi mpuCompiler mpu_make_calibration_data.py", or just the script name."""
    prefix = _call_prefix()
    return f"{prefix} {script}" if prefix else script


def _launcher_name() -> str:
    """How this tool was started, for repair hints: the prefix of the call, or ruhmi_mpu.sh."""
    return _call_prefix() or "ruhmi_mpu.sh"


def _installation_error(problems: List[str], optional: bool = False) -> None:
    """Report an incomplete installation, say how to repair it, and stop with status 2."""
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
        print("  ./ruhmi_mpu.sh mpu_make_calibration_data.py ...      (in the repository or in the installed folder)", file=sys.stderr)
        print("  ruhmi mpuCompiler mpu_make_calibration_data.py ...   (after the installation)", file=sys.stderr)
        print("(--version works without numpy. To check the installation: ./ruhmi_mpu.sh --check)", file=sys.stderr)
        sys.exit(2)
    _installation_error([f"numpy is not installed in the Python that runs this script ({exc}). "
                         "Run it through ruhmi_mpu.sh, which uses the virtual environment."])


if '--version' in sys.argv[1:]:
    # The version needs nothing but this file: it is shown before numpy is imported, so that a system Python without numpy can still say which script it has
    print(f"{_command_name('mpu_make_calibration_data.py')} {__version__} (Ruhmi {_ruhmi_version() or 'unknown'})")
    sys.exit(0)


try:
    import numpy as np
except ImportError as _exc:
    _numpy_missing(_exc)


def die(message: str, status: int = 2) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(status)


IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tif', '.tiff', '.webp')
DEFAULT_COUNT_IMAGES = 100
DEFAULT_COUNT_RANDOM = 20
DEFAULT_SEED = 42
DEFAULT_ALPHA = 1.0


# =============================================================================
# The model input
# =============================================================================

def _parse_shape(text: str) -> List[int]:
    try:
        shape = [int(part) for part in text.replace('x', ',').split(',') if part.strip()]
    except ValueError:
        shape = []
    if not shape or any(dim < 1 for dim in shape):
        die(f"--input-shape '{text}' is not a shape such as 1,32,32,3")
    return shape


def _read_model_input(model_path: Path) -> Tuple[List[int], Any]:
    """Shape and dtype of the single input of a .tflite model."""
    if not model_path.is_file():
        die(f"model file not found: {model_path}")
    warnings.filterwarnings("ignore", message=r"\s*Warning: tf\.lite\.Interpreter is deprecated.*",
                            category=UserWarning)
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        except ImportError:
            _installation_error(["tflite-runtime-nightly is not installed (needed to read the model; "
                                 "or give --input-shape and --input-dtype instead of --model)"])
    try:
        details = Interpreter(model_path=str(model_path)).get_input_details()
    except Exception as exc:  # noqa: BLE001
        die(f"cannot read the model {model_path}: {exc}", 1)
    if len(details) != 1:
        die(f"{model_path.name} has {len(details)} inputs; this version makes data for single-input models only")
    shape = [int(d) if int(d) > 0 else 1 for d in details[0]['shape']]
    return shape, np.dtype(details[0]['dtype'])


def resolve_input(args: Namespace) -> Tuple[List[int], Any, str]:
    """(shape, dtype, where it comes from) from --model or --input-shape."""
    if args.model and args.input_shape:
        die("give --model or --input-shape, not both")
    if args.model:
        shape, dtype = _read_model_input(Path(args.model))
        source = f"model {Path(args.model).name}"
    elif args.input_shape:
        shape = _parse_shape(args.input_shape)
        try:
            dtype = np.dtype(args.input_dtype)
        except TypeError:
            die(f"--input-dtype '{args.input_dtype}' is not a numpy type name such as float32")
        source = "--input-shape"
    else:
        die("give the model with --model FILE, or its input with --input-shape 1,H,W,C")
    if not np.issubdtype(dtype, np.floating):
        die(f"the model input is {dtype}: a quantized model needs no calibration data. Calibration data is "
            "for the float model that --quantize converts.")
    return shape, dtype, source


# =============================================================================
# Output directory (same rules as the generator: nothing foreign is touched)
# =============================================================================

def _is_previous_output(path: Path) -> bool:
    return (path / 'calibration.json').is_file()


def _output_dir_problem(out_dir: Path, force: bool, reads: Sequence[Path] = ()) -> Optional[str]:
    if out_dir.parent == out_dir:
        return "it is the root of the file system"
    # What is read (the folder of the pictures, the model file) must never be what gets moved: not even with --force.
    for read in reads:
        read = read.resolve()
        if out_dir == read or out_dir in read.parents or (read.is_dir() and read in out_dir.parents):
            return (f"it is, contains, or lies inside {read}, which is read from: the pictures or the model would be moved away "
                    "(an input is never used as the output folder, not even with --force)")
    protected = {'the current directory': Path.cwd().resolve(),
                 'the tool directory': Path(__file__).resolve().parent.parent,
                 'the folder of this script': Path(__file__).resolve().parent}
    try:
        protected['your home directory'] = Path.home().resolve()
    except RuntimeError:
        pass
    for what, path in protected.items():
        if out_dir == path or out_dir in path.parents:
            return f"it is {what} or a parent of it"
    if out_dir.exists():
        if not out_dir.is_dir():
            return "it exists and is not a directory"
        if any(out_dir.iterdir()) and not _is_previous_output(out_dir) and not force:
            return ("it is not empty and does not look like an earlier calibration set (no calibration.json); "
                    f"use --force to move it to {out_dir.name}_backup anyway")
    backup = out_dir.with_name(f"{out_dir.name}_backup")
    if backup.exists() and out_dir.is_dir() and any(out_dir.iterdir()):
        if not backup.is_dir():
            return f"{backup} exists and is not a directory"
        if not _is_previous_output(backup) and not force:
            return (f"the old backup {backup} would be deleted but does not look like a calibration set; "
                    "remove it yourself or use --force")
    return None


def prepare_output_dir(out_dir: Path, force: bool, reads: Sequence[Path] = ()) -> None:
    problem = _output_dir_problem(out_dir, force, reads)
    if problem:
        die(f"cannot use {out_dir} as output directory: {problem}")
    if out_dir.is_dir() and any(out_dir.iterdir()):
        backup = out_dir.with_name(f"{out_dir.name}_backup")
        if backup.exists():
            shutil.rmtree(backup)
        out_dir.rename(backup)
        print(f"Note: the earlier content of {out_dir} was moved to {backup}")
    out_dir.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Helpers
# =============================================================================

def pick_spread(items: List[Any], count: int) -> List[Any]:
    """count items spread evenly over the whole list (first and last included), in order."""
    total = len(items)
    if count >= total:
        return list(items)
    if count <= 1:
        return [items[total // 2]]
    picks = sorted({int(round(i * (total - 1) / (count - 1))) for i in range(count)})
    return [items[i] for i in picks]


class _Running:
    """Min, max, mean and variance of values that arrive block by block (the parallel formula of Chan et al.): one block is in memory at a time,
    where the stacking of all samples took as much memory again as the samples (and more, for the per-channel copies)."""
    __slots__ = ('n', 'mean', 'm2', 'low', 'high')

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.low = float('inf')
        self.high = float('-inf')

    def add(self, block: np.ndarray) -> None:
        values = np.asarray(block, dtype=np.float64)
        count = int(values.size)
        if count == 0:
            return
        block_mean = float(values.mean())
        block_m2 = float(values.var()) * count
        delta = block_mean - self.mean
        total = self.n + count
        self.mean += delta * count / total
        self.m2 += block_m2 + delta * delta * self.n * count / total
        self.n = total
        self.low = min(self.low, float(values.min()))
        self.high = max(self.high, float(values.max()))

    def result(self) -> Dict[str, float]:
        return {'min': self.low, 'max': self.high, 'mean': self.mean, 'std': float(np.sqrt(self.m2 / self.n))}


def describe(samples: List[np.ndarray]) -> Dict[str, Any]:
    """Overall and per-channel (last axis of an image-shaped input) statistics of the samples. min and max are exact; mean and std agree with the
    statistics of the stacked samples to rounding: about 1e-12 relative or better for values of the size of pictures, and still better than 1e-9 for
    data whose mean is a million times their spread."""
    if not samples:
        raise ValueError('describe() needs at least one sample')
    shape = np.shape(samples[0])
    channels = shape[-1] if (len(shape) + 1 >= 4 and shape[-1] in (1, 3, 4)) else 0
    overall = _Running()
    per_channel = [_Running() for _ in range(channels)]
    for sample in samples:
        if np.shape(sample) != shape:
            raise ValueError('all samples must have the same shape')
        overall.add(sample)
        for channel, running in enumerate(per_channel):
            running.add(np.asarray(sample)[..., channel])
    info: Dict[str, Any] = overall.result()
    if channels:
        info['per_channel'] = [running.result() for running in per_channel]
    return info


# How much of the range that the values are mapped to the set has to reach before the tool warns (a fraction, see coverage_of)
COVERAGE_WARN = 0.98


def _mapped_range(meta: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """The range that the values of the set are mapped to: --range of the pictures, or the range of random data; None for --mean/--std (no fixed range)."""
    settings = meta.get('settings') or {}
    if meta.get('mode') == 'images':
        values = settings.get('values') or {}
        if values.get('kind') == 'range':
            return float(values['min']), float(values['max'])
    elif meta.get('mode') == 'random' and settings.get('range'):
        return float(settings['range'][0]), float(settings['range'][1])
    return None


def _fraction(low: float, high: float, reached_low: float, reached_high: float) -> float:
    return max(0.0, min(1.0, (min(high, reached_high) - max(low, reached_low)) / (high - low)))


def coverage_of(meta: Dict[str, Any], stats: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """How much of the range that the values are mapped to the set really reaches. The INT8 input scale comes from the data (one scale for all
    channels), so a set that stays inside a narrower range gives a narrower INT8 input range, and real inputs outside it are clipped. Diagnostics
    only: the data are not changed. The warning depends on the overall range; the fractions per channel are for information."""
    mapped = _mapped_range(meta)
    if mapped is None or not mapped[0] < mapped[1]:
        return None
    low, high = mapped
    info: Dict[str, Any] = {'mapping_range': [low, high], 'reached': [stats['min'], stats['max']],
                            'fraction': round(_fraction(low, high, stats['min'], stats['max']), 6)}
    channels = [round(_fraction(low, high, c['min'], c['max']), 6) for c in stats.get('per_channel', [])]
    if channels:
        info['per_channel_fraction'] = channels
    # The INT8 input has ONE scale for all channels, so the overall range decides what is clipped; the fractions per channel are shown for information.
    worst = info['fraction']
    info['warning'] = None
    if worst < COVERAGE_WARN:
        info['warning'] = (f"the set covers only {worst:.0%} of the range {low:g}..{high:g} that its values are mapped to (it reaches "
                           f"{stats['min']:.6g}..{stats['max']:.6g}). The INT8 input range is made from the data, so real inputs outside "
                           "what the set reaches are clipped. Add pictures with darker and brighter parts. The data were not changed.")
    return info


def _model_record(args: Namespace) -> Optional[Dict[str, str]]:
    """Name (never the path) and SHA-256 of the model file that the input was read from; None without --model."""
    if not getattr(args, 'model', None):
        return None
    path = Path(args.model)
    return {'name': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def _input_record(shape: List[int], dtype: Any, source: str, args: Namespace) -> Dict[str, Any]:
    record: Dict[str, Any] = {'shape': shape, 'dtype': str(dtype), 'from': source}
    model = _model_record(args)
    if model:
        record['model'] = model
    return record


def write_set(out_dir: Path, samples: List[np.ndarray], meta: Dict[str, Any]) -> None:
    """Write calib_000.npy ... and calibration.json."""
    for index, sample in enumerate(samples):
        np.save(out_dir / f"calib_{index:03d}.npy", sample)
    meta['samples'] = len(samples)
    # random data is synthetic: it tests the flow and fixes the input scale, it says nothing about real inputs
    meta['synthetic'] = meta.get('mode') == 'random'
    meta['sample_files'] = [
        {'name': f"calib_{index:03d}.npy",
         'sha256': hashlib.sha256((out_dir / f"calib_{index:03d}.npy").read_bytes()).hexdigest()}
        for index in range(len(samples))]
    meta['statistics'] = describe(samples)
    coverage = coverage_of(meta, meta['statistics'])
    if coverage is not None:
        meta['coverage'] = coverage
    meta['tool'] = {'name': Path(__file__).name, 'version': __version__, 'ruhmi_version': _ruhmi_version(), 'build': _ruhmi_build()}
    meta['created'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    (out_dir / 'calibration.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    stats = meta['statistics']
    print(f"Wrote {len(samples)} sample(s) to {out_dir}")
    print(f"  values: min {stats['min']:.6g}, max {stats['max']:.6g}, mean {stats['mean']:.6g}, std {stats['std']:.6g}")
    for index, channel in enumerate(stats.get('per_channel', [])):
        print(f"  channel {index}: min {channel['min']:.6g}, max {channel['max']:.6g}, "
              f"mean {channel['mean']:.6g}, std {channel['std']:.6g}")
    if coverage is not None:
        print(f"  coverage: reached {stats['min']:.6g}..{stats['max']:.6g} of {coverage['mapping_range'][0]:g}..{coverage['mapping_range'][1]:g} "
              f"({coverage['fraction']:.0%})")
        if coverage['warning']:
            print(f"  Warning: {coverage['warning']}")
    print(f"  settings: {out_dir / 'calibration.json'}")
    print("Use it with:")
    print(f"  {_command_name('mpu_generate_model_data.py')} --quantize --calib-data {out_dir} <model.tflite> <output_dir>")


# =============================================================================
# images
# =============================================================================

def collect_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        die(f"picture folder not found: {folder}")
    found = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        die(f"no pictures ({', '.join(IMAGE_SUFFIXES)}) in {folder}")
    return found


def load_picture(path: Path, size: Tuple[int, int], channels: int, resize: str, resample: str,
                 use_exif: bool) -> np.ndarray:
    """One picture as uint8 (H, W, C) in RGB order (C = 1 for a gray input)."""
    from PIL import Image, ImageOps
    resampling = getattr(Image, 'Resampling', Image)      # Pillow 9.1 and later name them here
    filters = {'nearest': resampling.NEAREST, 'bilinear': resampling.BILINEAR,
               'bicubic': resampling.BICUBIC, 'lanczos': resampling.LANCZOS}
    height, width = size
    with Image.open(path) as opened:
        img = ImageOps.exif_transpose(opened) if use_exif else opened
        img = img.convert('L' if channels == 1 else 'RGB')
        if resize == 'stretch':
            img = img.resize((width, height), filters[resample])
        else:
            scale = (max(width / img.width, height / img.height) if resize == 'crop'
                     else min(width / img.width, height / img.height))
            new_w, new_h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
            img = img.resize((new_w, new_h), filters[resample])
            canvas = Image.new(img.mode, (width, height), 0)          # 'pad': black borders
            canvas.paste(img, ((width - new_w) // 2, (height - new_h) // 2))   # 'crop': centre crop
            img = canvas
        arr = np.asarray(img, dtype=np.uint8)
    return arr[..., None] if arr.ndim == 2 else arr


def cmd_images(args: Namespace) -> None:
    shape, dtype, source = resolve_input(args)
    if len(shape) != 4 or shape[0] != 1 or shape[3] not in (1, 3):
        die(f"the input shape {shape} is not a picture (expected 1,H,W,C with C = 1 or 3). Use 'random' "
            "or make the .npy files yourself.")
    _, height, width, channels = shape
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        _installation_error(["Pillow is not installed (the images mode reads the pictures with it)"], optional=True)

    if args.mean is not None or args.std is not None:
        if args.mean is None or args.std is None:
            die("--mean and --std belong together")
        if args.range is not None:
            die("give --range or --mean/--std, not both")
        for name, values in (('--mean', args.mean), ('--std', args.std)):
            if len(values) not in (1, channels):
                die(f"{name} needs 1 or {channels} value(s)")
        if any(v == 0 for v in args.std):
            die("--std must not be 0")
        mapping = {'kind': 'mean_std', 'mean': list(args.mean), 'std': list(args.std)}
    else:
        low, high = args.range if args.range is not None else (0.0, 255.0)
        if not low < high:
            die("--range MIN MAX needs MIN < MAX")
        mapping = {'kind': 'range', 'min': low, 'max': high}

    if args.count < 1:
        die("--count must be at least 1")
    pictures = collect_images(Path(args.image_dir))
    out_dir = Path(args.output_dir).resolve()
    prepare_output_dir(out_dir, args.force, [Path(args.image_dir)] + ([Path(args.model)] if args.model else []))

    def convert(path: Path) -> np.ndarray:
        pixels = load_picture(path, (height, width), channels, args.resize, args.resample,
                              not args.no_exif).astype(np.float32)
        if args.channels == 'bgr' and channels == 3:
            pixels = pixels[..., ::-1]
        if mapping['kind'] == 'mean_std':
            mean = np.asarray(mapping['mean'], dtype=np.float32)
            std = np.asarray(mapping['std'], dtype=np.float32)
            values = (pixels - mean) / std
        else:
            values = mapping['min'] + pixels * np.float32((mapping['max'] - mapping['min']) / 255.0)
        return np.ascontiguousarray(values.reshape(shape).astype(dtype))

    # --count pictures spread evenly over the sorted list; a picture that cannot be read is replaced by
    # another one from those not used yet.
    wanted = min(args.count, len(pictures))
    remaining = list(pictures)
    samples: List[np.ndarray] = []
    used: List[Path] = []
    skipped = 0
    while len(samples) < wanted and remaining:
        for path in pick_spread(remaining, wanted - len(samples)):
            remaining.remove(path)
            try:
                samples.append(convert(path))
                used.append(path)
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                print(f"  Warning: skipped {path.name}: {exc}")
    if not samples:
        die("none of the pictures could be read", 1)
    if len(samples) < wanted:
        print(f"  Warning: only {len(samples)} of the {wanted} requested pictures could be read")

    print(f"Pictures: {len(used)} of {len(pictures)} used, spread evenly over the sorted list "
          f"(--count {args.count}){f', {skipped} unreadable skipped' if skipped else ''}")
    write_set(out_dir, samples, {
        'mode': 'images',
        'input': _input_record(shape, dtype, source, args),
        'settings': {'resize': args.resize, 'resample': args.resample, 'channels': args.channels,
                     'exif_orientation': not args.no_exif, 'values': mapping, 'count': args.count},
        'files': [{'name': str(p.relative_to(Path(args.image_dir))),
                   'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in used],
    })


# =============================================================================
# random
# =============================================================================

def _spectral_noise(shape: List[int], alpha: float, rng: np.random.Generator) -> np.ndarray:
    """
    Zero-mean, unit-std noise (per sample and channel) whose amplitude spectrum falls like
    1/f**alpha over the spatial axes, as it does for natural images (alpha about 1). The spatial
    axes are 1..rank-2 of an NHWC input and all axes but the first otherwise.
    """
    rank = len(shape)
    axes = tuple(range(1, rank - 1)) if rank >= 4 else tuple(range(1, rank))
    white = rng.standard_normal(shape)
    if not axes or all(shape[a] == 1 for a in axes):
        return white
    spectrum = np.fft.fftn(white, axes=axes)
    grids = np.meshgrid(*[np.fft.fftfreq(shape[a]) for a in axes], indexing='ij')
    freq = np.sqrt(sum(g * g for g in grids))
    smallest = freq[freq > 0].min()
    freq[freq == 0] = smallest                      # the DC term keeps the weight of the lowest frequency
    expand = [1] * rank
    for a in axes:
        expand[a] = shape[a]
    spectrum = spectrum * (1.0 / freq ** alpha).reshape(expand)
    shaped = np.fft.ifftn(spectrum, axes=axes).real
    mean = shaped.mean(axis=axes, keepdims=True)
    std = shaped.std(axis=axes, keepdims=True)
    std[std == 0] = 1.0
    return (shaped - mean) / std


def _along_last_axis(values: Optional[List[float]], default: float):
    """default, or the given value(s) for broadcasting against an array: one value for everything, or one per
    channel along the last axis (NHWC)."""
    if values is None:
        return default
    if len(values) == 1:
        return float(values[0])
    return np.asarray(values, dtype=np.float64)


def make_random_samples(shape: List[int], dtype: Any, kind: str, low: float, high: float, count: int,
                        alpha: float, vary: bool, seed: int, mean: Optional[List[float]] = None,
                        std: Optional[List[float]] = None) -> List[np.ndarray]:
    """
    Random samples in [low, high]. gaussian and natural noise are centred on mean with standard deviation std
    (default: the middle of the range and a sixth of it, so +-3 sigma span the range), one value or one per
    channel (last axis); the values are clipped to the range. Without mean and std the result is exactly what it
    was before these options existed.
    """
    rng = np.random.default_rng(seed)
    middle, half = (low + high) / 2.0, (high - low) / 2.0
    centre = _along_last_axis(mean, middle)
    spread = _along_last_axis(std, half / 3.0)
    samples: List[np.ndarray] = []
    for index in range(count):
        # Sample 0 always has full contrast; the others vary in contrast and brightness, so the
        # activations inside the network see dim and bright, flat and strong pictures.
        gain = 1.0 if (index == 0 or not vary) else float(rng.uniform(0.3, 1.0))
        shift = 0.0 if (index == 0 or not vary) else float(rng.uniform(-0.25, 0.25)) * half
        if kind == 'uniform':
            arr = rng.uniform(low, high, size=shape)
        else:
            z = rng.standard_normal(shape) if kind == 'gaussian' else _spectral_noise(shape, alpha, rng)
            arr = centre + shift + z * spread * gain
        arr = np.clip(arr, low, high)
        if index == 0 and arr.size >= 2:
            flat = arr.reshape(-1)               # the calibrated input range is then exactly [low, high]
            flat[0], flat[-1] = low, high
        elif arr.size == 1 and index < 2:
            arr.reshape(-1)[0] = low if index == 0 else high
        samples.append(np.ascontiguousarray(arr.astype(dtype)))
    return samples


def cmd_random(args: Namespace) -> None:
    shape, dtype, source = resolve_input(args)
    low, high = args.range
    if not low < high:
        die("--range MIN MAX needs MIN < MAX")
    if args.count < 1:
        die("--count must be at least 1")
    if args.alpha <= 0:
        die("--alpha must be greater than 0")
    channels = shape[-1] if len(shape) == 4 else 1            # NHWC: one value per channel is possible
    for name, values in (('--mean', args.mean), ('--std', args.std)):
        if values is None:
            continue
        if args.kind == 'uniform':
            die(f"{name} does not apply to --kind uniform (white noise over the whole range); use gaussian or natural")
        if len(values) not in (1, channels):
            die(f"{name} needs 1 value" + (f" or {channels} (one per channel)" if channels > 1 else "")
                + f" for the input shape {shape}, got {len(values)}")
    if args.mean is not None and any(not low <= m <= high for m in args.mean):
        die(f"--mean must lie inside the range {low:g}..{high:g}")
    if args.std is not None and any(not s > 0 for s in args.std):
        die("--std must be greater than 0")
    if args.seed == 'random':
        seed, seed_mode = secrets.randbelow(2 ** 31), 'random'
    else:
        try:
            seed, seed_mode = int(args.seed), 'fixed'
        except ValueError:
            die("--seed must be an integer or 'random'")
    out_dir = Path(args.output_dir).resolve()
    prepare_output_dir(out_dir, args.force, [Path(args.model)] if args.model else [])
    samples = make_random_samples(shape, dtype, args.kind, low, high, args.count, args.alpha,
                                  not args.no_vary, seed, args.mean, args.std)
    spread_text = ''.join(f", {name} {' '.join(f'{v:g}' for v in values)}"
                          for name, values in (('mean', args.mean), ('std', args.std)) if values is not None)
    print(f"Random data: kind {args.kind}, range [{low:g}, {high:g}]{spread_text}, seed {seed} ({seed_mode})")
    write_set(out_dir, samples, {
        'mode': 'random',
        'input': _input_record(shape, dtype, source, args),
        'settings': {'kind': args.kind, 'range': [low, high], 'alpha': args.alpha,
                     'mean': args.mean, 'std': args.std,
                     'vary_contrast': not args.no_vary, 'count': args.count,
                     'seed': seed, 'seed_mode': seed_mode},
    })


# =============================================================================
# Command line
# =============================================================================

def _add_common(sub: ArgumentParser) -> None:
    sub.add_argument('--model', metavar='FILE', help='the float .tflite model: its input gives shape and type')
    sub.add_argument('--input-shape', metavar='1,H,W,C',
                     help='the input shape, when there is no model yet (instead of --model)')
    sub.add_argument('--input-dtype', default='float32', help='type with --input-shape (default: float32)')
    sub.add_argument('--force', action='store_true',
                     help='allow moving an existing folder that is not an earlier calibration set to <output_dir>_backup')


# The calls that the help shows: (arguments, what it does, common). ONE list: the examples at the end of -h are all of them, --list shows the
# common ones. tests/test_help.py parses every entry with the real parser, so a renamed option cannot leave a wrong example behind.
EXAMPLES: List[Tuple[List[str], str, bool]] = [
    (['images', './pictures', 'calib_pics', '--model', 'model_fp32.tflite', '--range', '0', '255'],
     'real pictures, scaled to the range your model expects (0..255 here; the MobileNetV2 of TensorFlow expects -1 1)', True),
    (['images', './pictures', 'calib_pics', '--input-shape', '1,224,224,3', '--mean', '123.7', '116.3', '103.5', '--std', '58.4', '57.1', '57.4'],
     'real pictures with a mean and a standard deviation per channel (the numbers of the training, on a 0..255 scale)', True),
    (['random', 'calib_rnd', '--model', 'model_fp32.tflite', '--range', '0', '255'],
     'no pictures: random data in the range of the input (the range decides the INT8 scale)', True),
    (['random', 'calib_rnd', '--model', 'model_fp32.tflite', '--range', '0', '255', '--mean', '110', '--std', '60'],
     'random data with a mean and a standard deviation (gaussian and natural kinds)', False),
    (['random', 'calib_rnd', '--input-shape', '1,49,10,1', '--range', '-1', '1', '--kind', 'gaussian', '--count', '50'],
     'a shape without a model; 50 samples', False),
    (['random', 'calib_rnd', '--model', 'model_fp32.tflite', '--range', '0', '255', '--kind', 'natural'],
     'noise with the spectrum of natural pictures', False),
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


def _then_line() -> str:
    return f"then:  {_command_name('mpu_generate_model_data.py')} --quantize --calib-data calib_pics model_fp32.tflite out"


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
        print(f"\n  {_then_line()}")
        print("  The range must be the one your model was trained with: with a wrong range the INT8 model is wrong.")
        parser.exit(0)


def create_parser() -> ArgumentParser:
    prog = _command_name('mpu_make_calibration_data.py')
    parser = ArgumentParser(
        prog=prog,
        description='Makes calibration data (a folder of .npy samples) for\n'
                    f"{_command_name('mpu_generate_model_data.py')} --quantize --calib-data DIR",
        formatter_class=RawDescriptionHelpFormatter,
        epilog=f'''examples (--list shows the common ones):
{format_calls(prog, common_only=False)}

{_then_line()}''')
    parser.add_argument('--list', action=_ListCommonCalls, help='show the common calls of this script and exit')
    parser.add_argument('--list-licenses', '--list-license', action=_ListLicenses, help='show the license of this script and exit')
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__} (Ruhmi {_ruhmi_version() or "unknown"})')
    sub = parser.add_subparsers(dest='command', metavar='{images,random}')
    sub.required = True

    pic = sub.add_parser('images', help='samples from a folder of pictures', formatter_class=RawDescriptionHelpFormatter,
                         description='Reads the pictures below IMAGE_DIR (png, jpg, bmp, gif, tif, webp), preprocesses them\n'
                                     'and writes calib_000.npy ... plus calibration.json to OUTPUT_DIR. The input must be\n'
                                     'picture-shaped: 1,H,W,C with C = 1 (gray) or 3. Layout is NHWC, as in TFLite.')
    pic.add_argument('image_dir', metavar='IMAGE_DIR')
    pic.add_argument('output_dir', metavar='OUTPUT_DIR')
    _add_common(pic)
    pic.add_argument('--count', type=int, default=DEFAULT_COUNT_IMAGES,
                     help='pictures to use, spread evenly over the sorted list (default: %(default)s)')
    pic.add_argument('--resize', choices=('stretch', 'crop', 'pad'), default='stretch',
                     help="stretch to HxW (default), scale and centre-crop, or scale and pad with black")
    pic.add_argument('--resample', choices=('nearest', 'bilinear', 'bicubic', 'lanczos'), default='bilinear',
                     help='resize filter (default: %(default)s)')
    pic.add_argument('--channels', choices=('rgb', 'bgr'), default='rgb', help='channel order (default: %(default)s)')
    pic.add_argument('--range', type=float, nargs=2, metavar=('MIN', 'MAX'), default=None,
                     help='map the pixel values 0..255 linearly to MIN..MAX (default: 0 255, the raw pixels)')
    pic.add_argument('--mean', type=float, nargs='+', metavar='M',
                     help='with --std: value = (pixel - mean) / std on the 0..255 pixels; 1 value or one per channel')
    pic.add_argument('--std', type=float, nargs='+', metavar='S', help='see --mean')
    pic.add_argument('--no-exif', action='store_true', help='do not rotate pictures by their EXIF orientation')
    pic.set_defaults(func=cmd_images)

    rnd = sub.add_parser('random', help='random values in a range you give', formatter_class=RawDescriptionHelpFormatter,
                         description='Writes random samples in the range MIN..MAX. --range has no default on purpose: the range\n'
                                     'decides the scale of the INT8 input, so give the range the real inputs have.\n'
                                     'Kinds: uniform (white noise over the whole range), gaussian (white noise, +-3 sigma span the\n'
                                     'range), natural (noise with the 1/f spectrum of natural images, like gaussian otherwise).\n'
                                     'gaussian and natural take --mean and --std (default: the middle of the range and a sixth of it;\n'
                                     'values are clipped to the range, sample 0 still contains MIN and MAX).\n'
                                     'Sample 0 has full contrast and contains MIN and MAX; the others vary in contrast and\n'
                                     'brightness (--no-vary: all alike).')
    rnd.add_argument('output_dir', metavar='OUTPUT_DIR')
    _add_common(rnd)
    rnd.add_argument('--range', type=float, nargs=2, metavar=('MIN', 'MAX'), required=True,
                     help='range of the values, for example 0 255 or -1 1 (required)')
    rnd.add_argument('--kind', choices=('uniform', 'gaussian', 'natural'), default='natural',
                     help='kind of noise (default: %(default)s)')
    rnd.add_argument('--mean', type=float, nargs='+', metavar='M', default=None,
                     help='gaussian/natural: centre of the values, inside the range; one value, or one per channel of an '
                          'NHWC input (default: the middle of the range)')
    rnd.add_argument('--std', type=float, nargs='+', metavar='S', default=None,
                     help='gaussian/natural: standard deviation of the values (the same units as --range), one value or one '
                          'per channel (default: a sixth of the range). It is the one of sample 0; the other samples have '
                          '30-100 percent of it unless --no-vary is given. Values are clipped to the range')
    rnd.add_argument('--alpha', type=float, default=DEFAULT_ALPHA,
                     help='natural: amplitude falls like 1/f**alpha (default: %(default)s, natural images are near 1)')
    rnd.add_argument('--count', type=int, default=DEFAULT_COUNT_RANDOM, help='samples (default: %(default)s)')
    rnd.add_argument('--seed', default=str(DEFAULT_SEED),
                     help="integer or 'random' (default: %(default)s); recorded in calibration.json")
    rnd.add_argument('--no-vary', action='store_true', help='all samples with full contrast and no brightness shift')
    rnd.set_defaults(func=cmd_random)
    return parser


def main() -> None:
    args = create_parser().parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
