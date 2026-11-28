"""Import sampled positions/velocities without inventing tracks or acquisition time."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
from contextlib import closing
from importlib import resources
from itertools import chain
from pathlib import Path

import numpy as np


COLUMNS = ('X', 'Y', 'Z', 'Vmag', 'Vx', 'Vy', 'Vz')
POSITION_SCALES = {'m': 1000., 'cm': 10., 'mm': 1., 'um': .001, 'unknown': 1.}
VELOCITY_SCALES = {f'{unit}/s': scale for unit, scale in POSITION_SCALES.items() if unit != 'unknown'}
VELOCITY_SCALES['unknown'] = 1.
VOXEL_DTYPE = np.dtype([
    ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('count', '<u4'),
    ('speed', '<f4'), ('vx', '<f4'), ('vy', '<f4'), ('vz', '<f4'),
])


def _rows(path: Path, sheet: str | None):
    if path.suffix.lower() == '.csv':
        if sheet is not None:
            raise ValueError('--sheet applies only to XLSX input')
        with path.open(newline='', encoding='utf-8-sig') as stream:
            yield from csv.reader(stream)
    elif path.suffix.lower() == '.xlsx':
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise ImportError('XLSX input requires: uv sync --extra point-cloud') from None
        # Keep formulas visible so stale cached results cannot masquerade as measurements.
        workbook = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        try:
            if sheet is None and len(workbook.sheetnames) != 1:
                raise ValueError('Multiple worksheets: choose one with --sheet')
            name = sheet if sheet is not None else workbook.sheetnames[0]
            if name not in workbook.sheetnames:
                raise ValueError(f'Unknown worksheet: {name}')
            worksheet = workbook[name]
            worksheet.reset_dimensions()
            yield from worksheet.iter_rows(values_only=True)
        finally:
            workbook.close()
    else:
        raise ValueError('Point-cloud input must be .csv or .xlsx')


def load_points(path: Path, *, sheet: str | None = None) -> np.ndarray:
    """Read seven ordered columns, with an optional exact column-name header.

    Rows are streamed into a float64 array; XLSX's shared-string table is also
    held by openpyxl. A blank row is ignored, but a partial/bad row is an error.
    """
    def validated_rows(rows):
        first = True
        for line, row in enumerate(rows, 1):
            if not row or all(value is None or str(value).strip() == '' for value in row):
                continue
            if first and tuple(str(value).strip().lower() for value in row) == tuple(c.lower() for c in COLUMNS):
                first = False
                continue
            first = False
            try:
                if len(row) != 7 or any(isinstance(value, bool) for value in row):
                    raise ValueError
                values = tuple(float(value) for value in row)
                if not all(np.isfinite(values)) or values[3] < 0:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f'Invalid row {line}: expected seven finite numbers in {COLUMNS}, with Vmag >= 0') from None
            yield values

    with closing(_rows(Path(path), sheet)) as rows:
        points = np.fromiter(chain.from_iterable(validated_rows(rows)), dtype=np.float64).reshape(-1, 7)
    if not len(points):
        raise ValueError('Input contains no points')
    return points


def _validate_points(points: np.ndarray) -> None:
    if points.ndim != 2 or points.shape[1] != 7 or not len(points):
        raise ValueError('Expected a nonempty N by 7 point array')
    if not np.isfinite(points).all() or (points[:, 3] < 0).any():
        raise ValueError('Points must be finite and Vmag nonnegative')


def _check_float32(values: np.ndarray) -> None:
    if not np.isfinite(values).all() or (np.abs(values) > np.finfo(np.float32).max).any():
        raise ValueError('Values exceed the finite float32 viewer range')


def transform_points(points: np.ndarray, *, position_unit: str, velocity_unit: str,
                     axes=('x', 'y', 'z'), signs=(1, 1, 1)) -> np.ndarray:
    """Map output XYZ from source axes, applying the same map to vectors.

    Known units become mm and mm/s. Unknown units remain unscaled and must be
    labeled as such by consumers. Supplied Vmag is never recomputed from Vxyz.
    """
    _validate_points(points)
    if position_unit not in POSITION_SCALES or velocity_unit not in VELOCITY_SCALES:
        raise ValueError('Unsupported position or velocity unit; use unknown if unverified')
    if len(axes) != 3 or set(axes) != {'x', 'y', 'z'}:
        raise ValueError('Axes must be a permutation of x y z')
    if len(signs) != 3 or any(sign not in (-1, 1) for sign in signs):
        raise ValueError('Axis signs must each be -1 or 1')
    indices = np.array(['xyz'.index(axis) for axis in axes])
    result = np.empty(points.shape, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        result[:, :3] = points[:, indices] * signs * POSITION_SCALES[position_unit]
        result[:, 3] = points[:, 3] * VELOCITY_SCALES[velocity_unit]
        result[:, 4:] = points[:, indices + 4] * signs * VELOCITY_SCALES[velocity_unit]
    _check_float32(result)
    return result


def voxelize(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Sparse zero-anchored cubic bins: sample count, mean speed and mean vector.

    Memory depends on sample count, never on the bounding-box voxel volume.
    A sample on a cell boundary belongs to the cell on its positive side.
    """
    _validate_points(points)
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('Voxel size must be finite and positive')
    with np.errstate(over='ignore', invalid='ignore'):
        cells = np.floor(points[:, :3] / voxel_size)
    if not np.isfinite(cells).all() or (np.abs(cells) >= 2**52).any():
        raise ValueError('Voxel size is too small for these coordinates')
    keys, inverse, counts = np.unique(cells.astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    if (counts > np.iinfo(np.uint32).max).any():
        raise ValueError('Voxel sample count exceeds uint32')
    centers = (keys.astype(np.float64) + .5) * voxel_size
    _check_float32(centers)
    output = np.empty(len(keys), dtype=VOXEL_DTYPE)
    for index, name in enumerate(('x', 'y', 'z')):
        output[name] = centers[:, index]
    output['count'] = counts
    for index, name in enumerate(('speed', 'vx', 'vy', 'vz'), 3):
        means = np.bincount(inverse, weights=points[:, index], minlength=len(keys)) / counts
        _check_float32(means)
        output[name] = means
    return output


def export_point_cloud(input_path: Path, output_dir: Path, *, position_unit: str,
                       velocity_unit: str, voxel_size: float, axes=('x', 'y', 'z'),
                       signs=(1, 1, 1), sheet: str | None = None, source_url: str = '',
                       attribution: str = '', unit_note: str = '') -> dict:
    """Write a new static viewer bundle; validate before creating output files."""
    input_path, output_dir = Path(input_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Output already exists; choose a new directory: {output_dir}')
    points = transform_points(load_points(input_path, sheet=sheet), position_unit=position_unit,
                              velocity_unit=velocity_unit, axes=axes, signs=signs)
    voxels = voxelize(points, voxel_size)
    digest = hashlib.sha256()
    with input_path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    meta = {
        'format': 'ulm-point-cloud-v1', 'point_count': len(points), 'voxel_count': len(voxels),
        'has_timestamps': False, 'has_track_ids': False,
        'units': {'position': 'source units' if position_unit == 'unknown' else 'mm',
                  'velocity': 'source velocity units' if velocity_unit == 'unknown' else 'mm/s'},
        'transform': {'position_unit': position_unit, 'velocity_unit': velocity_unit,
                      'axes': list(axes), 'signs': list(signs), 'unit_note': unit_note},
        'source': {'filename': input_path.name, 'sha256': digest.hexdigest(), 'sheet': sheet,
                   'url': source_url, 'attribution': attribution},
        'bounds': {'min': points[:, :3].min(axis=0).tolist(), 'max': points[:, :3].max(axis=0).tolist()},
        'points': {'file': 'points.bin', 'stride_bytes': 28, 'dtype': 'little-endian float32', 'columns': list(COLUMNS)},
        'voxels': {'file': 'voxels.bin', 'stride_bytes': 32, 'size': voxel_size,
                   'origin': [0, 0, 0], 'count_dtype': 'little-endian uint32',
                   'other_dtype': 'little-endian float32',
                   'columns': ['X', 'Y', 'Z', 'sample_count', 'mean_Vmag', 'mean_Vx', 'mean_Vy', 'mean_Vz']},
        'density_definition': 'Number of supplied samples per voxel; not distinct bubbles or volumetric blood flow.',
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.point-cloud-', dir=output_dir.parent) as temp:
        staging = Path(temp) / 'bundle'
        staging.mkdir()
        points.astype('<f4').tofile(staging / 'points.bin')
        voxels.tofile(staging / 'voxels.bin')
        (staging / 'meta.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
        assets = resources.files('ultratrace_ulm.web.point_cloud_viewer')
        for name in ('index.html', 'app.js', 'data.mjs', 'styles.css'):
            with resources.as_file(assets / name) as src:
                shutil.copyfile(src, staging / name)
        # Refuse an output created while import was running as well.
        output_dir.mkdir()
        try:
            for src in staging.iterdir():
                src.replace(output_dir / src.name)
        except Exception:
            shutil.rmtree(output_dir)
            raise
    return meta
