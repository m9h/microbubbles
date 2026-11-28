import contextlib
import hashlib
import io
import importlib.util
import json
import zipfile
from unittest import skipUnless

import numpy as np

from ultratrace_ulm import cli
from ultratrace_ulm.point_cloud import load_points, transform_points, voxelize, export_point_cloud
from tests.helpers import FileTestCase


def write_xlsx(path, *, extra_sheet=False, formula=False):
    """Small independent OOXML fixture, including numeric shared strings."""
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    sheets = '<sheet name="Points" sheetId="1" r:id="rId1"/>'
    if extra_sheet:
        sheets += '<sheet name="Other" sheetId="2" r:id="rId2"/>'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('[Content_Types].xml', '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/></Types>')
        z.writestr('xl/workbook.xml', f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>{sheets}</sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                   '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
                   '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/></Relationships>')
        z.writestr('xl/sharedStrings.xml', f'<sst xmlns="{ns}"><si><t>-2.5</t></si></sst>')
        cells = '<c r="A1" t="s"><v>0</v></c>'
        cells += ''.join(f'<c r="{col}1"><v>{value}</v></c>' for col, value in zip('BCDEFG', [1, 2, 9, 3, 4, 0]))
        if formula:
            cells = cells.replace('<v>9</v>', '<f>3*3</f><v>9</v>')
        # Deliberately wrong dimension: a reader must not silently drop fields.
        xml = f'<worksheet xmlns="{ns}"><dimension ref="A1:A1"/><sheetData><row r="1">{cells}</row></sheetData></worksheet>'
        z.writestr('xl/worksheets/sheet1.xml', xml)
        if extra_sheet:
            z.writestr('xl/worksheets/sheet2.xml', xml)


class PointCloudTests(FileTestCase):
    def csv(self, text):
        path = self.root / 'points.csv'
        path.write_text(text)
        return path

    def test_csv_header_or_headerless_preserves_supplied_magnitude(self):
        for prefix in ('', '\ufeffX,Y,Z,Vmag,Vx,Vy,Vz\n'):
            points = load_points(self.csv(prefix + '1,2,3,9,3,4,0\n'))
            np.testing.assert_array_equal(points, [[1, 2, 3, 9, 3, 4, 0]])

    @skipUnless(importlib.util.find_spec('openpyxl'), 'Install the point-cloud extra for XLSX tests')
    def test_xlsx_numeric_shared_strings_and_incorrect_dimensions(self):
        path = self.root / 'points.xlsx'
        write_xlsx(path)
        np.testing.assert_array_equal(load_points(path), [[-2.5, 1, 2, 9, 3, 4, 0]])

    @skipUnless(importlib.util.find_spec('openpyxl'), 'Install the point-cloud extra for XLSX tests')
    def test_xlsx_requires_selection_when_multiple_sheets(self):
        path = self.root / 'points.xlsx'
        write_xlsx(path, extra_sheet=True)
        with self.assertRaisesRegex(ValueError, 'sheet'):
            load_points(path)
        self.assertEqual(load_points(path, sheet='Points').shape, (1, 7))
        with self.assertRaisesRegex(ValueError, 'sheet'):
            load_points(path, sheet='Missing')

    @skipUnless(importlib.util.find_spec('openpyxl'), 'Install the point-cloud extra for XLSX tests')
    def test_formula_rejected_even_with_cached_numeric_value(self):
        path = self.root / 'points.xlsx'
        write_xlsx(path, formula=True)
        with self.assertRaisesRegex(ValueError, 'row 1'):
            load_points(path)

    def test_bad_rows_are_rejected_instead_of_dropped(self):
        for row in ('1,2,3,4,5,6', '1,2,3,4,5,6,7,8', '1,2,3,nan,4,5,6',
                    '1,2,3,4,inf,5,6', '1,2,3,-1,4,5,6', '1,2,3,4,,5,6',
                    'Y,X,Z,Vmag,Vx,Vy,Vz'):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, 'row 1'):
                load_points(self.csv(row))
        with self.assertRaisesRegex(ValueError, 'no points'):
            load_points(self.csv('X,Y,Z,Vmag,Vx,Vy,Vz\n'))

    def test_units_permutation_and_reflection_apply_to_vectors_together(self):
        points = np.array([[1., 2, 3, 9, 3, 4, 0]])
        result = transform_points(points, position_unit='cm', velocity_unit='m/s',
                                  axes=('z', 'x', 'y'), signs=(-1, 1, -1))
        np.testing.assert_array_equal(result, [[-30, 10, -20, 9000, 0, 3000, -4000]])
        np.testing.assert_array_equal(points, [[1, 2, 3, 9, 3, 4, 0]])

    def test_unknown_units_are_not_scaled(self):
        points = np.array([[1., 2, 3, 9, 3, 4, 0]])
        np.testing.assert_array_equal(transform_points(points, position_unit='unknown', velocity_unit='unknown'), points)

    def test_invalid_coordinate_settings_and_float32_overflow(self):
        points = np.array([[1., 2, 3, 9, 3, 4, 0]])
        for kwargs in ({'axes': ('x', 'x', 'z')}, {'signs': (1, 0, 1)},
                       {'position_unit': 'inch'}, {'velocity_unit': 'mph'}):
            options = dict(position_unit='mm', velocity_unit='mm/s')
            options.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                transform_points(points, **options)
        with self.assertRaises(ValueError):
            transform_points(points * 1e40, position_unit='mm', velocity_unit='mm/s')

    def test_sparse_voxels_conserve_counts_and_keep_speed_separate_from_vector_mean(self):
        points = np.array([[0., 0, 0, 9, 3, 4, 0], [.5, .5, .5, 7, -3, -4, 0],
                           [1, 0, 0, 2, 0, 2, 0], [-.01, 0, 0, 1, 0, 0, 1]])
        voxels = voxelize(points, 1.)
        self.assertEqual(len(voxels), 3)
        self.assertEqual(int(voxels['count'].sum()), 4)
        np.testing.assert_array_equal(voxels['count'], [1, 2, 1])
        np.testing.assert_allclose(voxels['x'], [-.5, .5, 1.5])
        np.testing.assert_allclose(voxels['speed'], [1, 8, 2])
        np.testing.assert_allclose(voxels['vx'], [0, 0, 0])
        np.testing.assert_allclose(voxels['vy'], [0, 0, 2])

    def test_sparse_grid_handles_distant_points_without_dense_allocation(self):
        points = np.array([[0., 0, 0, 1, 1, 0, 0], [1e6, 1e6, 1e6, 2, 0, 2, 0]])
        self.assertEqual(len(voxelize(points, .1)), 2)
        for size in (0, -1, float('nan'), float('inf'), 1e-300):
            with self.subTest(size=size), self.assertRaises(ValueError):
                voxelize(points, size)

    def test_cli_export_binary_contract_and_provenance(self):
        source = self.csv('1,2,3,9,3,4,0\n1,2,3,7,-3,-4,0\n')
        out = self.root / 'viewer'
        cli.main(['point-cloud', '--input', str(source), '--output-dir', str(out),
                  '--position-unit', 'unknown', '--velocity-unit', 'unknown',
                  '--axes', 'z', 'x', 'y', '--voxel-size', '1',
                  '--source-url', 'https://doi.org/10.5281/zenodo.23056937',
                  '--attribution', 'Haidour et al., CC BY 4.0'])
        meta = json.loads((out / 'meta.json').read_text())
        self.assertEqual(meta['format'], 'ulm-point-cloud-v1')
        self.assertEqual((meta['point_count'], meta['voxel_count']), (2, 1))
        self.assertEqual(meta['units'], {'position': 'source units', 'velocity': 'source velocity units'})
        self.assertEqual(meta['source']['sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(meta['transform']['axes'], ['z', 'x', 'y'])
        self.assertFalse(meta['has_timestamps'])
        self.assertFalse(meta['has_track_ids'])
        points = np.fromfile(out / 'points.bin', dtype='<f4').reshape(-1, 7)
        np.testing.assert_array_equal(points, [[3, 1, 2, 9, 0, 3, 4], [3, 1, 2, 7, 0, -3, -4]])
        self.assertEqual((out / 'voxels.bin').stat().st_size, 32)
        for asset in ('index.html', 'app.js', 'data.mjs', 'styles.css'):
            self.assertTrue((out / asset).is_file(), asset)

    def test_missing_unit_or_axis_choice_fails_before_writing(self):
        out = self.root / 'viewer'
        base = ['point-cloud', '--input', 'missing.csv', '--output-dir', str(out), '--voxel-size', '1']
        for flags in ([], ['--position-unit', 'mm'],
                      ['--position-unit', 'mm', '--velocity-unit', 'mm/s']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(base + flags)
        self.assertFalse(out.exists())

    def test_invalid_input_does_not_create_or_overwrite_bundle(self):
        source = self.csv('1,2,3,nan,4,5,6\n')
        out = self.root / 'viewer'
        with self.assertRaises(ValueError):
            export_point_cloud(source, out, position_unit='mm', velocity_unit='mm/s', voxel_size=1.)
        self.assertFalse(out.exists())
        out.mkdir()
        (out / 'meta.json').write_text('existing')
        source.write_text('1,2,3,9,3,4,0\n')
        with self.assertRaises(FileExistsError):
            export_point_cloud(source, out, position_unit='mm', velocity_unit='mm/s', voxel_size=1.)
        self.assertEqual((out / 'meta.json').read_text(), 'existing')
