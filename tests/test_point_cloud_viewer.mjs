import test from 'node:test';
import assert from 'node:assert/strict';
import {decodePoints, decodeVoxels, colorsFor, linearColors} from '../ultratrace_ulm/web/point_cloud_viewer/data.mjs';

test('point decoding preserves supplied speed and signed velocity', () => {
  const data = decodePoints(new Float32Array([1, 2, 3, 9, -3, 4, 0]).buffer, 1);
  assert.deepEqual([...data.positions], [1, 2, 3]);
  assert.deepEqual([...data.speeds], [9]);
  assert.deepEqual([...data.velocities], [-3, 4, 0]);
});

test('voxel count is uint32 and mean speed is independent of mean velocity', () => {
  const buffer = new ArrayBuffer(32), view = new DataView(buffer);
  [0.5, 0.5, 0.5].forEach((v, i) => view.setFloat32(i * 4, v, true));
  view.setUint32(12, 2, true);
  view.setFloat32(16, 8, true);
  const data = decodeVoxels(buffer, 1);
  assert.deepEqual([...data.counts], [2]);
  assert.deepEqual([...data.speeds], [8]);
  assert.deepEqual([...data.velocities], [0, 0, 0]);
});

test('truncated or mismatched binaries fail visibly', () => {
  assert.throws(() => decodePoints(new ArrayBuffer(4), 1), /length/);
  assert.throws(() => decodeVoxels(new ArrayBuffer(32), 2), /length/);
});

test('direction color distinguishes positive and negative flow and handles zero', () => {
  const data = decodePoints(new Float32Array([0, 0, 0, 9, 1, 0, 0, 0, 0, 0, 7, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0]).buffer, 3);
  const {colors} = colorsFor(data, 'direction');
  assert.deepEqual([...colors], [1, .5, .5, 0, .5, .5, .5, .5, .5]);
});

test('speed legend uses supplied magnitude and zero range stays finite', () => {
  const data = decodePoints(new Float32Array([0, 0, 0, 9, 3, 4, 0]).buffer, 1);
  assert.equal(colorsFor(data, 'speed').max, 9);
  data.speeds[0] = 0;
  assert.ok([...colorsFor(data, 'speed').colors].every(Number.isFinite));
});

test('CSS sRGB legend colors are converted for Three.js linear vertex attributes', () => {
  const input = new Float32Array([0, .04045, .5, 1]);
  const colors = linearColors(input);
  const expected = [0, .0031308, .21404114, 1];
  expected.forEach((value, i) => assert.ok(Math.abs(colors[i] - value) < 1e-7));
  assert.equal(input[2], .5, 'the sRGB palette remains available for labels');
});
