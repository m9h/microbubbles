// Binary contract shared with point_cloud.py. No frames or trajectory IDs.
function decode(buffer, count, voxel) {
  const stride = voxel ? 32 : 28;
  if (!Number.isSafeInteger(count) || count < 1 || buffer.byteLength !== count * stride) {
    throw new Error('Point data length does not match metadata');
  }
  const view = new DataView(buffer);
  const positions = new Float32Array(count * 3), velocities = new Float32Array(count * 3);
  const speeds = new Float32Array(count), counts = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    const base = i * stride;
    for (let j = 0; j < 3; j++) {
      positions[i * 3 + j] = view.getFloat32(base + j * 4, true);
      velocities[i * 3 + j] = view.getFloat32(base + (voxel ? 20 : 16) + j * 4, true);
    }
    speeds[i] = view.getFloat32(base + (voxel ? 16 : 12), true);
    counts[i] = voxel ? view.getUint32(base + 12, true) : 1;
  }
  return {positions, velocities, speeds, counts};
}

export const decodePoints = (buffer, count) => decode(buffer, count, false);
export const decodeVoxels = (buffer, count) => decode(buffer, count, true);

// Three.js vertex attributes use linear RGB; the CSS legend uses sRGB.
export const linearColors = colors => Float32Array.from(colors, value =>
  value <= .04045 ? value / 12.92 : ((value + .055) / 1.055) ** 2.4);

export function colorsFor(data, mode) {
  if (!['density', 'speed', 'direction'].includes(mode)) throw new Error('Unknown color mode');
  const values = mode === 'density' ? data.counts : data.speeds;
  let max = 0;
  for (const value of values) max = Math.max(max, value);
  const colors = new Float32Array(data.positions.length);
  // Viridis endpoints with intermediate anchors for a sequential scalar scale.
  const palette = [[.267, .005, .329], [.23, .322, .546], [.128, .567, .551], [.369, .789, .383], [.993, .906, .144]];
  for (let i = 0; i < values.length; i++) {
    if (mode === 'direction') {
      const x = data.velocities[i * 3], y = data.velocities[i * 3 + 1], z = data.velocities[i * 3 + 2];
      const norm = Math.hypot(x, y, z);
      colors.set(norm ? [.5 + .5 * x / norm, .5 + .5 * y / norm, .5 + .5 * z / norm] : [.5, .5, .5], i * 3);
    } else {
      const t = max ? (mode === 'density' ? Math.log1p(values[i]) / Math.log1p(max) : values[i] / max) : 0;
      const scaled = Math.min(1, Math.max(0, t)) * (palette.length - 1);
      const low = Math.min(Math.floor(scaled), palette.length - 2), weight = scaled - low;
      for (let j = 0; j < 3; j++) colors[i * 3 + j] = palette[low][j] * (1 - weight) + palette[low + 1][j] * weight;
    }
  }
  return {colors, max};
}
