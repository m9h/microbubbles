import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {decodePoints, decodeVoxels, colorsFor, linearColors} from './data.mjs';

const el = id => document.getElementById(id);
const viewport = el('viewport');
const format = value => Number(value.toPrecision(4)).toLocaleString();

async function fetchFile(path, json = false) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return json ? response.json() : response.arrayBuffer();
}

async function start() {
  const meta = await fetchFile('meta.json', true);
  if (meta.format !== 'ulm-point-cloud-v1') throw new Error('Unsupported point-cloud format');
  const [pointBuffer, voxelBuffer] = await Promise.all([fetchFile(meta.points.file), fetchFile(meta.voxels.file)]);
  const points = decodePoints(pointBuffer, meta.point_count), voxels = decodeVoxels(voxelBuffer, meta.voxel_count);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#080e17');
  const renderer = new THREE.WebGLRenderer({antialias: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  viewport.appendChild(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(45, 1, .01, 10000);
  const controls = new OrbitControls(camera, renderer.domElement);
  const box = new THREE.Box3(new THREE.Vector3(...meta.bounds.min), new THREE.Vector3(...meta.bounds.max));
  // Center and scale display coordinates to avoid precision/clipping problems;
  // the exported measurements and the labels retain their original values.
  const center = box.getCenter(new THREE.Vector3());
  const extent = Math.max(...box.getSize(new THREE.Vector3()).toArray(), meta.voxels.size);
  const normalized = data => {
    const output = new Float32Array(data.positions.length);
    for (let i = 0; i < output.length; i++) output[i] = (data.positions[i] - center.getComponent(i % 3)) / extent;
    return output;
  };
  const geometry = new THREE.BufferGeometry();
  const material = new THREE.PointsMaterial({size: Number(el('size').value), sizeAttenuation: false, vertexColors: true});
  const cloud = new THREE.Points(geometry, material);
  scene.add(cloud);
  const displayBox = new THREE.Box3(box.min.clone().sub(center).divideScalar(extent), box.max.clone().sub(center).divideScalar(extent));
  scene.add(new THREE.Box3Helper(displayBox, 0x34475b));
  const axes = new THREE.AxesHelper(.25);
  axes.position.copy(displayBox.min);
  scene.add(axes);
  const positions = {points: normalized(points), voxels: normalized(voxels)};

  const reset = () => { camera.position.set(1.2, .8, 1.4); controls.target.set(0, 0, 0); controls.update(); render(); };
  function render() { renderer.render(scene, camera); }
  function resize() {
    const width = viewport.clientWidth, height = viewport.clientHeight;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
    render();
  }
  function updateMode() {
    const mode = el('mode').value, density = mode === 'density';
    const data = density ? voxels : points;
    const {colors, max} = colorsFor(data, mode);
    geometry.dispose();
    geometry.setAttribute('position', new THREE.BufferAttribute(density ? positions.voxels : positions.points, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(linearColors(colors), 3));
    geometry.computeBoundingSphere();
    el('scale').hidden = mode === 'direction';
    el('legend').textContent = density
      ? `0–${format(max)} samples / voxel · logarithmic color scale · voxel edge ${format(meta.voxels.size)} ${meta.units.position}`
      : mode === 'speed' ? `0–${format(max)} ${meta.units.velocity} · supplied Vmag`
      : 'Signed direction: RGB = ½(1 + unit velocity XYZ). Zero velocity is gray.';
    render();
  }
  el('units').textContent = `Position: ${meta.units.position}. Velocity: ${meta.units.velocity}.`;
  el('axes').textContent = `Output XYZ ← source ${meta.transform.axes.map((axis, i) => `${meta.transform.signs[i] < 0 ? '−' : '+'}${axis.toUpperCase()}`).join(', ')}. Axis guides: X red, Y green, Z blue.`;
  el('bounds').textContent = `XYZ bounds: ${meta.bounds.min.map((value, i) => `${format(value)} to ${format(meta.bounds.max[i])}`).join('; ')} ${meta.units.position}.`;
  el('note').textContent = meta.transform.unit_note;
  el('attribution').textContent = meta.source.attribution;
  if (/^https?:\/\//i.test(meta.source.url)) { el('source').href = meta.source.url; el('source').hidden = false; }
  el('status').textContent = `${meta.point_count.toLocaleString()} samples · ${meta.voxel_count.toLocaleString()} occupied voxels`;
  el('mode').disabled = false;
  el('reset').disabled = false;
  el('mode').addEventListener('change', updateMode);
  el('size').addEventListener('input', () => { material.size = Number(el('size').value); render(); });
  el('reset').addEventListener('click', reset);
  controls.addEventListener('change', render);
  new ResizeObserver(resize).observe(viewport);
  resize(); reset(); updateMode();
}

start().catch(error => { el('status').textContent = `Unable to load viewer: ${error.message}`; console.error(error); });
