// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  convertToQuadraticTriangleMesh,
  createDiskTriangleMesh,
  type TriangleMesh2D
} from '../../../src/modal-analysis/instrument-geometry/disk-triangle-mesh';
import {createMembraneStructuralPart} from '../../../src/modal-analysis/structural-acoustic/membrane-finite-element';

const RADIUS = 0.3;
const TENSION = 3000;
const SURFACE_DENSITY = 0.26;

test('matches the eight lowest Bessel modes of a fixed circular membrane', () => {
  const mesh = convertToQuadraticTriangleMesh(
    createDiskTriangleMesh({radius: RADIUS, ringCount: 8}),
    {
      curvedBoundaryRadius: RADIUS
    }
  );
  const elevation = 0.125;
  const start = performance.now();
  const {modal, surface, statistics, upperSampleCount} = createMembraneStructuralPart({
    mesh,
    tension: TENSION,
    surfaceDensity: SURFACE_DENSITY,
    modeCount: 8,
    elevation,
    label: 'Disk'
  });
  const elapsedSeconds = (performance.now() - start) / 1000;
  // Zeros of J_m in (m,n) order: (0,1), (1,1) twice, (2,1) twice,
  // (0,2), and (3,1) twice. DLMF §10.75 (tables of Bessel zeros).
  const roots = [
    2.404825558, 3.83170597, 3.83170597, 5.135622302, 5.135622302, 5.52007811, 6.380161896,
    6.380161896
  ];
  const frequencyScale = Math.sqrt(TENSION / SURFACE_DENSITY) / (2 * Math.PI * RADIUS);
  const relativeErrors = roots.map(
    (root, mode) => modal.frequencies[mode] / (frequencyScale * root) - 1
  );
  const area = surface.areas.reduce((sum, weight) => sum + weight, 0);
  let volume = 0;
  let maximumMassError = 0;
  expect(surface.sampleCount).toBe(2 * upperSampleCount);
  expect(modal.vertexCount).toBe(mesh.nodeCount);
  for (const node of mesh.boundaryNodes) {
    expect(modal.modeShapes.subarray(node * 8, node * 8 + 8).every(value => value === 0)).toBe(
      true
    );
  }
  for (let sample = 0; sample < upperSampleCount; sample++) {
    const opposite = upperSampleCount + sample;
    expect(surface.normals[3 * sample + 2]).toBe(1);
    expect(surface.normals[3 * opposite + 2]).toBe(-1);
    expect(surface.positions[3 * sample + 2]).toBe(elevation);
    expect(surface.areas[opposite]).toBe(surface.areas[sample]);
    volume += surface.areas[sample] * surface.normalDisplacements[sample * 8];
  }
  // Independently integrate spatially sampled mode products over one physical face.
  for (let mode = 0; mode < 8; mode++) {
    for (let other = 0; other <= mode; other++) {
      let product = 0;
      for (let sample = 0; sample < upperSampleCount; sample++) {
        const displacement = surface.normalDisplacements[sample * 8 + mode];
        expect(
          displacement + surface.normalDisplacements[(sample + upperSampleCount) * 8 + mode]
        ).toBe(0);
        product +=
          surface.areas[sample] * displacement * surface.normalDisplacements[sample * 8 + other];
      }
      maximumMassError = Math.max(
        maximumMassError,
        Math.abs(SURFACE_DENSITY * product - Number(mode === other))
      );
    }
  }
  // For w=A J_0(j_01 r/a), unit modal mass gives |A|=1/(a sqrt(πσ)|J_1(j_01)|).
  // The radial integral ∫_0^a r J_0(j_01 r/a) dr = a² J_1(j_01)/j_01 cancels the Bessel factor.
  const expectedVolume = (2 * RADIUS * Math.sqrt(Math.PI / SURFACE_DENSITY)) / roots[0];
  const volumeError = Math.abs(volume) / expectedVolume - 1;
  const areaError = area / (2 * Math.PI * RADIUS ** 2) - 1;
  console.log('Circular membrane vs. Bessel spectrum', {
    ...statistics,
    freeDegrees: mesh.nodeCount - mesh.boundaryNodes.length,
    elapsedSeconds,
    frequencies: Array.from(modal.frequencies),
    relativeErrorsPercent: relativeErrors.map(error => 100 * error),
    ratios: Array.from(modal.frequencies, frequency => frequency / modal.frequencies[0]),
    areaErrorPercent: 100 * areaError,
    volumeErrorPercent: 100 * volumeError,
    maximumMassError
  });
  expect(Math.max(...relativeErrors.map(Math.abs))).toBeLessThan(0.003);
  for (const first of [1, 3, 6]) {
    expect(modal.frequencies[first + 1] / modal.frequencies[first] - 1).toBeLessThan(1e-6);
  }
  expect(Math.abs(areaError)).toBeLessThan(1e-5);
  expect(Math.abs(volumeError)).toBeLessThan(0.01);
  expect(maximumMassError).toBeLessThan(1e-10);
  expect(elapsedSeconds).toBeLessThan(2);
});

test('recovers the exact P1 stiffness, mass, and one-face radiation of a square fan', () => {
  const mesh: TriangleMesh2D = {
    nodePositions: Float64Array.of(0, 0, 1, 0, 1, 1, 0, 1, 0.5, 0.5),
    nodeCount: 5,
    elementNodeCount: 3,
    elements: Uint32Array.of(0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4),
    elementCount: 4,
    boundaryNodes: Uint32Array.of(0, 1, 2, 3)
  };
  const {modal, surface, upperSampleCount} = createMembraneStructuralPart({
    mesh,
    tension: TENSION,
    surfaceDensity: SURFACE_DENSITY,
    modeCount: 1,
    elementOrder: 'linear',
    lossFactor: 0.004,
    label: 'Square fan'
  });
  // The centre hat function has |∇N|=2 on all four triangles, and mean N²=1/6.
  const expectedFrequency = Math.sqrt((24 * TENSION) / SURFACE_DENSITY) / (2 * Math.PI);
  const expectedPeak = Math.sqrt(6 / SURFACE_DENSITY);
  expect(modal.frequencies[0]).toBeCloseTo(expectedFrequency, 10);
  expect(Math.abs(modal.modeShapes[4])).toBeCloseTo(expectedPeak, 6);
  expect(modal.dampingRatios[0]).toBe(0.002);
  expect(modal.displacementDirections?.slice(12)).toEqual(Float32Array.of(0, 0, 1));
  expect(surface.areas.slice(0, upperSampleCount).reduce((sum, area) => sum + area, 0)).toBeCloseTo(
    1,
    13
  );
  // ∫N=1/3 and the signed dipole vanishes about the centre by symmetry.
  const expectedRadiation =
    (1.204 * (2 * Math.PI * expectedFrequency) * (expectedPeak / 3)) / (4 * Math.PI);
  expect(modal.radiationWeights[0] / expectedRadiation).toBeCloseTo(1, 12);
});

test('elevates disk edges conformingly, curving only the translated outer rim', () => {
  const center = [1, -0.5] as const;
  const ringCount = 3;
  const mesh = createDiskTriangleMesh({radius: RADIUS, ringCount, center});
  const quadratic = convertToQuadraticTriangleMesh(mesh, {curvedBoundaryRadius: RADIUS});
  const boundaryCount = mesh.boundaryNodes.length;
  expect(boundaryCount / ringCount).toBeGreaterThanOrEqual(6);
  expect(boundaryCount / ringCount).toBeLessThanOrEqual(7);
  expect(mesh.elementCount).toBe(boundaryCount * ringCount);
  expect(quadratic.boundaryNodes.length).toBe(2 * boundaryCount);
  expect(quadratic.nodeCount - mesh.nodeCount).toBe((3 * mesh.elementCount + boundaryCount) / 2);
  for (const node of quadratic.boundaryNodes) {
    expect(
      Math.hypot(
        quadratic.nodePositions[2 * node] - center[0],
        quadratic.nodePositions[2 * node + 1] - center[1]
      )
    ).toBeCloseTo(RADIUS, 13);
  }
  for (let element = 0; element < mesh.elementCount; element++) {
    const [first, second, third] = mesh.elements.subarray(3 * element, 3 * element + 3);
    const x = mesh.nodePositions[2 * first];
    const y = mesh.nodePositions[2 * first + 1];
    expect(
      (mesh.nodePositions[2 * second] - x) * (mesh.nodePositions[2 * third + 1] - y) -
        (mesh.nodePositions[2 * third] - x) * (mesh.nodePositions[2 * second + 1] - y)
    ).toBeGreaterThan(0);
  }
});

test('clamps only exterior midpoints when elevating a square with a shared diagonal', () => {
  const boundaryNodes = Uint32Array.of(0, 1, 2, 3);
  const mesh: TriangleMesh2D = {
    nodePositions: Float64Array.of(0, 0, 1, 0, 1, 1, 0, 1),
    nodeCount: 4,
    elementNodeCount: 3,
    elements: Uint32Array.of(0, 1, 2, 0, 2, 3),
    elementCount: 2,
    boundaryNodes
  };
  const options = {
    mesh,
    tension: TENSION,
    surfaceDensity: SURFACE_DENSITY,
    modeCount: 1,
    label: 'Diagonal'
  };
  const defaultPart = createMembraneStructuralPart(options);
  const {modal} = createMembraneStructuralPart({...options, fixedNodes: boundaryNodes});
  // The single free basis function is 4λ_0λ_2 on the diagonal. Its squared
  // gradient averages 16/3 m⁻² and its square averages 8/45 on the two triangles.
  const expected = Math.sqrt((30 * TENSION) / SURFACE_DENSITY) / (2 * Math.PI);
  expect(modal.vertexCount).toBe(9);
  expect(modal.frequencies[0]).toBeCloseTo(expected, 10);
  expect(modal.frequencies).toEqual(defaultPart.modal.frequencies);
  expect(modal.modeShapes.filter(value => value !== 0)).toHaveLength(1);
});
