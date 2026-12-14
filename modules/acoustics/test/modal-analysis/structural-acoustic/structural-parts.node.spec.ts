// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createSolidModalModel} from '../../../src/modal-analysis/finite-element/solid-modal-model';
import {MATERIALS} from '../../../src/modal-analysis/materials';
import {createBoxTetrahedralMesh} from '../../../src/modal-analysis/mesh/tetrahedral-box';
import {convertToQuadraticTetrahedralMesh} from '../../../src/modal-analysis/mesh/tetrahedral-mesh';
import {computeTetrahedralMeshSamples} from '../../../src/modal-analysis/mesh/tetrahedral-mesh-sampling';
import {
  createSolidStructuralPart,
  selectSurfaceSamples
} from '../../../src/modal-analysis/structural-acoustic/structural-parts';

test('recovers free-free steel-bar bending and integrates its full T10 surface', () => {
  const length = 0.5;
  const width = 0.025;
  const thickness = 0.015;
  const mesh = convertToQuadraticTetrahedralMesh(
    createBoxTetrahedralMesh({size: [length, width, thickness], divisions: [28, 2, 2]})
  );
  const material = MATERIALS.steel;
  const {modal, surface, statistics} = createSolidStructuralPart({
    mesh,
    material,
    modeCount: 2,
    label: 'Steel bar'
  });
  expect(modal.modeCount).toBe(2);
  // First non-rigid free-free Euler–Bernoulli root, cos(βL)cosh(βL)=1.
  const root = 4.730040745;
  const expected =
    (root ** 2 * Math.sqrt((material.youngsModulus * thickness ** 2) / (12 * material.density))) /
    (2 * Math.PI * length ** 2);
  const frequencyError = modal.frequencies[0] / expected - 1;
  const expectedArea = 2 * (length * width + length * thickness + width * thickness);
  const area = surface.areas.reduce((sum, weight) => sum + weight, 0);
  expect(surface.sampleCount).toBeGreaterThanOrEqual(mesh.boundaryTriangles.length);
  expect(area).toBeCloseTo(expectedArea, 13);
  let volume = 0;
  let absoluteVolume = 0;
  const normalWeightedVolume = new Float64Array(3);
  for (let sample = 0; sample < surface.sampleCount; sample++) {
    const offset = 3 * sample;
    const displacement =
      surface.areas[sample] * surface.normalDisplacements[sample * modal.modeCount];
    volume += displacement;
    absoluteVolume += Math.abs(displacement);
    for (let axis = 0; axis < 3; axis++) {
      normalWeightedVolume[axis] += displacement * surface.normals[offset + axis];
    }
  }
  const top = selectSurfaceSamples(
    surface,
    (position, normal) => Math.abs(position[2] - thickness) < 1e-12 && normal[2] > 0.999999
  );
  expect(top.length).toBeGreaterThan(0);
  expect(top.reduce((sum, sample) => sum + surface.areas[sample], 0)).toBeCloseTo(
    length * width,
    13
  );
  // Pick a non-nodal quadrature sample with a strong bending signal.
  const sample = top.reduce((best, candidate) =>
    Math.abs(surface.normalDisplacements[candidate * modal.modeCount]) >
    Math.abs(surface.normalDisplacements[best * modal.modeCount])
      ? candidate
      : best
  );
  const {nodeIndices, weights} = computeTetrahedralMeshSamples(
    mesh,
    surface.positions.subarray(3 * sample, 3 * sample + 3)
  );
  const verticesByNode = new Map<string, number>();
  for (let vertex = 0; vertex < modal.vertexCount; vertex++) {
    verticesByNode.set(
      modal.vertexPositions.subarray(3 * vertex, 3 * vertex + 3).join(','),
      vertex
    );
  }
  const vectors = modal.modeShapeVectors ?? new Float32Array();
  let interpolated = 0;
  for (let entry = 0; entry < weights.length; entry++) {
    if (Math.abs(weights[entry]) > 1e-12) {
      const node = nodeIndices[entry];
      const key = Float32Array.from(mesh.nodePositions.subarray(3 * node, 3 * node + 3)).join(',');
      const vertex = verticesByNode.get(key) ?? -1;
      expect(vertex).toBeGreaterThanOrEqual(0);
      interpolated += weights[entry] * vectors[3 * vertex * modal.modeCount + 2];
    }
  }
  const interpolationError =
    surface.normalDisplacements[sample * modal.modeCount] / interpolated - 1;
  console.log('T10 steel bar vs. Euler–Bernoulli', {
    ...statistics,
    finiteElementHz: modal.frequencies[0],
    eulerBernoulliHz: expected,
    frequencyErrorPercent: 100 * frequencyError,
    areaError: area - expectedArea,
    relativeVolume: Math.abs(volume) / absoluteVolume,
    relativeNormalWeightedVolume: Math.hypot(...normalWeightedVolume) / absoluteVolume,
    interpolationErrorPercent: 100 * interpolationError
  });
  expect(Math.abs(frequencyError)).toBeLessThan(0.02);
  expect(Math.abs(volume) / absoluteVolume).toBeLessThan(0.01);
  expect(Math.hypot(...normalWeightedVolume) / absoluteVolume).toBeLessThan(0.01);
  expect(Math.abs(interpolationError)).toBeLessThan(0.01);
});

test('keeps and orients every T4 face with an empty spectrum', () => {
  const mesh = createBoxTetrahedralMesh({size: [2, 3, 4], divisions: [1, 1, 1]});
  const {surface} = createSolidStructuralPart({
    mesh,
    material: MATERIALS.steel,
    modeCount: 0,
    elementOrder: 'linear',
    label: 'Box'
  });
  expect(surface.sampleCount).toBeGreaterThanOrEqual(mesh.boundaryTriangles.length / 3);
  expect(surface.normalDisplacements).toHaveLength(0);
  // Constant vector flux through a closed box vanishes; the positive-z flux is the top area.
  for (let axis = 0; axis < 3; axis++) {
    expect(
      surface.areas.reduce(
        (sum, area, sample) => sum + area * surface.normals[3 * sample + axis],
        0
      )
    ).toBeCloseTo(0, 13);
  }
  const top = selectSurfaceSamples(surface, ([, , z], [, , normalZ]) => z === 4 && normalZ === 1);
  expect(top.reduce((sum, sample) => sum + surface.areas[sample], 0)).toBeCloseTo(6, 13);
});

test('retains the standalone modal model with custom display vertices and normals', () => {
  const mesh = createBoxTetrahedralMesh({size: [0.1, 0.08, 0.05], divisions: [2, 1, 1]});
  const options = {
    mesh,
    material: MATERIALS.steel,
    modeCount: 2,
    fixedNodes: Uint32Array.from(
      Array.from({length: mesh.nodeCount}, (_, node) => node).filter(
        node => mesh.nodePositions[3 * node] === 0
      )
    ),
    vertexPositions: Float32Array.of(0.05, 0.04, 0.025),
    vertexNormals: Float32Array.of(0, 0, 2),
    label: 'Clamped solid'
  };
  const part = createSolidStructuralPart(options);
  const {statistics, ...expected} = createSolidModalModel(options);
  expect(part.statistics.degreeCount).toBe(statistics.degreeCount);
  expect(part.modal).toEqual({...expected, statistics: part.statistics});
  expect(part.surface.sampleCount).toBe(mesh.boundaryTriangles.length);
});
