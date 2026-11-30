// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUSplatData} from '@luma.gl/engine/splats';
import {afterAll, expect, it, vi} from 'vitest';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from '../../src/splat-analysis/operations/splat-scene';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

it('refuses unsupported writable status names before evaluating accessors', () => {
  const count = createTransientView(new GPUCommandGraph(device), 'written-count', 'uint32', 1);
  expect(() => validateSplatWritableStatus('probe', {count}, ['count'])).not.toThrow();
  for (const status of [
    {count, unrelated: undefined},
    Object.defineProperty({count}, 'complete', {value: undefined}),
    Object.assign(
      Object.create(
        Object.defineProperty({}, 'unresolvedCount', {
          get() {
            throw new Error('status accessor should not run');
          }
        })
      ),
      {count}
    )
  ]) {
    expect(() => validateSplatWritableStatus('probe', status, ['count'])).toThrow(
      /^probe output\.status\.(unrelated|complete|unresolvedCount) is unsupported; accepted fields are count$/
    );
  }
});

function makeScene(graph: GPUCommandGraph, length = 2): GPUSplatScene {
  return {
    positions: createTransientView(graph, 'positions', 'float32x3', length),
    scales: createTransientView(graph, 'scales', 'float32x3', length),
    rotations: createTransientView(graph, 'rotations', 'float32x4', length),
    opacities: createTransientView(graph, 'opacities', 'float32', length),
    colors: createTransientView(graph, 'colors', 'unorm8x4', length),
    semanticIds: createTransientView(graph, 'semanticIds', 'uint32', length),
    mask: createTransientView(graph, 'mask', 'uint32', length)
  };
}

it('accepts normalized byte or float colors, empty scenes and optional columns', () => {
  const graph = new GPUCommandGraph(device);
  const scene = makeScene(graph);
  expect(validateSplatScene('probe', scene, {colors: true, semanticIds: true})).toBe(2);
  scene.colors = createTransientView(graph, 'float-colors', 'float32x4', 2);
  expect(validateSplatScene('probe', scene)).toBe(2);
  const empty = makeScene(new GPUCommandGraph(device), 0);
  expect(validateSplatScene('probe', empty)).toBe(0);
  expect(validateSplatScene('probe', {...scene, mask: undefined, colors: undefined})).toBe(2);
});

it('reports the missing or malformed column and the expected layout', () => {
  const graph = new GPUCommandGraph(device);
  const scene = makeScene(graph);
  expect(() => validateSplatScene('probe', {...scene, colors: undefined}, {colors: true})).toThrow(
    /^probe scene.colors must be given/
  );
  expect(() =>
    validateSplatScene('probe', {...scene, semanticIds: undefined}, {semanticIds: true})
  ).toThrow(/^probe scene.semanticIds must be given/);
  const wrongPositions = createTransientView(graph, 'wrong-positions', 'float32x4', 2);
  expect(() =>
    validateSplatScene('probe', {...scene, positions: wrongPositions} as unknown as GPUSplatScene)
  ).toThrow(/^probe scene.positions must be packed, uint32-aligned float32x3/);
  const wrongLength = createTransientView(graph, 'wrong-mask', 'uint32', 3);
  expect(() => validateSplatScene('probe', {...scene, mask: wrongLength})).toThrow(
    /^probe scene.mask must have 2 rows/
  );
  expect(() =>
    validateSplatScene('probe', {...scene, scales: undefined} as unknown as GPUSplatScene)
  ).toThrow(/^probe scene.scales must be one packed view/);
  expect(() =>
    validateSplatScene('probe', {...scene, colors: null} as unknown as GPUSplatScene)
  ).toThrow(/^probe scene.colors must be one packed view/);
});

it('rejects interleaved rows and retains original view identities in a scene snapshot', () => {
  const graph = new GPUCommandGraph(device);
  const scene = makeScene(graph);
  const padded = graph.createDataView(scene.rotations.buffer, {
    format: 'float32x3',
    length: 2,
    byteStride: 16
  });
  expect(() => validateSplatScene('probe', {...scene, scales: padded})).toThrow(
    /^probe scene.scales must be packed, uint32-aligned float32x3/
  );
  const snapshot = snapshotSplatScene(scene);
  const original = scene.scales;
  const originalMask = scene.mask;
  scene.scales = createTransientView(graph, 'new-scales', 'float32x3', 3);
  scene.mask = undefined;
  expect(Object.isFrozen(snapshot)).toBe(true);
  expect(snapshot.scales).toBe(original);
  expect(snapshot.mask).toBe(originalMask);
  expect(validateSplatScene('probe', snapshot)).toBe(2);
  expect(() => validateSplatScene('probe', scene)).toThrow(/^probe scene.scales must have 2 rows/);
});

it('borrows a prepared engine batch through packed graph views', () => {
  const graph = new GPUCommandGraph(device);
  const batch = new GPUSplatData(device, {
    positions: new Float32Array([0.5, 0.5, 1]),
    scales: new Float32Array([1, 1, 1]),
    rotations: new Float32Array([1, 0, 0, 0]),
    opacities: new Float32Array([1]),
    colors: new Uint8Array([12, 120, 240, 255])
  });
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    expect(() => validateSplatScene('probe', batch as unknown as GPUSplatScene)).toThrow(
      /^probe scene.positions must be a graph data view/
    );
    const scene: GPUSplatScene = {
      positions: graph.importGPUVector('engine-positions', batch.positions).data[0],
      scales: graph.importGPUVector('engine-scales', batch.scales).data[0],
      rotations: graph.importGPUVector('engine-rotations', batch.rotations).data[0],
      opacities: graph.importGPUVector('engine-opacities', batch.opacities).data[0],
      colors: graph.importGPUVector('engine-colors', batch.colors).data[0]
    };
    expect(validateSplatScene('probe', scene, {colors: true})).toBe(1);
    expect(scene.colors?.format).toBe('unorm8x4');
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
    batch.destroy();
  }
});
