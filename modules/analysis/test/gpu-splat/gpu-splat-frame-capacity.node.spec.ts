// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import {
  GPUSplatFrame,
  getGPUSplatFrameCapacityPlan
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {createSplatFrameAuditProps} from '../analysis-core/kernel-audit/cases-splat-frame';
import {createKernelAuditContext} from '../analysis-core/kernel-audit/kernel-audit-context';
import {computeSplatFrameOnCPU} from './reference/splat-reference';

it('sizes a frame for every possible pair, including partial edge tiles', () => {
  const scene = {
    positions: [4, 4, 1, 8, 8, 2],
    scales: [0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
    rotations: [1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [1, 1]
  };
  const shape = {rowCount: 2, width: 17, height: 19, tileSize: 8};
  const reference = computeSplatFrameOnCPU(
    scene,
    {
      kind: 'orthographic',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [0, 0],
      near: 0,
      far: 10
    },
    {...shape, supportSigma: 1, lowPassVariance: 0}
  );
  expect(reference.requiredCount).toBe(5);
  expect([...reference.tileOffsets]).toEqual([0, 2, 3, 3, 4, 5, 5, 5, 5, 5]);
  expect([...reference.sceneRows]).toEqual([0, 1, 1, 1, 1]);

  const plan = getGPUSplatFrameCapacityPlan({...shape, invalidCount: true});
  expect(plan).toMatchObject({
    layout: {tileColumns: 3, tileRows: 3, tileCount: 9},
    capacity: 18,
    worstCasePairCapacity: 18,
    estimatedRequiredCount: 18,
    limited: false,
    recordsByteLength: 64,
    tileOffsetsByteLength: 40,
    sceneRowsByteLength: 72,
    statusByteLength: 16,
    estimatedOutputBytes: 192,
    pairScratchColumnByteLength: 72,
    rowRectangleScratchByteLength: 24
  });
  const suppliedPrecision = getGPUSplatFrameCapacityPlan({
    ...shape,
    invalidCount: true,
    precisionCullCount: true
  });
  expect(suppliedPrecision.statusByteLength).toBe(plan.statusByteLength + 4);
  expect(suppliedPrecision.estimatedPeakTransientBytes).toBe(plan.estimatedPeakTransientBytes - 4);
  if (plan.worstCasePairCapacity === null) throw new Error('Expected a usable worst-case capacity');
  expect(reference.requiredCount).toBeLessThanOrEqual(plan.worstCasePairCapacity);
  const context = createKernelAuditContext('frame-capacity');
  try {
    const props = createSplatFrameAuditProps(context, {
      ...shape,
      pairCapacity: plan.worstCasePairCapacity
    });
    const frame = new GPUSplatFrame({...props, cameraKind: reference.cameraKind});
    expect(frame.port.sceneRows.length).toBe(plan.worstCasePairCapacity);
  } finally {
    context.device.destroy();
  }
});

it.each([
  {rowCount: 2, pairCapacity: 18, invalidCount: true, callerParameters: true, expectedBytes: 348},
  {rowCount: 2, pairCapacity: 18, invalidCount: false, callerParameters: true, expectedBytes: 340},
  {rowCount: 2, pairCapacity: 18, invalidCount: true, expectedBytes: 356},
  {rowCount: 2, pairCapacity: 0, invalidCount: true, callerParameters: true, expectedBytes: 60},
  {rowCount: 0, pairCapacity: 18, invalidCount: true, expectedBytes: 4}
])('matches the declared frame buffers for %j', ({expectedBytes, ...options}) => {
  const shape = {width: 17, height: 19, tileSize: 8, ...options};
  const plan = getGPUSplatFrameCapacityPlan(shape);
  const context = createKernelAuditContext('transient-byte-fixture');
  try {
    const props = createSplatFrameAuditProps(context, shape);
    const frame = new GPUSplatFrame({
      ...props,
      parameters: options.callerParameters ? props.parameters : undefined,
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          invalidCount: options.invalidCount ? props.output.status.invalidCount : undefined
        }
      }
    });
    const primitivePrefixes = ['scan', 'pair-sort', 'precision-culls', 'invalid-count'].map(
      name => `${frame.id}-${name}-`
    );
    const frameBuffers = new Set<GraphBufferHandle>();
    for (const node of frame.getCommandNodes(context.graph)) {
      for (const resource of node.resources ?? []) {
        if (!('buffer' in resource)) continue;
        const buffer = 'buffer' in resource.buffer ? resource.buffer.buffer : resource.buffer;
        if (
          buffer.transient &&
          buffer.id.startsWith(`${frame.id}-`) &&
          !primitivePrefixes.some(prefix => buffer.id.startsWith(prefix))
        ) {
          frameBuffers.add(buffer);
        }
      }
    }
    const declaredBytes = [...frameBuffers].reduce((total, buffer) => total + buffer.byteLength, 0);
    expect(declaredBytes).toBe(expectedBytes);
    expect(plan.estimatedPeakTransientBytes).toBe(declaredBytes);
  } finally {
    context.device.destroy();
  }
});

it('bounds the starting budget and reports the exact worst case above the allocation limit', () => {
  const shape = {rowCount: 2, width: 64, height: 80};
  expect(getGPUSplatFrameCapacityPlan(shape)).toMatchObject({
    layout: {tileColumns: 4, tileRows: 5, tileCount: 20},
    capacity: 32,
    worstCasePairCapacity: 40,
    estimatedRequiredCount: 40,
    limited: true
  });
  expect(getGPUSplatFrameCapacityPlan({...shape, pairCapacity: 7})).toMatchObject({
    capacity: 7,
    workingPairCount: 7,
    sceneRowsByteLength: 28,
    limited: true
  });
  expect(getGPUSplatFrameCapacityPlan({...shape, pairCapacity: 0})).toMatchObject({
    capacity: 0,
    workingPairCount: 0,
    sceneRowsByteLength: 0,
    limited: true
  });
  expect(
    getGPUSplatFrameCapacityPlan({rowCount: 4_194_304, width: 8192, height: 1, tileSize: 1})
  ).toMatchObject({
    capacity: 33_554_432,
    worstCasePairCapacity: null,
    estimatedRequiredCount: 34_359_738_368,
    limited: true
  });
});

it('distinguishes allocated pair rows from working slots when the supplied budget is larger', () => {
  const shape = {rowCount: 2, width: 2, height: 2};
  expect(getGPUSplatFrameCapacityPlan({...shape, pairCapacity: 10})).toMatchObject({
    capacity: 10,
    worstCasePairCapacity: 2,
    workingPairCount: 2,
    limited: false,
    sceneRowsByteLength: 40,
    pairScratchColumnByteLength: 8
  });
  expect(getGPUSplatFrameCapacityPlan({...shape, rowCount: 0})).toMatchObject({
    capacity: 0,
    worstCasePairCapacity: 0,
    limited: false,
    recordsByteLength: 0,
    tileOffsetsByteLength: 8,
    sceneRowsByteLength: 0,
    statusByteLength: 12,
    estimatedOutputBytes: 20,
    pairScratchColumnByteLength: 0,
    rowRectangleScratchByteLength: 0
  });
});

it.each([
  [{rowCount: -1}, 'scene rowCount', 'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'],
  [{rowCount: 4_194_305}, 'scene rowCount', 'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'],
  [{width: 8193}, 'width', 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'],
  [{height: 0}, 'height', 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'],
  [{tileSize: 1.5}, 'frame.tileSize', 'GPU_SPLAT_MAXIMUM_TILE_SIZE'],
  [{tileSize: 65}, 'frame.tileSize', 'GPU_SPLAT_MAXIMUM_TILE_SIZE'],
  [{width: 8192, height: 4096, tileSize: 1}, 'tile count', 'GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT'],
  [{pairCapacity: 33_554_433}, 'output.sceneRows.length', 'GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT']
] as const)('rejects %j with its named limit', (overrides, path, source) => {
  expect(() =>
    getGPUSplatFrameCapacityPlan({rowCount: 2, width: 17, height: 19, ...overrides})
  ).toThrow(
    expect.objectContaining({
      id: 'gpu-splat-frame',
      code: 'INTEGER_RANGE',
      path,
      expected: expect.objectContaining({source})
    })
  );
});
