// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPUSplatChangeDetection,
  GPUSplatDepthToPointCloud,
  GPUSplatSimplify,
  GPUSplatTSDFFusion,
  GPUSplatViewshed,
  getSplatNadirCamera
} from '@luma-contributors/analysis/splat-analysis';
import {
  getSplatTileLayout,
  createSplatInputStatusReader,
  snapshotSplatFrameStatus,
  snapshotSplatInputStatus,
  validateSplatFramePort,
  type GPUSplatFramePort
} from '../../src/splat-analysis/operations/splat-frame-port';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE
} from '../../src/splat-analysis/operations/splat-limits';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {createSplatChangeAuditProps} from '../analysis-core/kernel-audit/cases-splat-change';
import {createKernelAuditContext} from '../analysis-core/kernel-audit/kernel-audit-context';
import {makeSimplifyProps} from './gpu-splat-simplify-test-utils';
import {snapshotSplatRayGridStatus} from '../../src/splat-analysis/operations/splat-ray-grid-nodes';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

it('reads upstream status getters once and keeps inactive diagnostic views for alias checks', () => {
  const graph = new GPUCommandGraph(device);
  const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
  const candidateOverflow = createTransientView(graph, 'candidate-overflow', 'uint32', 1);
  const complete = createTransientView(graph, 'complete', 'uint32', 1);
  const invalidCount = createTransientView(graph, 'invalid-count', 'uint32', 1);
  const views = {overflow, candidateOverflow, complete, invalidCount};
  const reads = {overflow: 0, candidateOverflow: 0, complete: 0, invalidCount: 0};
  const original = Object.create(
    Object.defineProperty({}, 'complete', {
      get() {
        return ++reads.complete === 1 ? complete : undefined;
      }
    })
  );
  for (const field of ['overflow', 'candidateOverflow', 'invalidCount'] as const) {
    Object.defineProperty(original, field, {
      get() {
        return ++reads[field] === 1 ? views[field] : undefined;
      }
    });
  }
  const status = snapshotSplatInputStatus('probe', 'depthStatus', original, [
    'overflow',
    'candidateOverflow',
    'complete'
  ]);
  expect(reads).toEqual({overflow: 1, candidateOverflow: 1, complete: 1, invalidCount: 1});
  expect(status).toEqual(views);
  expect(status['invalidCount']).toBe(invalidCount);
});

it.each([
  'overflow',
  'candidateOverflow',
  'approximation',
  'unresolvedCount',
  'iterationLimitReached',
  'complete',
  'converged'
] as const)('refuses a supplied unsupported %s through an inherited non-enumerable accessor', field => {
  let reads = 0;
  const original = Object.create(
    Object.defineProperty({}, field, {
      get() {
        reads++;
        return undefined;
      }
    })
  );
  expect(() => snapshotSplatInputStatus('probe', 'depthStatus', original, [])).toThrow(
    `probe depthStatus.${field} is unsupported`
  );
  expect(reads).toBe(0);
});

it('refuses original ray-grid loss before an earlier getter can remove it', () => {
  const graph = new GPUCommandGraph(device);
  const port = makePort(graph);
  let reads = 0;
  const original = {
    count: port.status.count,
    requiredCount: port.status.requiredCount,
    approximation: port.status.overflow,
    get overflow() {
      reads++;
      Reflect.deleteProperty(this, 'approximation');
      return port.status.overflow;
    }
  };
  expect(() => snapshotSplatRayGridStatus('probe', original)).toThrow(
    'rayGrid.status.approximation is unsupported'
  );
  expect(reads).toBe(0);
  expect(original.approximation).toBe(port.status.overflow);
});

it('refuses a map when a diagnostic getter deletes accepted overflow', () => {
  const graph = new GPUCommandGraph(device);
  const setView = createTransientView(graph, 'set-overflow', 'uint32', 1);
  const tally = createTransientView(graph, 'tally', 'uint32', 1);
  let sawOverflow = false;
  const depthStatus = {
    get invalidCount() {
      Reflect.deleteProperty(this, 'overflow');
      return tally;
    },
    get overflow() {
      sawOverflow = true;
      return setView;
    }
  };
  expect(() => snapshotSplatInputStatus('probe', 'depthStatus', depthStatus, ['overflow'])).toThrow(
    'probe depthStatus.overflow disappeared during capture'
  );
  expect(sawOverflow).toBe(true);
  expect(() =>
    snapshotSplatInputStatus('probe', 'depthStatus', {overflow: undefined}, ['overflow'])
  ).not.toThrow();
});

it('refuses a proxy that hides a canonical producer tally from enumeration', () => {
  const graph = new GPUCommandGraph(device);
  const overflow = createTransientView(graph, 'proxy-overflow', 'uint32', 1);
  const invalidCount = createTransientView(graph, 'hidden-tally', 'uint32', 1);
  const hidden = new Proxy({overflow, invalidCount}, {ownKeys: () => ['overflow']});
  expect(() => snapshotSplatInputStatus('probe', 'targetStatus', hidden, ['overflow'])).toThrow(
    'probe targetStatus.invalidCount must be enumerated; expose the producer keys'
  );
});

it('keeps two-row depth diagnostic views and refuses an output alias', () => {
  const {device: nodeDevice, view} = createKernelAuditContext('reference-depth-flags');
  try {
    const pixelFlags = view('uint32', 2);
    const depthStatus = {candidateOverflow: view('uint32', 1), pixelFlags};
    const props = {
      width: 2,
      height: 1,
      cameraKind: 'orthographic' as const,
      cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      depthKind: 'z' as const,
      depth: view('float32', 2),
      validity: view('uint32', 2),
      depthStatus,
      output: {
        positions: view('float32x3', 2),
        validity: view('uint32', 2),
        status: {invalidDepthCount: view('uint32', 1), candidateOverflow: view('uint32', 1)}
      }
    };
    expect(() => new GPUSplatDepthToPointCloud(props)).not.toThrow();
    expect(
      () =>
        new GPUSplatDepthToPointCloud({...props, output: {...props.output, validity: pixelFlags}})
    ).toThrow(/output\.validity conflicts with depthStatus\.pixelFlags/);
  } finally {
    nodeDevice.destroy();
  }
});

it('retains producer-specific views and reads a map shared by two ports only once', () => {
  const graph = new GPUCommandGraph(device);
  const port = makePort(graph);
  const gainVolume = createTransientView(graph, 'gain-volume', 'float32', 1);
  let reads = 0;
  const original = {
    get overflow() {
      reads++;
      return port.status.overflow;
    },
    gainVolume
  };
  const readStatus = createSplatInputStatusReader('probe');
  const first = readStatus('before.status', original, ['overflow']);
  expect(readStatus('after.status', original, ['overflow'])).toBe(first);
  expect(first['gainVolume']).toBe(gainVolume);
  expect(() => readStatus('after.status', original, [])).toThrow(
    'after.status.overflow is unsupported'
  );
  expect(reads).toBe(1);
  const hidden = new Proxy(
    {},
    {get: (_, field) => (field === 'approximation' ? port.status.overflow : undefined)}
  );
  expect(() => readStatus('proxy.status', hidden, [])).toThrow(
    'proxy.status.approximation must be enumerated; expose the producer keys'
  );
});

it('refuses Viewshed output aliasing the masked count of a real Simplify producer', () => {
  const {device: nodeDevice, graph, view} = createKernelAuditContext('reference-mask-status');
  try {
    const simplify = makeSimplifyProps(view, 1, 1);
    const maskedCount = view('uint32', 1);
    simplify.output.status = {...simplify.output.status, maskedCount};
    const producer = new GPUSplatSimplify(simplify);
    expect(producer.getCommandNodes(graph).length).toBeGreaterThan(0);
    expect(
      () =>
        new GPUSplatViewshed({
          frame: makePort(graph),
          targets: simplify.output.positions,
          targetStatus: simplify.output.status,
          output: {
            transmittance: view('float32', 1),
            targetStatus: view('uint32', 1),
            status: {visibleCount: maskedCount, candidateOverflow: view('uint32', 1)}
          }
        })
    ).toThrow(/visibleCount.*targetStatus\.maskedCount/);
  } finally {
    nodeDevice.destroy();
  }
});

it('refuses Change output aliasing gain count, loss count, or float volumes from an earlier Change', () => {
  const {device: nodeDevice, graph, view} = createKernelAuditContext('reference-change-status');
  try {
    const first = createSplatChangeAuditProps(view, 1, 1);
    const second = createSplatChangeAuditProps(view, 1, 1);
    expect(new GPUSplatChangeDetection(first).getCommandNodes(graph).length).toBeGreaterThan(0);
    const before = {
      ...second.before,
      surface: first.output.difference,
      validity: first.output.validity,
      surfaceStatus: first.output.status
    };
    for (const name of ['gainCount', 'lossCount', 'gainVolume', 'lossVolume'] as const) {
      const output = {
        ...second.output,
        status: {...second.output.status, [name]: first.output.status[name]}
      };
      expect(() => new GPUSplatChangeDetection({...second, before, output})).toThrow(
        `output.status.${name} and before.surfaceStatus.${name} must use distinct buffers`
      );
    }
  } finally {
    nodeDevice.destroy();
  }
});

it('refuses Fusion output aliasing the nonfinite count of an upstream Fusion', () => {
  const {device: nodeDevice, graph, view} = createKernelAuditContext('reference-fusion-status');
  try {
    const makeFusion = () => ({
      width: 1,
      height: 1,
      depthKind: 'z' as const,
      camera: getSplatNadirCamera(
        {width: 1, height: 1, westEdge: 0, northEdge: 1, cellSize: 1},
        {topElevation: 2, bottomElevation: 0}
      ),
      grid: {origin: [0, 0, 0] as const, dimensions: [1, 1, 1] as const, cellSize: 1},
      truncation: 1,
      maximumWeight: 1,
      depth: view('float32', 1),
      validity: view('uint32', 1),
      output: {
        distances: view('float32', 1),
        weights: view('float32', 1),
        status: {
          count: view('uint32', 1),
          nonfiniteDepthCount: view('uint32', 1),
          candidateOverflow: view('uint32', 1),
          invalidParameters: view('uint32', 1),
          precisionCullCount: view('uint32', 1),
          complete: view('uint32', 1)
        }
      }
    });
    const first = makeFusion();
    const second = makeFusion();
    expect(new GPUSplatTSDFFusion(first).getCommandNodes(graph).length).toBeGreaterThan(0);
    second.output.status.count = first.output.status.nonfiniteDepthCount;
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...second,
          pixelWeights: first.output.weights,
          weightStatus: first.output.status
        })
    ).toThrow(/output\.status\.count.*weightStatus\.nonfiniteDepthCount/);
  } finally {
    nodeDevice.destroy();
  }
});

function makePort(graph: GPUCommandGraph, rowCount = 2): GPUSplatFramePort {
  return {
    width: 7,
    height: 5,
    tileSize: 4,
    rowCount,
    cameraKind: 'orthographic',
    cameraParameters: createTransientView(
      graph,
      'camera',
      'float32',
      GPU_SPLAT_CAMERA_PARAMETER_LENGTH
    ),
    records: createTransientView(
      graph,
      'records',
      'float32',
      rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE
    ),
    tileOffsets: createTransientView(graph, 'offsets', 'uint32', 5),
    sceneRows: createTransientView(graph, 'pairs', 'uint32', rowCount * 4),
    status: {
      count: createTransientView(graph, 'count', 'uint32', 1),
      requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
      overflow: createTransientView(graph, 'overflow', 'uint32', 1),
      precisionCullCount: createTransientView(graph, 'precision-culls', 'uint32', 1)
    }
  };
}

it('counts both partial edge tiles and the sentinel offset even in an empty frame', () => {
  expect(getSplatTileLayout(7, 5, 4)).toEqual({tileColumns: 2, tileRows: 2, tileCount: 4});
  for (const rowCount of [0, 2]) {
    const graph = new GPUCommandGraph(device);
    expect(validateSplatFramePort('probe', makePort(graph, rowCount))).toEqual({
      tileColumns: 2,
      tileRows: 2,
      tileCount: 4
    });
  }
});

it('rejects dimensions, tile sizes and row counts just above their accepted ranges', () => {
  const frame = makePort(new GPUCommandGraph(device));
  expect(() =>
    validateSplatFramePort('probe', {...frame, width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  ).toThrow(/^probe width must be an integer in \[1, 8192\]/);
  expect(() =>
    validateSplatFramePort('probe', {...frame, height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  ).toThrow(/^probe height must be an integer in \[1, 8192\]/);
  expect(() =>
    validateSplatFramePort('probe', {...frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  ).toThrow(/^probe frame.tileSize must be an integer in \[1, 64\]/);
  expect(() => validateSplatFramePort('probe', {...frame, rowCount: 0x100000000})).toThrow(
    /^probe frame.rowCount must be an integer in \[0, 4294967295\]/
  );
  expect(() =>
    validateSplatFramePort('probe', {
      ...frame,
      cameraKind: 'unsupported'
    } as unknown as GPUSplatFramePort)
  ).toThrow(/^probe frame.cameraKind must be/);
});

it('validates buffer format and exact view and status lengths', () => {
  const graph = new GPUCommandGraph(device);
  const frame = makePort(graph);
  const wrongOffsets = createTransientView(graph, 'wrong-offset-format', 'float32', 5);
  expect(() =>
    validateSplatFramePort('probe', {
      ...frame,
      tileOffsets: wrongOffsets
    } as unknown as GPUSplatFramePort)
  ).toThrow(/^probe frame.tileOffsets must be packed, uint32-aligned uint32/);
  const noSentinel = createTransientView(graph, 'no-sentinel', 'uint32', 4);
  expect(() => validateSplatFramePort('probe', {...frame, tileOffsets: noSentinel})).toThrow(
    /^probe frame.tileOffsets must have 5 rows/
  );
  expect(() => validateSplatFramePort('probe', {...frame, rowCount: 3})).toThrow(
    /^probe frame.records must have 24 rows/
  );
  expect(() =>
    validateSplatFramePort('probe', {...frame, cameraParameters: frame.records})
  ).toThrow(/^probe frame.cameraParameters must have 24 rows/);
  expect(() =>
    validateSplatFramePort('probe', {
      ...frame,
      status: {...frame.status, invalidCount: frame.tileOffsets}
    })
  ).toThrow(/^probe frame.status.invalidCount must have 1 rows/);
  const invalidCount = createTransientView(graph, 'invalid-count', 'uint32', 1);
  expect(
    validateSplatFramePort('probe', {...frame, status: {...frame.status, invalidCount}}).tileCount
  ).toBe(4);
});

it.each([
  'complete',
  'candidateOverflow',
  'unresolvedCount'
] as const)('rejects an empty frame with supplied %s, including an inherited scalar', name => {
  const graph = new GPUCommandGraph(device);
  const frame = makePort(graph, 0);
  frame.width = frame.height = frame.tileSize = 1;
  frame.tileOffsets = createTransientView(graph, 'empty-offsets', 'uint32', 2);
  const certificate = createTransientView(graph, 'certificate', 'uint32', 1);
  for (const status of [
    {...frame.status, [name]: certificate},
    Object.assign(Object.create({[name]: certificate}), frame.status)
  ]) {
    expect(() => validateSplatFramePort('probe', {...frame, status})).toThrow(
      `probe frame.status.${name} is unsupported`
    );
    expect(() => snapshotSplatFrameStatus('probe', status)).toThrow(
      `probe frame.status.${name} is unsupported`
    );
  }
});

it('snapshots present projection evidence and validates its packed uint32 shape', () => {
  const graph = new GPUCommandGraph(device);
  const frame = makePort(graph, 0);
  const precisionCullCount = createTransientView(graph, 'projection-precision', 'uint32', 1);
  const {count, requiredCount, overflow} = frame.status;
  const status = Object.assign(Object.create({precisionCullCount}), {
    count,
    requiredCount,
    overflow
  });
  expect(snapshotSplatFrameStatus('probe', status).precisionCullCount).toBe(precisionCullCount);
  expect(() =>
    snapshotSplatFrameStatus('probe', {
      ...frame.status,
      precisionCullCount: createTransientView(graph, 'wide-precision', 'uint32', 2)
    })
  ).toThrow('probe frame.status.precisionCullCount must have 1 rows');
});
