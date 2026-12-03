// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {compileProjectionProgram} from '@luma.gl/graph/gpu-project';
import {expect, it, vi} from 'vitest';
import {
  GPURasterReprojection,
  type GPURasterReprojectionMethod
} from '../../src/raster-analysis/gpu-raster-reprojection';
import {
  GPURasterTileReprojection,
  type GPURasterTileReprojectionProps
} from '../../src/raster-analysis/gpu-raster-tile-reprojection';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../utils/gpu-contributor-test-utils';
import {sampleRasterOnCPU} from './raster-reprojection-window-oracle';

function createCase() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const sourceGrid = {
    width: 3,
    height: 2,
    affine: [1, 0, 0, 0, -1, 0] as const,
    pixelInterpretation: 'point' as const
  };
  const input = {
    id: 'tile',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: createTransientView(graph, 'tile', 'float32', 6)}
  };
  const props = {
    id: 'window-warp',
    sourceGrid,
    destinationGrid: {...sourceGrid, width: 1, height: 1},
    input,
    sources: [{pixelBounds: [0, 0, 3, 2] as const, input}],
    maximumSourceWindowCellCount: 2,
    output: {
      values: createTransientView(graph, 'values', 'float32', 1),
      validity: createTransientView(graph, 'validity', 'uint32', 1),
      status: {candidateOverflow: createTransientView(graph, 'overflow', 'uint32', 1)}
    }
  };
  return {graph, props};
}

it('refuses invalid window capacity, status, and unsupported source shapes at construction', () => {
  const {graph, props} = createCase();
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  const create = (overrides: Partial<GPURasterTileReprojectionProps>) =>
    new GPURasterTileReprojection({...props, ...overrides});
  try {
    for (const maximumSourceWindowCellCount of [0, -1, 1.5, Infinity, NaN, 7]) {
      expect(() => create({maximumSourceWindowCellCount})).toThrow(
        /^window-warp maximumSourceWindowCellCount must be an integer in \[1, 6\]/
      );
    }
    expect(() => create({maximumSourceWindowCellCount: undefined})).toThrow(
      /^window-warp maximumSourceWindowCellCount and output.status.candidateOverflow must be supplied together/
    );
    expect(() => create({output: {...props.output, status: undefined}})).toThrow(
      /^window-warp maximumSourceWindowCellCount and output.status.candidateOverflow must be supplied together/
    );
    const nullStatus = null as unknown as typeof props.output.status;
    expect(() => create({output: {...props.output, status: nullStatus}})).toThrow(
      /^window-warp output.status must be an object containing candidateOverflow/
    );
    const unsupportedStatus = {...props.output.status, complete: props.output.validity};
    expect(() => create({output: {...props.output, status: unsupportedStatus}})).toThrow(
      /^window-warp output.status.complete has no writer; supported fields: candidateOverflow/
    );
    expect(() =>
      create({output: {...props.output, status: {} as typeof props.output.status}})
    ).toThrow(/^window-warp output.status.candidateOverflow must be a data graph view of uint32/);
    const wrongFormat = props.output
      .values as unknown as typeof props.output.status.candidateOverflow;
    expect(() =>
      create({output: {...props.output, status: {candidateOverflow: wrongFormat}}})
    ).toThrow(/^window-warp output.status.candidateOverflow.*uint32/);
    const longStatus = createTransientView(graph, 'long-status', 'uint32', 2);
    expect(() =>
      create({output: {...props.output, status: {candidateOverflow: longStatus}}})
    ).toThrow(/^window-warp output.status.candidateOverflow must have 1 rows/);
    expect(() => create({sourceGrid: {...props.sourceGrid, width: 2 ** 24 + 1}})).toThrow(
      /^window-warp sourceGrid.width must be at most 16777216/
    );
    expect(() => create({sourceGrid: {...props.sourceGrid, height: 2 ** 24 + 1}})).toThrow(
      /^window-warp sourceGrid.height must be at most 16777216/
    );
    expect(() =>
      create({destinationGrid: {...props.destinationGrid, width: 65536, height: 32768}})
    ).toThrow(
      /^window-warp destinationGrid cell count with automatic source window must be at most 2147483647/
    );
    // A distinct short buffer reaches the tile-length validator instead of the alias validator.
    const shortTile = {
      ...props.input,
      storage: {
        ...props.input.storage,
        values: createTransientView(graph, 'short-tile', 'float32', 1)
      }
    };
    expect(() => create({sources: [{...props.sources[0], input: shortTile}]})).toThrow(
      /^window-warp sources.0.input.storage.values must have 6 rows/
    );
    expect(() =>
      create({sources: [{...props.sources[0], input: {...props.input, validity: longStatus}}]})
    ).toThrow(/^window-warp sources.0.input.validity must have 6 rows/);
    // Only the two deliberately created test views allocated buffers.
    expect(allocate).toHaveBeenCalledTimes(2);
  } finally {
    allocate.mockRestore();
    graph.device.destroy();
  }
});

it('validates the new method names and keeps exact labels restricted to nearest', () => {
  const {graph, props} = createCase();
  const labels = createTransientView(graph, 'labels', 'uint32', 1);
  const input = {
    ...props.input,
    format: 'uint32' as const,
    storage: {
      ...props.input.storage,
      values: createTransientView(graph, 'native-tile', 'uint32', 6)
    }
  };
  try {
    const method = 'lanczos' as GPURasterReprojectionMethod;
    for (const Contributor of [GPURasterReprojection, GPURasterTileReprojection]) {
      expect(() => new Contributor({...props, method})).toThrow(
        /^window-warp method must be nearest, bilinear, cubic, lanczos-3 \(got lanczos\)/
      );
      expect(
        () =>
          new Contributor({
            ...props,
            input,
            method: 'cubic',
            output: {...props.output, labels}
          })
      ).toThrow(/^window-warp method must be nearest for output.labels \(got cubic\)/);
    }
  } finally {
    graph.device.destroy();
  }
});

it.each([
  false,
  true
])('rejects bad buffer metadata at construction (automatic window: %s)', useWindow => {
  const {graph, props} = createCase();
  const input = {
    id: 'native-tile',
    format: 'uint32' as const,
    storage: {
      kind: 'buffer' as const,
      values: createTransientView(graph, 'native-tile', 'uint32', 1)
    }
  };
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  const construct = (metadata: {scale?: number; offset?: number; noDataValue?: number}) =>
    new GPURasterTileReprojection({
      ...props,
      maximumSourceWindowCellCount: useWindow ? 1 : undefined,
      output: {...props.output, status: useWindow ? props.output.status : undefined},
      sources: [{pixelBounds: [2, 1, 3, 2], input: {...input, ...metadata}}]
    });
  try {
    expect(() => construct({noDataValue: -1})).toThrow(
      /^window-warp sources\.0\.input\.noDataValue must be an integer in \[0, 4294967295\]/
    );
    expect(() => construct({scale: NaN})).toThrow(
      /^window-warp sources\.0\.input\.scale must be a finite number/
    );
    expect(() => construct({offset: Number.MAX_VALUE})).toThrow(
      /^window-warp sources\.0\.input\.offset must be a finite number/
    );
    expect(() => construct({noDataValue: 0xffffffff, scale: 2, offset: -1})).not.toThrow();
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
    graph.device.destroy();
  }
});

it('checks the destination coordinate plane against the device limit before allocating scratch', () => {
  const {graph, props} = createCase();
  const contributor = new GPURasterTileReprojection({
    ...props,
    destinationGrid: {...props.destinationGrid, width: 17},
    output: {
      ...props.output,
      values: createTransientView(graph, 'many-values', 'float32', 17),
      validity: createTransientView(graph, 'many-validity', 'uint32', 17)
    }
  });
  Object.defineProperty(graph.device, 'limits', {
    value: {...graph.device.limits, maxStorageBufferBindingSize: 135}
  });
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  try {
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^window-warp window coordinates scratch needs 136 bytes in one binding \(limit 135\)/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
    contributor.destroy();
    graph.device.destroy();
  }
});

it('declares projection, bounds reduction, and clipped routes before sampling within the budget', () => {
  const {graph, props} = createCase();
  const contributor = new GPURasterTileReprojection({
    ...props,
    method: 'lanczos-3',
    inverseProjection: compileProjectionProgram({precision: 'double-single', operations: []})
  });
  try {
    const nodes = contributor.getCommandNodes(graph);
    const identifiers = nodes.map(node => node.id);
    expect(identifiers[0]).toBe('window-warp-sample-window-candidates');
    expect(identifiers.filter(id => id?.endsWith('-finalize'))).toHaveLength(4);
    const publishIndex = identifiers.indexOf('window-warp-sample-window-publish');
    const routeIndex = identifiers.indexOf('window-warp-route-0');
    expect(publishIndex).toBeGreaterThanOrEqual(0);
    expect(routeIndex).toBeGreaterThanOrEqual(0);
    expect(publishIndex).toBeLessThan(routeIndex);
    expect(identifiers.at(-1)).toBe('window-warp-sample-sample');
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    const coordinates = kernels.get('window-warp-sample-window-candidates')!;
    const sample = kernels.get('window-warp-sample-sample')!;
    expect(coordinates).toContain('projection_raster_project');
    expect(coordinates).toContain('sub_fp64(projected.position.xy');
    expect(sample).toContain('reprojectionWeight');
    expect(sample).toContain('coordinates[coordinatesOffset + 2u * index]');
    expect(sample).not.toContain('projection_raster_project');
    expect(kernels.get('window-warp-route-0')).toContain('(cell.y - windowTop) * windowWidth');
    for (const {source} of kernels.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    }
  } finally {
    contributor.destroy();
    graph.device.destroy();
  }
});

it('releases a failed projection upload through the windowed contributor', () => {
  const {graph, props} = createCase();
  const {device} = graph;
  const contributor = new GPURasterTileReprojection({
    ...props,
    method: 'lanczos-3',
    inverseProjection: compileProjectionProgram({precision: 'double-single', operations: []})
  });
  const uploadFailure = new Error('window projection upload failed');
  const cleanupFailure = new Error('window projection cleanup refused');
  const createBuffer = device.createBuffer.bind(device);
  const projectionBufferId = 'window-warp-sample-projection-parameters';
  let allowCleanup = false;
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(descriptor => {
    const buffer = createBuffer(descriptor);
    if (buffer.id === projectionBufferId) {
      const release = buffer.destroy.bind(buffer);
      vi.spyOn(buffer, 'write').mockImplementation(() => {
        throw uploadFailure;
      });
      vi.spyOn(buffer, 'destroy').mockImplementation(() => {
        if (!allowCleanup) throw cleanupFailure;
        release();
      });
    }
    return buffer;
  });
  try {
    const register = vi.fn(() => contributor.getCommandNodes(graph));
    expect(register).toThrow(
      'window-warp-sample projection parameter allocation and cleanup failed'
    );
    expect(register.mock.results[0].value).toMatchObject({cause: uploadFailure});
    const affine = allocations.mock.results.find(
      result => result.value?.id === 'window-warp-sample-affine-parameters'
    )?.value;
    const projection = allocations.mock.results.find(
      result => result.value?.id === projectionBufferId
    )?.value;
    expect(affine?.destroyed).toBe(true);
    expect(projection?.destroyed).toBe(false);
    expect(() => contributor.destroy()).toThrow(/parameter buffer cleanup is pending for 1 buffer/);
    allowCleanup = true;
    contributor.destroy();
    expect(projection?.destroyed).toBe(true);
  } finally {
    allowCleanup = true;
    try {
      contributor.destroy();
    } finally {
      allocations.mockRestore();
      device.destroy();
    }
  }
});

it('derives signed lobes, negative-only normalization, and cancellation independently', () => {
  const impulse = (column: number, row: number) =>
    row === 0 && column >= 0 && column <= 5 ? (column === 1 ? 16 : 0) : undefined;
  // At x=2.5, a tap 1.5 cells away has Keys coefficient -1/16. Bilinear sees no impulse.
  expect(sampleRasterOnCPU(impulse, 2.5, 0, 'cubic', 'propagate')).toBe(-1);
  expect(sampleRasterOnCPU(impulse, 2.5, 0, 'bilinear', 'propagate')).toBe(0);
  // At the same offset Lanczos-3 has coefficient -4/(3*pi²) before normalization.
  const lanczosNormalization =
    2 * (6 / Math.PI ** 2 - 4 / (3 * Math.PI ** 2) + 6 / (25 * Math.PI ** 2));
  expect(sampleRasterOnCPU(impulse, 2.5, 0, 'lanczos-3', 'propagate')).toBeCloseTo(
    -64 / (3 * Math.PI ** 2 * lanczosNormalization),
    12
  );
  const onlyOneNegativeTap = (column: number, row: number) =>
    column === 1 && row === 0 ? 16 : undefined;
  expect(sampleRasterOnCPU(onlyOneNegativeTap, 2.5, 0, 'cubic', 'renormalize')).toBe(16);
  expect(sampleRasterOnCPU(onlyOneNegativeTap, 2.5, 0, 'cubic', 'propagate')).toBeNaN();
  expect(sampleRasterOnCPU(onlyOneNegativeTap, 1, 0, 'lanczos-3', 'propagate')).toBe(16);
  const almostCancelled = (column: number, row: number) =>
    row === 0 && (column === 0 || column === 2) ? 4 : undefined;
  expect(sampleRasterOnCPU(almostCancelled, 1 - 2 ** -22, 0, 'cubic', 'renormalize')).toBeNaN();
});

it.each([
  ['cubic', 2 ** -30, 1],
  ['cubic', 2 ** -30, 2],
  ['lanczos-3', 2 ** -30, 1],
  ['lanczos-3', 2 ** -30, 3],
  ['cubic', -(2 ** -30), 1],
  ['lanczos-3', -(2 ** -30), 1]
] as const)('keeps the lone %s weight at %s for column %s in the CPU oracle', (method, position, tapColumn) => {
  const lookup = (column: number, row: number) =>
    column === tapColumn && row === 0 ? 8 : undefined;
  expect(sampleRasterOnCPU(lookup, position, 0, method, 'renormalize')).toBe(8);
});
