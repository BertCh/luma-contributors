// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it, vi} from 'vitest';
import {
  GPURasterWaveletTransform,
  getGPURasterWaveletLayout,
  type GPURasterWaveletTransformProps
} from '../../../src/raster-analysis/wavelet-transform/index';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createRasterContributorFixture} from '../raster-grid/raster-contributor-test-fixture';
import {decomposeRasterOnCPU, reconstructRasterOnCPU} from './wavelet-transform-reference';

function createFixture(width = 5, height = 3) {
  const {graph, grid, view} = createRasterContributorFixture(width, height);
  const inputValues = createTransientView(graph, 'wavelet-input', 'sint32', width * height);
  const outputValues = createTransientView(graph, 'wavelet-output', 'sint32', width * height);
  const props = {
    id: 'test-wavelet',
    grid,
    input: {id: 'input', format: 'sint32', storage: {kind: 'buffer', values: inputValues}},
    direction: 'forward',
    levelCount: 2,
    output: {
      values: outputValues,
      status: {complete: view('uint32', 1), overflow: view('uint32', 1)}
    }
  } satisfies GPURasterWaveletTransformProps;
  return {graph, props, view};
}

it('derives fixed odd-size atlas rectangles and retains singleton axes', () => {
  const {graph, props} = createFixture();
  try {
    expect(getGPURasterWaveletLayout(props.grid, 3)).toEqual({
      rowStride: 5,
      length: 15,
      levels: [
        {level: 0, width: 5, height: 3},
        {level: 1, width: 3, height: 2},
        {level: 2, width: 2, height: 1},
        {level: 3, width: 1, height: 1}
      ]
    });
    expect(getGPURasterWaveletLayout({...props.grid, width: 1, height: 1}, 0).length).toBe(1);
    expect(() => getGPURasterWaveletLayout(props.grid, 4)).toThrow(
      /^raster-wavelet-transform levelCount must be an integer in \[0, 3\]/
    );
  } finally {
    graph.device.destroy();
  }
});

it('captures the public layout grid once, even when a later width read would differ', () => {
  let widthReads = 0;
  const layout = getGPURasterWaveletLayout(
    {
      get width() {
        widthReads += 1;
        return widthReads === 1 ? 5 : 3;
      },
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    },
    1
  );
  expect(widthReads).toBe(1);
  expect(layout).toEqual({
    rowStride: 5,
    length: 5,
    levels: [
      {level: 0, width: 5, height: 1},
      {level: 1, width: 3, height: 1}
    ]
  });
});

it('matches hand-derived signed lifting, nested bands, and the JPEG 2000 axis order', () => {
  // First level gives [2, 0, 2 | -3, -7]; the second splits [2, 0, 2] into [1, 1 | -2].
  const oddLine = [3, -1, 2, -4, 5];
  const nested = [1, 1, -2, -3, -7];
  expect(decomposeRasterOnCPU(oddLine, 5, 1, 2)).toEqual(nested);
  expect(reconstructRasterOnCPU(nested, 5, 1, 2, 0)).toEqual(oddLine);
  expect(reconstructRasterOnCPU(nested, 5, 1, 2, 1)).toEqual([2, 0, 2]);
  expect(reconstructRasterOnCPU(nested, 5, 1, 2, 2)).toEqual([1, 1]);
  // Columns give [1, -1; 1, 2]. Lifting the rows first would give -1 in HL, rather than -2.
  expect(decomposeRasterOnCPU([0, -2, 1, 0], 2, 2, 1)).toEqual([0, -2, 2, 1]);
  expect(reconstructRasterOnCPU([0, -2, 2, 1], 2, 2, 1)).toEqual([0, -2, 1, 0]);
  // Linear interior predicts exactly; the even-length end reflects to the last even sample.
  expect(decomposeRasterOnCPU([-7, -4, -1, 2, 5, 8], 6, 1, 1)).toEqual([-7, -1, 6, 0, 0, 3]);
  expect(decomposeRasterOnCPU([-7, -4, -1, 2, 5], 1, 5, 1)).toEqual([-7, -1, 5, 0, 0]);
});

it('rejects invalid shape, direction, format, calibration, status, and aliases at construction', () => {
  const {graph, props, view} = createFixture();
  const {input, output} = props;
  const shortValues = createTransientView(graph, 'short', 'sint32', 14);
  const stridedValues = graph.createDataView(input.storage.values.buffer, {
    format: 'sint32',
    length: 7,
    byteStride: 8
  });
  const reject = (override: object, reason: string) => {
    expect(() => new GPURasterWaveletTransform({...props, ...override})).toThrow(
      `test-wavelet ${reason}`
    );
  };
  try {
    reject({grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers');
    reject(
      {grid: {...props.grid, affine: [1, 0, 0, 0, Infinity, 0]}},
      'grid affine must be six finite values'
    );
    reject(
      {grid: {...props.grid, pixelInterpretation: 'unknown'}},
      'grid.pixelInterpretation must be area or point'
    );
    reject({levelCount: 1.5}, 'levelCount must be an integer in [0, 3]');
    reject({direction: 'backward'}, 'direction must be forward or inverse');
    reject({reconstructionLevel: 1}, 'reconstructionLevel must be omitted for forward transforms');
    reject(
      {direction: 'inverse', reconstructionLevel: 3},
      'reconstructionLevel must be an integer in [0, 2]'
    );
    reject(
      {
        direction: 'inverse',
        reconstructionLevel: 1,
        grid: {...props.grid, affine: [Number.MAX_VALUE, 0, 0, 0, 1, 0]}
      },
      'reconstructionGrid.affine must contain six finite coefficients'
    );
    reject({input: {...input, format: 'uint32'}}, 'input.format must be sint32');
    reject({input: {...input, storage: {kind: 'texture'}}}, 'input.storage.kind must be buffer');
    reject({input: {...input, validity: view('uint32')}}, 'input.validity must be omitted');
    reject({input: {...input, noDataValue: -1}}, 'input.noDataValue must be omitted');
    reject({input: {...input, scale: 2}}, 'input.scale must be 1 or omitted');
    reject({input: {...input, offset: 1}}, 'input.offset must be 0 or omitted');
    reject(
      {input: {...input, storage: {...input.storage, values: shortValues}}},
      'input.storage.values must have 15 rows'
    );
    reject(
      {input: {...input, storage: {...input.storage, values: stridedValues}}},
      'input.storage.values must be packed, uint32-aligned sint32'
    );
    reject(
      {output: {...output, values: view('uint32')}},
      'output.values must be packed, uint32-aligned sint32'
    );
    reject({output: {...output, values: shortValues}}, 'output.values must have 15 rows');
    reject({direction: 'inverse', reconstructionLevel: 1}, 'output.values must have 6 rows');
    reject({output: {values: output.values}}, 'output.status must supply complete and overflow');
    reject(
      {output: {...output, status: {...output.status, iterationCount: view('uint32', 1)}}},
      'output.status.iterationCount is unsupported'
    );
    reject(
      {output: {...output, status: {complete: output.status.complete}}},
      'output.status.overflow must be one packed view'
    );
    reject(
      {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    );
    reject(
      {inputStatus: {...output.status, overflow: view('float32', 1)}},
      'inputStatus.overflow must be packed, uint32-aligned uint32'
    );
    reject(
      {output: {...output, values: input.storage.values}},
      'outputs must not share buffers with inputs'
    );
    reject({inputStatus: output.status}, 'outputs must not share buffers with inputs');
    reject(
      {output: {...output, status: {...output.status, overflow: output.status.complete}}},
      'output.status.complete chunk 0 and output.status.overflow chunk 0 logical byte ranges must not overlap'
    );
  } finally {
    graph.device.destroy();
  }
});

it('names malformed required containers and affine values before dereferencing them', () => {
  const {graph, props} = createFixture();
  const reject = (override: object, reason: string) => {
    expect(() => new GPURasterWaveletTransform({...props, ...override})).toThrow(
      `test-wavelet ${reason}`
    );
  };
  try {
    expect(() => new GPURasterWaveletTransform(null as never)).toThrow(
      /^raster-wavelet-transform props must be a wavelet transform configuration object/
    );
    reject({grid: null}, 'grid must be a raster metadata object');
    reject(
      {grid: {...props.grid, affine: null}},
      'grid.affine must be an array of six finite coefficients'
    );
    reject({input: null}, 'input must be a sint32 raster band object');
    reject(
      {input: {...props.input, storage: null}},
      'input.storage must be a buffer storage object'
    );
    reject({output: null}, 'output must be an object with values and status');
  } finally {
    graph.device.destroy();
  }
});

it('snapshots construction fields and declares bounded passes with the promised node count', () => {
  const {graph, props, view} = createFixture();
  try {
    const originalComplete = props.output.status.complete;
    const contributor = new GPURasterWaveletTransform(props);
    props.grid.width = 9;
    props.levelCount = 12;
    const replacementComplete = view('uint32', 3);
    props.output.status.complete = replacementComplete;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'test-wavelet-clear-overflow',
      'test-wavelet-level-1-column',
      'test-wavelet-level-1-row',
      'test-wavelet-level-2-column',
      'test-wavelet-level-2-row',
      'test-wavelet-publish-status'
    ]);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(contributor.layout.levels[0]).toEqual({level: 0, width: 5, height: 3});
    const publish = nodes.find(node => node.id === 'test-wavelet-publish-status');
    const writableViews = publish?.resources?.flatMap(resource =>
      'buffer' in resource && resource.usage === 'storage-read-write' ? [resource.buffer] : []
    );
    expect(writableViews?.includes(originalComplete)).toBe(true);
    expect(writableViews?.includes(replacementComplete)).toBe(false);
    const sources = getGPUCommandNodeKernelSources(nodes);
    for (const {id, source} of sources) {
      expect(findReservedIdentifiers(stripWGSLComments(source)), id).toEqual([]);
    }
    const liftingSources = sources.filter(({id}) => id.includes('-level-'));
    expect(liftingSources).toHaveLength(4);
    for (const {source} of liftingSources) {
      expect(source).toContain('array<i32>');
      expect(source).toContain('atomicOr');
      expect(source).not.toMatch(/\b(?:for|while|loop|workgroupBarrier|f32)\b/);
    }
  } finally {
    graph.device.destroy();
  }
});

it.each([
  {maximumWorkgroupSize: 128, maximumInvocations: 128},
  {maximumWorkgroupSize: 128, maximumInvocations: 256},
  {maximumWorkgroupSize: 192, maximumInvocations: 256},
  {maximumWorkgroupSize: 256, maximumInvocations: 192}
])('bounds copy and lifting declarations by both device limits ($maximumWorkgroupSize, $maximumInvocations)', limits => {
  const {graph, props} = createFixture(129, 1);
  try {
    Object.defineProperty(graph.device, 'limits', {
      value: {
        ...graph.device.limits,
        maxComputeWorkgroupSizeX: limits.maximumWorkgroupSize,
        maxComputeInvocationsPerWorkgroup: limits.maximumInvocations
      }
    });
    const copyNodes = new GPURasterWaveletTransform({
      ...props,
      id: 'copy-wavelet',
      levelCount: 0
    }).getCommandNodes(graph);
    expect(copyNodes.map(node => node.id)).toEqual([
      'copy-wavelet-clear-overflow',
      'copy-wavelet-copy-rectangle',
      'copy-wavelet-publish-status'
    ]);
    const liftingNodes = new GPURasterWaveletTransform({
      ...props,
      id: 'lift-wavelet',
      levelCount: 1
    }).getCommandNodes(graph);
    const columnNode = liftingNodes.find(node => node.id === 'lift-wavelet-level-1-column');
    for (const node of [copyNodes[1], columnNode]) {
      expect(node?.type === 'compute' ? node.kernel?.workgroupSize : undefined).toEqual([
        128, 1, 1
      ]);
      expect(node?.workload).toMatchObject({maximumInvocationCount: 129, maximumWorkgroupCount: 2});
    }
  } finally {
    graph.device.destroy();
  }
});

it('preflights the larger spatial axis before allocating scratch and allows retry', () => {
  const {graph, props} = createFixture(129, 1);
  try {
    const contributor = new GPURasterWaveletTransform({...props, levelCount: 1});
    const limits = {...graph.device.limits, maxComputeInvocationsPerWorkgroup: 192};
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    Object.defineProperty(graph.device, 'limits', {
      configurable: true,
      value: {...limits, maxComputeWorkgroupsPerDimension: 1}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^test-wavelet requires 2 workgroups, exceeding the 3D dispatch limit \(maxComputeWorkgroupsPerDimension 1\)/
    );
    expect(allocate).not.toHaveBeenCalled();

    Object.defineProperty(graph.device, 'limits', {
      value: {...limits, maxComputeWorkgroupsPerDimension: 2}
    });
    expect(contributor.getCommandNodes(graph)).toHaveLength(4);
    expect(allocate).toHaveBeenCalledTimes(2);
  } finally {
    graph.device.destroy();
  }
});

it.each([
  0, 1
])('checks published raster metadata before reconstructing at level %i', reconstructionLevel => {
  const {graph, props} = createFixture(2, 2);
  try {
    const coarseValues = createTransientView(graph, 'coarse', 'sint32', 1);
    const output =
      reconstructionLevel === 0 ? props.output : {...props.output, values: coarseValues};
    const grid: GPURasterMetadata = {...props.grid, level: 4, levelZeroOrigin: [9, 17]};
    const reconstruct = (gridOverride = grid) =>
      new GPURasterWaveletTransform({
        ...props,
        grid: gridOverride,
        output,
        levelCount: reconstructionLevel,
        direction: 'inverse',
        reconstructionLevel
      });
    expect(() => reconstruct({...grid, affine: [1, 2, 0, 2, 4, 0]})).toThrow(
      /^test-wavelet grid\.affine must be invertible with a finite, nonzero determinant/
    );
    expect(() => reconstruct({...grid, level: -1})).toThrow(
      /^test-wavelet grid\.level must be an integer in \[0, 9007199254740991\]/
    );
    expect(() => reconstruct({...grid, levelZeroOrigin: [NaN, 0]})).toThrow(
      /^test-wavelet grid\.levelZeroOrigin must contain two finite coordinates/
    );
    const metadata = reconstruct().reconstructionGrid!;
    const raster = new GPURaster({
      metadata,
      bands: [{...props.input, storage: {kind: 'buffer', values: output.values}}]
    });
    expect(raster.pixelCount).toBe(reconstructionLevel === 0 ? 4 : 1);
    expect(raster.metadata.level).toBe(4 + reconstructionLevel);
    expect(raster.metadata.levelZeroOrigin).toEqual([9, 17]);
  } finally {
    graph.device.destroy();
  }
});

it('refuses a coarse affine with finite coefficients and an overflowing determinant', () => {
  const {graph, props} = createFixture(2, 2);
  try {
    const grid = {...props.grid, affine: [1e154, 0, 0, 0, 1e154, 0] as const};
    expect(getGPURasterWaveletLayout(grid, 1).length).toBe(4);
    expect(
      () =>
        new GPURasterWaveletTransform({
          ...props,
          grid,
          direction: 'inverse',
          levelCount: 1,
          reconstructionLevel: 1,
          output: {...props.output, values: createTransientView(graph, 'coarse', 'sint32', 1)}
        })
    ).toThrow(
      /^test-wavelet reconstructionGrid\.affine must be invertible with a finite, nonzero determinant/
    );
  } finally {
    graph.device.destroy();
  }
});

it('anchors coarse area pixel centers and schedules inverse passes in reverse order', () => {
  const {graph, props} = createFixture();
  try {
    const inverseProps = {
      ...props,
      grid: {...props.grid, affine: [2, -1, 10, 1, -4, 20] as const, level: 5},
      direction: 'inverse',
      reconstructionLevel: 1,
      output: {...props.output, values: createTransientView(graph, 'coarse', 'sint32', 6)}
    } satisfies GPURasterWaveletTransformProps;
    const contributor = new GPURasterWaveletTransform(inverseProps);
    expect(contributor.reconstructionGrid).toMatchObject({
      width: 3,
      height: 2,
      level: 6,
      affine: [4, -2, 9.5, 2, -8, 21.5]
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toEqual([
      'test-wavelet-clear-overflow',
      'test-wavelet-copy-rectangle',
      'test-wavelet-level-2-row',
      'test-wavelet-level-2-column',
      'test-wavelet-publish-status'
    ]);
    const point = new GPURasterWaveletTransform({
      ...inverseProps,
      grid: {...inverseProps.grid, pixelInterpretation: 'point'}
    });
    expect(point.reconstructionGrid?.affine).toEqual([4, -2, 10, 2, -8, 20]);
    expect(
      () =>
        new GPURasterWaveletTransform({
          ...inverseProps,
          grid: {...inverseProps.grid, level: Number.MAX_SAFE_INTEGER}
        })
    ).toThrow(
      /^test-wavelet reconstructionGrid\.level must be an integer in \[0, 9007199254740991\]/
    );
  } finally {
    graph.device.destroy();
  }
});

it('preflights oversized bindings before declaring scratch', () => {
  const {graph, props} = createFixture();
  try {
    const contributor = new GPURasterWaveletTransform(props);
    Object.defineProperty(graph.device, 'limits', {
      value: {...graph.device.limits, maxStorageBufferBindingSize: 32}
    });
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /test-wavelet .*input\.storage\.values.*limit 32/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    graph.device.destroy();
  }
});
