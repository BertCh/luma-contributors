// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUGeometryQuantizationParameterValues,
  GPUGeometryQuantization,
  type GPUGeometryQuantizationProps
} from '../../../src/gpu-spatial-analysis/geometry-quantization/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CODEC_EXTENT,
  CODEC_FEATURES,
  computeGeometryQuantizationOracle,
  MIDPOINT_FEATURES,
  NESTED_RING_FEATURES,
  NOTCHED_SHELL_FEATURES,
  SHORT_EDGE_FEATURES,
  UNSAMPLED_GAPS_FEATURES,
  readCodecGridPositions,
  REVERSE_DISTANCE_EXTENT,
  REVERSE_DISTANCE_FEATURES
} from './geometry-quantization-oracle';
import {createCodecOutput, type CreateCodecView} from './geometry-quantization-test-utils';

function createProps(graph: GPUCommandGraph): GPUGeometryQuantizationProps {
  const view: CreateCodecView = (name, format, length) =>
    createTransientView(graph, name, format, length);
  return {
    id: 'codec',
    positions: view('positions', 'float32x2', 16),
    featureOffsets: view('feature-offsets', 'uint32', 5),
    partOffsets: view('part-offsets', 'uint32', 6),
    partKinds: view('part-kinds', 'uint32', 5),
    parameters: view('parameters', 'float32', 6),
    output: createCodecOutput(view, 16, 5, 4, [16, 2])
  };
}

it('packs bounds and all level tolerances, validating their float32 representation', () => {
  const pack = getGPUGeometryQuantizationParameterValues;
  expect(Array.from(pack({extent: CODEC_EXTENT, tolerances: [0, 40]}))).toEqual([
    0, 0, 255, 255, 0, 40
  ]);
  expect(() => pack({extent: CODEC_EXTENT, tolerances: []})).toThrow(
    /GPUGeometryQuantization tolerances length.*\[1, 4\]/
  );
  expect(() => pack({extent: CODEC_EXTENT, tolerances: [-1]})).toThrow(
    /GPUGeometryQuantization tolerances\[0\].*\[0, Infinity\]/
  );
  expect(() => pack({extent: [0, 0, Infinity, 1], tolerances: [0]})).toThrow(
    /GPUGeometryQuantization extent\[2\].*finite/
  );
  expect(() => pack({extent: [2 ** 19, 0, 2 ** 19 + 0.001, 1], tolerances: [0]})).toThrow(
    /GPUGeometryQuantization extent axis 0 span must be at least/
  );
});

it('refuses invalid layouts, caps, aliasing, unsupported status and unsupported coordinates', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const {output} = props;
    const [firstLevel, secondLevel] = output.levels;
    const construct = (overrides: Partial<GPUGeometryQuantizationProps>) =>
      new GPUGeometryQuantization({...props, ...overrides});
    const withLevel = (overrides: Partial<typeof firstLevel>) =>
      construct({output: {...output, levels: [{...firstLevel, ...overrides}, secondLevel]}});
    expect(() =>
      construct({
        positions: createTransientView(
          graph,
          'wrong-format-positions',
          'float32',
          16
        ) as unknown as GPUGeometryQuantizationProps['positions']
      })
    ).toThrow(/codec positions.*float32x2/);
    expect(() =>
      construct({
        positions: createTransientView(graph, 'oversized-positions', 'float32x2', 32768)
      })
    ).toThrow(/codec positions rows.*\[1, 32767\]/);
    expect(() =>
      construct({
        partKinds: createTransientView(graph, 'too-many-parts', 'uint32', 17)
      })
    ).toThrow(/codec partKinds rows.*\[1, 16\]/);
    expect(() =>
      construct({
        featureOffsets: createTransientView(graph, 'too-many-features', 'uint32', 7)
      })
    ).toThrow(/codec featureOffsets rows.*\[2, 6\]/);
    expect(() => construct({partOffsets: props.featureOffsets})).toThrow(
      /codec partOffsets.*6 rows/
    );
    expect(() =>
      construct({
        parameters: createTransientView(graph, 'short-parameters', 'float32', 5)
      })
    ).toThrow(/codec parameters.*6 rows/);
    expect(() => construct({output: {...output, levels: []}})).toThrow(
      /codec output.levels length.*\[1, 4\]/
    );
    expect(() =>
      construct({
        output: {
          ...output,
          levels: undefined as unknown as typeof output.levels
        }
      })
    ).toThrow(/codec output.levels must be an array/);
    expect(() =>
      construct({
        output: {
          ...output,
          levels: new Array<(typeof output.levels)[number]>(1)
        }
      })
    ).toThrow(/codec output.levels\[0\] must be a level descriptor/);
    expect(() => withLevel({bits: 0})).toThrow(/codec output.levels\[0\].bits.*\[1, 16\]/);
    expect(() => withLevel({words: props.partOffsets})).toThrow(
      /codec output.levels\[0\].words must hold at least 32 rows/
    );
    expect(() =>
      withLevel({positions: createTransientView(graph, 'short-decoded', 'float32x2', 15)})
    ).toThrow(/codec output.levels\[0\].positions must hold at least 16 rows/);
    expect(() =>
      construct({mode: 'other' as unknown as GPUGeometryQuantizationProps['mode']})
    ).toThrow(/codec mode must be round-trip or decode/);
    expect(() => withLevel({wordOffsets: output.validity})).toThrow(
      /codec output.levels\[0\].wordOffsets.*5 rows/
    );
    expect(() => withLevel({positions: props.positions})).toThrow(
      /codec outputs must not share buffers with inputs.*positions/
    );
    expect(() => withLevel({byteCounts: output.validity})).toThrow(
      /codec output.levels\[0\].byteCounts must use a separate buffer from output.validity/
    );
    expect(() =>
      construct({output: {...output, status: {...output.status, complete: output.validity}}})
    ).toThrow(/codec output.status.complete.*1 rows/);
    const unsupportedStatus = {...output.status, overflow: output.status.complete};
    expect(() => construct({output: {...output, status: unsupportedStatus}})).toThrow(
      /codec output.status.overflow/
    );
    expect(() =>
      construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
    ).toThrow(/codec spatialContext.*does not support longitude-latitude/);
    expect(() => construct({spatialContext: {coordinateSpace: 'planar', metric: 'none'}})).toThrow(
      /codec spatialContext.*native metric/
    );
  } finally {
    device.destroy();
  }
});

it('keeps independent per-feature varints, with three-byte endpoint deltas and zero pad', () => {
  const fine = computeGeometryQuantizationOracle(CODEC_FEATURES, CODEC_EXTENT, 16, 0);
  expect(fine.wordOffsets.slice(0, 2)).toEqual([0, 4]);
  expect(fine.byteCounts[0]).toBe(16);
  expect(readCodecGridPositions(fine.words.slice(0, 4), fine.byteCounts[0])).toEqual([
    [0, 0],
    [25700, 2570],
    [51400, 0],
    [65535, 0]
  ]);
  expect(fine.byteCounts[3]).toBe(6);
  expect(fine.words.slice(fine.wordOffsets[3])).toEqual([0xfe07fffe, 0x000007ff]);

  const coarse = computeGeometryQuantizationOracle(CODEC_FEATURES, CODEC_EXTENT, 2, 40);
  expect(coarse.partOffsets).toEqual([0, 2, 3, 8, 12, 13]);
  expect(coarse.errors[0]).toBeCloseTo(10);
  expect(coarse.errors[3]).toBeCloseTo(200 - 2 * Math.sqrt(10100));
  expect(coarse.errors[10]).toBe(-1112.5);
  expect(coarse.errors[11]).toBeCloseTo(85 * Math.SQRT2 - 30);
});

it('finds the reverse-direction maximum in the interior of the decoded edge', () => {
  const measured = computeGeometryQuantizationOracle(
    REVERSE_DISTANCE_FEATURES,
    REVERSE_DISTANCE_EXTENT,
    1,
    0
  );
  expect(measured.positions).toEqual([10, -8, 15, -8, 15, -8]);
  expect(measured.errors[0]).toBeCloseTo(1.25, 10);
  expect(measured.errors.slice(1)).toEqual([0, 0, 2.5]);
});

it('snapshots the level descriptors and declares scan, simplification, encoding and decoding within budget', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const contributor = new GPUGeometryQuantization(props);
    props.output.levels[0].bits = 0;
    props.output.levels[0].words = props.partOffsets;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes).configurations;
    expect(kernels.some(kernel => kernel.operation === 'GPULineSimplification')).toBe(true);
    expect(kernels.some(kernel => kernel.id.includes('level-0-scan'))).toBe(true);
    expect(
      kernels.some(
        kernel =>
          kernel.source.includes('fn appendVarint') &&
          kernel.source.includes('let header = STAGING_WORDS_PER_VERTEX')
      )
    ).toBe(true);
    for (const gridMaximum of [65535, 3]) {
      expect(
        kernels.some(
          kernel =>
            kernel.source.includes('fn readVarint') &&
            kernel.constants['GRID_MAXIMUM'] === gridMaximum
        )
      ).toBe(true);
    }
    const measurement = kernels.find(kernel => kernel.source.includes('fn measureDirectedError'));
    expect(measurement?.source).toContain('max(forward, reverse)');
  } finally {
    device.destroy();
  }
});

it('checks the decode-only layout and declares the saved-stream reader within budget', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const base = createProps(graph);
    const [level] = base.output.levels;
    const decode = {
      id: 'decode',
      mode: 'decode',
      bits: level.bits,
      featureOffsets: base.featureOffsets,
      partOffsets: level.partOffsets,
      wordOffsets: level.wordOffsets,
      byteCounts: level.byteCounts,
      words: level.words,
      parameters: base.parameters,
      output: {
        positions: level.positions,
        validity: base.output.validity,
        sourceFeatureRows: base.output.sourceFeatureRows,
        status: {
          complete: base.output.status.complete,
          invalidCount: base.output.status.invalidCount
        }
      }
    } as const;
    expect(() => new GPUGeometryQuantization({...decode, bits: 17})).toThrow(
      /decode bits.*\[1, 16\]/
    );
    expect(() => new GPUGeometryQuantization({...decode, byteCounts: base.featureOffsets})).toThrow(
      /decode byteCounts.*4 rows/
    );
    expect(
      () =>
        new GPUGeometryQuantization({
          ...decode,
          output: {...decode.output, validity: level.byteCounts}
        })
    ).toThrow(/decode outputs must not share buffers with inputs.*output.validity/);

    const contributor = new GPUGeometryQuantization(decode);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes).configurations;
    expect(
      kernels.some(
        kernel =>
          kernel.source.includes('if (byteOffset >= byteCount)') &&
          kernel.source.includes('if (cursor != byteCount)')
      )
    ).toBe(true);
  } finally {
    device.destroy();
  }
});

it('covers the maximum level count and deepest packed scan with its node budget', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const vertexCount = 32767;
  const view: CreateCodecView = (name, format, length) =>
    createTransientView(graph, name, format, length);
  try {
    const contributor = new GPUGeometryQuantization({
      positions: view('positions', 'float32x2', vertexCount),
      featureOffsets: view('feature-offsets', 'uint32', vertexCount + 1),
      partOffsets: view('part-offsets', 'uint32', vertexCount + 1),
      partKinds: view('part-kinds', 'uint32', vertexCount),
      parameters: view('parameters', 'float32', 8),
      output: createCodecOutput(view, vertexCount, vertexCount, vertexCount, [16, 12, 6, 1])
    });
    expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    device.destroy();
  }
});

it('checks hand-derived boundary maxima, small signed changes, exact ties and minimum rings', () => {
  const measure = computeGeometryQuantizationOracle;
  const gaps = measure(UNSAMPLED_GAPS_FEATURES, [0, 0, 8, 1], 1, 0);
  // Three unit intervals in the decoded edge have source points at their ends only.
  expect(gaps.errors[0]).toBeCloseTo(0.5, 12);
  expect(gaps.errors[0]).toBeGreaterThan(0.25);
  expect(measure(NOTCHED_SHELL_FEATURES, [0, 0, 4095, 4095], 12, 0).errors[2]).toBe(0.125);
  expect(measure(SHORT_EDGE_FEATURES, [0, 0, 65535, 65535], 16, 0).errors[3]).toBe(-(2 ** -10));
  const midpoint = measure(MIDPOINT_FEATURES, [-3, 0, 5, 1], 1, 0);
  expect(midpoint.words).toEqual([0, 2, 2]);
  expect(midpoint.positions).toEqual([-3, 0, 5, 0, 5, 0]);
  const detailed = measure(NESTED_RING_FEATURES, [0, 0, 3, 3], 2, 0.25);
  const sparse = measure(NESTED_RING_FEATURES, [0, 0, 3, 3], 2, 3);
  expect(detailed.positions).toEqual([0, 0, 2, 0, 2, 2, 0, 2, 0, 0]);
  expect(sparse.positions).toEqual([0, 0, 2, 0, 2, 2, 0, 0]);
});
