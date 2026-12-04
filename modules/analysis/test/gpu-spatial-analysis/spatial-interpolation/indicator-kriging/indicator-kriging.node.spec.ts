// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUIndicatorKriging,
  type GPUIndicatorKrigingProps
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/indicator-kriging/gpu-indicator-kriging';
import {GPUIndicatorKrigingOperation} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/indicator-kriging/gpu-indicator-kriging-operation';
import {
  getIndicatorKrigingOutputLength,
  GPU_INDICATOR_KRIGING_MAXIMUM_THRESHOLD_COUNT,
  validateIndicatorKrigingSampleCount
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/indicator-kriging/indicator-kriging-parameters';
import {
  createLocalKrigingParameterNodes,
  type LocalKrigingParameterState
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/local-kriging-parameters';
import {WGSL_RESERVED_WORDS} from '../../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {
  GSTAT_INDICATOR_CORRECTED,
  GSTAT_INDICATOR_FIXTURE,
  GSTAT_INDICATOR_RAW,
  INDICATOR_OVERSHOOT_CORRECTED,
  INDICATOR_OVERSHOOT_FIXTURE,
  INDICATOR_OVERSHOOT_RAW,
  INDICATOR_TWO_SAMPLE_FIXTURE
} from './indicator-kriging-fixtures';
import {
  projectIndicatorProbabilities,
  referenceIndicatorKriging
} from './indicator-kriging-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createProps(
  graph: GPUCommandGraph,
  sampleCount = 3,
  queryCount = 2
): GPUIndicatorKrigingProps {
  return {
    id: 'fixture-indicator',
    positions: createTransientView(graph, 'positions', 'float32x2', sampleCount),
    observations: createTransientView(graph, 'values', 'float32', sampleCount),
    mask: createTransientView(graph, 'mask', 'uint32', sampleCount),
    queries: createTransientView(graph, 'queries', 'float32x2', queryCount),
    thresholds: [0, 1],
    covariance: GSTAT_INDICATOR_FIXTURE.covariance.slice(0, 2),
    neighborCount: 2,
    output: {
      rawProbabilities: createTransientView(graph, 'raw', 'float32', queryCount * 2),
      values: createTransientView(graph, 'corrected', 'float32', queryCount * 2),
      validity: createTransientView(graph, 'validity', 'uint32', queryCount * 2)
    }
  };
}

it('refuses invalid threshold shapes, ordering, covariance and neighborhood limits at construction', () => {
  const props = createProps(new GPUCommandGraph(device));
  const [model] = props.covariance;
  for (const thresholds of [[], Array(16).fill(0)]) {
    expect(() => new GPUIndicatorKriging({...props, thresholds})).toThrow(
      /^fixture-indicator thresholds.length must be an integer in \[1, 15\]/
    );
  }
  expect(() => new GPUIndicatorKriging({...props, thresholds: [1, 1 - 2 ** -26]})).toThrow(
    /^fixture-indicator thresholds\[1\] must be at least the preceding threshold/
  );
  for (const value of [NaN, Infinity, 1e100]) {
    expect(() => new GPUIndicatorKriging({...props, thresholds: [0, value]})).toThrow(
      /^fixture-indicator thresholds\[1\] must be a finite number/
    );
  }
  const subnormalMessage =
    /^fixture-indicator thresholds\[1\] must encode as zero or have float32 magnitude of at least 2\^-126/;
  const contributor = new GPUIndicatorKriging(props);
  for (const value of [-(2 ** -149), 2 ** -149]) {
    const thresholds = [-1, value];
    expect(() => new GPUIndicatorKriging({...props, thresholds})).toThrow(subnormalMessage);
    expect(() => contributor.setThresholdModels(thresholds, props.covariance)).toThrow(
      subnormalMessage
    );
  }
  expect(
    () => new GPUIndicatorKriging({...props, thresholds: [-(2 ** -126), 2 ** -126]})
  ).not.toThrow();
  expect(
    () => new GPUIndicatorKriging({...props, thresholds: [-(2 ** -150), 2 ** -150]})
  ).not.toThrow();
  expect(() => new GPUIndicatorKriging({...props, covariance: [model]})).toThrow(
    /^fixture-indicator covariance.length must equal thresholds.length/
  );
  expect(() => new GPUIndicatorKriging({...props, covariance: Array(2)})).toThrow(
    /^fixture-indicator covariance\[0\] must be a supplied variogram model/
  );
  const invalidModels = [
    [{...model, model: 'unknown'}, /\.model must be spherical/],
    [{...model, model: 'matern'}, /\.smoothness must be/],
    [{...model, range: 1e-100}, /\.range must be finite and positive/],
    [{...model, sill: -1}, /\.sill must be finite and nonnegative/],
    [{...model, nugget: -1}, /\.nugget must be finite and nonnegative/],
    [{...model, sill: 0, nugget: 0}, /\.sill plus covariance\[1\]\.nugget must be positive/],
    [{...model, sill: 1e-100}, /\.sill plus covariance\[1\]\.nugget must be positive and finite/],
    [
      {...model, sill: 3e38, nugget: 3e38},
      /\.sill plus covariance\[1\]\.nugget must be positive and finite/
    ]
  ] as const;
  for (const [invalid, message] of invalidModels) {
    expect(
      () =>
        new GPUIndicatorKriging({
          ...props,
          covariance: [model, invalid as typeof model]
        })
    ).toThrow(new RegExp(`^fixture-indicator covariance\\[1\\]${message.source}`));
  }
  for (const neighborCount of [0, 1.5, 33]) {
    expect(() => new GPUIndicatorKriging({...props, neighborCount})).toThrow(
      /^fixture-indicator neighborCount must be an integer in \[1, 32\]/
    );
  }
  expect(
    () =>
      new GPUIndicatorKriging({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/^fixture-indicator does not support longitude-latitude coordinates/);
});

it('validates named packed ports, lengths and buffer separation', () => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const words = createTransientView(graph, 'words', 'uint32', 100);
  const disjointInRawBuffer = graph.createDataView(words.buffer, {
    format: 'float32',
    byteOffset: 256,
    length: 4
  });
  const correctedInWords = graph.createDataView(words.buffer, {format: 'float32', length: 4});
  const short = createTransientView(graph, 'short', 'float32', 1);
  const shortFlags = createTransientView(graph, 'short-flags', 'uint32', 1);
  expect(() => new GPUIndicatorKriging({...props, output: undefined!})).toThrow(
    /^fixture-indicator output must supply three packed views/
  );
  for (const port of ['positions', 'queries', 'observations', 'mask'] as const) {
    const wrong = port === 'mask' ? short : words;
    expect(() => new GPUIndicatorKriging({...props, [port]: wrong})).toThrow(
      new RegExp(`^fixture-indicator ${port} must be packed`)
    );
  }
  for (const port of ['rawProbabilities', 'values', 'validity'] as const) {
    expect(
      () =>
        new GPUIndicatorKriging({
          ...props,
          output: {...props.output, [port]: port === 'validity' ? short : words}
        })
    ).toThrow(new RegExp(`^fixture-indicator output\\.${port} must be packed`));
    expect(
      () =>
        new GPUIndicatorKriging({
          ...props,
          output: {...props.output, [port]: port === 'validity' ? shortFlags : short}
        })
    ).toThrow(new RegExp(`^fixture-indicator output\\.${port} must have 4 rows`));
  }
  expect(() => new GPUIndicatorKriging({...props, observations: short})).toThrow(
    /^fixture-indicator observations must have 3 rows/
  );
  expect(() => new GPUIndicatorKriging({...props, mask: shortFlags})).toThrow(
    /^fixture-indicator mask must have 3 rows/
  );
  expect(
    () =>
      new GPUIndicatorKriging({
        ...props,
        output: {...props.output, values: props.output.rawProbabilities}
      })
  ).toThrow(/^fixture-indicator output.rawProbabilities.*output.values.*must not overlap/);
  expect(
    () =>
      new GPUIndicatorKriging({
        ...props,
        output: {
          ...props.output,
          rawProbabilities: graph.createDataView(props.positions.buffer, {
            format: 'float32',
            length: 4
          })
        }
      })
  ).toThrow(
    /^fixture-indicator outputs must not share buffers with inputs: output.rawProbabilities conflicts with positions/
  );
  expect(
    () =>
      new GPUIndicatorKriging({
        ...props,
        output: {...props.output, rawProbabilities: correctedInWords, values: disjointInRawBuffer}
      })
  ).toThrow(
    /^fixture-indicator output.values must not share a buffer with read-only output.rawProbabilities/
  );
  expect(() => validateIndicatorKrigingSampleCount('fixture-indicator', 2 ** 30)).toThrow(
    /^fixture-indicator positions.length must be an integer in/
  );
  expect(() => getIndicatorKrigingOutputLength('fixture-indicator', 2 ** 30, 5)).toThrow(
    /^fixture-indicator queries.length must be an integer in/
  );
  expect(() => getIndicatorKrigingOutputLength('fixture-indicator', 2 ** 29, 15)).toThrow(
    /^fixture-indicator queries.length \* thresholds.length must be an integer in/
  );
});

it('prechecks graph ownership and scratch bytes and retries occupied scratch IDs', () => {
  const graph = new GPUCommandGraph(device);
  const contributor = new GPUIndicatorKriging(createProps(graph));
  expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /^fixture-indicator views must belong to the target graph/
  );

  const limitedDevice = createNullWebGPUDevice();
  Object.defineProperty(limitedDevice.limits, 'maxStorageBufferBindingSize', {value: 40});
  try {
    const limitedGraph = new GPUCommandGraph(limitedDevice);
    const limited = new GPUIndicatorKriging(createProps(limitedGraph));
    const allocate = vi.spyOn(limitedGraph, 'createTransientBuffer');
    expect(() => limited.getCommandNodes(limitedGraph)).toThrow(
      /^fixture-indicator positions.length \(indicator observation scratch\) needs 48 bytes in one binding \(limit 40\)/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    limitedDevice.destroy();
  }

  createTransientView(graph, 'fixture-indicator-internal-observations', 'float32', 1);
  contributor.getCommandNodes(graph);
  expect(() =>
    createTransientView(graph, 'fixture-indicator-internal-observations-1', 'float32', 1)
  ).toThrow('already in use');
});

it('preserves the supplied upload labels, destination offset and executable ownership', () => {
  const graph = new GPUCommandGraph(device);
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const backing = createTransientView(
    graph,
    'fixture-indicator-parameter-backing',
    'float32',
    5,
    usage
  );
  const destination = graph.createDataView(backing.buffer, {
    format: 'float32',
    byteOffset: 12,
    length: 2
  });
  const state: LocalKrigingParameterState = {values: Float32Array.of(1, 0.5), buffers: new Set()};
  const {
    parameters,
    nodes: [upload]
  } = createLocalKrigingParameterNodes(graph, 'fixture-indicator', state, {
    destination,
    operation: 'GPUIndicatorKriging',
    nodeId: 'fixture-indicator-upload-parameters',
    sourceId: 'fixture-indicator-parameter-source'
  });
  expect(parameters).toBe(destination);
  expect(upload.id).toBe('fixture-indicator-upload-parameters');
  expect(upload.resources).toEqual([{buffer: destination, usage: 'copy-destination'}]);
  expect(upload.workload).toMatchObject({operation: 'GPUIndicatorKriging', writeByteLength: 8});
  if (upload.type !== 'copy') throw new Error('expected an indicator parameter copy');

  const commandEncoder = device.createCommandEncoder();
  const destinationBuffer = device.createBuffer({byteLength: 20, usage});
  const copy = vi.spyOn(commandEncoder, 'copyBufferToBuffer');
  const unexpectedTexture = () => {
    throw new Error('parameter uploads use buffers');
  };
  const executable = upload.compile({device});
  const [source] = state.buffers;
  try {
    expect(state.buffers.size).toBe(1);
    expect(source.buffer.id).toBe('fixture-indicator-parameter-source');
    executable.encode({
      commandEncoder,
      parameters: undefined,
      getBuffer: view => {
        expect(view).toBe(destination);
        return destinationBuffer;
      },
      getTexture: unexpectedTexture,
      getTextureView: unexpectedTexture,
      getExternalTexture: unexpectedTexture
    });
    expect(copy).toHaveBeenCalledExactlyOnceWith({
      sourceBuffer: source.buffer,
      destinationBuffer,
      destinationOffset: 12,
      size: 8
    });
  } finally {
    executable.destroy?.();
    destinationBuffer.destroy();
    commandEncoder.destroy();
  }
  expect(state.buffers.size).toBe(0);
  expect(source.buffer.destroyed).toBe(true);
});

it('declares bounded shader lanes and a sufficient node estimate for both local routes', () => {
  for (const sampleCount of [3, 4097]) {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, sampleCount);
    const thresholds = [0, 1];
    const covariance = props.covariance.map(model => ({...model}));
    const contributor = new GPUIndicatorKriging({...props, thresholds, covariance});
    thresholds.push(2);
    covariance[0].range = NaN;
    props.output.validity = createTransientView(graph, 'different-validity', 'uint32', 1);
    expect(() => contributor.setThresholdModels([0], covariance)).toThrow(
      /^fixture-indicator thresholds.length must remain 2/
    );
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.workload?.variant === 'ordinary')).toHaveLength(2);
    expect(nodes.filter(node => node.workload?.variant === 'sample-index-candidates')).toHaveLength(
      sampleCount === 3 ? 0 : 2
    );
    expect(nodes.find(node => node.id === 'fixture-indicator-upload-parameters')).toMatchObject({
      type: 'copy',
      workload: {operation: 'GPUIndicatorKriging', writeByteLength: 72},
      resources: [
        {
          usage: 'copy-destination',
          buffer: {byteOffset: 0, length: 18, buffer: {id: 'fixture-indicator-internal-parameters'}}
        }
      ]
    });
    const ownKernels = getGPUCommandNodeKernelSources(
      nodes.filter(
        node => node.type === 'compute' && node.workload?.operation === 'GPUIndicatorKriging'
      )
    );
    expect(ownKernels).toHaveLength(5);
    for (const {source} of ownKernels) {
      expect(new WgslReflect(source).storage.length).toBeLessThanOrEqual(4);
      const words =
        source.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, '').match(/[A-Za-z_][A-Za-z_0-9]*/g) ?? [];
      expect(words.filter(word => WGSL_RESERVED_WORDS.has(word))).toEqual([]);
    }
    const projection = ownKernels.find(kernel => kernel.source.includes('var blockSums'));
    expect(projection?.source).toContain('const THRESHOLD_COUNT: u32 = 2u');
    expect(projection?.source).toContain('array<f32, THRESHOLD_COUNT>');
    expect(() => graph.add(nodes)).not.toThrow();
  }

  const graph = new GPUCommandGraph(device);
  const props = createProps(graph, 3, 1);
  const count = GPU_INDICATOR_KRIGING_MAXIMUM_THRESHOLD_COUNT;
  const contributor = new GPUIndicatorKriging({
    ...props,
    thresholds: Array.from({length: count}, (_, lane) => lane),
    covariance: Array(count).fill(props.covariance[0]),
    output: {
      rawProbabilities: createTransientView(graph, 'maximum-raw', 'float32', count),
      values: createTransientView(graph, 'maximum-corrected', 'float32', count),
      validity: createTransientView(graph, 'maximum-validity', 'uint32', count)
    }
  });
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});

it('declares empty shapes and operation dimensions with the same packed output contract', () => {
  const emptyGraph = new GPUCommandGraph(device);
  expect(
    new GPUIndicatorKriging(createProps(emptyGraph, 3, 0)).getCommandNodes(emptyGraph)
  ).toEqual([]);
  const noSamples = new GPUCommandGraph(device);
  const props = createProps(noSamples, 0, 1);
  const backing = createTransientView(noSamples, 'empty-at-end', 'float32x2', 1);
  const positions = noSamples.createDataView(backing.buffer, {
    format: 'float32x2',
    byteOffset: 8,
    length: 0
  });
  const empty = new GPUIndicatorKriging({...props, positions});
  const nodes = empty.getCommandNodes(noSamples);
  expect(nodes).toHaveLength(1);
  expect(nodes[0].workload?.variant).toBe('empty');
  expect(() => noSamples.add(nodes)).not.toThrow();
  expect(() => empty.getCommandNodes(emptyGraph)).toThrow(
    /^fixture-indicator views must belong to the target graph/
  );
  const operationProps = {
    positions: 'positions',
    observations: 'values',
    mask: 'mask',
    queries: 'queries',
    queryCount: 2,
    thresholds: [0, 1],
    covariance: GSTAT_INDICATOR_FIXTURE.covariance.slice(0, 2),
    output: {rawProbabilities: 'raw', values: 'corrected', validity: 'validity'}
  };
  const operation = new GPUIndicatorKrigingOperation(operationProps);
  expect(operation.getOutput('validity')).toEqual({value: 'validity', format: 'uint32', length: 4});
  expect(operation.getOutput('rawProbabilities')).toEqual({
    value: 'raw',
    format: 'float32',
    length: 4
  });
  expect(() => new GPUIndicatorKrigingOperation({...operationProps, positions: ''})).toThrow(
    /^indicator-kriging inputs.positions must be a non-empty graph value name/
  );
  expect(() => new GPUIndicatorKrigingOperation({...operationProps, queryCount: -1})).toThrow(
    /^indicator-kriging queries.length must be an integer in/
  );
});

it('matches the closed-form gstat fixture and a negative-weight ordinary kriging case', () => {
  for (const [fixture, expectedRaw, expectedCorrected] of [
    [GSTAT_INDICATOR_FIXTURE, GSTAT_INDICATOR_RAW, GSTAT_INDICATOR_CORRECTED],
    [INDICATOR_OVERSHOOT_FIXTURE, INDICATOR_OVERSHOOT_RAW, INDICATOR_OVERSHOOT_CORRECTED]
  ] as const) {
    const actual = referenceIndicatorKriging(fixture);
    expect(actual.validity).toEqual(expectedRaw.map(value => Number(Number.isFinite(value))));
    expectNumbers(actual.rawProbabilities, expectedRaw);
    expectNumbers(actual.values, expectedCorrected);
  }
});

it('keeps the short-range estimate invariant to sill units', () => {
  const fixture = INDICATOR_TWO_SAMPLE_FIXTURE;
  for (const sill of [1, 2 ** -44, 2 ** 44]) {
    const actual = referenceIndicatorKriging({
      ...fixture,
      covariance: [{...fixture.covariance[0], sill}]
    });
    expect(actual.validity).toEqual([1]);
    expectNumbers(actual.rawProbabilities, [0.5]);
    expectNumbers(actual.values, [0.5]);
  }
});

it('classifies binary32 observations and selects neighbors from the uploaded coordinates', () => {
  const fixture = INDICATOR_TWO_SAMPLE_FIXTURE;
  const rounded = referenceIndicatorKriging({
    ...fixture,
    // Both stored x positions equal 1, so the first row wins the one-neighbor distance tie.
    positions: [1 + 2 ** -25, 0, 1, 0],
    observations: [1 + 2 ** -25, 2],
    queries: [0, 0],
    thresholds: [1],
    neighborCount: 1
  });
  expect(rounded.validity).toEqual([1]);
  expectNumbers(rounded.rawProbabilities, [1]);
});

it('independently projects crossings, complete ties, missing lanes and constant indicators', () => {
  // If the first member of the tied group pools too early, the preceding 3/4 is altered.
  expect(projectIndicatorProbabilities([0, 1, 1], [0.75, 0, 2])).toEqual([0.75, 1, 1]);
  expect(projectIndicatorProbabilities([0, 1, 1, 2], [0.875, NaN, 0.375, 1.25])).toEqual([
    0.625,
    NaN,
    0.625,
    1
  ]);
  expect(projectIndicatorProbabilities([0, 1, 2, 3], [0.875, 0.625, 0.25, 1])).toEqual([
    7 / 12,
    7 / 12,
    7 / 12,
    1
  ]);
  expect(projectIndicatorProbabilities([0, 1, 2], [0.5, 0.75, 0])).toEqual([
    5 / 12,
    5 / 12,
    5 / 12
  ]);
  expect(projectIndicatorProbabilities([0, 0], [0, 0])).toEqual([0, 0]);
  expect(projectIndicatorProbabilities([0, 0], [1, 1])).toEqual([1, 1]);
});

function expectNumbers(actual: number[], expected: number[]): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThan(1e-12);
    }
  });
}
