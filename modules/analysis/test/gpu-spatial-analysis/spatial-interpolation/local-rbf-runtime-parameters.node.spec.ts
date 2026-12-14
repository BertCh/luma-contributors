// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {afterAll, expect, it} from 'vitest';
import {decodeGPULocalKrigingStatus} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {
  decodeGPULocalRBFStatus,
  GPULocalRBF,
  type GPULocalRBFProps
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-rbf';
import {
  getGPULocalRBFParameterValues,
  GPU_LOCAL_RBF_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/local-rbf-parameters';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  LOCAL_RBF_TEST_CSR_ROWS,
  LOCAL_RBF_TEST_QUERIES,
  predictLocalRBFReference,
  predictThinPlateSquareReference
} from './local-rbf-runtime-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createProps(graph: GPUCommandGraph) {
  return {
    id: 'rbf-runtime',
    positions: createTransientView(graph, 'positions', 'float32x2', 4),
    values: createTransientView(graph, 'values', 'float32', 4),
    queries: createTransientView(graph, 'queries', 'float32x2', 1),
    parameters: createTransientView(graph, 'parameters', 'float32', GPU_LOCAL_RBF_PARAMETER_LENGTH),
    output: {
      values: createTransientView(graph, 'results', 'float32x4', 1),
      status: createTransientView(graph, 'statuses', 'uint32', 1)
    }
  };
}

it('packs the scalar defaults, native radius, and float32 rounding in solve order', () => {
  expect(getGPULocalRBFParameterValues()).toEqual(Float32Array.of(1, 0, 3.402823e38));
  expect(getGPULocalRBFParameterValues({searchRadius: Infinity})).toEqual(
    getGPULocalRBFParameterValues()
  );
  const packed = getGPULocalRBFParameterValues({epsilon: 0.3, smoothing: 0.125, searchRadius: 8});
  expect(packed.length).toBe(GPU_LOCAL_RBF_PARAMETER_LENGTH);
  expect(packed).toEqual(Float32Array.of(0.3, 0.125, 8));
  expect(getGPULocalRBFParameterValues({epsilon: 2 ** -149})[0]).toBe(2 ** -149);
});

it('refuses nonfinite, out-of-range, and positive settings that round to zero', () => {
  for (const name of ['epsilon', 'searchRadius'] as const) {
    for (const value of [0, -1, 2 ** -151, 2 ** 128, -Infinity, NaN]) {
      expect(() => getGPULocalRBFParameterValues({[name]: value})).toThrow(
        new RegExp(`^local-rbf ${name} must be a finite number in \\[${2 ** -149},`)
      );
    }
  }
  expect(() => getGPULocalRBFParameterValues({epsilon: Infinity})).toThrow(
    /^local-rbf epsilon must be a finite number in /
  );
  for (const smoothing of [-1, Infinity, -Infinity, NaN, 2 ** 128]) {
    expect(() => getGPULocalRBFParameterValues({smoothing})).toThrow(
      /^local-rbf smoothing must be a finite number in \[0,/
    );
  }
  expect(() => getGPULocalRBFParameterValues({smoothing: -Number.MIN_VALUE})).toThrow(
    /^local-rbf smoothing must be nonnegative/
  );
});

it('validates the construction-time parameter view and excludes competing scalars', () => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  for (const name of ['epsilon', 'smoothing', 'searchRadius'] as const) {
    expect(() => new GPULocalRBF({...props, [name]: 1})).toThrow(
      /^rbf-runtime parameters must be supplied without scalar epsilon, smoothing or searchRadius/
    );
  }
  for (const length of [2, 4]) {
    const parameters = createTransientView(graph, `length-${length}`, 'float32', length);
    expect(() => new GPULocalRBF({...props, parameters})).toThrow(
      /^rbf-runtime parameters must have 3 rows/
    );
  }
  const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32', 3);
  expect(() => Reflect.construct(GPULocalRBF, [{...props, parameters: wrongFormat}])).toThrow(
    /^rbf-runtime parameters must have format float32/
  );
  const chunked = createVectorView('chunked-settings', 'float32', [props.parameters]);
  expect(() => Reflect.construct(GPULocalRBF, [{...props, parameters: chunked}])).toThrow(
    /^rbf-runtime parameters must be a data graph view/
  );
  const backing = createTransientView(graph, 'strided-backing', 'float32', 6);
  const strided = graph.createDataView(backing.buffer, {
    format: 'float32',
    length: 3,
    byteStride: 8
  });
  expect(() => new GPULocalRBF({...props, parameters: strided})).toThrow(
    /^rbf-runtime parameters chunk 0 .*packed/
  );
  const alias = graph.createDataView(props.output.values.buffer, {format: 'float32', length: 3});
  expect(() => new GPULocalRBF({...props, parameters: alias})).toThrow(
    /^rbf-runtime outputs must not share buffers with inputs: values conflicts with parameters/
  );
});

it('refuses an explicit null radius at both JavaScript entry points', () => {
  const graph = new GPUCommandGraph(device);
  const props = {...createProps(graph), parameters: undefined, searchRadius: null};
  expect(() => Reflect.construct(GPULocalRBF, [props])).toThrow(
    /^rbf-runtime searchRadius must be a finite number/
  );
  expect(() =>
    Reflect.apply(getGPULocalRBFParameterValues, undefined, [{searchRadius: null}])
  ).toThrow(/^local-rbf searchRadius must be a finite number/);
});

it('accepts packed loss flags with spare rows and refuses an empty status view', () => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const weights = {
    offsets: createTransientView(graph, 'offsets', 'uint32', 2),
    neighbors: createTransientView(graph, 'neighbors', 'uint32', 4)
  };
  const paddedLoss = createTransientView(graph, 'loss-with-spare-row', 'uint32', 2);
  const empty = graph.createDataView(paddedLoss.buffer, {format: 'uint32', length: 0});
  for (const field of ['overflow', 'candidateOverflow'] as const) {
    expect(
      () => new GPULocalRBF({...props, neighborhoodStatus: {[field]: paddedLoss}})
    ).not.toThrow();
    expect(
      () =>
        new GPULocalRBF({
          ...props,
          neighborhoodWeights: {...weights, status: {[field]: paddedLoss}}
        })
    ).not.toThrow();
    expect(() => new GPULocalRBF({...props, neighborhoodStatus: {[field]: empty}})).toThrow(
      `rbf-runtime weights.status.${field} length`
    );
  }
});

it('distinguishes an RBF radial range failure from a singular solve', () => {
  const words = Uint32Array.of(2, 4);
  expect(decodeGPULocalRBFStatus(words)).toEqual({
    code: 2,
    complete: 0,
    invalidInput: 0,
    singular: 1,
    candidateOverflow: 0
  });
  const bytes = new Uint8Array(words.buffer, 4, 4);
  expect(decodeGPULocalRBFStatus(bytes)).toEqual({
    code: 4,
    complete: 0,
    invalidInput: 0,
    singular: 0,
    candidateOverflow: 0,
    radialRangeExceeded: 1
  });
  expect(() => decodeGPULocalKrigingStatus(words, 1)).toThrow(/status code/);
});

it('retains the original live view and keeps the scalar shader free of replay bindings', () => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const initialParameters = props.parameters;
  const replay = new GPULocalRBF(props);
  props.parameters = createTransientView(graph, 'replacement', 'float32', 3);
  expect(replay.props.parameters).toBe(initialParameters);
  const nodes = replay.getCommandNodes(graph);
  const [{source}] = getGPUCommandNodeKernelSources(nodes);
  expect(nodes.length).toBe(replay.estimatedCommandNodeCount);
  expect(source).toContain('parameters[parametersOffset]');
  expect(source).toContain('scaleSmoothing(diagonalSmoothing, coordinateScale)');
  expect(source).toContain('separation <= querySearchRadius');
  const statusInitialization = 'statuses[statusesOffset + index] = 1u;';
  const parameterGuard = 'if (epsilonBits == 0u';
  expect(source).toContain(statusInitialization);
  expect(source).toContain(parameterGuard);
  expect(source.indexOf(statusInitialization)).toBeLessThan(source.indexOf(parameterGuard));
  const scalarNodes = new GPULocalRBF({...props, parameters: undefined}).getCommandNodes(graph);
  const [scalar] = getGPUCommandNodeKernelSources(scalarNodes);
  expect(scalar.source).not.toContain('parametersOffset');
  expect(scalar.source).toContain('distance(first, second) * 1.0 * radialScale');
  expect(scalar.source).toContain('scaleSmoothing(0.0, coordinateScale)');
});

it.each([false, true])('counts the parameter binding in CSR preflight (chunked=%s)', chunked => {
  const graph = new GPUCommandGraph(device);
  const packed = createProps(graph);
  const props: GPULocalRBFProps<
    GraphDataView<'float32x2'> | GraphVectorView<'float32x2'>,
    GraphDataView<'float32x4'> | GraphVectorView<'float32x4'>,
    GraphDataView<'uint32'> | GraphVectorView<'uint32'>
  > = {
    ...packed,
    id: 'fit-A',
    queries: chunked
      ? createVectorView('chunked-queries', 'float32x2', [packed.queries])
      : packed.queries,
    output: chunked
      ? {
          values: createVectorView('chunked-values', 'float32x4', [packed.output.values]),
          status: createVectorView('chunked-statuses', 'uint32', [packed.output.status])
        }
      : packed.output,
    neighborhoods: createTransientView(graph, 'neighbors', 'uint32', 4),
    neighborhoodOffsets: createTransientView(graph, 'neighbor-offsets', 'uint32', 2)
  };
  const sampleSmoothing = createTransientView(graph, 'diagonal', 'float32', 4);
  expect(() => new GPULocalRBF(props).getCommandNodes(graph)).not.toThrow();
  expect(() => new GPULocalRBF({...props, sampleSmoothing}).getCommandNodes(graph)).toThrow(
    /^fit-A storage bindings must be at most 8/
  );
  expect(() =>
    new GPULocalRBF({...props, parameters: undefined, sampleSmoothing}).getCommandNodes(graph)
  ).not.toThrow();
});

it('checks the closed-form oracle against hand-derived predictions and the inclusive radius', () => {
  const [, offAxis, midpoint, outside] = LOCAL_RBF_TEST_QUERIES;
  expect(predictLocalRBFReference(offAxis).prediction).toBeCloseTo(55 / 36, 13);
  expect(predictLocalRBFReference(offAxis, 0.5).prediction).toBeCloseTo(272 / 135, 13);
  expect(predictLocalRBFReference(midpoint, 1, 1).prediction).toBeCloseTo(25 / 11, 13);
  expect(predictLocalRBFReference(offAxis, 0.5, 1, 1)).toEqual({
    prediction: 0.8,
    neighborCount: 1
  });
  expect(predictLocalRBFReference(midpoint, 0.5, 1, 1).prediction).toBeCloseTo(16 / 5, 13);
  expect(predictLocalRBFReference(outside, 0.5, 1, 1)).toEqual({prediction: NaN, neighborCount: 0});
  expect(
    predictLocalRBFReference(offAxis, 1, 0, Infinity, undefined, LOCAL_RBF_TEST_CSR_ROWS[1])
      .prediction
  ).toBeCloseTo(17, 13);
});

it('checks the thin-plate square oracle at zero smoothing and with a damped checkerboard', () => {
  expect(predictThinPlateSquareReference()).toEqual([6, 0, 2]);
  const damped = Math.LN2 / (1 + Math.LN2);
  expect(predictThinPlateSquareReference(1, 4)[0]).toBeCloseTo(5 + damped, 13);
  expect(predictThinPlateSquareReference(1, 4)[1]).toBeCloseTo(1 - damped, 13);
  expect(predictThinPlateSquareReference(0.5, 4)[0]).toBeCloseTo(5 + Math.LN2 / (4 + Math.LN2), 13);
});
