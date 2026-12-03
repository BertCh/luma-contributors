// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createForestPermutationImportancePredictor,
  createLinearPermutationImportancePredictor,
  getGPUPermutationImportanceParameterValues,
  GPU_PERMUTATION_IMPORTANCE_MAXIMUM_ROW_COUNT,
  GPUPermutationImportance,
  type GPUPermutationImportanceProps
} from '../../../src/dataframe-analysis/permutation-importance/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeReferenceImportance,
  createImportanceFixture,
  getImportanceScoreLimitCases,
  getImportanceScoreRegressionCases,
  getLinearReferencePredictor,
  getReferencePermutation
} from './permutation-importance-reference';

function makeProps(rowCount = 8, featureCount = 3, repeatCount = 5) {
  const device = createNullWebGPUDevice();
  // Let the command graph compile its schedule and allocations without a WebGPU pipeline.
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: () => ({id: 'null-pipeline', hash: '', destroy: () => {}})
  });
  const graph = new GPUCommandGraph(device);
  let counter = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${counter++}`, format, length);
  const props: GPUPermutationImportanceProps = {
    rowCount,
    featureCount,
    repeatCount,
    metric: 'mse',
    features: view('float32', rowCount * featureCount),
    targets: view('float32', rowCount),
    blockIds: view('uint32', rowCount),
    parameters: view('uint32', 2),
    predictor: createLinearPermutationImportancePredictor({
      coefficients: view('float32', featureCount),
      intercept: view('float32', 1)
    }),
    output: {
      baselineScore: view('float32', 1),
      mean: view('float32', featureCount),
      standardDeviation: view('float32', featureCount),
      validity: view('uint32', featureCount),
      status: {complete: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

it('refuses invalid shape, metric, budget, layouts, status and aliasing at construction', () => {
  const {device, props, view} = makeProps();
  try {
    const {output} = props;
    const validate = (overrides: object) => () =>
      Reflect.construct(GPUPermutationImportance, [{...props, ...overrides}]);
    const cases: [object, string][] = [
      [{rowCount: 0}, 'rowCount must be an integer in [1, 1048576]'],
      [{featureCount: 257}, 'featureCount must be an integer in [1, 256]'],
      [{repeatCount: 1.5}, 'repeatCount must be an integer in [1, 64]'],
      [{rowCount: 1_048_576, featureCount: 256}, 'rowCount * featureCount * repeatCount work'],
      [{metric: 'r2'}, 'metric must be mse, mae or accuracy'],
      [{predictor: {}}, 'predictor.getCommandNodes must be a function'],
      [
        {predictor: {...props.predictor, estimatedCommandNodeCount: 0}},
        'predictor.estimatedCommandNodeCount must be an integer'
      ],
      [
        {predictor: {...props.predictor, estimatedCommandNodeCount: 32_768}},
        'estimated command node count'
      ],
      [{features: view('float32', 23)}, 'features must have 24 rows'],
      [{features: view('uint32', 24)}, 'features must be packed, uint32-aligned float32 GPU data'],
      [{targets: view('float32', 4)}, 'targets must have 8 rows'],
      [{blockIds: view('uint32', 2)}, 'blockIds must have 8 rows'],
      [{blockIds: null}, 'blockIds must be one packed view'],
      [{parameters: view('uint32', 1)}, 'parameters must have 2 rows'],
      [{output: null}, 'output must contain baselineScore'],
      [
        {output: {...output, baselineScore: view('float32', 2)}},
        'output.baselineScore must have 1 rows'
      ],
      [{output: {...output, mean: view('float32', 2)}}, 'output.mean must have 3 rows'],
      [
        {output: {...output, standardDeviation: view('float32', 2)}},
        'output.standardDeviation must have 3 rows'
      ],
      [
        {output: {...output, validity: view('float32', 3)}},
        'output.validity must be packed, uint32-aligned uint32 GPU data'
      ],
      [{output: {...output, status: null}}, 'output.status must contain complete'],
      [
        {output: {...output, status: {complete: view('uint32', 2)}}},
        'output.status.complete must have 1 rows'
      ],
      [
        {output: {...output, status: {...output.status, overflow: view('uint32', 1)}}},
        'output.status.overflow has no writer; supported fields: complete'
      ],
      [
        {output: {...output, standardDeviation: output.mean}},
        'aligned binding byte ranges must not overlap'
      ],
      [
        {output: {...output, mean: props.predictor.inputViews?.['coefficients']}},
        'output.mean conflicts with predictor.coefficients'
      ]
    ];
    for (const [overrides, diagnostic] of cases) {
      expect(validate(overrides)).toThrow(`GPUPermutationImportance`);
      expect(validate(overrides)).toThrow(diagnostic);
    }
    expect(() => getGPUPermutationImportanceParameterValues([-1, 0])).toThrow(
      'GPUPermutationImportance seed[0] must be an integer in [0, 4294967295]'
    );
    expect(() => getGPUPermutationImportanceParameterValues([0, 2 ** 32])).toThrow(
      'GPUPermutationImportance seed[1] must be an integer in [0, 4294967295]'
    );
    expect(getGPUPermutationImportanceParameterValues([0xffffffff, 0x80000000])).toEqual(
      Uint32Array.of(0xffffffff, 0x80000000)
    );
  } finally {
    device.destroy();
  }
});

it('validates both built-in predictors against the dataset shape', () => {
  const {device, props, view} = makeProps();
  try {
    const intercept = view('float32', 1);
    const coefficients = view('float32', 3);
    const checkLinear =
      (updates: Partial<Parameters<typeof createLinearPermutationImportancePredictor>[0]>) => () =>
        new GPUPermutationImportance({
          ...props,
          predictor: createLinearPermutationImportancePredictor({
            intercept,
            coefficients,
            ...updates
          })
        });
    expect(checkLinear({coefficients: view('float32', 2)})).toThrow(
      'GPUPermutationImportance predictor.coefficients must have 3 rows'
    );
    expect(checkLinear({intercept: view('float32', 2)})).toThrow(
      'GPUPermutationImportance predictor.intercept must have 1 rows'
    );
    const modelProps = {
      model: {
        featureCount: 3,
        treeCount: 1,
        nodeCount: 3,
        outputCount: 2,
        maximumDepth: 1,
        task: 'classification',
        transform: 'identity'
      } as const,
      nodes: view('uint32', 18),
      trees: view('uint32', 4),
      leafValues: view('float32', 6),
      parameters: view('float32', 3)
    };
    const checkForest =
      (updates: Partial<Parameters<typeof createForestPermutationImportancePredictor>[0]>) => () =>
        new GPUPermutationImportance({
          ...props,
          predictor: createForestPermutationImportancePredictor({...modelProps, ...updates})
        });
    expect(checkForest({model: {...modelProps.model, maximumDepth: 65}})).toThrow(
      'GPUPermutationImportance predictor.model maximumDepth must be an integer in [0, 64]'
    );
    expect(checkForest({model: {...modelProps.model, featureCount: 2}})).toThrow(
      'GPUPermutationImportance featureCount must equal predictor.model.featureCount (2)'
    );
    expect(checkForest({nodes: view('uint32', 17)})).toThrow(
      'GPUPermutationImportance predictor.nodes must have 18 rows'
    );
    expect(checkForest({trees: view('uint32', 3)})).toThrow(
      'GPUPermutationImportance predictor.trees must have 4 rows'
    );
    expect(checkForest({leafValues: view('float32', 5)})).toThrow(
      'GPUPermutationImportance predictor.leafValues must have 6 rows'
    );
    expect(checkForest({parameters: view('float32', 2)})).toThrow(
      'GPUPermutationImportance predictor.parameters must have 3 rows'
    );
    expect(checkForest({})).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('does not declare commands when bindings exceed the device limit', () => {
  const {device, graph, props} = makeProps();
  try {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 64}
    });
    expect(() => new GPUPermutationImportance(props).getCommandNodes(graph)).toThrow(
      /GPUPermutationImportance features.*limit 64/
    );
    expect((graph as unknown as {nodes: unknown[]}).nodes).toHaveLength(0);
  } finally {
    device.destroy();
  }
});

it('rejects distinct writable imports sharing one buffer and accepts disjoint views of one handle', () => {
  const {device, graph, props} = makeProps(2, 1, 2);
  const buffer = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const first = importGraphBuffer(graph, 'first-output-handle', buffer, 'float32');
    const second = importGraphBuffer(graph, 'second-output-handle', buffer, 'float32');
    const mean = graph.createDataView(first.buffer, {format: 'float32', byteOffset: 0, length: 1});
    const aliasedDeviation = graph.createDataView(second.buffer, {
      format: 'float32',
      byteOffset: 256,
      length: 1
    });
    const disjointDeviation = graph.createDataView(first.buffer, {
      format: 'float32',
      byteOffset: 256,
      length: 1
    });
    expect(
      () =>
        new GPUPermutationImportance({
          ...props,
          output: {...props.output, mean, standardDeviation: aliasedDeviation}
        })
    ).toThrow(
      'GPUPermutationImportance output.standardDeviation and output.mean must use one graph handle for their shared default buffer'
    );
    graph.add(
      new GPUPermutationImportance({
        ...props,
        output: {...props.output, mean, standardDeviation: disjointDeviation}
      })
    );
    graph.compile().destroy();
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('rejects an empty predictor trial and allows a corrected retry on the same graph', () => {
  const {device, graph, props} = makeProps(2, 1, 2);
  try {
    const contributor = new GPUPermutationImportance({
      ...props,
      predictor: {
        ...props.predictor,
        getCommandNodes(predictorGraph, request) {
          if (request.id.endsWith('-prediction-1')) {
            createTransientView(predictorGraph, `${request.id}-scratch`, 'float32', 2);
            return [];
          }
          return props.predictor.getCommandNodes(predictorGraph, request);
        }
      }
    });
    expect(() => graph.add(contributor)).toThrow(
      'GPUPermutationImportance predictor request GPUPermutationImportance-prediction-1 command node count must be an integer in [1, 1]'
    );
    const corrected = new GPUPermutationImportance(props);
    graph.add(corrected);
    graph.compile().destroy();
  } finally {
    device.destroy();
  }
});

it.each([
  'mse',
  'mae'
] as const)('captures %s graph shape and emits audited WGSL within the node estimate', metric => {
  const {device, graph, props, view} = makeProps(8, 3, 2);
  try {
    props.metric = metric;
    const contributor = new GPUPermutationImportance(props);
    props.repeatCount = 1;
    props.featureCount = 1;
    props.metric = 'accuracy';
    props.blockIds = undefined;
    props.output.status.complete = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes).filter(
      kernel => kernel.operation === 'GPUPermutationImportance'
    );
    expect(kernels.filter(kernel => kernel.source.includes('fn philox4x32'))).toHaveLength(6);
    expect(kernels.filter(kernel => kernel.source.includes('let hasBlock'))).toHaveLength(6);
    const lossAssignment = metric === 'mse' ? 'loss = residual * residual' : 'loss = abs(residual)';
    expect(kernels.filter(kernel => kernel.source.includes(lossAssignment))).toHaveLength(7);
    expect(
      kernels.filter(kernel => kernel.source.includes('let baselineLoss = baselineLosses'))
    ).toHaveLength(6);
    expect(
      kernels.find(kernel => kernel.source.includes('var squaredDeviations'))?.constants[
        'REPEAT_COUNT'
      ]
    ).toBe(2);
    for (const kernel of kernels) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
    }
    graph.add(nodes);
    graph.compile().destroy();
  } finally {
    device.destroy();
  }
});

it.each(getImportanceScoreRegressionCases())('oracle $name', ({input, expected}) => {
  const reference = computeReferenceImportance(input);
  expect({...reference, baselineScore: Math.fround(reference.baselineScore)}).toMatchObject(
    expected
  );
});

it.each(getImportanceScoreLimitCases())('oracle $name', ({input, baselineScore}) => {
  expect(computeReferenceImportance(input)).toMatchObject({
    baselineScore,
    mean: [0],
    standardDeviation: [0],
    validity: [1],
    complete: 1
  });
});

it('declares feature-major forest inference for the baseline and each trial', () => {
  const {device, graph, props, view} = makeProps(2, 2, 1);
  try {
    const predictor = createForestPermutationImportancePredictor({
      model: {
        featureCount: 2,
        treeCount: 1,
        nodeCount: 3,
        outputCount: 2,
        maximumDepth: 1,
        task: 'classification',
        transform: 'identity'
      },
      nodes: view('uint32', 18),
      trees: view('uint32', 4),
      leafValues: view('float32', 6),
      parameters: view('float32', 3)
    });
    const contributor = new GPUPermutationImportance({
      ...props,
      predictor,
      metric: 'accuracy',
      blockIds: undefined
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels.filter(kernel => kernel.operation === 'GPUForestInference')).toHaveLength(6);
    expect(
      kernels.filter(kernel => kernel.source.includes('feature * batchRowCount + index'))
    ).toHaveLength(3);
    for (const kernel of kernels.filter(
      kernel => kernel.operation === 'GPUPermutationImportance'
    )) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
    graph.add(nodes);
    graph.compile().destroy();
  } finally {
    device.destroy();
  }
});

it('bounds the actual radix sort and reduction nodes at the maximum row count', () => {
  const {device, graph, props} = makeProps(GPU_PERMUTATION_IMPORTANCE_MAXIMUM_ROW_COUNT, 1, 1);
  try {
    const contributor = new GPUPermutationImportance(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeGreaterThan(100);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('matches hand-calculated score changes and population standard deviations', () => {
  // Seed [17, 29] orders the two rows as [0, 1], then [1, 0] for feature zero.
  const shape = {featureCount: 1, repeatCount: 2, seed: [17, 29] as const};
  expect(getReferencePermutation({...shape, rowCount: 2, featureIndex: 0, repeatIndex: 0})).toEqual(
    Uint32Array.of(0, 1)
  );
  expect(getReferencePermutation({...shape, rowCount: 2, featureIndex: 0, repeatIndex: 1})).toEqual(
    Uint32Array.of(1, 0)
  );
  expect(
    getReferencePermutation({rowCount: 3, seed: [0, 0], featureIndex: 0, repeatIndex: 0})
  ).toEqual(Uint32Array.of(2, 0, 1));
  const regression = {
    ...shape,
    features: Float32Array.of(0, 2),
    targets: Float32Array.of(2, 4),
    predict: getLinearReferencePredictor(Float32Array.of(2), 1)
  };
  expect(computeReferenceImportance({...regression, metric: 'mse'})).toMatchObject({
    baselineScore: 1,
    differences: [[0, 8]],
    mean: [4],
    standardDeviation: [4],
    validity: [1],
    complete: 1
  });
  expect(computeReferenceImportance({...regression, metric: 'mae'})).toMatchObject({
    baselineScore: 1,
    differences: [[0, 2]],
    mean: [1],
    standardDeviation: [1]
  });
  const classification = {
    ...shape,
    features: Float32Array.of(0, 1),
    predict: getLinearReferencePredictor(Float32Array.of(1), 0),
    metric: 'accuracy' as const
  };
  expect(
    computeReferenceImportance({...classification, targets: Float32Array.of(0, 1)})
  ).toMatchObject({baselineScore: 0, mean: [0.5], standardDeviation: [0.5]});
  expect(
    computeReferenceImportance({...classification, targets: Float32Array.of(1, 0)})
  ).toMatchObject({baselineScore: 1, mean: [-0.5], standardDeviation: [0.5]});
});

it('preserves the block multiset, fixes missing IDs and keeps draws deterministic', () => {
  const fixture = createImportanceFixture();
  const blockIds = Uint32Array.of(100, 7, 100, 0xffffffff, 13, 7, 100, 0xffffffff);
  const request = {rowCount: 8, seed: fixture.seed, blockIds, featureIndex: 0, repeatIndex: 2};
  const order = getReferencePermutation(request);
  expect(getReferencePermutation(request)).toEqual(order);
  expect([...order].sort((left, right) => left - right)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  expect([...order].map(source => blockIds[source])).toEqual([...blockIds]);
  expect([order[3], order[4], order[7]]).toEqual([3, 4, 7]);
  const global = computeReferenceImportance({...fixture, metric: 'mse', blockIds: undefined});
  const blocked = computeReferenceImportance({...fixture, metric: 'mse'});
  expect(global.mean).toEqual([498.4, 0, 34.65]);
  expect(blocked.mean).toEqual([480.2, 0, 0]);
  expect(blocked.standardDeviation[0]).toBeGreaterThan(0);
  expect(blocked.standardDeviation.slice(1)).toEqual([0, 0]);
});
