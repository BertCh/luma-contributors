// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {getComponentForestNodes} from '../../../src/analysis-core/kernels/raster-component-forest';
import {
  GPUSplatSemanticComponents,
  GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS,
  getGPUSplatSemanticComponentsParameterValues,
  type GPUSplatSemanticComponentsProps
} from '../../../src/splat-analysis/feature-lifting/semantic-components/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  MISSING_COMPONENT,
  computeSplatSemanticComponentsReference,
  makeSemanticLabelFixture,
  makeSemanticScoreFixture,
  makeSemanticSmallScoreFixture
} from './splat-semantic-components-reference';

function makeFixture(rowCount = 2, capacity = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const integer = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const float = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const props = {
    mode: 'labels',
    input: {
      labels: integer('labels', rowCount),
      validity: integer('validity', rowCount),
      status: {complete: integer('lifting-complete', 1)}
    },
    mask: integer('mask', rowCount),
    neighbors: {
      capacity,
      indices: integer('neighbor-indices', rowCount * capacity),
      counts: integer('neighbor-counts', rowCount),
      status: integer('neighbor-status', rowCount)
    },
    output: {
      componentIds: integer('component-ids', rowCount),
      componentSizes: integer('component-sizes', rowCount),
      status: {
        componentCount: integer('component-count', 1),
        candidateOverflow: integer('neighbor-loss', 1),
        inputIncomplete: integer('input-incomplete', 1),
        iterationCount: integer('iteration-count', 1),
        converged: integer('converged', 1),
        iterationLimitReached: integer('limit-reached', 1),
        complete: integer('complete', 1)
      }
    }
  } satisfies GPUSplatSemanticComponentsProps;
  const scoreProps = {
    ...props,
    mode: 'scores',
    input: {...props.input, scores: float('scores', rowCount)}
  } satisfies GPUSplatSemanticComponentsProps;
  return {graph, props, scoreProps, integer, float};
}

function expectRefusal(props: unknown, message: string) {
  expect(() => new GPUSplatSemanticComponents(props as GPUSplatSemanticComponentsProps)).toThrow(
    `gpu-splat-semantic-components ${message}`
  );
}

it('walks weak same-label components, ignoring masks, missing labels and uncounted slots', () => {
  const scene = makeSemanticLabelFixture();
  expect(computeSplatSemanticComponentsReference(scene)).toEqual({
    componentIds: [0, 0, MISSING_COMPONENT, 3, 3, 5, MISSING_COMPONENT, MISSING_COMPONENT, 8],
    componentSizes: [2, 2, 0, 2, 2, 1, 0, 0, 1],
    componentCount: 4,
    candidateOverflow: 0,
    inputIncomplete: 0,
    complete: 1
  });
  const neighborStatus = new Uint32Array(scene.counts.length);
  neighborStatus[2] = 4; // A masked row still carries evidence of lost candidate support.
  expect(computeSplatSemanticComponentsReference({...scene, neighborStatus})).toMatchObject({
    componentCount: 4,
    candidateOverflow: 1,
    complete: 0
  });
});

it('uses an inclusive score cutoff and joins across a bridge once its score qualifies', () => {
  const scene = makeSemanticScoreFixture();
  expect(computeSplatSemanticComponentsReference(scene)).toEqual({
    componentIds: [
      0,
      0,
      MISSING_COMPONENT,
      3,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      7,
      MISSING_COMPONENT
    ],
    componentSizes: [2, 2, 0, 1, 0, 0, 0, 1, 0],
    componentCount: 3,
    candidateOverflow: 0,
    inputIncomplete: 0,
    complete: 1
  });
  expect(
    computeSplatSemanticComponentsReference({...scene, minimumSimilarity: 0.25, inputComplete: 0})
  ).toEqual({
    componentIds: [
      0,
      0,
      0,
      0,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      7,
      MISSING_COMPONENT
    ],
    componentSizes: [4, 4, 4, 4, 0, 0, 0, 1, 0],
    componentCount: 2,
    candidateOverflow: 0,
    inputIncomplete: 1,
    complete: 0
  });
});

it('supports signed score zeros and treats subnormal words as outside the supported range', () => {
  const scene = makeSemanticSmallScoreFixture();
  const admitted = [0, 1, MISSING_COMPONENT, MISSING_COMPONENT, 4];
  const [positiveSubnormal, negativeSubnormal, minimumNormal] = scene.scores.subarray(2);
  expect(computeSplatSemanticComponentsReference(scene)).toMatchObject({
    componentIds: admitted,
    componentSizes: [1, 1, 0, 0, 1],
    componentCount: 3,
    complete: 1
  });
  expect(
    computeSplatSemanticComponentsReference({...scene, minimumSimilarity: positiveSubnormal})
  ).toMatchObject({
    componentIds: Array(5).fill(MISSING_COMPONENT),
    componentCount: 0,
    complete: 0
  });
  for (const minimumSimilarity of [positiveSubnormal, negativeSubnormal]) {
    expect(() => getGPUSplatSemanticComponentsParameterValues({minimumSimilarity})).toThrow(
      'gpu-splat-semantic-components minimumSimilarity must encode a normal float32 in [-1, 1] or zero'
    );
  }
  expect(getGPUSplatSemanticComponentsParameterValues({minimumSimilarity: minimumNormal})[0]).toBe(
    minimumNormal
  );
});

it('refuses malformed modes, semantic views, neighbour layouts and iteration budgets', () => {
  const {props, scoreProps, integer, float} = makeFixture();
  const {input, neighbors} = props;
  expectRefusal({...props, mode: 'unknown'}, "mode must be 'labels' or 'scores'");
  expectRefusal({...props, input: undefined}, 'input must be given as an object');
  expectRefusal({...props, input: {}}, 'input.labels must be one packed view');
  expectRefusal(
    {...props, input: {...input, labels: float('wrong-labels', 2)}},
    'input.labels must be packed, uint32-aligned uint32'
  );
  expectRefusal(
    {...scoreProps, input: {...scoreProps.input, scores: integer('wrong-scores', 2)}},
    'input.scores must be packed, uint32-aligned float32'
  );
  expectRefusal(
    {
      ...props,
      input: {
        ...input,
        labels: integer('too-many-rows', GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS + 1)
      }
    },
    'input.labels.length must be an integer in [0, 524288]'
  );
  expectRefusal({...props, mask: integer('short-mask', 1)}, 'mask must have 2 rows');
  expectRefusal(
    {...props, input: {...input, validity: float('wrong-validity', 2)}},
    'input.validity must be packed, uint32-aligned uint32'
  );
  expectRefusal(
    {...props, input: {...input, status: null}},
    'input.status must be given as an object'
  );
  expectRefusal(
    {...props, input: {...input, status: {}}},
    'input.status.complete must be one packed view'
  );
  expectRefusal(
    {...props, input: {...input, status: {complete: integer('long-input-status', 2)}}},
    'input.status.complete must have 1 rows'
  );
  expectRefusal(
    {
      ...props,
      input: {...input, status: {...input.status, approximation: integer('long-loss-status', 2)}}
    },
    'input.status.approximation must have 1 rows'
  );
  expectRefusal(
    {...props, maximumIterations: 65},
    'maximumIterations must be an integer in [0, 64]'
  );
  expectRefusal(
    {...props, maximumIterations: -1},
    'maximumIterations must be an integer in [0, 64]'
  );
  expectRefusal({...props, neighbors: undefined}, 'neighbors must be given');
  expectRefusal(
    {...props, neighbors: {...neighbors, capacity: 65}},
    'neighbors.capacity must be an integer in [1, 64]'
  );
  expectRefusal(
    {...props, neighbors: {...neighbors, indices: integer('short-neighbors', 3)}},
    'neighbors.indices must have 4 rows'
  );
  expectRefusal(
    {...props, neighbors: {...neighbors, counts: integer('short-counts', 1)}},
    'neighbors.counts must have 2 rows'
  );
  expectRefusal(
    {...props, neighbors: {...neighbors, queryOrder: {kind: 'explicit', queryRows: input.labels}}},
    'neighbors.queryRows is unsupported'
  );
  expectRefusal(
    {...props, neighbors: {...neighbors, status: integer('short-neighbor-status', 1)}},
    'neighbors.status must have 2 rows'
  );
});

it('checks the packed score settings, writable status fields, lengths and buffer ownership', () => {
  const {graph, props, scoreProps, integer, float} = makeFixture();
  const {output, input} = props;
  expect(Array.from(getGPUSplatSemanticComponentsParameterValues())).toEqual([0.5]);
  expect(Array.from(getGPUSplatSemanticComponentsParameterValues({minimumSimilarity: -1}))).toEqual(
    [-1]
  );
  expectRefusal({...props, minimumSimilarity: 0.5}, "minimumSimilarity requires mode 'scores'");
  expectRefusal(
    {...props, parameters: float('unused-parameters', 1)},
    "parameters requires mode 'scores'"
  );
  expectRefusal(
    {...scoreProps, parameters: integer('wrong-parameters', 1)},
    'parameters must be packed, uint32-aligned float32'
  );
  expectRefusal(
    {...scoreProps, parameters: float('long-parameters', 2)},
    'parameters must have 1 rows'
  );
  expectRefusal(
    {...scoreProps, minimumSimilarity: 1.5},
    'minimumSimilarity must be a finite number in [-1, 1]'
  );
  expectRefusal(
    {...scoreProps, minimumSimilarity: NaN},
    'minimumSimilarity must be a finite number in [-1, 1]'
  );
  expectRefusal({...props, output: null}, 'output must be given as an object');
  expectRefusal(
    {...props, output: {...output, status: undefined}},
    'output.status must be given as an object'
  );
  expectRefusal(
    {...props, output: {...output, status: {...output.status, overflow: integer('overflow', 1)}}},
    'output.status.overflow has no writer'
  );
  for (const name of Object.keys(output.status)) {
    expectRefusal(
      {...props, output: {...output, status: {...output.status, [name]: undefined}}},
      `output.status.${name} must be one packed view`
    );
  }
  expectRefusal(
    {
      ...props,
      output: {...output, status: {...output.status, complete: integer('long-status', 2)}}
    },
    'output.status.complete must have 1 rows'
  );
  expectRefusal(
    {...props, output: {...output, componentIds: float('ids-float', 2)}},
    'output.componentIds must be packed, uint32-aligned uint32'
  );
  expectRefusal(
    {...props, output: {...output, componentSizes: integer('short-sizes', 1)}},
    'output.componentSizes must have 2 rows'
  );
  expectRefusal(
    {...props, output: {...output, componentIds: input.labels}},
    'outputs must not share buffers with inputs: output.componentIds conflicts with input.labels'
  );
  const mean = float('lifted-mean', 2);
  const meanWords = graph.createDataView(mean.buffer, {format: 'uint32', length: 2});
  expectRefusal(
    {
      ...props,
      input: {...input, mean},
      output: {...output, componentIds: meanWords}
    },
    'outputs must not share buffers with inputs: output.componentIds conflicts with input.mean'
  );
  expectRefusal(
    {
      ...scoreProps,
      input: {...scoreProps.input, sourceIds: output.componentIds}
    },
    'outputs must not share buffers with inputs: output.componentIds conflicts with input.sourceIds'
  );
  expectRefusal(
    {...props, output: {...output, componentSizes: output.componentIds}},
    'output.componentSizes must use a different buffer from output.componentIds'
  );
});

it('keeps the producer identity and input or output path in packed-view errors', () => {
  const {props, scoreProps, float, integer} = makeFixture();
  const id = 'semantic-review';
  const wrongFloat = float('wrong-packed-format', 2);
  const cases = [
    ['input.labels', {...props, input: {...props.input, labels: wrongFloat}}],
    ['input.validity', {...props, input: {...props.input, validity: wrongFloat}}],
    ['parameters', {...scoreProps, parameters: integer('wrong-settings-format', 1)}],
    ['output.componentSizes', {...props, output: {...props.output, componentSizes: wrongFloat}}]
  ] as const;
  for (const [path, propsWithWrongFormat] of cases) {
    expect(
      () =>
        new GPUSplatSemanticComponents({
          ...propsWithWrongFormat,
          id
        } as unknown as GPUSplatSemanticComponentsProps)
    ).toThrow(
      expect.objectContaining({
        id,
        contributor: 'GPUSplatSemanticComponents',
        path,
        code: 'VIEW_FORMAT'
      })
    );
  }
});

it('refuses wider inherited status maps before they can lose an unsupported GPU flag', () => {
  const {props, integer} = makeFixture();
  const wideStatus = {...props.input.status, overflow: integer('upstream-overflow', 1)};
  const withWideStatus: GPUSplatSemanticComponentsProps = {
    ...props,
    input: {...props.input, status: wideStatus}
  };
  expectRefusal(withWideStatus, 'input.status.overflow is unsupported');
  const unknownLoss = {...props.input.status, failed: integer('upstream-failed', 1)};
  expectRefusal(
    {...props, input: {...props.input, status: unknownLoss}},
    'input.status.failed is unsupported'
  );
});

it('protects each optional borrowed neighbour view when other producer metadata is absent', () => {
  const {graph, props, float} = makeFixture();
  const radius = float('borrowed-neighbor-radius', 1);
  const positions = createTransientView(graph, 'borrowed-neighbor-positions', 'float32x3', 2);
  for (const [name, borrowed] of [
    ['radius', radius],
    ['positions', positions]
  ] as const) {
    const complete = graph.createDataView(borrowed.buffer, {format: 'uint32', length: 1});
    expectRefusal(
      {
        ...props,
        neighbors: {...props.neighbors, [name]: borrowed},
        output: {...props.output, status: {...props.output.status, complete}}
      },
      `outputs must not share buffers with inputs: output.status.complete conflicts with neighbors.${name}`
    );
  }
});

it.each([
  'maxComputeWorkgroupSizeX',
  'maxComputeInvocationsPerWorkgroup'
] as const)('preflights %s before allocating a zero-budget reduction', limit => {
  const {graph, props} = makeFixture(1, 1);
  Object.defineProperty(graph.device.limits, limit, {value: 128});
  const components = new GPUSplatSemanticComponents({...props, maximumIterations: 0});
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  expect(() => components.getCommandNodes(graph)).toThrow(
    'gpu-splat-semantic-components workgroupSize must be at most 128'
  );
  expect(allocate).not.toHaveBeenCalled();
  allocate.mockRestore();
});

it('declares the input and output status passes with or without a settings upload', () => {
  const labelFixture = makeFixture(0);
  const scoreFixture = makeFixture(0);
  const labelNodes = new GPUSplatSemanticComponents(labelFixture.props).getCommandNodes(
    labelFixture.graph
  );
  const scoreNodes = new GPUSplatSemanticComponents(scoreFixture.scoreProps).getCommandNodes(
    scoreFixture.graph
  );
  expect(labelNodes.map(node => node.id)).toEqual([
    'gpu-splat-semantic-components-input-status',
    'gpu-splat-semantic-components-empty-counts',
    'gpu-splat-semantic-components-publish-status'
  ]);
  expect(scoreNodes.map(node => node.id)).toEqual([
    'gpu-splat-semantic-components-settings-upload',
    ...labelNodes.map(node => node.id)
  ]);
});

it('snapshots bindings and gates the published solver and provisional forest flattening', () => {
  const {graph, scoreProps, float, integer} = makeFixture(3);
  const props = {...scoreProps, maximumIterations: 3, parameters: float('runtime-settings', 1)};
  const components = new GPUSplatSemanticComponents(props);
  props.maximumIterations = 99;
  props.neighbors.capacity = 64;
  props.input.scores = float('replacement-scores', 1);
  props.output.status.complete = integer('replacement-status', 2);
  const nodes = components.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(components.estimatedCommandNodeCount);
  const roundNodes = nodes.filter(node => node.id.includes('-weak-components-iteration-'));
  expect(roundNodes).toHaveLength(9);
  for (const node of roundNodes)
    expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  const flattenNodes = nodes.filter(node => node.id.includes('-flatten-'));
  expect(flattenNodes).toHaveLength(2);
  for (const node of flattenNodes)
    expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  const sources = getParsedKernelSources(nodes);
  expect(sources.get(`${components.id}-membership`)).toContain(
    'bitcast<f32>(value) >= bitcast<f32>(settings[settingsOffset])'
  );
  expect(sources.get(`${components.id}-membership`)).toContain(
    'var<storage, read> settings: array<u32>'
  );
  expect(sources.get(`${components.id}-offsets`)).toContain('index * 2u');
  expect(sources.get(`${components.id}-semantic-edges`)).toContain('if (other >= 3u)');
  expect(sources.get(`${components.id}-publish-status`)).toContain(
    'candidateOverflow[candidateOverflowOffset] == 0u'
  );
});

it('accounts for two workgroups in each 257-row vertex pass and one in each reset', () => {
  const {graph, props} = makeFixture(257, 1);
  const components = new GPUSplatSemanticComponents({...props, maximumIterations: 2});
  const solverNodes = components
    .getCommandNodes(graph)
    .filter(node => node.id.startsWith(`${components.id}-weak-components`));
  expect(solverNodes).toHaveLength(7);
  for (const node of solverNodes) {
    const reset = node.id.endsWith('-reset');
    expect(node.workload).toMatchObject({
      operation: 'GPUSplatSemanticComponents',
      commandCount: 1,
      maximumWorkgroupCount: reset ? 1 : 2,
      maximumInvocationCount: reset ? 256 : 512
    });
  }
});

it('gates and flattens both raster and semantic forests with the same schedule', () => {
  const {graph, props, integer} = makeFixture(3);
  const componentId = 'semantic-forest';
  const rasterId = 'raster-forest';
  const ready = integer('raster-forest-ready', 1);
  const rasterNodes = getComponentForestNodes(
    graph,
    rasterId,
    'RasterForestFixture',
    {
      input: {
        id: 'classes',
        format: 'uint32',
        storage: {kind: 'buffer', values: props.input.labels}
      },
      grid: {width: 3, height: 1},
      maximumIterations: 1
    },
    {
      converged: integer('raster-converged', 1),
      iterationCount: integer('raster-iteration-count', 1)
    },
    integer('raster-vertex-mask', 3),
    integer('raster-parents', 3),
    ready,
    1
  );
  const semanticNodes = new GPUSplatSemanticComponents({
    ...props,
    id: componentId,
    maximumIterations: 1
  }).getCommandNodes(graph);
  const forestSchedule = (nodes: typeof semanticNodes, id: string) =>
    nodes.flatMap(node => {
      const suffix = node.id.slice(id.length + 1);
      if (!/^(arm$|weak-components-|advance-|flatten-)/.test(suffix)) return [];
      const condition = node.condition;
      const offset =
        condition?.source === 'gpu' && condition.mode === 'indirect' ? condition.byteOffset : null;
      return [{suffix, offset}];
    });
  const expected = [
    {suffix: 'arm', offset: null},
    {suffix: 'weak-components-initialize', offset: null},
    {suffix: 'weak-components-iteration-0-reset', offset: 0},
    {suffix: 'weak-components-iteration-0-hook', offset: 12},
    {suffix: 'weak-components-iteration-0-jump', offset: 12},
    {suffix: 'advance-0', offset: null},
    {suffix: 'flatten-0', offset: 12},
    {suffix: 'flatten-1', offset: 12}
  ];
  expect(forestSchedule(rasterNodes, rasterId)).toEqual(expected);
  expect(forestSchedule(semanticNodes, componentId)).toEqual(expected);
  expect(rasterNodes[0].id).toBe(`${rasterId}-topology`);
  expect(rasterNodes[1].resources).toContainEqual({buffer: ready, usage: 'storage-read-write'});
});

it('bounds the maximal declaration including the two published reductions', () => {
  const {graph, props} = makeFixture(GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS, 64);
  const components = new GPUSplatSemanticComponents({...props, maximumIterations: 64});
  expect(components.getCommandNodes(graph).length).toBeLessThanOrEqual(
    components.estimatedCommandNodeCount
  );
});
