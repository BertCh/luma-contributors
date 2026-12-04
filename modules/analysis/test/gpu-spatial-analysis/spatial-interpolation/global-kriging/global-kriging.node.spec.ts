// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUGlobalKrigingParameterValues,
  GPUGlobalKriging,
  type GPUGlobalKrigingProps
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/global-kriging/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {predictDenseSphericalKriging} from './dense-kriging-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createProps(graph: GPUCommandGraph, sampleCount = 2, queryCount = 2) {
  return {
    positions: createTransientView(graph, 'positions', 'float32x2', sampleCount),
    observations: createTransientView(graph, 'observations', 'float32x2', sampleCount),
    queries: createTransientView(graph, 'queries', 'float32x2', queryCount),
    samplePairCapacity: 4,
    queryPairCapacity: 4,
    covariance: {model: 'spherical', sill: 2, nugget: 0.5, range: 2},
    output: {
      values: createTransientView(graph, 'predictions', 'float32', queryCount),
      validity: createTransientView(graph, 'validity', 'uint32', queryCount),
      residualSquared: createTransientView(graph, 'verified-residual', 'float32', 1),
      status: {
        code: createTransientView(graph, 'code', 'uint32', 1),
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'limit', 'uint32', 1),
        candidateOverflow: createTransientView(graph, 'candidate-overflow', 'uint32', 1)
      }
    }
  } satisfies GPUGlobalKrigingProps;
}

it('checks the dense oracle against hand-derived direct solves and exact compact support', () => {
  // A = [[3,5/8],[5/8,5/2]], b = [4,0], so alpha = [128/91,-32/91].
  const result = predictDenseSphericalKriging({
    positions: [
      [0, 0],
      [1, 0]
    ],
    observations: [
      [7, 0.5],
      [3, 0]
    ],
    queries: [
      [0, 0],
      [-1, 0],
      [3, 0],
      [1, 0],
      [NaN, 0]
    ],
    range: 2,
    sill: 2,
    nugget: 0.5,
    mean: 3
  });
  expect(result[0]).toBeCloseTo(3 + 300 / 91, 13);
  expect(result[1]).toBeCloseTo(3 + 80 / 91, 13);
  expect(result[2]).toBe(3);
  expect(result[3]).toBeCloseTo(3, 13);
  expect(result[4]).toBeNaN();

  // At coincident sites the nugget contributes to C12. With A11=3 and A22=4.5,
  // both latent cross covariances are 2.5 and alpha0 + alpha1 = 32/29.
  const duplicate = predictDenseSphericalKriging({
    positions: [
      [0, 0],
      [0, 0],
      [1, 0],
      [0, 0]
    ],
    observations: [
      [7, 0.5],
      [3, 2],
      [999, 0],
      [999, -1]
    ],
    queries: [[0, 0]],
    mask: [1, 2, 0, 1],
    range: 2,
    sill: 2,
    nugget: 0.5,
    mean: 3
  });
  expect(duplicate[0]).toBeCloseTo(3 + 80 / 29, 13);
});

it('validates the explicit spherical model and representable parameter values', () => {
  const covariance = {model: 'spherical', nugget: 0.5, sill: 2, range: 4} as const;
  expect([...getGPUGlobalKrigingParameterValues({covariance, mean: -3})]).toEqual([
    1, -3, 0, 0, 0, 0.5, 2, 4
  ]);
  const badValues = [
    [{...covariance, model: 'gaussian'}, /covariance.model must be spherical/],
    [{...covariance, range: 2 ** -33}, /covariance.range must be a finite number in/],
    [{...covariance, range: 2 ** 61}, /covariance.range must be a finite number in/],
    [{...covariance, sill: -1}, /covariance.sill must be a finite number in/],
    [{...covariance, nugget: Infinity}, /covariance.nugget must be a finite number in/],
    [
      {...covariance, nugget: 0, sill: 0},
      /covariance.sill plus covariance.nugget must be a finite number in/
    ],
    [
      {...covariance, nugget: 3e38, sill: 3e38},
      /covariance.sill plus covariance.nugget must be a finite number in/
    ]
  ] as const;
  for (const [invalid, message] of badValues) {
    expect(() =>
      Reflect.apply(getGPUGlobalKrigingParameterValues, undefined, [{covariance: invalid}])
    ).toThrow(new RegExp(`^global-kriging ${message.source}`));
  }
  expect(() => getGPUGlobalKrigingParameterValues({covariance, mean: Infinity})).toThrow(
    /^global-kriging mean must be a finite number in/
  );
});

type RefusalCase = [
  name: string,
  changes: (graph: GPUCommandGraph, props: ReturnType<typeof createProps>) => object,
  message: RegExp
];

const refusals: RefusalCase[] = [
  [
    'missing covariance source',
    () => ({covariance: undefined}),
    /parameters must be supplied alone/
  ],
  [
    'two covariance sources',
    graph => ({parameters: createTransientView(graph, 'parameters', 'float32', 8)}),
    /parameters must be supplied alone/
  ],
  [
    'short parameters',
    graph => ({
      parameters: createTransientView(graph, 'short-parameters', 'float32', 7),
      covariance: undefined
    }),
    /parameters must have 8 rows/
  ],
  [
    'zero samples',
    graph => ({positions: createTransientView(graph, 'empty-positions', 'float32x2', 0)}),
    /positions.length.*\[1, 2048\]/
  ],
  [
    'too many samples',
    graph => ({positions: createTransientView(graph, 'large-positions', 'float32x2', 2049)}),
    /positions.length.*\[1, 2048\]/
  ],
  [
    'too many queries',
    graph => ({queries: createTransientView(graph, 'large-queries', 'float32x2', 4097)}),
    /queries.length.*4096/
  ],
  [
    'wrong observation format',
    graph => ({observations: createTransientView(graph, 'wrong-format', 'float32', 2)}),
    /observations must.*float32x2/
  ],
  [
    'short observations',
    graph => ({observations: createTransientView(graph, 'short-observations', 'float32x2', 1)}),
    /observations must have 2 rows/
  ],
  [
    'short sample mask',
    (_graph, props) => ({mask: props.output.status.code}),
    /mask must have 2 rows/
  ],
  [
    'zero sample pair capacity',
    () => ({samplePairCapacity: 0}),
    /samplePairCapacity.*\[1, 131072\]/
  ],
  [
    'excessive query pair capacity',
    () => ({queryPairCapacity: 131073}),
    /queryPairCapacity.*\[1, 131072\]/
  ],
  ['excessive iteration budget', () => ({maximumIterations: 129}), /maximumIterations.*\[1, 128\]/],
  ['zero iteration budget', () => ({maximumIterations: 0}), /maximumIterations.*\[1, 128\]/],
  [
    'negative residual budget',
    () => ({toleranceSquared: -1}),
    /toleranceSquared must be a finite number in/
  ],
  [
    'unrepresentable residual budget',
    () => ({toleranceSquared: 1e40}),
    /toleranceSquared must be a finite number in/
  ],
  [
    'a 2^64 residual budget',
    () => ({toleranceSquared: 2 ** 64}),
    /toleranceSquared.*\[2\^63, 1e21\).*PCG shader literal encoder/
  ],
  [
    'a geographic coordinate context',
    () => ({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}}),
    /does not support longitude-latitude coordinates; project positions to a planar frame first$/
  ],
  [
    'missing status',
    (_graph, props) => ({output: {...props.output, status: undefined}}),
    /output.status must supply scalar solver views/
  ],
  [
    'short predictions',
    (_graph, props) => ({output: {...props.output, values: props.output.residualSquared}}),
    /output.values must cover queries.length \(2\)/
  ],
  [
    'short validity',
    (_graph, props) => ({output: {...props.output, validity: props.output.status.code}}),
    /output.validity must cover queries.length \(2\)/
  ],
  [
    'a nonscalar residual',
    (_graph, props) => ({output: {...props.output, residualSquared: props.output.values}}),
    /output.residualSquared must have 1 rows/
  ],
  [
    'a nonscalar status',
    (_graph, props) => ({
      output: {...props.output, status: {...props.output.status, complete: props.output.validity}}
    }),
    /output.status.complete must have 1 rows/
  ],
  [
    'an unwritten status',
    (graph, props) => ({
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          iterationCount: createTransientView(graph, 'unwritten', 'uint32', 1)
        }
      }
    }),
    /output.status.iterationCount/
  ],
  [
    'aliased status outputs',
    (_graph, props) => ({
      output: {
        ...props.output,
        status: {...props.output.status, complete: props.output.status.code}
      }
    }),
    /output.status.*overlap/
  ],
  [
    'input and output aliasing',
    (graph, props) => ({
      output: {
        ...props.output,
        values: graph.createDataView(props.positions.buffer, {format: 'float32', length: 2})
      }
    }),
    /outputs must not share buffers with inputs/
  ]
];

it.each(refusals)('refuses %s at construction', (_name, getChanges, message) => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const changes = getChanges(graph, props);
  expect(() => Reflect.construct(GPUGlobalKriging, [{...props, ...changes}])).toThrow(
    new RegExp(`^global-kriging ${message.source}`)
  );
});

it.each([
  2 ** 63 - 2 ** 39,
  2 ** 72
])('accepts a safely encoded residual budget of %s', toleranceSquared => {
  const graph = new GPUCommandGraph(device);
  const contributor = new GPUGlobalKriging({...createProps(graph), toleranceSquared});
  expect(contributor.toleranceSquared).toBe(toleranceSquared);
});

it('accepts disjoint packed outputs across publication passes and checks aliases within them', () => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph, 1, 1);
  const packed = createTransientView(graph, 'packed-outputs', 'uint32', 2);
  const code = graph.createDataView(packed.buffer, {format: 'uint32', length: 1, byteOffset: 0});
  const values = graph.createDataView(packed.buffer, {format: 'float32', length: 1, byteOffset: 4});
  const output = {...props.output, values, status: {...props.output.status, code}};

  recordWGSLKernelNodes(graph);
  const contributor = new GPUGlobalKriging({...props, output, maximumIterations: 1});
  contributor.getCommandNodes(graph);
  const statusPass = getWGSLKernelNodeRecord(graph, 'global-kriging-publish-status');
  const predictionPass = getWGSLKernelNodeRecord(graph, 'global-kriging-predict');
  expect(statusPass?.bindings.find(binding => binding.name === 'code')?.view).toBe(code);
  expect(predictionPass?.bindings.find(binding => binding.name === 'predictions')?.view).toBe(
    values
  );

  const overlappingValues = graph.createDataView(packed.buffer, {format: 'float32', length: 1});
  expect(
    () => new GPUGlobalKriging({...props, output: {...output, values: overlappingValues}})
  ).toThrow(
    /^global-kriging output.values and output.status.code logical byte ranges must not overlap$/
  );

  const adjacentStatus = graph.createDataView(packed.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  expect(
    () =>
      new GPUGlobalKriging({
        ...props,
        output: {...props.output, status: {...output.status, complete: adjacentStatus}}
      })
  ).toThrow(
    /^global-kriging output.status.code chunk 0 and output.status.complete chunk 0 aligned binding byte ranges must not overlap$/
  );
});

it('snapshots the shape and models, bounds the largest declaration, and verifies the final product', () => {
  const graph = new GPUCommandGraph(device);
  const original = createProps(graph, 2048, 4096);
  const input = {
    ...original,
    samplePairCapacity: 131072,
    queryPairCapacity: 131072,
    maximumIterations: 128
  };
  const originalCode = input.output.status.code;
  const contributor = new GPUGlobalKriging(input);
  input.covariance.range = -1;
  input.maximumIterations = 0;
  input.output.status.code = input.output.validity;
  recordWGSLKernelNodes(graph);
  const nodes = contributor.getCommandNodes(graph);
  const statusNode = getWGSLKernelNodeRecord(graph, 'global-kriging-publish-status');
  expect(statusNode?.bindings.find(binding => binding.name === 'code')?.view).toBe(originalCode);
  expect(contributor.maximumIterations).toBe(128);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id === 'global-kriging-sample-support-index-offsets')).toBe(true);
  expect(nodes.some(node => node.id === 'global-kriging-query-support-index-offsets')).toBe(true);
  expect(
    nodes.some(
      node =>
        node.id.startsWith('global-kriging-pcg-iteration-127-') && node.condition?.source === 'gpu'
    )
  ).toBe(true);
  expect(nodes.some(node => node.id.startsWith('global-kriging-verify-product-'))).toBe(true);
  const kernels = getGPUCommandNodeKernelSources(
    nodes.filter(node =>
      ['prepare-matrix', 'assemble-covariance', 'classify'].includes(node.workload?.variant ?? '')
    )
  );
  expect(kernels).toHaveLength(3);
  expect(kernels[0].source).toContain(
    'select(0u, supportOffsets[supportOffsetsOffset + index], code == 0u)'
  );
  expect(kernels[1].source).toContain('item - row - 1u');
  expect(kernels[1].source).toContain(
    'read_positions(min(row, column)), read_positions(max(row, column))'
  );
  expect(kernels[2].source).toContain('let verified = verifiedResidual[verifiedResidualOffset]');
  expect(kernels[2].source).toContain('recursive <= ');
  expect(kernels[2].source).toContain('verified > ');
});

it('declares a one-sample fit and scalar diagnostics with no query rows', () => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph, 1, 0);
  const nodes = new GPUGlobalKriging({...props, maximumIterations: 1}).getCommandNodes(graph);
  expect(nodes.some(node => node.id === 'global-kriging-publish-status')).toBe(true);
  expect(nodes.some(node => node.id.startsWith('global-kriging-query-support'))).toBe(false);
  expect(nodes.some(node => node.id === 'global-kriging-predict')).toBe(false);
});
