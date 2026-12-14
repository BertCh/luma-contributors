// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline, VertexFormat} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {afterAll, expect, it, vi} from 'vitest';
import {
  GPUMeshHelmholtzHodge,
  GPUMeshHelmholtzHodgeOperation,
  type GPUMeshHelmholtzHodgeProps
} from '../../../../src/gpu-spatial-analysis/mesh-differential/helmholtz-hodge/index';
import {GPUMeshDifferentialOperators} from '../../../../src/gpu-spatial-analysis/mesh-differential/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {expectValidQueryShaderLiterals} from '../../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {createMeshOutputs} from '../mesh-differential-fixture';
import {createHodgeOutput} from './mesh-helmholtz-hodge-fixture';
import {
  CIRCULATION_FIELD,
  CIRCULATION_MESH,
  computeMeshHodgeReference,
  DISCONNECTED_GRADIENT_FIELD,
  DISCONNECTED_GRADIENT_MESH,
  measureMeshHodgeResidual,
  MIXED_FIELD
} from './mesh-helmholtz-hodge-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createProps(graph: GPUCommandGraph, vertexCount = 4, triangleCount = 2) {
  const allocate = <Format extends VertexFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, name, format, length);
  const props: GPUMeshHelmholtzHodgeProps = {
    positions: allocate('positions', 'float32x3', vertexCount),
    triangles: allocate('triangles', 'uint32x3', triangleCount),
    faceVectors: allocate('face-vectors', 'float32x3', triangleCount),
    output: createHodgeOutput(allocate, vertexCount, triangleCount),
    maximumIterations: 2,
    toleranceSquared: 0.25
  };
  return {props, allocate};
}

function expectNear(actual: readonly number[], expected: readonly number[]) {
  expect(actual.length).toBe(expected.length);
  expected.forEach((value, index) => expect(actual[index]).toBeCloseTo(value, 12));
}

it('recovers the prescribed potential separately in each component and zeros the isolated vertex', () => {
  const result = computeMeshHodgeReference(DISCONNECTED_GRADIENT_MESH, DISCONNECTED_GRADIENT_FIELD);
  expectNear(result.potential, [0, 0, 4, 8, -3, -1, 0]);
  expectNear(result.gradient.flat(), DISCONNECTED_GRADIENT_FIELD.flat());
  expectNear(result.residual.flat(), [0, 0, 0, 0, 0, 0]);
  expect(result.residualSquared).toBeCloseTo(0, 23);
});

it('keeps the circulation on unequal-area faces and projects only the added linear gradient', () => {
  const circulation = computeMeshHodgeReference(CIRCULATION_MESH, CIRCULATION_FIELD);
  expectNear(circulation.potential, [0, 0, 0, 0, 0]);
  expectNear(circulation.residual.flat(), CIRCULATION_FIELD.flat());

  const mixed = computeMeshHodgeReference(CIRCULATION_MESH, MIXED_FIELD);
  expectNear(mixed.potential, [0, 8, 6, -2, 1]);
  expectNear(mixed.gradient.flat(), [2, -1, 0, 2, -1, 0, 2, -1, 0, 2, -1, 0]);
  expectNear(mixed.residual.flat(), [-1, 0, -2, 0, -1 / 3, -1, 1, 0, 0, 0, 1, 1]);
  expectNear(measureMeshHodgeResidual(CIRCULATION_MESH, mixed.residual).adjoint, [0, 0, 0, 0, 0]);
});

it('rejects invalid props, packed layouts, ranges, lengths and aliases at construction', () => {
  const graph = new GPUCommandGraph(device);
  const {props, allocate} = createProps(graph);
  const {output} = props;
  const construct = (overrides: object) =>
    Reflect.construct(GPUMeshHelmholtzHodge, [{...props, ...overrides}]);

  expect(() => construct({output: undefined})).toThrow(
    /^mesh-helmholtz-hodge output must be an object/
  );
  expect(() => construct({output: {...output, status: undefined}})).toThrow(
    /^mesh-helmholtz-hodge output.status must be an object/
  );
  expect(() =>
    construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
  ).toThrow(/^mesh-helmholtz-hodge .*planar/);
  expect(() => construct({spatialContext: {coordinateSpace: 'planar', metric: 'none'}})).toThrow(
    /^mesh-helmholtz-hodge does not support the none metric/
  );

  const wrongFormat = allocate('wrong-format', 'float32x2', 2);
  for (const [field, format] of [
    ['positions', 'float32x3'],
    ['triangles', 'uint32x3'],
    ['faceVectors', 'float32x3']
  ]) {
    expect(() => construct({[field]: wrongFormat})).toThrow(
      new RegExp(`^mesh-helmholtz-hodge ${field} must.*${format}`)
    );
  }
  for (const count of [2, 65_536]) {
    expect(() =>
      construct({positions: allocate(`positions-${count}`, 'float32x3', count)})
    ).toThrow(/^mesh-helmholtz-hodge positions.length must.*\[3, 65535\]/);
  }
  for (const count of [0, 131_073]) {
    expect(() => construct({triangles: allocate(`triangles-${count}`, 'uint32x3', count)})).toThrow(
      /^mesh-helmholtz-hodge triangles.length must.*\[1, 131072\]/
    );
  }
  expect(() => construct({faceVectors: allocate('short-vectors', 'float32x3', 1)})).toThrow(
    /^mesh-helmholtz-hodge faceVectors must have 2 rows/
  );
  for (const [field, format, length] of [
    ['potential', 'float32', 4],
    ['gradient', 'float32x3', 2],
    ['residual', 'float32x3', 2],
    ['residualSquared', 'float32', 1]
  ] as const) {
    expect(() => construct({output: {...output, [field]: wrongFormat}})).toThrow(
      new RegExp(`^mesh-helmholtz-hodge output.${field} must.*${format}`)
    );
    const short = allocate(`wrong-length-${field}`, format, length + 1);
    expect(() => construct({output: {...output, [field]: short}})).toThrow(
      new RegExp(`^mesh-helmholtz-hodge output.${field} must have ${length} rows`)
    );
  }
  const longStatus = allocate('long-status', 'uint32', 2);
  for (const field of Object.keys(output.status)) {
    for (const [view, expected] of [
      [wrongFormat, '.*uint32'],
      [longStatus, ' have 1 rows']
    ] as const) {
      expect(() =>
        construct({output: {...output, status: {...output.status, [field]: view}}})
      ).toThrow(new RegExp(`^mesh-helmholtz-hodge output.status.${field} must${expected}`));
    }
  }
  expect(() =>
    construct({output: {...output, status: {...output.status, overflow: output.status.code}}})
  ).toThrow(/^mesh-helmholtz-hodge output.status.overflow has no writer/);
  for (const maximumIterations of [0, 1.5, 129]) {
    expect(() => construct({maximumIterations})).toThrow(
      /^mesh-helmholtz-hodge maximumIterations must.*\[1, 128\]/
    );
  }
  for (const toleranceSquared of [0, 1e-21, NaN, Infinity, 1e39]) {
    expect(() => construct({toleranceSquared})).toThrow(
      /^mesh-helmholtz-hodge toleranceSquared must/
    );
  }
  expect(() => construct({output: {...output, residual: props.faceVectors}})).toThrow(
    /^mesh-helmholtz-hodge outputs must not share buffers with inputs.*output.residual.*faceVectors/
  );
  expect(() => construct({output: {...output, residual: output.gradient}})).toThrow(
    /^mesh-helmholtz-hodge .*output.gradient.*output.residual.*must not overlap/
  );
  const backing = allocate('shared-status', 'uint32', 2).buffer;
  const complete = graph.createDataView(backing, {format: 'uint32', length: 1, byteOffset: 0});
  const code = graph.createDataView(backing, {format: 'uint32', length: 1, byteOffset: 4});
  expect(() =>
    construct({output: {...output, status: {...output.status, code, complete}}})
  ).toThrow(/^mesh-helmholtz-hodge .*aligned binding byte ranges must not overlap/);
});

it('captures the validated ports and builds GPU-gated components and PCG with symmetric grounding', () => {
  const graph = new GPUCommandGraph(device);
  // Include more than two SpMV row blocks while keeping the input shape fixed.
  const {props, allocate} = createProps(graph, 8193);
  const contributor = new GPUMeshHelmholtzHodge(props);
  const originalGradient = props.output.gradient;
  const originalCode = props.output.status.code;
  props.output.gradient = allocate('replacement', 'float32x3', 1);
  props.output.status.code = allocate('replacement-code', 'uint32', 2);
  props.maximumIterations = 4;
  const nodes = contributor.getCommandNodes(graph);
  expect(
    nodes
      .find(node => node.id.endsWith('-publish-faces'))
      ?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalGradient)
  ).toBe(true);
  expect(
    nodes
      .find(node => node.id.endsWith('-publish-status'))
      ?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalCode)
  ).toBe(true);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.find(node => node.id.endsWith('components-iteration-0-hook'))).toMatchObject({
    condition: {source: 'gpu', mode: 'indirect'}
  });
  expect(
    nodes.some(
      node => node.id.includes('pcg-iteration-1-') && node.type === 'compute' && node.condition
    )
  ).toBe(true);
  expect(nodes.some(node => node.id.includes('pcg-iteration-2-'))).toBe(false);
  const kernels = getParsedKernelSources(
    nodes.filter(
      node =>
        node.type === 'compute' &&
        node.kernel &&
        node.workload?.operation === 'GPUMeshHelmholtzHodge'
    )
  );
  const source = [...kernels.values()].join('\n');
  expect(source).toContain(
    'labels[labelsOffset + row] != row && labels[labelsOffset + column] != column'
  );
  expect(source).toContain('const VERTEX_COUNT: u32 = 8193u;');
  expect(source).toContain('let square = value * value;');
  expect(source).toContain('weakNormSquared > TOLERANCE_SQUARED');
});

it('preserves component dispatch IDs and reports upstream workload only for Hodge', () => {
  const preflightDevice = createNullWebGPUDevice();
  Object.defineProperty(preflightDevice, 'props', {
    value: {...preflightDevice.props, _cacheShaders: false, _cachePipelines: false}
  });
  const pipelines = vi
    .spyOn(preflightDevice, 'createComputePipeline')
    .mockImplementation(({id}) => ({id, hash: '', destroy() {}}) as ComputePipeline);
  try {
    const graph = new GPUCommandGraph(preflightDevice);
    const {props, allocate} = createProps(graph, 257, 1);
    const contributor = new GPUMeshHelmholtzHodge({...props, maximumIterations: 1});
    const heat = new GPUMeshDifferentialOperators({
      id: 'mesh-heat',
      positions: props.positions,
      triangles: props.triangles,
      geodesic: {
        parameters: allocate('heat-parameters', 'float32', 2),
        maximumIterations: 1
      },
      output: createMeshOutputs(allocate, 257, 1, {heat: true})
    });
    graph.add(contributor);
    graph.add(heat);
    const compiled = graph.compile();
    try {
      const {preflight} = compiled;
      const componentNodes = preflight.nodes.filter(node =>
        /^mesh-helmholtz-hodge-components-(?:initialize|iteration-)/.test(node.id)
      );
      expect(componentNodes).toHaveLength(97);
      for (const node of componentNodes) {
        const workgroups = node.id.endsWith('-reset') ? 1 : 2;
        expect(node).toMatchObject({
          commandCount: 1,
          maximumWorkgroupCount: workgroups,
          maximumInvocationCount: 256 * workgroups
        });
      }
      expect(componentNodes.reduce((sum, node) => sum + node.commandCount, 0)).toBe(97);
      // 65 vertex-sized dispatches at two workgroups and 32 resets at one.
      expect(componentNodes.reduce((sum, node) => sum + node.maximumWorkgroupCount, 0)).toBe(162);
      expect(componentNodes.reduce((sum, node) => sum + node.maximumInvocationCount, 0)).toBe(
        41472
      );
      const expectedSuffixes = [
        'components-initialize',
        'arm-components',
        ...Array.from({length: 32}, (_, iteration) => [
          `components-iteration-${iteration}-reset`,
          `components-iteration-${iteration}-hook`,
          `components-iteration-${iteration}-jump`,
          `stop-components-${iteration}`
        ]).flat()
      ].sort();
      const isComponentNode =
        /^(?:components-(?:initialize|iteration-.*)|arm-components|stop-components-\d+)$/;
      for (const id of [contributor.id, heat.id]) {
        const componentSchedule = preflight.nodes
          .filter(node => node.id.startsWith(`${id}-`))
          .map(node => ({node, suffix: node.id.slice(id.length + 1)}))
          .filter(({suffix}) => isComponentNode.test(suffix));
        expect(componentSchedule.map(({suffix}) => suffix).sort()).toEqual(expectedSuffixes);
        for (const {node, suffix} of componentSchedule) {
          if (suffix.startsWith('components-iteration-')) {
            expect(node.condition).toMatchObject({
              source: 'gpu',
              mode: 'indirect',
              bufferId: `${id}-component-dispatch`,
              byteOffset: suffix.endsWith('-reset') ? 0 : 12
            });
          } else {
            expect(node.condition).toBeUndefined();
          }
          if (id === heat.id && suffix.startsWith('components-')) {
            // Heat keeps the published primitive's own report: luma.gl 10.0.4 counts the
            // command and its workgroups and leaves the invocation count unset.
            expect(node.commandCount).toBe(1);
            expect(node.maximumInvocationCount).toBe(0);
          }
        }
      }
      expect(preflight.commandCount).toBeLessThanOrEqual(
        contributor.estimatedCommandNodeCount + heat.estimatedCommandNodeCount
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    pipelines.mockRestore();
    preflightDevice.destroy();
  }
});

it('emits representable WGSL in the upstream PCG scalar for a large accepted tolerance', () => {
  const graph = new GPUCommandGraph(device);
  const {props} = createProps(graph, 3, 1);
  // Without the cap, upstream PCG emits a digit-only token for the 2^64 internal threshold.
  const contributor = new GPUMeshHelmholtzHodge({
    ...props,
    maximumIterations: 1,
    toleranceSquared: 12 * 2 ** 64
  });
  const toleranceNodes = contributor
    .getCommandNodes(graph)
    .filter(node => node.id.endsWith('-pcg-tolerance-literal') || node.id.endsWith('-classify'));
  expect(toleranceNodes).toHaveLength(2);
  const sources = [...getParsedKernelSources(toleranceNodes).values()];
  expect(sources).toHaveLength(2);
  for (const source of sources) expectValidQueryShaderLiterals(source);
});

it('declares exact graph operation outputs and rejects aliased logical destinations', () => {
  const props = {
    vertexCount: 3,
    triangleCount: 1,
    positions: 'points',
    triangles: 'faces',
    faceVectors: 'flow',
    output: {
      potential: 'potential',
      gradient: 'gradient',
      residual: 'residual',
      residualSquared: 'norm',
      status: {
        code: 'code',
        complete: 'complete',
        converged: 'converged',
        iterationLimitReached: 'limit'
      }
    }
  };
  const operation = new GPUMeshHelmholtzHodgeOperation(props);
  expect(operation.getOutput('potential')).toEqual({
    value: 'potential',
    format: 'float32',
    length: 3
  });
  expect(operation.getOutput('gradient')).toEqual({
    value: 'gradient',
    format: 'float32x3',
    length: 1
  });
  expect(operation.getOutput('iterationLimitReached')).toEqual({
    value: 'limit',
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPUMeshHelmholtzHodgeOperation({...props, output: {...props.output, residual: 'flow'}})
  ).toThrow(/^mesh-helmholtz-hodge .*residual.*no other port uses/);
});
