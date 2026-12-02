// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUFeatureDisplacement,
  GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH,
  MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS,
  getGPUFeatureDisplacementParameterValues,
  type GPUFeatureDisplacementProps
} from '../../../src/gpu-spatial-analysis/feature-displacement';
import {
  findUndeclaredCalls,
  findUnusedBindings,
  WGSL_RESERVED_WORDS
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {countConflicts, solveDenseDisplacement} from './displacement-oracle';

function makeProps(rowCount = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextView = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${nextView++}`, format, length);
  const status = {
    candidateOverflow: view('uint32', 1),
    unresolvedCount: view('uint32', 1),
    invalidCount: view('uint32', 1),
    iterationCount: view('uint32', 1),
    converged: view('uint32', 1),
    iterationLimitReached: view('uint32', 1),
    approximation: view('uint32', 1)
  };
  const props: GPUFeatureDisplacementProps = {
    positions: view('float32x2', rowCount),
    parameters: view('float32', GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH),
    output: {
      positions: view('float32x2', rowCount),
      displacementMagnitude: view('float32', rowCount),
      validity: view('uint32', rowCount),
      status
    }
  };
  return {graph, props, view};
}

it('refuses unsupported iteration budgets, candidate capacities, grid sizes and row counts', () => {
  const {props} = makeProps();
  expect(() => new GPUFeatureDisplacement({...props, maximumIterations: 257})).toThrow(
    /^feature-displacement maximumIterations must be an integer in \[0, 256\]/
  );
  expect(() => new GPUFeatureDisplacement({...props, candidateCapacity: 0})).toThrow(
    /^feature-displacement candidateCapacity must be an integer in \[1, 256\]/
  );
  expect(() => new GPUFeatureDisplacement({...props, gridSide: 2})).toThrow(
    /^feature-displacement gridSide must be an integer in \[3, 512\]/
  );
  const oversized = makeProps(MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS + 1);
  expect(() => new GPUFeatureDisplacement(oversized.props)).toThrow(
    /^feature-displacement positions rows must be an integer in \[0, 1048576\]/
  );
});

it('requires measurable planar coordinates, packed input and exact output layouts', () => {
  const {props, view} = makeProps();
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'none'}
      })
  ).toThrow(/^feature-displacement spatialContext planar positions need the native metric/);
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/^feature-displacement spatialContext does not support longitude-latitude coordinates/);
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        positions: view('uint32', 3) as unknown as typeof props.positions
      })
  ).toThrow(/^feature-displacement positions must be packed, uint32-aligned float32x2 GPU data/);
  expect(() => new GPUFeatureDisplacement({...props, parameters: view('float32', 4)})).toThrow(
    /^feature-displacement parameters must have 5 rows/
  );
  for (const field of ['positions', 'displacementMagnitude', 'validity'] as const) {
    const replacement = view(props.output[field].format, 2);
    expect(
      () => new GPUFeatureDisplacement({...props, output: {...props.output, [field]: replacement}})
    ).toThrow(new RegExp(`^feature-displacement output\\.${field} must have 3 rows`));
  }
  const {output} = props;
  expect(() => new GPUFeatureDisplacement({...props, output: undefined!})).toThrow(
    /^feature-displacement output must be a port map/
  );
  expect(
    () => new GPUFeatureDisplacement({...props, output: {...output, status: undefined!}})
  ).toThrow(/^feature-displacement output\.status must contain the supported one-row uint32 ports/);
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        parameters: view('uint32', 5) as unknown as typeof props.parameters
      })
  ).toThrow(/^feature-displacement parameters must be packed, uint32-aligned float32 GPU data/);
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        output: {...output, validity: view('float32', 3) as unknown as typeof output.validity}
      })
  ).toThrow(
    /^feature-displacement output\.validity must be packed, uint32-aligned uint32 GPU data/
  );
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        output: {...output, status: {...output.status, unresolvedCount: view('uint32', 2)}}
      })
  ).toThrow(/^feature-displacement output\.status\.unresolvedCount must have 1 rows/);
  const unsupportedStatus = {...output.status, complete: view('uint32', 1)};
  expect(
    () => new GPUFeatureDisplacement({...props, output: {...output, status: unsupportedStatus}})
  ).toThrow(/^feature-displacement output\.status\.complete is unsupported/);
  const statusWithValidity = {...output.status, validity: view('uint32', 1)};
  expect(
    () => new GPUFeatureDisplacement({...props, output: {...output, status: statusWithValidity}})
  ).toThrow(/^feature-displacement output\.status\.validity is unsupported/);
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        output: {...output, status: {...output.status, iterationCount: undefined!}}
      })
  ).toThrow(/^feature-displacement output\.status\.iterationCount must be one packed view/);
});

it('rejects aliasing and wrong-graph views and preflights row scratch before allocation', () => {
  const {graph, props} = makeProps();
  expect(
    () =>
      new GPUFeatureDisplacement({...props, output: {...props.output, positions: props.positions}})
  ).toThrow(
    /^feature-displacement outputs must not share buffers with inputs: output\.positions conflicts with positions/
  );
  const {status} = props.output;
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        output: {...props.output, status: {...status, invalidCount: status.unresolvedCount}}
      })
  ).toThrow(
    /^feature-displacement output\.status\.unresolvedCount and output\.status\.invalidCount must not overlap/
  );
  const sharedStatus = createTransientView(graph, 'packed-status', 'uint32', 65);
  const overflow = graph.createDataView(sharedStatus.buffer, {format: 'uint32', length: 1});
  const converged = graph.createDataView(sharedStatus.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 256
  });
  expect(
    () =>
      new GPUFeatureDisplacement({
        ...props,
        output: {...props.output, status: {...status, candidateOverflow: overflow, converged}}
      })
  ).toThrow(
    /^feature-displacement read-only storage and writable storage bindings must use different physical buffers/
  );
  expect(() => new GPUFeatureDisplacement(props).getCommandNodes(makeProps().graph)).toThrow(
    /^feature-displacement views must belong to the target graph/
  );
  const large = makeProps(MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS);
  const contributor = new GPUFeatureDisplacement({...large.props, candidateCapacity: 256});
  const allocation = vi.spyOn(large.graph, 'createTransientBuffer');
  expect(() => contributor.getCommandNodes(large.graph)).toThrow(
    /^feature-displacement positions rows × \(candidateCapacity \+ 1\) scratch needs .*limit 134217728/
  );
  expect(allocation).not.toHaveBeenCalled();
  const restricted = makeProps();
  Object.assign(restricted.graph.device.limits, {maxStorageBufferBindingSize: 4096});
  const restrictedContributor = new GPUFeatureDisplacement({...restricted.props, gridSide: 64});
  expect(() => restrictedContributor.getCommandNodes(restricted.graph)).toThrow(
    /^feature-displacement gridSide squared plus one cell offsets needs 16388 bytes in one binding \(limit 4096\)/
  );
});

it.each([
  0, 3
])('checks aligned parameter bindings before declaration with %i position rows', rowCount => {
  const {graph, props, view} = makeProps(rowCount);
  const backing = view('float32', 33);
  const parameters = graph.createDataView(backing.buffer, {
    format: 'float32',
    length: GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH,
    byteOffset: 112
  });
  const contributor = new GPUFeatureDisplacement({
    ...props,
    parameters,
    candidateCapacity: 1,
    gridSide: 3
  });
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 128});
  const allocation = vi.spyOn(graph, 'createTransientBuffer');
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^feature-displacement parameters chunk 0 needs 132 bytes in one binding \(limit 128\)/
  );
  expect(allocation).not.toHaveBeenCalled();
});

it('validates the packed parameter values and supplies the documented defaults', () => {
  const scales = {minimumSeparation: 1, maximumDisplacement: 2};
  expect(Array.from(getGPUFeatureDisplacementParameterValues(scales))).toEqual([
    1,
    2,
    1 / 16,
    2 ** -16,
    1 / 16
  ]);
  for (const [field, invalid] of [
    ['minimumSeparation', 0],
    ['maximumDisplacement', -1],
    ['maximumDisplacement', 1e-12],
    ['maximumDisplacement', 2 ** -160],
    ['anchorWeight', 0],
    ['movementTolerance', Infinity],
    ['separationPaddingRatio', 2]
  ] as const) {
    expect(() => getGPUFeatureDisplacementParameterValues({...scales, [field]: invalid})).toThrow(
      new RegExp(`^feature-displacement ${field} must be .*\\[`)
    );
  }
});

it('snapshots the dispatch shape and writable views and declares bounded gated kernels', () => {
  const {graph, props, view} = makeProps();
  props.candidateCapacity = 5;
  props.gridSide = 7;
  props.maximumIterations = 3;
  const contributor = new GPUFeatureDisplacement(props);
  const previousStatus = props.output.status;
  props.output.status = {...previousStatus, iterationCount: view('uint32', 1)};
  props.output.positions = makeProps().props.output.positions;
  props.candidateCapacity = 256;
  props.maximumIterations = 0;

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(3);
  const kernels = getParsedKernelSources(nodes);
  const gathers = kernels.configurations.filter(kernel => kernel.id.includes('-candidates'));
  expect(gathers).toHaveLength(1);
  expect(gathers[0].source).toContain('const CANDIDATE_CAPACITY: u32 = 5u;');
  expect(gathers[0].source).toContain('const GRID_SIDE: u32 = 7u;');
  expect(gathers[0].source).toContain('bucket < 9u');
  for (const {id, source} of kernels.configurations.filter(
    kernel => kernel.operation === 'GPUFeatureDisplacement'
  )) {
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    expect(findUndeclaredCalls(source), id).toEqual([]);
    expect(findUnusedBindings(source), id).toEqual([]);
    for (const match of source.matchAll(/\b(?:var(?:\s*<[^>]+>)?|let|fn|struct|const)\s+(\w+)/g)) {
      expect(WGSL_RESERVED_WORDS.has(match[1]), `${id} uses reserved word ${match[1]}`).toBe(false);
    }
  }
});

it('bounds the indexed graph at its largest declared shape and handles empty input separately', () => {
  const largest = makeProps(MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS);
  const contributor = new GPUFeatureDisplacement({
    ...largest.props,
    gridSide: 512,
    candidateCapacity: 1,
    maximumIterations: 256
  });
  expect(contributor.getCommandNodes(largest.graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
  const empty = makeProps(0);
  const emptyNodes = new GPUFeatureDisplacement(empty.props).getCommandNodes(empty.graph);
  expect(emptyNodes).toHaveLength(2);
  expect(getParsedKernelSources(emptyNodes).size).toBeGreaterThan(0);
});

it('counts an unchanged sweep and disarms subsequent row dispatches', () => {
  const {graph, props} = makeProps();
  const nodes = new GPUFeatureDisplacement({...props, maximumIterations: 3}).getCommandNodes(graph);
  const kernels = getParsedKernelSources(nodes);
  const [controller] = kernels.getConfigurations('feature-displacement-advance-iterations-0');
  const dispatch = new Uint32Array([1, 1, 1]);
  const changed = new Uint32Array([1]);
  const executedIterations = new Uint32Array(1);
  const memory: Record<string, Uint32Array> = {dispatch, changed, executedIterations};
  const bindings: Record<number, Record<number, Uint32Array>> = {0: {}};
  for (const binding of new WgslReflect(controller.source).storage) {
    bindings[binding.group][binding.binding] = memory[binding.name];
  }
  // WgslExec treats the kernel builder's phony assignments as writes to a variable named `_`.
  const source = controller.source.replace(/^\s*_\s*=[^;]*;/gm, '');
  const runController = () =>
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', 1, bindings, {
      constants: controller.constants
    });

  runController();
  expect([dispatch[0], changed[0], executedIterations[0]]).toEqual([1, 0, 1]);
  runController();
  expect([dispatch[0], changed[0], executedIterations[0]]).toEqual([0, 0, 2]);
  runController();
  expect([dispatch[0], changed[0], executedIterations[0]]).toEqual([0, 0, 2]);
});

it('matches hand-computed diagonal, coupled, regularized and coincident least-squares layouts', () => {
  // A two-point gap of one along the unit direction (3/5, 4/5), with anchor weight two.
  const diagonal = solveDenseDisplacement([0, 0, 3, 4], 6, 2, 0);
  for (const [component, expected] of [-0.15, -0.2, 3.15, 4.2].entries()) {
    expect(diagonal[component]).toBeCloseTo(expected, 12);
  }
  // With two adjacent gaps of one and anchor weight one, the center stays fixed and each
  // endpoint moves one half. Independent two-point pushes would move the endpoints only 1/3.
  const chain = solveDenseDisplacement([-1, 0, 0, 0, 1, 0], 2, 1, 0);
  for (const [component, expected] of [-1.5, 0, 0, 0, 1.5, 0].entries()) {
    expect(chain[component]).toBeCloseTo(expected, 12);
  }
  expect(countConflicts(chain, 2)).toBe(2);
  const coincident = solveDenseDisplacement([2, 3, 2, 3], 1, 2, 0);
  expect(coincident[0]).toBeCloseTo(1.75, 12);
  expect(coincident[2]).toBeCloseTo(2.25, 12);
  expect(solveDenseDisplacement([0, 0, 2, 0], 2, 1, 1)).toEqual(new Float64Array([0, 0, 2, 0]));
});
