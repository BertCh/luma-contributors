// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUPoseGraphOptimizationParameterValues,
  GPUPoseGraphOptimization,
  POSE_GRAPH_MAXIMUM_EDGE_COUNT,
  POSE_GRAPH_MAXIMUM_ITERATIONS,
  POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS,
  POSE_GRAPH_MAXIMUM_NODE_COUNT,
  POSE_GRAPH_TERMINATION,
  POSE_GRAPH_WORDS_PER_POSE,
  type GPUPoseGraphOptimizationProps
} from '../../../src/raster-analysis/pose-graph-optimization/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  createSeededPosePairs,
  createSquareLoopFixture,
  createTranslationFixture,
  evaluatePoseGraphObjective,
  getPoseGraphIncidences,
  optimizePoseGraphOnCPU
} from './pose-graph-optimization-oracle';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>
): Extract<GPUPoseGraphOptimizationProps, {destinationToSource: GraphDataView<'float32'>}> {
  return {
    nodeCount: 4,
    edgeCount: 4,
    maximumIterations: 2,
    maximumLinearIterations: 2,
    initialWorldToCamera: context.view('float32', 4 * POSE_GRAPH_WORDS_PER_POSE),
    edgeNodes: context.view('uint32x2', 4),
    destinationToSource: context.view('float32', 4 * POSE_GRAPH_WORDS_PER_POSE),
    information: context.view('float32', 84),
    rowOffsets: context.view('uint32', 5),
    incidences: context.view('uint32', 8),
    parameters: context.view('float32', 5),
    output: {
      worldToCamera: context.view('float32', 4 * POSE_GRAPH_WORDS_PER_POSE),
      objective: context.view('float32', 1),
      status: {
        code: context.view('uint32', 1),
        validity: context.view('uint32', 1),
        iterationCount: context.view('uint32', 1),
        converged: context.view('uint32', 1),
        iterationLimitReached: context.view('uint32', 1)
      }
    }
  };
}

it.each([
  ['nodeCount', 1, 2, POSE_GRAPH_MAXIMUM_NODE_COUNT],
  ['nodeCount', POSE_GRAPH_MAXIMUM_NODE_COUNT + 1, 2, POSE_GRAPH_MAXIMUM_NODE_COUNT],
  ['edgeCount', 0, 1, POSE_GRAPH_MAXIMUM_EDGE_COUNT],
  ['edgeCount', POSE_GRAPH_MAXIMUM_EDGE_COUNT + 1, 1, POSE_GRAPH_MAXIMUM_EDGE_COUNT],
  ['maximumIterations', -1, 0, POSE_GRAPH_MAXIMUM_ITERATIONS],
  ['maximumIterations', POSE_GRAPH_MAXIMUM_ITERATIONS + 1, 0, POSE_GRAPH_MAXIMUM_ITERATIONS],
  ['maximumLinearIterations', 0, 1, POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS],
  [
    'maximumLinearIterations',
    POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS + 1,
    1,
    POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS
  ]
] as const)('refuses %s = %i outside [%i, %i]', (field, value, minimum, maximum) => {
  const props = createProps(createKernelAuditContext('pose-graph'));
  expect(() => new GPUPoseGraphOptimization({...props, [field]: value})).toThrow(
    new RegExp(`^pose-graph-optimization ${field}.*${minimum}.*${maximum}`)
  );
});

it('names malformed layouts, missing and unsupported status views, and aliases', () => {
  const context = createKernelAuditContext('pose-graph');
  const props = createProps(context);
  const status = props.output.status;
  const badStatus = {code: status.code} as typeof status;
  const badFormat = context.view('float32x2', 4) as unknown as GraphDataView<'uint32x2'>;
  const refusals: [GPUPoseGraphOptimizationProps, RegExp][] = [
    [{...props, edgeNodes: badFormat}, /^pose-graph-optimization edgeNodes.*uint32x2/],
    [
      {...props, incidences: context.view('uint32', 7)},
      /^pose-graph-optimization incidences must have 8 rows/
    ],
    [
      {...props, parameters: context.view('float32', 4)},
      /^pose-graph-optimization parameters must have 5 rows/
    ],
    [
      {...props, information: context.view('float32', 83)},
      /^pose-graph-optimization information must have 84 rows/
    ],
    [
      {...props, initialWorldToCamera: context.view('float32', 28)},
      /^pose-graph-optimization initialWorldToCamera must have 48 rows/
    ],
    [
      {...props, destinationToSource: context.view('float32', 28)},
      /^pose-graph-optimization destinationToSource must have 48 rows/
    ],
    [
      {...props, rowOffsets: context.view('uint32', 4)},
      /^pose-graph-optimization rowOffsets must have 5 rows/
    ],
    [
      {...props, output: {...props.output, status: badStatus}},
      /^pose-graph-optimization output.status.validity/
    ],
    [
      {
        ...props,
        output: {...props.output, status: {...status, converged: context.view('uint32', 2)}}
      },
      /^pose-graph-optimization output.status.converged must have 1 rows/
    ],
    [
      {...props, output: {...props.output, status: {...status, converged: status.code}}},
      /^pose-graph-optimization output.status.converged must use storage distinct from output.status.code/
    ],
    [
      {...props, output: {...props.output, worldToCamera: props.initialWorldToCamera}},
      /^pose-graph-optimization .*output.worldToCamera.*initialWorldToCamera/
    ],
    [
      {...props, output: {...props.output, worldToCamera: context.view('float32', 28)}},
      /^pose-graph-optimization output.worldToCamera must have 48 rows/
    ],
    [
      {...props, output: {...props.output, objective: context.view('float32', 2)}},
      /^pose-graph-optimization output.objective must have 1 rows/
    ],
    [
      {...props, spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'}},
      /^pose-graph-optimization spatialContext units native are not supported/
    ],
    [
      {...props, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /^pose-graph-optimization .*longitude-latitude/
    ]
  ];
  const extended = {...status, complete: context.view('uint32', 1)};
  refusals.push([
    {...props, output: {...props.output, status: extended}},
    /^pose-graph-optimization output.status.complete/
  ]);
  for (const [input, message] of refusals) {
    expect(() => new GPUPoseGraphOptimization(input)).toThrow(message);
  }
});

it('declares shared matrix conversion and inverts raw odometry edges only in the selected direction', () => {
  expect(POSE_GRAPH_WORDS_PER_POSE).toBe(12);
  expect(POSE_GRAPH_TERMINATION).toEqual({
    ok: 0,
    notConverged: 1,
    diverged: 2,
    singular: 3,
    invalidInput: 4
  });
  for (const direction of ['destinationToSource', 'sourceToDestination'] as const) {
    const context = createKernelAuditContext(`pose-graph-${direction}`);
    const {destinationToSource, ...props} = createProps(context);
    const measurements =
      direction === 'sourceToDestination'
        ? {sourceToDestination: destinationToSource}
        : {destinationToSource};
    const contributor = new GPUPoseGraphOptimization({...props, ...measurements});
    expect(contributor.props.measurement.port).toBe(direction);
    expect(contributor.props.spatialContext?.units).toBe('meters');
    const nodes = contributor.getCommandNodes(context.graph);
    const modes = nodes
      .filter(node => node.workload?.operation === 'GPUPoseRecordConvert')
      .map(node => node.workload?.variant);
    expect(modes).toEqual([
      'invert',
      'matrixToQuaternion',
      ...(direction === 'sourceToDestination' ? ['invert'] : []),
      'matrixToQuaternion',
      'quaternionToMatrix',
      'invert'
    ]);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  }
});

it('refuses missing or ambiguous edge directions before declaring graph work', () => {
  const context = createKernelAuditContext('pose-graph-edge-direction');
  const {destinationToSource, ...props} = createProps(context);
  const expected =
    /^pose-graph-optimization exactly one of destinationToSource and sourceToDestination/;
  for (const input of [
    props,
    {...props, destinationToSource, sourceToDestination: destinationToSource}
  ]) {
    expect(() => new GPUPoseGraphOptimization(input as GPUPoseGraphOptimizationProps)).toThrow(
      expected
    );
  }
  expect(
    () =>
      new GPUPoseGraphOptimization({
        ...props,
        sourceToDestination: context.view('float32', 28)
      })
  ).toThrow(/^pose-graph-optimization sourceToDestination must have 48 rows/);
});

it('refuses distinct wrappers over one native output buffer and names both status ports', ({
  onTestFinished
}) => {
  const context = createKernelAuditContext('pose-graph-physical-alias');
  const props = createProps(context);
  const first = context.device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  const second = context.device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  onTestFinished(() => {
    first.destroy();
    second.destroy();
  });
  const status = {
    ...props.output.status,
    code: importGraphBuffer(context.graph, 'wrapped-code', first, 'uint32'),
    validity: importGraphBuffer(context.graph, 'wrapped-validity', second, 'uint32')
  };
  const construct = () =>
    new GPUPoseGraphOptimization({
      ...props,
      output: {...props.output, status}
    });
  expect(first).not.toBe(second);
  expect(construct).not.toThrow();
  const nativeHandle = {};
  Object.defineProperty(first, 'handle', {value: nativeHandle});
  Object.defineProperty(second, 'handle', {value: nativeHandle});
  expect(construct).toThrow(
    'pose-graph-optimization output.status.validity must use storage distinct from output.status.code'
  );
});

it('refuses storage-less ports before changing the graph and allows a corrected retry', () => {
  const context = createKernelAuditContext('pose-graph-storage-usage');
  const props = createProps(context);
  const codeHandle = context.graph.createTransientBuffer({
    id: 'copy-only-code',
    byteLength: 4,
    usage: Buffer.COPY_DST
  });
  const code = context.graph.createDataView(codeHandle, {format: 'uint32', length: 1});
  const parametersHandle = context.graph.createTransientBuffer({
    id: 'copy-only-parameters',
    byteLength: 20,
    usage: Buffer.COPY_DST
  });
  const parameters = context.graph.createDataView(parametersHandle, {format: 'float32', length: 5});
  const before = getAuditResourceCounts(context);
  expect(() =>
    context.graph.add(
      new GPUPoseGraphOptimization({
        ...props,
        output: {...props.output, status: {...props.output.status, code}}
      })
    )
  ).toThrow('pose-graph-optimization output.status.code buffer usage must include Buffer.STORAGE');
  expect(getAuditResourceCounts(context)).toEqual(before);
  expect(() => context.graph.add(new GPUPoseGraphOptimization({...props, parameters}))).toThrow(
    'pose-graph-optimization parameters buffer usage must include Buffer.STORAGE'
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
  expect(() => context.graph.add(new GPUPoseGraphOptimization(props))).not.toThrow();
  expect(getAuditResourceCounts(context).nodes).toBeGreaterThan(before.nodes);
});

it('packs canonical loss codes and validates the float32 parameter range', () => {
  expect(
    getGPUPoseGraphOptimizationParameterValues({loss: 'huber', lossScale: 2, damping: 0})
  ).toEqual(Float32Array.of(1, 2, 0, 1e-5, 1e-5));
  expect(getGPUPoseGraphOptimizationParameterValues({loss: 'cauchy'})[0]).toBe(2);
  expect(() => getGPUPoseGraphOptimizationParameterValues({loss: 'tukey' as 'huber'})).toThrow(
    /^pose-graph-optimization loss must be quadratic, huber or cauchy/
  );
  for (const [name, value] of [
    ['lossScale', 0],
    ['damping', 1e-12],
    ['damping', 1e7],
    ['gradientTolerance', NaN],
    ['linearTolerance', 1.1]
  ] as const) {
    expect(() => getGPUPoseGraphOptimizationParameterValues({[name]: value})).toThrow(
      new RegExp(`^pose-graph-optimization ${name} must be`)
    );
  }
});

it('captures shapes and ports, gates PCG and keeps normal equations free of atomic writes', () => {
  const context = createKernelAuditContext('pose-graph');
  const props = createProps(context);
  const originalCode = props.output.status.code;
  const contributor = new GPUPoseGraphOptimization(props);
  props.nodeCount = 17;
  props.maximumLinearIterations = 64;
  props.output.status.code = context.view('uint32', 1);
  expect(contributor.props.output.status.code).toBe(originalCode);
  expect(contributor.props.nodeCount).toBe(4);
  expect(contributor.props.maximumLinearIterations).toBe(2);
  const nodes = contributor.getCommandNodes(context.graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const rounds = nodes.filter(node =>
    /^pose-graph-optimization-(reach|check-reach|iterate)-\d/.test(node.id)
  );
  expect(rounds.length).toBeGreaterThan(20);
  expect(rounds.every(node => node.type === 'compute' && node.condition?.source === 'gpu')).toBe(
    true
  );
  const advancingGates = rounds.filter(node =>
    /-(check-reach-\d+|linear-\d+-gate|outer-gate)$/.test(node.id)
  );
  expect(advancingGates).toHaveLength(5);
  for (const node of advancingGates) {
    expect(node.type).toBe('compute');
    if (
      node.type !== 'compute' ||
      node.condition?.source !== 'gpu' ||
      node.condition.mode !== 'indirect'
    ) {
      throw new Error(`Expected an indirect condition for ${node.id}`);
    }
    const condition = node.condition;
    const writes = (node.resources ?? []).flatMap(resource => {
      if (!('buffer' in resource) || resource.usage !== 'storage-read-write') {
        return [];
      }
      const {buffer} = resource;
      return ['buffer' in buffer ? buffer.buffer : buffer];
    });
    expect(
      writes.some(buffer => buffer.id.includes('-internal-') && buffer !== condition.buffer)
    ).toBe(true);
    expect(writes).not.toContain(condition.buffer);
  }

  const kernels = getParsedKernelSources(nodes).configurations;
  const productionSources = new Set(
    kernels
      .filter(kernel => kernel.operation === 'GPUPoseGraphOptimization')
      .map(kernel => kernel.source)
  );
  for (const source of productionSources) {
    expect(findReservedIdentifiers(stripWGSLComments(source))).toEqual([]);
  }
  const assembly = kernels.find(kernel =>
    kernel.source.includes('factorDenseCholesky_6(&factor, 6u, true')
  );
  expect(assembly?.source).toContain('side * 36u');
  expect(assembly?.source).toContain(
    'addCompensatedValue(addCompensatedValue(rightSum[word], high), low)'
  );
  expect(assembly?.source).toContain('factorDenseCholesky_6(&factor, 6u, true, 0.0)');
  expect(assembly?.source).not.toMatch(/atomic/);
  expect(
    kernels.some(kernel => kernel.source.includes('negativeInverseAdjoint(predicted, direction)'))
  ).toBe(true);
  expect(
    kernels.some(kernel => kernel.source.includes('column * 6u + row, (incidence & 1u)'))
  ).toBe(true);

  const other = createKernelAuditContext('pose-graph-other');
  expect(() => contributor.getCommandNodes(other.graph)).toThrow(
    /^pose-graph-optimization views must belong to the target graph/
  );
});

it('recovers hand-derived translation optima with parallel edges and no gauge drift', () => {
  const fixture = createTranslationFixture([0, 0, 8], 0);
  const quadratic = getGPUPoseGraphOptimizationParameterValues({damping: 0});
  const huber = getGPUPoseGraphOptimizationParameterValues({
    loss: 'huber',
    gradientTolerance: 1e-8
  });
  const cauchy = getGPUPoseGraphOptimizationParameterValues({
    loss: 'cauchy',
    gradientTolerance: 1e-8
  });
  const plain = optimizePoseGraphOnCPU(fixture, quadratic, 3);
  const robust = optimizePoseGraphOnCPU(fixture, huber, 24);
  const redescending = optimizePoseGraphOnCPU(fixture, cauchy, 24);
  expect(plain.poses[11]).toBeCloseTo(8 / 3, 9);
  expect(plain.objective).toBeCloseTo(64 / 3, 9);
  expect(robust.poses[11]).toBeCloseTo(0.5, 7);
  expect(robust.objective).toBeCloseTo(7.25, 9);
  expect(redescending.poses[11]).toBeGreaterThan(0.06);
  expect(redescending.poses[11]).toBeLessThan(0.065);
  expect(Object.is(robust.poses[0], -0)).toBe(true);
});

it('leaves a positive closure error on a fully coupled noisy square and decreases the loss', () => {
  const fixture = createSquareLoopFixture();
  const topology = getPoseGraphIncidences(4, fixture.edgeNodes);
  expect([...topology.rowOffsets]).toEqual([0, 2, 4, 6, 8]);
  expect([...topology.incidences]).toEqual([0, 7, 1, 3, 2, 4, 5, 6]);
  const parameters = getGPUPoseGraphOptimizationParameterValues({loss: 'cauchy', lossScale: 0.35});
  const before = evaluatePoseGraphObjective(fixture, fixture.initialPoses, parameters);
  const first = optimizePoseGraphOnCPU(fixture, parameters, 1);
  const refined = optimizePoseGraphOnCPU(fixture, parameters, 14);
  expect(first.objective).toBeLessThan(before);
  expect(refined.objective).toBeGreaterThan(0);
  expect(refined.objective).toBeLessThan(first.objective);
  expect([...refined.poses.slice(0, 7)]).toEqual([...fixture.initialPoses.slice(0, 7)]);
});

it('requires metre scaling when a planar frame declares a unit without top-level units', () => {
  const props = createProps(createKernelAuditContext('pose-graph-metres'));
  const make = (metersPerUnit: number) =>
    new GPUPoseGraphOptimization({
      ...props,
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        frame: {id: 'feet', kind: 'crs', unit: {name: 'foot', metersPerUnit}}
      }
    });
  expect(() => make(0.3048)).toThrow(
    /^pose-graph-optimization spatialContext\.frame\.unit\.metersPerUnit must be 1/
  );
  expect(make(1).props.spatialContext?.frame?.unit?.metersPerUnit).toBe(1);
});

it('uses the positive axis at the half-turn for either equivalent quaternion encoding', () => {
  for (const axis of [1, -1]) {
    const fixture = createTranslationFixture([0], 1);
    fixture.initialPoses.set([axis, 0, 0, 0], 7);
    fixture.information[6] = 0.5;
    const objective = evaluatePoseGraphObjective(
      fixture,
      fixture.initialPoses,
      getGPUPoseGraphOptimizationParameterValues()
    );
    // With residual [pi, 0, 0, 1, 0, 0], the symmetric cross term contributes pi.
    expect(objective).toBeCloseTo((Math.PI ** 2 + Math.PI + 1) / 2, 12);
  }
});

it('matches 24 closed-form noncommuting pose pairs, robust objectives and packed parameters', () => {
  for (const {fixture, target, objective, loss, lossScale, lossCode} of createSeededPosePairs()) {
    const parameters = getGPUPoseGraphOptimizationParameterValues({
      loss,
      lossScale,
      damping: 0,
      gradientTolerance: 2 ** -20,
      linearTolerance: 2 ** -18
    });
    expect([...parameters]).toEqual([lossCode, lossScale, 0, 2 ** -20, 2 ** -18]);
    const actual = evaluatePoseGraphObjective(fixture, fixture.initialPoses, parameters);
    // Bounded pose composition, whitening and loss need fewer than 128 f64 roundoff units.
    expect(Math.abs(actual - objective)).toBeLessThan(
      128 * Number.EPSILON * Math.max(1, objective)
    );
    const solution = optimizePoseGraphOnCPU(fixture, parameters, 1);
    expect([...solution.poses.slice(0, 7)]).toEqual([...fixture.initialPoses.slice(0, 7)]);
    // The central difference uses h=2e-6. Allow 16 eps/h for cancellation and
    // the conditioned 6x6 pivoted solve, plus ten h^2 for the truncation term.
    const tolerance = (16 * Number.EPSILON) / 2e-6 + 10 * 2e-6 ** 2;
    for (const [axis, wanted] of target.entries()) {
      expect(Math.abs(solution.poses[11 + axis] - wanted)).toBeLessThan(tolerance);
    }
    expect(solution.objective).toBeLessThan(64 * tolerance ** 2);
  }
});

it('admits exact node and edge maxima with the required packed layouts', () => {
  const context = createKernelAuditContext('pose-graph-maximum-counts');
  const props = createProps(context);
  const {view} = context;
  const nodeCount = POSE_GRAPH_MAXIMUM_NODE_COUNT;
  const edgeCount = POSE_GRAPH_MAXIMUM_EDGE_COUNT;
  const maximum = {
    ...props,
    nodeCount,
    edgeCount,
    maximumIterations: 0,
    maximumLinearIterations: POSE_GRAPH_MAXIMUM_LINEAR_ITERATIONS,
    initialWorldToCamera: view('float32', nodeCount * POSE_GRAPH_WORDS_PER_POSE),
    edgeNodes: view('uint32x2', edgeCount),
    destinationToSource: view('float32', edgeCount * POSE_GRAPH_WORDS_PER_POSE),
    information: view('float32', edgeCount * 21),
    rowOffsets: view('uint32', nodeCount + 1),
    incidences: view('uint32', edgeCount * 2),
    output: {
      ...props.output,
      worldToCamera: view('float32', nodeCount * POSE_GRAPH_WORDS_PER_POSE)
    }
  };
  expect(new GPUPoseGraphOptimization(maximum).props).toMatchObject({
    nodeCount,
    edgeCount
  });
});

it('requires all pose graph output and status words with the declared sizes', () => {
  const context = createKernelAuditContext('pose-graph-required-outputs');
  const props = createProps(context);
  const {output} = props;
  expect(() => new GPUPoseGraphOptimization({...props, output: undefined as never})).toThrow(
    'pose-graph-optimization output must supply worldToCamera, objective and status views'
  );
  expect(
    () => new GPUPoseGraphOptimization({...props, output: {...output, status: undefined as never}})
  ).toThrow('pose-graph-optimization output.status');
  for (const field of Object.keys(output.status)) {
    const status = {...output.status, [field]: context.view('uint32', 2)};
    expect(() => new GPUPoseGraphOptimization({...props, output: {...output, status}})).toThrow(
      `pose-graph-optimization output.status.${field} must have 1 rows`
    );
  }
});
