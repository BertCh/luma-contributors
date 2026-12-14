// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUPointCloudClothGroundParameterValues,
  GPUPointCloudClothGround,
  GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS,
  type GPUPointCloudClothGroundProps
} from '../../../src/pointcloud-analysis/cloth-ground/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  CLOTH_TEST_SETTINGS,
  DATUM_CLOTH_SETTINGS,
  FLAT_CLOTH,
  FLOAT32_EDGE_CLOTH,
  GAP_CLOTH,
  LOWER_FACE_CLOTH,
  makeDatumCloth,
  OVERFLOWING_OFFSET_CLOTH,
  ROOF_CLOTH,
  simulateClothReference,
  SLOPE_CLOTH,
  STOPPING_CLOTH,
  STOPPING_CLOTH_SETTINGS,
  UNEQUAL_CLOTH_SETTINGS
} from './cloth-ground-reference';

const IDENTIFIER = 'gpu-pointcloud-cloth-ground';

function withClothProps(
  run: (graph: GPUCommandGraph, props: GPUPointCloudClothGroundProps) => void
): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const word = (name: string) => createTransientView(graph, name, 'uint32', 1);
    run(graph, {
      grid: {width: 3, height: 2},
      gridParameters: createTransientView(graph, 'grid-settings', 'float32', 4),
      positions: createTransientView(graph, 'positions', 'float32x3', 6),
      mask: createTransientView(graph, 'mask', 'uint32', 6),
      parameters: createTransientView(graph, 'settings', 'float32', 4),
      maximumIterations: 3,
      output: {
        groundSurface: createTransientView(graph, 'surface', 'float32', 6),
        groundMask: createTransientView(graph, 'ground-mask', 'uint32', 6),
        validity: createTransientView(graph, 'validity', 'uint32', 6),
        status: {
          iterationCount: word('iteration-count'),
          converged: word('converged'),
          iterationLimitReached: word('limit'),
          complete: word('complete'),
          approximation: word('approximation')
        }
      }
    });
  } finally {
    device.destroy();
  }
}

it('checks the independent cloth reference against hand-derived surfaces and labels', () => {
  const flat = simulateClothReference(FLAT_CLOTH);
  expect(flat.groundSurface).toEqual([-3, -3, -3, -3, -3, -3]);
  expect(flat.groundMask).toEqual([1, 1, 0, 1, 0, 0, 0, 0]);
  expect(flat.validity).toEqual([1, 1, 1, 1, 0, 0, 0, 0]);
  expect(flat.status).toEqual({
    approximation: 1,
    complete: 1,
    converged: 1,
    iterationCount: 1,
    iterationLimitReached: 0
  });

  const roof = simulateClothReference(ROOF_CLOTH);
  // Four anchored springs exert one unit of restoring force per unit of displacement.
  expect(roof.groundSurface).toEqual([-2, -2, -2, -2, -1.75, -2, -2, -2, -2]);
  expect(roof.groundMask).toEqual([0, 1, 1, 1, 1, 1, 1, 1, 1]);
  expect(roof.status.iterationCount).toBe(2);

  const slope = simulateClothReference(SLOPE_CLOTH, {...CLOTH_TEST_SETTINGS, threshold: 0.125});
  expect(slope.groundSurface).toEqual([10.25, 10.5, 10.75, 10, 10.25, 10.5]);
  expect(slope.groundMask).toEqual([1, 1, 1, 1, 1, 1]);
  expect(slope.status.iterationCount).toBe(4);

  const gap = simulateClothReference(GAP_CLOTH);
  // After the first quarter-unit fall, the edge roof sees one spring and the hole sees two.
  expect(gap.groundSurface).toEqual([0.4375, 0, 0.375, 0, 0]);
  expect(gap.groundMask).toEqual([0, 1, 1, 1]);
  expect(gap.status).toEqual({
    approximation: 1,
    complete: 0,
    converged: 0,
    iterationCount: 2,
    iterationLimitReached: 1
  });
});

it('checks zero budget separately from a cloud with no admitted rows', () => {
  const zero = simulateClothReference(
    {...SLOPE_CLOTH, maximumIterations: 0},
    {...CLOTH_TEST_SETTINGS, threshold: 0.125}
  );
  expect(zero.groundSurface).toEqual([10, 10, 10, 10, 10, 10]);
  expect(zero.groundMask).toEqual([0, 1, 0, 0, 0, 0]);
  expect(zero.status).toEqual({
    approximation: 1,
    complete: 0,
    converged: 0,
    iterationCount: 0,
    iterationLimitReached: 1
  });

  const empty = simulateClothReference({...FLAT_CLOTH, mask: FLAT_CLOTH.points.map(() => 0)});
  expect(empty.groundSurface).toEqual([0, 0, 0, 0, 0, 0]);
  expect(empty.validity).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
  expect(empty.status).toEqual({
    approximation: 0,
    complete: 1,
    converged: 1,
    iterationCount: 0,
    iterationLimitReached: 0
  });
});

it('derives distinct spring, tolerance, and translated-datum results', () => {
  const unequal = simulateClothReference(GAP_CLOTH, UNEQUAL_CLOTH_SETTINGS);
  expect(unequal.groundSurface).toEqual([0.21875, 0, 0.1875, 0, 0]);

  const stopping = simulateClothReference(STOPPING_CLOTH, STOPPING_CLOTH_SETTINGS);
  expect(stopping.groundSurface).toEqual([0, 0.375, 0]);
  expect(stopping.status.iterationCount).toBe(2);
  expect(stopping.status.converged).toBe(1);
  expect(stopping.groundMask).toEqual([1, 1, 1]);

  const local = simulateClothReference(makeDatumCloth(0), DATUM_CLOTH_SETTINGS);
  const translated = simulateClothReference(makeDatumCloth(1000), DATUM_CLOTH_SETTINGS);
  expect(translated.groundSurface).toEqual([1000, 1000 + 2 ** -14]);
  expect(translated.groundMask).toEqual(local.groundMask);
  expect(translated.groundMask).toEqual([1, 1]);
  expect(translated.status.iterationCount).toBe(5);
  expect(translated.status).toEqual(local.status);
  expect(translated.status.complete).toBe(1);

  const provisional = simulateClothReference(makeDatumCloth(1000, 1), {
    ...DATUM_CLOTH_SETTINGS,
    gravityStep: 3 * 2 ** -16
  });
  expect(provisional.groundSurface).toEqual(translated.groundSurface);
  expect(provisional.groundMask).toEqual([1, 0]);
  expect(provisional.status.iterationLimitReached).toBe(1);
});

it('uses uploaded float32 positions and rejects unrepresentable horizontal offsets', () => {
  const roundedEdge = simulateClothReference(FLOAT32_EDGE_CLOTH);
  expect(roundedEdge.validity).toEqual([1, 0]);
  expect(roundedEdge.groundMask).toEqual([1, 0]);

  const overflow = simulateClothReference(OVERFLOWING_OFFSET_CLOTH);
  expect(overflow.validity).toEqual([0, 1]);
  expect(overflow.groundSurface).toEqual([5, 5, 5]);
});

it.each([
  'north',
  'south'
] as const)('excludes points below either lower face for %s rows', rowDirection => {
  // Both negative offsets are normal float32 before division and round to zero afterward.
  expect(Object.is(Math.fround(-(2 ** -160)), -0)).toBe(true);
  const result = simulateClothReference({
    ...LOWER_FACE_CLOTH,
    grid: {...LOWER_FACE_CLOTH.grid, rowDirection}
  });
  expect(result.validity).toEqual([0, 0, 1, 1]);
  expect(result.groundMask).toEqual([0, 0, 1, 1]);
  expect(result.groundSurface).toEqual(rowDirection === 'north' ? [6, 6.25] : [6.25, 6]);
});

type MalformedProps = (
  graph: GPUCommandGraph,
  props: GPUPointCloudClothGroundProps
) => Partial<GPUPointCloudClothGroundProps>;

const refusals: [string, string, MalformedProps][] = [
  ['missing grid', 'grid must be provided', () => ({grid: undefined})],
  ['missing output', 'output must be provided', () => ({output: undefined})],
  [
    'missing status',
    'output.status must provide five scalar views',
    (_graph, props) => ({
      output: {
        ...props.output,
        status: undefined as unknown as GPUPointCloudClothGroundProps['output']['status']
      }
    })
  ],
  [
    'empty width',
    'grid.width must be an integer in [1,',
    (_graph, props) => ({
      grid: {...props.grid, width: 0}
    })
  ],
  [
    'fractional height',
    'grid.height must be an integer in [1,',
    (_graph, props) => ({
      grid: {...props.grid, height: 2.5}
    })
  ],
  [
    'cell count overflow',
    'grid cell count',
    (_graph, props) => ({
      grid: {...props.grid, width: 65536, height: 65536}
    })
  ],
  [
    'short grid parameters',
    'gridParameters must have 4 rows',
    graph => ({
      gridParameters: createTransientView(graph, 'short-grid-settings', 'float32', 3)
    })
  ],
  [
    'wrong grid parameter format',
    'gridParameters must be packed, uint32-aligned float32',
    (_graph, props) => ({
      gridParameters: props.output.groundMask as unknown as GraphDataView<'float32'>
    })
  ],
  [
    'unknown row direction',
    "grid.rowDirection must be 'north' or 'south'",
    (_graph, props) => ({
      grid: {...props.grid, rowDirection: 'east' as 'north'}
    })
  ],
  [
    'unsupported coordinates',
    'does not support longitude-latitude',
    () => ({
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
    })
  ],
  [
    'negative budget',
    'maximumIterations must be an integer in [0, 256]',
    () => ({
      maximumIterations: -1
    })
  ],
  [
    'budget above cap',
    'maximumIterations must be an integer in [0, 256]',
    () => ({
      maximumIterations: GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS + 1
    })
  ],
  [
    'wrong point format',
    'positions must be packed, uint32-aligned float32x3',
    (_graph, props) => ({
      positions: props.output.groundSurface as unknown as GraphDataView<'float32x3'>
    })
  ],
  [
    'point count overflow',
    'positions row count must be an integer in [0,',
    (_graph, props) => ({
      positions: {...props.positions, length: 2 ** 31}
    })
  ],
  [
    'short mask',
    'mask must have 6 rows',
    graph => ({
      mask: createTransientView(graph, 'short-mask', 'uint32', 5)
    })
  ],
  [
    'short settings',
    'parameters must have 4 rows',
    graph => ({
      parameters: createTransientView(graph, 'short-settings', 'float32', 3)
    })
  ],
  [
    'wrong status count',
    'output.status.converged must have 1 rows',
    (graph, props) => ({
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          converged: createTransientView(graph, 'long-flag', 'uint32', 2)
        }
      }
    })
  ],
  [
    'overlapping point results',
    'byte ranges must not overlap',
    (_graph, props) => ({
      output: {...props.output, validity: props.output.groundMask}
    })
  ],
  [
    'wrong surface count',
    'output.groundSurface must have 6 rows',
    (_graph, props) => ({
      output: {...props.output, groundSurface: props.parameters}
    })
  ],
  [
    'short label output',
    'output.groundMask must have 6 rows',
    (_graph, props) => ({
      output: {...props.output, groundMask: props.output.status.complete}
    })
  ],
  [
    'short validity output',
    'output.validity must have 6 rows',
    (_graph, props) => ({
      output: {...props.output, validity: props.output.status.complete}
    })
  ]
];

it.each(refusals)('refuses %s with an ID-prefixed limit', (_caseName, expectedMessage, update) => {
  withClothProps((graph, props) => {
    const malformed = {...props, ...update(graph, props)};
    const construct = () => new GPUPointCloudClothGround(malformed);
    expect(construct).toThrow(new RegExp(`^${IDENTIFIER} `));
    expect(construct).toThrow(expectedMessage);
  });
});

it('refuses unsupported writable status destinations', () => {
  withClothProps((_graph, props) => {
    const status = {...props.output.status, requiredCount: props.output.status.iterationCount};
    expect(
      () => new GPUPointCloudClothGround({...props, output: {...props.output, status}})
    ).toThrow(/^gpu-pointcloud-cloth-ground .*output\.status\.requiredCount/);
  });
});

it('accepts end-of-buffer empty rows and still checks their graph membership', () => {
  withClothProps((graph, props) => {
    const backing = createTransientView(graph, 'empty-positions-backing', 'float32x3', 1);
    const endOfBacking = {format: 'float32x3', length: 0, byteOffset: 12} as const;
    const positions = graph.createDataView(backing.buffer, endOfBacking);
    const pointBacking = createTransientView(graph, 'empty-point-backing', 'uint32', 1);
    const empty = graph.createDataView(pointBacking.buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: 4
    });
    const emptyProps = {
      ...props,
      positions,
      mask: empty,
      output: {...props.output, groundMask: empty, validity: empty}
    };
    const contributor = new GPUPointCloudClothGround(emptyProps);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.some(node => /-(scatter|classify)$/.test(node.id))).toBe(false);
    expect(nodes.some(node => /-publish-status$/.test(node.id))).toBe(true);

    const foreignGraph = new GPUCommandGraph(graph.device);
    const foreignBacking = createTransientView(foreignGraph, 'foreign-positions', 'float32x3', 1);
    const foreignPositions = foreignGraph.createDataView(foreignBacking.buffer, endOfBacking);
    expect(() =>
      new GPUPointCloudClothGround({...emptyProps, positions: foreignPositions}).getCommandNodes(
        graph
      )
    ).toThrow(/^gpu-pointcloud-cloth-ground views must belong to the target graph/);
  });
});

it('packs exactly four float32 words and enforces representable settings bounds', () => {
  expect(Array.from(getGPUPointCloudClothGroundParameterValues(CLOTH_TEST_SETTINGS))).toEqual([
    0.25, 0.25, 0, 0.5
  ]);
  expect(getGPUPointCloudClothGroundParameterValues({gravityStep: 2 ** -20})[2]).toBe(2 ** -21);
  expect(() => getGPUPointCloudClothGroundParameterValues({gravityStep: 0})).toThrow(
    /^gpu-pointcloud-cloth-ground gravityStep must be a finite number in/
  );
  expect(() => getGPUPointCloudClothGroundParameterValues({stiffness: 0.5})).toThrow(
    /^gpu-pointcloud-cloth-ground stiffness must be a finite number in \[0, 0\.25\]/
  );
  expect(() => getGPUPointCloudClothGroundParameterValues({convergenceTolerance: 0.25})).toThrow(
    /^gpu-pointcloud-cloth-ground convergenceTolerance must be a finite number in \[0, 0\.125\]/
  );
  expect(() => getGPUPointCloudClothGroundParameterValues({threshold: NaN})).toThrow(
    /^gpu-pointcloud-cloth-ground threshold must be a finite number in/
  );
});

it('snapshots topology and gates sweeps, reduction levels and decisions', () => {
  withClothProps((graph, props) => {
    recordWGSLKernelNodes(graph);
    const initialGridParameters = props.gridParameters;
    const initialConverged = props.output.status.converged;
    const contributor = new GPUPointCloudClothGround(props);
    props.gridParameters = props.parameters;
    props.grid.width = 5;
    props.maximumIterations = 1;
    props.output.status.converged = props.output.status.complete;

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sweepNodes = nodes.filter(node => /-relax$/.test(node.id));
    const reducingNodes = nodes.filter(node => node.id.includes('-reduce-change'));
    const decisionNodes = nodes.filter(node => /-accept$/.test(node.id));
    expect(sweepNodes).toHaveLength(3);
    expect(reducingNodes).toHaveLength(6);
    expect(decisionNodes).toHaveLength(3);
    expect(
      [...sweepNodes, ...reducingNodes, ...decisionNodes].every(
        node => node.condition?.source === 'gpu'
      )
    ).toBe(true);

    const scatter = getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-scatter`);
    const firstSweep = getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-round-0-relax`);
    const secondSweep = getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-round-1-relax`);
    const status = getWGSLKernelNodeRecord(graph, `${IDENTIFIER}-publish-status`);
    expect(scatter?.source).toContain(
      'position.xy - vec2f(readGridParameters(0u),readGridParameters(1u))'
    );
    expect(scatter?.bindings.find(binding => binding.name === 'gridParameters')?.view).toBe(
      initialGridParameters
    );
    expect(scatter?.source).toContain('atomicMin(&minima');
    expect(firstSweep?.constants['GRID_WIDTH']).toBe(3);
    const sweepCondition = sweepNodes[0].condition;
    const decisions = firstSweep?.bindings.find(binding => binding.name === 'decisionDispatch');
    expect(decisions?.view.buffer).toBeDefined();
    expect(sweepCondition?.source).toBe('gpu');
    if (sweepCondition?.source === 'gpu') {
      expect(decisions?.view.buffer).not.toBe(sweepCondition.buffer);
    }
    for (const [round, node] of decisionNodes.entries()) {
      const condition = node.condition;
      expect(condition?.source).toBe('gpu');
      if (condition?.source === 'gpu') {
        expect(condition.buffer).toBe(decisions?.view.buffer);
        expect(condition.byteOffset).toBe(round * 12);
      }
    }
    const firstDestination = firstSweep?.bindings.find(binding => binding.name === 'nextCloth');
    const secondSource = secondSweep?.bindings.find(binding => binding.name === 'previousCloth');
    expect(firstDestination?.view).toBeDefined();
    expect(secondSource?.view).toBe(firstDestination?.view);
    expect(status?.bindings.find(binding => binding.name === 'converged')?.view).toBe(
      initialConverged
    );
  });
});
