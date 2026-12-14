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
  GPULinearNetworkConflation,
  type GPULinearNetworkConflationProps
} from '../../../src/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation';
import {getGPULinearNetworkConflationParameterValues} from '../../../src/gpu-spatial-analysis/network-conflation/network-conflation-parameters';
import type {
  GPULinearNetworkConflationPathOutput,
  GPULinearNetworkConflationTopology
} from '../../../src/gpu-spatial-analysis/network-conflation/network-conflation-topology-parameters';
import {
  createNullWebGPUDevice,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {conflateOnCPU, packNetwork} from './network-conflation-oracle';
import {
  CLOSED_TARGET,
  COVERAGE_SCALE,
  FORK,
  LOOP_WITH_CYCLE,
  LOOP_WITHOUT_CYCLE,
  matchRoadsExhaustively,
  MIXED_ORIENTATIONS,
  OVERLAPPING,
  PARALLEL,
  REVERSED_PIECES,
  REVERSED_PROJECTIONS,
  SPLIT
} from './network-topology-conflation-oracle';
import {
  createTopologyTestProps,
  type TopologyTestFormat
} from './network-topology-conflation-test-utils';

function setup(sourceCount = 4, targetCount = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'conflation-topology-node'});
  const view = <Format extends TopologyTestFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, name, format, length);
  const props = createTopologyTestProps({
    view,
    sourceCount,
    targetCount,
    sourceVertexCount: 2 * sourceCount,
    targetVertexCount: 2 * targetCount
  });
  return {graph, view, props};
}

it('validates every topology shape and status port at construction with named limits', () => {
  const {props, view} = setup();
  const {topology, output} = props;
  const {paths} = output;
  const topologyProps = (override: Partial<GPULinearNetworkConflationTopology>) => ({
    topology: {...topology, ...override}
  });
  const pathProps = (override: Partial<GPULinearNetworkConflationPathOutput>) => ({
    output: {...output, paths: {...paths, ...override}}
  });
  const cases: [Partial<GPULinearNetworkConflationProps>, RegExp][] = [
    [{topology: undefined}, /topology and output.paths must both be supplied/],
    [{output: {...output, paths: undefined}}, /topology and output.paths must both be supplied/],
    [{topology: 1 as unknown as GPULinearNetworkConflationTopology}, /topology must be a port map/],
    [pathProps({status: undefined!}), /output.paths.status must be a port map/],
    [
      {output: {...output, paths: 1 as unknown as GPULinearNetworkConflationPathOutput}},
      /output.paths must be a port map/
    ],
    [topologyProps({maximumPathEdgeCount: 0}), /topology.maximumPathEdgeCount.*\[1, 4\]/],
    [topologyProps({maximumPathEdgeCount: 5}), /topology.maximumPathEdgeCount.*\[1, 4\]/],
    [topologyProps({maximumIterations: -1}), /topology.maximumIterations.*\[0, 4096\]/],
    [topologyProps({maximumIterations: 4097}), /topology.maximumIterations.*\[0, 4096\]/],
    [topologyProps({maximumIterations: 0.5}), /topology.maximumIterations.*integer/],
    [topologyProps({sourceEdges: undefined!}), /topology.sourceEdges.*uint32x3 view with 4 rows/],
    [
      topologyProps({
        sourceEdges: view('wrong-format', 'uint32', 4) as unknown as GraphDataView<'uint32x3'>
      }),
      /topology.sourceEdges.*packed.*uint32x3/
    ],
    [
      topologyProps({targetEdges: view('short-topology', 'uint32x3', 2)}),
      /topology.targetEdges.*3 rows/
    ],
    [pathProps({edgeCount: view('edge-count', 'uint32', 4)}), /output.paths.edgeCount.*3 rows/],
    [
      pathProps({pathState: view('path-state-missing-row', 'uint32', 2)}),
      /output.paths.pathState.*3 rows/
    ],
    [
      pathProps({sourceEdgeRows: view('short-rows', 'uint32', 5)}),
      /output.paths.sourceEdgeRows.*6 rows/
    ],
    [
      pathProps({sourceEdgeDirections: view('short-directions', 'uint32', 5)}),
      /output.paths.sourceEdgeDirections.*6 rows/
    ],
    [
      pathProps({status: {...paths.status, complete: undefined!}}),
      /output.paths.status.complete.*uint32 view with 1 rows/
    ],
    [
      pathProps({status: {...paths.status, converged: view('long-converged', 'uint32', 2)}}),
      /output.paths.status.converged.*1 rows/
    ],
    [
      pathProps({
        status: Object.assign({}, paths.status, {approximation: view('extra-status', 'uint32', 1)})
      }),
      /output.paths.status.approximation.*no writer/
    ],
    [pathProps({edgeCount: output.matchedSourceRows}), /output.paths.edgeCount.*overlap/]
  ];
  for (const [override, message] of cases) {
    const construct = () => new GPULinearNetworkConflation({...props, ...override});
    expect(construct).toThrow('road-correspondence');
    expect(construct).toThrow(message);
  }
  expect(() => new GPULinearNetworkConflation(setup(33, 1).props)).toThrow(
    /road-correspondence source.lineOffsets.length - 1 with topology.*\[0, 32\]/
  );
  expect(() => new GPULinearNetworkConflation(setup(1, 17).props)).toThrow(
    /road-correspondence target.lineOffsets.length - 1 with topology.*\[0, 16\]/
  );
});

it('refuses path outputs aliasing inputs and status buffers read during final publication', () => {
  const {graph, props, view} = setup(3, 3);
  const {output, sourceAttribute} = props;
  expect(
    () =>
      new GPULinearNetworkConflation({
        ...props,
        output: {...output, paths: {...output.paths, edgeCount: sourceAttribute}}
      })
  ).toThrow(/road-correspondence.*output.paths.edgeCount.*sourceAttribute/);
  const storage = view('shared-complete-buffer', 'uint32', 128).buffer;
  const complete = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 0});
  const pathsComplete = graph.createDataView(storage, {
    format: 'uint32',
    length: 1,
    byteOffset: 256
  });
  expect(
    () =>
      new GPULinearNetworkConflation({
        ...props,
        output: {
          ...output,
          status: {...output.status, complete},
          paths: {...output.paths, status: {...output.paths.status, complete: pathsComplete}}
        }
      })
  ).toThrow(/road-correspondence.*output.status.complete.*output.paths.status.complete/);
});

it('captures the budget and nested topology maps and keeps the legacy scoring shader', () => {
  const {graph, props, view} = setup();
  const complete = props.output.paths.status.complete;
  const sourceEdges = props.topology.sourceEdges;
  props.topology.maximumIterations = 0;
  const producer = new GPULinearNetworkConflation(props);
  props.topology.maximumIterations = 4097;
  props.topology.maximumPathEdgeCount = 4;
  props.topology.sourceEdges = view('mutated-source-edges', 'uint32x3', 5);
  props.output.paths.status.complete = view('mutated-complete', 'uint32', 1);

  recordWGSLKernelNodes(graph);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  const pipelines = recordComputePipelines(nodes);
  const solve = pipelines.find(pipeline => pipeline.id.endsWith('-solve-paths'));
  expect(solve?.constants['MAXIMUM_ITERATIONS']).toBe(0);
  expect(solve?.source).toContain('const MAXIMUM_PATH_EDGES: u32 = 2u');
  expect(solve?.source).toContain('iteration < MAXIMUM_ITERATIONS');
  expect(solve?.source).toContain('compatiblePaths');
  expect(
    pipelines.find(pipeline => pipeline.id.endsWith('-publish-path-status'))?.source
  ).toContain('iterationLimitReached[iterationLimitReachedOffset]');
  expect(
    getWGSLKernelNodeRecord(graph, 'road-correspondence-solve-paths')?.bindings.find(
      binding => binding.name === 'sourceEdges'
    )?.view
  ).toBe(sourceEdges);
  expect(
    getWGSLKernelNodeRecord(graph, 'road-correspondence-publish-path-status')?.bindings.find(
      binding => binding.name === 'complete'
    )?.view
  ).toBe(complete);

  const legacy = setup();
  const legacyNodes = new GPULinearNetworkConflation({
    ...legacy.props,
    topology: undefined,
    output: {...legacy.props.output, paths: undefined}
  }).getCommandNodes(legacy.graph);
  const score = (records: ReturnType<typeof recordComputePipelines>) =>
    records.find(pipeline => pipeline.id.endsWith('-score-pairs'))?.source;
  expect(score(pipelines)).toBeDefined();
  expect(score(pipelines)).toBe(score(recordComputePipelines(legacyNodes)));
});

it.each([
  FORK,
  PARALLEL,
  SPLIT,
  OVERLAPPING,
  COVERAGE_SCALE
])('checks the hand-derived corridor lengths and direction signs against the planar oracle', scene => {
  const parameterWords = getGPULinearNetworkConflationParameterValues(scene.parameters);
  for (const [targetRow, line] of scene.target.entries()) {
    for (const [sourceRow, sourceLine] of scene.source.entries()) {
      const expected = scene.corridors[targetRow].find(corridor => corridor.row === sourceRow);
      const result = conflateOnCPU(packNetwork([sourceLine]), packNetwork([line]), parameterWords);
      expect(result.features[0].matchedLength).toBeCloseTo(expected?.coverage ?? 0, 12);
      if (expected) {
        expect(result.pairs.length).toBeGreaterThan(0);
        expect(result.pairs.every(pair => pair.directionAgreement < 0 === expected.reverse)).toBe(
          true
        );
      }
    }
  }
});

it('finds the weaker fork trunk, distinct parallel roads, and ordered split edges by exhaustive matching', () => {
  const rows = (scene: typeof FORK) => matchRoadsExhaustively(scene, 2).map(path => path.rows);
  expect(rows(FORK)).toEqual([[1], [2], [3]]);
  expect(rows(PARALLEL)).toEqual([[0], [1]]);
  expect(rows(SPLIT)).toEqual([[1, 0]]);
  expect(rows(OVERLAPPING)).toEqual([[0]]);
  expect(rows(COVERAGE_SCALE)).toEqual([[1], [2]]);
  const brokenFork = {...FORK, sourceEdges: [...FORK.sourceEdges.slice(0, 3), [7, 4, 3] as const]};
  expect(rows(brokenFork)).toEqual([[1], [2], []]);
  expect(rows(CLOSED_TARGET)).toEqual([[], [1]]);
});

it('separates signed bend evidence and rejects retrograde pieces when ranking paths', () => {
  const ordinary = (scene: typeof FORK) =>
    conflateOnCPU(
      packNetwork(scene.source),
      packNetwork(scene.target),
      getGPULinearNetworkConflationParameterValues(scene.parameters)
    );
  const bend = ordinary(MIXED_ORIENTATIONS);
  expect(bend.features[0]).toMatchObject({sourceRow: 0, matchedLength: 21});
  expect(bend.pairs.some(pair => pair.sourceSegmentRow < 4 && pair.directionAgreement < 0)).toBe(
    true
  );
  expect(matchRoadsExhaustively(MIXED_ORIENTATIONS, 2)[0]).toMatchObject({
    rows: [0],
    directions: [0],
    coverage: 21
  });
  for (const scene of [REVERSED_PIECES, REVERSED_PROJECTIONS]) {
    expect(ordinary(scene).features[0]).toMatchObject({sourceRow: 0, matchedLength: 8});
    expect(matchRoadsExhaustively(scene, 2)[0]).toMatchObject({
      rows: [1],
      directions: [0],
      coverage: 7
    });
  }
});

it('requires distinct source edges to close the target loop', () => {
  const scene = LOOP_WITHOUT_CYCLE;
  const corridor = conflateOnCPU(
    packNetwork(scene.source),
    packNetwork(scene.target),
    getGPULinearNetworkConflationParameterValues(scene.parameters)
  );
  expect(
    corridor.pairs
      .filter(pair => pair.sourceSegmentRow === 0)
      .map(pair => [pair.overlapLength, pair.directionAgreement])
  ).toEqual([
    [10, 1],
    [10, -1]
  ]);
  expect(corridor.pairs.some(pair => pair.sourceSegmentRow === 2)).toBe(true);
  expect(matchRoadsExhaustively(scene, 4)[0]).toMatchObject({rows: [], directions: []});
  expect(matchRoadsExhaustively(LOOP_WITH_CYCLE, 4)[0]).toMatchObject({
    rows: [0, 1, 2, 3],
    directions: [0, 1, 0, 0],
    coverage: 24
  });
});
