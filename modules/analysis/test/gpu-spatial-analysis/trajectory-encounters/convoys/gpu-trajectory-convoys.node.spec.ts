// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUTrajectoryEncounters} from '../../../../src/gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-encounters';
import {
  GPUTrajectoryConvoys,
  getGPUTrajectoryConvoyParameterValues,
  type GPUTrajectoryConvoysProps
} from '../../../../src/gpu-spatial-analysis/trajectory-encounters/convoys/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {
  BORDER_OBSERVATIONS,
  computeConvoysOracle,
  DENSITY_CHAIN_OBSERVATIONS,
  DENSITY_CLIQUE_OBSERVATIONS,
  SPLIT_REUNION_OBSERVATIONS
} from './convoy-oracle';

it('requires a dense closed neighborhood and assigns each border to the lowest core component', () => {
  expect(computeConvoysOracle(DENSITY_CHAIN_OBSERVATIONS, 4, 2, 4, 2)).toEqual([]);
  expect(computeConvoysOracle(DENSITY_CLIQUE_OBSERVATIONS, 4, 2, 4, 2)).toEqual([
    {firstBucket: 0, lastBucket: 1, members: [0, 1, 2, 3]}
  ]);
  expect(computeConvoysOracle(BORDER_OBSERVATIONS, 11, 1, 4, 1)).toEqual([
    {firstBucket: 0, lastBucket: 0, members: [0, 5, 6, 7, 8, 9]},
    {firstBucket: 0, lastBucket: 0, members: [1, 2, 3, 4]}
  ]);
});

it('the host oracle continues surviving subgroups across split and reunion and breaks at a gap', () => {
  expect(computeConvoysOracle(SPLIT_REUNION_OBSERVATIONS, 4, 6, 2, 2)).toEqual([
    {firstBucket: 0, lastBucket: 2, members: [0, 1]},
    {firstBucket: 0, lastBucket: 2, members: [2, 3]},
    {firstBucket: 4, lastBucket: 5, members: [0, 1, 2]}
  ]);
  expect(computeConvoysOracle(SPLIT_REUNION_OBSERVATIONS, 4, 6, 3, 2)).toEqual([
    {firstBucket: 4, lastBucket: 5, members: [0, 1, 2]}
  ]);
  expect(computeConvoysOracle(SPLIT_REUNION_OBSERVATIONS, 4, 6, 2, 4)).toEqual([]);
});

it('the host oracle uses transitive co-membership and retains changing bridge tracks only when shared', () => {
  expect(
    computeConvoysOracle(
      [
        [0, 31, 1],
        [0, 1, 0],
        [1, 31, 2],
        [1, 2, 0]
      ],
      32,
      2,
      2,
      2
    )
  ).toEqual([{firstBucket: 0, lastBucket: 1, members: [0, 31]}]);
  expect(computeConvoysOracle([], 2, 4, 2, 1)).toEqual([]);
});

it('packs the two uint32 thresholds in order and names their accepted intervals', () => {
  expect(
    Array.from(
      getGPUTrajectoryConvoyParameterValues({
        minimumGroupSize: 32,
        minimumBucketCount: 64
      })
    )
  ).toEqual([32, 64]);
  expect(() =>
    getGPUTrajectoryConvoyParameterValues({
      minimumGroupSize: 1,
      minimumBucketCount: 1
    })
  ).toThrow('trajectory-convoys minimumGroupSize must be an integer in [2, 32]');
  expect(() =>
    getGPUTrajectoryConvoyParameterValues({
      minimumGroupSize: 2,
      minimumBucketCount: 65
    })
  ).toThrow('trajectory-convoys minimumBucketCount must be an integer in [1, 64]');
});

function createFixture(graph: GPUCommandGraph, edgeCapacity = 4, outputCapacity = 4) {
  let nextView = 0;
  const view = (length: number = 1) =>
    createTransientView(graph, `convoy-test-${nextView++}`, 'uint32', length);
  const props: GPUTrajectoryConvoysProps = {
    id: 'convoy-test',
    trackCount: 4,
    bucketCount: 5,
    parameters: view(2),
    edges: {
      leftRows: view(edgeCapacity),
      rightRows: view(edgeCapacity),
      buckets: view(edgeCapacity),
      status: {
        count: view(),
        overflow: view(),
        candidateOverflow: view(),
        requiredCount: view(),
        complete: view()
      }
    },
    output: {
      ids: view(outputCapacity),
      firstBuckets: view(outputCapacity),
      lastBuckets: view(outputCapacity),
      memberMasks: view(outputCapacity),
      status: {
        count: view(),
        requiredCount: view(),
        overflow: view(),
        candidateOverflow: view(),
        inputIncomplete: view(),
        complete: view(),
        invalidCount: view(),
        iterationCount: view(),
        converged: view(),
        iterationLimitReached: view()
      }
    }
  };
  return {props, view};
}

it('refuses invalid shapes, statuses and aliasing with named contributor errors', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, view} = createFixture(graph);
    const create = (changes: Partial<GPUTrajectoryConvoysProps>) => () =>
      new GPUTrajectoryConvoys({...props, ...changes});
    expect(create({trackCount: 1})).toThrow('convoy-test trackCount must be an integer in [2, 32]');
    expect(create({bucketCount: 65})).toThrow(
      'convoy-test bucketCount must be an integer in [1, 64]'
    );
    expect(create({maximumIterations: 0})).toThrow(
      'convoy-test maximumIterations must be an integer in [1, 497]'
    );
    expect(create({edges: {...props.edges, status: undefined!}})).toThrow(
      'convoy-test edges.status must supply count and overflow views'
    );
    expect(create({output: {...props.output, status: undefined!}})).toThrow(
      'convoy-test output.status must supply the convoy status views'
    );
    expect(
      create({edges: {...props.edges, status: {...props.edges.status, count: undefined!}}})
    ).toThrow('convoy-test edges.status.count must be one packed uint32 view');
    expect(create({edges: {...props.edges, leftRows: view(1_048_577)}})).toThrow(
      'convoy-test edges.leftRows.length must be an integer in [0, 1048576]'
    );
    expect(create({edges: {...props.edges, rightRows: view(3)}})).toThrow(
      'convoy-test edges.rightRows must have 4 rows'
    );
    expect(create({edges: {...props.edges, buckets: view(3)}})).toThrow(
      'convoy-test edges.buckets must have 4 rows'
    );
    expect(
      create({edges: {...props.edges, status: {...props.edges.status, complete: view(2)}}})
    ).toThrow('convoy-test edges.status.complete must have 1 rows');
    expect(create({parameters: view(1)})).toThrow('convoy-test parameters must have 2 rows');
    const wrongFormat = createTransientView(graph, 'float-parameters', 'float32', 2);
    expect(create({parameters: wrongFormat as unknown as typeof props.parameters})).toThrow(
      'convoy-test parameters must be packed, uint32-aligned uint32 GPU data'
    );
    expect(create({output: {...props.output, ids: view(101)}})).toThrow(
      'convoy-test output.ids.length must be an integer in [0, 100]'
    );
    expect(create({output: {...props.output, firstBuckets: view(3)}})).toThrow(
      'convoy-test output.firstBuckets must have 4 rows'
    );
    expect(create({output: {...props.output, lastBuckets: view(3)}})).toThrow(
      'convoy-test output.lastBuckets must have 4 rows'
    );
    expect(create({output: {...props.output, memberMasks: view(3)}})).toThrow(
      'convoy-test output.memberMasks must have 4 rows'
    );
    expect(
      create({output: {...props.output, status: {...props.output.status, count: view(2)}}})
    ).toThrow('convoy-test output.status.count must have 1 rows');
    const unsupportedStatus = {...props.output.status, approximation: view()};
    expect(create({output: {...props.output, status: unsupportedStatus}})).toThrow(
      'convoy-test output.status.approximation has no writer'
    );
    expect(create({output: {...props.output, memberMasks: props.output.ids}})).toThrow(
      /^convoy-test .*output\.ids.*output\.memberMasks.*byte ranges must not overlap/
    );
    expect(create({output: {...props.output, ids: props.edges.leftRows}})).toThrow(
      'convoy-test outputs must not share buffers with inputs: output.ids conflicts with edges.leftRows'
    );
  } finally {
    device.destroy();
  }
});

it('captures shapes and inherited input evidence and stays within its gated node estimate', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, view} = createFixture(graph);
    const certificate = view();
    const edgeStatus = {count: props.edges.status.count, overflow: props.edges.status.overflow};
    Object.setPrototypeOf(edgeStatus, {
      get complete() {
        return certificate;
      }
    });
    props.edges.status = edgeStatus;
    const contributor = new GPUTrajectoryConvoys(props);
    props.bucketCount = 1;
    props.trackCount = 2;
    props.edges.status = {...edgeStatus, complete: view(2)};
    props.output.firstBuckets = view(2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(
      nodes.some(node => node.type === 'compute' && node.id.endsWith('-0-hook') && node.condition)
    ).toBe(true);
    expect(nodes.filter(node => node.id.includes('-intersect-'))).toHaveLength(2);
    const getSource = (suffix: string) =>
      getGPUCommandNodeKernelSources(nodes.filter(node => node.id.endsWith(suffix)))[0]?.source;
    const evidence = getSource('-check-input');
    expect(evidence).toContain('edgeComplete[edgeCompleteOffset] == 1u');
    const ingest = getSource('-observe-edges');
    expect(ingest).toContain('const TRACK_COUNT: u32 = 4u;');
    expect(ingest).toContain('const BUCKET_COUNT: u32 = 5u;');
    expect(ingest).toContain('atomicOr(&adjacencyMasks');
    const find = getSource('-find-convoys');
    expect(find).toContain('firstTrailingBit(members) != trackRow');
    expect(find).toContain('getBucketMask(firstBucket - 1u, trackRow)');
    expect(find).toContain('getBucketMask(lastBucket + 1u, trackRow)');
  } finally {
    device.destroy();
  }
});

it('accepts shared storage across writer dispatches and rejects overlapping words', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, view} = createFixture(graph);
    const shared = view(2).buffer;
    const first = graph.createDataView(shared, {format: 'uint32', byteOffset: 0, length: 1});
    const second = graph.createDataView(shared, {format: 'uint32', byteOffset: 4, length: 1});
    const {status} = props.output;
    const create = (patch: Partial<typeof status>) =>
      new GPUTrajectoryConvoys({
        ...props,
        output: {...props.output, status: {...status, ...patch}}
      });
    const contributor = create({count: first, complete: second});
    expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
    expect(() => create({count: first, complete: first})).toThrow(
      /^convoy-test .*logical byte ranges must not overlap/
    );
    expect(() => create({count: first, overflow: second})).toThrow(
      /^convoy-test .*aligned binding byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it('declares a capacity-zero route without binding edge columns or writing result rows', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props} = createFixture(graph, 0, 0);
    const nodes = new GPUTrajectoryConvoys(props).getCommandNodes(graph);
    expect(nodes.some(node => node.id.endsWith('-observe-edges'))).toBe(false);
    expect(nodes.some(node => node.id.endsWith('-convoy-rows'))).toBe(false);
    expect(nodes.some(node => node.id.endsWith('-cardinality'))).toBe(true);
  } finally {
    device.destroy();
  }
});

it('validates and snapshots caller-owned encounter hit columns and status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {view} = createFixture(graph);
    const hits = {
      leftRows: view(2),
      rightRows: view(2),
      buckets: view(2),
      status: {
        count: view(),
        requiredCount: view(),
        overflow: view(),
        candidateOverflow: view(),
        complete: view()
      }
    };
    const props = {
      id: 'encounter-handoff',
      trackCount: 2,
      bucketCount: 3,
      samples: createTransientView(graph, 'encounter-samples', 'float32x2', 6),
      distance: createTransientView(graph, 'encounter-distance', 'float32', 1),
      cellSize: 1,
      bounds: [0, 0, 4, 4] as const,
      hitCapacity: 2,
      output: {
        pairs: {ids: view(), status: {count: view(), overflow: view()}},
        hits,
        status: {candidateOverflow: view()}
      }
    };
    const create = (outputHits: typeof hits) =>
      new GPUTrajectoryEncounters({...props, output: {...props.output, hits: outputHits}});
    expect(() => create({...hits, buckets: view(1)})).toThrow(
      'encounter-handoff output.hits.buckets must have 2 rows'
    );
    expect(() => create({...hits, status: {...hits.status, complete: view(2)}})).toThrow(
      'encounter-handoff output.hits.status.complete must have 1 rows'
    );
    expect(() =>
      create({...hits, status: {...hits.status, count: props.output.pairs.status.count}})
    ).toThrow(/encounter-handoff .*logical byte ranges must not overlap/);

    const captured = new GPUTrajectoryEncounters(props);
    const {
      buckets,
      status: {complete}
    } = hits;
    hits.buckets = view(1);
    hits.status.complete = view(2);
    expect(captured.props.output.hits?.buckets).toBe(buckets);
    expect(captured.props.output.hits?.status.complete).toBe(complete);
  } finally {
    device.destroy();
  }
});
