// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphBufferHandle as GraphBufferHandle
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {createContributorTransientView} from '../../src/analysis-core/kernels/contributor-transient-view';
import {recordWGSLKernelNodes} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSpatialCorrelogram} from '../../src/dataframe-analysis/pair-statistics/gpu-spatial-correlogram';
import {GPUVariogram} from '../../src/dataframe-analysis/pair-statistics/gpu-variogram';
import {GPUPolygonPrecisionReduction} from '../../src/gpu-spatial-analysis/geometry-refinement/gpu-precision-reduction';
import {GPUTerrainBranchingFlow} from '../../src/gpu-terrain/terrain-processing/gpu-terrain-branching-flow';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {
  createBranchingScratchCases,
  createCorrelogramScratchCase,
  createPrecisionScratchCase,
  createVariogramScratchCase,
  PRECISION_SCRATCH_CASES,
  type ScratchTestPort
} from './graph-scratch-ownership-fixtures';
import {getRoundedRectangleEdges} from './graph-scratch-ownership-oracle';

function createNodeScratchGraph(id?: string) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device, {id});
  const port: ScratchTestPort = (name, format, length) =>
    createTransientView(graph, name, format, length);
  return {device, graph, port};
}

function getNodeViews(nodes: readonly GPUCommandNode[], nodeId: string) {
  const node = nodes.find(candidate => candidate.id === nodeId);
  if (!node) throw new Error(`Missing graph node ${nodeId}`);
  return (node.resources ?? []).flatMap(resource =>
    'buffer' in resource && 'format' in resource.buffer ? [resource.buffer] : []
  );
}

it.each([false, true])('allows the same public names with early registration %s', registerEarly => {
  const {device, graph, port} = createNodeScratchGraph();
  try {
    const variogram = createVariogramScratchCase(port);
    const earlyCorrelogram = registerEarly ? createCorrelogramScratchCase(port) : undefined;
    const variogramNodes = new GPUVariogram(variogram).getCommandNodes(graph);
    graph.add(variogramNodes);
    const correlogram = earlyCorrelogram ?? createCorrelogramScratchCase(port);
    const correlogramNodes = new GPUSpatialCorrelogram(correlogram).getCommandNodes(graph);
    graph.add(correlogramNodes);
    const variogramViews = getNodeViews(variogramNodes, 'variogram-statistics');
    const correlogramViews = getNodeViews(correlogramNodes, 'spatial-correlogram-statistics');
    expect(variogramViews.map(view => view.buffer.id)).toEqual([
      'variogram-internal-statistics',
      'spatial-correlogram-statistics'
    ]);
    expect(correlogramViews.map(view => view.buffer.id)).toEqual([
      'spatial-correlogram-internal-statistics',
      expect.any(String), // Fourth-moment reduction, between the source and destination.
      'variogram-statistics'
    ]);
    expect(variogramViews[0].length).toBe(10);
    expect(correlogramViews[0].length).toBe(10);
    expect(variogramViews).toContain(variogram.output.statistics);
    expect(correlogramViews).toContain(correlogram.output.statistics);
  } finally {
    device.destroy();
  }
});

it.each([
  {route: 'ordinary', record: false, matchingGraph: true},
  {route: 'unrelated recording', record: true, matchingGraph: false},
  {route: 'archived declaration', record: true, matchingGraph: true}
])('uses the expected scratch IDs for $route', ({record, matchingGraph}) => {
  for (const {graphId, ownerId, nodeId, scratchName, declare} of [
    {
      graphId: 'gpu-dataframe.variogram',
      ownerId: 'variogram',
      nodeId: 'variogram-statistics',
      scratchName: 'statistics',
      declare: (graph: GPUCommandGraph, port: ScratchTestPort) =>
        new GPUVariogram(createVariogramScratchCase(port)).getCommandNodes(graph)
    },
    {
      graphId: 'gpu-dataframe.spatial-correlogram',
      ownerId: 'spatial-correlogram',
      nodeId: 'spatial-correlogram-statistics',
      scratchName: 'statistics',
      declare: (graph: GPUCommandGraph, port: ScratchTestPort) =>
        new GPUSpatialCorrelogram(createCorrelogramScratchCase(port)).getCommandNodes(graph)
    },
    {
      graphId: 'gpu-terrain-terrain-branching-flow',
      ownerId: 'terrain-branching-flow',
      nodeId: 'terrain-branching-flow-reset',
      scratchName: 'status',
      declare: (graph: GPUCommandGraph, port: ScratchTestPort) =>
        new GPUTerrainBranchingFlow({
          ...createBranchingScratchCases(port, false).chain,
          id: 'terrain-branching-flow'
        }).getCommandNodes(graph)
    }
  ]) {
    const {device, graph, port} = createNodeScratchGraph(matchingGraph ? graphId : 'unrelated');
    try {
      if (record) recordWGSLKernelNodes(graph);
      const nodes = declare(graph, port);
      expect(getNodeViews(nodes, nodeId)[0].buffer.id).toBe(
        `${ownerId}${record && matchingGraph ? '' : '-internal'}-${scratchName}`
      );
    } finally {
      device.destroy();
    }
  }
});

it.each([false, true])('keeps gate status private with shared-graph collisions %s', collide => {
  const {device, graph, port} = createNodeScratchGraph();
  try {
    const {chain, cycle} = createBranchingScratchCases(port, collide);
    for (const props of [chain, cycle]) {
      const nodes = new GPUTerrainBranchingFlow(props).getCommandNodes(graph);
      const scratchId = `${props.id}-internal-status`;
      const resetViews = getNodeViews(nodes, `${props.id}-reset`);
      const scratch = resetViews.find(view => view.buffer.id === scratchId);
      expect(scratch?.length).toBe(4);
      expect(getNodeViews(nodes, `${props.id}-solve-0`)).toContain(scratch);
      expect(getNodeViews(nodes, `${props.id}-publish`)).toContain(props.output.status);
      expect(scratch?.buffer).not.toBe(props.output.status.buffer);
      graph.add(nodes);
    }
  } finally {
    device.destroy();
  }
});

it('binds each precision correction to its renamed closure between sizing and snapping', () => {
  const {device, graph, port} = createNodeScratchGraph();
  try {
    const allocate = graph.createTransientBuffer.bind(graph);
    const closures = new Map<string, GraphBufferHandle>();
    vi.spyOn(graph, 'createTransientBuffer').mockImplementation(descriptor => {
      if (!descriptor.id.endsWith('-ring-closure-positions')) return allocate(descriptor);
      const handle = allocate({...descriptor, id: `remapped-${descriptor.id}`});
      closures.set(descriptor.id, handle);
      return handle;
    });
    const closureViews = PRECISION_SCRATCH_CASES.map(fixture => {
      const props = createPrecisionScratchCase(port, fixture);
      const nodes = new GPUPolygonPrecisionReduction(props).getCommandNodes(graph);
      const closureId = `${props.id}-ring-closure-positions`;
      const latticeId = `${props.id}-polygonize-noding-lattice`;
      const snapId = `${props.id}-polygonize-noding-snap-vertices`;
      const correctionId = `${props.id}-correct-snap-input`;
      const handle = closures.get(closureId);
      expect(handle?.id).toBe(`remapped-${closureId}`);
      const closure = getNodeViews(nodes, closureId).find(view => view.buffer === handle);
      expect(closure?.length).toBe(6); // Four input rows plus one closure at each stage.
      expect(getNodeViews(nodes, correctionId)).toContain(closure);
      expect(getNodeViews(nodes, snapId)).toContain(closure);
      expect(getNodeViews(nodes, latticeId)).toContain(props.lattice);
      const latticeIndex = nodes.findIndex(node => node.id === latticeId);
      expect(nodes.slice(latticeIndex, latticeIndex + 3).map(node => node.id)).toEqual([
        latticeId,
        correctionId,
        snapId
      ]);
      graph.add(nodes);
      return closure;
    });
    expect(closureViews[0]?.buffer).not.toBe(closureViews[1]?.buffer);
  } finally {
    device.destroy();
  }
});

it('preserves existing constructor refusals for the affected routes', () => {
  const {device, port} = createNodeScratchGraph();
  try {
    const variogram = createVariogramScratchCase(port);
    const correlogram = createCorrelogramScratchCase(port);
    const {chain} = createBranchingScratchCases(port, true);
    const precision = createPrecisionScratchCase(port, PRECISION_SCRATCH_CASES[0]);
    expect(() => new GPUVariogram({...variogram, lagCount: 0})).toThrow(
      /^variogram lagCount must be an integer in \[1, 4294967295\]/
    );
    expect(() => new GPUSpatialCorrelogram({...correlogram, bandCount: 65})).toThrow(
      /^spatial-correlogram bandCount must be an integer in \[1, 64\]/
    );
    expect(() => new GPUTerrainBranchingFlow({...chain, maximumIterations: 0})).toThrow(
      /^scratch-chain maximumIterations must be an integer in \[1, 1024\]/
    );
    expect(() => new GPUPolygonPrecisionReduction({...precision, gridSize: 0})).toThrow(
      /^scratch-unit-grid gridSize must be finite, positive and representable in float32 in \[/
    );
  } finally {
    device.destroy();
  }
});

it('rejects a nested precision output over the caller positions buffer at construction', () => {
  const {device, graph, port} = createNodeScratchGraph();
  try {
    const props = createPrecisionScratchCase(port, PRECISION_SCRATCH_CASES[0]);
    const sourceStartParameters = port('shared-precision-buffer', 'float32', 32);
    const positions = graph.createDataView(sourceStartParameters.buffer, {
      format: 'float32x2',
      length: 4
    });
    expect(
      () =>
        new GPUPolygonPrecisionReduction({
          ...props,
          polygons: {...props.polygons, positions},
          output: {
            ...props.output,
            nodedSegments: {...props.output.nodedSegments, sourceStartParameters}
          }
        })
    ).toThrow(
      /^scratch-unit-grid outputs must not share buffers with inputs: output\.nodedSegments\.sourceStartParameters conflicts with polygons\.positions$/
    );
  } finally {
    device.destroy();
  }
});

it('refuses an unsupported complete destination on both pair statistics contributors', () => {
  const {device, port} = createNodeScratchGraph();
  try {
    const variogram = createVariogramScratchCase(port);
    const correlogram = createCorrelogramScratchCase(port);
    const status = {
      overflow: port('pair-public-overflow', 'uint32', 1),
      complete: port('pair-public-complete', 'uint32', 1)
    };
    expect(() => new GPUVariogram({...variogram, output: {...variogram.output, status}})).toThrow(
      'variogram output.status.complete has no writer; supported fields: overflow'
    );
    expect(
      () => new GPUSpatialCorrelogram({...correlogram, output: {...correlogram.output, status}})
    ).toThrow(
      'spatial-correlogram output.status.complete has no writer; supported fields: overflow'
    );
  } finally {
    device.destroy();
  }
});

it('binds the original pair statistics and status views after caller mutation', () => {
  const {device, graph, port} = createNodeScratchGraph();
  try {
    const variogram = createVariogramScratchCase(port);
    const correlogram = createCorrelogramScratchCase(port);
    const variogramOverflow = port('variogram-public-overflow', 'uint32', 1);
    const correlogramOverflow = port('correlogram-public-overflow', 'uint32', 1);
    const variogramInput = {
      ...variogram,
      output: {...variogram.output, status: {overflow: variogramOverflow}}
    };
    const correlogramInput = {
      ...correlogram,
      output: {...correlogram.output, status: {overflow: correlogramOverflow}}
    };
    const variogramContributor = new GPUVariogram(variogramInput);
    const correlogramContributor = new GPUSpatialCorrelogram(correlogramInput);
    for (const {input, contributor, statistics, overflow} of [
      {
        input: variogramInput,
        contributor: variogramContributor,
        statistics: variogram.output.statistics,
        overflow: variogramOverflow
      },
      {
        input: correlogramInput,
        contributor: correlogramContributor,
        statistics: correlogram.output.statistics,
        overflow: correlogramOverflow
      }
    ]) {
      const replacement = port(`${input.id}-replacement`, 'float32', 5);
      input.output.statistics = replacement;
      input.output.status.overflow = port(`${input.id}-replacement-overflow`, 'uint32', 1);
      input.gridSize[0] = 1;
      const nodes = contributor.getCommandNodes(graph);
      const statisticsViews = getNodeViews(nodes, `${input.id}-statistics`);
      expect(statisticsViews).toContain(statistics);
      expect(statisticsViews).not.toContain(replacement);
      expect(getNodeViews(nodes, `${input.id}-overflow`)).toContain(overflow);
      expect(contributor.props.gridSize).toEqual([4, 2]);
      graph.add(nodes);
    }
  } finally {
    device.destroy();
  }
});

it('binds the original terrain status and budget after caller mutation', () => {
  const {device, graph, port} = createNodeScratchGraph();
  try {
    const {chain} = createBranchingScratchCases(port, false);
    const input = {
      ...chain,
      grid: {...chain.grid, width: Number(chain.grid.width)},
      maximumIterations: Number(chain.maximumIterations)
    };
    const original = input.output.status;
    const contributor = new GPUTerrainBranchingFlow(input);
    const replacement = port('replacement-chain-status', 'uint32', 3);
    input.output.status = replacement;
    input.maximumIterations = 1;
    input.grid.width = 1;
    const nodes = contributor.getCommandNodes(graph);
    const publishViews = getNodeViews(nodes, `${input.id}-publish`);
    expect(publishViews).toContain(original);
    expect(publishViews).not.toContain(replacement);
    expect(nodes.some(node => node.id === `${input.id}-solve-7`)).toBe(true);
    expect(contributor.props.grid.width).toBe(3);
    graph.add(nodes);
  } finally {
    device.destroy();
  }
});

it.each([
  {occupiedPrivateIds: [], expectedId: 'terrain-branching-flow-internal-status'},
  {
    occupiedPrivateIds: [
      'terrain-branching-flow-internal-status',
      'terrain-branching-flow-internal-status-1'
    ],
    expectedId: 'terrain-branching-flow-internal-status-2'
  }
])('uses $expectedId when the recorded status is occupied', ({occupiedPrivateIds, expectedId}) => {
  const {device, graph, port} = createNodeScratchGraph('gpu-terrain-terrain-branching-flow');
  try {
    recordWGSLKernelNodes(graph);
    const legacy = port('terrain-branching-flow-status', 'uint32', 3);
    const occupied = occupiedPrivateIds.map(id => port(id, 'uint32', 1));
    const {chain} = createBranchingScratchCases(port, false);
    const contributor = new GPUTerrainBranchingFlow({
      ...chain,
      id: 'terrain-branching-flow',
      output: {...chain.output, status: legacy}
    });
    const nodes = contributor.getCommandNodes(graph);
    const [scratch] = getNodeViews(nodes, 'terrain-branching-flow-reset');
    expect(scratch.buffer.id).toBe(expectedId);
    expect([legacy, ...occupied].map(view => view.buffer)).not.toContain(scratch.buffer);
    expect(getNodeViews(nodes, 'terrain-branching-flow-publish')).toContain(legacy);
    graph.add(nodes);
  } finally {
    device.destroy();
  }
});

it.each([
  'masked',
  'state',
  'dispatch',
  'internal-status'
])('uses numbered terrain %s scratch after an ID collision', suffix => {
  const {device, graph, port} = createNodeScratchGraph('gpu-terrain-terrain-branching-flow');
  try {
    if (suffix !== 'internal-status') recordWGSLKernelNodes(graph);
    const id = 'terrain-branching-flow';
    const {chain} = createBranchingScratchCases(port, false);
    const legacyStatus = port(`${id}-status`, 'uint32', 3);
    const validity = port('terrain-public-validity', 'uint32', chain.values.length);
    const scratchId = `${id}-${suffix}`;
    port(scratchId, 'uint32', 1);
    const contributor = new GPUTerrainBranchingFlow({
      ...chain,
      id,
      validity,
      output: {...chain.output, status: legacyStatus}
    });
    contributor.getCommandNodes(graph);
    expect(() => port(`${scratchId}-1`, 'uint32', 1)).toThrow('already in use');
  } finally {
    device.destroy();
  }
});

it.each([
  undefined,
  'owner-status'
])('propagates unrelated ID errors for recorded ID %s', recordedId => {
  const {device, graph} = createNodeScratchGraph();
  try {
    const allocationError = new Error('GPUCommandGraph resource id "unrelated" is already in use');
    const allocate = vi.spyOn(graph, 'createTransientBuffer').mockImplementationOnce(() => {
      throw allocationError;
    });
    expect(() =>
      createContributorTransientView(graph, 'owner-internal-status', 'uint32', 4, {
        recordedId
      })
    ).toThrow(allocationError);
    expect(allocate).toHaveBeenCalledOnce();
  } finally {
    device.destroy();
  }
});

it('rounds half ties upward and distinguishes float32 division at a coarser grid', () => {
  const [unit, coarse] = PRECISION_SCRATCH_CASES;
  expect(getRoundedRectangleEdges(unit.positions, unit.step)).toEqual([
    0, 1, 5, 1, 5, 1, 5, 4, 5, 4, 0, 4, 0, 4, 0, 1
  ]);
  expect(Math.fround(0.5 / coarse.step)).toBe(2.5);
  expect(getRoundedRectangleEdges(coarse.positions, coarse.step).slice(0, 4)).toEqual([
    Math.fround(0.4),
    Math.fround(0.4),
    500000,
    Math.fround(0.4)
  ]);
});
