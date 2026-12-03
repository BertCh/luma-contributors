// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {recordWGSLKernelNodes} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSpatialCorrelogram} from '../../src/dataframe-analysis/pair-statistics/gpu-spatial-correlogram';
import {GPUVariogram} from '../../src/dataframe-analysis/pair-statistics/gpu-variogram';
import {GPUPolygonPrecisionReduction} from '../../src/gpu-spatial-analysis/geometry-refinement/gpu-precision-reduction';
import {GPUTerrainBranchingFlow} from '../../src/gpu-terrain/terrain-processing/gpu-terrain-branching-flow';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  createBranchingScratchCases,
  createCorrelogramScratchCase,
  createPrecisionScratchCase,
  createVariogramScratchCase,
  PRECISION_SCRATCH_CASES,
  type ScratchTestPort
} from './graph-scratch-ownership-fixtures';
import {
  BRANCHING_SCRATCH_ORACLE,
  getRoundedRectangleEdges,
  PAIR_SCRATCH_ORACLE
} from './graph-scratch-ownership-oracle';

type ReadScratchPort = (view: GraphDataView, representation?: 'words') => Promise<number[]>;

function readPairWords(
  read: ReadScratchPort,
  output: {pairCounts: GraphDataView<'uint32'>; statistics: GraphDataView<'float32'>},
  estimate: GraphDataView<'float32'>
): Promise<number[][]> {
  return Promise.all(
    [output.pairCounts, output.statistics, estimate].map(view => read(view, 'words'))
  );
}

async function runSharedScratchGraph<Result>(
  build: (graph: GPUCommandGraph, port: ScratchTestPort) => (read: ReadScratchPort) => Promise<Result>,
  recordedGraphId?: string
): Promise<Result> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: recordedGraphId});
  if (recordedGraphId) recordWGSLKernelNodes(graph);
  const buffers = new Map<GraphDataView, Buffer>();
  const port: ScratchTestPort = (name, format, length, values) => {
    const components = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const componentCount = length * components;
    const ArrayType = format === 'uint32' ? Uint32Array : Float32Array;
    const data = new ArrayType(componentCount).fill(913);
    if (values) data.set(values);
    const buffer = createOutputBuffer(device, componentCount);
    const view = importGraphBuffer(graph, name, buffer, format, length);
    buffers.set(view, buffer);
    buffer.write(data);
    return view;
  };
  try {
    const check = build(graph, port);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      return await check((view, representation) => {
        const buffer = buffers.get(view);
        if (!buffer) throw new Error(`Missing readback buffer ${view.buffer.id}`);
        return representation === 'words' || view.format === 'uint32'
          ? readUint32(buffer)
          : readFloat32(buffer);
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers.values()) buffer.destroy();
  }
}

it.each([false, true])('publishes separate pair results with early registration %s', async registerEarly => {
  await runSharedScratchGraph((graph, port) => {
    const variogram = createVariogramScratchCase(port);
    const earlyCorrelogram = registerEarly ? createCorrelogramScratchCase(port) : undefined;
    graph.add(new GPUVariogram(variogram));
    const correlogram = earlyCorrelogram ?? createCorrelogramScratchCase(port);
    graph.add(new GPUSpatialCorrelogram(correlogram));
    return async read => {
      expect(await read(variogram.output.pairCounts)).toEqual(
        PAIR_SCRATCH_ORACLE.variogram.pairCounts
      );
      expect(await read(variogram.output.statistics)).toEqual(
        PAIR_SCRATCH_ORACLE.variogram.statistics
      );
      const [semivariance] = await read(variogram.output.semivariances);
      // Fixed-point pair accumulation may quantize these two statistics; the moments above are exact.
      expect(Math.abs(semivariance - PAIR_SCRATCH_ORACLE.variogram.semivariances[0])).toBeLessThan(
        1e-5
      );
      expect(await read(correlogram.output.pairCounts)).toEqual(
        PAIR_SCRATCH_ORACLE.correlogram.pairCounts
      );
      expect(await read(correlogram.output.statistics)).toEqual(
        PAIR_SCRATCH_ORACLE.correlogram.statistics
      );
      const [moransI] = await read(correlogram.output.moransI);
      expect(Math.abs(moransI - PAIR_SCRATCH_ORACLE.correlogram.moransI[0])).toBeLessThan(1e-5);
    };
  });
});

it.each(['variogram', 'spatial-correlogram'] as const)(
  'publishes bit-identical %s words with legacy and fallback scratch IDs',
  async contributorId => {
    const run = (reserveLegacyId: boolean) =>
      runSharedScratchGraph((graph, port) => {
        if (reserveLegacyId) port(`${contributorId}-statistics`, 'float32', 5);
        if (contributorId === 'variogram') {
          const props = createVariogramScratchCase(port);
          graph.add(new GPUVariogram(props));
          return read => readPairWords(read, props.output, props.output.semivariances);
        }
        const props = createCorrelogramScratchCase(port);
        graph.add(new GPUSpatialCorrelogram(props));
        return read => readPairWords(read, props.output, props.output.moransI);
      }, `gpu-dataframe.${contributorId}`);

    const recorded = await run(false);
    const fallback = await run(true);
    expect(fallback).toEqual(recorded);
    expect(recorded[0]).toEqual(contributorId === 'variogram' ? [3] : [5]);
  }
);

it('isolates gated progress and published status for a chain and a cycle on one graph', async () => {
  await runSharedScratchGraph((graph, port) => {
    const {chain, cycle} = createBranchingScratchCases(port, true);
    graph.add(new GPUTerrainBranchingFlow(chain));
    graph.add(new GPUTerrainBranchingFlow(cycle));
    return async read => {
      for (const [props, expected] of [
        [chain, BRANCHING_SCRATCH_ORACLE.chain],
        [cycle, BRANCHING_SCRATCH_ORACLE.cycle]
      ] as const) {
        expect(await read(props.output.values)).toEqual(expected.values);
        expect(await read(props.output.status)).toEqual(expected.status);
        expect(await read(props.output.unresolvedCount)).toEqual(expected.unresolvedCount);
      }
    };
  });
});

it('keeps implicit ring closures and actual grid steps local to each precision contributor', async () => {
  await runSharedScratchGraph((graph, port) => {
    const cases = PRECISION_SCRATCH_CASES.map(fixture => {
      const props = createPrecisionScratchCase(port, fixture);
      graph.add(new GPUPolygonPrecisionReduction(props));
      return {fixture, props};
    });
    return async read => {
      for (const {fixture, props} of cases) {
        const {nodedSegments, status} = props.output;
        expect((await read(props.lattice))[2], fixture.id).toBe(fixture.step);
        expect(await read(status.count), fixture.id).toEqual([1]);
        expect(await read(status.candidateOverflow), fixture.id).toEqual([0]);
        expect(await read(nodedSegments.status.count), fixture.id).toEqual([4]);
        expect((await read(nodedSegments.sourceEdgeIds)).slice(0, 4), fixture.id).toEqual([
          0, 1, 2, 3
        ]);
        const expected = getRoundedRectangleEdges(fixture.positions, fixture.step);
        expect((await read(nodedSegments.endpoints)).slice(0, 16), fixture.id).toEqual(expected);
      }
    };
  });
});
