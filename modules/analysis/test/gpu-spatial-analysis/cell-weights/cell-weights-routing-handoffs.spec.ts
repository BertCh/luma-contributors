// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNetworkServiceAreas} from '../../../src/gpu-network/network-analysis/gpu-network-service-areas';
import {GPU_NETWORK_REACHABILITY_NONE} from '../../../src/gpu-network/network-reachability/index';
import {addNetworkStopTourLegPathRecipe} from '../../../src/gpu-network/stop-tour/index';
import {GPUCellWeights} from '../../../src/gpu-spatial-analysis/cell-weights/index';
import {createOracleContext} from '../../gpu-network/adjacency-matrix/network-output-oracle-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {BORDER_CELLS, ISLAND_CELL, PENTAGON_CELL} from './cell-weights-oracle';

function getCellWords(cells: readonly string[]): number[] {
  return cells.flatMap(cell => {
    const key = BigInt(`0x${cell}`);
    return [Number(key & 0xffffffffn), Number(key >> 32n)];
  });
}

it.each([
  2, 1
])('passes certified cell topology to both routing wrappers with capacity %s', async capacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output, read, write} = context;
  try {
    // Two adjacent rows need two directed slots. Capacity one retains 0 -> 1.
    const cells = input('cells', 'uint32x2', getCellWords([PENTAGON_CELL, BORDER_CELLS[0]]));
    const producer = new GPUCellWeights({
      cells,
      output: {
        offsets: output('offsets', 'uint32', 3),
        neighbors: output('neighbors', 'uint32', capacity),
        weights: output('weights', 'float32', capacity),
        costs: output('costs', 'float32', capacity),
        status: {
          count: output('count', 'uint32'),
          requiredCount: output('required-count', 'uint32'),
          overflow: output('overflow', 'uint32'),
          invalidCount: output('invalid-count', 'uint32'),
          complete: output('complete', 'uint32')
        }
      }
    });
    graph.add(producer);

    const topology = producer.networkTopology;
    const facilities = input('facilities', 'uint32', [1]);
    const assignments = output('assignments', 'uint32', 2);
    const serviceIncomplete = output('service-input-incomplete', 'uint32');
    const serviceConverged = output('service-converged', 'uint32');
    graph.add(
      new GPUNetworkServiceAreas({
        topology,
        facilities,
        maximumIterations: 6,
        maximumLabelIterations: 6,
        localIterations: 1,
        output: {
          assignments,
          status: {converged: serviceConverged, inputIncomplete: serviceIncomplete}
        }
      })
    );
    const bareAssignments = output('bare-assignments', 'uint32', 2);
    const service = new GPUNetworkServiceAreas({
      id: 'service-without-status-destination',
      topology,
      facilities,
      maximumIterations: 6,
      maximumLabelIterations: 6,
      localIterations: 1,
      output: {assignments: bareAssignments}
    });
    expect(service.topologyComplete).toBe(topology.status.complete);
    graph.add(service);

    const legs = (['start-to-target', 'target-to-start'] as const).map(direction => {
      // Both searches run from 0 to 1 in the supplied CSR. The reverse result publishes [1, 0].
      const stopRows = direction === 'start-to-target' ? [0, 1] : [1, 0];
      const path = {
        ids: output(`${direction}-ids`, 'uint32', 2),
        pathFound: output(`${direction}-found`, 'uint32'),
        pathCosts: output(`${direction}-costs`, 'float32'),
        lineOffsets: output(`${direction}-offsets`, 'uint32', 2),
        status: {
          count: output(`${direction}-count`, 'uint32'),
          overflow: output(`${direction}-overflow`, 'uint32')
        }
      };
      const leg = addNetworkStopTourLegPathRecipe(graph, {
        id: direction,
        tour: {
          stopNodes: input(`${direction}-stops`, 'uint32', stopRows),
          validity: input(`${direction}-validity`, 'uint32', [1])
        },
        topology,
        matrix: {direction},
        legIndex: 0,
        maximumIterations: 6,
        maximumTieIterations: 4,
        output: path
      });
      const status = leg.status.stages.find(stage => stage.stage === 'leg-reachability')?.status;
      if (!status?.complete || !status.converged)
        throw new Error('Missing leg reachability status');
      const readback = output(`${direction}-reachability-status`, 'uint32', 2);
      graph.add(
        createWGSLKernelNode(graph, {
          id: `${direction}-read-certificate`,
          operation: 'CellWeightsRoutingHandoffTest',
          invocationCount: 1,
          bindings: [
            {name: 'complete', view: status.complete, type: 'u32', access: 'read'},
            {name: 'converged', view: status.converged, type: 'u32', access: 'read'},
            {name: 'readback', view: readback, type: 'u32', access: 'read_write'}
          ],
          body: `
  readback[readbackOffset] = complete[completeOffset];
  readback[readbackOffset + 1u] = converged[convergedOffset];`
        })
      );
      return {path, readback, stopRows};
    });

    context.run();
    const truncated = capacity === 1;
    const expectedAssignments = truncated ? [GPU_NETWORK_REACHABILITY_NONE, 0] : [0, 0];
    expect(await read(topology.status.complete)).toEqual([Number(!truncated)]);
    expect(await read(serviceIncomplete)).toEqual([Number(truncated)]);
    expect(await read(serviceConverged)).toEqual([1]);
    expect(await read(assignments)).toEqual(expectedAssignments);
    expect(await read(bareAssignments)).toEqual(expectedAssignments);
    for (const {path, readback, stopRows} of legs) {
      expect(await read(readback)).toEqual([Number(!truncated), 1]);
      expect(await read(path.pathFound)).toEqual([Number(!truncated)]);
      expect(await read(path.status.count)).toEqual([truncated ? 0 : 2]);
      expect(await read(path.status.overflow)).toEqual([0]);
      expect(await read(path.lineOffsets)).toEqual([0, truncated ? 0 : 2]);
      expect(await read(path.pathCosts)).toEqual([truncated ? Infinity : 1]);
      if (!truncated) expect(await read(path.ids)).toEqual(stopRows);
    }

    // This frame fits either capacity, and the now-absent path is a certified result.
    write(cells, getCellWords([PENTAGON_CELL, ISLAND_CELL]));
    context.run();
    expect(await read(serviceIncomplete)).toEqual([0]);
    expect(await read(assignments)).toEqual([GPU_NETWORK_REACHABILITY_NONE, 0]);
    for (const {path, readback} of legs) {
      expect(await read(readback)).toEqual([1, 1]);
      expect(await read(path.pathFound)).toEqual([0]);
      expect(await read(path.status.count)).toEqual([0]);
    }
  } finally {
    context.destroy();
  }
});
