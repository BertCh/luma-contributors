// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT} from '../../../src/raster-analysis/crowd-simulation/crowd-simulation-parameters';
import {
  GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT,
  GPU_CROWD_SIMULATION_MAXIMUM_STEPS,
  GPU_CROWD_SIMULATION_PARAMETER_LENGTH,
  GPUCrowdSimulation,
  type GPUCrowdSimulationProps
} from '../../../src/raster-analysis/crowd-simulation/index';
import type {KernelAuditCase} from '../../analysis-core/kernel-audit/kernel-audit-context';
import type {KernelAuditRejection} from '../../analysis-core/kernel-audit/kernel-audit-rejection-type';

type CreateView = <Format extends 'float32' | 'float32x2' | 'uint32'>(
  format: Format,
  length: number
) => GraphDataView<Format>;

export function makeCrowdSimulationProps(
  view: CreateView,
  grid: GPURasterMetadata,
  agentCount: number,
  maximumSteps: number
): GPUCrowdSimulationProps & {navigation: GPURasterBufferBand<'float32'>} {
  const cellCount = grid.width * grid.height;
  return {
    grid,
    maximumSteps,
    positions: view('float32x2', agentCount),
    velocities: view('float32x2', agentCount),
    goals: view('float32x2', agentCount),
    parameters: view('float32', GPU_CROWD_SIMULATION_PARAMETER_LENGTH),
    navigation: {
      id: 'travel-time',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    },
    passability: {
      id: 'access',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', cellCount)},
      validity: view('uint32', cellCount)
    },
    output: {
      positions: view('float32x2', agentCount),
      velocities: view('float32x2', agentCount),
      validity: view('uint32', agentCount),
      arrived: view('uint32', agentCount),
      arrivalCount: view('uint32', 1),
      density: {values: view('float32', cellCount), validity: view('uint32', cellCount)},
      status: {
        stepCount: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1)
      }
    }
  };
}

const LARGE_GRID: GPURasterMetadata = {
  width: 4096,
  height: 256,
  affine: [1, 0, 0, 0, -1, 256],
  pixelInterpretation: 'area'
};
const ABOVE_STEP_LIMIT = 'one time step above the maximum graph horizon';
const DESTINATION_GRID: GPURasterMetadata = {...LARGE_GRID, width: 1024};

function makePackedCrowdProps(
  view: CreateView,
  grid: GPURasterMetadata,
  destinationCount: number
): GPUCrowdSimulationProps {
  const agentCount = GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT;
  const props = makeCrowdSimulationProps(
    view,
    grid,
    agentCount,
    GPU_CROWD_SIMULATION_MAXIMUM_STEPS
  );
  const navigationCellCount = grid.width * grid.height * destinationCount;
  return {
    ...props,
    navigation: {
      kind: 'destination-stack',
      count: destinationCount,
      agentDestinationRows: view('uint32', agentCount),
      values: view('float32', navigationCellCount),
      validity: view('uint32', navigationCellCount)
    }
  };
}

export const CROWD_SIMULATION_AUDIT_CASES: readonly KernelAuditCase[] = [
  {
    exportName: 'GPUCrowdSimulation',
    name: 'maximum agent count, raster area, time steps, and both validity masks',
    build(context) {
      const props = makeCrowdSimulationProps(
        context.view,
        LARGE_GRID,
        GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT,
        GPU_CROWD_SIMULATION_MAXIMUM_STEPS
      );
      const contributor = context.construct(GPUCrowdSimulation, props);
      const nodes = contributor.getCommandNodes(context.graph);
      if (nodes.length > contributor.estimatedCommandNodeCount) {
        throw new Error('crowd-simulation estimatedCommandNodeCount must cover all declared nodes');
      }
      context.graph.add(nodes);
    }
  },
  {
    exportName: 'GPUCrowdSimulation',
    name: 'maximum destination count and aggregate navigation cells, with both validity masks',
    build(context) {
      const contributor = context.construct(
        GPUCrowdSimulation,
        makePackedCrowdProps(
          context.view,
          DESTINATION_GRID,
          GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT
        )
      );
      const nodes = contributor.getCommandNodes(context.graph);
      if (nodes.length > contributor.estimatedCommandNodeCount) {
        throw new Error(
          'crowd-simulation estimatedCommandNodeCount must cover packed destinations'
        );
      }
      context.graph.add(nodes);
    }
  },
  {
    exportName: 'GPUCrowdSimulation',
    name: ABOVE_STEP_LIMIT,
    build(context) {
      context.construct(
        GPUCrowdSimulation,
        makeCrowdSimulationProps(
          context.view,
          LARGE_GRID,
          1,
          GPU_CROWD_SIMULATION_MAXIMUM_STEPS + 1
        )
      );
    }
  }
];

export const CROWD_SIMULATION_AUDIT_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUCrowdSimulation',
    name: ABOVE_STEP_LIMIT,
    kind: 'dispatch',
    phase: 'construction',
    limit: GPU_CROWD_SIMULATION_MAXIMUM_STEPS,
    rejects: /^Error: crowd-simulation maximumSteps must be an integer in \[0, 16\]/
  }
];
