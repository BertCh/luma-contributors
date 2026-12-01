// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {GPUTerrainStreamOrder, type GPUTerrainStreamOrderProps} from './gpu-terrain-stream-order';
import type {TerrainDrainageOperationStatus} from './cpu-terrain-drainage-utils';

const OUTPUT_PORTS: readonly (keyof TerrainStreamOrderOperationProps['output'])[] = [
  'streamOrder',
  'status'
];
const STATUS_PORTS: readonly (keyof TerrainDrainageOperationStatus)[] = [
  'converged',
  'iterationLimitReached',
  'iterationCount'
];

/** Graph names shared by both stream-order operations; grid dimensions size the output. */
export type TerrainStreamOrderOperationProps = Omit<
  GPUTerrainStreamOrderProps,
  'flowDirections' | 'streams' | 'output'
> & {
  flowDirections: string;
  /** StreamOrder code table: 0 nonstream, 1..0xfffffffe membership, 0xffffffff unknown.
   * Translate imported unresolved 0xfffffffe to 0xffffffff before supplying these rows.
   */
  streams: string;
  output: {streamOrder: string; status?: TerrainDrainageOperationStatus};
};

/** @internal Capture stream-order graph props, retaining the caller's status port order. */
export function captureTerrainStreamOrderOperationProps(props: TerrainStreamOrderOperationProps) {
  const {output, id: providedId} = props;
  const id = providedId ?? 'terrain-stream-order';
  for (const key of Object.keys(output)) {
    if (!OUTPUT_PORTS.some(port => port === key)) {
      validateRequirement(
        id,
        false,
        `output.${key} is not an output of this operation (known: ${OUTPUT_PORTS.join(', ')})`
      );
    }
  }
  const status = output.status;
  const statusPorts = Object.keys(status ?? {}).filter(
    (key): key is keyof TerrainDrainageOperationStatus => {
      const known = STATUS_PORTS.some(port => port === key);
      if (!known) {
        validateRequirement(
          id,
          false,
          `output.status.${key} is not an output of this operation (known: ${STATUS_PORTS.join(', ')})`
        );
      }
      return known;
    }
  );
  statusPorts.push(...STATUS_PORTS.filter(port => !statusPorts.includes(port)));
  const captured = captureConstructionFields(props, [
    'grid',
    'flowDirections',
    'streams',
    'directionEncoding',
    'maximumIterations'
  ]);
  return {
    ...captured,
    id: providedId,
    grid: snapshotRasterGrid(captured.grid),
    output: {
      streamOrder: output.streamOrder,
      status: status && captureConstructionFieldSubset(status, statusPorts)
    }
  };
}

/** Vector operation form. Input rows are per-frame; all other props are compile-time. */
export class GPUTerrainStreamOrderOperation extends GPUContributorOperation {
  constructor(props: TerrainStreamOrderOperationProps) {
    const captured = captureTerrainStreamOrderOperationProps(props);
    const id = captured.id ?? 'terrain-stream-order';
    const statusOutputs: Record<string, GPUContributorOperationOutput> = {};
    for (const [port, value] of Object.entries(captured.output.status ?? {})) {
      if (value !== undefined) statusOutputs[port] = {value, format: 'uint32', length: 1};
    }
    super({
      id,
      inputs: {flowDirections: captured.flowDirections, streams: captured.streams},
      outputs: {
        streamOrder: {
          value: captured.output.streamOrder,
          format: 'uint32',
          length: captured.grid.width * captured.grid.height
        },
        ...statusOutputs
      },
      createContributor: getView =>
        new GPUTerrainStreamOrder({
          ...captured,
          id,
          flowDirections: getView('flowDirections', 'uint32'),
          streams: getView('streams', 'uint32'),
          output: {
            streamOrder: getView<'uint32'>('streamOrder'),
            status: {
              converged:
                captured.output.status?.converged !== undefined
                  ? getView<'uint32'>('converged')
                  : undefined,
              iterationLimitReached:
                captured.output.status?.iterationLimitReached !== undefined
                  ? getView<'uint32'>('iterationLimitReached')
                  : undefined,
              iterationCount:
                captured.output.status?.iterationCount !== undefined
                  ? getView<'uint32'>('iterationCount')
                  : undefined
            }
          }
        })
    });
  }
}
