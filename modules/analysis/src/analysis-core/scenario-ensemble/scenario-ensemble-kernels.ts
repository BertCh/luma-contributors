// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUData} from '@luma.gl/graph/api';
import {getGPUEnsembleFoldStateLengths} from '../ensemble-fold/ensemble-fold-parameters';
import {GPUEnsembleFold} from '../ensemble-fold/gpu-ensemble-fold';
import {COUNTER_RANDOM_STREAM_WGSL} from '../counter-random-stream/counter-random-stream-kernels';
import type {
  GPUScenarioEnsembleLayout,
  ScenarioEnsembleSummaryPlan
} from './scenario-ensemble-parameters';

/** Includes the shared Philox samplers. Use the global cell index if the model tiles its grid. */
export const SCENARIO_ENSEMBLE_RANDOM_WGSL = /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}

fn scenarioEnsembleRandomKey(
  seed: u32, firstScenario: u32, lane: u32, cell: u32, step: u32, draw: u32
) -> CounterRandomKey {
  return CounterRandomKey(seed, firstScenario + lane, cell, step, draw);
}
`;

/** Import through luma's typed-data path so existing handles participate in the same hazards. */
export function importScenarioEnsembleView<
  Format extends GPUScenarioEnsembleLayout['format'],
  Parameters
>(
  graph: GPUCommandGraph<Parameters>,
  name: string,
  buffer: Buffer,
  format: Format,
  length: number
): GraphDataView<Format> {
  return graph.importGPUData<Format>(
    name,
    new GPUData<Format>({buffer, format, length, bufferOwnership: 'borrow'})
  );
}

export function getScenarioEnsembleSummaryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: ScenarioEnsembleSummaryPlan
): readonly GPUCommandNode<Parameters>[] {
  const {cellCount, scenarioCount, scenariosPerBatch, configuration, percentileCount} = plan;
  const {fold, output} = plan;
  const {summary} = output;
  const lengths = getGPUEnsembleFoldStateLengths(configuration);
  const importBuffer = <Format extends 'float32' | 'uint32'>(
    name: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) => importScenarioEnsembleView(graph, `${id}-${name}`, buffer, format, length);

  const state = {
    moments: importBuffer('state-moments', fold.state.moments, 'uint32', lengths.moments),
    histogram: importBuffer('state-histogram', fold.state.histogram, 'uint32', lengths.histogram),
    exceedanceCounts:
      fold.state.exceedanceCounts &&
      importBuffer(
        'state-exceedance-counts',
        fold.state.exceedanceCounts,
        'uint32',
        lengths.exceedanceCounts
      ),
    control: importBuffer('state-control', fold.state.control, 'uint32', lengths.control),
    parameters: importBuffer(
      'state-parameters',
      fold.state.parameters,
      'uint32',
      lengths.parameters
    )
  };
  const laneValues = createTransientView(
    graph,
    `${id}-lane-values`,
    'float32',
    cellCount,
    Buffer.STORAGE | Buffer.COPY_DST
  );
  const laneValidity =
    output.validity &&
    createTransientView(
      graph,
      `${id}-lane-validity`,
      'uint32',
      cellCount,
      Buffer.STORAGE | Buffer.COPY_DST
    );
  const nodes = [
    ...new GPUEnsembleFold({
      id: `${id}-fold`,
      configuration,
      state,
      phase: 'reset',
      parameters: importBuffer('fold-settings', fold.parameters, 'uint32', lengths.parameters)
    }).getCommandNodes(graph)
  ];

  const batchLength = scenariosPerBatch * cellCount;
  const laneByteLength = cellCount * Float32Array.BYTES_PER_ELEMENT;
  for (const [batchIndex, buffer] of output.values.entries()) {
    const values = importBuffer(`batch-${batchIndex}-values`, buffer, 'float32', batchLength);
    const validity =
      output.validity &&
      importBuffer(
        `batch-${batchIndex}-validity`,
        output.validity[batchIndex],
        'uint32',
        batchLength
      );
    const activeScenarioCount = Math.min(
      scenariosPerBatch,
      scenarioCount - batchIndex * scenariosPerBatch
    );
    for (let lane = 0; lane < activeScenarioCount; lane++) {
      const laneOffset = lane * laneByteLength;
      const laneId = `${id}-batch-${batchIndex}-lane-${lane}`;
      const copies: {source: GraphDataView; destination: GraphDataView}[] = [
        {
          source: graph.createDataView(values.buffer, {
            format: 'float32',
            length: cellCount,
            byteOffset: laneOffset
          }),
          destination: laneValues
        }
      ];
      if (validity && laneValidity) {
        copies.push({
          source: graph.createDataView(validity.buffer, {
            format: 'uint32',
            length: cellCount,
            byteOffset: laneOffset
          }),
          destination: laneValidity
        });
      }
      nodes.push({
        type: 'copy',
        id: `${laneId}-stage`,
        resources: copies.flatMap(({source, destination}) => [
          {buffer: source, usage: 'copy-source' as const},
          {buffer: destination, usage: 'copy-destination' as const}
        ]),
        workload: {
          operation: 'GPUScenarioEnsemble',
          commandCount: copies.length,
          maximumInvocationCount: 0,
          readByteLength: laneByteLength * copies.length,
          writeByteLength: laneByteLength * copies.length
        },
        compile: () => ({
          encode: ({commandEncoder, getBuffer}) => {
            for (const {source, destination} of copies) {
              commandEncoder.copyBufferToBuffer({
                sourceBuffer: getBuffer(source),
                sourceOffset: source.byteOffset,
                destinationBuffer: getBuffer(destination),
                destinationOffset: destination.byteOffset,
                size: laneByteLength
              });
            }
          }
        })
      } satisfies GPUCommandGraphCopyNode<Parameters>);
      nodes.push(
        ...new GPUEnsembleFold({
          id: laneId,
          configuration,
          state,
          phase: 'fold',
          values: laneValues,
          mask: laneValidity
        }).getCommandNodes(graph)
      );
    }
  }

  nodes.push(
    ...new GPUEnsembleFold({
      id: `${id}-fold`,
      configuration,
      state,
      phase: 'finalize',
      percentileParameters:
        fold.percentileParameters &&
        importBuffer('fold-percentiles', fold.percentileParameters, 'uint32', percentileCount),
      output: {
        validCount: importBuffer('valid-count', summary.validCount, 'uint32', cellCount),
        validity: importBuffer('validity', summary.validity, 'uint32', cellCount),
        minimum: importBuffer('minimum', summary.minimum, 'float32', cellCount),
        maximum: importBuffer('maximum', summary.maximum, 'float32', cellCount),
        mean: importBuffer('mean', summary.mean, 'float32', cellCount),
        variance: importBuffer('variance', summary.variance, 'float32', cellCount),
        standardDeviation: importBuffer(
          'standard-deviation',
          summary.standardDeviation,
          'float32',
          cellCount
        ),
        exceedanceProbability:
          summary.exceedanceProbability &&
          importBuffer(
            'exceedance-probability',
            summary.exceedanceProbability,
            'float32',
            lengths.exceedanceCounts
          ),
        percentiles:
          summary.percentiles &&
          importBuffer('percentiles', summary.percentiles, 'float32', cellCount * percentileCount),
        status: {
          iterationCount: importBuffer(
            'iteration-count',
            summary.status.iterationCount,
            'uint32',
            1
          ),
          iterationLimitReached: importBuffer(
            'iteration-limit-reached',
            summary.status.iterationLimitReached,
            'uint32',
            1
          ),
          complete: importBuffer('complete', summary.status.complete, 'uint32', 1),
          approximation: importBuffer('approximation', summary.status.approximation, 'uint32', 1)
        }
      }
    }).getCommandNodes(graph)
  );
  return nodes;
}
