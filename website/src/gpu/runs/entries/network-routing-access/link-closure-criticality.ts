// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '@luma-contributors/analysis/dataframe-analysis';
import {GPULinkClosureCriticality} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {findNearestSegment} from '../../pick';
import {parameters} from './link-closure-criticality.parameters';

const EDGE_ROWS = [0, 2, 4];
const ORIGIN_COUNT = 2;
const TARGET_COUNT = 4;
const PAIR_COUNT = ORIGIN_COUNT * TARGET_COUNT;
const BASELINE_PANEL = [0.06, 0.14, 0.47, 0.54] as const;
const SCENARIO_PANEL = [0.53, 0.14, 0.94, 0.54] as const;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic directed network. OD costs are shown before and after one closure.',
  rebuildOn: ['maximumIterations'],
  createInputs({world}) {
    const positions = Float32Array.of(
      0.08,
      0.78,
      0.34,
      0.78,
      0.56,
      0.78,
      0.68,
      0.63,
      0.74,
      0.81,
      0.94,
      0.93
    );
    const segments = Float32Array.of(
      0.08,
      0.78,
      0.34,
      0.78, // CSR row 0, fast parallel link
      0.08,
      0.78,
      0.21,
      0.63, // CSR row 1, drawn as a two-segment detour
      0.34,
      0.78,
      0.56,
      0.78, // CSR row 2, bridge
      0.56,
      0.78,
      0.68,
      0.63,
      0.74,
      0.81,
      0.94,
      0.93, // CSR row 4, outside the demand component
      0.21,
      0.63,
      0.34,
      0.78
    );
    for (let index = 0; index < positions.length; index += 2) positions[index] *= world.width;
    for (let index = 0; index < segments.length; index += 2) segments[index] *= world.width;
    const candidateSegments = Float32Array.from(
      EDGE_ROWS.flatMap(edgeRow => Array.from(segments.subarray(4 * edgeRow, 4 * edgeRow + 4)))
    );
    return {positions, segments, candidateSegments};
  },
  build(builder, inputs, values) {
    const allocateUint32 = (id: string, length = 1) => builder.allocate(id, 'uint32', length);
    const allocateFloat32 = (id: string, length = 1) => builder.allocate(id, 'float32', length);
    const uint32 = (id: string, ...words: number[]) =>
      builder.upload(id, 'uint32', Uint32Array.from(words)).buffer;
    const float32 = (id: string, ...words: number[]) =>
      builder.upload(id, 'float32', Float32Array.from(words));
    // The headless fixture's baseline sums are exactly representable after each edge relaxation.
    const baseline = float32('baseline', 2, 5, 9, 0, 0, 3, 7, Infinity);
    const edgeRow = allocateUint32('candidate-edge-row');
    const costs = allocateFloat32('scenario-costs', PAIR_COUNT);
    const reachableDemandDelta = allocateFloat32('reachable-demand-delta');
    const finiteCostDelta = allocateFloat32('finite-cost-delta');
    const newlyDisconnectedPairs = allocateUint32('newly-disconnected-pairs');
    const complete = allocateUint32('candidate-complete');
    const configuration = {cellCount: 1, maximumIterations: 1, binCount: 8, thresholdCount: 0};
    const lengths = getGPUEnsembleFoldStateLengths(configuration);
    builder.graph.add(
      builder.own(
        new GPULinkClosureCriticality({
          device: builder.device,
          seed: uint32('seed', 0),
          topology: {
            nodeCount: 6,
            edgeCount: 5,
            offsets: uint32('offsets', 0, 2, 3, 4, 4, 5, 5),
            neighbors: uint32('neighbors', 1, 1, 2, 3, 5),
            weights: float32('weights', 2, 5, 3, 4, 7).buffer
          },
          originCount: ORIGIN_COUNT,
          targetCount: TARGET_COUNT,
          origins: uint32('origins', 0, 1),
          destinations: uint32('destinations', 1, 2, 3, 0),
          demand: float32('demand', 2, 3, 0, 13, 5, 7, 11, 17).buffer,
          baseline: {costs: baseline.buffer, complete: uint32('baseline-complete', 1)},
          candidates: [
            {
              edgeRow: edgeRow.buffer,
              output: {
                costs: costs.buffer,
                reachableDemandDelta: reachableDemandDelta.buffer,
                finiteCostDelta: finiteCostDelta.buffer,
                newlyDisconnectedPairs: newlyDisconnectedPairs.buffer,
                status: {
                  complete: complete.buffer,
                  inputIncomplete: allocateUint32('input-incomplete').buffer,
                  converged: allocateUint32('converged').buffer,
                  iterationLimitReached: allocateUint32('candidate-round-limit').buffer,
                  invalidCount: allocateUint32('invalid-count').buffer
                }
              }
            }
          ],
          maximumIterations: values.maximumIterations,
          localIterations: 1,
          fold: {
            binCount: configuration.binCount,
            thresholdCount: configuration.thresholdCount,
            parameters: builder.upload(
              'fold-parameters',
              'uint32',
              getGPUEnsembleFoldParameterValues(configuration, {
                histogramRange: [-8, 16],
                momentUnitExponent: 0
              })
            ).buffer,
            state: {
              moments: allocateUint32('fold-moments', lengths.moments).buffer,
              histogram: allocateUint32('fold-histogram', lengths.histogram).buffer,
              control: allocateUint32('fold-control', lengths.control).buffer,
              parameters: allocateUint32('fold-settings', lengths.parameters).buffer
            }
          },
          summary: {
            validCount: allocateUint32('valid-count').buffer,
            validity: allocateUint32('validity').buffer,
            minimum: allocateFloat32('minimum').buffer,
            maximum: allocateFloat32('maximum').buffer,
            mean: allocateFloat32('mean').buffer,
            variance: allocateFloat32('variance').buffer,
            standardDeviation: allocateFloat32('standard-deviation').buffer,
            status: {
              iterationCount: allocateUint32('fold-iterations').buffer,
              iterationLimitReached: allocateUint32('fold-round-limit').buffer,
              complete: allocateUint32('fold-complete').buffer,
              approximation: allocateUint32('fold-approximation').buffer
            }
          }
        })
      )
    );
    return {
      outputs: {
        baseline,
        costs,
        reachableDemandDelta,
        finiteCostDelta,
        newlyDisconnectedPairs,
        complete,
        segments: builder.upload('segments', 'float32x4', inputs.segments),
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        emptyCells: allocateUint32('empty-cells', PAIR_COUNT)
      },
      update: current => edgeRow.write(Uint32Array.of(EDGE_ROWS[current['candidates[0].edgeRow']]))
    };
  },
  interaction: {
    kind: 'place',
    hint: 'choose a closure',
    rest: [0.21, 0.22],
    resolve(pointer, {inputs, outputs, peek}) {
      const hit = findNearestSegment(inputs.candidateSegments, pointer.x, pointer.y);
      if (!hit) return {};
      const complete = peek(outputs.complete)?.[0];
      const demand = peek(outputs.reachableDemandDelta)?.[0];
      const cost = peek(outputs.finiteCostDelta)?.[0];
      const disconnected = peek(outputs.newlyDisconnectedPairs)?.[0];
      return {
        values: {'candidates[0].edgeRow': hit.index},
        glyphs: [{shape: 'crosshair', at: hit.point}],
        readout:
          complete === 1
            ? `Δ demand ${demand} · Δ cost ${cost} · ${disconnected} lost`
            : complete === 0
              ? 'Provisional route labels'
              : 'Routing…'
      };
    }
  },
  draw: ({outputs, theme, values, world}) => [
    {
      layer: 'lines',
      segments: outputs.segments,
      context: true,
      highlight: {id: EDGE_ROWS[values['candidates[0].edgeRow']], color: [0.92, 0.32, 0.2, 1]}
    },
    {layer: 'dots', positions: outputs.positions, context: true, radius: 3},
    ...[BASELINE_PANEL, SCENARIO_PANEL].map(panel => ({
      layer: 'raster' as const,
      context: true,
      values: outputs.emptyCells,
      columns: TARGET_COUNT,
      rows: ORIGIN_COUNT,
      panel,
      categories: [theme.muted]
    })),
    {
      layer: 'raster',
      values: outputs.baseline,
      columns: TARGET_COUNT,
      rows: ORIGIN_COUNT,
      panel: BASELINE_PANEL,
      range: [0, 12]
    },
    {
      layer: 'raster',
      values: outputs.costs,
      columns: TARGET_COUNT,
      rows: ORIGIN_COUNT,
      panel: SCENARIO_PANEL,
      range: [0, 12]
    },
    {
      layer: 'text',
      labels: [
        {text: 'Baseline OD', at: [0.06 * world.width, 0.57], anchor: 'left'},
        {text: 'Closure OD', at: [0.53 * world.width, 0.57], anchor: 'left'}
      ]
    }
  ]
});
