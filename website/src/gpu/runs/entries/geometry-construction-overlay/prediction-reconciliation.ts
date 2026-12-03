// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPredictionReconciliationParameterValues,
  GPU_PREDICTION_RECONCILIATION_CHANGE,
  GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH,
  GPUPredictionReconciliation
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {legend, parameters} from './prediction-reconciliation.parameters';
import {
  createRingSegments,
  getPolygonPort,
  PolygonBuilder,
  uploadPolygonSet
} from './shared/polygons';

type Rectangle = readonly [west: number, south: number, east: number, north: number];

// The headless spec's reordered rectangle pairs, placed on two rows for the preview.
const REFERENCE: readonly Rectangle[] = [
  [3, 12, 7, 14],
  [11, 12, 15, 16],
  [20, 12, 24, 16],
  [4, 4, 8, 8],
  [13, 4, 17, 8]
];
const PREDICTION: readonly Rectangle[] = [
  [22, 4, 24, 6],
  [12, 12, 14, 16],
  [4, 12, 8, 14],
  [19, 12, 25, 18],
  REFERENCE[4],
  [27, 5, 29, 7]
];

const {missing, extra, shifted, reshaped} = GPU_PREDICTION_RECONCILIATION_CHANGE;
const COMBINED_CHANGE = shifted | reshaped;
const COLORS = Array.from({length: COMBINED_CHANGE + 1}, (_, code) => {
  const legendIndex = [0, missing, extra, shifted, reshaped, COMBINED_CHANGE].indexOf(code);
  const rgb = Number.parseInt(legend[Math.max(0, legendIndex)].color.slice(1), 16);
  return [(rgb >> 16) / 255, ((rgb >> 8) & 255) / 255, (rgb & 255) / 255] as const;
});

function addFootprints(
  builder: RunBuilder,
  name: string,
  rectangles: readonly Rectangle[],
  panel: number,
  worldWidth: number
) {
  const polygons = new PolygonBuilder();
  for (const [west, south, east, north] of rectangles) {
    polygons.addFeature([
      [
        [west, south],
        [east, south],
        [east, north],
        [west, north]
      ]
    ]);
  }
  const packed = polygons.build();
  const geometry = getPolygonPort(uploadPolygonSet(builder, name, packed));
  const display = {
    ...packed,
    positions: packed.positions.map((coordinate, index) =>
      index % 2 === 0 ? ((coordinate / 32 + panel) * worldWidth) / 2 : coordinate / 24
    )
  };
  const indices = new Uint32Array(rectangles.length * 6);
  for (let row = 0; row < rectangles.length; row++) {
    const vertex = row * 4;
    indices.set([vertex, vertex + 1, vertex + 2, vertex, vertex + 2, vertex + 3], row * 6);
  }
  const triangleCount = rectangles.length * 2;
  const changeFlags = builder.allocate(`${name}-change-flags`, 'uint32', rectangles.length);
  return {
    geometry,
    output: {
      changeFlags: changeFlags.view,
      matchRows: builder.allocate(`${name}-match-rows`, 'uint32', rectangles.length).view,
      metrics: builder.allocate(`${name}-metrics`, 'float32x3', rectangles.length).view,
      distances: builder.allocate(`${name}-distances`, 'float32x2', rectangles.length).view,
      zoneRows: builder.allocate(`${name}-zone-rows`, 'uint32', rectangles.length).view,
      validity: builder.allocate(`${name}-validity`, 'uint32', rectangles.length).view
    },
    outlines: builder.upload(`${name}-outlines`, 'float32x4', createRingSegments(display)),
    fill: {
      layer: 'polygons' as const,
      positions: builder.upload(`${name}-display-positions`, 'float32x2', display.positions),
      indices: builder.upload(`${name}-indices`, 'uint32', indices),
      owners: builder.upload(
        `${name}-owners`,
        'uint32',
        Uint32Array.from({length: triangleCount}, (_, triangle) => Math.floor(triangle / 2))
      ),
      values: changeFlags,
      triangleCount,
      range: [0, COMBINED_CHANGE] as const,
      categories: COLORS
    }
  };
}

export default defineOperationRun({
  parameters,
  caption: 'Synthetic footprints colored by GPU reconciliation flags.',
  createInputs: ({world}) => world.width,
  build(builder, worldWidth) {
    const reference = addFootprints(builder, 'reference', REFERENCE, 0, worldWidth);
    const prediction = addFootprints(builder, 'prediction', PREDICTION, 1, worldWidth);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH
    );
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPredictionReconciliation({
        prediction: prediction.geometry,
        reference: reference.geometry,
        parameters: settings.view,
        candidateCapacity: PREDICTION.length * REFERENCE.length,
        maximumVerticesPerFeature: 4,
        maximumIterations: 8,
        output: {
          prediction: prediction.output,
          reference: reference.output,
          summary: {
            counts: builder.allocate('summary-counts', 'uint32x3', 1).view,
            changeCounts: builder.allocate('summary-change-counts', 'uint32x2', 1).view,
            metrics: builder.allocate('summary-metrics', 'float32x3', 1).view,
            validity: scalar('summary-validity')
          },
          status: {
            complete: scalar('complete'),
            candidateOverflow: scalar('candidate-overflow'),
            inputIncomplete: scalar('input-incomplete'),
            invalidCount: scalar('invalid-count'),
            unresolvedCount: scalar('unresolved-count'),
            approximation: scalar('approximation'),
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached')
          }
        }
      })
    );
    return {
      outputs: {reference, prediction},
      update: ({maximumUnshiftedDistance, maximumUnreshapedDistance}) =>
        settings.write(
          getGPUPredictionReconciliationParameterValues({
            conflation: {minimumMatchScore: 0.25},
            maximumUnshiftedDistance,
            maximumUnreshapedDistance
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set change thresholds',
    x: 'maximumUnshiftedDistance',
    y: 'maximumUnreshapedDistance',
    decorate: ({maximumUnshiftedDistance, maximumUnreshapedDistance}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Shift ${maximumUnshiftedDistance.toFixed(2)} m · shape ${maximumUnreshapedDistance.toFixed(2)} m`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'lines', context: true, segments: outputs.reference.outlines, radius: 1.2},
    {layer: 'lines', context: true, segments: outputs.prediction.outlines, radius: 1.2},
    outputs.reference.fill,
    outputs.prediction.fill,
    {
      layer: 'text',
      context: true,
      labels: [
        {text: 'Reference', at: [0.25, 0.12], space: 'canvas', role: 'title'},
        {text: 'Prediction', at: [0.75, 0.12], space: 'canvas', role: 'title'}
      ]
    }
  ]
});
