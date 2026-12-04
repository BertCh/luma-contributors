// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUObjectAgreementParameterValues,
  getGPUPredictionReconciliationParameterValues,
  GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH,
  GPUObjectAgreement,
  GPUPredictionReconciliation,
  type GPUPredictionReconciliationFeatureOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './object-agreement.parameters';
import {
  createRingSegments,
  getPolygonPort,
  PolygonBuilder,
  uploadPolygonSet
} from './shared/polygons';

type FootprintSpan = readonly [west: number, east: number];

// Exact, split, merged, half-IoU and unmatched footprints from the headless scene.
const PREDICTIONS: readonly FootprintSpan[] = [
  [0, 1],
  [10, 13],
  [13, 14],
  [20, 23],
  [30, 31],
  [40, 41]
];
const REFERENCES: readonly FootprintSpan[] = [
  [0, 1],
  [10, 14],
  [20, 22],
  [22, 23],
  [30, 32],
  [50, 51]
];

function addFootprints(
  builder: RunBuilder,
  name: string,
  spans: readonly FootprintSpan[],
  worldWidth: number,
  bottom: number
) {
  const polygons = new PolygonBuilder();
  for (const [west, east] of spans) {
    polygons.addFeature([
      [
        [west, 0],
        [east, 0],
        [east, 1],
        [west, 1]
      ]
    ]);
  }
  const packed = polygons.build();
  const geometry = getPolygonPort(uploadPolygonSet(builder, name, packed));
  const display = {
    ...packed,
    positions: packed.positions.map((coordinate, index) =>
      index % 2 === 0 ? worldWidth * (0.075 + coordinate / 60) : bottom + 0.1 * coordinate
    )
  };
  const length = spans.length;
  const output: GPUPredictionReconciliationFeatureOutput = {
    matchRows: builder.allocate(`${name}-match-rows`, 'uint32', length).view,
    changeFlags: builder.allocate(`${name}-change-flags`, 'uint32', length).view,
    metrics: builder.allocate(`${name}-metrics`, 'float32x3', length).view,
    distances: builder.allocate(`${name}-distances`, 'float32x2', length).view,
    zoneRows: builder.allocate(`${name}-zone-rows`, 'uint32', length).view,
    validity: builder.allocate(`${name}-validity`, 'uint32', length).view
  };
  const outlines = builder.upload(`${name}-outlines`, 'float32x4', createRingSegments(display));
  return {geometry, output, outlines};
}

export default defineOperationRun({
  parameters,
  caption: 'Panoptic quality for a synthetic class with split, merged and unmatched footprints.',
  createInputs: ({world}) => world.width,
  build(builder, worldWidth) {
    const reference = addFootprints(builder, 'reference', REFERENCES, worldWidth, 0.76);
    const prediction = addFootprints(builder, 'prediction', PREDICTIONS, worldWidth, 0.56);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const reconciliation = {
      prediction: prediction.output,
      reference: reference.output,
      summary: {
        counts: builder.allocate('summary-counts', 'uint32x3', 1).view,
        changeCounts: builder.allocate('summary-change-counts', 'uint32x2', 1).view,
        metrics: builder.allocate('summary-metrics', 'float32x3', 1).view,
        validity: scalar('summary-validity')
      },
      status: {
        complete: scalar('reconciliation-complete'),
        candidateOverflow: scalar('candidate-overflow'),
        inputIncomplete: scalar('input-incomplete'),
        invalidCount: scalar('invalid-count'),
        unresolvedCount: scalar('unresolved-count'),
        approximation: scalar('approximation'),
        iterationCount: scalar('iteration-count'),
        converged: scalar('converged'),
        iterationLimitReached: scalar('iteration-limit-reached')
      }
    };
    const liveCount = builder.allocate('prediction-count', 'uint32', 1);
    builder.graph.add(
      new GPUPredictionReconciliation({
        prediction: prediction.geometry,
        predictionCount: liveCount.view,
        reference: reference.geometry,
        parameters: builder.upload(
          'reconciliation-settings',
          'float32',
          getGPUPredictionReconciliationParameterValues({
            conflation: {minimumMatchScore: 0.25},
            maximumUnshiftedDistance: 0.25,
            maximumUnreshapedDistance: 0.25
          })
        ).view,
        candidateCapacity: PREDICTIONS.length * REFERENCES.length,
        maximumVerticesPerFeature: 8,
        maximumIterations: 8,
        output: reconciliation
      })
    );

    const settings = builder.allocate(
      'object-score-settings',
      'float32',
      GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH
    );
    const counts = builder.allocate('object-score-counts', 'uint32x3', 1);
    const metrics = builder.allocate('object-score-metrics', 'float32x2', 1);
    const complete = builder.allocate('object-score-complete', 'uint32', 1);
    builder.graph.add(
      new GPUObjectAgreement({
        reconciliation,
        parameters: settings.view,
        output: {counts: counts.view, metrics: metrics.view, status: {complete: complete.view}}
      })
    );
    return {
      outputs: {
        reference: reference.outlines,
        prediction: prediction.outlines,
        counts,
        metrics,
        complete
      },
      update({intersectionOverUnionThreshold, predictionCount}) {
        liveCount.write(Uint32Array.of(predictionCount));
        settings.write(getGPUObjectAgreementParameterValues({intersectionOverUnionThreshold}));
      }
    };
  },
  async afterRun({outputs, read, upload}) {
    const [countBytes, metricBytes, statusBytes] = await Promise.all([
      read(outputs.counts),
      read(outputs.metrics),
      read(outputs.complete)
    ]);
    if (new Uint32Array(statusBytes.buffer, statusBytes.byteOffset, 1)[0] !== 1) return undefined;
    return {
      counts: upload(
        'display-counts',
        'float32',
        Float32Array.from(new Uint32Array(countBytes.buffer, countBytes.byteOffset, 3))
      ),
      quality: upload(
        'display-quality',
        'float32',
        Float32Array.of(new Float32Array(metricBytes.buffer, metricBytes.byteOffset, 2)[1])
      )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust IoU and count',
    x: 'intersectionOverUnionThreshold',
    y: 'predictionCount',
    decorate: ({intersectionOverUnionThreshold, predictionCount}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `IoU > ${intersectionOverUnionThreshold.toFixed(2)} · ${predictionCount} predictions`
    })
  }),
  draw: ({outputs, values, extra}) => [
    {layer: 'lines', context: true, segments: outputs.reference, radius: 1.4},
    {
      layer: 'lines',
      context: true,
      segments: outputs.prediction,
      count: 4 * values.predictionCount,
      radius: 1.4
    },
    {
      layer: 'text',
      context: true,
      labels: [
        {text: 'Reference', at: [0.22, 0.1], space: 'canvas'},
        {text: 'Prediction', at: [0.22, 0.3], space: 'canvas'}
      ]
    },
    ...(extra
      ? [
          {
            layer: 'chart' as const,
            kind: 'bars' as const,
            values: extra.counts,
            range: [0, 6] as const,
            rectangle: [0.08, 0.22, 0.69, 0.51] as const
          },
          {
            layer: 'chart' as const,
            kind: 'bars' as const,
            values: extra.quality,
            range: [0, 1] as const,
            rectangle: [0.73, 0.22, 0.92, 0.51] as const
          },
          {
            layer: 'text' as const,
            labels: ['TP', 'FP', 'FN', 'PQ'].map((label, index) => ({
              text: label,
              at: [0.182 + index * 0.214, 0.76] as const,
              space: 'canvas' as const
            }))
          }
        ]
      : [])
  ]
});
