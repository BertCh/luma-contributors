// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatOutlierDetection marks isolated, oversized and faint Gaussians over a muted map.
// The dots show the reason bits so a reader can see which test would remove each splat.

import {
  getGPUSplatOutlierDetectionParameterValues,
  GPU_SPLAT_OUTLIER_REASON_FAINT,
  GPU_SPLAT_OUTLIER_REASON_ISOLATED,
  GPU_SPLAT_OUTLIER_REASON_OVERSIZED,
  GPUSplatOutlierDetection
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createLegend} from '../../text';
import {addSplatDisplayKernel, addSplatMapPoints} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData, type SplatSceneData} from './_lib/scene';
import {
  addSplatGroupNeighbors,
  addSplatSurveyDebris,
  sampleSplatGroupsScene
} from './_lib/splat-outlier-detection-support';
import {parameters} from './splat-outlier-detection.parameters';

const REASON_COLORS = [
  [0.15, 0.58, 0.93],
  [0.96, 0.4, 0.12],
  [0.8, 0.32, 0.69],
  [0.55, 0.74, 0.16]
] as const;
const REASON_NAMES = ['Isolated', 'Oversized', 'Faint', 'Multiple reasons'] as const;
const reasonLegend = createLegend({
  entries: REASON_NAMES.map((label, index) => ({label, swatch: REASON_COLORS[index]}))
});

type Outputs = ReturnType<typeof addSplatMapPoints> & {
  classes: RunBuffer<'uint32'>;
  readback: RunBuffer<'float32'>;
};

export default defineOperationRun<SplatSceneData, Outputs>({
  parameters,
  caption:
    'Outlier reasons on a synthetic mountain survey thinned more finely along the rocky ridge. ' +
    'Of 36 added splats, some are oversized, some faint, and some float 100 m above the valley. ' +
    'At the default threshold, a splat is isolated if no sampled centre is within 26 m.',
  createInputs: ({aspect}) =>
    addSplatSurveyDebris(
      sampleSplatGroupsScene(createSplatSceneData(aspect), {preserveRidge: true})
    ),
  build(builder, data) {
    const uploaded = uploadSplatScene(builder, data);
    const neighbors = addSplatGroupNeighbors(builder, uploaded.scene, data, 26, 64);
    const settings = builder.upload(
      'outlier-settings',
      'float32',
      getGPUSplatOutlierDetectionParameterValues()
    );
    const reasons = builder.allocate('reasons', 'uint32', data.count);
    const mask = builder.allocate('keep-mask', 'uint32', data.count);
    const scores = builder.allocate('scores', 'float32', data.count);
    const rowStatus = builder.allocate('row-status', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'outlier', [
      'flaggedCount',
      'invalidCount',
      'candidateOverflow'
    ]);
    builder.graph.add(
      new GPUSplatOutlierDetection({
        scene: uploaded.scene,
        neighbors,
        criteria: {isolated: true, oversized: true, faint: true},
        parameters: settings.view,
        output: {
          reasons: reasons.view,
          mask: mask.view,
          scores: scores.view,
          rowStatus: rowStatus.view,
          status: status.views
        }
      })
    );

    const points = addSplatMapPoints(builder, 'survey', data, uploaded.positions);
    const classes = builder.allocate('reason-classes', 'uint32', data.count);
    addSplatDisplayKernel(builder, {
      id: 'classify-reason-display',
      count: data.count,
      bindings: {
        reasons: {buffer: reasons, type: 'u32', access: 'read'},
        classes: {buffer: classes, type: 'u32', access: 'read_write'}
      },
      body: `let reason = reasons[reasonsOffset + index];
var category = 3u;
switch reason {
  case 0u: { category = 0xffffffffu; }
  case ${GPU_SPLAT_OUTLIER_REASON_ISOLATED}u: { category = 0u; }
  case ${GPU_SPLAT_OUTLIER_REASON_OVERSIZED}u: { category = 1u; }
  case ${GPU_SPLAT_OUTLIER_REASON_FAINT}u: { category = 2u; }
  default: {}
}
classes[classesOffset + index] = category;`
    });

    // Copy the diagnostics and their settings together so peek cannot mix two submissions.
    const readback = builder.allocate('outlier-readback', 'float32', settings.length + 2);
    addSplatDisplayKernel(builder, {
      id: 'outlier-readback-display',
      count: 1,
      bindings: {
        settings: {buffer: settings, type: 'f32', access: 'read'},
        flaggedCount: {buffer: status.buffers.flaggedCount, type: 'u32', access: 'read'},
        candidateOverflow: {buffer: status.buffers.candidateOverflow, type: 'u32', access: 'read'},
        readback: {buffer: readback, type: 'f32', access: 'read_write'}
      },
      body: `readback[readbackOffset] = f32(flaggedCount[flaggedCountOffset]);
readback[readbackOffset + 1u] = f32(candidateOverflow[candidateOverflowOffset]);
for (var word = 0u; word < ${settings.length}u; word++) {
  readback[readbackOffset + 2u + word] = settings[settingsOffset + word];
}`
    });

    return {
      outputs: {...points, classes, readback},
      update: values => settings.write(getGPUSplatOutlierDetectionParameterValues(values))
    };
  },
  interaction: bindAxes<SplatSceneData, Outputs>(parameters, {
    kind: 'pad',
    hint: 'adjust outlier thresholds',
    x: 'maximumScale',
    y: 'minimumOpacity',
    decorate(values, pointer, {outputs, peek}) {
      const requested = getGPUSplatOutlierDetectionParameterValues(values);
      const result = peek(outputs.readback);
      const verified = result && requested.every((value, word) => value === result[word + 2]);
      const count = verified ? result[0] : '…';
      const loss = verified && result[1] ? ' (candidate loss)' : '';
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          `flaggedCount ${count}${loss} · ` +
          `maximumScale ${values.maximumScale} m · ` +
          `minimumOpacity ${values.minimumOpacity.toFixed(2)}`
      };
    }
  }),
  draw: ({outputs}) => [
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.elevations,
      range: [-160, 420],
      radius: 3.1,
      alpha: 0.8,
      context: true
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.classes,
      range: [0, 3],
      categories: REASON_COLORS,
      fade: true,
      radius: 9.5
    },
    {layer: 'text', ...reasonLegend}
  ]
});
