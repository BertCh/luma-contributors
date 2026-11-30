// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Both sides show the same mountain in perspective. Each retained Gaussian contributes one
// centre on the left and its sampled points, coloured by source class, on the right.

import {
  getGPUSplatCameraParameterValues,
  getGPUSplatToPointCloudParameterValues,
  GPUSplatToPointCloud
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {createLegend} from '../../text';
import {addSplatViewPoints} from './_lib/display';
import {
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {addSplatSampleClasses, createSplatSamplingMask} from './_lib/splat-to-point-cloud-support';
import {OPACITY_THRESHOLDS, parameters} from './splat-to-point-cloud.parameters';

// In SPLAT_CLASS order: water, meadow, forest, rock, snow, building, mast.
const CLASS_COLORS = [
  [0.16, 0.51, 0.76],
  [0.6, 0.56, 0.25],
  [0.15, 0.54, 0.34],
  [0.48, 0.43, 0.41],
  [0.52, 0.65, 0.78],
  [0.84, 0.34, 0.2],
  [0.78, 0.28, 0.5]
] as const;
const SAMPLE_LEGEND = createLegend({
  title: 'Samples',
  entries: ['Lake', 'Meadow', 'Crowns', 'Rock', 'Snow', 'Huts', 'Mast'].map((label, index) => ({
    label,
    swatch: CLASS_COLORS[index]
  }))
});
// Start the swipe far enough left to leave the summit mast and huts on the sample side.
const CURTAIN_REST = 0.37;

export default defineOperationRun({
  parameters,
  caption:
    'Swipe across the synthetic mountain from centres to samples coloured by source class. ' +
    'The mask keeps every other ground row and column and all other splats.',
  createInputs({aspect, world}) {
    const data = createSplatSceneData(aspect);
    const size = getSplatImageSize(aspect);
    const camera = getSplatOrbitCamera(data, size, {
      bearing: 193,
      elevation: 32,
      distance: data.extent.halfNorth * 3.6
    });
    return {data, size, world, camera, ...createSplatSamplingMask(data)};
  },
  build(builder, {data, size, world, camera, mask, selectedCount}, {samplesPerSplat}) {
    const uploaded = uploadSplatScene(builder, data);
    const sceneMask = builder.upload('sample-scene-mask', 'uint32', mask);
    const cameraParameters = builder.upload(
      'sample-camera',
      'float32',
      getGPUSplatCameraParameterValues(camera)
    );
    const capacity = selectedCount * samplesPerSplat;
    const positions = builder.allocate('sample-positions', 'float32x3', capacity);
    const sourceRows = builder.allocate('sample-source-rows', 'uint32', capacity);
    const validity = builder.allocate('sample-validity', 'uint32', capacity);
    const settings = builder.upload(
      'sample-settings',
      'uint32',
      getGPUSplatToPointCloudParameterValues()
    );
    const status = allocateSplatStatus(builder, 'sample', [
      'count',
      'requiredCount',
      'overflow',
      'invalidCount',
      'approximation'
    ]);
    builder.graph.add(
      new GPUSplatToPointCloud({
        scene: {...uploaded.scene, mask: sceneMask.view},
        samplesPerSplat,
        compact: true,
        parameters: settings.view,
        output: {
          positions: positions.view,
          sourceRows: sourceRows.view,
          validity: validity.view,
          status: status.views
        }
      })
    );
    const centres = addSplatViewPoints(
      builder,
      'centre-view',
      uploaded.positions,
      cameraParameters,
      size,
      world,
      sceneMask
    );
    const samples = addSplatViewPoints(
      builder,
      'sample-view',
      positions,
      cameraParameters,
      size,
      world,
      validity
    );
    return {
      outputs: {
        centres: centres.positions,
        samples: samples.positions,
        classes: addSplatSampleClasses(builder, sourceRows, uploaded.semanticIds),
        status: status.buffers
      },
      update: ({seed, maximumSigma, minimumOpacity}) =>
        settings.write(
          getGPUSplatToPointCloudParameterValues({
            seed,
            maximumSigma,
            minimumOpacity: OPACITY_THRESHOLDS[minimumOpacity] ?? OPACITY_THRESHOLDS[0]
          })
        )
    };
  },
  rebuildOn: ['samplesPerSplat'],
  interaction: {
    kind: 'swipe',
    hint: 'compare the samples',
    rest: [CURTAIN_REST, 0.5],
    resolve(pointer, {outputs, values, world, peek}) {
      const curtain = clamp(pointer.x, world.width * 0.12, world.width * 0.88);
      const count = peek(outputs.status.count)?.[0] ?? '…';
      const overflow = peek(outputs.status.overflow)?.[0];
      const approximation = peek(outputs.status.approximation)?.[0];
      const invalidCount = peek(outputs.status.invalidCount)?.[0];
      const loss = `${overflow ? 'Overflow · ' : ''}${approximation ? 'Centre fallback · ' : ''}`;
      const invalid = invalidCount ? ` · ${invalidCount} invalid splats` : '';
      return {
        curtain,
        glyphs: [{shape: 'curtain', x: curtain}],
        readout: `${loss}samplesPerSplat ${values.samplesPerSplat} · ${count} pts${invalid}`
      };
    }
  },
  draw: ({outputs, interaction, world, theme}) => {
    const curtain = interaction.curtain ?? world.width * CURTAIN_REST;
    return [
      {
        layer: 'dots',
        positions: outputs.centres,
        context: true,
        clip: {side: 'left', x: curtain},
        color: [...theme.muted, 0.8],
        radius: 1.9
      },
      {
        layer: 'dots',
        positions: outputs.samples,
        values: outputs.classes,
        ramp: 'categorical',
        range: [0, CLASS_COLORS.length - 1],
        categories: CLASS_COLORS,
        clip: {side: 'right', x: curtain},
        radius: 2.1
      },
      {
        layer: 'text',
        labels: [{text: 'Centres', space: 'canvas', at: [0, 0], offset: [8, -10], anchor: 'left'}]
      },
      {layer: 'text', ...SAMPLE_LEGEND}
    ];
  }
});
