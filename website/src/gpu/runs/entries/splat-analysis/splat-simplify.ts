// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatSimplify fits one Gaussian to eligible rows sharing a voxel and, optionally, a class.
// The camera shows the original centres to the left of the swipe and the compact result to the
// right. A shared class palette lets the reader follow the forest, shore and rock boundaries.

import {
  getGPUSplatCameraParameterValues,
  getGPUSplatSimplifyParameterValues,
  GPUSplatSimplify
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {findParameter} from '../../interaction';
import {createLegend} from '../../text';
import {addSplatViewPoints} from './_lib/display';
import {getSplatImageSize, getSplatOrbitCamera, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData, SPLAT_CLASS_NAMES, type SplatSceneData} from './_lib/scene';
import {
  allocateSplatFitOutput,
  getSplatFitGrid,
  getSplatFitReadout,
  MAXIMUM_ROWS_PER_FIT
} from './_lib/splat-voxel-merge-support';
import {parameters} from './splat-simplify.parameters';

const CELL_SIZE = findParameter(parameters, 'key.voxel.cellSize');
const LEGEND = createLegend({
  entries: SPLAT_CLASS_NAMES.map((label, index) => ({label, swatch: index}))
});

// Inputs-only layers with values are muted by the renderer. Group the original positions
// for display so they can use one solid class colour per context layer.
function getSourceClassPositions(data: SplatSceneData) {
  const classPositions = SPLAT_CLASS_NAMES.map(() => [] as number[]);
  for (let row = 0; row < data.count; row++) {
    const offset = row * 3;
    classPositions[data.semanticIds[row]].push(
      data.positions[offset],
      data.positions[offset + 1],
      data.positions[offset + 2]
    );
  }
  return classPositions.flatMap((positions, classIndex) =>
    positions.length ? [{classIndex, positions: Float32Array.from(positions)}] : []
  );
}

export default defineOperationRun({
  parameters,
  caption:
    'Swipe from original to simplified centres in a synthetic mountain survey. Colours mark ' +
    'the same classes on both sides. The class key keeps classes separate within each voxel. ' +
    'With the key off, a mixed fit inherits its heaviest source’s class. Fits above ' +
    'maximumMergedScale pass through as original rows. “Approx.” flags fit diagnostics.',
  createInputs: ({aspect, world}) => {
    const data = createSplatSceneData(aspect);
    return {
      data,
      sourceClasses: getSourceClassPositions(data),
      size: getSplatImageSize(aspect),
      world
    };
  },
  build(builder, {data, sourceClasses, size, world}, values) {
    const source = uploadSplatScene(builder, data);
    const fit = allocateSplatFitOutput(builder, 'simplified', data.count);
    const voxel = getSplatFitGrid(data, values['key.voxel.cellSize'], CELL_SIZE.min);
    const settings = builder.upload(
      'simplify-settings',
      'float32',
      getGPUSplatSimplifyParameterValues({maximumMergedScale: values.maximumMergedScale}, voxel)
    );
    builder.graph.add(
      new GPUSplatSimplify({
        scene: source.scene,
        key: {voxel, semanticClass: values['key.semanticClass'] === 1},
        parameters: settings.view,
        outputCapacity: data.count,
        maximumRowsPerGroup: MAXIMUM_ROWS_PER_FIT,
        output: fit.views
      })
    );
    const camera = builder.upload(
      'view-camera',
      'float32',
      getGPUSplatCameraParameterValues(getSplatOrbitCamera(data, size))
    );
    const projectedSourceClasses = sourceClasses.map(({classIndex, positions}) => {
      const id = `source-class-${classIndex}`;
      const centres = builder.upload(`${id}-centres`, 'float32x3', positions);
      const projected = addSplatViewPoints(builder, id, centres, camera, size, world);
      return {classIndex, positions: projected.positions};
    });
    return {
      outputs: {
        sourceClasses: projectedSourceClasses,
        simplified: addSplatViewPoints(
          builder,
          'simplified-image',
          fit.positions,
          camera,
          size,
          world,
          fit.mask
        ).positions,
        classes: fit.semanticIds,
        status: fit.status
      },
      update: current =>
        settings.write(
          getGPUSplatSimplifyParameterValues(
            {maximumMergedScale: current.maximumMergedScale},
            {...voxel, cellSize: current['key.voxel.cellSize']}
          )
        )
    };
  },
  rebuildOn: ['key.semanticClass'],
  buildCache: 2,
  interaction: {
    kind: 'swipe',
    hint: 'swipe to compare',
    rest: [0.4, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const {count, diagnostic} = getSplatFitReadout(outputs.status, peek);
      const sourceCount = inputs.data.count.toLocaleString('en-US');
      return {
        curtain: pointer.x,
        glyphs: [{shape: 'curtain', x: pointer.x}],
        readout: `${sourceCount} → ${count} rows${diagnostic}`
      };
    }
  },
  draw: ({outputs, interaction, world, theme}) => {
    const curtain = interaction.curtain ?? world.width * 0.4;
    return [
      ...outputs.sourceClasses.map(({classIndex, positions}) => ({
        layer: 'dots' as const,
        context: true,
        positions,
        color: [...theme.categories[classIndex], 0.82] as const,
        radius: 1.9,
        clip: {side: 'left' as const, x: curtain}
      })),
      {
        layer: 'dots',
        positions: outputs.simplified,
        values: outputs.classes,
        categories: theme.categories,
        range: [0, SPLAT_CLASS_NAMES.length - 1],
        radius: 2.8,
        clip: {side: 'right', x: curtain}
      },
      {layer: 'text', ...LEGEND}
    ];
  }
});
