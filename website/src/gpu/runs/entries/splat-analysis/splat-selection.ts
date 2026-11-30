// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatSelection keeps centres in a movable box and within an opacity range. The operation's
// mask reveals their land-cover classes above a muted map of every source centre.

import {
  getGPUSplatSelectionParameterValues,
  GPU_SPLAT_SELECTION_PARAMETER_LENGTH,
  GPUSplatSelection
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatMapPoints} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {
  createSplatSceneData,
  getMapOfWorld,
  getMetresPerWorldUnit,
  getWorldOfMap,
  SPLAT_CLASS,
  SPLAT_CLASS_COLORS,
  SPLAT_CLASS_NAMES,
  type SplatPosition
} from './_lib/scene';
import {parameters} from './splat-selection.parameters';

const CRITERIA = {box: true, opacityRange: true};
const CLASS_COLORS = SPLAT_CLASS_COLORS.map<SplatPosition>((color, index) =>
  index === SPLAT_CLASS.snow ? [0.56, 0.72, 0.82] : color
);
const CLASS_LEGEND = createLegend({
  title: 'Source land cover',
  entries: SPLAT_CLASS_NAMES.map((label, index) => ({label, swatch: CLASS_COLORS[index]}))
});

export default defineOperationRun({
  parameters,
  caption: 'Move the full-height box on the synthetic survey. opacityRange sets the opacity floor.',
  createInputs: ({aspect}) => ({
    data: createSplatSceneData(aspect),
    center: [0, 0] as [number, number]
  }),
  build(builder, {data, center}) {
    const source = uploadSplatScene(builder, data);
    const settings = builder.allocate('selection', 'uint32', GPU_SPLAT_SELECTION_PARAMETER_LENGTH);
    const mask = builder.allocate('keep-mask', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'selection', ['keptCount', 'invalidCount']);
    builder.graph.add(
      new GPUSplatSelection({
        scene: source.scene,
        criteria: CRITERIA,
        parameters: settings.view,
        output: {mask: mask.view, status: status.views}
      })
    );
    const original = addSplatMapPoints(builder, 'original', data, source.positions);
    const selected = addSplatMapPoints(builder, 'selected', data, source.positions, mask);
    const {bottom, top} = data.extent;
    return {
      outputs: {original, selected, classes: source.semanticIds, ...status.buffers},
      update: current =>
        settings.write(
          getGPUSplatSelectionParameterValues(CRITERIA, {
            box: {
              center: [center[0], center[1], (top + bottom) / 2],
              halfSizes: [current.halfSizes, current.halfSizes, (top - bottom) / 2],
              rotation: [1, 0, 0, 0]
            },
            opacityRange: [current.opacityRange, 1]
          })
        )
    };
  },
  interaction: {
    kind: 'window',
    hint: 'move the box',
    rest: ({inputs, toUnit}) => toUnit(getWorldOfMap(inputs.data, 0, 0)),
    resolve(pointer, {inputs: {data, center}, outputs, values, peek}) {
      const [east, north] = getMapOfWorld(data, pointer.x, pointer.y).map(Math.round);
      const moved = center[0] !== east || center[1] !== north;
      center[0] = east;
      center[1] = north;
      const at = getWorldOfMap(data, east, north);
      const {halfSizes, opacityRange} = values;
      const halfSize = halfSizes / getMetresPerWorldUnit(data);
      const keptCount = peek(outputs.keptCount)?.[0];
      const invalidCount = peek(outputs.invalidCount)?.[0];
      const invalid = invalidCount ? ` (${invalidCount} invalid)` : '';
      const readout = `keptCount ${keptCount ?? '…'}${invalid} · halfSizes ${halfSizes} m E/N`;
      return {
        rerun: moved,
        glyphs: [
          {
            shape: 'box',
            minimum: [at[0] - halfSize, at[1] - halfSize],
            maximum: [at[0] + halfSize, at[1] + halfSize]
          },
          {shape: 'crosshair', at, size: 5}
        ],
        readout: `${readout} · opacityRange [${opacityRange}, 1]`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.original.positions,
      values: outputs.original.elevations,
      range: [-120, 420],
      alpha: 0.65,
      radius: 1.65
    },
    {
      layer: 'dots',
      positions: outputs.selected.positions,
      values: outputs.classes,
      categories: CLASS_COLORS,
      range: [0, SPLAT_CLASS_NAMES.length - 1],
      radius: 2.7
    },
    {layer: 'text', ...CLASS_LEGEND}
  ]
});
