// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterMaskWarp,
  RASTER_MASK_WARP_COVERAGE
} from '@luma-contributors/analysis/raster-analysis';
import {parseHex} from '../../../previews/palette';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {legend, parameters} from './raster-mask-warp.parameters';

const GRID = {width: 48, height: 32};
const RASTER = {columns: GRID.width, rows: GRID.height};
const PIXEL_COUNT = GRID.width * GRID.height;
const FIRST_INSTANCE = 0xfe123457;
const SECOND_INSTANCE = 7;
const CLASS_COLORS = legend.map(({color}) => parseHex(color));

export default defineOperationRun({
  parameters,
  caption:
    'Move two synthetic instances with supplied flow. The pink occluder stays fixed in the target frame.',
  createInputs() {
    const instances = new Uint32Array(PIXEL_COUNT);
    const visibility = new Uint32Array(PIXEL_COUNT).fill(1);
    // Enlarge the GPU fixture's touching instances, wide ID and target occlusion.
    for (let index = 0; index < PIXEL_COUNT; index++) {
      const column = index % GRID.width;
      const row = Math.floor(index / GRID.width);
      if (row >= 7 && row < 21 && column >= 10 && column < 20) {
        instances[index] = FIRST_INSTANCE;
      }
      if (row >= 12 && row < 24 && column >= 20 && column < 34) {
        instances[index] = SECOND_INSTANCE;
      }
      if (row >= 11 && row < 23 && column >= 26 && column < 30) {
        visibility[index] = 0;
      }
    }
    return {instances, visibility};
  },
  build(builder, inputs) {
    const source = builder.upload('previous-instances', 'uint32', inputs.instances);
    const context = builder.upload(
      'previous-foreground',
      'float32',
      Float32Array.from(inputs.instances, instance => (instance === 0 ? NaN : 1))
    );
    const visibility = builder.upload('target-visibility', 'uint32', inputs.visibility);
    const horizontal = builder.allocate('flow-u', 'float32', PIXEL_COUNT);
    const vertical = builder.allocate('flow-v', 'float32', PIXEL_COUNT);
    const warped = builder.allocate('warped-instances', 'uint32', PIXEL_COUNT);
    const coverage = builder.allocate('coverage', 'uint32', PIXEL_COUNT);
    const validity = builder.allocate('validity', 'uint32', PIXEL_COUNT);
    const display = builder.allocate('display-classes', 'uint32', PIXEL_COUNT);
    builder.graph.add(
      new GPURasterMaskWarp({
        grid: GRID,
        input: {id: source.id, format: 'uint32', storage: {kind: 'buffer', values: source.view}},
        flow: {u: horizontal.view, v: vertical.view},
        visibility: visibility.view,
        sampling: 'nearest',
        output: {values: warped.view, validity: validity.view, coverage: coverage.view}
      })
    );
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'mask-warp-display',
          operation: 'MaskWarpDisplay',
          invocationCount: PIXEL_COUNT,
          bindings: [
            {name: 'warpedIds', view: warped.view, type: 'u32', access: 'read'},
            {name: 'coverageCodes', view: coverage.view, type: 'u32', access: 'read'},
            {name: 'displayCodes', view: display.view, type: 'u32', access: 'read_write'}
          ],
          body: /* wgsl */ `
let cellCoverage = coverageCodes[coverageCodesOffset + index];
let instanceId = warpedIds[warpedIdsOffset + index];
var displayClass = 3u;
if (cellCoverage == ${RASTER_MASK_WARP_COVERAGE.covered}u) {
  displayClass = select(0u, 1u, instanceId == ${FIRST_INSTANCE}u);
  displayClass = select(displayClass, 2u, instanceId == ${SECOND_INSTANCE}u);
} else if (cellCoverage == ${RASTER_MASK_WARP_COVERAGE.occluded}u) {
  displayClass = 4u;
}
displayCodes[displayCodesOffset + index] = displayClass;
`
        })
      ]
    });
    const horizontalValues = new Float32Array(PIXEL_COUNT);
    const verticalValues = new Float32Array(PIXEL_COUNT);
    return {
      outputs: {context, display},
      update(values) {
        horizontal.write(horizontalValues.fill(values['flow.u']));
        vertical.write(verticalValues.fill(values['flow.v']));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'move the masks',
    x: {parameter: 'flow.u', flip: true},
    y: 'flow.v',
    decorate(values, pointer) {
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `flow.u ${values['flow.u']} · flow.v ${values['flow.v']} px`
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'raster', ...RASTER, values: outputs.context, context: true, range: [0, 1]},
    {
      layer: 'raster',
      ...RASTER,
      values: outputs.display,
      ramp: 'categorical',
      range: [0, 4],
      categories: CLASS_COLORS
    }
  ]
});
