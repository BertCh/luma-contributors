// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatFeatureLiftingParameterValues,
  GPUSplatFeatureLifting,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {addSplatDisplayKernel, addSplatMapPoints} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatMapCamera,
  getSplatMapGrid,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData, getMapOfWorld, getWorldOfMap} from './_lib/scene';
import {parameters} from './splat-feature-lifting.parameters';

function writeLogits(
  logits: Float32Array,
  grid: GPUSplatRasterGrid,
  center: readonly [number, number],
  eastRadius: number,
  northRadius: number
): void {
  for (let row = 0; row < grid.height; row++) {
    const north = (grid.northEdge - (row + 0.5) * grid.cellSize - center[1]) / northRadius;
    for (let column = 0; column < grid.width; column++) {
      const east = (grid.westEdge + (column + 0.5) * grid.cellSize - center[0]) / eastRadius;
      logits[row * grid.width + column] = 1 - Math.hypot(east, north);
    }
  }
}

export default defineOperationRun({
  parameters,
  caption:
    'Two synthetic camera masks vote on each splat. Brighter dots show stronger foreground agreement.',
  createInputs: ({aspect}) => ({
    data: createSplatSceneData(aspect),
    center: [0, 0] as [number, number]
  }),
  build(builder, {data, center}) {
    const {scene, positions} = uploadSplatScene(builder, data);
    const grid = getSplatMapGrid(data, 80);
    const views = [0, 0.5].map((offset, index) => {
      const crop = {...grid, westEdge: grid.westEdge + offset * grid.cellSize};
      const frame = addSplatFrame(builder, {
        id: `mask-camera-${index}`,
        scene,
        cameraKind: 'orthographic',
        ...crop
      });
      frame.writeCamera(getSplatMapCamera(data, crop));
      const pixels = new Float32Array(crop.width * crop.height);
      const logits = builder.upload(`mask-logits-${index}`, 'float32', pixels);
      return {frame: frame.port, values: logits.view, crop, pixels, logits};
    });
    const settings = builder.upload(
      'lifting-settings',
      'float32',
      getGPUSplatFeatureLiftingParameterValues()
    );
    const scores = builder.allocate('mask-vote', 'float32', data.count);
    const labels = builder.allocate('mask-label', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'lifting', [
      'candidateOverflow',
      'precisionCullCount',
      'inputIncomplete',
      'complete',
      'approximation'
    ]);
    builder.graph.add(
      new GPUSplatFeatureLifting({
        mode: 'mask',
        views: views.map(({frame, values}) => ({frame, values})),
        parameters: settings.view,
        output: {
          weightSum: builder.allocate('weight-sum', 'float32', data.count).view,
          scores: scores.view,
          labels: labels.view,
          validity: builder.allocate('vote-validity', 'uint32', data.count).view,
          status: status.views
        }
      })
    );
    const foreground = builder.allocate('foreground-agreement', 'float32', data.count);
    addSplatDisplayKernel(builder, {
      id: 'display-foreground',
      count: data.count,
      bindings: {
        scores: {buffer: scores, type: 'f32', access: 'read'},
        labels: {buffer: labels, type: 'u32', access: 'read'},
        foreground: {buffer: foreground, type: 'f32', access: 'read_write'}
      },
      body: `foreground[foregroundOffset + index] =
  select(0.0, scores[scoresOffset + index], labels[labelsOffset + index] == 1u);`
    });
    const map = addSplatMapPoints(builder, 'scene-map', data, positions);
    return {
      outputs: {map, foreground, complete: status.buffers.complete},
      update({minimumMaskVote, maskLogitThreshold}) {
        views.forEach(({crop, pixels, logits}, index) => {
          // The two illustrative masks use differently shaped ellipses on their own pixel grids.
          writeLogits(pixels, crop, center, index === 0 ? 180 : 115, index === 0 ? 115 : 180);
          logits.write(pixels);
        });
        settings.write(
          getGPUSplatFeatureLiftingParameterValues({minimumMaskVote, maskLogitThreshold})
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the masks',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs: {data, center}, outputs, values, peek}) {
      const [east, north] = getMapOfWorld(data, pointer.x, pointer.y).map(
        coordinate => Math.round(coordinate / 12) * 12
      );
      const rerun = center[0] !== east || center[1] !== north;
      center[0] = east;
      center[1] = north;
      const complete = peek(outputs.complete)?.[0];
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: getWorldOfMap(data, east, north)}],
        readout: `Mask (${east}, ${north}) m${complete === 0 ? ' · partial' : ''} · minimumMaskVote ${values.minimumMaskVote.toFixed(2)}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.map.positions, radius: 1.5, alpha: 0.55},
    {
      layer: 'dots',
      positions: outputs.map.positions,
      values: outputs.foreground,
      range: [0, 1],
      fade: true,
      radius: 2.5
    }
  ]
});
