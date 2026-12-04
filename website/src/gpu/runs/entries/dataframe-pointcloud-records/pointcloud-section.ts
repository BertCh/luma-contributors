// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudSectionParameterValues,
  GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH,
  GPUPointCloudSection
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunLayer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './pointcloud-section.parameters';

const PROFILE_RECTANGLE = [0.49, 0.29, 0.95, 0.86] as const;
const CHAINAGE_RANGE = [0, 8] as const;
const ELEVATION_RANGE = [-10, 115] as const;

function getPlanFrame(world: {width: number; height: number}) {
  const scale = Math.min(0.36 * world.width, 0.65 * world.height) / 7;
  return {scale, originX: 0.2 * world.width - 2 * scale, originY: 0.52 * world.height - 2 * scale};
}

export default defineOperationRun({
  parameters,
  caption: 'Widen the slab around the bent alignment to add points to the elevation profile.',
  createInputs({random, world}) {
    const alignment = Float32Array.of(0, 0, 0, 0, 4, 0, 4, 0, 4, 4);
    // The bent-slab fixture supplies a tie, outside points and inclusive boundary cases.
    const samples = [
      [4.5, 3, 90],
      [3.25, 0.75, -3],
      [2, -1, 42],
      [2, -1.125, 99],
      [-0.5, 0.25, 4],
      [4, 4.5, 5],
      [4.375, -0.5, 60],
      [4.75, -0.75, 61],
      [4, 0, 3],
      [2, 0, 100],
      [4, 2, 104],
      [-1, 0, 106]
    ].flat();
    for (let row = 0; row < 42; row++) {
      const station = (4 * row) / 41;
      const crossTrack = 3 * (random() - 0.5);
      samples.push(station, crossTrack, 18 + 10 * station + 10 * crossTrack + 6 * random());
      samples.push(4 + crossTrack, station, 54 + 9 * station + 12 * crossTrack + 6 * random());
    }
    const positions = Float32Array.from(samples);
    const pointCount = positions.length / 3;
    const mask = Uint32Array.from({length: pointCount}, (_, row) => Number(row % 3 !== 0));
    const unmasked = new Uint32Array(pointCount).fill(1);
    const {scale, originX, originY} = getPlanFrame(world);
    const planPositions = new Float32Array(pointCount * 2);
    for (let row = 0; row < pointCount; row++) {
      planPositions[2 * row] = originX + scale * positions[3 * row];
      planPositions[2 * row + 1] = originY + scale * positions[3 * row + 1];
    }
    const planSegments = Float32Array.of(
      originX,
      originY,
      originX + 4 * scale,
      originY,
      originX + 4 * scale,
      originY,
      originX + 4 * scale,
      originY + 4 * scale
    );
    return {alignment, positions, pointCount, mask, unmasked, planPositions, planSegments};
  },
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x3', inputs.positions);
    const alignment = builder.upload('alignment', 'float32x2', inputs.alignment);
    const mask = builder.allocate('mask', 'uint32', inputs.pointCount);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH
    );
    const ids = builder.allocate('source-rows', 'uint32', inputs.pointCount);
    const chainage = builder.allocate('chainage', 'float32', inputs.pointCount);
    const signedOffsets = builder.allocate('signed-offsets', 'float32', inputs.pointCount);
    const elevations = builder.allocate('elevations', 'float32', inputs.pointCount);
    const count = builder.allocate('count', 'uint32', 1);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUPointCloudSection({
        positions: positions.view,
        alignment: alignment.view,
        mask: mask.view,
        parameters: settings.view,
        candidateCapacity: inputs.pointCount * (alignment.length - 1),
        output: {
          ids: ids.view,
          chainage: chainage.view,
          signedOffsets: signedOffsets.view,
          elevations: elevations.view,
          validity: statusWord('validity'),
          status: {
            count: count.view,
            requiredCount: statusWord('required-count'),
            overflow: statusWord('overflow'),
            candidateOverflow: statusWord('candidate-overflow'),
            complete: statusWord('complete')
          }
        }
      })
    );
    return {
      outputs: {
        ids,
        chainage,
        elevations,
        count,
        planPositions: builder.upload('plan-points', 'float32x2', inputs.planPositions),
        planSegments: builder.upload('plan-alignment', 'float32x4', inputs.planSegments)
      },
      update(values) {
        settings.write(getGPUPointCloudSectionParameterValues({halfWidth: values.halfWidth}));
        mask.write(values.mask === 1 ? inputs.mask : inputs.unmasked);
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [countBytes, idBytes, chainageBytes, elevationBytes] = await Promise.all([
      read(outputs.count),
      read(outputs.ids),
      read(outputs.chainage),
      read(outputs.elevations)
    ]);
    const count = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1)[0];
    if (count === 0) return null;
    // Draw only the live prefix. Source IDs select plan coordinates for display.
    const ids = new Uint32Array(idBytes.buffer, idBytes.byteOffset, count);
    const selected = new Float32Array(count * 2);
    for (let row = 0; row < count; row++) {
      const sourceRow = ids[row];
      selected[2 * row] = inputs.planPositions[2 * sourceRow];
      selected[2 * row + 1] = inputs.planPositions[2 * sourceRow + 1];
    }
    const chainage = new Float32Array(chainageBytes.buffer, chainageBytes.byteOffset, count);
    const elevations = new Float32Array(elevationBytes.buffer, elevationBytes.byteOffset, count);
    return {
      selected: upload('selected-plan-points', 'float32x2', selected),
      chainage: upload('section-chainage', 'float32', chainage),
      elevations: upload('section-elevations', 'float32', elevations)
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'reach',
    hint: 'widen the slab',
    x: 'halfWidth',
    decorate({halfWidth}, _pointer, {world}) {
      const {scale, originX, originY} = getPlanFrame(world);
      const centerX = originX + 2 * scale;
      return {
        glyphs: [
          {
            shape: 'line',
            from: [centerX, originY - halfWidth * scale],
            to: [centerX, originY + halfWidth * scale]
          }
        ]
      };
    }
  }),
  draw: ({outputs, extra, world, theme}) => {
    const color = [...theme.categories[0], 1] as const;
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, PROFILE_RECTANGLE),
      x: {range: CHAINAGE_RANGE, ticks: [0, 4, 8], title: 'chainage (m)'},
      y: {range: ELEVATION_RANGE, ticks: [0, 50, 100], title: 'elevation (m)'}
    });
    const layers: RunLayer[] = [
      {layer: 'dots', positions: outputs.planPositions, context: true, radius: 2},
      {layer: 'lines', segments: outputs.planSegments, context: true},
      {layer: 'text', ...axes.grid}
    ];
    if (extra) {
      layers.push(
        {layer: 'dots', positions: extra.selected, color, radius: 2.5},
        {
          layer: 'chart',
          kind: 'scatter',
          xValues: extra.chainage,
          values: extra.elevations,
          rectangle: PROFILE_RECTANGLE,
          xRange: CHAINAGE_RANGE,
          range: ELEVATION_RANGE,
          color,
          radius: 3
        }
      );
    }
    layers.push({layer: 'text', labels: axes.labels, rules: axes.rules});
    return layers;
  }
});
