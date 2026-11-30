// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatTransform moves the mountain into a new local frame. Muted centres show the original
// footprint. Three landmark links make the rotation and shift visible.

import {
  getGPUSplatTransformParameterValues,
  GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  GPUSplatTransform
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {aimAround, clamp, findParameter, snapToParameter} from '../../interaction';
import {createLegend} from '../../text';
import {addSplatMapPoints} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {
  createSplatSceneData,
  getMapOfWorld,
  getWorldOfMap,
  type SplatSceneData
} from './_lib/scene';
import {
  addSplatTransformLandmarks,
  getSplatTransformLandmarkRows
} from './_lib/splat-transform-support';
import {parameters} from './splat-transform.parameters';

const rotationParameter = findParameter(parameters, 'rotation');
const scaleParameter = findParameter(parameters, 'scale');

type Outputs = {
  original: ReturnType<typeof addSplatMapPoints>;
  transformed: ReturnType<typeof addSplatMapPoints>;
  landmarks: ReturnType<typeof addSplatTransformLandmarks>;
  invalidCount: RunBuffer<'uint32'>;
};

const aim = aimAround<SplatSceneData, Outputs>(parameters, {
  hint: 'turn the scene',
  anchor: ({inputs}) => getWorldOfMap(inputs, 0, 0),
  angle: 'rotation',
  convention: 'math'
});

export default defineOperationRun({
  parameters,
  caption:
    'Lines pair synthetic mountain landmarks. Dot color shows transformed elevation in metres.',
  createInputs: ({aspect}) => createSplatSceneData(aspect),
  build(builder, data) {
    const source = uploadSplatScene(builder, data);
    const settings = builder.allocate(
      'similarity',
      'float32',
      GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH
    );
    const positions = builder.allocate('transformed-centres', 'float32x3', data.count);
    const scales = builder.allocate('transformed-scales', 'float32x3', data.count);
    const rotations = builder.allocate('transformed-rotations', 'float32x4', data.count);
    const status = allocateSplatStatus(builder, 'transform', ['invalidCount']);
    builder.graph.add(
      new GPUSplatTransform({
        scene: source.scene,
        parameters: settings.view,
        output: {
          positions: positions.view,
          scales: scales.view,
          rotations: rotations.view,
          status: status.views
        }
      })
    );
    const original = addSplatMapPoints(builder, 'original', data, source.positions);
    const transformed = addSplatMapPoints(builder, 'transformed', data, positions);
    const landmarks = addSplatTransformLandmarks(
      builder,
      getSplatTransformLandmarkRows(data),
      original.positions,
      transformed.positions
    );
    return {
      outputs: {original, transformed, landmarks, ...status.buffers},
      update: current => {
        const halfAngle = (current.rotation * Math.PI) / 360;
        settings.write(
          getGPUSplatTransformParameterValues({
            rotation: [Math.cos(halfAngle), 0, 0, Math.sin(halfAngle)],
            scale: current.scale,
            translation: [current.translation, 0, 0]
          })
        );
      }
    };
  },
  interaction: {
    ...aim,
    rest({inputs, toUnit}) {
      const {min, max, default: defaultScale} = scaleParameter;
      const reach = Math.hypot(inputs.extent.halfEast, inputs.extent.halfNorth);
      const distance = (reach * (defaultScale - min)) / (max - min);
      const angle = (rotationParameter.default * Math.PI) / 180;
      return toUnit(getWorldOfMap(inputs, distance * Math.cos(angle), distance * Math.sin(angle)));
    },
    resolve(pointer, state) {
      const result = aim.resolve(pointer, state);
      const {inputs} = state;
      const {min, max} = scaleParameter;
      const reach = Math.hypot(inputs.extent.halfEast, inputs.extent.halfNorth);
      const [east, north] = getMapOfWorld(inputs, pointer.x, pointer.y);
      const fraction = clamp(Math.hypot(east, north) / reach, 0, 1);
      const scale = snapToParameter(scaleParameter, min + fraction * (max - min));
      const rotation = result.values?.rotation ?? state.values.rotation;
      const invalidCount = state.peek(state.outputs.invalidCount)?.[0];
      const invalid = invalidCount ? ` (${invalidCount} invalid)` : '';
      return {
        ...result,
        values: {...result.values, scale},
        readout: `rotation ${rotation}°${invalid} · scale ${scale.toFixed(2)}×`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.original.positions,
      values: outputs.original.elevations,
      range: [-120, 430],
      alpha: 0.65,
      radius: 1.5
    },
    {
      layer: 'dots',
      positions: outputs.transformed.positions,
      values: outputs.transformed.elevations,
      range: [-180, 320],
      radius: 2.4
    },
    {layer: 'lines', segments: outputs.landmarks.links, color: [...theme.ink, 0.65], radius: 1},
    {
      layer: 'dots',
      positions: outputs.landmarks.starts,
      color: [...theme.ink, 1],
      radius: 4.5
    },
    {
      layer: 'dots',
      positions: outputs.landmarks.ends,
      color: [...theme.categories[3], 1],
      radius: 5.5
    },
    {
      layer: 'text',
      ...createLegend({
        entries: [
          {label: 'Source landmark', swatch: theme.ink},
          {label: 'Moved landmark', swatch: theme.categories[3]}
        ]
      })
    }
  ]
});
