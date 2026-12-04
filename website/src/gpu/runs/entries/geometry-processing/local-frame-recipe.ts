// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  addLocalFrameRecipe,
  GPUAffineTransform,
  GPU_AFFINE_TRANSFORM_PARAMETER_LENGTH,
  getGPUAffineTransformParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './local-frame-recipe.parameters';

const EXTENT = [179, 19, -179, 21] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['objective', 'planarBounds'],
  caption: 'A synthetic dateline grid is scaled in frame metres and mapped back to degrees.',
  createInputs({world}) {
    // Start with the headless dateline rows, then sample the interior on both sides of the seam.
    const degrees = [179.25, 19.5, -179.5, 20.75, 180, 20, -180, 20, 178.9, 20, -179.1, 20.8];
    for (let row = -3; row <= 3; row++) {
      for (let column = -4; column <= 4; column++) {
        const longitude = 180 + column * 0.21;
        degrees.push(longitude > 180 ? longitude - 360 : longitude, 20 + row * 0.26);
      }
    }
    const displayScale = Math.min(0.38, world.width / 2.65);
    const toWorld = (longitude: number, latitude: number): [number, number] => [
      world.width / 2 + (longitude - 180) * displayScale,
      0.5 + (latitude - 20) * displayScale
    ];
    const inputPoints: number[] = [];
    for (let word = 0; word < degrees.length; word += 2) {
      const longitude = degrees[word];
      inputPoints.push(...toWorld(longitude < 0 ? longitude + 360 : longitude, degrees[word + 1]));
    }
    return {
      degrees: Float32Array.from(degrees),
      mask: Uint32Array.from({length: degrees.length / 2}, (_, row) => Number(row !== 4)),
      inputPoints: Float32Array.from(inputPoints),
      pointIndex: createPointIndex(inputPoints),
      toWorld,
      selectedRow: -1
    };
  },
  build(builder, inputs, values) {
    const positions = builder.upload('longitude-latitude', 'float32x2', inputs.degrees);
    const mask = builder.upload('source-mask', 'uint32', inputs.mask);
    const inputPoints = builder.upload('input-points', 'float32x2', inputs.inputPoints);
    const result = builder.allocate('inverse-positions', 'float32x4', positions.length);
    const validity = builder.allocate('inverse-validity', 'uint32', positions.length);
    const affineParameters = builder.own(
      new GPUParameterBuffer(builder.device, {
        id: 'affine-parameters',
        format: 'float32',
        length: GPU_AFFINE_TRANSFORM_PARAMETER_LENGTH,
        values: getGPUAffineTransformParameterValues({scale: [0.5, 0.75], translate: [120, -80]})
      })
    );
    const halfSide = values.planarBounds * 1000;
    const recipe = builder.own(
      addLocalFrameRecipe(builder.graph, {
        objective: values.objective === 0 ? 'distance' : 'area',
        extent: EXTENT,
        positions: positions.view,
        mask: mask.view,
        planarBounds: [-halfSide, -halfSide, halfSide, halfSide],
        output: {positions: result.view, validity: validity.view},
        createPlanarStage: ({id, positions: projected, spatialContext, output}, stageGraph) => ({
          contributor: new GPUAffineTransform({
            id,
            geometryType: 'points',
            spatialContext,
            positions: projected,
            output,
            parameters: affineParameters.importToGraph(stageGraph)
          })
        })
      })
    );
    return {outputs: {inputPoints, result, validity, scaleBound: recipe.scaleBound}};
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [positionBytes, validityBytes] = await Promise.all([
      read(outputs.result),
      read(outputs.validity)
    ]);
    const words = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      outputs.result.length * 4
    );
    const validity = new Uint32Array(
      validityBytes.buffer,
      validityBytes.byteOffset,
      outputs.validity.length
    );
    const positions: number[] = [];
    const coordinates = Array.from(validity, (valid, row) => {
      if (!valid) return null;
      const word = row * 4;
      const longitude = words[word] + words[word + 1];
      const latitude = words[word + 2] + words[word + 3];
      positions.push(...inputs.toWorld(longitude, latitude));
      return {longitude, latitude};
    });
    return {
      coordinates,
      points: upload('valid-inverse-points', 'float32x2', Float32Array.from(positions))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a row',
    rest: [0.5, 0.5],
    resolveAfterRun: true,
    resolve(pointer, {inputs, outputs, extra}) {
      const row = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.selectedRow);
      inputs.selectedRow = row;
      const at: [number, number] = [inputs.inputPoints[2 * row], inputs.inputPoints[2 * row + 1]];
      const result = extra?.coordinates[row];
      const {scaleBound} = outputs;
      const frame = scaleBound.objective === 'distance' ? 'AEQD' : 'LAEA';
      return {
        glyphs: result
          ? [
              {shape: 'line', from: at, to: inputs.toWorld(result.longitude, result.latitude)},
              {shape: 'dot', at}
            ]
          : [{shape: 'crosshair', at}],
        readout: result
          ? `${frame} · ${result.longitude.toFixed(3)}°, ${result.latitude.toFixed(3)}°`
          : `${frame} · ${extra ? 'rejected row' : 'projecting'}`
      };
    }
  },
  draw: ({outputs, extra, values}) => [
    {layer: 'dots', context: true, positions: outputs.inputPoints, radius: 2.5, alpha: 0.4},
    ...(extra
      ? [
          {
            layer: 'dots' as const,
            positions: extra.points,
            radius: 3,
            color: values.objective === 0 ? [0.24, 0.65, 0.86, 1] : [0.76, 0.47, 0.24, 1]
          } satisfies import('../../define-run').DotsRunLayer
        ]
      : [])
  ]
});
