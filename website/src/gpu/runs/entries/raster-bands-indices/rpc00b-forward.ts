// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURPC00BParameterValues,
  GPURPC00BForward,
  GPU_RPC00B_PARAMETER_LENGTH,
  type RPC00BModel
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './rpc00b-forward.parameters';

const SIDE = 11;
const POINT_COUNT = SIDE * SIDE;
const IMAGE_ORIGIN = [40000, 40000] as const;

function coefficients(terms: Readonly<Record<number, number>>): number[] {
  return Array.from({length: 20}, (_, termIndex) => terms[termIndex] ?? 0);
}

// The synthetic pinhole in the headless fixture, sampled on a sloping ground grid.
const MODEL: RPC00BModel = {
  groundOffset: [-120, 35, 512],
  groundScale: [1 / 8, 1 / 4, 128],
  imageOffset: [20000 + 1 / 2048, 20000 + 3 / 4096],
  imageScale: [40000, 40000],
  lineNumerator: coefficients({0: 1 / 2, 2: 1 / 8192, 3: -1 / 8}),
  lineDenominator: coefficients({0: 1, 3: -1 / 4}),
  sampleNumerator: coefficients({0: 1 / 2, 1: -1 / 4096, 3: -1 / 8}),
  sampleDenominator: coefficients({0: 1, 3: -1 / 4})
};

export default defineOperationRun({
  parameters,
  caption: 'Synthetic pinhole near pixel 40,000. Ground at left, tile-local image at right.',
  createInputs({world}) {
    const positions = new Float32Array(3 * POINT_COUNT);
    const ground = new Float32Array(2 * POINT_COUNT);
    for (let row = 0; row < SIDE; row++) {
      for (let column = 0; column < SIDE; column++) {
        const index = row * SIDE + column;
        const east = column / (SIDE - 1);
        const north = 1 - row / (SIDE - 1);
        positions.set([1.1 * (east - 0.5), 1.3 * (north - 0.5), 0.25 + 2.25 * east], 3 * index);
        ground.set([world.width * (0.07 + 0.36 * east), 0.14 + 0.72 * north], 2 * index);
      }
    }
    return {
      positions,
      ground,
      pointIndex: createPointIndex(ground),
      selected: -1,
      width: world.width
    };
  },
  build(builder, inputs) {
    const positions = builder.upload('normalized-ground', 'float32x3', inputs.positions);
    const ground = builder.upload('ground-panel', 'float32x2', inputs.ground);
    const camera = builder.allocate('camera', 'float32', GPU_RPC00B_PARAMETER_LENGTH);
    const lineSample = builder.allocate('line-sample', 'float32x2', POINT_COUNT);
    const validity = builder.allocate('validity', 'uint32', POINT_COUNT);
    builder.graph.add(
      new GPURPC00BForward({
        positions: positions.view,
        parameters: camera.view,
        output: {lineSample: lineSample.view, validity: validity.view}
      })
    );
    return {
      outputs: {ground, lineSample, validity},
      update: values =>
        camera.write(
          getGPURPC00BParameterValues(MODEL, {
            imageOrigin: IMAGE_ORIGIN,
            pixelInterpretation: values.pixelInterpretation === 0 ? 'point' : 'area',
            denominatorTolerance: values.denominatorTolerance
          })
        )
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [pixelBytes, validityBytes] = await Promise.all([
      read(outputs.lineSample),
      read(outputs.validity)
    ]);
    const lineSample = new Float32Array(pixelBytes.buffer, pixelBytes.byteOffset, 2 * POINT_COUNT);
    const validity = new Uint32Array(validityBytes.buffer, validityBytes.byteOffset, POINT_COUNT);
    const projected = new Float32Array(2 * POINT_COUNT).fill(-2);
    for (let index = 0; index < POINT_COUNT; index++) {
      if (validity[index] === 0) continue;
      projected[2 * index] = inputs.width * (0.75 + 0.027 * lineSample[2 * index + 1]);
      projected[2 * index + 1] = 0.51 - 0.13 * lineSample[2 * index];
    }
    return {lineSample, validity, projected, image: upload('image-panel', 'float32x2', projected)};
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a ground point',
    rest: [0.25, 0.5],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra}) {
      const index = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.selected);
      inputs.selected = index;
      const start = 2 * index;
      const ground = [inputs.ground[start], inputs.ground[start + 1]] as const;
      const groundMark = {shape: 'ring' as const, at: ground, radius: 0.022};
      if (!extra || extra.validity[index] === 0) {
        return {glyphs: [groundMark], readout: extra ? 'Invalid RPC evaluation' : 'Projecting…'};
      }
      const image = [extra.projected[start], extra.projected[start + 1]] as const;
      return {
        glyphs: [groundMark, {shape: 'ring', at: image, radius: 0.022}],
        spotlight: null,
        readout: `L ${extra.lineSample[start].toFixed(3)} · S ${extra.lineSample[start + 1].toFixed(3)} px`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'dots', context: true, positions: outputs.ground, radius: 3},
    ...(extra ? [{layer: 'dots' as const, positions: extra.image, radius: 4}] : [])
  ]
});
