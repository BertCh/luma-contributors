// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CPURPCPixelToGeographicOperation,
  RPC00BTransform,
  type RPC00BModel
} from '@luma-contributors/analysis/raster-analysis';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import {CPUData, CPUVector} from '@luma.gl/graph/gpu-data';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './rpc-point-transform.parameters';

function coefficients(terms: Readonly<Record<number, number>>): number[] {
  return Array.from({length: 20}, (_, termIndex) => terms[termIndex] ?? 0);
}

// Original rational camera from the mixed-graph RPC transform fixture.
const MODEL: RPC00BModel = {
  groundOffset: [-121, 34, 640],
  groundScale: [0.25, 0.5, 128],
  imageOffset: [40000.125, 35000.375],
  imageScale: [64, 96],
  lineNumerator: coefficients({1: 2, 2: 1, 3: 1}),
  lineDenominator: coefficients({0: 1, 1: 0.25}),
  sampleNumerator: coefficients({1: -1, 2: 2, 3: -1}),
  sampleDenominator: coefficients({0: 1, 1: 0.25})
};

const CAMERA = {model: MODEL, imageOrigin: [40000, 35000] as const};
const HEIGHT = 640;
const COLUMNS = 11;
const ROWS = 9;
const POINT_COUNT = COLUMNS * ROWS;
const OUTPUT = {
  ground: 'ground',
  reprojectionResidual: 'residual',
  validity: 'validity',
  status: {
    iterationCount: 'iterations',
    converged: 'converged',
    iterationLimitReached: 'limit',
    singularJacobian: 'singular',
    stalled: 'stalled'
  }
};
const LABELS = ['invalid', 'converged', 'iteration limit', 'singular', 'stalled'] as const;

function readVector(result: Record<string, unknown>, name: string) {
  const vector = result[name];
  if (!(vector instanceof CPUVector) || vector.data.length !== 1) {
    throw new Error(`Expected a packed RPC diagnostic column for ${name}`);
  }
  const [chunk] = vector.data;
  const ArrayType = vector.format === 'uint32' ? Uint32Array : Float32Array;
  return new ArrayType(chunk.buffer, chunk.byteOffset, POINT_COUNT).slice();
}

export default defineOperationRun({
  parameters,
  caption: 'An illustrative RPC00B camera at 640 m ellipsoidal height. Probe pixels for residuals.',
  createInputs({world}) {
    const camera = new RPC00BTransform(CAMERA);
    const lineSample = new Float32Array(POINT_COUNT * 2);
    const positions = new Float32Array(POINT_COUNT * 2);
    for (let row = 0; row < ROWS; row++) {
      for (let column = 0; column < COLUMNS; column++) {
        const longitude = -121 + 0.22 * ((2 * column) / (COLUMNS - 1) - 1);
        const latitude = 34 + 0.4 * (1 - (2 * row) / (ROWS - 1));
        const pixel = camera.geographicToPixel([longitude, latitude, HEIGHT]).lineSample;
        const index = 2 * (row * COLUMNS + column);
        lineSample.set(pixel, index);
        positions.set(
          [world.width * (0.5 + pixel[1] / 580), world.height * (0.52 - pixel[0] / 500)],
          index
        );
      }
    }
    return {lineSample, positions, pointIndex: createPointIndex(positions), selected: -1};
  },
  build(builder, inputs) {
    const pixels = builder.upload('pixel-positions', 'float32x2', inputs.positions);
    return {outputs: {pixels}, update() {}};
  },
  async afterRun({device, inputs, values, upload}) {
    const graph = new GPUGraph();
    graph.addInput('lineSample', gpuGraph.vector('float32x2', {length: POINT_COUNT}));
    graph.addInput('ellipsoidalHeights', gpuGraph.vector('float32', {length: POINT_COUNT}));
    graph.add(
      new CPURPCPixelToGeographicOperation({
        ...CAMERA,
        pointCount: POINT_COUNT,
        lineSample: 'lineSample',
        ellipsoidalHeights: 'ellipsoidalHeights',
        maximumIterations: values.maximumIterations,
        maximumReprojectionResidual: values.maximumReprojectionResidual,
        output: OUTPUT
      })
    );
    const outputNames = ['residual', 'validity', 'converged', 'limit', 'singular', 'stalled'];
    const compiled = graph.compile(device, {
      outputs: outputNames,
      outputLocations: Object.fromEntries(outputNames.map(name => [name, 'cpu' as const]))
    });
    try {
      const heights = new Float32Array(POINT_COUNT).fill(HEIGHT);
      const result = (await compiled.run({
        inputs: {
          lineSample: new CPUVector({
            format: 'float32x2',
            data: [
              new CPUData({buffer: inputs.lineSample, format: 'float32x2', length: POINT_COUNT})
            ]
          }),
          ellipsoidalHeights: new CPUVector({
            format: 'float32',
            data: [new CPUData({buffer: heights, format: 'float32', length: POINT_COUNT})]
          })
        }
      })) as Record<string, unknown>;
      const residuals = readVector(result, 'residual');
      const validity = readVector(result, 'validity');
      const converged = readVector(result, 'converged');
      const limit = readVector(result, 'limit');
      const singular = readVector(result, 'singular');
      const stalled = readVector(result, 'stalled');
      const categories = Uint32Array.from(validity, (_, index) => {
        if (converged[index]) return 1;
        if (limit[index]) return 2;
        if (singular[index]) return 3;
        if (stalled[index]) return 4;
        return 0;
      });
      return {categories, residuals, colors: upload('solve-status', 'uint32', categories)};
    } finally {
      compiled.destroy();
    }
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect pixel solve',
    rest: [0.5, 0.48],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra}) {
      const index = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.selected);
      inputs.selected = index;
      const at = [inputs.positions[2 * index], inputs.positions[2 * index + 1]] as const;
      const residual = extra?.residuals[index];
      const label = extra ? LABELS[extra.categories[index]] : 'Solving…';
      return {
        glyphs: [{shape: 'ring', at, radius: 0.032}],
        readout:
          residual !== undefined && Number.isFinite(residual)
            ? `${residual.toPrecision(2)} px · ${label}`
            : label
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'dots', context: true, positions: outputs.pixels, radius: 3},
    ...(extra
      ? [
          {
            layer: 'dots' as const,
            positions: outputs.pixels,
            values: extra.colors,
            radius: 6
          }
        ]
      : [])
  ]
});
