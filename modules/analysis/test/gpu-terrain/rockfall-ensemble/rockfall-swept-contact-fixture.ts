// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {createOutputBuffer, readFloat32} from '../../utils/gpu-contributor-test-utils';
import {ROCKFALL_TEST_GRID} from './rockfall-ensemble-fixture';
import type {ContactVector, RockfallContactCase} from './rockfall-swept-contact-oracle';

export const UNIT_CONTACT_GRID: GPURasterMetadata = {
  width: 7,
  height: 4,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'point'
};

export const PLANAR_CONTACT: RockfallContactCase = {
  grid: ROCKFALL_TEST_GRID,
  heights: Array.from({length: 28}, (_, cell) => 0.5 * (cell % 7) + 2 * Math.floor(cell / 7)),
  first: [3.125, 1.25, 4.125],
  last: [4.625, 4.25, 4.125],
  radius: 0.25
};

export const GRAZING_CONTACT: RockfallContactCase = {
  grid: UNIT_CONTACT_GRID,
  heights: Array.from({length: 28}, (_, cell) => (cell === 16 ? 8 : 0)),
  first: [1.5625, 2.375, 8.125],
  last: [2.5625, 1.875, 8.125],
  radius: 0.1875
};

export const EDGE_CONTACT: RockfallContactCase = {
  grid: UNIT_CONTACT_GRID,
  heights: Array.from({length: 28}, (_, cell) => (cell % 7 === 2 ? 2 : 0)),
  first: [1.25, 1.25, 2.1875],
  last: [2.75, 1.25, 2.1875],
  radius: 0.25
};

export const OUTWARD_CONTACT: RockfallContactCase = {
  grid: UNIT_CONTACT_GRID,
  heights: new Array<number>(28).fill(0),
  first: [0, 1, 0.25],
  last: [-0.5, 1, 0.25],
  radius: 0.25
};

export const ENDPOINT_CONTACT: RockfallContactCase = {
  grid: UNIT_CONTACT_GRID,
  heights: new Array<number>(28).fill(0),
  first: [1.25, 1.125, 128],
  last: [1.25, 1.125, 0.125],
  radius: 0.125
};

export const CLEAR_ENDPOINT: ContactVector = [1.25, 1.125, 0.125 + 2 ** -20];

export const RIDGE_AFTER_GAP: RockfallContactCase = {
  grid: UNIT_CONTACT_GRID,
  heights: Array.from({length: 28}, (_, cell) => (cell % 7 === 4 ? 2 : 0)),
  first: [0.75, 1.25, 2.1875],
  last: [5.25, 1.25, 2.1875],
  radius: 0.25
};

export function makeContactOutput(
  graph: GPUCommandGraph,
  realizationCount: number,
  leadingRows = 0
) {
  // Poison rows before and after the views to check both publication bounds.
  const bufferRows = leadingRows + realizationCount + 1;
  const positionBuffer = createOutputBuffer(graph.device, bufferRows * 4);
  const energyBuffer = createOutputBuffer(graph.device, bufferRows);
  const positionHandle = graph.importBuffer(
    {
      id: 'contact-position-and-time',
      byteLength: positionBuffer.byteLength,
      usage: positionBuffer.usage
    },
    positionBuffer
  );
  const energyHandle = graph.importBuffer(
    {
      id: 'contact-kinetic-energy',
      byteLength: energyBuffer.byteLength,
      usage: energyBuffer.usage
    },
    energyBuffer
  );
  const output = {
    positionAndTime: graph.createDataView(positionHandle, {
      format: 'float32x4',
      length: realizationCount,
      byteOffset: 16 * leadingRows
    }),
    kineticEnergy: graph.createDataView(energyHandle, {
      format: 'float32',
      length: realizationCount,
      byteOffset: 4 * leadingRows
    })
  };
  return {
    output,
    async read() {
      const [positionAndTime, kineticEnergy] = await Promise.all([
        readFloat32(positionBuffer),
        readFloat32(energyBuffer)
      ]);
      return {
        leadingPositionAndTime: positionAndTime.slice(0, 4 * leadingRows),
        leadingKineticEnergy: kineticEnergy.slice(0, leadingRows),
        positionAndTime: positionAndTime.slice(4 * leadingRows),
        kineticEnergy: kineticEnergy.slice(leadingRows)
      };
    },
    poison() {
      positionBuffer.write(new Float32Array(bufferRows * 4).fill(99));
      energyBuffer.write(new Float32Array(bufferRows).fill(99));
    },
    destroy() {
      positionBuffer.destroy();
      energyBuffer.destroy();
    }
  };
}
