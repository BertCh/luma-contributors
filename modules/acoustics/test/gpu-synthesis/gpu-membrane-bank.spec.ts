// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {
  createExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {GPUMembraneBank} from '../../src/gpu-synthesis/gpu-membrane-bank';
import {
  createMembraneBankReference,
  MembraneBankTwin
} from '../../src/gpu-synthesis/membrane-bank-cpu';
import {createMembraneBankParameters} from '../../src/gpu-synthesis/membrane-bank-parameters';

function peakRelativeError(
  actual: Float32Array,
  expected: Float32Array | Float64Array,
  start: number,
  count: number
) {
  let peak = 0;
  let error = 0;
  for (let index = start; index < start + count; index++) {
    peak = Math.max(peak, Math.abs(expected[index]));
    error = Math.max(error, Math.abs(actual[index] - expected[index]));
  }
  return peak === 0 && error === 0 ? 0 : error / peak;
}

test.each([
  {gridSize: 2, blockFrames: 17, sigmaOne: 0, featureLevel: 'core'},
  {gridSize: 12, blockFrames: 17, sigmaOne: 2e-4, featureLevel: 'core'},
  {gridSize: 64, blockFrames: 512, sigmaOne: 0, featureLevel: 'core-max'},
  {gridSize: 96, blockFrames: 512, sigmaOne: 0, featureLevel: 'core-max'},
  {gridSize: 64, blockFrames: 17, sigmaOne: 0, featureLevel: 'core-max'},
  {gridSize: 64, blockFrames: 17, sigmaOne: 2e-4, featureLevel: 'core-max'},
  {gridSize: 64, blockFrames: 17, sigmaOne: 2e-4, featureLevel: 'core'},
  {gridSize: 96, blockFrames: 17, sigmaOne: 2e-4, featureLevel: 'core-max'}
] as const)('membrane $gridSize², $blockFrames frames, $featureLevel matches the twin', {
  timeout: 90000
}, async ({gridSize, blockFrames, sigmaOne, featureLevel}) => {
  const device = await getWebGPUTestDevice(featureLevel);
  requireTestDevice(device);
  const membranes = [
    {
      length: ((gridSize + 1) * 100) / (48000 * 0.65),
      tensionPerLength: 3500,
      arealDensity: 0.35,
      sigmaZero: 3,
      sigmaOne
    },
    {
      length: ((gridSize + 1) * 100) / (48000 * 0.69),
      tensionPerLength: 2700,
      arealDensity: 0.42,
      sigmaZero: 8,
      boundary: 'circle' as const
    }
  ];
  const options = {membranes, gridSize, blockFrames};
  const layout = createMembraneBankParameters(options);
  const twin = new MembraneBankTwin(options);
  const reference = createMembraneBankReference(options);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function createView(id: string, data: Float32Array<ArrayBuffer>) {
    const buffer = device!.createBuffer({
      id,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    const resource = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    buffers.push(buffer);
    return {buffer, view: graph.createDataView(resource, {format: 'float32', length: data.length})};
  }
  async function read(buffer: Buffer) {
    const bytes = await buffer.readAsync();
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }
  const records = new Float32Array(createExcitationRecords(3));
  const output = new Float32Array(membranes.length * blockFrames);
  const referenceOutput = new Float64Array(output.length);
  const pointCount = gridSize ** 2;
  const strides = 2 * pointCount;
  // Seed different current and previous values at a corner. This also checks that
  // the circular exterior starts fixed even when the caller's input was nonzero.
  for (let element = 0; element < membranes.length; element++) {
    twin.displacement[element * strides] = 1e-7;
    twin.displacement[element * strides + pointCount] = 2e-7;
  }
  reference.displacement.set(twin.displacement);

  try {
    const parameters = createView('settings', layout.values);
    const input = createView('excitations', records);
    const state = createView('displacement', new Float32Array(twin.displacement));
    const samples = createView('audio-output', output);
    graph.add(
      new GPUMembraneBank({
        layout,
        parameters: parameters.view,
        excitations: input.view,
        excitationCapacity: 3,
        displacement: state.view,
        output: samples.view
      })
    );
    const compiled = graph.compile();
    try {
      expect(compiled.stats.nodeOrder).toHaveLength(1);
      const errors = membranes.map(() => ({pressure: [0, 0], displacement: [0, 0]}));
      for (let block = 0; block < 11; block++) {
        for (let element = 0; element < membranes.length; element++) {
          writeExcitationRecord(records, element, {
            kind: 'strike',
            elementIndex: element,
            frameOffset: blockFrames - 9 - block * blockFrames,
            positionX: 0.24 + 0.23 * element,
            positionY: 0.32 + 0.11 * element,
            amplitude: 1.7,
            duration: 0.008,
            width: element === 0 ? 0 : 0.04
          });
        }
        input.buffer.write(records);
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        twin.renderBlock(records, output);
        reference.renderBlock(records, referenceOutput);
        const [actualOutput, actualState] = await Promise.all([
          read(samples.buffer),
          read(state.buffer)
        ]);
        for (let element = 0; element < membranes.length; element++) {
          const {pressure, displacement} = errors[element];
          const audioOffset = element * blockFrames;
          const stateOffset = element * strides;
          pressure[0] = Math.max(
            pressure[0],
            peakRelativeError(actualOutput, output, audioOffset, blockFrames)
          );
          pressure[1] = Math.max(
            pressure[1],
            peakRelativeError(output, referenceOutput, audioOffset, blockFrames)
          );
          displacement[0] = Math.max(
            displacement[0],
            peakRelativeError(actualState, twin.displacement, stateOffset, strides)
          );
          displacement[1] = Math.max(
            displacement[1],
            peakRelativeError(twin.displacement, reference.displacement, stateOffset, strides)
          );
        }
        if (block === 0) expect(actualOutput.some(value => value > 0)).toBe(true);
      }
      errors.forEach(({pressure, displacement}, element) => {
        for (const [metric, [gpuError, twinError]] of Object.entries({pressure, displacement})) {
          // WGSL permits contracting a * b + c into a fused multiply-add, so the GPU rounding history
          // differs from the twin's. Budget four float32 histories of the measured size, with a 5e-5
          // floor for the reordered thousands-term pressure reduction, capped at 1e-3.
          const limit = Math.min(1e-3, Math.max(5e-5, 4 * twinError));
          console.log(
            `membrane ${gridSize}² ${blockFrames} frames ${featureLevel} element ${element} ${metric} peak relative error, GPU/twin ${gpuError.toExponential(4)}, float32/float64 ${twinError.toExponential(4)}`
          );
          expect.soft(gpuError, `membrane ${element} ${metric}`).toBeLessThanOrEqual(limit);
        }
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
