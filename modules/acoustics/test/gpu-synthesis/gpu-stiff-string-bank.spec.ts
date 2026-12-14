// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {
  clearExcitationRecords,
  createExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {GPUStiffStringBank} from '../../src/gpu-synthesis/gpu-stiff-string-bank';
import {
  createStiffStringBankReference,
  StiffStringBankTwin
} from '../../src/gpu-synthesis/string-bank-cpu';
import {
  createStiffStringBankParameters,
  STRING_HAMMER_STATE_FLOATS
} from '../../src/gpu-synthesis/string-bank-parameters';
import {createStringPhysicalProperties} from '../../src/physical-synthesis/string-physics';

function peakRelativeError(
  actual: Float32Array,
  expected: Float32Array | Float64Array,
  offset: number,
  length: number
) {
  let peak = 0;
  let error = 0;
  for (let index = offset; index < offset + length; index++) {
    peak = Math.max(peak, Math.abs(expected[index]));
    error = Math.max(error, Math.abs(actual[index] - expected[index]));
  }
  return peak === 0 && error === 0 ? 0 : error / peak;
}

test('stiff string bank advances multiple grids and persists hammer contact across blocks', {
  timeout: 60000
}, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const blockFrames = 512;
  const strings = [110, 220, 440].map(frequency => ({
    ...createStringPhysicalProperties({
      frequency,
      length: 0.65,
      diameter: 0.0005,
      material: 'steel'
    }),
    hammer: frequency === 440 ? {mass: 0.008, stiffness: 5e7, exponent: 2.5} : undefined
  }));
  const config = {strings, blockFrames};
  const layout = createStiffStringBankParameters(config);
  const twin = new StiffStringBankTwin(config);
  const reference = createStiffStringBankReference(config);
  expect(new Set(layout.models.map(model => model.intervals)).size).toBe(3);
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
  const output = new Float32Array(strings.length * blockFrames);
  const referenceOutput = new Float64Array(output.length);
  const records = new Float32Array(createExcitationRecords(5));
  const events = [
    {
      kind: 'strike',
      elementIndex: 0,
      frameOffset: 490,
      positionX: 0.31,
      amplitude: 4,
      duration: 0.013
    },
    {
      kind: 'pluck',
      elementIndex: 1,
      frameOffset: 16,
      positionX: 0.61,
      amplitude: 2,
      duration: 0.041,
      width: 0.021
    },
    {kind: 'hammer', elementIndex: 2, frameOffset: 507, positionX: 0.238, amplitude: 2}
  ] as const;
  try {
    const parameters = createView('settings', layout.values);
    const inputs = createView('excitations', records);
    const state = createView('displacement', new Float32Array(twin.displacement));
    const samples = createView('audio-output', output);
    graph.add(
      new GPUStiffStringBank({
        layout,
        parameters: parameters.view,
        excitations: inputs.view,
        displacement: state.view,
        output: samples.view,
        excitationCapacity: 5
      })
    );
    const compiled = graph.compile();
    try {
      expect(compiled.stats.nodeOrder).toHaveLength(1);
      const errors = strings.map(() => ({
        bridge: [0, 0],
        displacement: [0, 0],
        contacts: Array.from({length: STRING_HAMMER_STATE_FLOATS}, () => [0, 0])
      }));
      const displacementStride = 2 * layout.stateStride;
      const stateStride = displacementStride + STRING_HAMMER_STATE_FLOATS;
      for (let block = 0; block < 11; block++) {
        clearExcitationRecords(records);
        for (const [index, event] of events.entries()) {
          if (event.kind !== 'hammer' || block === 0) {
            writeExcitationRecord(records, index + 1, {
              ...event,
              frameOffset: event.frameOffset - block * blockFrames
            });
          }
        }
        inputs.buffer.write(records);
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        twin.renderBlock(records, output);
        reference.renderBlock(records, referenceOutput);
        const [actualOutput, actualState] = await Promise.all([
          read(samples.buffer),
          read(state.buffer)
        ]);
        for (let element = 0; element < strings.length; element++) {
          const {bridge, displacement, contacts} = errors[element];
          const audioOffset = element * blockFrames;
          const stateOffset = element * stateStride;
          bridge[0] = Math.max(
            bridge[0],
            peakRelativeError(actualOutput, output, audioOffset, blockFrames)
          );
          bridge[1] = Math.max(
            bridge[1],
            peakRelativeError(output, referenceOutput, audioOffset, blockFrames)
          );
          displacement[0] = Math.max(
            displacement[0],
            peakRelativeError(actualState, twin.displacement, stateOffset, displacementStride)
          );
          displacement[1] = Math.max(
            displacement[1],
            peakRelativeError(
              twin.displacement,
              reference.displacement,
              stateOffset,
              displacementStride
            )
          );
          for (let field = 0; field < STRING_HAMMER_STATE_FLOATS; field++) {
            const contact = stateOffset + displacementStride + field;
            const fieldErrors = contacts[field];
            fieldErrors[0] = Math.max(
              fieldErrors[0],
              peakRelativeError(actualState, twin.displacement, contact, 1)
            );
            fieldErrors[1] = Math.max(
              fieldErrors[1],
              peakRelativeError(twin.displacement, reference.displacement, contact, 1)
            );
          }
        }
        if (block === 0)
          expect(actualState[2 * stateStride + 2 * layout.stateStride + 3]).toBeGreaterThan(0);
      }
      errors.forEach(({bridge, displacement, contacts}, element) => {
        const metrics = [
          ['bridge force', bridge],
          ['displacement', displacement],
          ...contacts.map(
            (values, field) =>
              [
                `hammer ${['position', 'displacement', 'velocity', 'force'][field]}`,
                values
              ] as const
          )
        ] as const;
        for (const [metric, [gpuError, twinError]] of metrics) {
          // An unfused recurrence can accumulate about twice the fused twin's rounding
          // error. Allow both contributions in the GPU/twin comparison.
          const limit = Math.min(1e-3, Math.max(1e-5, 3 * twinError));
          console.log(
            `string ${element} ${metric} peak relative error, GPU/twin ${gpuError.toExponential(4)}, float32/float64 ${twinError.toExponential(4)}`
          );
          expect.soft(gpuError, `string ${element} ${metric}`).toBeLessThanOrEqual(limit);
        }
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
