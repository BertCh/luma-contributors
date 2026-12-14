// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, onTestFinished, test, vi} from 'vitest';
import {EXCITATION_RECORD_FLOATS} from '../../src/gpu-synthesis/gpu-synthesis-types';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUSynthesisEngine} from '../../src/gpu-synthesis/gpu-synthesis-engine';
import {CPUSynthesisEngine} from '../../src/gpu-synthesis/synthesis-engine-cpu';
import type {
  SynthesisModalElement,
  SynthesisStringElement
} from '../../src/gpu-synthesis/synthesis-engine-types';
import {createStringPhysicalProperties} from '../../src/physical-synthesis/string-physics';

function createBody(id: string): SynthesisModalElement {
  return {
    id,
    kind: 'modal',
    outputGain: 1,
    model: {
      modeCount: 1,
      vertexCount: 1,
      vertexPositions: Float32Array.of(0, 0, 0),
      modeShapes: Float32Array.of(1),
      frequencies: Float64Array.of(196),
      dampingRatios: Float64Array.of(0.02),
      radiationWeights: Float64Array.of(1)
    }
  };
}

test('GPU and CPU agree on release ramps, compressed ramps and superposed static releases', {
  timeout: 60000
}, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const strings: SynthesisStringElement[] = (
    [
      {id: 'ramp', frequency: 220, pluckModel: 'ramp'},
      {id: 'static', frequency: 330, pluckModel: 'released'}
    ] as const
  ).map(({id, frequency, pluckModel}) => ({
    ...createStringPhysicalProperties({
      frequency,
      length: 0.65,
      diameter: 0.0005,
      material: 'steel'
    }),
    id,
    kind: 'string',
    bodyId: `${id}-body`,
    pluckModel,
    pluckTiming: 'release'
  }));
  const blockFrames = 64;
  const start = 2 ** 31 - 48;
  const options = {
    elements: [...strings.map(string => createBody(string.bodyId)), ...strings],
    blockFrames,
    excitationCapacity: 16,
    startFrame: start
  };
  const buffers = new Map<string, Buffer>();
  const createBuffer = device.createBuffer.bind(device);
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    buffers.set(buffer.id, buffer);
    return buffer;
  });
  onTestFinished(() => allocation.mockRestore());
  const gpu = new GPUSynthesisEngine({...options, device});
  allocation.mockRestore();
  const cpu = new CPUSynthesisEngine(options);
  const pluck = {kind: 'pluck', position: 0.36, time: 0, force: 2} as const;
  try {
    await gpu.warmUp();
    const strings = buffers.get('string-excitation')!;
    const shapes = buffers.get('released-pluck-shapes')!;
    const records = vi.spyOn(strings, 'write');
    const releases = vi.spyOn(shapes, 'write');
    onTestFinished(() => {
      records.mockRestore();
      releases.mockRestore();
    });
    for (const engine of [cpu, gpu]) {
      // A full ramp crosses the int32 wrap and a block boundary. The other two are compressed.
      for (const offset of [12, 95, 0]) {
        const frame = (start + offset) | 0;
        expect(engine.schedule('ramp', frame, {...pluck, duration: 52 / 48000})).toEqual({
          status: 'scheduled',
          frame
        });
      }
      for (const [offset, position] of [
        [72, 0.31],
        [72, 0.67],
        [137, 0.41]
      ]) {
        const frame = (start + offset) | 0;
        expect(engine.schedule('static', frame, {...pluck, position, duration: 0.08})).toEqual({
          status: 'scheduled',
          frame
        });
      }
      expect(engine.getStats().compressedPluckCount).toBe(2);
      expect(engine.getStats().lateExcitations).toBe(0);
    }

    const peaks = [0, 0];
    const errors = [0, 0];
    let statePeak = 0;
    let stateError = 0;
    for (let block = 0; block < 6; block++) {
      const [actual, expected] = await Promise.all([gpu.renderBlock(), cpu.renderBlock()]);
      expect(actual.startFrame).toBe(expected.startFrame);
      for (let channel = 0; channel < 2; channel++) {
        for (let frame = 0; frame < blockFrames; frame++) {
          const index = channel * blockFrames + frame;
          peaks[channel] = Math.max(peaks[channel], Math.abs(expected.samples![index]));
          errors[channel] = Math.max(
            errors[channel],
            Math.abs(actual.samples![index] - expected.samples![index])
          );
        }
      }
      if (block === 0)
        expect(actual.samples!.subarray(blockFrames).every(sample => sample === 0)).toBe(true);
      const bytes = await gpu.getVisualStateBuffers().stringDisplacements!.buffer.readAsync();
      const actualState = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
      const expectedState = cpu.getVisualStateBuffers().stringDisplacements!.buffer;
      for (let point = 0; point < expectedState.length; point++) {
        statePeak = Math.max(statePeak, Math.abs(expectedState[point]));
        stateError = Math.max(stateError, Math.abs(actualState[point] - expectedState[point]));
      }
      gpu.releaseBlock(actual);
      cpu.releaseBlock(expected);
    }
    // Three occupied records in each of the first two blocks, then one.
    // Retire the previous tail, and make no writes in the remaining silent blocks.
    const recordBytes = EXCITATION_RECORD_FLOATS * Float32Array.BYTES_PER_ELEMENT;
    expect(records.mock.calls.map(([data]) => data.byteLength / recordBytes)).toEqual([
      options.excitationCapacity,
      3,
      3,
      1
    ]);
    // Two static shapes follow a continuing ramp. The next block has one static shape.
    const shapeBytes = shapes.byteLength / options.excitationCapacity;
    expect(releases.mock.calls.map(([data]) => data.byteLength / shapeBytes)).toEqual([3, 1]);
    const pressureErrors = errors.map((error, channel) => error / peaks[channel]);
    expect(peaks.every(peak => peak > 0)).toBe(true);
    expect(pressureErrors.every(error => error < 2e-4)).toBe(true);
    expect(stateError / statePeak).toBeLessThan(5e-5);
    console.log({pressureErrors, stringDisplacementError: stateError / statePeak});
  } finally {
    gpu.destroy();
    cpu.destroy();
  }
});
