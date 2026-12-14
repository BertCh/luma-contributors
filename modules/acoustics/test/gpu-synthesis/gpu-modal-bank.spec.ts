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
import {GPUModalBank} from '../../src/gpu-synthesis/gpu-modal-bank';
import {ModalBankTwin} from '../../src/gpu-synthesis/modal-bank-cpu';
import {
  MODAL_CONTACT_STATE,
  packModalBankParameters
} from '../../src/gpu-synthesis/modal-bank-parameters';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {MALLETS} from '../../src/physical-synthesis/hertzian-contact';

function createModel(modeCount: number): ModalModel {
  return {
    modeCount,
    vertexCount: 3,
    vertexPositions: Float32Array.of(0, 0, 0, 0.14, 0, 0, 0.28, 0, 0),
    frequencies: Float64Array.from({length: modeCount}, (_, index) => 213 + 118 * index),
    dampingRatios: Float64Array.from(
      {length: modeCount},
      (_, index) => 0.002 + 0.0002 * (index % 8)
    ),
    modeShapes: Float32Array.from(
      {length: 3 * modeCount},
      (_, index) => 0.23 * Math.cos(index * 0.93)
    ),
    modalMasses: Float64Array.from({length: modeCount}, (_, index) => 0.8 + 0.05 * (index % 8)),
    radiationWeights: Float64Array.from({length: modeCount}, (_, index) => 1 / (1 + index))
  };
}

async function readFloats(buffer: Buffer): Promise<Float32Array> {
  const bytes = await buffer.readAsync();
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

test('matches the float32 twin through tiled modes, overlapping impacts, pulses and held driving force', {
  timeout: 120_000
}, async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;

  const elements = [
    {model: createModel(9), mallet: {...MALLETS.yarn, hysteresisDamping: 0.14}, outputGain: 0.8},
    {
      model: createModel(141),
      mallet: {...MALLETS['brass-hammer'], hysteresisDamping: 0.1},
      driveVertex: 0
    },
    {model: createModel(37), mallet: MALLETS['rubber-hard'], driveVertex: 2, outputGain: 1.7}
  ];
  const options = {blockFrames: 512, excitationCapacity: 8};
  const {layout, parameters, shapes} = packModalBankParameters(elements, options);
  const twin = new ModalBankTwin(elements, options);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];

  function bind(id: string, values: Float32Array) {
    // A nonzero offset exercises view offsets in storage bindings as well as within the pack.
    const padded = new Float32Array(values.length + 4);
    padded.set(values, 4);
    const buffer = device.createBuffer({
      id,
      data: padded,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const resource = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(resource, {
      format: 'float32' as const,
      byteOffset: 16,
      length: values.length
    });
    return {buffer, view};
  }

  const records = createExcitationRecords(layout.excitationCapacity);
  const drive = new Float32Array(layout.drivingForceLength);
  const expected = new Float32Array(layout.outputLength);
  const pressurePeaks = new Float64Array(layout.elementCount);
  const pressureErrors = new Float64Array(layout.elementCount);
  const statePeaks = new Float64Array(layout.stateLength);
  const stateErrors = new Float64Array(layout.stateLength);
  try {
    const excitationBinding = bind('excitations', records);
    const driveBinding = bind('drive', drive);
    const outputBinding = bind('pressure', expected);
    const stateBinding = bind('state', twin.state);
    const bank = new GPUModalBank({
      layout,
      excitations: excitationBinding.view,
      drivingForces: driveBinding.view,
      parameters: bind('parameters', parameters).view,
      shapes: bind('shapes', shapes).view,
      state: stateBinding.view,
      output: outputBinding.view
    });
    expect(bank.estimatedCommandNodeCount).toBe(1);
    graph.add(bank);
    const compiled = graph.compile();
    try {
      for (let block = 0; block < 22; block++) {
        clearExcitationRecords(records);
        const startFrame = block * options.blockFrames;
        function strike(
          recordIndex: number,
          elementIndex: number,
          frameOffset: number,
          vertex: number,
          amplitude: number,
          duration = 0
        ) {
          writeExcitationRecord(records, recordIndex, {
            kind: 'hammer',
            elementIndex,
            frameOffset,
            positionX: vertex,
            amplitude,
            duration
          });
        }
        if (block === 0) {
          strike(0, 0, 507, 2, 1.4);
          strike(1, 1, 13, 1, 2.2);
          strike(2, 2, 499, 0, 6, 0.0017);
          strike(3, 99, 0, 0, 100);
        } else if (block === 1) {
          strike(0, 0, 4, 1, 0.9);
          strike(2, 2, 499 - startFrame, 0, 6, 0.0017);
        } else if (block === 11) {
          strike(0, 1, 127, 2, 1.3);
        }
        for (let frameIndex = 0; frameIndex < options.blockFrames; frameIndex++) {
          drive[options.blockFrames + frameIndex] =
            0.7 * Math.sin((startFrame + frameIndex) * 0.19);
          drive[2 * options.blockFrames + frameIndex] =
            0.5 * Math.cos((startFrame + frameIndex) * 0.083);
        }
        excitationBinding.buffer.write(records, 16);
        driveBinding.buffer.write(drive, 16);
        twin.renderBlock(records, expected, drive);
        const encoder = device.createCommandEncoder();
        const encoding = compiled.encode(encoder, {parameters: undefined});
        expect(encoding.stats.computePassCount).toBe(1);
        device.submit(encoder.finish());
        const [outputWords, stateWords] = await Promise.all([
          readFloats(outputBinding.buffer),
          readFloats(stateBinding.buffer)
        ]);
        const actual = outputWords.subarray(4);
        const actualState = stateWords.subarray(4);

        if (block === 0) {
          expect(actual.subarray(0, options.blockFrames).findIndex(value => value !== 0)).toBe(507);
          expect(actualState[layout.elements[0].contactOffset + MODAL_CONTACT_STATE.active]).toBe(
            1
          );
        }
        if (block === 1)
          expect(
            actualState[
              layout.elements[0].contactOffset +
                MODAL_CONTACT_STATE.length +
                MODAL_CONTACT_STATE.order
            ]
          ).toBe(2);
        for (let index = 0; index < actual.length; index++) {
          const element = Math.floor(index / options.blockFrames);
          pressurePeaks[element] = Math.max(pressurePeaks[element], Math.abs(expected[index]));
          pressureErrors[element] = Math.max(
            pressureErrors[element],
            Math.abs(actual[index] - expected[index])
          );
        }
        for (let index = 0; index < actualState.length; index++) {
          statePeaks[index] = Math.max(statePeaks[index], Math.abs(twin.state[index]));
          stateErrors[index] = Math.max(
            stateErrors[index],
            Math.abs(actualState[index] - twin.state[index])
          );
        }
      }
      const pressureRelativeErrors = Array.from(
        pressureErrors,
        (error, index) => error / pressurePeaks[index]
      );
      const stateRelativeErrors = layout.elements.map(element => {
        // Compare displacement, velocity and individual contact fields on their own physical scales.
        let largestError = 0;
        for (let component = 0; component < 2; component++) {
          let peak = 0;
          let error = 0;
          for (
            let index = element.stateOffset + component;
            index < element.contactOffset;
            index += 2
          ) {
            peak = Math.max(peak, statePeaks[index]);
            error = Math.max(error, stateErrors[index]);
          }
          largestError = Math.max(largestError, error / (peak || 1));
        }
        const contactEnd = element.contactOffset + 4 * MODAL_CONTACT_STATE.length;
        for (let index = element.contactOffset; index < contactEnd; index++) {
          largestError = Math.max(largestError, stateErrors[index] / (statePeaks[index] || 1));
        }
        return largestError;
      });
      console.log({
        modalBankPressureRelativeErrors: pressureRelativeErrors,
        modalBankStateRelativeErrors: stateRelativeErrors
      });
      expect(Math.max(...pressureRelativeErrors)).toBeLessThanOrEqual(1e-5);
      expect(Math.max(...stateRelativeErrors)).toBeLessThanOrEqual(1e-5);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
