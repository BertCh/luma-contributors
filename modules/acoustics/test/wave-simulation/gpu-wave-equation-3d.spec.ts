// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUWaveEquation3D} from '../../src/wave-simulation/gpu-wave-equation-3d';
import {computeWaveEquation3DOnCPU} from '../../src/wave-simulation/wave-equation-3d-cpu';
import {
  getStableTimeStep3D,
  getWaveEquation3DMaterialAdmittanceValues,
  getWaveEquation3DParameterValues
} from '../../src/wave-simulation/wave-equation-3d-grid';

test('continues a lossy voxel room in place and clamps negative raw loss coefficients', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const cellSize = 0.05;
  const waveSpeed = 343;
  const grid = {
    cellCountX: 24,
    cellCountY: 20,
    cellCountZ: 16,
    cellSize,
    waveSpeed,
    origin: [0, 0, 0] as const,
    timeStep: getStableTimeStep3D(cellSize, waveSpeed)
  };
  const cellCount = grid.cellCountX * grid.cellCountY * grid.cellCountZ;
  const getCellIndex = (x: number, y: number, z: number) =>
    x + grid.cellCountX * (y + grid.cellCountY * z);
  const cellMaterials = new Uint32Array(cellCount).fill(2);
  for (let z = 5; z < 10; z++) {
    for (let y = 6; y < 13; y++) {
      for (let x = 9; x < 13; x++) cellMaterials[getCellIndex(x, y, z)] = 0;
    }
  }
  cellMaterials[getCellIndex(8, 9, 7)] = 999; // Missing admittance table row is rigid.
  const materialAdmittances = getWaveEquation3DMaterialAdmittanceValues([0, 0, 0.3]);
  const stepCount = 40;
  const parameters = getWaveEquation3DParameterValues({
    timeStep: grid.timeStep,
    damping: 2,
    faceAdmittances: [0, 1, 0.25, 0, 1, 0]
  });
  const sourceCells = Uint32Array.of(getCellIndex(3, 8, 6), getCellIndex(13, 8, 7));
  const receiverCells = Uint32Array.of(
    sourceCells[0],
    getCellIndex(9, 7, 6),
    getCellIndex(13, 8, 8)
  );
  const sourceValues = Float32Array.from(
    {length: stepCount * sourceCells.length},
    (_, index) => 0.07 * Math.sin(index * 0.4)
  );
  const current = Float32Array.from(
    {length: cellCount},
    (_, index) => 0.018 * Math.sin(index * 0.19)
  );
  const previous = Float32Array.from(current, pressure => pressure * 0.9);
  const zeroField = new Float32Array(cellCount);
  const zeroSamples = new Float32Array(stepCount * receiverCells.length);
  const buffers: Buffer[] = [];

  function createBuffer(id: string, data: Float32Array | Uint32Array) {
    const buffer = device.createBuffer({
      id,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
    });
    buffers.push(buffer);
    return buffer;
  }

  function createView<Format extends 'float32' | 'uint32'>(
    graph: GPUCommandGraph,
    buffer: Buffer,
    format: Format
  ) {
    const resource = graph.importBuffer(
      {id: buffer.id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(resource, {format, length: buffer.byteLength / 4});
  }

  async function readField(buffer: Buffer) {
    const bytes = await buffer.readAsync();
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }

  try {
    const initialCurrent = createBuffer('initial-current', current);
    const initialPrevious = createBuffer('initial-previous', previous);
    const outputCurrent = createBuffer('current', zeroField);
    const outputPrevious = createBuffer('previous', zeroField);
    const samplesBuffer = createBuffer('samples', zeroSamples);
    const sourceCellsBuffer = createBuffer('source-cells', sourceCells);
    const sourceValuesBuffer = createBuffer('source-values', sourceValues);
    const receiverCellsBuffer = createBuffer('receiver-cells', receiverCells);
    const materialsBuffer = createBuffer('materials', cellMaterials);
    const admittancesBuffer = createBuffer('admittances', materialAdmittances);
    const parametersBuffer = createBuffer('parameters', parameters);
    let cpuState: {current: Float32Array; previous: Float32Array} = {current, previous};
    for (let submission = 0; submission < 3; submission++) {
      if (submission === 1) {
        getWaveEquation3DParameterValues(
          {timeStep: grid.timeStep, damping: 3, faceAdmittances: [0, 1, 0, 1, 0.5, 0]},
          parameters
        );
        parametersBuffer.write(parameters);
        sourceValues[5] = -0.5;
        sourceValuesBuffer.write(sourceValues);
        getWaveEquation3DMaterialAdmittanceValues([0, 0, 0.45], materialAdmittances);
        admittancesBuffer.write(materialAdmittances);
        cellMaterials[getCellIndex(8, 7, 6)] = 0;
        materialsBuffer.write(cellMaterials);
      }
      if (submission === 2) {
        getWaveEquation3DParameterValues({timeStep: grid.timeStep}, parameters);
        materialAdmittances[2] = 0;
        // Bypass CPU validation and compare with the lossless CPU reference.
        const rawParameters = parameters.slice();
        rawParameters[0] = -1 / grid.timeStep;
        rawParameters[2] = -1;
        parametersBuffer.write(rawParameters);
        admittancesBuffer.write(Float32Array.of(0, 0, -1));
      }
      const graph = new GPUCommandGraph(device);
      const output = {
        current: createView(graph, outputCurrent, 'float32'),
        previous: createView(graph, outputPrevious, 'float32')
      };
      const contributor = new GPUWaveEquation3D({
        grid,
        stepCount,
        absorbingLayerCells: 4,
        output,
        parameters: createView(graph, parametersBuffer, 'float32'),
        cellMaterials: createView(graph, materialsBuffer, 'uint32'),
        materialAdmittances: createView(graph, admittancesBuffer, 'float32'),
        sources: {
          cells: createView(graph, sourceCellsBuffer, 'uint32'),
          values: createView(graph, sourceValuesBuffer, 'float32')
        },
        receivers: {
          cells: createView(graph, receiverCellsBuffer, 'uint32'),
          samples: createView(graph, samplesBuffer, 'float32')
        },
        initialState:
          submission === 0
            ? {
                current: createView(graph, initialCurrent, 'float32'),
                previous: createView(graph, initialPrevious, 'float32')
              }
            : undefined
      });
      expect(contributor.estimatedCommandNodeCount).toBe(stepCount + (submission === 0 ? 3 : 2));
      graph.add(contributor);
      const compiled = graph.compile();
      try {
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        const expected = computeWaveEquation3DOnCPU(cpuState, {
          grid,
          stepCount,
          absorbingLayerCells: 4,
          parameters,
          cellMaterials,
          materialAdmittances,
          sourceCells,
          sourceValues,
          receiverCells
        });
        cpuState = expected;
        const fields = await Promise.all([
          readField(outputCurrent),
          readField(outputPrevious),
          readField(samplesBuffer)
        ]);
        const expectedFields = [expected.current, expected.previous, expected.receiverSamples!];
        const relativeErrors = fields.map((field, fieldIndex) => {
          const reference = expectedFields[fieldIndex];
          let maximumMagnitude = 0;
          let maximumError = 0;
          expect(field.length).toBe(reference.length);
          for (let cellIndex = 0; cellIndex < field.length; cellIndex++) {
            maximumMagnitude = Math.max(maximumMagnitude, Math.abs(reference[cellIndex]));
            maximumError = Math.max(
              maximumError,
              Math.abs(field[cellIndex] - reference[cellIndex])
            );
          }
          expect(maximumMagnitude).toBeGreaterThan(0);
          return maximumError / maximumMagnitude;
        });
        expect(fields[2][1]).toBe(0);
        console.log({submission, relativeErrors});
        // Allow float32 rounding, while detecting loss or gain from any negative raw upload.
        expect(Math.max(...relativeErrors)).toBeLessThanOrEqual(1e-4);
      } finally {
        compiled.destroy();
      }
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
