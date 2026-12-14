// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUWaveEquation3D} from '../../src/wave-simulation/gpu-wave-equation-3d';
import {
  applySolidToCellMaterials,
  createCellMaterials3D,
  createTriangleSurfaceSamples,
  voxelizeTriangleMesh
} from '../../src/wave-simulation/mesh-voxelizer-3d';
import {
  createSurfaceVelocitySource,
  SurfaceVelocityInjector3D
} from '../../src/wave-simulation/surface-velocity-injection-3d';
import {WaveEquation3DSimulator} from '../../src/wave-simulation/wave-equation-3d-cpu';
import {
  createNearFieldWaveGrid3D,
  getWaveEquation3DParameterValues
} from '../../src/wave-simulation/wave-equation-3d-grid';
import {createIcosphereMesh} from './mesh-3d-test-helpers';

test('matches CPU surface-velocity radiation across consecutive GPU submissions', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const startedAt = performance.now();
  const cellSize = 0.025; // m
  const nearField = createNearFieldWaveGrid3D({
    centre: [0, 0, 0],
    size: 40 * cellSize,
    cellSize,
    absorbingLayerCells: 4
  });
  const {grid, cellCount, absorbingLayerCells, faceAdmittances} = nearField;
  const mesh = createIcosphereMesh(3 * cellSize, 3);
  const {solid, solidCellCount} = voxelizeTriangleMesh(mesh, grid);
  const cellMaterials = createCellMaterials3D(grid);
  applySolidToCellMaterials(cellMaterials, solid);
  expect(solidCellCount).toBeGreaterThan(0);

  const stepCount = 64;
  const pulseCentre = 52 * grid.timeStep;
  const pulseWidth = 10 * grid.timeStep;
  // Drive uniform outward velocity in m/s with a Gaussian. Its Fourier envelope is
  // exp(−(2πfσ)²/2), with σ in seconds. The direct wave spans the submission boundary.
  expect(3 / (2 * Math.PI * pulseWidth)).toBeLessThan(nearField.maximumValidFrequency);
  const source = createSurfaceVelocitySource(createTriangleSurfaceSamples(mesh), (time, target) => {
    const phase = (time - pulseCentre) / pulseWidth;
    target.fill(0.01 * Math.exp(-0.5 * phase ** 2));
  });
  const injector = new SurfaceVelocityInjector3D({grid, source, cellMaterials});
  const cpuInjector = new SurfaceVelocityInjector3D({grid, source, cellMaterials});
  expect(injector.unmappedSampleCount).toBe(0);
  expect(injector.cellIndices.length).toBeGreaterThan(0);

  const materialAdmittances = Float32Array.of(0, 0); // Dimensionless rigid obstacle.
  const simulator = new WaveEquation3DSimulator({...nearField, cellMaterials, materialAdmittances});
  const receiverCells = Uint32Array.of(
    simulator.getCellIndexAtPosition([0.2, 0, 0]),
    simulator.getCellIndexAtPosition([0.2, 0.2, 0.2])
  );
  const sourceValues = new Float32Array(stepCount * injector.cellIndices.length);
  const cpuSamples = new Float64Array(stepCount * receiverCells.length);
  const zeroField = new Float32Array(cellCount);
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

  async function readSamples(buffer: Buffer) {
    const bytes = await buffer.readAsync();
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }

  try {
    const initialCurrent = createBuffer('initial-current', zeroField);
    const initialPrevious = createBuffer('initial-previous', zeroField);
    const outputCurrent = createBuffer('current', zeroField);
    const outputPrevious = createBuffer('previous', zeroField);
    const samplesBuffer = createBuffer('samples', new Float32Array(cpuSamples.length));
    const sourceCellsBuffer = createBuffer('source-cells', injector.cellIndices);
    const sourceValuesBuffer = createBuffer('source-values', sourceValues);
    const receiverCellsBuffer = createBuffer('receiver-cells', receiverCells);
    const materialsBuffer = createBuffer('materials', cellMaterials);
    const admittancesBuffer = createBuffer('admittances', materialAdmittances);
    const parametersBuffer = createBuffer(
      'parameters',
      getWaveEquation3DParameterValues({faceAdmittances})
    );
    for (let submission = 0; submission < 2; submission++) {
      const firstStepIndex = submission * stepCount;
      injector.fillSourceValues(firstStepIndex, stepCount, sourceValues);
      sourceValuesBuffer.write(sourceValues);
      const graph = new GPUCommandGraph(device);
      graph.add(
        new GPUWaveEquation3D({
          grid,
          stepCount,
          absorbingLayerCells,
          output: {
            current: createView(graph, outputCurrent, 'float32'),
            previous: createView(graph, outputPrevious, 'float32')
          },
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
        })
      );
      const compiled = graph.compile();
      try {
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        for (let stepOffset = 0; stepOffset < stepCount; stepOffset++) {
          // GPU receiver sample n records pⁿ before the update to pⁿ⁺¹.
          for (let receiverIndex = 0; receiverIndex < receiverCells.length; receiverIndex++) {
            cpuSamples[stepOffset * receiverCells.length + receiverIndex] = simulator.sampleCell(
              receiverCells[receiverIndex]
            );
          }
          simulator.step(1);
          cpuInjector.injectStep(simulator, firstStepIndex + stepOffset);
        }
        const gpuSamples = await readSamples(samplesBuffer);
        expect(gpuSamples.length).toBe(cpuSamples.length);
        for (let receiverIndex = 0; receiverIndex < receiverCells.length; receiverIndex++) {
          let peak = 0;
          let maximumError = 0;
          for (let stepOffset = 0; stepOffset < stepCount; stepOffset++) {
            const sampleIndex = stepOffset * receiverCells.length + receiverIndex;
            peak = Math.max(peak, Math.abs(cpuSamples[sampleIndex]));
            maximumError = Math.max(
              maximumError,
              Math.abs(gpuSamples[sampleIndex] - cpuSamples[sampleIndex])
            );
          }
          const context = `submission ${submission + 1}, receiver ${receiverIndex + 1}`;
          console.log({context, peakPascals: peak, maximumErrorPascals: maximumError});
          expect(peak, context).toBeGreaterThan(0);
          expect(maximumError, context).toBeLessThanOrEqual(2e-4 * peak);
        }
      } finally {
        compiled.destroy();
      }
    }
    console.log({runtimeMilliseconds: performance.now() - startedAt});
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}, 30_000);
