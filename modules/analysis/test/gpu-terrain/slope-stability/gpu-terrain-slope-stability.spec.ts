// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '../../../src/analysis-core/ensemble-fold/ensemble-fold-parameters';
import {
  GPUParameterBuffer,
  importGraphBuffer,
  validateSinglePackedView
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUScenarioEnsemble} from '../../../src/analysis-core/scenario-ensemble/index';
import {
  getGPUTerrainSlopeStabilityParameterValues,
  GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH,
  GPUTerrainSlopeStability,
  type GPUTerrainSlopeStabilityProps
} from '../../../src/gpu-terrain/slope-stability/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeSlopeStabilityReference, DRY_SOIL} from './slope-stability-oracle';

const UNTOUCHED_FACTOR = -123;
const UNTOUCHED_VALIDITY = 19;
const PARAMETER_COUNT = GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH;

function expectFactors(actual: number[], expected: number[]) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((factor, index) => {
    if (Number.isNaN(factor)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      // Keep the relative tolerance even for small nonzero factors so zero cannot pass.
      expect(Math.abs(actual[index] - factor)).toBeLessThanOrEqual(2e-5 * Math.abs(factor));
    }
  });
}

function allocateOwnedBuffers(device: Device) {
  const buffers: Buffer[] = [];
  return {
    input(values: Float32Array | Uint32Array) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return buffer;
    },
    output(length: number) {
      const buffer = createOutputBuffer(device, length);
      buffers.push(buffer);
      return buffer;
    },
    destroy() {
      for (const buffer of buffers.reverse()) buffer.destroy();
    }
  };
}

it('screens calibrated degree slopes and rewrites invalid outputs on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = allocateOwnedBuffers(device);
  const rawSlopes = [17.5, Math.fround(0.1), 20, -5, NaN, 40, -6, 0, Infinity, 30];
  const mask = [1, 1, 0, 1, 1, 1, 1, 7, 1, 1];
  const cellCount = rawSlopes.length;
  const grid = makeGPURasterMetadata({width: 5, height: 2});
  const settings = new GPUParameterBuffer(device, {
    id: 'soil',
    format: 'float32',
    length: PARAMETER_COUNT,
    values: getGPUTerrainSlopeStabilityParameterValues(DRY_SOIL)
  });
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const slopeBuffer = buffers.input(Float32Array.of(21, ...rawSlopes));
    const maskBuffer = buffers.input(Uint32Array.from(mask));
    const factorBuffer = buffers.output(cellCount + 2);
    const validityBuffer = buffers.output(cellCount + 1);
    const completeBuffer = buffers.output(1);
    factorBuffer.write(new Float32Array(cellCount + 2).fill(UNTOUCHED_FACTOR));
    validityBuffer.write(new Uint32Array(cellCount + 1).fill(UNTOUCHED_VALIDITY));
    const byteOffset = Float32Array.BYTES_PER_ELEMENT;
    const slopeView = graph.createDataView(
      importGraphBuffer(graph, 'slope', slopeBuffer, 'float32').buffer,
      {format: 'float32', length: cellCount, byteOffset}
    );
    const factorView = graph.createDataView(
      importGraphBuffer(graph, 'factors', factorBuffer, 'float32').buffer,
      {format: 'float32', length: cellCount + 1, byteOffset}
    );
    const calibration = {scale: 2, offset: 10, noDataValue: 0.1};
    graph.add(
      new GPUTerrainSlopeStability({
        grid,
        slope: {
          id: 'slope',
          format: 'float32',
          storage: {kind: 'buffer', values: slopeView},
          validity: importGraphBuffer(graph, 'slope-validity', maskBuffer, 'uint32'),
          ...calibration
        },
        parameters: settings.importToGraph(graph),
        output: {
          factorOfSafety: factorView,
          validity: importGraphBuffer(graph, 'validity', validityBuffer, 'uint32'),
          status: {complete: importGraphBuffer(graph, 'complete', completeBuffer, 'uint32')}
        }
      })
    );
    compiled = graph.compile();

    const saturated = {...DRY_SOIL, waterTableFraction: 1};
    const deeperDry = {...DRY_SOIL, soilDepth: 4, frictionAngleDegrees: 30};
    for (const soil of [DRY_SOIL, saturated, {...saturated, soilDepth: 0}, deeperDry]) {
      // The public packer rejects invalid depth. A direct parameter upload exercises GPU checks.
      const usableDepth = soil.soilDepth > 0;
      const words = getGPUTerrainSlopeStabilityParameterValues(usableDepth ? soil : saturated);
      if (!usableDepth) words[0] = 0;
      settings.write(words);
      submitGraph(device, compiled);
      const expected = rawSlopes.map((slope, index) =>
        computeSlopeStabilityReference(slope, soil, {...calibration, present: mask[index] !== 0})
      );
      const factors = await readFloat32(factorBuffer);
      if (soil === deeperDry) {
        // At 45° the driving stress is 32 kPa and the friction ratio is tan(30°).
        expect(factors[1]).toBeCloseTo(1 / 8 + 1 / Math.sqrt(3), 5);
      }
      expect(factors[2]).toBeNaN();
      expect(factors[0]).toBe(UNTOUCHED_FACTOR);
      expect(factors[cellCount + 1]).toBe(UNTOUCHED_FACTOR);
      expectFactors(factors.slice(1, cellCount + 1), expected);
      expect(await readUint32(validityBuffer)).toEqual([
        ...expected.map(factor => Number(Number.isFinite(factor))),
        UNTOUCHED_VALIDITY
      ]);
      expect(await readUint32(completeBuffer)).toEqual([Number(usableDepth)]);
    }
  } finally {
    compiled?.destroy();
    settings.destroy();
    buffers.destroy();
  }
});

const SLOPE_DOMAIN_CASES: {
  name: string;
  slopes: number[];
  slopeUnits: NonNullable<GPUTerrainSlopeStabilityProps['slopeUnits']>;
  calibration?: {scale?: number; offset?: number};
  soil: typeof DRY_SOIL;
  validity: number[];
  factors: number[];
}[] = [
  {
    name: 'separately rounds the decimal product at the flat boundary',
    slopes: [9, 10, 460, 910],
    slopeUnits: 'degrees',
    calibration: {scale: 0.1, offset: -1},
    soil: DRY_SOIL,
    validity: [0, 0, 1, 0],
    factors: [NaN, NaN, 1.25, NaN]
  },
  {
    name: 'rounds a calibration sum halfway to 90 degrees to the even word',
    slopes: [90 - 2 ** -17, 45 - 2 ** -18],
    slopeUnits: 'degrees',
    calibration: {offset: 2 ** -18},
    soil: DRY_SOIL,
    validity: [0, 1],
    factors: [NaN, 1.25]
  },
  {
    name: 'preserves a small positive friction ratio at the percent-rise limit',
    slopes: [100 * 2 ** 62, 100 * 2 ** 63, 100 * 2 ** 80],
    slopeUnits: 'percent',
    soil: {...DRY_SOIL, soilDepth: 2 ** 76, cohesion: 0},
    validity: [1, 0, 0],
    factors: [2 ** -62, NaN, NaN]
  }
];

it.each(SLOPE_DOMAIN_CASES)('$name', async ({
  slopes,
  slopeUnits,
  calibration,
  soil,
  validity,
  factors
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = allocateOwnedBuffers(device);
  const cellCount = slopes.length;
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const outputFactors = buffers.output(cellCount);
    const outputValidity = buffers.output(cellCount);
    graph.add(
      new GPUTerrainSlopeStability({
        grid: makeGPURasterMetadata({width: cellCount, height: 1}),
        slopeUnits,
        slope: {
          id: 'slope',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(
              graph,
              'slope',
              buffers.input(Float32Array.from(slopes)),
              'float32'
            )
          },
          ...calibration
        },
        parameters: importGraphBuffer(
          graph,
          'soil',
          buffers.input(getGPUTerrainSlopeStabilityParameterValues(soil)),
          'float32'
        ),
        output: {
          factorOfSafety: importGraphBuffer(graph, 'factors', outputFactors, 'float32'),
          validity: importGraphBuffer(graph, 'validity', outputValidity, 'uint32')
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(outputValidity)).toEqual(validity);
    const oracle = slopes.map(slope =>
      computeSlopeStabilityReference(slope, soil, {units: slopeUnits, ...calibration})
    );
    expectFactors(oracle, factors);
    expectFactors(await readFloat32(outputFactors), factors);
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('feeds lane-major percent slopes into GPUScenarioEnsemble with validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const slopes = [100, 200, 0, 50];
  const grid = makeGPURasterMetadata({width: 4, height: 1});
  const cellCount = slopes.length;
  const saturated = {...DRY_SOIL, waterTableFraction: 1};
  const soils = [
    DRY_SOIL,
    saturated,
    {...DRY_SOIL, soilDepth: 0},
    {...DRY_SOIL, waterTableFraction: 0.5},
    {...DRY_SOIL, cohesion: 0, frictionAngleDegrees: 0}
  ];
  const scenariosPerBatch = 2;
  const scenarios = soils.length;
  const batchLength = cellCount * scenariosPerBatch;
  const buffers = allocateOwnedBuffers(device);
  let ensemble: GPUScenarioEnsemble | undefined;
  try {
    const configuration = {cellCount, maximumIterations: scenarios, binCount: 8, thresholdCount: 0};
    const lengths = getGPUEnsembleFoldStateLengths(configuration);
    const batches = Array.from({length: 3}, (_, batchIndex) => {
      const words = new Float32Array(PARAMETER_COUNT * scenariosPerBatch);
      soils
        .slice(batchIndex * scenariosPerBatch, (batchIndex + 1) * scenariosPerBatch)
        .forEach((soil, lane) => {
          const usableDepth = soil.soilDepth > 0;
          const parameters = getGPUTerrainSlopeStabilityParameterValues(
            usableDepth ? soil : DRY_SOIL
          );
          if (!usableDepth) parameters[0] = 0;
          words.set(parameters, lane * PARAMETER_COUNT);
        });
      return {parameters: buffers.input(words)};
    });
    const values = batches.map(() => buffers.output(batchLength + 1));
    const validity = batches.map(() => buffers.output(batchLength + 1));
    for (const buffer of values) {
      buffer.write(new Float32Array(batchLength + 1).fill(UNTOUCHED_FACTOR));
    }
    for (const buffer of validity) {
      buffer.write(new Uint32Array(batchLength + 1).fill(UNTOUCHED_VALIDITY));
    }
    const summary = {
      validCount: buffers.output(cellCount),
      validity: buffers.output(cellCount),
      minimum: buffers.output(cellCount),
      maximum: buffers.output(cellCount),
      mean: buffers.output(cellCount),
      variance: buffers.output(cellCount),
      standardDeviation: buffers.output(cellCount),
      status: {
        iterationCount: buffers.output(1),
        iterationLimitReached: buffers.output(1),
        complete: buffers.output(1),
        approximation: buffers.output(1)
      }
    };
    ensemble = new GPUScenarioEnsemble({
      device,
      cellCount,
      scenarioCount: scenarios,
      scenariosPerBatch,
      scenarioOffset: 101,
      parameterCount: PARAMETER_COUNT,
      maximumModelCommandNodes: 1,
      seed: buffers.input(Uint32Array.of(27)),
      shared: {
        slope: {
          format: 'float32',
          length: cellCount,
          buffer: buffers.input(Float32Array.from(slopes))
        }
      },
      batches,
      addModelNodes: context => {
        const slopeValues = context.shared['slope'];
        validateSinglePackedView(slopeValues, ['float32'], 'stability-ensemble shared.slope');
        const {values: factorOfSafety, validity: scenarioValidity} = context.output;
        if (!scenarioValidity) throw new Error('stability-ensemble requires output.validity');
        return new GPUTerrainSlopeStability({
          grid,
          slope: {id: 'slope', format: 'float32', storage: {kind: 'buffer', values: slopeValues}},
          slopeUnits: 'percent',
          parameters: context.parameters,
          scenarioBatch: context,
          output: {factorOfSafety, validity: scenarioValidity}
        }).getCommandNodes(context.graph);
      },
      fold: {
        binCount: configuration.binCount,
        thresholdCount: configuration.thresholdCount,
        parameters: buffers.input(
          getGPUEnsembleFoldParameterValues(configuration, {
            histogramRange: [0, 8],
            momentUnitExponent: -12
          })
        ),
        state: {
          moments: buffers.output(lengths.moments),
          histogram: buffers.output(lengths.histogram),
          control: buffers.output(lengths.control),
          parameters: buffers.output(lengths.parameters)
        }
      },
      output: {values, validity, summary}
    });
    ensemble.submit();
    const expected = soils.map(soil =>
      slopes.map(slope => computeSlopeStabilityReference(slope, soil, {units: 'percent'}))
    );
    for (const [batchIndex, valueBuffer] of values.entries()) {
      const firstScenario = batchIndex * scenariosPerBatch;
      const live = expected.slice(firstScenario, firstScenario + scenariosPerBatch).flat();
      const factors = await readFloat32(valueBuffer);
      expectFactors(factors.slice(0, live.length), live);
      expect(factors.slice(live.length)).toEqual(
        new Array<number>(batchLength + 1 - live.length).fill(UNTOUCHED_FACTOR)
      );
      expect(await readUint32(validity[batchIndex])).toEqual([
        ...live.map(value => Number(Number.isFinite(value))),
        ...new Array<number>(batchLength + 1 - live.length).fill(UNTOUCHED_VALIDITY)
      ]);
    }
    expect(await readUint32(summary.validCount)).toEqual([4, 4, 0, 4]);
    expect(await readUint32(summary.validity)).toEqual([1, 1, 0, 1]);
  } finally {
    ensemble?.destroy();
    buffers.destroy();
  }
});
