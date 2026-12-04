// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUTerrainSlopeStabilityParameterValues,
  GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH,
  GPUTerrainSlopeStability,
  type GPUTerrainSlopeStabilityProps
} from '../../../src/gpu-terrain/slope-stability/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computeSlopeStabilityReference, DRY_SOIL} from './slope-stability-oracle';

const ID = 'stability-test';

function makeProps(graph: GPUCommandGraph): GPUTerrainSlopeStabilityProps {
  return {
    id: ID,
    grid: makeGPURasterMetadata({width: 2, height: 2}),
    slope: {
      id: 'slope',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'slope', 'float32', 4)},
      validity: createTransientView(graph, 'slope-validity', 'uint32', 4)
    },
    parameters: createTransientView(graph, 'soil', 'float32', 7),
    output: {
      factorOfSafety: createTransientView(graph, 'factor', 'float32', 4),
      validity: createTransientView(graph, 'validity', 'uint32', 4),
      status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}
    }
  };
}

it('derives the binary64 oracle from dry, saturated and layered force balances', () => {
  // At 45°, the dry stress balance is (4 + 16) / 16; saturated is (4 + 10) / 20.
  expect(computeSlopeStabilityReference(45, DRY_SOIL)).toBeCloseTo(1.25, 14);
  expect(computeSlopeStabilityReference(45, {...DRY_SOIL, waterTableFraction: 1})).toBeCloseTo(
    0.7,
    14
  );
  expect(computeSlopeStabilityReference(45, {...DRY_SOIL, waterTableFraction: 0.5})).toBeCloseTo(
    17 / 18,
    14
  );
  expect(computeSlopeStabilityReference(45, {...DRY_SOIL, soilDepth: 4})).toBeCloseTo(1.125, 14);
  expect(
    computeSlopeStabilityReference(200, {...DRY_SOIL, cohesion: 0}, {units: 'percent'})
  ).toBeCloseTo(0.5, 14);
  expect(
    computeSlopeStabilityReference(45, {...DRY_SOIL, cohesion: 0, frictionAngleDegrees: 0})
  ).toBe(0);
  expect(computeSlopeStabilityReference(0, DRY_SOIL)).toBeNaN();
  expect(computeSlopeStabilityReference(45, {...DRY_SOIL, soilDepth: 0})).toBeNaN();
  expect(computeSlopeStabilityReference(10, DRY_SOIL, {noDataValue: 10, scale: 2})).toBeNaN();
  expect(computeSlopeStabilityReference(Math.fround(0.1), DRY_SOIL, {noDataValue: 0.1})).toBeNaN();
  expect(computeSlopeStabilityReference(10, DRY_SOIL, {scale: 0.1, offset: -1})).toBeNaN();
  expect(computeSlopeStabilityReference(90 - 2 ** -17, DRY_SOIL, {offset: 2 ** -18})).toBeNaN();
});

it('packs the seven scenario words and validates the physical ranges in float32', () => {
  expect(() => getGPUTerrainSlopeStabilityParameterValues(null as never)).toThrow(
    /^terrain-slope-stability settings must provide one soil record/
  );
  expect(GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH).toBe(7);
  expect(
    getGPUTerrainSlopeStabilityParameterValues({...DRY_SOIL, waterTableFraction: 0.5})
  ).toEqual(Float32Array.of(2, 16, 20, 10, 4, 45, 0.5));
  const invalid: [Partial<typeof DRY_SOIL>, string][] = [
    [{soilDepth: 1e-100}, 'soilDepth must be positive in float32'],
    [{soilDepth: -1}, 'soilDepth must be a finite number'],
    [{unsaturatedUnitWeight: 0}, 'unsaturatedUnitWeight must be positive in float32'],
    [{saturatedUnitWeight: 15}, 'saturatedUnitWeight must be at least unsaturatedUnitWeight'],
    [{waterUnitWeight: 20}, 'saturatedUnitWeight must be at least unsaturatedUnitWeight'],
    [{waterUnitWeight: 0}, 'waterUnitWeight must be positive in float32'],
    [{cohesion: -1}, 'cohesion must be a finite number'],
    [{cohesion: Number.MAX_VALUE}, 'cohesion must be a finite number'],
    [{frictionAngleDegrees: 89.999999}, 'frictionAngleDegrees must be less than 90 in float32'],
    [{waterTableFraction: 1.25}, 'waterTableFraction must be a finite number'],
    [{waterTableFraction: NaN}, 'waterTableFraction must be a finite number']
  ];
  for (const [override, message] of invalid) {
    expect(() => getGPUTerrainSlopeStabilityParameterValues({...DRY_SOIL, ...override})).toThrow(
      new RegExp(`^terrain-slope-stability ${message}`)
    );
  }
});

it('refuses malformed bands, batch layouts and caller-owned destinations with named limits', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const {slope, output} = props;
    const shortFloat = createTransientView(graph, 'short-float', 'float32', 3);
    const shortWord = createTransientView(graph, 'short-word', 'uint32', 3);
    const batch = createTransientView(graph, 'batch', 'uint32', 2);
    const scenarioBatch = {cellCount: 4, scenariosPerBatch: 1, batch};
    const refuses = (overrides: Partial<GPUTerrainSlopeStabilityProps>, message: RegExp) =>
      expect(() => new GPUTerrainSlopeStability({...props, ...overrides})).toThrow(message);

    refuses({grid: null as never}, /^stability-test grid must provide raster metadata/);
    refuses(
      {grid: {...props.grid, width: 0}},
      /^stability-test grid dimensions must be positive integers/
    );
    refuses(
      {grid: {...props.grid, affine: [1, 0, 0, 0, -1, NaN]}},
      /^stability-test grid affine must be six finite values/
    );
    refuses(
      {slopeUnits: 'radians' as never},
      /^stability-test slopeUnits must be degrees or percent/
    );
    refuses(
      {slope: null as never},
      /^stability-test slope must provide a float32 raster buffer band/
    );
    refuses({slope: {...slope, id: ''}}, /^stability-test slope\.id must be a nonempty/);
    refuses(
      {slope: {...slope, format: 'uint32'} as never},
      /^stability-test slope\.format must be float32/
    );
    refuses(
      {slope: {...slope, storage: null as never}},
      /^stability-test slope\.storage must provide a buffer view/
    );
    refuses(
      {slope: {...slope, storage: {kind: 'texture'}} as never},
      /^stability-test slope\.storage\.kind must be buffer/
    );
    refuses(
      {slope: {...slope, scale: Infinity}},
      /^stability-test slope\.scale must be a finite number/
    );
    refuses(
      {slope: {...slope, offset: NaN}},
      /^stability-test slope\.offset must be a finite number/
    );
    refuses(
      {slope: {...slope, noDataValue: Infinity}},
      /^stability-test slope\.noDataValue must be a finite number/
    );
    refuses(
      {slope: {...slope, storage: {kind: 'buffer', values: shortWord as never}}},
      /^stability-test slope\.storage\.values must be packed/
    );
    refuses(
      {slope: {...slope, storage: {kind: 'buffer', values: shortFloat}}},
      /^stability-test slope\.storage\.values must hold at least 4 rows/
    );
    refuses(
      {slope: {...slope, validity: shortFloat as never}},
      /^stability-test slope\.validity must be packed/
    );
    refuses(
      {slope: {...slope, validity: shortWord}},
      /^stability-test slope\.validity must hold at least 4 rows/
    );
    refuses({parameters: shortWord as never}, /^stability-test parameters must be packed/);
    refuses({parameters: shortFloat}, /^stability-test parameters must hold at least 7 rows/);
    refuses(
      {output: null as never},
      /^stability-test output must provide factorOfSafety and validity/
    );
    refuses(
      {output: {...output, factorOfSafety: shortWord as never}},
      /^stability-test output\.factorOfSafety must be packed/
    );
    refuses(
      {output: {...output, factorOfSafety: shortFloat}},
      /^stability-test output\.factorOfSafety must hold at least 4 rows/
    );
    refuses(
      {output: {...output, validity: shortFloat as never}},
      /^stability-test output\.validity must be packed/
    );
    refuses(
      {output: {...output, validity: shortWord}},
      /^stability-test output\.validity must hold at least 4 rows/
    );
    refuses(
      {output: {...output, status: null as never}},
      /^stability-test output\.status must be a record/
    );
    refuses(
      {output: {...output, status: {complete: shortFloat as never}}},
      /^stability-test output\.status\.complete must be packed/
    );
    refuses(
      {output: {...output, status: {complete: shortWord}}},
      /^stability-test output\.status\.complete must have 1 rows/
    );
    refuses(
      {output: {...output, status: {overflow: shortWord} as never}},
      /^stability-test output\.status\.overflow has no writer/
    );
    refuses(
      {output: {...output, factorOfSafety: slope.storage.values}},
      /^stability-test outputs must not share buffers with inputs: output\.factorOfSafety conflicts with slope\.storage\.values/
    );
    const overlappingComplete = graph.createDataView(output.validity.buffer, {
      format: 'uint32',
      length: 1
    });
    refuses(
      {output: {...output, status: {complete: overlappingComplete}}},
      /^stability-test .*output\.validity.*output\.status\.complete/
    );
    refuses({scenarioBatch: null as never}, /^stability-test scenarioBatch must provide/);
    refuses(
      {scenarioBatch: {...scenarioBatch, scenariosPerBatch: 0}},
      /^stability-test scenarioBatch\.scenariosPerBatch must be an integer/
    );
    refuses(
      {scenarioBatch: {...scenarioBatch, scenariosPerBatch: 2 ** 30}},
      /^stability-test scenarioBatch\.scenariosPerBatch must be an integer/
    );
    refuses(
      {scenarioBatch: {...scenarioBatch, batch: shortFloat as never}},
      /^stability-test scenarioBatch\.batch must be packed/
    );
    refuses(
      {scenarioBatch: {...scenarioBatch, batch: shortWord}},
      /^stability-test scenarioBatch\.batch must have 2 rows/
    );
    refuses(
      {scenarioBatch: {...scenarioBatch, scenariosPerBatch: 2}},
      /^stability-test parameters must hold at least 14 rows/
    );
    refuses(
      {scenarioBatch},
      /^stability-test output\.status\.complete requires a standalone soil record/
    );
    const contributor = new GPUTerrainSlopeStability(props);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      /^stability-test views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('retains the captured band, grid, status and scenario layouts when declaring the kernel', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    props.slopeUnits = 'percent';
    props.slope.scale = 0.1;
    props.slope.offset = -1;
    const originalSlope = props.slope.storage.values;
    const standalone = new GPUTerrainSlopeStability(props);
    expect(standalone.factorOfSafetyUnits).toBe('dimensionless');
    const batch = createTransientView(graph, 'batch', 'uint32', 2);
    const scenarioProps: GPUTerrainSlopeStabilityProps = {
      ...props,
      id: 'stability-batch-test',
      parameters: createTransientView(graph, 'scenario-soil', 'float32', 14),
      scenarioBatch: {cellCount: 4, scenariosPerBatch: 2, batch},
      output: {
        factorOfSafety: createTransientView(graph, 'scenario-factors', 'float32', 8),
        validity: createTransientView(graph, 'scenario-validity', 'uint32', 8)
      }
    };
    const scenarios = new GPUTerrainSlopeStability(scenarioProps);
    expect(
      () =>
        new GPUTerrainSlopeStability({
          ...scenarioProps,
          grid: {...scenarioProps.grid, width: 3, height: 1}
        })
    ).toThrow(
      /^stability-batch-test scenarioBatch\.cellCount must equal grid\.width \* grid\.height \(3\)/
    );
    props.grid.width = 500;
    props.slope.storage.values = createTransientView(graph, 'replacement-slope', 'float32', 1);
    props.slope.validity = undefined;
    props.slopeUnits = 'degrees';
    props.output.status!.complete = undefined;
    scenarioProps.scenarioBatch!.scenariosPerBatch = 3;

    const standaloneNodes = standalone.getCommandNodes(graph);
    const scenarioNodes = scenarios.getCommandNodes(graph);
    expect(standaloneNodes).toHaveLength(1);
    expect(scenarioNodes).toHaveLength(1);
    expect(standaloneNodes[0].resources).toContainEqual({
      buffer: originalSlope,
      usage: 'storage-read'
    });
    const [standaloneKernel, scenarioKernel] = getGPUCommandNodeKernelSources([
      ...standaloneNodes,
      ...scenarioNodes
    ]);
    expect(standaloneKernel.source).toContain('let grade = slopeValue * 0.01;');
    expect(standaloneKernel.source).toContain('slopeValidity[slopeValidityOffset + cellIndex]');
    expect(standaloneKernel.source).toContain('completeWord[completeWordOffset] =');
    expect(standaloneKernel.source).toContain('calibrateSlopeWord(rawSlopeWord,');
    expect(standaloneKernel.source).toContain(
      'let productWord = roundSlopeCalibrationWord(product,'
    );
    expect(standaloneKernel.constants['INVOCATION_COUNT']).toBe(4);
    expect(scenarioKernel.constants['INVOCATION_COUNT']).toBe(8);
    expect(scenarioKernel.constants['CELL_COUNT']).toBe(4);
    expect(scenarioKernel.source).toContain('scenarioLane >= batchWords[batchWordsOffset + 1u]');
    expect(scenarioKernel.source).toContain('scenarioLane * 7u');
    expect(scenarioKernel.source).toContain('index % CELL_COUNT');
  } finally {
    device.destroy();
  }
});

it('reads the slope storage discriminator and value view once at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const slopeValues = props.slope.storage.values;
    let kindReads = 0;
    let valuesReads = 0;
    props.slope.storage = {
      get kind(): 'buffer' {
        kindReads++;
        if (kindReads > 1) throw new Error('kind read after capture');
        return 'buffer';
      },
      get values() {
        valuesReads++;
        if (valuesReads > 1) throw new Error('values read after capture');
        return slopeValues;
      }
    };
    const contributor = new GPUTerrainSlopeStability(props);
    expect(contributor.getCommandNodes(graph)[0].resources).toContainEqual({
      buffer: slopeValues,
      usage: 'storage-read'
    });
    expect([kindReads, valuesReads]).toEqual([1, 1]);
  } finally {
    device.destroy();
  }
});
