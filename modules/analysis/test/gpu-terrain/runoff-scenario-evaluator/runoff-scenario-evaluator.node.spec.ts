// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPUEnsembleCMAESBatch} from '../../../src/analysis-core/cma-es/index';
import {
  createGPUTerrainRunoffCMAESModel,
  getGPUTerrainRunoffForcingParameterValues,
  GPUTerrainRunoffMultilevelMonteCarlo,
  type GPUTerrainRunoffMultilevelMonteCarloProps
} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/index';
import {getPrepareRunoffScenarioWGSL} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/terrain-runoff-scenario-kernels';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  getDeclaredNodes
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  makeMonteCarloFixture,
  makeRunoffLevelFixture,
  type RunoffTestAllocate
} from './runoff-scenario-fixture';
import {
  getClosedBasinLedger,
  getPairOfSamplesMoments,
  getVolumeObjective
} from './runoff-scenario-reference';

function makeDeclarationFixture() {
  const context = createKernelAuditContext('runoff-scenario-declaration');
  const allocate: RunoffTestAllocate = (name, format, length) =>
    context.graph.createDataView(
      context.graph.importBuffer({id: name, usage: Buffer.STORAGE, byteLength: 4 * length}),
      {format, length}
    );
  return {context, allocate, props: makeMonteCarloFixture(allocate)};
}

it('checks the reference on a dry closed basin with infiltration and unequal area support', () => {
  expect(getClosedBasinLedger(4, 0.5, 0.375)).toEqual({
    initialStorage: 0,
    rainIn: 0.75,
    infiltrationLoss: 0.25,
    outflow: 0,
    stored: 0.5,
    residual: 0
  });
  expect(getClosedBasinLedger(3, 0.5, 0.375).stored - 0.5).toBe(-0.125);
  expect(getClosedBasinLedger(4, 0.5, 0.0625).stored).toBe(0);
  expect(getVolumeObjective([0.25, 0.5], [0.25, 0.375])).toBe(1 / 128);
  expect(getPairOfSamplesMoments(-0.125, -0.25)).toEqual({mean: -0.1875, variance: 1 / 128});
});

it('refuses invalid uniform forcing records and a missing CMA-ES binder', () => {
  expect(Array.from(getGPUTerrainRunoffForcingParameterValues({rainfallRate: 0.25}))).toEqual([
    0.25, 0
  ]);
  expect(() => getGPUTerrainRunoffForcingParameterValues({rainfallRate: -1})).toThrow(
    /^TerrainRunoffScenario rainfallRate must be a finite number in \[0,/
  );
  expect(() =>
    getGPUTerrainRunoffForcingParameterValues({rainfallRate: 1, rainfallRateRange: NaN})
  ).toThrow(/^TerrainRunoffScenario rainfallRateRange must be a finite number in \[0,/);
  expect(() =>
    getGPUTerrainRunoffForcingParameterValues({rainfallRate: 3e38, rainfallRateRange: 3e38})
  ).toThrow(/^TerrainRunoffScenario rainfallRate \+ rainfallRateRange must be a finite number/);
  expect(() => createGPUTerrainRunoffCMAESModel(undefined as never)).toThrow(
    /^terrain-runoff-cma-es bindScenario must supply a graph workspace binder/
  );
  expect(() =>
    createGPUTerrainRunoffCMAESModel(() => {
      throw new Error('unused');
    }, -1)
  ).toThrow(/^terrain-runoff-cma-es forcingSeed .*\[0, 4294967295\]/);
  expect(() =>
    createGPUTerrainRunoffCMAESModel(
      () => {
        throw new Error('unused');
      },
      0,
      ' '
    )
  ).toThrow(/^terrain-runoff-cma-es id must be a nonempty graph declaration namespace/);
});

it('refuses inconsistent grids, times, workspace layouts and excessive budgets at construction', () => {
  const {context, props} = makeDeclarationFixture();
  try {
    const {coarse, fine, output} = props;
    const check = (overrides: Partial<GPUTerrainRunoffMultilevelMonteCarloProps>, rule: RegExp) =>
      expect(() => new GPUTerrainRunoffMultilevelMonteCarlo({...props, ...overrides})).toThrow(
        rule
      );
    check(
      {pilotSampleCount: 1},
      /^terrain-runoff-multilevel-monte-carlo pilotSampleCount .*\[2, 8\]/
    );
    check(
      {maximumSampleCount: 9},
      /^terrain-runoff-multilevel-monte-carlo maximumSampleCount .*\[2, 8\]/
    );
    check(
      {forcing: coarse.parameters},
      /^terrain-runoff-multilevel-monte-carlo forcing must have 2 rows/
    );
    check(
      {forcing: context.view('uint32', 2) as unknown as GraphDataView<'float32'>},
      /^terrain-runoff-multilevel-monte-carlo forcing must be packed, uint32-aligned float32/
    );
    check({output: {...output, responses: output.mean}}, /output.responses must have 16 rows/);
    const unsupportedStatus = {...output.status, complete: context.view('uint32', 1)};
    check({output: {...output, status: unsupportedStatus}}, /output.status.complete has no writer/);
    check({coarse: {...coarse, timeStep: 0}}, /coarse timeStep must be a finite number/);
    check({coarse: {...coarse, observations: []}}, /coarse observations.length .*\[1, 4\]/);
    check(
      {coarse: {...coarse, observations: [{...coarse.observations[0], stepCount: 0}]}},
      /coarse observations\[0\].stepCount .*\[1, 256\]/
    );
    check({fine: {...fine, timeStep: 0.25}}, /observation[s] must match in physical time/);
    check({fine: {...fine, boundary: 'open'}}, /coarse.boundary and fine.boundary must match/);
    check(
      {fine: {...fine, grid: {...fine.grid, affine: [1, 0, 1, 0, -1, 0]}}},
      /fine.grid must be an integer subdivision/
    );
    check(
      {fine: {...fine, grid: {...fine.grid, pixelInterpretation: 'point'}}},
      /fine grid.pixelInterpretation must be area/
    );
    check(
      {fine: {...fine, grid: {...fine.grid, width: 65536}}},
      /fine grid cell count .*\[1, 65536\]/
    );
    check(
      {
        fine: {
          ...fine,
          grid: {...fine.grid, coordinateReferenceSystem: {authority: 'EPSG:32610'}}
        }
      },
      /coarse.grid and fine.grid .*must share a coordinate reference system/
    );
    check(
      {fine: {...fine, parameterTemplate: props.parameters as unknown as GraphDataView<'float32'>}},
      /fine parameterTemplate must have 10 rows/
    );
    check(
      {
        pilotSampleCount: 8,
        maximumSampleCount: 8,
        output: {...output, responses: context.view('float32', 64)},
        coarse: {...coarse, observations: [{...coarse.observations[0], stepCount: 128}]},
        fine: {...fine, observations: [{...fine.observations[0], stepCount: 256}]}
      },
      /estimated command node count .*32768/
    );
  } finally {
    context.device.destroy();
  }
});

it('identifies the qualified ports when a parameter template aliases its workspace', () => {
  const {context, props} = makeDeclarationFixture();
  try {
    expect(
      () =>
        new GPUTerrainRunoffMultilevelMonteCarlo({
          ...props,
          coarse: {...props.coarse, parameterTemplate: props.coarse.parameters}
        })
    ).toThrow(/coarse\.parameters conflicts with coarse\.parameterTemplate/);
  } finally {
    context.device.destroy();
  }
});

it('rejects repeated depth storage across otherwise disjoint, time-matched observations', () => {
  const {context, props, allocate} = makeDeclarationFixture();
  try {
    const coarse = makeRunoffLevelFixture(allocate, 'coarse-two-times', false, [1, 2]);
    const fine = makeRunoffLevelFixture(allocate, 'fine-two-times', true, [2, 4]);
    expect(() => new GPUTerrainRunoffMultilevelMonteCarlo({...props, coarse, fine})).not.toThrow();
    const [first, second] = coarse.observations;
    const observations = [first, {...second, state: {...second.state, depth: first.state.depth}}];
    expect(
      () =>
        new GPUTerrainRunoffMultilevelMonteCarlo({
          ...props,
          coarse: {...coarse, observations},
          fine
        })
    ).toThrow(
      /coarse\.observations\[1\]\.depth must use a distinct buffer; conflicts with coarse\.observations\[0\]\.depth/
    );
  } finally {
    context.device.destroy();
  }
});

it.each([
  {metadata: {authority: 'EPSG:4326'}, rule: /must identify planar linear coordinates/},
  {
    metadata: {
      projectionJson: {
        type: 'EngineeringCRS',
        coordinate_system: {
          axis: [{unit: 'foot'}, {unit: 'foot'}]
        }
      }
    },
    rule: /horizontal units must agree/
  }
])('rejects non-metre coordinates at both adapter entry points', ({metadata, rule}) => {
  const {context, props} = makeDeclarationFixture();
  try {
    const coarse = {
      ...props.coarse,
      grid: {...props.coarse.grid, coordinateReferenceSystem: metadata}
    };
    const fine = {...props.fine, grid: {...props.fine.grid, coordinateReferenceSystem: metadata}};
    expect(() => new GPUTerrainRunoffMultilevelMonteCarlo({...props, coarse, fine})).toThrow(rule);
    const model = createGPUTerrainRunoffCMAESModel(() => ({
      level: coarse,
      forcing: props.forcing,
      observedVolume: context.view('float32', 1)
    }));
    expect(() =>
      model({
        graph: context.graph,
        parameterCount: 1,
        populationSize: 2,
        parameters: context.view('float32', 2),
        seed: context.view('uint32', 1),
        scores: context.view('float32', 2)
      })
    ).toThrow(rule);
  } finally {
    context.device.destroy();
  }
});

it('accepts rounding in decimal affine subdivision and refuses a shifted origin', () => {
  const {context, props, allocate} = makeDeclarationFixture();
  try {
    const coarse = makeRunoffLevelFixture(allocate, 'decimal-coarse', false, [1], {cellSize: 0.3});
    const fine = makeRunoffLevelFixture(allocate, 'decimal-fine', true, [1], {
      width: 3,
      height: 3,
      cellSize: 0.1,
      timeStep: coarse.timeStep
    });
    expect(() => new GPUTerrainRunoffMultilevelMonteCarlo({...props, coarse, fine})).not.toThrow();
    const shifted = {...fine, grid: {...fine.grid, affine: [0.1, 0, 1e-9, 0, -0.1, 0] as const}};
    expect(
      () => new GPUTerrainRunoffMultilevelMonteCarlo({...props, coarse, fine: shifted})
    ).toThrow(/fine.grid must be an integer subdivision/);
  } finally {
    context.device.destroy();
  }
});

it('preflights a fine texture from another graph and permits retry with the same IDs', () => {
  const {context, props} = makeDeclarationFixture();
  try {
    const {device, graph} = context;
    const makeBand = (owner: GPUCommandGraph): GPURasterBand<'float32'> => {
      const texture = owner.createTransientTexture({
        id: 'fine-dem-texture',
        width: 2,
        height: 2,
        format: 'r32float',
        usage: Texture.SAMPLE
      });
      return {
        id: 'fine-dem',
        format: 'float32',
        storage: {
          kind: 'texture',
          view: owner.createTextureView(texture)
        }
      };
    };
    const foreign = makeBand(new GPUCommandGraph(device));
    const local = makeBand(graph);
    const before = getAuditResourceCounts(context);
    const bad = new GPUTerrainRunoffMultilevelMonteCarlo({
      ...props,
      fine: {...props.fine, elevation: foreign}
    });
    expect(() => bad.getCommandNodes(graph)).toThrow(
      /fine\.elevation views must belong to the target graph/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const corrected = new GPUTerrainRunoffMultilevelMonteCarlo({
      ...props,
      fine: {...props.fine, elevation: local}
    });
    expect(corrected.getCommandNodes(graph).length).toBeGreaterThan(0);
  } finally {
    context.device.destroy();
  }
});

it('checks fine solver scratch limits before any valid coarse workspace is declared', () => {
  const {context, props} = makeDeclarationFixture();
  const limits = context.device.limits;
  const originalLimit = limits.maxStorageBufferBindingSize;
  try {
    const contributor = new GPUTerrainRunoffMultilevelMonteCarlo(props);
    const before = getAuditResourceCounts(context);
    Object.defineProperty(limits, 'maxStorageBufferBindingSize', {value: 64});
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(/fine runoff cell scratch/);
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(limits, 'maxStorageBufferBindingSize', {value: originalLimit});
    expect(contributor.getCommandNodes(context.graph).length).toBeGreaterThan(0);
  } finally {
    context.device.destroy();
  }
});

it('accepts the estimator’s disjoint aligned output views sharing one buffer', () => {
  const {context, props} = makeDeclarationFixture();
  try {
    const buffer = context.buffer(260);
    const mean = context.graph.createDataView(buffer, {format: 'float32', length: 2});
    const estimate = context.graph.createDataView(buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 256
    });
    const contributor = new GPUTerrainRunoffMultilevelMonteCarlo({
      ...props,
      output: {...props.output, mean, estimate}
    });
    expect(contributor.getCommandNodes(context.graph).length).toBeGreaterThan(0);
  } finally {
    context.device.destroy();
  }
});

it('keeps estimator publications separate from borrowed runoff inputs', () => {
  const {context, props} = makeDeclarationFixture();
  try {
    expect(
      () =>
        new GPUTerrainRunoffMultilevelMonteCarlo({
          ...props,
          output: {...props.output, mean: props.forcing}
        })
    ).toThrow(/mean conflicts with forcing/);
  } finally {
    context.device.destroy();
  }
});

it('declares the bounded path table and estimator using the captured level shapes', () => {
  const {context, props} = makeDeclarationFixture();
  try {
    const contributor = new GPUTerrainRunoffMultilevelMonteCarlo(props);
    props.fine.observations[0].stepCount = 99;
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(({id}) => id.endsWith('-prepare'))).toHaveLength(12);
    expect(nodes.some(({id}) => id.includes('step-2-'))).toBe(false);
    expect(nodes.at(-1)?.id).toContain('-estimator-publish-summary');
    const candidateWGSL = getPrepareRunoffScenarioWGSL(false, 2);
    const coupledWGSL = getPrepareRunoffScenarioWGSL(true, undefined);
    const counterAddress = 'scenario, SAMPLE_INDEX, 0u, 0u';
    expect(candidateWGSL).toContain(counterAddress);
    expect(coupledWGSL).toContain(counterAddress);
    expect(candidateWGSL).toContain('multipliersOffset + 2u');
    expect(candidateWGSL).toContain('let seed = FORCING_SEED');
    expect(candidateWGSL).not.toContain('seedWords[');
    expect(coupledWGSL).toContain('seedWordsOffset + 1u');
  } finally {
    context.device.destroy();
  }
});

it('refuses a CMA-ES population with more than the one rainfall parameter at declaration', () => {
  const {context} = makeDeclarationFixture();
  try {
    const model = createGPUTerrainRunoffCMAESModel(() => {
      throw new Error('binder should not be called');
    });
    expect(() =>
      model({
        graph: context.graph,
        parameterCount: 2,
        populationSize: 2,
        parameters: context.view('float32', 4),
        seed: context.view('uint32', 1),
        scores: context.view('float32', 2)
      })
    ).toThrow(/^terrain-runoff-cma-es parameterCount .*\[1, 1\]/);
  } finally {
    context.device.destroy();
  }
});

it.each([
  'default',
  'caller-supplied'
] as const)('declares two named CMA-ES batches over aligned score slices with a %s namespace', namespace => {
  const {context, allocate} = makeDeclarationFixture();
  const {graph} = context;
  try {
    const scoreBuffer = context.buffer(264, 'shared-cma-es-scores');
    for (const [batchIndex, byteOffset] of [0, 256].entries()) {
      const id = `runoff-fit-${batchIndex}`;
      const level = makeRunoffLevelFixture(allocate, id, false, [1]);
      const forcing = allocate(`${id}-forcing`, 'float32', 2);
      const observedVolume = allocate(`${id}-observed-volume`, 'float32', 1);
      const batch = new GPUEnsembleCMAESBatch({
        id,
        parameterCount: 1,
        populationSize: 2,
        parameters: allocate(`${id}-population`, 'float32', 2),
        seed: allocate(`${id}-seed`, 'uint32', 1),
        scores: graph.createDataView(scoreBuffer, {format: 'float32', length: 2, byteOffset}),
        maximumModelCommandNodes: 256,
        addModelNodes: createGPUTerrainRunoffCMAESModel(
          () => ({level, forcing, observedVolume}),
          0,
          namespace === 'caller-supplied' ? id : undefined
        )
      });
      const before = getAuditResourceCounts(context).nodes;
      expect(() => graph.add(batch)).not.toThrow();
      expect(getAuditResourceCounts(context).nodes).toBeGreaterThan(before);
      const nodes = getDeclaredNodes(context).slice(before) as {id: string}[];
      const modelId = namespace === 'caller-supplied' ? id : 'terrain-runoff-cma-es';
      expect(nodes.map(node => node.id)).toContain(
        `${modelId.length}-${modelId}-${scoreBuffer.id}-byte-${byteOffset}-candidate-0-observation-0-response`
      );
    }
  } finally {
    context.device.destroy();
  }
});
