// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import {
  GPUVegetationStandModel,
  type GPUVegetationStandModelProps
} from '../../../src/gpu-terrain/vegetation-stand/gpu-vegetation-stand-model';
import {
  getGPUVegetationStandModelParameterValues,
  getGPUVegetationStandSpeciesParameterValues,
  GPU_VEGETATION_STAND_MAXIMUM_CELL_COUNT,
  GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT
} from '../../../src/gpu-terrain/vegetation-stand/vegetation-stand-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  FIRST_YEAR_PRIORITIES,
  OPTIMUM_CELL,
  REFERENCE_SPECIES,
  simulateVegetationStand
} from './vegetation-stand-oracle';

function makeProps(context: KernelAuditContext, width = 2, height = 2, speciesCount = 2) {
  const cellCount = width * height;
  const band = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: context.view('float32', cellCount)},
    validity: context.view('uint32', cellCount)
  });
  return {
    id: 'stand-fixture',
    grid: {
      width,
      height,
      affine: [4, 2, 20, 0, -3, 40] as [number, number, number, number, number, number],
      pixelInterpretation: 'area' as const
    },
    elevation: band('elevation'),
    insolation: band('insolation'),
    moisture: band('moisture'),
    parameters: context.view('uint32', 3),
    speciesParameters: context.view('float32', 15 * speciesCount),
    maximumIterations: 3,
    output: {
      species: Array.from({length: speciesCount}, () => ({
        biomass: context.view('float32', cellCount),
        cover: context.view('float32', cellCount)
      })),
      validity: context.view('uint32', cellCount),
      status: {
        validity: context.view('uint32', 1),
        iterationCount: context.view('uint32', 1),
        converged: context.view('uint32', 1),
        iterationLimitReached: context.view('uint32', 1)
      }
    }
  } satisfies GPUVegetationStandModelProps;
}

type ConstructionRefusal = [
  name: string,
  override: (
    props: ReturnType<typeof makeProps>,
    context: KernelAuditContext
  ) => Partial<GPUVegetationStandModelProps>,
  message: RegExp
];

const CONSTRUCTION_REFUSALS: ConstructionRefusal[] = [
  [
    'missing grid',
    () => ({grid: undefined as never}),
    /^stand-fixture grid must supply raster metadata/
  ],
  [
    'zero grid width',
    ({grid}) => ({grid: {...grid, width: 0}}),
    /^stand-fixture grid dimensions must be positive integers/
  ],
  [
    'missing affine',
    ({grid}) => ({grid: {...grid, affine: null as never}}),
    /^stand-fixture grid.affine must contain six finite values/
  ],
  [
    'nonfinite affine',
    ({grid}) => ({grid: {...grid, affine: [4, 2, 20, 0, -3, Infinity]}}),
    /^stand-fixture grid affine must be six finite values/
  ],
  [
    'over-cap grid',
    ({grid}) => ({grid: {...grid, width: GPU_VEGETATION_STAND_MAXIMUM_CELL_COUNT}}),
    /^stand-fixture grid cell count .*1048576/
  ],
  [
    'invalid pixel interpretation',
    ({grid}) => ({grid: {...grid, pixelInterpretation: 'vertex' as never}}),
    /^stand-fixture grid.pixelInterpretation must be area or point/
  ],
  ['negative budget', () => ({maximumIterations: -1}), /^stand-fixture maximumIterations .*0.*128/],
  [
    'over-cap budget',
    () => ({maximumIterations: 129}),
    /^stand-fixture maximumIterations .*0.*128/
  ],
  [
    'missing elevation',
    () => ({elevation: undefined as never}),
    /^stand-fixture elevation must supply a raster band/
  ],
  [
    'missing storage',
    ({elevation}) => ({elevation: {...elevation, storage: undefined as never}}),
    /^stand-fixture elevation.storage must supply buffer or texture storage/
  ],
  [
    'empty band identifier',
    ({elevation}) => ({elevation: {...elevation, id: ''}}),
    /^stand-fixture elevation.id must be nonempty/
  ],
  [
    'unsupported band format',
    ({elevation}) => ({elevation: {...elevation, format: 'float32x2' as never}}),
    /^stand-fixture elevation.format must be float32, sint32 or uint32/
  ],
  [
    'nonfinite scale',
    ({elevation}) => ({elevation: {...elevation, scale: Infinity}}),
    /^stand-fixture elevation.scale must be a finite number/
  ],
  [
    'nonfinite offset',
    ({elevation}) => ({elevation: {...elevation, offset: NaN}}),
    /^stand-fixture elevation.offset must be a finite number/
  ],
  [
    'missing buffer view',
    ({elevation}) => ({
      elevation: {...elevation, storage: {kind: 'buffer', values: undefined as never}}
    }),
    /^stand-fixture elevation.storage.values must be a view/
  ],
  [
    'short elevation view',
    ({elevation}, context) => ({
      elevation: {...elevation, storage: {kind: 'buffer', values: context.view('float32', 3)}}
    }),
    /^stand-fixture elevation.storage.values must have 4 rows/
  ],
  [
    'missing texture view',
    ({elevation}) => ({
      elevation: {...elevation, storage: {kind: 'texture', view: undefined as never}}
    }),
    /^stand-fixture elevation.storage.view must be a texture view/
  ],
  [
    'wrong controls format',
    (_, context) => ({parameters: context.view('float32', 3) as never}),
    /^stand-fixture parameters .*uint32/
  ],
  [
    'short species table',
    (_, context) => ({speciesParameters: context.view('float32', 29)}),
    /^stand-fixture speciesParameters must have 30 rows/
  ],
  [
    'missing output',
    () => ({output: undefined as never}),
    /^stand-fixture output must supply species, validity and status/
  ],
  [
    'missing species array',
    ({output}) => ({output: {...output, species: undefined as never}}),
    /^stand-fixture output.species must be an array/
  ],
  [
    'empty species array',
    ({output}) => ({output: {...output, species: []}}),
    /^stand-fixture output.species.length .*1.*8/
  ],
  [
    'over-cap species array',
    ({output}) => ({output: {...output, species: Array(9).fill(output.species[0])}}),
    /^stand-fixture output.species.length .*1.*8/
  ],
  [
    'missing species entry',
    ({output}) => ({output: {...output, species: [undefined as never, output.species[1]]}}),
    /^stand-fixture output.species\[0\] must supply biomass and cover/
  ],
  [
    'missing status',
    ({output}) => ({output: {...output, status: undefined as never}}),
    /^stand-fixture output.status must supply status views/
  ],
  [
    'status view with no writer',
    ({output}, context) => {
      const status = {...output.status, requiredCount: context.view('uint32', 1)};
      return {output: {...output, status}};
    },
    /^stand-fixture output.status.requiredCount has no writer/
  ],
  [
    'oversized iteration status',
    ({output}, context) => ({
      output: {...output, status: {...output.status, iterationCount: context.view('uint32', 2)}}
    }),
    /^stand-fixture output.status.iterationCount must have 1 rows/
  ],
  [
    'short cell validity view',
    ({output}, context) => ({output: {...output, validity: context.view('uint32', 3)}}),
    /^stand-fixture output.validity must have 4 rows/
  ],
  [
    'output aliases an input',
    ({output, elevation}) => ({
      output: {
        ...output,
        species: [{...output.species[0], cover: elevation.storage.values}, output.species[1]]
      }
    }),
    /^stand-fixture output.species\[0\].cover must use a distinct physical buffer; conflicts with elevation.storage.values/
  ],
  [
    'two outputs alias',
    ({output}) => ({
      output: {
        ...output,
        species: [{...output.species[0], cover: output.species[0].biomass}, output.species[1]]
      }
    }),
    /^stand-fixture output.species\[0\].cover must use a distinct physical buffer; conflicts with output.species\[0\].biomass/
  ]
];

it.each(CONSTRUCTION_REFUSALS)('refuses %s at construction', (_, override, message) => {
  const context = createKernelAuditContext('stand-construction');
  try {
    const props = makeProps(context);
    const changes = override(props, context);
    expect(() => new GPUVegetationStandModel({...props, ...changes})).toThrow(message);
  } finally {
    context.device.destroy();
  }
});

it('rejects a writable status destination installed by a supported getter', () => {
  const context = createKernelAuditContext('stand-status-getter');
  try {
    const props = makeProps(context);
    const validity = props.output.status.validity;
    const complete = context.view('uint32', 1);
    const status = {
      ...props.output.status,
      get validity() {
        Object.defineProperty(this, 'complete', {value: complete});
        return validity;
      }
    };
    expect(
      () => new GPUVegetationStandModel({...props, output: {...props.output, status}})
    ).toThrow(
      /^stand-fixture output.status.complete was added or removed while output.status was being read/
    );
  } finally {
    context.device.destroy();
  }
});

it('accepts a plain metadata label on the writable status record', () => {
  const context = createKernelAuditContext('stand-status-metadata');
  try {
    const props = makeProps(context);
    const status = {...props.output.status, label: 'annual simulation'};
    expect(
      () => new GPUVegetationStandModel({...props, output: {...props.output, status}})
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('audits zero-budget species publication with a runtime NaN', () => {
  const context = createKernelAuditContext('stand-zero-budget-nan');
  try {
    const props = makeProps(context, 1, 1, 1);
    const producer = new GPUVegetationStandModel({...props, maximumIterations: 0});
    const parsed = getParsedKernelSources(producer.getCommandNodes(context.graph));
    const [kernel] = parsed.getConfigurations('stand-fixture-publish-species-0');
    expect(kernel.source).toContain('var resultCover = getNaN();');
    expect(auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
  } finally {
    context.device.destroy();
  }
});

it('retains eight species when a captured biomass getter appends a ninth entry', () => {
  const context = createKernelAuditContext('stand-species-getter');
  try {
    const props = makeProps(context, 2, 2, 8);
    const entries = props.output.species;
    const biomass = entries[0].biomass;
    const ninth = {biomass: context.view('float32', 4), cover: context.view('float32', 4)};
    Object.defineProperty(entries[0], 'biomass', {
      get() {
        entries.push(ninth);
        return biomass;
      }
    });
    const producer = new GPUVegetationStandModel(props);
    expect(entries).toHaveLength(9);
    expect(producer.raster.bands).toHaveLength(16);
    const nodes = producer.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(producer.estimatedCommandNodeCount - 3);
    const parsed = getParsedKernelSources(nodes);
    expect(parsed.constantsById.get('stand-fixture-year-0-advance')).toMatchObject({
      SPECIES_COUNT: 8
    });
    expect(parsed.has('stand-fixture-publish-species-8')).toBe(false);
  } finally {
    context.device.destroy();
  }
});

it('packs uint32 controls and consecutive 15-word species rows, rejecting invalid values', () => {
  const controls = {yearCount: 5, seed: 0xfffffffe, scenario: 7};
  expect([...getGPUVegetationStandModelParameterValues(controls)]).toEqual([5, 0xfffffffe, 7]);
  for (const [field, value] of [
    ['yearCount', -1],
    ['seed', 2 ** 32],
    ['scenario', 0.5]
  ] as const) {
    expect(() => getGPUVegetationStandModelParameterValues({...controls, [field]: value})).toThrow(
      new RegExp(`^vegetation-stand-model ${field} .*0.*4294967295`)
    );
  }
  const firstRow = [0, 10, 30, 0, 20, 40, -4, 0, 8, 0.5, 0.5, 0.25, 1, 20, 0];
  const secondRow = [...firstRow.slice(0, 13), 80, 0.25];
  expect([
    ...getGPUVegetationStandSpeciesParameterValues([
      REFERENCE_SPECIES,
      {...REFERENCE_SPECIES, maximumBiomass: 80, crowdingMortalityRate: undefined}
    ])
  ]).toEqual([...firstRow, ...secondRow]);
  const pack = (settings: Partial<typeof REFERENCE_SPECIES>) =>
    getGPUVegetationStandSpeciesParameterValues([{...REFERENCE_SPECIES, ...settings}]);
  expect(() => getGPUVegetationStandSpeciesParameterValues([])).toThrow(
    /^vegetation-stand-model species.length .*1.*8/
  );
  expect(() => getGPUVegetationStandSpeciesParameterValues([undefined as never])).toThrow(
    /^vegetation-stand-model species\[0\] must supply species parameters/
  );
  expect(() => pack({elevation: undefined as never})).toThrow(
    /^vegetation-stand-model species\[0\].elevation must supply/
  );
  expect(() => pack({elevation: {...REFERENCE_SPECIES.elevation, optimum: Infinity}})).toThrow(
    /^vegetation-stand-model species\[0\].elevation.optimum must be a finite number/
  );
  expect(() => pack({moisture: {minimum: 1e8, optimum: 1e8 + 1, maximum: 1e8 + 100}})).toThrow(
    /^vegetation-stand-model species\[0\].moisture minimum, optimum and maximum must increase by at least .*float32/
  );
  expect(() => pack({maximumBiomass: 0})).toThrow(
    /^vegetation-stand-model species\[0\].maximumBiomass must be a finite number/
  );
  for (const field of [
    'annualGrowthRate',
    'annualMortalityRate',
    'shadeSensitivity',
    'recruitmentCover',
    'crowdingMortalityRate'
  ] as const) {
    expect(() => pack({[field]: 1.25})).toThrow(
      new RegExp(`^vegetation-stand-model species\\[0\\].${field} must be a finite number`)
    );
  }
});

it('packs the validated number of rows when a species setting getter appends a row', () => {
  const species = [{...REFERENCE_SPECIES}];
  Object.defineProperty(species[0], 'maximumBiomass', {
    get() {
      species.push(REFERENCE_SPECIES);
      return 20;
    }
  });
  const values = getGPUVegetationStandSpeciesParameterValues(species);
  expect(species).toHaveLength(2);
  expect(values).toHaveLength(15);
  expect(values[13]).toBe(20);
});

it('snapshots port maps, sizes the parity states, and gates both annual cell passes', () => {
  const context = createKernelAuditContext('stand-audit');
  try {
    const props = makeProps(context, 3, 2, GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT);
    const originalCover = props.output.species[0].cover;
    const originalMaximum = props.maximumIterations;
    const producer = new GPUVegetationStandModel(props);
    props.grid.affine[0] = 100;
    props.maximumIterations = 0;
    props.output.species[0].cover = context.view('float32', 6);
    props.output.species.length = 0;
    props.moisture.storage.values = context.view('float32', 1);
    expect(producer.raster.metadata.affine).toEqual([4, 2, 20, 0, -3, 40]);
    const cover = producer.raster.getBand('cover-0');
    expect(cover.storage.kind === 'buffer' && cover.storage.values).toBe(originalCover);
    const nodes = producer.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(producer.estimatedCommandNodeCount - 3);
    expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(
      2 * originalMaximum
    );
    expect(nodes.filter(node => node.id.endsWith('-gate'))).toHaveLength(originalMaximum);
    const parsed = getParsedKernelSources(nodes);
    expect(parsed.constantsById.get('stand-fixture-year-2-propose')).toMatchObject({
      SPECIES_COUNT: 8,
      GRID_WIDTH: 3,
      GRID_HEIGHT: 2,
      CELL_COUNT: 6,
      YEAR_INDEX: 2
    });
    expect(parsed.get('stand-fixture-publish-species-0')).toContain('EXECUTED_YEARS] & 1u');
    for (const {source, constants} of parsed.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(7);
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

it('preflights the target graph and scratch bounds before declaring resources', () => {
  const context = createKernelAuditContext('stand-device-limits');
  const other = createKernelAuditContext('stand-other-graph');
  try {
    const producer = new GPUVegetationStandModel(makeProps(context, 8, 2));
    expect(() => producer.getCommandNodes(other.graph)).toThrow(
      /^stand-fixture views must belong to the target graph/
    );
    const before = getAuditResourceCounts(context);
    Object.assign(context.device.limits, {maxStorageBuffersPerShaderStage: 6});
    expect(() => producer.getCommandNodes(context.graph)).toThrow(
      /^stand-fixture storage bindings per shader stage must be at most 6/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.assign(context.device.limits, {
      maxStorageBuffersPerShaderStage: 7,
      maxStorageBufferBindingSize: 240
    });
    expect(() => producer.getCommandNodes(context.graph)).toThrow(
      /^stand-fixture conditioned environment needs 256 bytes in one binding \(limit 240\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
    other.device.destroy();
  }
});

it('multiplies the three suitability ramps and distinguishes unsuitable terrain from no-data', () => {
  const controls = {yearCount: 1, seed: 9};
  const run = (cell: typeof OPTIMUM_CELL) =>
    simulateVegetationStand(1, 1, [cell], [REFERENCE_SPECIES], controls, 1);
  // Each predictor is halfway between its optimum and an edge, so cover is 1/2 × (1/2)^3.
  expect(run({elevation: 20, insolation: 10, moisture: 4}).species[0]).toEqual({
    cover: [0.0625],
    biomass: [1.25]
  });
  for (const endpoint of [{elevation: 30}, {insolation: 0}, {moisture: -4}]) {
    const result = run({...OPTIMUM_CELL, ...endpoint});
    expect(result.validity).toEqual([1]);
    expect(result.species[0]).toEqual({cover: [0], biomass: [0]});
  }
  for (const invalid of [
    {valid: false},
    {insolation: -1},
    {moisture: Infinity},
    {elevation: NaN}
  ]) {
    const result = run({...OPTIMUM_CELL, ...invalid});
    expect(result.validity).toEqual([0]);
    expect(result.species[0]).toEqual({cover: [NaN], biomass: [NaN]});
  }
});

it('resolves adjacent recruits synchronously, then shades only with earlier valid neighbors', () => {
  const cells = [OPTIMUM_CELL, OPTIMUM_CELL, {...OPTIMUM_CELL, valid: false}];
  const run = (yearCount: number) =>
    simulateVegetationStand(3, 1, cells, [REFERENCE_SPECIES], {yearCount, seed: 0}, 3);
  const first = run(1).species[0].cover;
  const recruitedFirst = first.indexOf(0.5);
  const recruitedSecond = 1 - recruitedFirst;
  expect(recruitedFirst).toBeGreaterThanOrEqual(0);
  expect(first[recruitedSecond]).toBe(0);
  expect(run(2).species[0].cover[recruitedFirst]).toBe(0.5);
  expect(run(2).species[0].cover[recruitedSecond]).toBe(0.25);
  expect(run(3).species[0].cover[recruitedFirst]).toBe(0.46875);
  expect(run(3).species[0].cover[recruitedSecond]).toBe(0.234375);
  const diagonal = simulateVegetationStand(
    2,
    2,
    [cells[2], cells[0], cells[1], cells[2]],
    [REFERENCE_SPECIES],
    {yearCount: 1, seed: 0},
    3
  );
  expect(diagonal.species[0].cover).toEqual([NaN, 0.5, 0.5, NaN]);
});

it('applies shared capacity across species and preserves the partial result on a budget exit', () => {
  const first = {
    ...REFERENCE_SPECIES,
    recruitmentCover: 1,
    annualGrowthRate: 0,
    annualMortalityRate: 0
  };
  const second = {...first, maximumBiomass: 80};
  const cells = [OPTIMUM_CELL];
  const species = [first, second];
  const run = (yearCount: number, budget: number) =>
    simulateVegetationStand(1, 1, cells, species, {yearCount, seed: 11}, budget);
  const budgeted = run(9, 2);
  expect(budgeted.species).toEqual([
    {cover: [0.5], biomass: [10]},
    {cover: [0.5], biomass: [40]}
  ]);
  expect(budgeted.status).toEqual({
    validity: 1,
    iterationCount: 2,
    converged: 0,
    iterationLimitReached: 1
  });
  expect(run(9, 0).species.map(stand => stand.cover)).toEqual([[0], [0]]);
  expect(run(0, 0).status).toEqual({
    validity: 1,
    iterationCount: 0,
    converged: 1,
    iterationLimitReached: 0
  });
});

it('matches independent Philox priorities and selects the higher-index recruit when its draw wins', () => {
  for (const [cell, priority] of FIRST_YEAR_PRIORITIES) {
    expect(getCounterRandomSample({seed: 1, scenario: 0, cell, step: 0, draw: 0}).uint32).toBe(
      priority
    );
  }
  const {species} = simulateVegetationStand(
    2,
    1,
    [OPTIMUM_CELL, OPTIMUM_CELL],
    [REFERENCE_SPECIES],
    {yearCount: 1, seed: 1},
    1
  );
  expect(species[0].cover).toEqual([0, 0.5]);
});

it('self-thins established single-species cover with zero background mortality', () => {
  const species = {
    ...REFERENCE_SPECIES,
    recruitmentCover: 1,
    annualGrowthRate: 0,
    annualMortalityRate: 0,
    crowdingMortalityRate: 0.5
  };
  // Each surviving fraction is c(1 - c/2). Year one recruits onto bare ground.
  for (const [yearCount, cover, biomass] of [
    [1, 1, 20],
    [2, 0.5, 10],
    [3, 0.375, 7.5]
  ]) {
    const stand = simulateVegetationStand(1, 1, [OPTIMUM_CELL], [species], {yearCount, seed: 5}, 3);
    expect(stand.species[0]).toEqual({cover: [cover], biomass: [biomass]});
  }
});

it('clears cover below the normal-range cutoff before the next recruitment pass', () => {
  const species = {
    ...REFERENCE_SPECIES,
    recruitmentCover: 1,
    annualGrowthRate: 0,
    annualMortalityRate: 15 / 16
  };
  // Year six is exactly 16^-5. Year seven would be 16^-6, below the limit.
  const run = (yearCount: number, recruitmentCover = 1) =>
    simulateVegetationStand(
      1,
      1,
      [OPTIMUM_CELL],
      [{...species, recruitmentCover}],
      {yearCount, seed: 0},
      8
    ).species[0].cover;
  expect(run(6)).toEqual([2 ** -20]);
  expect(run(7)).toEqual([0]);
  expect(run(8)).toEqual([1]);
  expect(run(1, 2 ** -21)).toEqual([0]);
});
