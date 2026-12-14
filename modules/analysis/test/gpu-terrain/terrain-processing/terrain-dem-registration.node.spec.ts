// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUTerrainDEMCoregistration,
  type GPUTerrainDEMCoregistrationProps
} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-dem-coregistration';
import {getGPUTerrainDEMRegistrationParameterValues} from '../../../src/gpu-terrain/terrain-processing/dem-registration/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  makeAsymmetricGradientDEM,
  makeCommonSupportDEM,
  makeTiltedDEM,
  makeTranslatedDEM,
  referenceDEMRegistration
} from './terrain-dem-registration-oracle';

function setup(width = 7, height = 7) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let identifier = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `registration-view-${identifier++}`, format, length);
  const cellCount = width * height;
  const props: GPUTerrainDEMCoregistrationProps = {
    id: 'test-coregistration',
    grid: {width, height, affine: [2, 0, 0, 0, -3, 0], pixelInterpretation: 'point'},
    reference: view('float32', cellCount),
    moving: view('float32', cellCount),
    stableMask: view('uint32', cellCount),
    differenceVariance: view('float32', cellCount),
    registration: {model: 'nuth-kaab', maximumIterations: 2},
    output: {
      fit: view('float32', 4),
      differences: view('float32', 2 * cellCount),
      validity: view('uint32', cellCount),
      volume: view('float32', 3),
      transform: view('float32', 5),
      status: {
        validity: view('uint32', 1),
        converged: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

it('validates model-specific configuration and packed caller destinations', () => {
  const {props, view} = setup();
  const check = (changes: Partial<GPUTerrainDEMCoregistrationProps>, message: string) =>
    expect(() => new GPUTerrainDEMCoregistration({...props, ...changes})).toThrow(
      `test-coregistration ${message}`
    );
  check(
    {registration: null as unknown as typeof props.registration},
    'registration must be an options object'
  );
  check(
    {registration: {model: 'bogus' as 'tilt'}},
    'registration.model must be horizontal or nuth-kaab or tilt'
  );
  check(
    {registration: {model: 'tilt', maximumIterations: 1}},
    'registration.maximumIterations is supported only for nuth-kaab'
  );
  check(
    {registration: {model: 'tilt', parameters: view('float32', 1)}},
    'registration.parameters is supported only for horizontal or nuth-kaab'
  );
  check(
    {registration: {model: 'nuth-kaab', maximumIterations: 33}},
    'registration.maximumIterations must be an integer in [0, 32]'
  );
  check(
    {registration: {model: 'nuth-kaab', maximumIterations: -1}},
    'registration.maximumIterations must be an integer in [0, 32]'
  );
  check(
    {cellSizeMode: 'geographic'},
    'cellSizeMode with nuth-kaab must use a projected planar grid'
  );
  check(
    {output: {...props.output, transform: undefined}},
    'output.transform must be a data graph view of float32'
  );
  check(
    {output: {...props.output, transform: view('float32', 4)}},
    'output.transform must have 5 rows'
  );
  check(
    {
      output: {...props.output, transform: view('uint32', 5) as unknown as GraphDataView<'float32'>}
    },
    'output.transform'
  );
  check(
    {registration: {model: 'horizontal', parameters: view('float32', 2)}},
    'registration.parameters must have 1 rows'
  );
  check(
    {
      registration: {
        model: 'horizontal',
        parameters: view('uint32', 1) as unknown as GraphDataView<'float32'>
      }
    },
    'registration.parameters'
  );
  check(
    {output: {...props.output, status: {converged: view('uint32', 2)}}},
    'output.status.converged must be one uint32 row'
  );
  check(
    {
      output: {...props.output, status: null as unknown as typeof props.output.status}
    },
    'output.status must be a registration status object'
  );
  const extraStatus = {converged: view('uint32', 1), overflow: view('uint32', 1)};
  check({output: {...props.output, status: extraStatus}}, 'output.status.overflow has no writer');
  check({registration: undefined}, 'output.transform requires registration');
  check(
    {registration: undefined, output: {...props.output, transform: undefined}},
    'output.status requires registration'
  );
  check(
    {grid: {...props.grid, affine: [1e-50, 0, 0, 0, -1, 0]}},
    'grid.affine registration coefficients must be finite, nonsingular float32 values'
  );
  check(
    {grid: {...props.grid, affine: [1e38, 0, 0, 0, -1, 0]}},
    'grid.affine must map registration offsets to finite float32 coordinates'
  );
  check(
    {grid: {...props.grid, affine: [1e-23, 0, 0, 0, -1e-23, 0]}},
    'grid.affine cell area with registration must be positive and finite in float32'
  );
});

it('rejects explicitly geographic Nuth–Kääb grids with default cell sizes', () => {
  const {props} = setup();
  for (const coordinateReferenceSystem of [
    {authority: 'EPSG:4326'},
    {wellKnownText: 'GEOGCRS["WGS 84"]'},
    {projectionJson: {type: 'GeographicCRS'}}
  ]) {
    expect(
      () =>
        new GPUTerrainDEMCoregistration({
          ...props,
          grid: {...props.grid, coordinateReferenceSystem}
        })
    ).toThrow(
      'test-coregistration grid.coordinateReferenceSystem with nuth-kaab must use a projected planar grid'
    );
  }
  expect(
    () =>
      new GPUTerrainDEMCoregistration({
        ...props,
        grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:3857'}}
      })
  ).not.toThrow();
});

it('enforces the registration grid caps and rejects aliased output rows', () => {
  const wide = setup(257, 256);
  expect(() => new GPUTerrainDEMCoregistration(wide.props)).toThrow(
    'test-coregistration grid cell count with registration must be at most 65536'
  );
  expect(() => new GPUTerrainDEMCoregistration(setup(1, 7).props)).toThrow(
    'test-coregistration grid.width with registration must be an integer in [2,'
  );
  expect(() => new GPUTerrainDEMCoregistration(setup(7, 1).props)).toThrow(
    'test-coregistration grid.height with registration must be an integer in [2,'
  );
  const {props, view} = setup();
  const aliased = view('uint32', 1);
  expect(
    () =>
      new GPUTerrainDEMCoregistration({
        ...props,
        output: {...props.output, status: {validity: aliased, converged: aliased}}
      })
  ).toThrow(/test-coregistration.*overlap/i);
});

it('packs the per-frame scalar with its mode-specific float32 range', () => {
  expect(Array.from(getGPUTerrainDEMRegistrationParameterValues({model: 'horizontal'}))).toEqual([
    0.5
  ]);
  expect(Array.from(getGPUTerrainDEMRegistrationParameterValues({model: 'nuth-kaab'}))).toEqual([
    Math.fround(0.001)
  ]);
  expect(() =>
    getGPUTerrainDEMRegistrationParameterValues({model: 'horizontal', searchSpacing: 5})
  ).toThrow('terrain-dem-coregistration searchSpacing');
  expect(() =>
    getGPUTerrainDEMRegistrationParameterValues({model: 'nuth-kaab', tolerance: 0})
  ).toThrow('terrain-dem-coregistration tolerance');
  expect(
    Array.from(getGPUTerrainDEMRegistrationParameterValues({model: 'nuth-kaab', tolerance: 1e-6}))
  ).toEqual([Math.fround(1e-6)]);
});

it.each([7, 17])('snapshots options and gates data-size passes on a %i-cell-wide grid', width => {
  const {graph, props, view} = setup(width, width);
  const parameters = view('float32', 1);
  const registration = {model: 'nuth-kaab' as const, maximumIterations: 2, parameters};
  const status = {...props.output.status, converged: view('uint32', 1)};
  const original = status.converged;
  const contributor = new GPUTerrainDEMCoregistration({
    ...props,
    registration,
    output: {...props.output, status}
  });
  registration.maximumIterations = 8;
  registration.parameters = view('float32', 1);
  status.converged = view('uint32', 1);
  expect(contributor.props.registration?.parameters).toBe(parameters);
  expect(contributor.props.output.status?.converged).toBe(original);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount!);
  const rounds = nodes.filter(node => /-registration-iteration-\d+-update$/.test(node.id));
  expect(rounds).toHaveLength(2);
  expect(rounds.every(node => !node.condition)).toBe(true);
  const work = nodes.filter(
    node => /-registration-iteration-/.test(node.id) && !node.id.endsWith('-update')
  );
  expect(work.every(node => node.condition?.source === 'gpu')).toBe(true);
  expect(work.some(node => node.id.includes('-sort-'))).toBe(true);
  expect(work.some(node => node.id.includes('-reduce-'))).toBe(true);
  const sources = getParsedKernelSources(nodes);
  let inspectedStatus = false;
  for (const {id, source} of sources.configurations) {
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    if (id.endsWith('-registration-status')) {
      expect(getStorageBindingCount(source), id).toBe(8);
      inspectedStatus = true;
    }
  }
  expect(inspectedStatus).toBe(true);
});

it('recovers the hand-derived saddle translation and checks convergence and exhausted budgets', () => {
  const fixture = makeTranslatedDEM();
  for (const model of ['horizontal', 'nuth-kaab'] as const) {
    const result = referenceDEMRegistration(fixture, model);
    expect(result.transform[0]).toBeCloseTo(-0.5, 12);
    expect(result.transform[1]).toBeCloseTo(-1, 12);
    expect(result.transform[2]).toBeCloseTo(-5, 12);
    expect(result.validity[7]).toBe(0); // Valid center, but a bilinear tap uses masked source cell 0.
    expect(result.validity[14]).toBe(1);
    expect(result.volume[2]).toBe(170);
  }
  const zero = referenceDEMRegistration(fixture, 'nuth-kaab', 0);
  expect(zero.fit[0]).toBe(4.75);
  expect(zero.status).toMatchObject({
    validity: 1,
    converged: 0,
    iterationLimitReached: 1,
    iterationCount: 0
  });
  const one = referenceDEMRegistration(fixture, 'nuth-kaab', 1);
  expect(one.status).toMatchObject({
    validity: 1,
    converged: 0,
    iterationLimitReached: 1,
    iterationCount: 1
  });
  expect(one.transform[0]).toBeCloseTo(-0.5, 12);
  expect(one.transform[2]).toBeCloseTo(-4.75, 12);
  expect(one.fit[0]).toBeCloseTo(5, 12);
  expect(one.differences[2 * 14]).toBeCloseTo(0.25, 12);
});

it('derives a half-pixel step from four normalized directions, including a tail observation', () => {
  const fixture = makeAsymmetricGradientDEM();
  // Unit directions are +column, −column, +row, −row. Dividing residuals by slope
  // gives [0, 0, 0, 1], so the fitted row coefficient is (0 - 1) / 2.
  const result = referenceDEMRegistration(fixture, 'nuth-kaab', 1);
  expect(result.transform[0]).toBeCloseTo(0, 12);
  expect(result.transform[1]).toBeCloseTo(0.5, 12);
  const stableMask = fixture.stableMask.slice();
  stableMask.fill(0, 256);
  const firstGroupOnly = referenceDEMRegistration({...fixture, stableMask}, 'nuth-kaab', 1);
  expect(firstGroupOnly.transform[1]).toBeCloseTo(0, 12);
});

it('requires the same stable support when comparing horizontal candidates', () => {
  const fixture = makeCommonSupportDEM();
  const common = referenceDEMRegistration(fixture, 'horizontal');
  expect(common.transform.slice(0, 2)).toEqual([-0.5, -0.5]);
  // On common support the correct candidate has residuals [0, 0, 100]. With
  // candidate-specific support its MAD is 27.5, whereas identity has MAD 0.
  const perCandidate = referenceDEMRegistration(fixture, 'horizontal', 10, 0.5, false);
  expect(perCandidate.status.validity).toBe(1);
  expect(perCandidate.transform[0]).toBeCloseTo(0, 12);
  expect(perCandidate.transform[1]).toBeCloseTo(0, 12);
});

it('fits an ordinary least-squares plane with a nonzero residual median on stable terrain', () => {
  const result = referenceDEMRegistration(makeTiltedDEM(), 'tilt');
  expect(result.transform[2]).toBeCloseTo(-7, 12);
  expect(result.transform[3]).toBeCloseTo(-1, 12);
  expect(result.transform[4]).toBeCloseTo(0.5, 12);
  expect(result.fit[0]).toBeCloseTo(1, 12);
  expect(result.fit[3]).toBeNaN();
  expect(result.differences[24]).toBeCloseTo(-4, 12);
  expect(result.differences[48]).toBeCloseTo(9, 12);
  expect(result.volume[0]).toBeCloseTo(45, 12);
});

it('withholds ambiguous flat translations and rank-deficient tilt fits', () => {
  const flat = makeTranslatedDEM();
  flat.reference.fill(20);
  flat.moving.fill(25);
  for (const model of ['horizontal', 'nuth-kaab'] as const) {
    const result = referenceDEMRegistration(flat, model);
    expect(result.status.validity).toBe(0);
    expect(result.transform.every(Number.isNaN)).toBe(true);
  }
  const tilt = makeTiltedDEM();
  tilt.stableMask.fill(0);
  tilt.stableMask.fill(1, 10, 15);
  expect(referenceDEMRegistration(tilt, 'tilt').status.validity).toBe(0);
});
