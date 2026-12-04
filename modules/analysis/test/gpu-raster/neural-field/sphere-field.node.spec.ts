// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getGPURasterNeuralFieldGridParameterValues,
  getGPURasterNeuralFieldLayout,
  getGPURasterNeuralFieldSphereGridParameterValues,
  GPURasterNeuralField,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldFitProps
} from '../../../src/raster-analysis/neural-field/index';
import {getNeuralFieldCoordinatesWGSL} from '../../../src/raster-analysis/neural-field/neural-field-wgsl';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateSphereHarmonic,
  evaluateSphereSiren,
  fitSphereHarmonicStep,
  sampleSphereReference,
  SPHERE_DECODE_GRID,
  SPHERE_FIT_GRID,
  SPHERE_HARMONIC_WEIGHTS,
  SPHERE_INITIAL_WEIGHTS,
  SPHERE_LARGE_ORIGIN_GRID,
  SPHERE_MODEL,
  SPHERE_SEAM_GRID,
  SPHERE_SHEARED_GRID
} from './sphere-field-reference';

function makeFitProps(
  context: ReturnType<typeof createKernelAuditContext>
): GPURasterNeuralFieldFitProps {
  const {view} = context;
  return {
    id: 'sphere-field-test',
    mode: 'fit',
    model: SPHERE_MODEL,
    grid: SPHERE_FIT_GRID,
    gridParameters: view('float32', 6),
    denseControls: view('float32', 5),
    initialWeights: view('float32', 6),
    minibatchParameters: view('uint32', 3),
    adamParameters: view('float32', 6),
    bands: [
      {id: 'harmonic', format: 'float32', storage: {kind: 'buffer', values: view('float32', 12)}}
    ],
    batchSize: 12,
    maximumIterations: 1,
    output: {
      weights: view('float32', 6),
      lossHistory: view('float32', 2),
      status: {
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        converged: view('uint32', 1),
        invalidCount: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

it('packs longitude first with center shifts, shear, and a whole-turn-equivalent origin', () => {
  expect(getGPURasterNeuralFieldSphereGridParameterValues(SPHERE_DECODE_GRID)).toEqual(
    Float32Array.of(90, 0, -180, 0, -90, 90)
  );
  expect(getGPURasterNeuralFieldSphereGridParameterValues(SPHERE_SEAM_GRID)).toEqual(
    Float32Array.of(1, 0, 179, 0, -60, 30)
  );
  expect(getGPURasterNeuralFieldSphereGridParameterValues(SPHERE_SHEARED_GRID)).toEqual(
    Float32Array.of(20, 8, 179, 4, -20, 52)
  );
  expect(() =>
    getGPURasterNeuralFieldSphereGridParameterValues({
      ...SPHERE_FIT_GRID,
      affine: undefined as unknown as typeof SPHERE_FIT_GRID.affine
    })
  ).toThrow(/^raster-neural-field grid.affine must contain six finite values/);
});

it('resolves a one-degree cell step next to a large longitude origin', () => {
  // 2^60 modulo 360 is 136. The two offsets are evaluated relative to the reduced origin.
  expect(getGPURasterNeuralFieldSphereGridParameterValues(SPHERE_LARGE_ORIGIN_GRID)).toEqual(
    Float32Array.of(1, 0, 136, 0, 1, 0)
  );
  const positions = sampleSphereReference(SPHERE_LARGE_ORIGIN_GRID);
  for (const [index, degrees] of [136, 137].entries()) {
    const radians = (degrees * Math.PI) / 180;
    expect(positions[index][0]).toBeCloseTo(Math.cos(radians), 14);
    expect(positions[index][1]).toBeCloseTo(Math.sin(radians), 14);
  }
  expect(positions[1][0]).toBeLessThan(positions[0][0]);
});

it('retains the planar reference for restoration on a translated grid', () => {
  const context = createKernelAuditContext('planar-field-restoration');
  try {
    const props = makeFitProps(context);
    const affine: [number, number, number, number, number, number] = [1, 0, 0, 0, 1, 0];
    const grid: GPURasterMetadata = {width: 2, height: 1, pixelInterpretation: 'point', affine};
    const fit = new GPURasterNeuralField({
      ...props,
      grid,
      model: {...SPHERE_MODEL, coordinateFrame: 'planar'},
      bands: [
        {
          id: 'planar',
          format: 'float32',
          storage: {kind: 'buffer', values: context.view('float32', 2)}
        }
      ],
      initialWeights: context.view('float32', 5),
      batchSize: 2,
      output: {...props.output, weights: context.view('float32', 5)}
    });
    affine[2] = 42;
    const restored: {trainingGrid: GPURasterMetadata} = JSON.parse(
      JSON.stringify({trainingGrid: fit.fittedModel!.trainingGrid})
    );
    expect(restored.trainingGrid.affine).toEqual([1, 0, 0, 0, 1, 0]);
    const destination: GPURasterMetadata = {...restored.trainingGrid, affine: [1, 0, 1, 0, 1, 0]};
    expect(getGPURasterNeuralFieldGridParameterValues(destination, restored.trainingGrid)).toEqual(
      Float32Array.of(1, 0, 0.5, 0, 2, 0)
    );
    expect(getGPURasterNeuralFieldGridParameterValues(destination)[2]).toBe(-0.5);
  } finally {
    context.device.destroy();
  }
});

it('pins the original planar affine arithmetic in fit and decode', () => {
  const originalPlanarArithmetic = `
  let column = f32(cell % 2u);
  let row = f32(cell / 2u);
  coordinates[coordinatesOffset + 2u * index] = column * grid[gridOffset]
    + row * grid[gridOffset + 1u] + grid[gridOffset + 2u];
  coordinates[coordinatesOffset + 2u * index + 1u] = column * grid[gridOffset + 3u]
    + row * grid[gridOffset + 4u] + grid[gridOffset + 5u];`;
  expect(getNeuralFieldCoordinatesWGSL(2, false, 'planar')).toBe(
    'let cell = index;' + originalPlanarArithmetic
  );
  expect(getNeuralFieldCoordinatesWGSL(2, true, 'planar').endsWith(originalPlanarArithmetic)).toBe(
    true
  );
});

it('refuses an incompatible frame, geographic declaration, angular extent or planar weight layout', () => {
  const context = createKernelAuditContext('sphere-field-refusals');
  try {
    const props = makeFitProps(context);
    const reject = (overrides: Partial<GPURasterNeuralFieldFitProps>, message: RegExp) =>
      expect(() => new GPURasterNeuralField({...props, ...overrides})).toThrow(message);
    reject(
      {model: {...props.model, coordinateFrame: 'globe' as 'unit-sphere'}},
      /^sphere-field-test model.coordinateFrame must be planar or unit-sphere/
    );
    reject(
      {model: {...props.model, encoding: {kind: 'fourier', frequencyCount: 1}}},
      /^sphere-field-test model.encoding.kind must be siren for a unit-sphere coordinateFrame/
    );
    reject(
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      /^sphere-field-test does not support planar coordinates/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^sphere-field-test does not support the great-circle metric/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'EPSG:4269'}},
      /^sphere-field-test spatialContext.datum must identify WGS84/
    );
    reject(
      {grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:3857'}}},
      /^sphere-field-test grid.coordinateReferenceSystem.authority must be EPSG:4326 or OGC:CRS84/
    );
    reject(
      {grid: {...props.grid, affine: [90, 0, -180, 0, -90, 91]}},
      /^sphere-field-test grid.affine cell-center latitude must be in \[-90, 90\] degrees/
    );
    reject(
      {grid: {...props.grid, affine: [360, 0, 0, 0, -90, 90]}},
      /^sphere-field-test grid.affine cell-center longitude must be in \[-720, 720\] degrees/
    );
    reject(
      {grid: {...props.grid, width: 1, affine: [1e40, 0, 0, 0, -90, 90]}},
      /^sphere-field-test grid.affine spherical parameters must be finite in float32/
    );
    reject(
      {gridParameters: context.view('float32', 5)},
      /^sphere-field-test gridParameters must have 6 rows/
    );
    reject(
      {initialWeights: context.view('float32', 5)},
      /^sphere-field-test initialWeights must have 6 rows/
    );
  } finally {
    context.device.destroy();
  }
});

it('records the frame with the fitted weights and emits three-coordinate kernels in both modes', () => {
  const context = createKernelAuditContext('sphere-field-kernels');
  try {
    const props = makeFitProps(context);
    const model = {...props.model, hiddenWidths: [1]};
    const fit = new GPURasterNeuralField({...props, model});
    expect(fit.layout).toMatchObject({featureCount: 3, parameterCount: 6, frequencyValueCount: 0});
    expect(getGPURasterNeuralFieldLayout({...model, coordinateFrame: undefined})).toMatchObject({
      featureCount: 2,
      parameterCount: 5
    });
    expect(initializeGPURasterNeuralField(model).initialWeights).toHaveLength(6);
    model.coordinateFrame = 'planar';
    model.hiddenWidths[0] = 3;
    const fitted = fit.fittedModel!;
    expect(fitted.model).toEqual(SPHERE_MODEL);
    expect(Object.isFrozen(fitted.model)).toBe(true);
    expect(fitted.weights).toBe(props.output.weights);
    expect(fitted.fitComplete).toBe(props.output.status.complete);
    expect(fitted.denseControls).toBe(props.denseControls);
    expect(fitted.trainingGrid).toBeUndefined();
    const decode = new GPURasterNeuralField({
      ...fitted,
      id: 'sphere-field-decode',
      mode: 'decode',
      grid: SPHERE_DECODE_GRID,
      gridParameters: context.view('float32', 6),
      output: {
        values: context.view('float32', 15),
        status: {complete: context.view('uint32', 1), approximation: context.view('uint32', 1)}
      }
    });
    const fitNodes = fit.getCommandNodes(context.graph);
    const decodeNodes = decode.getCommandNodes(context.graph);
    expect(fitNodes.length).toBeLessThanOrEqual(fit.estimatedCommandNodeCount);
    expect(decodeNodes.length).toBeLessThanOrEqual(decode.estimatedCommandNodeCount);
    const fitCoordinateIndex = fitNodes.findIndex(node => node.id.endsWith('round-0-coordinates'));
    const fitResetIndex = fitNodes.findIndex(node => node.id.endsWith('-reset-dispatches'));
    expect(fitResetIndex).toBeGreaterThanOrEqual(0);
    expect(fitCoordinateIndex).toBeGreaterThan(fitResetIndex);
    expect(fitNodes[fitCoordinateIndex]?.condition?.source).toBe('gpu');
    const kernels = getGPUCommandNodeKernelSources(
      [...fitNodes, ...decodeNodes].filter(node => node.id.endsWith('-coordinates'))
    );
    expect(kernels).toHaveLength(3);
    for (const {id, source, constants} of kernels) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
      expect(source).toContain('coordinatesOffset + 3u * index');
      expect(source).toContain('longitude % 360.0');
      expect(source).toContain('coordinates[coordinateOffset + 2u] = sign(latitude);');
      expect(source).toContain('var<storage, read> grid: array<u32>;');
      const validation = source.indexOf(
        'any((longitudeWords & MAGNITUDE_MASK) > coefficientLimits)'
      );
      const conversion = source.indexOf('let longitudeAffine = bitcast<vec3f>');
      expect(validation).toBeGreaterThan(-1);
      expect(conversion).toBeGreaterThan(validation);
      expect(source).toContain('abs(latitude) >= 90.0)');
      expect(source).toContain('atomicStore(&coordinateInvalid[coordinateInvalidOffset], 1u)');
    }
  } finally {
    context.device.destroy();
  }
});

it('evaluates a degree-one harmonic with hand-derived values at the poles and seam', () => {
  const positions = sampleSphereReference(SPHERE_DECODE_GRID);
  const expected = [
    0.75, 0.75, 0.75, 0.75, 0.75, -0.5, -0.25, 0.5, 0.25, -0.5, -0.75, -0.75, -0.75, -0.75, -0.75
  ];
  for (const [index, position] of positions.entries()) {
    expect(evaluateSphereHarmonic(position)).toBeCloseTo(expected[index], 14);
    expect(
      Math.abs(evaluateSphereSiren(position, SPHERE_HARMONIC_WEIGHTS) - expected[index])
    ).toBeLessThan(6e-4);
  }
  expect(evaluateSphereSiren(positions[0], SPHERE_HARMONIC_WEIGHTS)).toBe(16 * Math.sin(3 / 64));
  const step = fitSphereHarmonicStep(SPHERE_FIT_GRID, SPHERE_INITIAL_WEIGHTS);
  expect(Array.from(step.samples.slice(4, 8))).toEqual([
    -0.5,
    Math.fround(0.25 - Math.sqrt(3) / 8),
    Math.fround(0.25 + Math.sqrt(3) / 8),
    -0.5
  ]);
  expect(step.weights[2]).toBeGreaterThan(SPHERE_INITIAL_WEIGHTS[2]);
  expect(step.history[1]).toBeLessThan(0.35 * step.history[0]);
});
