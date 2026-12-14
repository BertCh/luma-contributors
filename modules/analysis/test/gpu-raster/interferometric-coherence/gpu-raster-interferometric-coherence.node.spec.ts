// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPURasterInterferometricCoherence,
  getGPURasterInterferometricCoherenceParameterValues,
  MAXIMUM_INTERFEROMETRIC_COHERENCE_RADIUS,
  type GPURasterInterferometricCoherenceProps
} from '../../../src/raster-analysis/interferometric-coherence/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  COHERENCE_FIXTURES,
  computeCoherenceReference,
  type CoherenceExpected,
  type CoherenceResult
} from './interferometric-coherence-reference';

const ID = 'raster-interferometric-coherence';

function createContext(width = 3, height = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const foreignGraph = new GPUCommandGraph(device);
  let resourceCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length = width * height) =>
    createTransientView(graph, `view-${resourceCount++}`, format, length);
  const band = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32')}
  });
  const props: GPURasterInterferometricCoherenceProps = {
    grid: makeGPURasterMetadata({width, height}),
    reference: {real: band('reference-real'), imaginary: band('reference-imaginary')},
    secondary: {real: band('secondary-real'), imaginary: band('secondary-imaginary')},
    radius: MAXIMUM_INTERFEROMETRIC_COHERENCE_RADIUS,
    output: {
      magnitude: view('float32'),
      validCount: view('uint32'),
      validity: view('uint32'),
      phase: view('float32')
    }
  };
  const withReferenceReal = (changes: Partial<GPURasterBufferBand<'float32'>>) => ({
    ...props,
    reference: {...props.reference, real: {...props.reference.real, ...changes}}
  });
  return {device, graph, foreignGraph, props, view, withReferenceReal};
}

function expectFixture(actual: CoherenceResult, fixture: CoherenceExpected): void {
  expect(actual.validCount).toEqual(fixture.validCount);
  expect(actual.validity).toEqual(fixture.magnitude.map(value => Number(value !== null)));
  for (const field of ['magnitude', 'phase'] as const) {
    expect(actual[field]).toHaveLength(fixture[field].length);
    fixture[field].forEach((expected, cell) => {
      const value = actual[field][cell];
      if (expected === null) {
        expect(value).toBeNaN();
      } else {
        expect(Number.isFinite(value)).toBe(true);
        expect(Math.abs(value - expected)).toBeLessThanOrEqual(2e-8 * Math.abs(expected));
      }
    });
  }
}

it.each(COHERENCE_FIXTURES)('checks the independent CPU reference for $name', fixture => {
  expectFixture(computeCoherenceReference(fixture), fixture.expected);
  if (fixture.fusedCalibrationExpected) {
    expectFixture(computeCoherenceReference(fixture, 'fused'), fixture.fusedCalibrationExpected);
  }
});

it.each([
  {
    width: 9,
    height: 2,
    limits: {maxComputeWorkgroupsPerDimension: 1},
    message: 'grid.width canonicalization workgroups must be at most 1'
  },
  {
    width: 3,
    height: 9,
    limits: {maxComputeWorkgroupsPerDimension: 1},
    message: 'grid.height canonicalization workgroups must be at most 1'
  },
  {
    width: 3,
    height: 2,
    limits: {maxComputeWorkgroupSizeY: 7},
    message: 'canonicalization workgroup side must be at most 7'
  },
  {
    width: 3,
    height: 2,
    limits: {maxComputeInvocationsPerWorkgroup: 63},
    message: 'canonicalization workgroup invocations must be at most 63'
  },
  {
    width: 3,
    height: 2,
    limits: {maxComputeWorkgroupStorageSize: 511},
    message: 'canonicalization workgroup bytes must be at most 511'
  },
  {
    width: 3,
    height: 2,
    limits: {maxStorageBuffersPerShaderStage: 7},
    message: 'storage bindings per coherence kernel must be at most 7'
  }
])('preflights $message', ({width, height, limits, message}) => {
  const {device, graph, view, withReferenceReal} = createContext(width, height);
  const original = {...device.limits};
  try {
    const contributor = new GPURasterInterferometricCoherence(
      withReferenceReal({validity: view('uint32')})
    );
    Object.assign(device.limits, limits);
    expect(() => contributor.getCommandNodes(graph)).toThrow(`${ID} ${message}`);
    Object.assign(device.limits, original);
    expect(contributor.getCommandNodes(graph)).toHaveLength(2);
  } finally {
    device.destroy();
  }
});

it('rejects invalid grid, window, source representation and missing port declarations', () => {
  const {device, props, view, withReferenceReal, foreignGraph} = createContext();
  try {
    const reject = (config: GPURasterInterferometricCoherenceProps, message: string) => {
      expect(() => new GPURasterInterferometricCoherence(config)).toThrow(`${ID} ${message}`);
    };
    for (const radius of [-1, 0.5, 9, Infinity]) {
      reject({...props, radius}, 'radius must be an integer in [0, 8]');
    }
    reject(
      {...props, grid: {...props.grid, width: 0}},
      'grid dimensions must be positive integers'
    );
    reject(
      {...props, grid: {...props.grid, width: 2 ** 32}},
      'grid cell count (8589934592) must be at most 4294967295'
    );
    reject(
      {...props, grid: {...props.grid, affine: [1, 0, Infinity, 0, 1, 0]}},
      'grid affine must be six finite values'
    );
    reject(
      {...props, grid: {...props.grid, affine: [0, 0, 0, 0, 0, 0]}},
      'grid affine must be invertible'
    );
    reject(
      {...props, grid: {...props.grid, level: -1}},
      'grid overview level must be a non-negative integer'
    );
    reject(
      {...props, grid: {...props.grid, levelZeroOrigin: 1 as unknown as readonly [number, number]}},
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    reject(
      {...props, grid: {...props.grid, levelZeroOrigin: [0, Infinity]}},
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    reject(
      {...props, grid: {...props.grid, pixelInterpretation: 'invalid' as 'area'}},
      'grid pixelInterpretation must be area or point'
    );
    reject({...props, grid: undefined!}, 'grid.affine must contain six finite values');
    reject({...props, reference: undefined!}, 'reference must provide real and imaginary bands');
    reject(
      {...props, reference: {...props.reference, imaginary: undefined!}},
      'reference.imaginary must be a buffer-backed float32 raster band'
    );
    reject(withReferenceReal({id: ''}), 'reference.real.id must be nonempty');
    reject(
      withReferenceReal({format: 'uint32' as unknown as 'float32'}),
      'reference.real.format must be float32'
    );
    reject(withReferenceReal({storage: undefined!}), 'reference.real.storage.kind must be buffer');
    reject(
      withReferenceReal({storage: {kind: 'buffer', values: view('float32', 5)}}),
      'reference.real.storage.values must have 6 rows'
    );
    reject(
      withReferenceReal({
        storage: {kind: 'buffer', values: view('uint32') as unknown as GraphDataView<'float32'>}
      }),
      'reference.real.storage.values must be packed, uint32-aligned float32 GPU data'
    );
    reject(
      withReferenceReal({validity: view('uint32', 7)}),
      'reference.real.validity must have 6 rows'
    );
    reject(
      withReferenceReal({validity: view('float32') as unknown as GraphDataView<'uint32'>}),
      'reference.real.validity must be packed, uint32-aligned uint32 GPU data'
    );
    reject(
      withReferenceReal({
        validity: createTransientView(foreignGraph, 'foreign-validity', 'uint32', 6)
      }),
      'reference.real.validity must belong to the same graph as reference.real.storage.values'
    );
    reject(withReferenceReal({scale: 1e40}), 'reference.real.scale must be a finite float32 value');
    reject(
      withReferenceReal({offset: NaN}),
      'reference.real.offset must be a finite float32 value'
    );
    reject(
      withReferenceReal({noDataValue: Infinity}),
      'reference.real.noDataValue must be NaN or a finite float32 value'
    );
    reject(
      {...props, output: undefined!},
      'output must provide magnitude, validCount and validity views'
    );
  } finally {
    device.destroy();
  }
});

it('rejects unwritable destinations, binding aliases and views on another graph', () => {
  const {device, graph, foreignGraph, props, view} = createContext();
  try {
    const {output} = props;
    const reject = (changes: Partial<typeof output>, message: string) => {
      expect(
        () => new GPURasterInterferometricCoherence({...props, output: {...output, ...changes}})
      ).toThrow(`${ID} ${message}`);
    };
    reject({magnitude: undefined}, 'output.magnitude must be one packed view');
    reject({validCount: undefined}, 'output.validCount must be one packed view');
    reject({validity: undefined}, 'output.validity must be one packed view');
    reject(
      {magnitude: view('uint32') as unknown as GraphDataView<'float32'>},
      'output.magnitude must be packed, uint32-aligned float32 GPU data'
    );
    reject({validCount: view('uint32', 5)}, 'output.validCount must hold at least 6 rows');
    const strided = graph.createDataView(view('float32', 12).buffer, {
      format: 'float32',
      length: 6,
      byteStride: 8
    });
    reject({phase: strided}, 'output.phase must be packed, uint32-aligned float32 GPU data');
    reject(
      {magnitude: props.reference.real.storage.values},
      'output.magnitude must not share a buffer with read-only reference.real.storage.values in one dispatch'
    );
    reject(
      {validity: output.validCount},
      'output.validCount chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
    );

    const foreign = new GPURasterInterferometricCoherence({
      ...props,
      output: {...output, phase: createTransientView(foreignGraph, 'foreign-phase', 'float32', 6)}
    });
    expect(() => foreign.getCommandNodes(graph)).toThrow(
      `${ID} views must belong to the target graph`
    );
  } finally {
    device.destroy();
  }
});

it('captures radius, band metadata and destinations and declares at most eight storage bindings', () => {
  const {device, graph, props, view} = createContext();
  try {
    props.reference.real.validity = view('uint32');
    const capturedValidity = props.reference.real.validity;
    const capturedPhase = props.output.phase;
    const contributor = new GPURasterInterferometricCoherence(props);
    props.radius = 0;
    props.reference.real.validity = undefined;
    props.output.phase = undefined;
    expect(contributor.requiredHalo).toBe(8);
    expect(contributor.props.reference.real.validity).toBe(capturedValidity);
    expect(contributor.props.output.phase).toBe(capturedPhase);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(2);
    const sources = getParsedKernelSources(nodes);
    const source = sources.get(`${ID}-coherence`)!;
    expect(source).toContain('const RADIUS: u32 = 8u;');
    expect(source).toContain('const WINDOW_DIAMETER: u32 = 17u;');
    expect(source).toContain('rowOffset < WINDOW_DIAMETER');
    expect(source).toContain('phase[phaseOffset + index]');
    expect(source).toContain('getAdditionRoundingError(total.x, term, rounded)');
    for (const configuration of sources.getConfigurations(`${ID}-coherence`)) {
      expect(getStorageBindingCount(configuration.source)).toBe(8);
    }

    const magnitudeOnly = new GPURasterInterferometricCoherence({...props, id: 'magnitude-only'});
    const magnitudeOnlyNodes = magnitudeOnly.getCommandNodes(graph);
    expect(magnitudeOnlyNodes).toHaveLength(1);
    const magnitudeOnlySources = getParsedKernelSources(magnitudeOnlyNodes);
    const magnitudeOnlySource = magnitudeOnlySources.get('magnitude-only-coherence')!;
    expect(magnitudeOnlySource).toContain('const RADIUS: u32 = 0u;');
    expect(magnitudeOnlySource).toContain('const WINDOW_DIAMETER: u32 = 1u;');
    expect(magnitudeOnlySource).not.toContain('phaseOffset');
    for (const {source} of magnitudeOnlySources.getConfigurations('magnitude-only-coherence')) {
      expect(getStorageBindingCount(source)).toBe(7);
    }
  } finally {
    device.destroy();
  }
});

it('budgets all four canonicalizations and allows inspection before registration', () => {
  const {device, graph, props, view} = createContext();
  try {
    const withMask = (band: GPURasterBufferBand<'float32'>) => ({
      ...band,
      validity: view('uint32')
    });
    const maskedProps = {
      ...props,
      reference: {
        real: withMask(props.reference.real),
        imaginary: withMask(props.reference.imaginary)
      },
      secondary: {
        real: withMask(props.secondary.real),
        imaginary: withMask(props.secondary.imaginary)
      }
    };
    const contributor = new GPURasterInterferometricCoherence(maskedProps);
    expect(contributor.estimatedCommandNodeCount).toBe(5);
    expect(contributor.getCommandNodes(graph)).toHaveLength(5);
    expect(() => graph.add(contributor)).not.toThrow();
    const calibrated = new GPURasterInterferometricCoherence({
      ...maskedProps,
      id: 'masked-with-calibration',
      parameters: view('float32', 8)
    });
    expect(calibrated.estimatedCommandNodeCount).toBe(6);
    expect(calibrated.getCommandNodes(graph)).toHaveLength(6);
  } finally {
    device.destroy();
  }
});

it('validates and packs the replayable calibration and uses a separate scaling command', () => {
  const {device, graph, props, view, withReferenceReal} = createContext();
  try {
    const parameters = view('float32', 8);
    expect(
      Array.from(
        getGPURasterInterferometricCoherenceParameterValues({
          referenceReal: {scale: 4097, offset: -16785408},
          secondaryImaginary: {offset: -2}
        })
      )
    ).toEqual([4097, -16785408, 1, 0, 1, 0, 1, -2]);
    expect(() =>
      getGPURasterInterferometricCoherenceParameterValues({secondaryReal: {scale: Infinity}})
    ).toThrow(`${ID} secondaryReal.scale must be a finite number`);
    expect(
      () => new GPURasterInterferometricCoherence({...props, parameters: view('float32', 7)})
    ).toThrow(`${ID} parameters must have 8 rows`);
    expect(
      () =>
        new GPURasterInterferometricCoherence({
          ...props,
          parameters: view('uint32', 8) as unknown as GraphDataView<'float32'>
        })
    ).toThrow(`${ID} parameters must be packed, uint32-aligned float32 GPU data`);
    expect(
      () => new GPURasterInterferometricCoherence({...withReferenceReal({scale: 2}), parameters})
    ).toThrow(`${ID} parameters require all component bands to omit scale and offset`);
    const contributor = new GPURasterInterferometricCoherence({...props, parameters});
    expect(contributor.estimatedCommandNodeCount).toBe(2);
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const scale = sources.get(`${ID}-scale-components`)!;
    const coherence = sources.get(`${ID}-coherence`)!;
    expect(scale).toContain('return value * scale;');
    expect(coherence).toContain('return product + offset;');
    for (const {source} of sources.getConfigurations(`${ID}-coherence`)) {
      expect(getStorageBindingCount(source)).toBe(6);
    }
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    device.destroy();
  }
});
