// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUTerrainNoisePropagation,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  type GPUTerrainNoisePropagationProps
} from '../../../src/gpu-terrain/noise-propagation/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeTerrainAreaNoise,
  makeFlatAreaNoiseInput,
  makeScreenedAreaNoiseInput,
  makeSingleElementNoiseInput
} from './terrain-area-noise-oracle';
import {makeSpectra} from './terrain-noise-oracle';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>,
  grid = makeGPURasterMetadata({width: 3, height: 1, cellSize: [10, 1]}),
  sourceCount = 2
): GPUTerrainNoisePropagationProps {
  const cellCount = grid.width * grid.height;
  return {
    id: 'area-noise-fixture',
    grid,
    elevation: makeGPURasterBand(context.view('float32', cellCount), grid),
    sourcePositions: context.view('float32x3', sourceCount),
    sourceSoundPowerLevels: context.view('float32', 8 * sourceCount),
    sourceAreaWeights: context.view('float32', sourceCount),
    parameters: context.view('float32', GPU_TERRAIN_NOISE_PARAMETER_LENGTH),
    output: {
      soundPressureLevel: context.view('float32', cellCount),
      validity: context.view('uint32', cellCount),
      status: {
        complete: context.view('uint32', 1),
        approximation: context.view('uint32', 1),
        unresolvedCount: context.view('uint32', 1)
      }
    }
  };
}

it('validates the area weights and exact unresolved-path status layout at construction', () => {
  const context = createKernelAuditContext('terrain-area-noise-validation');
  try {
    const props = createProps(context);
    const {output} = props;
    const {complete, approximation} = output.status;
    const check = (changes: Partial<GPUTerrainNoisePropagationProps>, message: RegExp) =>
      expect(() => new GPUTerrainNoisePropagation({...props, ...changes})).toThrow(message);
    expect(() => new GPUTerrainNoisePropagation(props)).not.toThrow();
    check(
      {sourceAreaWeights: null as never},
      /^area-noise-fixture sourceAreaWeights must be a packed float32 view with one row/
    );
    check(
      {sourceAreaWeights: context.view('float32', 1)},
      /^area-noise-fixture sourceAreaWeights must have 2 rows/
    );
    check(
      {sourceAreaWeights: context.view('uint32', 2) as unknown as GraphDataView<'float32'>},
      /^area-noise-fixture sourceAreaWeights must be packed, uint32-aligned float32 GPU data/
    );
    check(
      {output: {...output, status: {complete, approximation}}},
      /^area-noise-fixture output.status.unresolvedCount must be a packed uint32 view with 1 row/
    );
    check(
      {output: {...output, status: {...output.status, unresolvedCount: context.view('uint32', 2)}}},
      /^area-noise-fixture output.status.unresolvedCount must have 1 rows/
    );
    check(
      {
        output: {
          ...output,
          status: {
            ...output.status,
            unresolvedCount: context.view('float32', 1) as unknown as GraphDataView<'uint32'>
          }
        }
      },
      /^area-noise-fixture output.status.unresolvedCount must be packed, uint32-aligned uint32 GPU data/
    );
    check(
      {output: {...output, status: {...output.status, unresolvedCount: complete}}},
      /^area-noise-fixture .*logical byte ranges must not overlap/
    );
    check(
      {sourceAreaWeights: undefined},
      /^area-noise-fixture output.status .*unresolvedCount is unsupported/
    );
  } finally {
    context.device.destroy();
  }
});

it('allows weights and count in disjoint imported slices and rejects overlap or a shared complete reduction buffer', () => {
  const context = createKernelAuditContext('terrain-area-noise-shared-buffer');
  const buffer = context.device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
  try {
    const {graph} = context;
    const handle = graph.importBuffer(
      {id: 'shared-area', byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const props = createProps(context);
    const sourceAreaWeights = graph.createDataView(handle, {format: 'float32', length: 2});
    const unresolvedCount = graph.createDataView(handle, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const {status} = props.output;
    const output = {...props.output, status: {...status, unresolvedCount}};
    expect(
      () => new GPUTerrainNoisePropagation({...props, sourceAreaWeights, output})
    ).not.toThrow();

    const overlappingCount = graph.createDataView(handle, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUTerrainNoisePropagation({
          ...props,
          sourceAreaWeights,
          output: {...output, status: {...status, unresolvedCount: overlappingCount}}
        })
    ).toThrow(/^area-noise-fixture .*logical byte ranges must not overlap/);

    const validity = graph.createDataView(handle, {format: 'uint32', length: 3});
    expect(
      () =>
        new GPUTerrainNoisePropagation({
          ...props,
          output: {...props.output, validity, status: {...status, complete: unresolvedCount}}
        })
    ).toThrow(/^area-noise-fixture .*must not share buffers in one dispatch/);
  } finally {
    buffer.destroy();
    context.device.destroy();
  }
});

it('retains the area views and bounds weighting and accounting independently of the profile bindings', () => {
  const context = createKernelAuditContext('terrain-area-noise-kernels');
  try {
    const props = createProps(context);
    props.groundFactor = makeGPURasterBand(context.view('float32', 3), props.grid);
    const contributor = new GPUTerrainNoisePropagation(props);
    const weights = props.sourceAreaWeights;
    const unresolvedCount = props.output.status.unresolvedCount;
    props.sourceAreaWeights = undefined;
    props.output.status.unresolvedCount = context.view('uint32', 1);

    const nodes = contributor.getCommandNodes(context.graph);
    const sources = getParsedKernelSources(nodes);
    const weightNode = nodes.find(node => node.id === 'area-noise-fixture-weight-area-paths');
    const source = sources.get('area-noise-fixture-weight-area-paths') ?? '';
    expect(source).toContain('index % 2u');
    expect(source).toContain('log2(weight)');
    expect(source).toContain('select(0u, 1u, code == UNRESOLVED)');
    expect(getStorageBindingCount(source)).toBe(3);
    const profileSource = sources.get('area-noise-fixture-profiles') ?? '';
    expect(getStorageBindingCount(profileSource)).toBe(8);
    expect(profileSource).toContain('let tieError = clearanceError + highestError;');
    expect(profileSource).not.toContain('selectionPass');
    expect(weightNode?.workload?.maximumInvocationCount).toBe(6);
    expect(
      weightNode?.resources?.some(resource => 'buffer' in resource && resource.buffer === weights)
    ).toBe(true);
    expect(
      nodes.some(
        node =>
          node.id.startsWith('area-noise-fixture-internal-unresolved-count-') &&
          node.resources?.some(
            resource => 'buffer' in resource && resource.buffer === unresolvedCount
          )
      )
    ).toBe(true);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  } finally {
    context.device.destroy();
  }
});

it('budgets all three unresolved-count reduction levels at maximum pair capacity', () => {
  const context = createKernelAuditContext('terrain-area-noise-maximum');
  try {
    const grid = makeGPURasterMetadata({width: 64, height: 64, cellSize: 10});
    const props = createProps(context, grid, 256);
    const cellCount = grid.width * grid.height;
    props.groundFactor = makeGPURasterBand(context.view('float32', cellCount), grid);
    props.barrierHeight = makeGPURasterBand(context.view('float32', cellCount), grid);
    props.maximumProfileSamples = 256;
    props.output.outOfRange = context.view('uint32', cellCount);
    const area = new GPUTerrainNoisePropagation(props);
    const nodes = area.getCommandNodes(context.graph);
    const countNodes = nodes.filter(node =>
      node.id.startsWith('area-noise-fixture-internal-unresolved-count-')
    );
    expect(countNodes.map(node => node.id)).toEqual([
      'area-noise-fixture-internal-unresolved-count-level-0',
      'area-noise-fixture-internal-unresolved-count-level-1',
      'area-noise-fixture-internal-unresolved-count-level-2',
      'area-noise-fixture-internal-unresolved-count-finalize'
    ]);
    expect(
      countNodes.map(node =>
        node.resources?.flatMap(resource =>
          'buffer' in resource && 'length' in resource.buffer ? [resource.buffer.length] : []
        )
      )
    ).toEqual([
      [1_048_576, 4_096],
      [4_096, 16],
      [16, 1],
      [1, 1]
    ]);
    expect(nodes.length).toBeLessThanOrEqual(area.estimatedCommandNodeCount);

    const {complete, approximation} = props.output.status;
    const point = new GPUTerrainNoisePropagation({
      ...props,
      id: 'point-noise-fixture',
      sourceAreaWeights: undefined,
      output: {...props.output, status: {complete, approximation}}
    });
    const pointNodes = point.getCommandNodes(context.graph);
    expect(nodes.length - pointNodes.length).toBe(5);
    expect(area.estimatedCommandNodeCount - point.estimatedCommandNodeCount).toBe(5);
  } finally {
    context.device.destroy();
  }
});

it('preserves the level under area subdivision and gains 10 log10(2) for twice the area', () => {
  const input = makeFlatAreaNoiseInput();
  // At 10 m and equal endpoint heights: divergence 31 dB, hard-ground gain 3 dB.
  const pointLevel = 72;
  const one = computeTerrainAreaNoise({
    ...input,
    sourcePositions: input.sourcePositions.subarray(0, 3),
    sourceSoundPowerLevels: input.sourceSoundPowerLevels.subarray(0, 8),
    sourceAreaWeights: Float32Array.of(1)
  });
  const split = computeTerrainAreaNoise(input);
  const doubled = computeTerrainAreaNoise({...input, sourceAreaWeights: Float32Array.of(0.5, 1.5)});
  expect(one.levels[1]).toBeCloseTo(pointLevel, 5);
  expect(split.levels[1]).toBeCloseTo(pointLevel, 5);
  expect(doubled.levels[1]).toBeCloseTo(pointLevel + 10 * Math.log10(2), 5);
  const silent = computeTerrainAreaNoise({...input, sourceSoundPowerLevels: makeSpectra({}, {})});
  expect(silent).toEqual({
    levels: [-Infinity, -Infinity, -Infinity],
    validity: [1, 1, 1],
    unresolvedCount: 0
  });
});

it('integrates the two paths with unequal attenuations and counts each failed pair once', () => {
  const input = makeScreenedAreaNoiseInput();
  // The centre is 800 m from either element. The left ray crosses an 80 m barrier
  // at its midpoint, 79 m above the line between acoustic endpoints.
  const excess = 2 * Math.hypot(400, 79) - 800;
  const diffraction = Math.min(20, 10 * Math.log10(3 + (20000 / 340) * excess));
  const rightGroundGain = 3 + 3 * (1 - 60 / 800);
  const divergence = 11 + 20 * Math.log10(800);
  const expected =
    100 -
    divergence +
    10 * Math.log10(0.25 * 10 ** (-diffraction / 10) + 0.75 * 10 ** ((7.2 + rightGroundGain) / 10));
  expect(computeTerrainAreaNoise(input).levels[2]).toBeCloseTo(expected, 4);

  const maskedInput = {...input, barrierValidity: Uint32Array.of(1, 0, 1, 1, 1)};
  const masked = computeTerrainAreaNoise(maskedInput);
  expect(masked.unresolvedCount).toBe(4);
  expect(masked.validity).toEqual([0, 1, 0, 0, 0]);
  const combined = computeTerrainAreaNoise({
    ...maskedInput,
    sourceAreaWeights: Float32Array.of(0.25, NaN)
  });
  // Five invalid weights and three additional missing left paths. One pair has both failures.
  expect(combined.unresolvedCount).toBe(8);
  expect(combined.validity).toEqual([0, 0, 0, 0, 0]);
});

it('classifies a terrain ridge on each side of the float32 clearance bound', () => {
  const grazing = makeSingleElementNoiseInput(Float32Array.of(0, 1 + 2 ** -23, 0));
  // The roundoff bound at the midpoint is 8 * 2^-23 times approximately 2 m.
  expect(computeTerrainAreaNoise(grazing).levels[2]).toBeCloseTo(92 - 20 * Math.log10(20), 4);
  const clearance = 2 ** -12;
  const screened = {...grazing, elevation: Float32Array.of(0, 1 + clearance, 0)};
  const excess = 2 * Math.hypot(10, clearance) - 20;
  const diffraction = 10 * Math.log10(3 + (20000 / 340) * excess);
  expect(computeTerrainAreaNoise(screened).levels[2]).toBeCloseTo(
    89 - 20 * Math.log10(20) - diffraction,
    4
  );
});

it('enforces the direct-energy fixture range instead of returning infinity or false silence', () => {
  const input = makeSingleElementNoiseInput(new Float32Array(3));
  for (const sign of [-1, 1]) {
    const withinRange = {...input, sourceSoundPowerLevels: makeSpectra({1000: sign * 1_900})};
    expect(computeTerrainAreaNoise(withinRange).levels[1]).toBeCloseTo(sign * 1_900 - 28, 4);
    const outsideRange = {...input, sourceSoundPowerLevels: makeSpectra({1000: sign * 4_000})};
    expect(() => computeTerrainAreaNoise(outsideRange)).toThrow(
      /^computeTerrainAreaNoise received level must be within ±2000 dB\(A\)/
    );
  }
});
