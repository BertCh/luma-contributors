// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  computeRasterWalkingCostOnCPU,
  CPURasterWalkingCostOperation
} from '../../src/raster-analysis/cost-distance/cpu-raster-walking-cost-operation';
import {
  GPURasterWalkingCostOperation,
  type RasterWalkingCostOperationProps
} from '../../src/raster-analysis/cost-distance/gpu-raster-walking-cost-operation';
import {
  getGPURasterWalkingCostParameterValues,
  GPURasterWalkingCost,
  GPU_RASTER_WALKING_COST_PARAMETER_LENGTH
} from '../../src/raster-analysis/gpu-raster-walking-cost';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../utils/gpu-contributor-test-utils';
import {
  createWalkingAffineInput,
  createWalkingAffineProps,
  createWalkingAffineReplay,
  ORDINARY_WALKING_CARDINAL_WORDS,
  ORDINARY_WALKING_GRID,
  ROTATED_WALKING_GRID,
  WALKING_AFFINE_CASES,
  WALKING_AFFINE_REPLAY_CASES
} from './raster-walking-cost-affine-oracle';

function createWalkingContributor(
  props: RasterWalkingCostOperationProps,
  graph = new GPUCommandGraph(createNullWebGPUDevice())
): GPURasterWalkingCost {
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length = props.grid.width * props.grid.height
  ) => createTransientView(graph, name, format, length);
  const band = (name: string) => ({
    id: name,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view(name, 'float32')},
    validity: view(`${name}-validity`, 'uint32')
  });
  return new GPURasterWalkingCost({
    id: props.id,
    grid: props.grid,
    cellSizeMode: props.cellSizeMode,
    elevation: band('elevation'),
    friction: band('friction'),
    sources: view('sources', 'uint32'),
    parameters: view('parameters', 'float32', GPU_RASTER_WALKING_COST_PARAMETER_LENGTH),
    model: props.model,
    maximumIterations: props.maximumIterations,
    output: {
      costs: view('costs', 'float32'),
      validity: view('validity', 'uint32'),
      status: {
        converged: view('converged', 'uint32', 1),
        ...(props.output.status.invalidCount ? {invalidCount: view('invalid', 'uint32', 1)} : {})
      }
    }
  });
}

const AXIS_LENGTH_ERROR = 'pixel-axis lengths must be positive and finite after float32 conversion';
const ORTHOGONALITY_ERROR =
  'must have orthogonal pixel axes (normalized axis dot product within 0.000001 of zero)';
const HALF_MINIMUM_SUBNORMAL = 2 ** -150;

it.each([
  {
    label: 'a sheared uniform grid',
    // The (5, 0) and (2, -10) axes give diagonals with squared lengths 149 and 109.
    affine: [5, 2, 50, 0, -10, 100],
    message: ORTHOGONALITY_ERROR
  },
  {
    label: 'the former shortest-path fixture',
    affine: [10, 2, 0, 1, -8, 32],
    message: ORTHOGONALITY_ERROR
  },
  {
    label: 'an axis that underflows',
    affine: [1e-50, 0, 50, 0, -10, 100],
    message: AXIS_LENGTH_ERROR
  },
  {
    label: 'an axis that overflows',
    affine: [5, 0, 50, 0, -1e40, 100],
    message: AXIS_LENGTH_ERROR
  },
  {
    label: 'an axis whose components collapse when packed',
    affine: [HALF_MINIMUM_SUBNORMAL, 1, 0, HALF_MINIMUM_SUBNORMAL, -1, 0],
    message:
      'packed pixel axes must have finite float32 lengths, a component of magnitude at least 2^-126'
  }
] as const)('rejects $label in all walking-cost entry points', ({affine, message}) => {
  const props = createWalkingAffineProps({...ORDINARY_WALKING_GRID, affine});
  const input = createWalkingAffineInput(createWalkingAffineProps(ORDINARY_WALKING_GRID));
  expect(() => createWalkingContributor(props)).toThrow(`walking grid.affine ${message}`);
  expect(() => new GPURasterWalkingCostOperation(props)).toThrow(`walking grid.affine ${message}`);
  expect(() => new CPURasterWalkingCostOperation(props)).toThrow(`walking grid.affine ${message}`);
  expect(() => computeRasterWalkingCostOnCPU(input, props)).toThrow(
    `computeRasterWalkingCostOnCPU grid.affine ${message}`
  );

  const destination = new Float32Array(GPU_RASTER_WALKING_COST_PARAMETER_LENGTH + 1).fill(-123);
  const before = new Uint32Array(destination.buffer.slice(0));
  expect(() => getGPURasterWalkingCostParameterValues({}, props.grid, destination)).toThrow(
    `getGPURasterWalkingCostParameterValues grid.affine ${message}`
  );
  expect(new Uint32Array(destination.buffer)).toEqual(before);
});

it.each([
  'geographic',
  'web-mercator'
] as const)('requires an axis-aligned grid in %s mode even for perpendicular axes', cellSizeMode => {
  const props = createWalkingAffineProps(ROTATED_WALKING_GRID, cellSizeMode);
  const input = createWalkingAffineInput(createWalkingAffineProps(ROTATED_WALKING_GRID));
  const gpuMessage = `walking ${cellSizeMode} cell sizes need an axis-aligned grid`;
  expect(() => createWalkingContributor(props)).toThrow(gpuMessage);
  expect(() => new GPURasterWalkingCostOperation(props)).toThrow(gpuMessage);
  expect(() => new CPURasterWalkingCostOperation(props)).toThrow(
    'walking cellSizeMode requires an axis-aligned grid'
  );
  expect(() => computeRasterWalkingCostOnCPU(input, props)).toThrow(
    'computeRasterWalkingCostOnCPU cellSizeMode requires an axis-aligned grid'
  );
});

it('reports an unsupported cellSizeMode at GPU operation construction', () => {
  const props = {
    ...createWalkingAffineProps(ORDINARY_WALKING_GRID),
    cellSizeMode: 'pixel' as unknown as RasterWalkingCostOperationProps['cellSizeMode']
  };
  expect(() => new GPURasterWalkingCostOperation(props)).toThrow(
    'walking cellSizeMode must be uniform, web-mercator, or geographic'
  );
});

it('packs the ordinary grid into the existing float32 words', () => {
  const destination = new Float32Array(GPU_RASTER_WALKING_COST_PARAMETER_LENGTH + 1).fill(-123);
  const {model} = createWalkingAffineProps(ORDINARY_WALKING_GRID);
  expect(
    getGPURasterWalkingCostParameterValues(
      {model, frictionWeight: 0},
      ORDINARY_WALKING_GRID,
      destination
    )
  ).toBe(destination);
  const expected = Float32Array.of(5, 0, 0, -10, 100, 70, 0, 0, 1, 0, 0, 0, -0.25, 0, 0, 0, -123);
  expect(new Uint32Array(destination.buffer)).toEqual(new Uint32Array(expected.buffer));
});

it('validates and packs the same affine when the grid uses a getter', () => {
  let affineReads = 0;
  const grid = {
    ...ORDINARY_WALKING_GRID,
    get affine(): typeof ORDINARY_WALKING_GRID.affine {
      affineReads++;
      return affineReads === 1 ? [1, 0, 0, 0, -1, 60] : [1, 1, 0, 0, -1, 50];
    }
  };
  const packed = getGPURasterWalkingCostParameterValues({}, grid);
  expect(affineReads).toBe(1);
  expect(packed.slice(0, 6)).toEqual(Float32Array.of(1, 0, 0, -1, 60, 57));
});

it.each(WALKING_AFFINE_CASES)('accepts $name and matches explicit CPU step lengths', fixture => {
  const props = createWalkingAffineProps(fixture.grid, fixture.cellSizeMode);
  createWalkingContributor(props);
  new GPURasterWalkingCostOperation(props);
  new CPURasterWalkingCostOperation(props);
  const result = computeRasterWalkingCostOnCPU(createWalkingAffineInput(props), props);
  expect(result.costs).toHaveLength(fixture.expectedCosts.length);
  fixture.expectedCosts.forEach((expected, cell) => {
    expect(Math.abs(result.costs[cell] - expected)).toBeLessThanOrEqual(expected * 1e-7);
  });
  if (fixture.grid === ORDINARY_WALKING_GRID) {
    const words = new Uint32Array(result.costs.buffer);
    for (const [cell, expectedWord] of ORDINARY_WALKING_CARDINAL_WORDS) {
      expect(words[cell]).toBe(expectedWord);
    }
  }
  expect(result.validity).toEqual(new Uint32Array(fixture.expectedCosts.length).fill(1));
  expect(result.converged).toEqual(Uint32Array.of(1));
  expect(result.iterationCount).toEqual(Uint32Array.of(2));
  expect(result.iterationLimitReached).toEqual(Uint32Array.of(0));
  expect(result.invalidCount).toEqual(Uint32Array.of(0));
});

it.each([
  false,
  true
])('declares walking kernels on a seven-binding device (report invalid: %s)', reportInvalid => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
  const graph = new GPUCommandGraph(device);
  try {
    const props = createWalkingAffineProps({...ORDINARY_WALKING_GRID, width: 2, height: 1});
    if (!reportInvalid) delete props.output.status.invalidCount;
    const contributor = createWalkingContributor(props, graph);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes[0].id).toBe('walking-prepare');
    const calibrated = new GPURasterWalkingCost({
      ...contributor.props,
      id: 'calibrated',
      elevation: {...contributor.props.elevation, scale: 2},
      friction: {...contributor.props.friction, noDataValue: -1}
    });
    expect(calibrated.estimatedCommandNodeCount).toBe(nodes.length + 2);
    expect(calibrated.getCommandNodes(graph)).toHaveLength(nodes.length + 2);
    const sources = getParsedKernelSources(nodes);
    for (const {source} of sources.getConfigurations('walking-prepare')) {
      expect(getStorageBindingCount(source)).toBe(7);
    }
    for (const {source} of sources.getConfigurations('walking-check-parameters')) {
      expect(getStorageBindingCount(source)).toBe(reportInvalid ? 3 : 2);
    }
  } finally {
    device.destroy();
  }
});

it.each(WALKING_AFFINE_REPLAY_CASES)('reports and recovers from %s on the CPU', scene => {
  const {props, input, frames} = createWalkingAffineReplay(scene);
  for (const frame of frames) {
    const result = computeRasterWalkingCostOnCPU({...input, parameters: frame.parameters}, props);
    expect(result.costs[0]).toBe(0);
    if (frame.invalid) expect(result.costs[1]).toBe(Infinity);
    else expect(Math.abs(result.costs[1] - frame.cost)).toBeLessThanOrEqual(frame.cost * 1e-7);
    expect(result.validity).toEqual(Uint32Array.of(1, 1));
    expect(result.converged).toEqual(Uint32Array.of(1));
    expect(result.iterationLimitReached).toEqual(Uint32Array.of(0));
    expect(result.iterationCount).toEqual(Uint32Array.of(frame.rounds));
    expect(result.invalidCount).toEqual(Uint32Array.of(frame.invalid));
  }
});
