// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPU_TERRAIN_HYDROLOGIC_INDICES_PARAMETER_LENGTH,
  GPUTerrainHydrologicIndices,
  getGPUTerrainHydrologicIndicesParameterValues,
  type GPUTerrainHydrologicIndicesOutput,
  type GPUTerrainHydrologicIndicesProps
} from '../../../src/gpu-terrain/hydrology/gpu-terrain-hydrologic-indices';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {getRasterGridGeoreference} from '../../../src/analysis-core/contracts/raster-grid';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {computeHydrologicIndices} from './terrain-hydrologic-indices-oracle';

const GRID = makeGPURasterMetadata({width: 6, height: 5});

/** Props overrides whose `output` members replace the default `wetnessIndex` output. */
type Overrides = Partial<Omit<GPUTerrainHydrologicIndicesProps, 'output'>> & {
  output?: GPUTerrainHydrologicIndicesOutput;
};

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let instance = 0;
  const create = ({output, ...overrides}: Overrides = {}) => {
    instance++;
    return new GPUTerrainHydrologicIndices({
      grid: GRID,
      elevation: makeGPURasterBand(
        createTransientView(graph, `elevation-${instance}`, 'float32', 30),
        GRID,
        {id: `elevation-${instance}`}
      ),
      accumulation: createTransientView(graph, `accumulation-${instance}`, 'float32', 30),
      parameters: createTransientView(graph, `settings-${instance}`, 'float32', 8),
      ...overrides,
      output: output ?? {
        wetnessIndex: createTransientView(graph, `wetness-${instance}`, 'float32', 30)
      }
    });
  };
  return {device, graph, create};
}

it('getGPUTerrainHydrologicIndicesParameterValues packs settings', () => {
  expect(GPU_TERRAIN_HYDROLOGIC_INDICES_PARAMETER_LENGTH).toBe(8);
  // Cell size and row edges come from the grid.
  const grid = makeGPURasterMetadata({width: 6, height: 5, cellSize: [2, 3], origin: [0, 20]});
  const {cellSize, northEdge, southEdge} = getRasterGridGeoreference(grid);
  expect([cellSize, northEdge, southEdge]).toEqual([[2, 3], 20, 5]);
  expect(
    Array.from(getGPUTerrainHydrologicIndicesParameterValues({minimumSlope: 0.125}, grid))
  ).toEqual([2, 3, 20, 5, 0.125, 0, 0, 0]);
  expect(getGPUTerrainHydrologicIndicesParameterValues({}, GRID)[4]).toBeCloseTo(0.001, 9);
  expect(() =>
    getGPUTerrainHydrologicIndicesParameterValues({}, GRID, new Float32Array(7))
  ).toThrow(/8 values/);
});

it('GPUTerrainHydrologicIndices prefixes node ids', () => {
  const {device, graph, create} = createFixture();
  const contributor = create({id: 'twi'});
  expect(contributor.getCommandNodes(graph).map(node => node.id)).toEqual([
    'twi-elevation',
    'twi-indices'
  ]);
  device.destroy();
});

it('GPUTerrainHydrologicIndices keeps the validated descent tangent destination', () => {
  const {device, graph, create} = createFixture();
  try {
    recordWGSLKernelNodes(graph);
    const descentTangent = createTransientView(graph, 'descent-tangent', 'float32', 30);
    const output = {descentTangent};
    const contributor = create({output});
    const mutableOutput: Partial<GPUTerrainHydrologicIndicesOutput> = output;
    delete mutableOutput.descentTangent;
    const nodes = contributor.getCommandNodes(graph);
    const kernel = getWGSLKernelNodeRecord(graph, nodes.at(-1)!.id);
    expect(
      kernel?.bindings.some(
        binding =>
          binding.name === 'descentTangent' &&
          binding.view === descentTangent &&
          binding.access === 'read_write'
      )
    ).toBe(true);
  } finally {
    device.destroy();
  }
});

it('GPUTerrainHydrologicIndices validates its props', () => {
  const {device, graph, create} = createFixture();
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  expect(() => create({grid: {...GRID, width: 0}})).toThrow(/dimensions/);
  // The D8 descent slope uses the diagonal step: a sheared grid is rejected, a rotated one passes.
  expect(() => create({grid: {...GRID, affine: [1, 0.5, 0, 0, -1, 0]}})).toThrow(
    /^terrain-hydrologic-indices grid\.affine must have orthogonal pixel axes/
  );
  expect(() => create({grid: {...GRID, affine: [0.6, 0.8, 0, 0.8, -0.6, 0]}})).not.toThrow();
  // @ts-expect-error Empty output is deliberately exercised through the JavaScript guard.
  expect(() => create({output: {}})).toThrow(/at least one output/);
  expect(() => create({parameters: view('s7', 'float32', 7)})).toThrow(/parameters/);
  expect(() => create({cellSizeMode: 'polar' as never})).toThrow(/cellSizeMode/);
  expect(() => create({accumulation: view('short', 'float32', 29)})).toThrow(/one value per cell/);
  expect(() => create({output: {descentTangent: view('uint', 'uint32', 30) as never}})).toThrow(
    /float32/
  );
  const shared = view('shared', 'float32', 30);
  expect(() => create({output: {wetnessIndex: shared, descentTangent: shared}})).toThrow(
    /share buffers/
  );
  const accumulation = view('input', 'float32', 30);
  expect(() => create({accumulation, output: {wetnessIndex: accumulation}})).toThrow(
    /share buffers/
  );
  const otherGraph = new GPUCommandGraph(device);
  expect(() =>
    create({
      output: {wetnessIndex: createTransientView(otherGraph, 'foreign', 'float32', 30)}
    }).getCommandNodes(graph)
  ).toThrow(/belong to the target graph/);
  device.destroy();
});

// The interpreter does not implement frexp or ldexp. These equivalents cover the finite
// normal operands and representable scale factors here, using a vector to carry the
// fraction bits and exponent.
const INTERPRETER_FLOAT_BUILTINS = /* wgsl */ `
fn splitFloat(value: f32) -> vec2<i32> {
  let bits = bitcast<u32>(value);
  let fractionBits = bitcast<i32>((bits & 0x807fffffu) | 0x3f000000u);
  let exponent = i32((bits >> 23u) & 0xffu) - 126;
  return vec2<i32>(fractionBits, exponent);
}
fn getExponent(value: f32) -> i32 {
  let parts = splitFloat(value);
  return parts.y;
}
fn scaleFloat(value: f32, exponent: i32) -> f32 {
  return value * exp2(f32(exponent));
}
`;

function replayIndices(
  columnWidth: number,
  rowHeight: number,
  area: number,
  minimumSlope: number,
  compareLegacy = false
) {
  const {device, graph, create} = createFixture();
  const grid = makeGPURasterMetadata({width: 6, height: 5, cellSize: [columnWidth, rowHeight]});
  const settings = {minimumSlope};
  const elevation = new Float32Array(30);
  const accumulation = new Float32Array(30).fill(area);
  try {
    recordWGSLKernelNodes(graph);
    const contributor = create({
      grid,
      output: {
        specificCatchmentArea: createTransientView(graph, 'catchment', 'float32', 30),
        wetnessIndex: createTransientView(graph, 'wetness', 'float32', 30),
        streamPowerIndex: createTransientView(graph, 'stream-power', 'float32', 30)
      }
    });
    contributor.getCommandNodes(graph);
    const kernel = getWGSLKernelNodeRecord(graph, `${contributor.id}-indices`)!;
    const source =
      INTERPRETER_FLOAT_BUILTINS +
      kernel.source
        .replace(/^\s*_ = [^;]*;$/gm, '')
        .replace(/frexp\((\w+)\)\.exp/g, 'getExponent($1)')
        .replaceAll('frexp(', 'splitFloat(')
        .replaceAll('ldexp(', 'scaleFloat(')
        .replace(/\b(\w+)\.fract\b/g, 'bitcast<f32>($1.x)')
        .replace(/\.exp\b/g, '.y');
    const run = (shader: string) => {
      const results = {
        specificCatchmentArea: new Float32Array(30),
        wetnessIndex: new Float32Array(30),
        streamPowerIndex: new Float32Array(30)
      };
      const buffers: Record<string, Float32Array> = {
        elevation,
        accumulation,
        settings: getGPUTerrainHydrologicIndicesParameterValues(settings, grid),
        ...results
      };
      const bindings = kernel.bindings.map(({name}) => buffers[name]);
      new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups(
        kernel.entryPoint,
        [...kernel.workgroups],
        {0: bindings},
        {constants: kernel.constants}
      );
      return results;
    };
    const current = run(source);
    // Evaluate the bed78b077 expressions in the same shader with the same inputs and interpreter.
    const legacySource = source
      .replace(
        /  let contourWidth = [^\n]+\n  let catchment = [^\n]+\n  let wetness = [^\n]+/,
        `  let catchment = area / sqrt(ground.x * ground.y);
  var wetness = getInfinity();
  if (catchment <= 0.0) {
    wetness = -getInfinity();
  } else if (tangent > 0.0) {
    wetness = log(catchment / tangent);
  }`
      )
      .replace(
        '= getStreamPowerIndex(area, contourWidth, tangent, catchment);',
        '= catchment * tangent;'
      );
    return {
      current,
      legacy: compareLegacy ? run(legacySource) : undefined,
      oracle: computeHydrologicIndices({grid, elevation, accumulation, settings})
    };
  } finally {
    device.destroy();
  }
}

it.each([
  [3.4, 6.7, 102.3, 0.035],
  [2, 4, 11, 0.125],
  [2, 4, 11, 0],
  [2, 4, 0, 0],
  [2, 4, -11, 0.125]
])('preserves ordinary float32 output words at %j × %j, area %j, slope %j', (columnWidth, rowHeight, area, minimumSlope) => {
  const {current, legacy} = replayIndices(columnWidth, rowHeight, area, minimumSlope, true);
  for (const output of ['specificCatchmentArea', 'wetnessIndex', 'streamPowerIndex'] as const) {
    expect(new Uint32Array(current[output].buffer)).toEqual(
      new Uint32Array(legacy![output].buffer)
    );
  }
});

it.each([
  {width: 2 ** 40, area: 2 ** -120, minimumSlope: 0, expectedCatchment: 0},
  {width: 2 ** 40, area: 2 ** -120, minimumSlope: 2 ** 40, expectedCatchment: 0},
  {width: 2 ** -40, area: 2 ** 120, minimumSlope: 2 ** -40, expectedCatchment: Infinity},
  {width: 2 ** -40, area: 2 ** 120, minimumSlope: 0, expectedCatchment: Infinity}
])('evaluates extreme catchment and zero-slope limits %o', fixture => {
  const {width, area, minimumSlope, expectedCatchment} = fixture;
  const {current, oracle} = replayIndices(width, width, area, minimumSlope);
  expect(current.specificCatchmentArea[0]).toBe(expectedCatchment);
  const expectedWetness = oracle.wetnessIndex[0];
  if (Number.isFinite(expectedWetness)) {
    expect(current.wetnessIndex[0]).toBeCloseTo(expectedWetness, 4);
  } else {
    expect(current.wetnessIndex[0]).toBe(expectedWetness);
  }
  expect(current.streamPowerIndex[0]).toBe(Math.fround(oracle.streamPowerIndex[0]));
});

// The Node interpreter retains these inputs. WGSL implementations can flush subnormals.
it.each([
  {width: 2 ** 40, area: 2 ** -140, minimumSlope: 2 ** 60, expected: 2 ** -120},
  {width: 2 ** -40, area: 2 ** 120, minimumSlope: 2 ** -130, expected: 2 ** 30}
])('scales stream power when the interpreter retains subnormal operands %o', fixture => {
  const {width, area, minimumSlope, expected} = fixture;
  const {current, oracle} = replayIndices(width, width, area, minimumSlope);
  expect(oracle.streamPowerIndex[0]).toBe(expected);
  expect(current.streamPowerIndex[0]).toBe(expected);
});
