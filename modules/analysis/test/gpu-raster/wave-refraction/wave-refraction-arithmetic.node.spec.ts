// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getWavePeriodBins,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  getGPUWaveRefractionParameterValues,
  GPUWaveRefraction,
  computeWaveRefractionOnCPU
} from '../../../src/raster-analysis/wave-refraction/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {makeWaveBoundary, makeWaveGrid} from './wave-refraction-fixtures';

function getSpectralKernelCode() {
  const context = createKernelAuditContext('wave-refraction-arithmetic');
  try {
    const {graph, view} = context;
    recordWGSLKernelNodes(graph);
    new GPUWaveRefraction({
      grid: makeWaveGrid(4, 6, 25),
      periodBinCount: 3,
      elevation: {
        id: 'bed',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', 24)}
      },
      parameters: view('float32', GPU_WAVE_REFRACTION_PARAMETER_LENGTH),
      output: {energyRatio: view('float32', 24), validity: view('uint32', 24)}
    }).addToGraph(graph);
    const rayCode = getWGSLKernelNodeRecord(graph, 'wave-refraction-rays')!.source;
    const publishCode = getWGSLKernelNodeRecord(graph, 'wave-refraction-publish')!.source;
    const mediumCode = getWGSLKernelNodeRecord(graph, 'wave-refraction-medium-speeds')!.source;
    return {rayCode, publishCode, mediumCode};
  } finally {
    context.device.destroy();
  }
}

/** Extract one actual emitted helper without changing its operations. */
function getFunctionCode(source: string, name: string): string {
  const first = source.indexOf(`fn ${name}(`);
  const last = source.indexOf('\n}', first);
  expect(first).toBeGreaterThanOrEqual(0);
  expect(last).toBeGreaterThan(first);
  return source.slice(first, last + 2);
}

function execute(code: string, ...buffers: (Float32Array | Uint32Array)[]): void {
  const execution = new WgslExec(new WgslParser().parse(code));
  execution.dispatchWorkgroups('main', [1, 1, 1], {
    0: Object.fromEntries(buffers.map((buffer, index) => [index, buffer]))
  });
}

it('executes the emitted wide accumulator across middle-word rollover', () => {
  const {rayCode, publishCode} = getSpectralKernelCode();
  const scale = rayCode.match(/const FLUX_SCALE: f32 = [^;]+;/)?.[0];
  expect(scale).toBeDefined();
  const words = new Uint32Array(3);
  execute(
    `
    ${scale}
    @group(0) @binding(0) var<storage, read_write> deposits: array<atomic<u32>>;
    ${getFunctionCode(rayCode, 'addDeposit')}
    @compute @workgroup_size(1) fn main() {
      for (var index = 0u; index < 64u; index++) {
        addDeposit(0u, 1024.0);
      }
    }`,
    words
  );
  expect(Array.from(words)).toEqual([0, 0, 1]);
  const readWords = Uint32Array.of(...words, 0, 0, 0xffffffff);
  const magnitudes = new Float32Array(2);
  execute(
    `
    ${scale}
    @group(0) @binding(0) var<storage, read> deposits: array<u32>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    ${getFunctionCode(publishCode, 'loadDeposit')}
    @compute @workgroup_size(1) fn main() {
      result[0] = loadDeposit(0u);
      result[1] = loadDeposit(3u);
    }`,
    readWords,
    magnitudes
  );
  expect(Array.from(magnitudes)).toEqual([65536, -65536]);
});

it('executes the emitted first root on a wet–dry–wet bilinear segment', () => {
  const {rayCode} = getSpectralKernelCode();
  const result = new Float32Array(4);
  execute(
    `
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    ${getFunctionCode(rayCode, 'getFootprintDryFraction')}
    @compute @workgroup_size(1) fn main() {
      result[0] = getFootprintDryFraction(vec4<f32>(0.5, -1.5, -1.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0), 0.0);
      result[1] = getFootprintDryFraction(vec4<f32>(0.5, -0.25, 0.5, -0.25), vec2<f32>(0.0), vec2<f32>(1.0, 0.0), 0.0);
      // 1e-10 + t - 2t² starts near the cutoff while rising. The dry root is near 0.5.
      result[2] = getFootprintDryFraction(vec4<f32>(1.0e-10, 0.5, 0.5, -1.0), vec2<f32>(0.0), vec2<f32>(1.0), 0.0);
      // Along an almost dry but wet face, differencing corners must preserve the near-zero depth.
      result[3] = getFootprintDryFraction(vec4<f32>(-1.0, 1.0e-10, -1.0, 1.0e-10), vec2<f32>(1.0, 0.0), vec2<f32>(1.0), 0.0);
    }`,
    result
  );
  expect(result[0]).toBeCloseTo((1 - Math.SQRT1_2) / 2, 6);
  expect(result[1]).toBeCloseTo(2 / 3, 6);
  expect(result[2]).toBeCloseTo(0.5, 6);
  expect(result[3]).toBe(2);
});

it('executes the spectral chord entry on far faces, near corners and at grazing incidence', () => {
  const {rayCode} = getSpectralKernelCode();
  const result = new Float32Array(8);
  execute(
    `
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    ${getFunctionCode(rayCode, 'getSpectralRayEntry')}
    @compute @workgroup_size(1) fn main() {
      let far = getSpectralRayEntry(vec2<f32>(0.0, 2.5), vec2<f32>(-1.0, 0.0), vec2<f32>(40000.0, 6.0));
      let corner = getSpectralRayEntry(vec2<f32>(0.0), vec2<f32>(1.0, 1.0), vec2<f32>(6.0));
      let grazing = getSpectralRayEntry(vec2<f32>(3.9725, -0.00000357525), vec2<f32>(-0.0000009, -1.0), vec2<f32>(4.0, 100000.0));
      let missed = getSpectralRayEntry(vec2<f32>(4.1525, 0.0), vec2<f32>(-0.0000009, -1.0), vec2<f32>(4.0, 100000.0));
      result[0] = far.x;
      result[1] = far.w;
      result[2] = corner.x;
      result[3] = corner.y;
      result[4] = corner.w;
      result[5] = grazing.y;
      result[6] = grazing.w;
      result[7] = missed.w;
    }`,
    result
  );
  expect(Array.from(result.subarray(0, 5))).toEqual([40000, 40000, 0, 0, 6]);
  expect(result[5]).toBeGreaterThan(30554);
  expect(result[5]).toBeLessThan(30557);
  expect(result[6]).toBeCloseTo(result[5], 2);
  expect(result[7]).toBe(0);
});

it('bounds density independently of the extended energy cap', () => {
  const {rayCode} = getSpectralKernelCode();
  const scale = Number(rayCode.match(/const FLUX_SCALE: f32 = ([.\de+]+);/i)?.[1]);
  const stride = Number(rayCode.match(/const DEPOSIT_STRIDE: u32 = (\d+)u;/)?.[1]);
  const signedRange = 2 ** (32 * (stride / 5) - 1) / scale;
  // Four 131,072-cell sides, all nominal steps and normalised bin weights. Even this
  // deliberately pessimistic density bound leaves room for the full physical cap.
  const densityBound = 4 * 131072 * 65536;
  expect(signedRange).toBeGreaterThan(2 * densityBound * 1024);
});

it('completes a grazing step across an entirely wet float32 footprint', () => {
  const {rayCode} = getSpectralKernelCode();
  const depths = Float32Array.from({length: 258 * 4}, (_, cell) =>
    cell % 258 <= 256 ? 0.250001 : 2.250001
  );
  const footprint = rayCode.match(/struct BilinearFootprint\s*\{[^}]+\}/)?.[0];
  const helpers = [
    'getClampedFootprint',
    'sampleDepth',
    'getCentreLineCrossing',
    'getFootprintDryFraction',
    'getStepExtent'
  ].map(name => getFunctionCode(rayCode, name));
  const result = new Float32Array(2);
  execute(
    `
    const WIDTH = 258u; const HEIGHT = 4u; const depthsOffset = 0u;
    @group(0) @binding(0) var<storage, read> depths: array<f32>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    ${footprint}
    ${helpers.join('\n')}
    @compute @workgroup_size(1) fn main() {
      let extent = getStepExtent(vec2<f32>(256.5, 1.65), vec2<f32>(256.500030517578125, 2.15), 0.25);
      result[0] = extent.x;
      result[1] = extent.y;
    }`,
    depths,
    result
  );
  expect(Array.from(result)).toEqual([1, 1]);
});

it('computes finite emitted dispersion speeds at depth beyond the relative-depth product limit', () => {
  const {mediumCode} = getSpectralKernelCode();
  expect(mediumCode).toContain('let speeds = getExtendedWaveSpeeds(');
  const result = new Float32Array(2);
  execute(
    `
    const WAVE_GRAVITY: f32 = 9.80665; const WAVE_MINIMUM_DISPERSION_DEPTH: f32 = 0.05;
    @group(0) @binding(0) var<storage, read> input: array<f32>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    ${getFunctionCode(mediumCode, 'getBoundedHyperbolicTangent')}
    ${getFunctionCode(mediumCode, 'getWaveSpeeds')}
    ${getFunctionCode(mediumCode, 'getExtendedWaveSpeeds')}
    @compute @workgroup_size(1) fn main() {
      let speeds = getExtendedWaveSpeeds(input[0], input[1]);
      result[0] = speeds.x;
      result[1] = speeds.y;
    }`,
    Float32Array.of(9999, 1e32),
    result
  );
  expect(result[0]).toBeCloseTo(9.80665 / 9999, 9);
  expect(result[1]).toBeCloseTo(9.80665 / (2 * 9999), 9);
});

it('documents the Q48 whole-sea floor and clipping status separately', () => {
  const {rayCode} = getSpectralKernelCode();
  const scale = Number(rayCode.match(/const FLUX_SCALE: f32 = ([.\de+]+);/i)?.[1]);
  const largestPeriodWeight = Math.max(...getWavePeriodBins(12, 8).map(bin => bin.weight));
  const energyQuantumFloor = (0.5 * 16384 * 16 * 8) / (scale * largestPeriodWeight);
  expect(energyQuantumFloor.toExponential(2)).toBe('1.24e-8');
  const docs = readFileSync(
    new URL('../../../../../docs/api/gpu-raster/wave-refraction.md', import.meta.url),
    'utf8'
  );
  expect(docs).toContain('Whole-sea resolution');
  expect(docs).toContain('1.24e-8');
  expect(docs).toContain('Quantisation loss does not set');
  expect(docs).toMatch(/output\.status\.overflow[^\n]+beyond the float32 roundoff allowance/);
});

it('grounds the emitted southern boundary ray at x = 0.75 beside missing data', () => {
  const {rayCode} = getSpectralKernelCode();
  const depthOffset = 2 ** -14;
  const depths = Float32Array.of(-10000, 0.25, 0.25 + depthOffset, 0.25 - 3 * depthOffset);
  const grid = makeWaveGrid(2, 2, 25);
  const southernStops: number[] = [];
  computeWaveRefractionOnCPU({
    grid,
    settings: {period: 12, directionFromDegrees: 270, stepSize: 1},
    boundary: makeWaveBoundary(grid, () => [1, 270]),
    elevation: Float32Array.of(NaN, -depths[1], -depths[2], -depths[3]),
    raysPerCell: 2,
    rayStride: 1,
    onRay: path => {
      if (path[1] > 1.5) southernStops.push(path[path.length - 2]);
    }
  });
  expect(southernStops).toEqual([0.75]);
  const footprint = rayCode.match(/struct BilinearFootprint\s*\{[^}]+\}/)?.[0];
  const helpers = [
    'getClampedFootprint',
    'sampleDepth',
    'getCentreLineCrossing',
    'getFootprintDryFraction',
    'getStepExtent'
  ].map(name => getFunctionCode(rayCode, name));
  const result = new Float32Array(2);
  execute(
    `
    const WIDTH = 2u; const HEIGHT = 2u; const depthsOffset = 0u;
    @group(0) @binding(0) var<storage, read> depths: array<f32>;
    @group(0) @binding(1) var<storage, read_write> result: array<f32>;
    ${footprint}
    ${helpers.join('\n')}
    @compute @workgroup_size(1) fn main() {
      let start = vec2<f32>(0.001, 1.75);
      let end = vec2<f32>(1.0009999981467148, 1.7499391183909403);
      let extent = getStepExtent(start, end, 0.25);
      result[0] = start.x + extent.x * (end.x - start.x);
      result[1] = extent.y;
    }`,
    depths,
    result
  );
  expect(result[0]).toBeCloseTo(0.75, 5);
  expect(result[1]).toBe(0);
});

it('tests the emitted launch at the physical dry east-face entrance', () => {
  const {rayCode} = getSpectralKernelCode();
  const width = 513;
  const height = 2048;
  const grid = makeWaveGrid(width, height, 25);
  const [columnDirection, rowDirection] = getGPUWaveRefractionParameterValues(
    {
      period: 12,
      periodBinCount: 2,
      stepSize: 1,
      directionFromDegrees: 0.0017923751039349884
    },
    grid
  ).subarray(8, 10);
  const cast = Math.fround;
  const across = cast(
    cast(Math.min(0, cast(-rowDirection * width)) + Math.min(0, cast(columnDirection * height))) +
      0.5 / 8
  );
  const originX = cast(-rowDirection * across);
  const originY = cast(columnDirection * across);
  const depth = Float32Array.from({length: width * height}, (_, cell) =>
    cell < width * 51 ? 0 : 0.5
  );
  const result = new Float32Array(6);
  const footprint = rayCode.match(/struct BilinearFootprint\s*\{[^}]+\}/)?.[0];
  const helpers = [
    'getSpectralRayEntry',
    'getClampedFootprint',
    'sampleDepth',
    'getCentreLineCrossing',
    'getSpectralRayStart'
  ].map(name => getFunctionCode(rayCode, name));
  const program = `
    const WIDTH = 513u; const HEIGHT = 2048u; const depthsOffset = 0u;
    @group(0) @binding(0) var<storage, read> depths: array<f32>;
    @group(0) @binding(1) var<storage, read> ray: array<f32>;
    @group(0) @binding(2) var<storage, read_write> result: array<f32>;
    ${footprint}
    ${helpers.join('\n')}
    @compute @workgroup_size(1) fn main() {
      let direction = vec2<f32>(ray[2], ray[3]);
      let gridSize = vec2<f32>(513.0, 2048.0);
      let entry = getSpectralRayEntry(vec2<f32>(ray[0], ray[1]), direction, gridSize);
      let start = getSpectralRayStart(entry, direction, gridSize, 0.25);
      result[0] = entry.x;
      result[1] = entry.y;
      result[2] = entry.w;
      result[3] = start.z;
      result[4] = start.x;
      result[5] = start.y;
    }`;
  const ray = Float32Array.of(originX, originY, columnDirection, rowDirection);
  execute(program, depth, ray, result);
  expect(result[0]).toBe(513);
  expect(result[1]).toBeGreaterThan(50);
  expect(result[1]).toBeLessThan(51);
  expect(result[2]).toBeGreaterThan(0);
  expect(result[3]).toBe(0);
  expect(rayCode).toContain('getSpectralRayStart(entry, launchDirection, extent, minimumDepth)');
  const expectedRow = result[1];
  execute(program, depth.fill(0.5), ray, result);
  expect(Array.from(result.subarray(3))).toEqual([1, 513, expectedRow]);

  // Two wet endpoints can surround a dry centre line within the usual 0.001-cell inset.
  depth.fill(1).fill(0.24999, width, 2 * width);
  execute(program, depth, Float32Array.of(513.14995, 0, -0.1, 1), result);
  expect(result[1]).toBeLessThan(1.5);
  expect(Array.from(result.subarray(3))).toEqual([1, 513, result[1]]);
});

it('tracks a grazing step locally until the normal motion is representable', () => {
  const {rayCode} = getSpectralKernelCode();
  const faceStep = rayCode.match(/struct SpectralFaceStep\s*\{[^}]+\}/)?.[0];
  const result = new Float32Array(5);
  execute(
    `
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    ${faceStep}
    ${getFunctionCode(rayCode, 'advanceSpectralFaceStep')}
    @compute @workgroup_size(1) fn main() {
      let face = vec2<f32>(513.0, 50.0);
      let sign = vec2<f32>(-1.0, 0.0);
      let inward = vec2<f32>(-0.0000152587890625, 0.5);
      var current = SpectralFaceStep(face, vec2<f32>(0.0), 1.0);
      for (var step = 0u; step < 3u; step++) {
        current = advanceSpectralFaceStep(current.position, inward, face, sign, current.inwardDistance);
      }
      result[0] = current.position.x;
      result[1] = current.inwardDistance.x;
      result[2] = current.position.y;
      let back = advanceSpectralFaceStep(current.position, vec2<f32>(0.00006103515625, 0.5),
        face, sign, current.inwardDistance);
      result[3] = back.fraction;
      result[4] = back.position.x;
    }`,
    result
  );
  expect(Array.from(result)).toEqual([513 - 2 ** -14, 3 * 2 ** -16, 51.5, 0.75, 513]);
});
