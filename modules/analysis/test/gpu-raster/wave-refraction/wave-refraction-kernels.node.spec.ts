// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes,
  type WGSLKernelNodeRecord
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUWaveRefractionParameterValues,
  getWavePeriodBins,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  GPUWaveRefraction,
  type GPUWaveRefractionProps
} from '../../../src/raster-analysis/wave-refraction/index';
import {
  createKernelAuditContext,
  getDeclaredNodes,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {makeWaveGrid} from './wave-refraction-fixtures';

function makeProps({view}: KernelAuditContext, parameterLength: number): GPUWaveRefractionProps {
  return {
    grid: makeWaveGrid(4, 6, 25),
    elevation: {
      id: 'bed',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', 24)},
      validity: view('uint32', 24)
    },
    parameters: view('float32', parameterLength),
    directionBinCount: 3,
    output: {
      energyRatio: view('float32', 24),
      direction: view('float32x2', 24),
      rayDensity: view('float32', 24),
      boundaryShare: view('float32', 24),
      arrivalTime: view('float32', 24),
      validity: view('uint32', 24),
      status: {converged: view('uint32', 1), iterationLimitReached: view('uint32', 1)}
    }
  };
}

const kernelNames = [
  'medium-speeds',
  'medium-gradient',
  'reset-deposits',
  'reset-limit',
  'reset-arrivals',
  'rays',
  'publish',
  'publish-diagnostics',
  'publish-status'
];

function getKernels(context: KernelAuditContext): WGSLKernelNodeRecord[] {
  return kernelNames.map(name => {
    const kernel = getWGSLKernelNodeRecord(context.graph, `wave-refraction-${name}`);
    if (!kernel) throw new Error(`Missing wave-refraction kernel ${name}`);
    return kernel;
  });
}

function getLegacyKernelDigest(kernel: WGSLKernelNodeRecord): string {
  const source = kernel.source
    .replace(/\/\/[^\n]*/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  return createHash('sha256')
    .update(JSON.stringify([kernel.variant, kernel.constants, source]))
    .digest('hex');
}

it('keeps the legacy WGSL, dispatch and bindings for a 56-word parameter view', () => {
  const context = createKernelAuditContext('wave-refraction-legacy');
  try {
    recordWGSLKernelNodes(context.graph);
    new GPUWaveRefraction(makeProps(context, 56)).addToGraph(context.graph);
    // Generated from the original kernels with the same views and compile-time options.
    expect(getKernels(context).map(getLegacyKernelDigest)).toEqual([
      '9add7b5a4823a6a10dd41fbadb034a16b3e9323891bd220e6767a699a5ed6511',
      '2a1d0460539b23cf41497b6441b1c90037196e5a2e1aecc43ff34f71295194bb',
      'c56c91db27d499622fb46df313d01a1cc556f1f683aff3af398fc2fc32102e75',
      '3899797029b47c2b7d18cf45f9e96656cd16e0f84e2dbd73e27adf34dd1356ad',
      '642128659649720e39495d10057e1e55cf31628e222ada352a433dd9f3d37c2f',
      'df950fdefc852ee7f17c43e3b2139fc616f82ee5dbaaeb0d9d9e524f92346c7b',
      'a0f4d757bce40aa26ff366412bae083348afde347a5464376b9adb3c8bd766fe',
      '490498f6da6f67a0a2c16f4a79fa7563e7b9bdb2619a2b0ccff3b526c5cd9000',
      'bb4fb53f4cba2b49ecbfce2ab3e619d8041b22adaffcb31b962802ce7aabe203'
    ]);
  } finally {
    context.device.destroy();
  }
});

it.each([
  {periodBinCount: 3, hasBoundary: false, expectedRays: 135},
  {periodBinCount: 1, hasBoundary: true, expectedRays: 120},
  {periodBinCount: 3, hasBoundary: true, expectedRays: 360}
])('declares period count $periodBinCount with boundary $hasBoundary on a rectangular grid', ({
  periodBinCount,
  hasBoundary,
  expectedRays
}) => {
  const context = createKernelAuditContext('wave-refraction-variants');
  try {
    const {graph, view} = context;
    recordWGSLKernelNodes(graph);
    const props = makeProps(context, GPU_WAVE_REFRACTION_PARAMETER_LENGTH);
    const boundary = hasBoundary
      ? {energyRatio: view('float32', 16), directionFromDegrees: view('float32', 16)}
      : undefined;
    const contributor = new GPUWaveRefraction({...props, periodBinCount, boundary});
    contributor.addToGraph(graph);
    const [mediumSpeeds, mediumGradient, , , , rays] = getKernels(context);
    expect(contributor.rayCount).toBe(expectedRays);
    expect(rays.invocationCount).toBe(expectedRays);
    expect(mediumSpeeds.invocationCount).toBe(24 * periodBinCount);
    expect(mediumGradient.invocationCount).toBe(24 * periodBinCount);
    for (const kernel of getKernels(context)) {
      const entry = new WgslReflect(kernel.source).entry.compute[0];
      expect(entry.name).toBe('main');
      expect(kernel.bindings.length).toBeLessThanOrEqual(8);
    }
    if (boundary) {
      expect(
        () =>
          new GPUWaveRefraction({
            ...props,
            boundary: {...boundary, energyRatio: view('float32', 15)}
          })
      ).toThrow(/boundary.energyRatio.*16 rows/);
      expect(
        () =>
          new GPUWaveRefraction({
            ...props,
            boundary,
            parameters: view('float32', 56)
          })
      ).toThrow(/parameters.*92 float32/);
    }
  } finally {
    context.device.destroy();
  }
});

it('makes the spectral uniform entry on the far face representably interior', () => {
  const context = createKernelAuditContext('wave-refraction-far-entry');
  try {
    recordWGSLKernelNodes(context.graph);
    new GPUWaveRefraction({
      ...makeProps(context, GPU_WAVE_REFRACTION_PARAMETER_LENGTH),
      periodBinCount: 3
    }).addToGraph(context.graph);
    const rays = getKernels(context)[5].source;
    expect(rays).toContain('getSpectralRayEntry(origin, launchDirection, extent)');
    expect(rays).not.toContain('getInteriorEntryCoordinate');
  } finally {
    context.device.destroy();
  }
});

it('resolves a weak many-bin sea using the emitted fixed-point scale', () => {
  const context = createKernelAuditContext('wave-refraction-weak-energy');
  try {
    recordWGSLKernelNodes(context.graph);
    const {view} = context;
    new GPUWaveRefraction({
      ...makeProps(context, GPU_WAVE_REFRACTION_PARAMETER_LENGTH),
      directionBinCount: 16,
      periodBinCount: 8,
      raysPerCell: 8,
      boundary: {energyRatio: view('float32', 16), directionFromDegrees: view('float32', 16)}
    }).addToGraph(context.graph);
    const rays = getKernels(context)[5].source;
    const scale = Number(rays.match(/const FLUX_SCALE: f32 = ([.\de+]+);/i)?.[1]);
    const stepSize = 1 / 16384;
    const energy = 1e-4;
    let restored = 0;
    for (const {weight} of getWavePeriodBins(12, 8)) {
      // Equal quarter footprints, eight rays in each of sixteen coincident directions.
      const units = Math.round((energy * stepSize * weight * scale) / (16 * 8 * 4));
      restored += (units / (stepSize * scale)) * 16 * 8 * 4;
    }
    expect(restored / energy).toBeCloseTo(1, 3);
  } finally {
    context.device.destroy();
  }
});

it('rejects a frame packed for another direction or period count before spectral tracing', () => {
  const context = createKernelAuditContext('wave-refraction-shape-guard');
  try {
    recordWGSLKernelNodes(context.graph);
    new GPUWaveRefraction({
      ...makeProps(context, GPU_WAVE_REFRACTION_PARAMETER_LENGTH),
      periodBinCount: 2
    }).addToGraph(context.graph);
    const rays = getKernels(context)[5].source;
    const compiled = [3, 2];
    const frame = getGPUWaveRefractionParameterValues(
      {
        directionFromDegrees: 270,
        period: 12,
        directionBinCount: 3,
        periodBinCount: 8
      },
      makeWaveGrid(4, 6, 25)
    );
    const actual = frame.slice(90, 92);
    const guard = rays.includes('if (!matchesParameterShape()) { return; }');
    const launched = !guard || compiled.every((value, index) => value === actual[index]);
    expect(launched).toBe(false);
  } finally {
    context.device.destroy();
  }
});

it('rejects overlapping writable status words', () => {
  const context = createKernelAuditContext('wave-refraction-status-alias');
  try {
    const props = makeProps(context, GPU_WAVE_REFRACTION_PARAMETER_LENGTH);
    const word = context.view('uint32', 1);
    const boundary = {
      energyRatio: context.view('float32', 16),
      directionFromDegrees: context.view('float32', 16)
    };
    expect(
      () =>
        new GPUWaveRefraction({
          ...props,
          boundary,
          output: {
            ...props.output,
            status: {overflow: word, iterationLimitReached: word}
          }
        })
    ).toThrow(/overlap/);
    const shared = context.buffer(260);
    const overflow = context.graph.createDataView(shared, {format: 'uint32', length: 1});
    const iterationLimitReached = context.graph.createDataView(shared, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(() =>
      new GPUWaveRefraction({
        ...props,
        boundary,
        output: {
          ...props.output,
          status: {overflow, iterationLimitReached}
        }
      }).addToGraph(context.graph)
    ).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('binds each legacy output to its original caller view and offset', () => {
  const context = createKernelAuditContext('wave-refraction-binding-wiring');
  try {
    const {graph, buffer} = context;
    recordWGSLKernelNodes(graph);
    const props = makeProps(context, 56);
    const shared = buffer(768);
    const energyRatio = graph.createDataView(shared, {
      format: 'float32',
      length: 24,
      byteOffset: 4
    });
    const rayDensity = graph.createDataView(shared, {
      format: 'float32',
      length: 24,
      byteOffset: 260
    });
    const boundaryShare = graph.createDataView(shared, {
      format: 'float32',
      length: 24,
      byteOffset: 520
    });
    const parameters = graph.createDataView(buffer(256), {
      format: 'float32',
      length: 56,
      byteOffset: 16
    });
    const elevationValues = graph.createDataView(buffer(128), {
      format: 'float32',
      length: 24,
      byteOffset: 12
    });
    const elevationValidity = graph.createDataView(buffer(128), {
      format: 'uint32',
      length: 24,
      byteOffset: 20
    });
    const output = {...props.output, energyRatio, rayDensity, boundaryShare};
    new GPUWaveRefraction({
      ...props,
      parameters,
      elevation: {
        id: 'bed',
        format: 'float32',
        validity: elevationValidity,
        storage: {kind: 'buffer', values: elevationValues}
      },
      output
    }).addToGraph(graph);
    const kernels = getKernels(context);
    const expectBindings = (
      suffix: string,
      expected: Record<string, GraphDataView | undefined>
    ) => {
      const kernel = kernels.find(record => record.id.endsWith(suffix))!;
      for (const [name, view] of Object.entries(expected)) {
        const binding = kernel.bindings.find(candidate => candidate.name === name);
        expect(view, name).toBeDefined();
        expect(binding?.view.buffer, name).toBe(view?.buffer);
        expect(binding?.view.byteOffset, name).toBe(view?.byteOffset);
        expect(binding?.view.length, name).toBe(view?.length);
        expect(binding?.view.format, name).toBe(view?.format);
      }
    };
    expectBindings('-medium-speeds', {
      parameters,
      elevation: elevationValues,
      elevationValidity
    });
    expectBindings('-rays', {parameters});
    expectBindings('-publish', {
      parameters,
      energyRatio,
      rayDensity,
      direction: output.direction,
      validity: output.validity
    });
    expectBindings('-publish-diagnostics', {
      parameters,
      boundaryShare,
      arrivalTime: output.arrivalTime
    });
    expectBindings('-publish-status', {
      converged: output.status?.converged,
      iterationLimitReached: output.status?.iterationLimitReached
    });
  } finally {
    context.device.destroy();
  }
});

it('rejects co-bound aligned status aliases before declaring any graph nodes', () => {
  const context = createKernelAuditContext('wave-refraction-early-aligned-preflight');
  try {
    const props = makeProps(context, GPU_WAVE_REFRACTION_PARAMETER_LENGTH);
    const shared = context.buffer(260);
    const word = (byteOffset: number) =>
      context.graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset});
    const initial = getDeclaredNodes(context).length;
    expect(
      () =>
        new GPUWaveRefraction({
          ...props,
          periodBinCount: 3,
          output: {
            ...props.output,
            status: {converged: word(0), inputIncomplete: word(4)}
          }
        })
    ).toThrow(/overlap/);
    expect(getDeclaredNodes(context)).toHaveLength(initial);
    new GPUWaveRefraction({
      ...props,
      periodBinCount: 3,
      output: {
        ...props.output,
        status: {converged: word(0), inputIncomplete: word(256)}
      }
    }).addToGraph(context.graph);
    expect(getDeclaredNodes(context).length).toBeGreaterThan(initial);
  } finally {
    context.device.destroy();
  }
});
