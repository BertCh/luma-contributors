// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {
  GPURasterPansharpen,
  type GPURasterPansharpenMetricsOutput,
  type GPURasterPansharpenMethod,
  type GPURasterPansharpenProps
} from '../../../src/raster-analysis/pansharpen/index';
import {getGPURasterPansharpenParameterValues} from '../../../src/raster-analysis/pansharpen/pansharpen-parameters';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getParsedKernelSources,
  getStorageBindingCount,
  getWorkgroupMemoryBytes
} from '../../utils/gpu-contributor-test-utils';
import {fuseRasterOnCPU, measureRasterOnCPU} from './pansharpen-oracle';
import {
  BROVEY_RATIO_OVERFLOW_SCENE,
  BROVEY_SCENE,
  CANCELLING_PAN_BOX_SCENE,
  CANCELLING_REFERENCE_SCENE,
  CANCELLING_WINDOW_QUALITY_SCENE,
  CONSTANT_PAN_SCENE,
  DEGRADED_PAN_SCENE,
  GRAM_SCHMIDT_SCENE,
  IHS_OUTPUT_OVERFLOW_SCENE,
  INTENSITY_VARIANCE_UNDERFLOW_SCENE,
  LARGE_IHS_INTENSITY_SCENE,
  makeQ4BlockScene,
  MASKED_HPF_SCENE,
  MAXIMUM_BOX_CONSTANT_SCENE,
  NARROW_INTENSITY_CONTRAST_SCENE,
  NARROW_PAN_CONTRAST_SCENE,
  NARROW_QUALITY_CONTRAST_SCENE,
  NATIVE_CALIBRATION_SCENE,
  QUATERNION_SCENE,
  SMALL_ERROR_SCENE,
  SMALL_IHS_PAN_SCENE,
  SPECTRAL_ANGLE_SCENE,
  UNEQUAL_WEIGHT_CANCELLATION_SCENE
} from './pansharpen-scenes';

function withFixture(
  run: (
    context: KernelAuditContext,
    props: GPURasterPansharpenProps,
    metrics: GPURasterPansharpenMetricsOutput
  ) => void
): void {
  const context = createKernelAuditContext('pansharpen');
  const {view} = context;
  const grid = makeGPURasterMetadata({width: 13, height: 11});
  const cellCount = grid.width * grid.height;
  const makeBand = (id: string) =>
    makeGPURasterBand(view('float32', cellCount), grid, {
      id,
      validity: view('uint32', cellCount)
    });
  const bandIds = ['blue', 'green', 'red', 'nir'];
  const metrics: GPURasterPansharpenMetricsOutput = {
    rmse: view('float32', 4),
    uiqi: view('float32', 4),
    meanUiqi: view('float32', 1),
    meanSpectralAngle: view('float32', 1),
    ergas: view('float32', 1),
    q4: view('float32', 1),
    status: {validCount: view('uint32', 1), spectralAngleValidCount: view('uint32', 1)}
  };
  try {
    run(
      context,
      {
        id: 'scene-fusion',
        grid,
        method: 'gram-schmidt',
        panchromatic: makeBand('pan'),
        multispectral: bandIds.map(makeBand),
        reference: bandIds.map(makeBand),
        parameters: view('float32', 6),
        output: {
          bands: bandIds.map(() => view('float32', cellCount)),
          validity: view('uint32', cellCount),
          status: {validCount: view('uint32', 1)},
          metrics
        }
      },
      metrics
    );
  } finally {
    context.device.destroy();
  }
}

it('packs named weights in band order and preserves a destination tail', () => {
  const output = new Float32Array(9).fill(42);
  expect(
    getGPURasterPansharpenParameterValues(
      ['nir', 'red'],
      {
        bandWeights: {red: 1, nir: 3},
        injectionGain: 2,
        resolutionRatio: 0.25
      },
      output
    )
  ).toBe(output);
  expect([...output]).toEqual([3 / 16, 1 / 16, 0, 0, 2, 0.25, 42, 42, 42]);
  expect([...getGPURasterPansharpenParameterValues(['red', 'nir'])]).toEqual([
    1 / 8,
    1 / 8,
    0,
    0,
    1,
    1
  ]);
});

it('names the invalid settings and accepted bounds', () => {
  const pack = getGPURasterPansharpenParameterValues;
  const bands = ['red', 'nir'];
  expect(() => pack(['red'])).toThrow(/^raster-pansharpen bandIds.length.*\[2, 4\]/);
  expect(() => pack(['red', 'red'])).toThrow(/^raster-pansharpen bandIds must contain unique/);
  expect(() => pack(bands, {}, new Float32Array(5))).toThrow(
    /^raster-pansharpen destination.*6 float32/
  );
  expect(() => pack(bands, {bandWeights: {red: 1, extra: 1}})).toThrow(
    /^raster-pansharpen bandWeights must contain exactly/
  );
  expect(() => pack(bands, {bandWeights: {red: -1, nir: 1}})).toThrow(
    /^raster-pansharpen bandWeights.red.*\[0, Infinity\]/
  );
  expect(() => pack(bands, {bandWeights: {red: -1e-100, nir: 2e-100}})).toThrow(
    /^raster-pansharpen bandWeights.red must be nonnegative/
  );
  expect(() => pack(bands, {bandWeights: {red: 0, nir: 0}})).toThrow(
    /^raster-pansharpen bandWeights must contain a positive/
  );
  expect(() => pack(bands, {injectionGain: Infinity})).toThrow(
    /^raster-pansharpen injectionGain.*\[0, Infinity\]/
  );
  expect(() => pack(bands, {resolutionRatio: 2})).toThrow(
    /^raster-pansharpen resolutionRatio.*\[0, 1\]/
  );
  expect(() => pack(bands, {resolutionRatio: 1e-100})).toThrow(
    /^raster-pansharpen resolutionRatio.*\(0, 1\]/
  );
});

it('rejects unsupported scene shapes, methods, band IDs and metric routes', () => {
  withFixture((_, props, metrics) => {
    const construct = (patch: Partial<GPURasterPansharpenProps>) =>
      new GPURasterPansharpen({...props, ...patch});
    expect(() => construct({multispectral: undefined!})).toThrow(
      /^scene-fusion multispectral must be an ordered band array/
    );
    expect(() => construct({grid: {...props.grid, width: 0}})).toThrow(
      /^scene-fusion grid dimensions must be positive integers/
    );
    expect(() => construct({grid: {...props.grid, width: 4097, height: 4096}})).toThrow(
      /^scene-fusion grid cells.*16777216/
    );
    expect(() => construct({grid: {...props.grid, affine: [1, 0, 0, 0, NaN, 0]}})).toThrow(
      /^scene-fusion grid affine must be six finite/
    );
    expect(() =>
      construct({grid: {...props.grid, pixelInterpretation: 'unknown' as 'point'}})
    ).toThrow(/^scene-fusion grid.pixelInterpretation must be area or point/);
    expect(() => construct({method: 'unsupported' as GPURasterPansharpenMethod})).toThrow(
      /^scene-fusion method must be brovey, fast-ihs, gram-schmidt or hpf/
    );
    expect(() => construct({boxFilterSize: 3})).toThrow(
      /^scene-fusion boxFilterSize is only supported for method hpf/
    );
    expect(() => construct({method: 'hpf', boxFilterSize: 19})).toThrow(
      /^scene-fusion boxFilterSize.*\[1, 17\]/
    );
    expect(() => construct({method: 'hpf', boxFilterSize: 6})).toThrow(
      /^scene-fusion boxFilterSize must be odd/
    );
    expect(() => construct({multispectral: props.multispectral.slice(0, 1)})).toThrow(
      /^scene-fusion multispectral.length.*\[2, 4\]/
    );
    expect(() =>
      construct({multispectral: [...props.multispectral, props.multispectral[0]]})
    ).toThrow(/^scene-fusion multispectral.length.*\[2, 4\]/);
    expect(() =>
      construct({multispectral: props.multispectral.map(band => ({...band, id: 'red'}))})
    ).toThrow(/^scene-fusion multispectral must contain unique/);
    expect(() => construct({reference: undefined})).toThrow(
      /^scene-fusion reference and output.metrics must be supplied together/
    );
    expect(() => construct({reference: null!})).toThrow(
      /^scene-fusion reference must be an ordered band array/
    );
    expect(() => construct({reference: [...props.reference!].reverse()})).toThrow(
      /^scene-fusion reference must have the same band IDs in the same order/
    );
    expect(() => construct({output: {...props.output, bands: []}})).toThrow(
      /^scene-fusion output.bands must have one view/
    );
    expect(() =>
      construct({
        multispectral: props.multispectral.slice(0, 2),
        reference: props.reference!.slice(0, 2),
        output: {...props.output, bands: props.output.bands.slice(0, 2), metrics}
      })
    ).toThrow(/^scene-fusion output.metrics.q4 requires exactly four/);
  });
});

it('rejects malformed views, calibration and aliased outputs with named bounds', () => {
  withFixture(({view}, props, metrics) => {
    const construct = (patch: Partial<GPURasterPansharpenProps>) =>
      new GPURasterPansharpen({...props, ...patch});
    expect(() => construct({parameters: view('float32', 5)})).toThrow(
      /^scene-fusion parameters must have 6 rows/
    );
    expect(() =>
      construct({parameters: view('uint32', 6) as unknown as GraphDataView<'float32'>})
    ).toThrow(/^scene-fusion parameters.*float32/);
    expect(() => construct({panchromatic: {...props.panchromatic, scale: Infinity}})).toThrow(
      /^scene-fusion panchromatic.scale.*finite/
    );
    expect(() =>
      construct({panchromatic: {...props.panchromatic, validity: view('uint32', 3)}})
    ).toThrow(/^scene-fusion panchromatic.validity.*143 rows/);
    expect(() => construct({panchromatic: {...props.panchromatic, id: ''}})).toThrow(
      /^scene-fusion panchromatic band requires an identifier/
    );
    expect(() =>
      construct({
        panchromatic: makeGPURasterBand(view('sint32', 143), props.grid, {noDataValue: 2 ** 31})
      })
    ).toThrow(/^scene-fusion panchromatic.noDataValue.*2147483647/);
    expect(() =>
      construct({
        output: {...props.output, bands: [view('float32', 142), ...props.output.bands.slice(1)]}
      })
    ).toThrow(/^scene-fusion output.bands\[0\] must have 143 rows/);
    expect(() => construct({output: {...props.output, validity: view('uint32', 142)}})).toThrow(
      /^scene-fusion output.validity must have 143 rows/
    );
    expect(() =>
      construct({output: {...props.output, status: {validCount: view('uint32', 2)}}})
    ).toThrow(/^scene-fusion output.status.validCount must have 1 rows/);
    expect(() =>
      construct({output: {...props.output, metrics: {...metrics, rmse: view('float32', 2)}}})
    ).toThrow(/^scene-fusion output.metrics.rmse must have 4 rows/);
    expect(() =>
      construct({output: {...props.output, metrics: {...metrics, uiqi: view('float32', 2)}}})
    ).toThrow(/^scene-fusion output.metrics.uiqi must have 4 rows/);
    expect(() =>
      construct({output: {...props.output, metrics: {...metrics, meanSpectralAngle: undefined!}}})
    ).toThrow(/^scene-fusion output.metrics.meanSpectralAngle must be a packed float32 view/);
    expect(() =>
      construct({
        output: {
          ...props.output,
          metrics: {
            ...metrics,
            status: {...metrics.status, spectralAngleValidCount: view('uint32', 3)}
          }
        }
      })
    ).toThrow(/^scene-fusion output.metrics.status.spectralAngleValidCount must have 1 rows/);
    expect(() =>
      construct({
        output: {...props.output, bands: [props.output.bands[1], ...props.output.bands.slice(1)]}
      })
    ).toThrow(/^scene-fusion output\[1\].*must not overlap/);
    const band = props.multispectral[0];
    const storage = band.storage;
    if (storage.kind !== 'buffer' || storage.values.format !== 'float32')
      throw new Error('expected float32 fixture band');
    expect(() =>
      construct({
        output: {
          ...props.output,
          bands: [storage.values as GraphDataView<'float32'>, ...props.output.bands.slice(1)]
        }
      })
    ).toThrow(/^scene-fusion output\[0\].*must not overlap/);
  });
});

it('refuses status destinations without a writer', () => {
  withFixture(({view}, props, metrics) => {
    const status = {...props.output.status, complete: view('uint32', 1)};
    expect(() => new GPURasterPansharpen({...props, output: {...props.output, status}})).toThrow(
      /^scene-fusion output.status.complete has no writer; supported fields: validCount/
    );
    const metricStatus = {...metrics.status, complete: view('uint32', 1)};
    expect(
      () =>
        new GPURasterPansharpen({
          ...props,
          output: {...props.output, metrics: {...metrics, status: metricStatus}}
        })
    ).toThrow(
      /^scene-fusion output.metrics.status.complete has no writer; supported fields: validCount, spectralAngleValidCount/
    );
    expect(
      () => new GPURasterPansharpen({...props, output: {...props.output, status: undefined!}})
    ).toThrow(/^scene-fusion output.status must supply validCount/);
  });
});

it('preflights graph ownership and the largest scratch binding before declaring resources', () => {
  withFixture((context, props) => {
    const other = createKernelAuditContext('different-graph');
    try {
      expect(() => new GPURasterPansharpen(props).getCommandNodes(other.graph)).toThrow(
        /^scene-fusion views must belong to the target graph/
      );
    } finally {
      other.device.destroy();
    }
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBufferBindingSize: 2048}
    });
    const before = getAuditResourceCounts(context);
    expect(() => new GPURasterPansharpen(props).getCommandNodes(context.graph)).toThrow(
      /^scene-fusion packed spectra scratch needs 2288 bytes.*2048/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  });
});

it.each([
  'brovey',
  'fast-ihs',
  'gram-schmidt',
  'hpf'
] as const)('declares parsable %s WGSL within the command and binding budgets', method => {
  withFixture(({graph}, props) => {
    const contributor = new GPURasterPansharpen({
      ...props,
      method,
      ...(method === 'hpf' ? {boxFilterSize: 17} : {})
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.workload?.variant === 'metrics-merge')).toHaveLength(1);
    expect(nodes.filter(node => node.workload?.variant === 'gram-schmidt-merge')).toHaveLength(
      method === 'gram-schmidt' ? 1 : 0
    );
    expect(nodes.some(node => node.id === 'scene-fusion-box-filter')).toBe(method === 'hpf');
    // Exercise the resource scheduler with the two metric rows sharing one buffer.
    for (const node of nodes) graph.add({...node, compile: () => ({encode() {}})});
    const compiled = graph.compile();
    try {
      const order = compiled.stats.nodeOrder;
      const publication = order.indexOf('scene-fusion-publish-metrics');
      expect(publication).toBeGreaterThan(0);
      for (const reduction of ['scene-fusion-metrics-reduce-1', 'scene-fusion-quality-reduce-0']) {
        expect(order.indexOf(reduction)).toBeGreaterThanOrEqual(0);
        expect(order.indexOf(reduction)).toBeLessThan(publication);
      }
    } finally {
      compiled.destroy();
    }
    const sources = getParsedKernelSources(nodes);
    const metricsSample = sources.configurations.find(module =>
      module.id.includes('metrics-reduce-0')
    )!;
    expect(metricsSample.source).toContain('workgroupBarrier()');
    expect(metricsSample.source).toContain('scaledSquaredError');
    const qualitySample = sources.configurations.find(module =>
      module.id.includes('quality-reduce-0')
    )!;
    expect(qualitySample.source).toContain('calculateWindowMoments');
    expect(qualitySample.source).toContain('getAdditionRoundingError(accumulator.value.x');
    expect(qualitySample.source).toContain('multiplyByConjugate');
    const merge = sources.configurations.find(module => module.id.includes('metrics-reduce-1'))!;
    expect(merge.source).toContain('decodeMoments');
    expect(merge.source).not.toContain('readPixel');
    if (method === 'brovey') {
      const fusion = sources.configurations.find(module => module.id.endsWith('-fuse'))!;
      // Require an explicit refusal before an unrepresentable ratio is used in a product.
      expect(fusion.source).toContain('if (!finite(ratio)) { return vec4f(missing()); }');
    }
    expect(sources.configurations.length).toBeGreaterThan(0);
    for (const module of sources.configurations) {
      expect(getStorageBindingCount(module.source)).toBeLessThanOrEqual(8);
      expect(getWorkgroupMemoryBytes(module)).toBeLessThanOrEqual(16384);
    }
  });
});

it('retains the original method, band identities and output maps after construction', () => {
  withFixture(({graph, view}, props) => {
    const bands = [...props.multispectral];
    const capturedBand = bands[0];
    const outputBands = [...props.output.bands];
    const original = outputBands[0];
    const mutable = {...props, multispectral: bands, output: {...props.output, bands: outputBands}};
    const contributor = new GPURasterPansharpen(mutable);
    bands.pop();
    mutable.method = 'hpf';
    mutable.grid.width = 1;
    capturedBand.id = 'changed';
    (capturedBand as GPURasterBand).scale = 9;
    outputBands[0] = view('float32', 1);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.some(node => node.workload?.variant === 'gram-schmidt-sample')).toBe(true);
    expect(nodes.filter(node => node.workload?.variant === 'publish-band')).toHaveLength(4);
    const first = nodes.find(node => node.id === 'scene-fusion-publish-band-0')!;
    expect(
      first.resources?.some(resource => 'buffer' in resource && resource.buffer === original)
    ).toBe(true);
  });
});

it('matches the degraded-PAN MS spectra and produces ideal quality', () => {
  const scene = DEGRADED_PAN_SCENE;
  for (const method of ['brovey', 'fast-ihs', 'gram-schmidt'] as const) {
    const fused = fuseRasterOnCPU(scene, method);
    expect(fused.bands).toEqual(scene.multispectral.map(band => band.values));
    const metrics = measureRasterOnCPU(fused, scene, 0.25);
    expect(metrics).toMatchObject({
      rmse: [0, 0, 0, 0],
      uiqi: [1, 1, 1, 1],
      meanUiqi: 1,
      ergas: 0,
      q4: 1,
      validCount: 4,
      spectralAngleValidCount: 4
    });
    expect(metrics.meanSpectralAngle).toBeCloseTo(0, 5);
  }
});

it('distinguishes a Brovey ratio, its zero guard and weighted IHS', () => {
  expect(fuseRasterOnCPU(BROVEY_SCENE, 'brovey')).toEqual({
    bands: [
      [4, -2],
      [12, 2]
    ],
    validity: [1, 1],
    validCount: 2
  });
  expect(fuseRasterOnCPU(BROVEY_SCENE, 'fast-ihs', {bandWeights: {nir: 1, red: 3}}).bands).toEqual([
    [7, 8],
    [11, 12]
  ]);
});

it('distinguishes GS contrast matching, its joint support and the clipped HPF box', () => {
  const gs = fuseRasterOnCPU(GRAM_SCHMIDT_SCENE, 'gram-schmidt');
  expect(gs.validity).toEqual([1, 1, 1, 1, 0]);
  gs.bands[0].slice(0, 4).forEach((value, index) => expect(value).toBeCloseTo(6 - 2 * index, 10));
  expect(gs.bands[0][4]).toBeNaN();
  expect(gs.bands[1]).toEqual([2, 2, 2, 2, NaN]);
  expect(fuseRasterOnCPU(MASKED_HPF_SCENE, 'hpf', {injectionGain: 0.5})).toEqual({
    bands: [
      [8.5, 11.5, NaN, 10],
      [18.5, 21.5, NaN, 20]
    ],
    validity: [1, 1, 0, 1],
    validCount: 3
  });
});

it('retains constant spectra with GS and HPF, including a matched zero-mean band', () => {
  for (const method of ['gram-schmidt', 'hpf'] as const) {
    const fused = fuseRasterOnCPU(CONSTANT_PAN_SCENE, method);
    expect(fused.bands).toEqual(CONSTANT_PAN_SCENE.multispectral.map(band => band.values));
    expect(measureRasterOnCPU(fused, CONSTANT_PAN_SCENE)).toMatchObject({
      rmse: [0, 0, 0, 0],
      uiqi: [1, 1, 1, 1],
      ergas: 0,
      q4: 1
    });
  }
});

it('distinguishes single-block Q4 from per-band UIQI and verifies ERGAS scaling', () => {
  const metrics = measureRasterOnCPU(
    fuseRasterOnCPU(QUATERNION_SCENE, 'hpf'),
    QUATERNION_SCENE,
    0.25
  );
  expect(metrics.rmse).toEqual([1, 2, 0, 0]);
  expect(metrics.uiqi).toEqual([0, 0, 1, 1]);
  expect(metrics.meanUiqi).toBe(0.5);
  expect(metrics.q4).toBeCloseTo(0.8, 12);
  expect(metrics.ergas).toBeCloseTo((25 * Math.sqrt(5)) / 6, 12);
});

it('averages angles over valid nonzero pairs in degrees', () => {
  const metrics = measureRasterOnCPU(
    fuseRasterOnCPU(SPECTRAL_ANGLE_SCENE, 'hpf'),
    SPECTRAL_ANGLE_SCENE
  );
  expect(metrics.validCount).toBe(4);
  expect(metrics.spectralAngleValidCount).toBe(3);
  expect(metrics.meanSpectralAngle).toBeCloseTo((90 + 180 + 0) / 3, 5);
});

it.each([
  'buffer',
  'texture'
] as const)('validates affine and overview for %s bands alike', storage => {
  withFixture((context, props) => {
    const {graph, texture} = context;
    const {width, height} = props.grid;
    const panchromatic: GPURasterBand =
      storage === 'buffer'
        ? props.panchromatic
        : {
            id: 'pan',
            format: 'float32',
            storage: {
              kind: 'texture',
              view: graph.createTextureView(texture('r32float', width, height))
            }
          };
    const make = (grid: GPURasterPansharpenProps['grid']) =>
      new GPURasterPansharpen({...props, grid, panchromatic});
    expect(() => make(props.grid)).not.toThrow();
    expect(() => make({...props.grid, affine: undefined!})).toThrow(
      /^scene-fusion grid.affine must contain six finite coefficients/
    );
    expect(() => make({...props.grid, affine: [1, 0, 0, 0, 0, 0]})).toThrow(
      /^scene-fusion grid.affine must be invertible/
    );
    expect(() => make({...props.grid, level: -1})).toThrow(
      /^scene-fusion grid.level.*0, 9007199254740991/
    );
    expect(() => make({...props.grid, levelZeroOrigin: [0, NaN]})).toThrow(
      /^scene-fusion grid.levelZeroOrigin must contain two finite coordinates/
    );
  });
});

it('refuses the eight-binding route before allocation and retries seven bindings on the same graph', () => {
  withFixture((context, props, metrics) => {
    const {graph, device} = context;
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBuffersPerShaderStage: 7}
    });
    const before = getAuditResourceCounts(context);
    expect(() => graph.add(new GPURasterPansharpen(props))).toThrow(
      /^scene-fusion selected route needs 8 storage buffers per shader stage \(maxStorageBuffersPerShaderStage 7\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const withoutQ4 = {...props, output: {...props.output, metrics: {...metrics, q4: undefined}}};
    expect(() => graph.add(new GPURasterPansharpen(withoutQ4))).not.toThrow();
    expect(getAuditResourceCounts(context).nodes).toBeGreaterThan(before.nodes);
  });
});

it.each([
  'buffer',
  'texture'
] as const)('declares native-offset integer calibration for %s PAN', storage => {
  withFixture(({graph, texture, view}, props) => {
    const {width, height} = props.grid;
    const raw = {id: 'pan', format: 'uint32', scale: 1, offset: -16777216} as const;
    const panchromatic: GPURasterBand =
      storage === 'buffer'
        ? {
            ...raw,
            storage: {kind: 'buffer', values: view('uint32', width * height)}
          }
        : {
            ...raw,
            storage: {
              kind: 'texture',
              view: graph.createTextureView(texture('r32uint', width, height))
            }
          };
    const sources = getParsedKernelSources(
      new GPURasterPansharpen({...props, panchromatic}).getCommandNodes(graph)
    );
    const centered = sources.configurations.find(module =>
      module.id.includes('pan-recenter-integer')
    )!;
    expect(centered.source).toContain('let anchorBits = 16777216u;');
    expect(centered.source).toContain('f32(rawBits - anchorBits)');
    const gather = sources.configurations.find(module => module.id.includes('pan-native-gather'));
    if (storage === 'texture') {
      expect(gather?.source).toContain('var<storage, read_write> outputValues: array<u32>');
      expect(gather?.source).not.toContain('f32(rawSample)');
    } else {
      expect(gather).toBeUndefined();
    }
  });
});

it('preserves two-cell GS identity when the PAN mean is between float32 values', () => {
  const result = fuseRasterOnCPU(NARROW_PAN_CONTRAST_SCENE, 'gram-schmidt');
  expect(result.bands).toEqual([
    [1, 3],
    [1, 3]
  ]);
  expect(result.validity).toEqual([1, 1]);
});

it('preserves exactly cancelled and float32-near-cancelled Brovey bands with unequal weights', () => {
  const weights = {red: 1, nir: 6};
  const encoded = getGPURasterPansharpenParameterValues(['red', 'nir'], {bandWeights: weights});
  expect(6 * encoded[0] - encoded[1]).toBe(0);
  const result = fuseRasterOnCPU(UNEQUAL_WEIGHT_CANCELLATION_SCENE, 'brovey', {
    bandWeights: weights
  });
  expect(result.bands).toEqual(
    UNEQUAL_WEIGHT_CANCELLATION_SCENE.multispectral.map(band => band.values)
  );
  expect(result.validity).toEqual([1, 1]);
});

it('forms zero IHS detail before adding it to a small band', () => {
  expect(
    fuseRasterOnCPU(LARGE_IHS_INTENSITY_SCENE, 'fast-ihs', {bandWeights: {red: 1, nir: 0}}).bands
  ).toEqual([[2 ** 60], [1]]);
});

it('preserves a 65535 PAN constant at the center and edges of the maximum HPF box', () => {
  const result = fuseRasterOnCPU(MAXIMUM_BOX_CONSTANT_SCENE, 'hpf');
  expect(result.bands).toEqual(MAXIMUM_BOX_CONSTANT_SCENE.multispectral.map(band => band.values));
  expect(result.validCount).toBe(17 * 17);
});

it('keeps the one native unit beyond 2^24 after radiometric offset', () => {
  const result = fuseRasterOnCPU(NATIVE_CALIBRATION_SCENE, 'fast-ihs');
  expect(result).toEqual({bands: [[1], [1]], validity: [1], validCount: 1});
});

it('retains 2^-80 RMSE and 100 ERGAS for a 100 percent error', () => {
  const fused = fuseRasterOnCPU(SMALL_ERROR_SCENE, 'hpf');
  const metrics = measureRasterOnCPU(fused, SMALL_ERROR_SCENE);
  expect(metrics.rmse).toEqual([2 ** -80, 2 ** -80]);
  expect(metrics.ergas).toBe(100);
});

it('averages Q4 blocks and sliding UIQI windows after each local score is evaluated', () => {
  const scene = makeQ4BlockScene();
  const metrics = measureRasterOnCPU(fuseRasterOnCPU(scene, 'hpf'), scene);
  expect(metrics.q4).toBeCloseTo(0.5, 12);
  // Of 57 window columns, 25 lie fully in the exact half and 25 fully in the flat half.
  // For the other seven, k of eight columns carry alternating original deviations of ±1.
  // An odd k leaves a net +1 deviation. All 25 window rows repeat these same scores.
  const mixed = Array.from({length: 7}, (_, index) => {
    const preservedColumns = index + 1;
    const offset = (preservedColumns % 2) / 8;
    const variance = preservedColumns / 8 - offset ** 2;
    const contrast = (2 * preservedColumns) / 8 / (1 + variance);
    const luminance = (20 * (10 + offset)) / (100 + (10 + offset) ** 2);
    return contrast * luminance;
  });
  const expectedUiqi = (25 + mixed.reduce((total, quality) => total + quality, 0)) / 57;
  for (const quality of metrics.uiqi) expect(quality).toBeCloseTo(expectedUiqi, 12);
  expect(metrics.meanUiqi).toBeCloseTo(expectedUiqi, 12);
});

it('ignores empty Q4 blocks and gives a clipped valid block equal weight', () => {
  const scene = makeQ4BlockScene(true);
  const metrics = measureRasterOnCPU(fuseRasterOnCPU(scene, 'hpf'), scene);
  expect(metrics.validCount).toBe(33 * 32);
  expect(metrics.q4).toBeCloseTo((1 + 0.8) / 2, 12);
});

it('scores nonconstant fused data against a constant band as zero contrast agreement', () => {
  const fused = fuseRasterOnCPU(NARROW_QUALITY_CONTRAST_SCENE, 'hpf');
  const metrics = measureRasterOnCPU(fused, NARROW_QUALITY_CONTRAST_SCENE);
  expect(metrics.uiqi).toEqual([0, 1, 1, 1]);
  expect(metrics.q4).toBe(0);
});

it('resolves a half-unit GS intensity difference on a large common offset', () => {
  const result = fuseRasterOnCPU(NARROW_INTENSITY_CONTRAST_SCENE, 'gram-schmidt');
  expect(result.bands[1][0]).toBeCloseTo(1, 12);
  expect(result.bands[1][1]).toBeCloseTo(0, 12);
});

it('keeps ERGAS and UIQI sensitive to their nonzero means after cancellation', () => {
  const fused = fuseRasterOnCPU(CANCELLING_REFERENCE_SCENE, 'hpf');
  const metrics = measureRasterOnCPU(fused, CANCELLING_REFERENCE_SCENE);
  expect(metrics.ergas).toBe(100);
  expect(metrics.uiqi[0]).toBeCloseTo(0.8, 12);
  expect(metrics.meanUiqi).toBeCloseTo(0.9, 12);
});

it('uses a luminance factor of 0.8 when late cancellation leaves means of 1 and 0.5', () => {
  const fused = fuseRasterOnCPU(CANCELLING_WINDOW_QUALITY_SCENE, 'hpf');
  const metrics = measureRasterOnCPU(fused, CANCELLING_WINDOW_QUALITY_SCENE);
  // Contrast agrees to these digits and 2 * 1 * 0.5 / (1 + 0.5²) is 0.8 in every band.
  for (const quality of metrics.uiqi) expect(quality).toBeCloseTo(0.8, 12);
  expect(metrics.meanUiqi).toBeCloseTo(0.8, 12);
  expect(metrics.q4).toBeCloseTo(0.8, 12);
});

it('recovers the PAN value in the intensity band of fast IHS', () => {
  const result = fuseRasterOnCPU(SMALL_IHS_PAN_SCENE, 'fast-ihs', {
    bandWeights: {red: 1, nir: 0}
  });
  expect(result.bands[0]).toEqual(SMALL_IHS_PAN_SCENE.panchromatic.values);
});

it('distinguishes a representable Brovey output from its unrepresentable float32 ratio', () => {
  const result = fuseRasterOnCPU(BROVEY_RATIO_OVERFLOW_SCENE, 'brovey');
  expect(result.bands).toEqual([
    [2 ** 80, 8],
    [2 ** 80, 8]
  ]);
  expect(Math.fround(2 ** 160)).toBe(Infinity);
});

it('keeps the HPF center detail after opposite PAN values cancel', () => {
  const result = fuseRasterOnCPU(CANCELLING_PAN_BOX_SCENE, 'hpf');
  expect(result.bands[0][1]).toBe(Math.fround(2 / 3));
});

it('distinguishes nonzero GS contrast from the underflowed float32 variance', () => {
  const result = fuseRasterOnCPU(INTENSITY_VARIANCE_UNDERFLOW_SCENE, 'gram-schmidt');
  for (const band of result.bands) {
    expect(band[0] / 2 ** -80).toBeCloseTo(1, 12);
    expect(band[1] / 2 ** -80).toBeCloseTo(0, 12);
  }
  expect(Math.fround((2 ** -80) ** 2)).toBe(0);
});

it('excludes the whole spectrum and its metrics pair when one fused band overflows float32', () => {
  const result = fuseRasterOnCPU(IHS_OUTPUT_OVERFLOW_SCENE, 'fast-ihs', {
    bandWeights: {red: 0, nir: 1}
  });
  expect(result).toEqual({bands: [[NaN], [NaN]], validity: [0], validCount: 0});
  expect(measureRasterOnCPU(result, IHS_OUTPUT_OVERFLOW_SCENE)).toMatchObject({
    validCount: 0,
    spectralAngleValidCount: 0,
    ergas: NaN
  });
});
