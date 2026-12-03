// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUDepthTerrainAnchor,
  GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH,
  GPU_DEPTH_TERRAIN_PIXEL_CLASS,
  getGPUDepthTerrainAnchorParameterValues,
  type GPUDepthTerrainAnchorProps,
  type GPUDepthTerrainAnchorSettings
} from '../../../src/splat-analysis/depth-terrain-anchor/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeDepthTerrainAnchorReference,
  makeAnchorReviewInput,
  makeCloseKnotFixture,
  makeDepthTerrainAnchorFixture
} from './depth-terrain-anchor-reference';

const CLASS = GPU_DEPTH_TERRAIN_PIXEL_CLASS;

function makeGraphFixture({
  width = 4,
  height = 4,
  binCount = 3,
  stride = 2,
  correctionRadius = 2
} = {}) {
  const pixelCount = width * height;
  const splatCount = Math.floor(width / stride) * Math.floor(height / stride);
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let resource = 0;
  function view<Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `anchor-view-${++resource}`, format, length);
  }
  const props: GPUDepthTerrainAnchorProps = {
    device,
    width,
    height,
    binCount,
    correctionRadius,
    stride,
    parameters: view('float32', GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH),
    predictedDepth: view('float32', pixelCount),
    modelValidity: view('uint32', pixelCount),
    terrainRange: view('float32', pixelCount),
    terrainValidity: view('uint32', pixelCount),
    skyMask: view('uint32', pixelCount),
    objectMask: view('uint32', pixelCount),
    normals: view('float32x3', pixelCount),
    colors: view('uint32', pixelCount),
    modelComplete: view('uint32', 1),
    terrainComplete: view('uint32', 1),
    output: {
      curve: view('float32x2', binCount),
      range: view('float32', pixelCount),
      correction: view('float32', pixelCount),
      validity: view('uint32', pixelCount),
      pixelClasses: view('uint32', pixelCount),
      splats: {
        positions: view('float32x3', splatCount),
        scales: view('float32x3', splatCount),
        rotations: view('float32x4', splatCount),
        opacities: view('float32', splatCount),
        colors: view('float32x4', splatCount),
        mask: view('uint32', splatCount),
        semanticIds: view('uint32', splatCount)
      },
      status: {approximation: view('uint32', 1), complete: view('uint32', 1)}
    }
  };
  return {props, graph, view, destroy: () => device.destroy()};
}

it('checks synthetic power-law knots, a foreground outlier, smoothing and a rotated lift', () => {
  const input = makeDepthTerrainAnchorFixture();
  const expected = computeDepthTerrainAnchorReference(input);
  const {width} = input;
  expect(expected.complete).toBe(1);
  const knots = expected.curve.filter(Number.isFinite);
  expect(knots).toHaveLength(6);
  expect(knots[0]).toBeCloseTo(Math.log(2), 4);
  expect(knots[2]).toBeCloseTo(Math.log(4), 4);
  expect(knots[3]).toBeCloseTo(Math.log(16), 6); // Mean and outlier-anchored variants both move this.
  expect(knots[4]).toBeCloseTo(Math.log(16), 4);
  expect(knots[5]).toBeCloseTo(Math.log(128), 6);
  expect(expected.pixelClasses[width + 1]).toBe(CLASS.Object);
  expect(expected.pixelClasses[width + 3]).toBe(CLASS.Object);
  expect(expected.pixelClasses[width + 5]).toBe(CLASS.Object);
  expect(expected.pixelClasses[width + 7]).toBe(CLASS.Far);
  expect(expected.pixelClasses[3 * width + 1]).toBe(CLASS.Terrain);
  expect(expected.pixelClasses[3 * width + 3]).toBe(CLASS.Sky);
  expect(expected.pixelClasses[3 * width + 5]).toBe(CLASS.Unknown);
  expect(expected.pixelClasses[3 * width + 7]).toBe(CLASS.Far);
  expect(expected.range[3 * width + 7]).toBe(input.terrainRange[3 * width + 7]);
  expect(expected.correction[0]).toBeGreaterThan(1.03);
  expect(expected.correction[width + 3]).toBeGreaterThan(1.01); // Crosses an excluded residual.
  expect(expected.correction[4 * width]).toBeLessThan(0.99);
  expect(expected.correction[3 * width + 3]).toBeLessThan(0.99);

  const splat = expected.splats[0];
  expect(splat).not.toBeNull();
  const range = expected.range[width + 1];
  const down = (1.5 - 2.3) / 10;
  const right = (1.5 - 4.4 - 1.2 * down) / 12;
  const depth = range / Math.hypot(right, down, 1);
  expect(range).toBeGreaterThan(2 * 8 ** 1.5);
  expect(splat?.position[0]).toBeCloseTo(100 + depth * right, 7);
  expect(splat?.position[1]).toBeCloseTo(-10 + depth, 7);
  expect(splat?.position[2]).toBeCloseTo(20 - depth * down, 7);
  expect(splat?.axes[2].map(value => value + 0)).toEqual([0, -1, 0]);
  expect(splat?.scales[2]).toBeCloseTo(((0.6 * 2 * depth) / 11) * 0.15, 7);
  expect(splat?.color).toEqual([1 / 255, 21 / 255, 41 / 255, 1]);
  expect(expected.splats.map(Boolean)).toEqual([
    true,
    true,
    true,
    false,
    false,
    false,
    false,
    false
  ]);
  expect(
    computeDepthTerrainAnchorReference({
      ...input,
      settings: {...input.settings, edgeRatio: 1.5}
    }).splats.map(Boolean)
  ).toEqual([false, false, false, false, false, false, false, false]);
});

it('enforces a monotone prefix across contradictory bins and uses the DEM when fit support is missing', () => {
  const fixture = makeDepthTerrainAnchorFixture();
  const input = {
    ...fixture,
    width: 3,
    height: 1,
    stride: 1,
    correctionRadius: 0,
    settings: {
      ...fixture.settings,
      minimumBinSamples: 1,
      intrinsics: [1, 0, 1.5, 0, 1, 0.5, 0, 0, 1] as const
    },
    predictedDepth: Float32Array.of(2 / Math.SQRT2, 4, 16 / Math.SQRT2),
    terrainRange: Float32Array.of(10, 70, 30),
    modelValidity: Uint32Array.of(1, 1, 1),
    skyMask: undefined,
    objectMask: undefined,
    normals: undefined,
    colors: undefined
  };
  const result = computeDepthTerrainAnchorReference(input);
  expect(result.curve[1]).toBeCloseTo(Math.log(10), 7);
  expect(result.curve[5]).toBeCloseTo(Math.log(70), 7);
  expect(result.curve[9]).toBeCloseTo(Math.log(70), 7);
  const thirdLogRay = Math.log(input.predictedDepth[2] * Math.SQRT2);
  expect(result.range[2]).toBeCloseTo(70 * Math.exp(thirdLogRay - result.curve[8]), 8);

  const fallback = computeDepthTerrainAnchorReference({
    ...input,
    settings: {...input.settings, minimumBinSamples: 2}
  });
  expect(fallback.complete).toBe(0);
  expect(fallback.range).toEqual([10, 70, 30]);
  expect(fallback.splats).toEqual([null, null, null]);
  const suppressed = computeDepthTerrainAnchorReference({...input, terrainComplete: false});
  expect(suppressed.complete).toBe(0);
  expect(suppressed.validity).toEqual([0, 0, 0]);
  expect(suppressed.pixelClasses).toEqual([CLASS.Unknown, CLASS.Unknown, CLASS.Unknown]);
});

it('refuses invalid dimensions, port types, aliases, unsupported status and device limits', () => {
  const {props, view, graph, destroy} = makeGraphFixture();
  try {
    const cases: [Partial<GPUDepthTerrainAnchorProps>, RegExp][] = [
      [{width: 0}, /width must be an integer in \[1, 8388608\]/],
      [{height: 8388609}, /height must be an integer in \[1, 8388608\]/],
      [{stride: 5}, /stride must be an integer in \[1, 4\]/],
      [{binCount: 0}, /binCount must be an integer in/],
      [{correctionRadius: -1}, /correctionRadius must be an integer in/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /spatialContext.*planar/
      ],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'kilometers'}},
        /spatialContext.*meters/
      ],
      [
        {
          spatialContext: {
            coordinateSpace: 'planar',
            metric: 'native',
            frame: {id: 'wrong-axis', kind: 'crs', axisOrder: 'neu'}
          }
        },
        /spatialContext.frame.axisOrder must be enu/
      ],
      [{parameters: view('float32', 33)}, /parameters must have 34 rows/],
      [
        {
          predictedDepth: view(
            'uint32',
            16
          ) as unknown as GPUDepthTerrainAnchorProps['predictedDepth']
        },
        /predictedDepth must be packed.*float32/
      ],
      [{terrainRange: view('float32', 15)}, /terrainRange must have 16 rows/],
      [{terrainValidity: view('uint32', 15)}, /terrainValidity must have 16 rows/],
      [{modelValidity: view('uint32', 17)}, /modelValidity must have 16 rows/],
      [{modelComplete: view('uint32', 2)}, /modelComplete must have 1 rows/],
      [{terrainComplete: view('uint32', 2)}, /terrainComplete must have 1 rows/],
      [{skyMask: view('uint32', 2)}, /skyMask must have 16 rows/],
      [{objectMask: view('uint32', 2)}, /objectMask must have 16 rows/],
      [{normals: view('float32x3', 2)}, /normals must have 16 rows/],
      [{colors: view('uint32', 2)}, /colors must have 16 rows/],
      [
        {
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              overflow: view('uint32', 1)
            } as typeof props.output.status
          }
        },
        /output.status.overflow is unsupported/
      ],
      [
        {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
        /output.status.complete must have 1 rows/
      ],
      [{output: {...props.output, curve: view('float32x2', 2)}}, /output.curve must have 3 rows/],
      [
        {output: {...props.output, splats: {...props.output.splats, mask: view('uint32', 3)}}},
        /output.splats.mask must have 4 rows/
      ],
      [
        {output: {...props.output, correction: props.output.range}},
        /output.range.*output.correction.*logical byte ranges must not overlap/
      ],
      [
        {output: {...props.output, range: props.predictedDepth}},
        /outputs must not share buffers with inputs: output.range conflicts with predictedDepth/
      ]
    ];
    for (const [change, message] of cases) {
      expect(() => new GPUDepthTerrainAnchor({...props, ...change})).toThrow(
        new RegExp(`^gpu-depth-terrain-anchor ${message.source}`)
      );
    }
    const limits = props.device.limits;
    Object.assign(limits, {maxStorageBuffersPerShaderStage: 7});
    expect(() => new GPUDepthTerrainAnchor(props)).toThrow(
      /^gpu-depth-terrain-anchor device.limits.maxStorageBuffersPerShaderStage must be at least 8/
    );
    Object.assign(limits, {maxStorageBuffersPerShaderStage: 8, maxStorageBufferBindingSize: 512});
    expect(() => new GPUDepthTerrainAnchor(props)).toThrow(
      /^gpu-depth-terrain-anchor histogram scratch needs 3072 bytes in one binding \(limit 512\)/
    );
    const offsetStorage = view('float32', 36);
    const offsetDepth = graph.createDataView(offsetStorage.buffer, {
      format: 'float32',
      length: 16,
      byteOffset: 80
    });
    Object.assign(limits, {maxStorageBufferBindingSize: 136});
    expect(() => new GPUDepthTerrainAnchor({...props, predictedDepth: offsetDepth})).toThrow(
      /^gpu-depth-terrain-anchor predictedDepth needs 144 bytes in one binding \(limit 136\)/
    );
    Object.assign(limits, {maxStorageBufferBindingSize: 134217728, maxComputeWorkgroupSizeX: 128});
    expect(() => new GPUDepthTerrainAnchor(props)).toThrow(
      /^gpu-depth-terrain-anchor device must support at least 256 compute invocations/
    );
    Object.assign(limits, {maxComputeWorkgroupSizeX: 256});
    const foreign = makeGraphFixture();
    try {
      expect(() => new GPUDepthTerrainAnchor(props).getCommandNodes(foreign.graph)).toThrow(
        /^gpu-depth-terrain-anchor device must match the target graph device/
      );
    } finally {
      foreign.destroy();
    }
    const anotherGraph = new GPUCommandGraph(graph.device);
    expect(() => new GPUDepthTerrainAnchor(props).getCommandNodes(anotherGraph)).toThrow(
      /^gpu-depth-terrain-anchor.*target graph/
    );
  } finally {
    destroy();
  }
});

it('preflights image, Gaussian and histogram workgroup demand against the 3D device limit', () => {
  const {props, graph, destroy} = makeGraphFixture();
  try {
    const limits = props.device.limits;
    Object.assign(limits, {maxComputeWorkgroupsPerDimension: 0});
    expect(() => new GPUDepthTerrainAnchor(props)).toThrow(
      /^gpu-depth-terrain-anchor device.limits.maxComputeWorkgroupsPerDimension must be an integer in/
    );

    Object.assign(limits, {maxComputeWorkgroupsPerDimension: 1});
    expect(() => new GPUDepthTerrainAnchor({...props, correctionRadius: 32})).toThrow(
      /^gpu-depth-terrain-anchor width, height and correctionRadius dispatch workgroups must be at most 1/
    );
    expect(() => new GPUDepthTerrainAnchor({...props, correctionRadius: 0})).toThrow(
      /^gpu-depth-terrain-anchor width, height, binCount and correctionRadius primitive workgroups must be at most 1/
    );

    Object.assign(limits, {maxComputeWorkgroupsPerDimension: 2});
    const contributor = new GPUDepthTerrainAnchor({...props, correctionRadius: 64});
    expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    destroy();
  }
});

it('preflights direct correction work even when a long thin image fits in storage', () => {
  const {props, destroy} = makeGraphFixture({width: 65536, height: 1, stride: 1});
  try {
    expect(() => new GPUDepthTerrainAnchor(props)).not.toThrow();
    expect(() => new GPUDepthTerrainAnchor({...props, correctionRadius: 65535})).toThrow(
      /^gpu-depth-terrain-anchor correctionRadius direct convolution tap visits must be at most 1073741824/
    );
  } finally {
    destroy();
  }
});

it('checks rotation tolerance on the same float32 words that are sent to the GPU', () => {
  const {settings} = makeDepthTerrainAnchorFixture();
  expect(() =>
    getGPUDepthTerrainAnchorParameterValues({
      ...settings,
      cameraToEnu: [1.00000999, 0, 0, 0, 1, 0, 0, 0, 1]
    })
  ).toThrow(/cameraToEnu must be a proper orthonormal rotation within 1e-5 in float32/);
  expect(
    getGPUDepthTerrainAnchorParameterValues({
      ...settings,
      cameraToEnu: [1.0000099, 0, 0, 0, 1, 0, 0, 0, 1]
    })[5]
  ).toBe(Math.fround(1.0000099));
});

it('evaluates a foreground sample between its published quantized model knots', () => {
  const result = computeDepthTerrainAnchorReference(makeCloseKnotFixture());
  expect(result.pixelClasses[8]).toBe(CLASS.Object);
  expect(result.range[8]).toBeGreaterThan(47);
  expect(result.range[8]).toBeLessThan(50);
});

it('names each malformed or missing destination in its refusal', () => {
  const {props, view, destroy} = makeGraphFixture();
  const {output} = props;
  try {
    const cases: [typeof output, string][] = [
      [undefined as unknown as typeof output, 'output must be given'],
      [
        {...output, splats: undefined as unknown as typeof output.splats},
        'output.splats must be given'
      ],
      [
        {...output, status: undefined as unknown as typeof output.status},
        'output.status must be given'
      ],
      [{...output, range: view('float32', 15)}, 'output.range must have 16 rows'],
      [{...output, correction: view('float32', 15)}, 'output.correction must have 16 rows'],
      [{...output, validity: view('uint32', 15)}, 'output.validity must have 16 rows'],
      [{...output, pixelClasses: view('uint32', 15)}, 'output.pixelClasses must have 16 rows'],
      [
        {...output, splats: {...output.splats, positions: view('float32x3', 3)}},
        'output.splats.positions must have 4 rows'
      ],
      [
        {...output, splats: {...output.splats, scales: view('float32x3', 3)}},
        'output.splats.scales must have 4 rows'
      ],
      [
        {...output, splats: {...output.splats, rotations: view('float32x4', 3)}},
        'output.splats.rotations must have 4 rows'
      ],
      [
        {...output, splats: {...output.splats, opacities: view('float32', 3)}},
        'output.splats.opacities must have 4 rows'
      ],
      [
        {...output, splats: {...output.splats, colors: view('float32x4', 3)}},
        'output.splats.colors must have 4 rows'
      ],
      [
        {...output, splats: {...output.splats, semanticIds: view('uint32', 3)}},
        'output.splats.semanticIds must have 4 rows'
      ],
      [
        {...output, status: {...output.status, approximation: view('uint32', 2)}},
        'output.status.approximation must have 1 rows'
      ]
    ];
    for (const [destinations, message] of cases) {
      expect(() => new GPUDepthTerrainAnchor({...props, output: destinations})).toThrow(
        `gpu-depth-terrain-anchor ${message}`
      );
    }
  } finally {
    destroy();
  }
});

it('validates named packed-parameter refusals before writing the parameter target', () => {
  const {settings} = makeDepthTerrainAnchorFixture();
  const cases: [Partial<GPUDepthTerrainAnchorSettings>, string][] = [
    [{intrinsics: [0, 0, 0, 0, 1, 0, 0, 0, 1]}, 'intrinsics.focalX must be a finite number in'],
    [{intrinsics: [1, 0, 0, 0, 0, 0, 0, 0, 1]}, 'intrinsics.focalY must be a finite number in'],
    [{intrinsics: [1, 0, 0, 1, 1, 0, 0, 0, 1]}, 'intrinsics must be finite float32 row-major'],
    [
      {cameraToEnu: [1, 0, 0, 0, 1, 0, 0, 0, Infinity]},
      'cameraToEnu must contain nine finite rotation values'
    ],
    [
      {cameraToEnu: [1, 0, 0, 0, 1, 0, 0, 0, -1]},
      'cameraToEnu must be a proper orthonormal rotation'
    ],
    [{eye: [0, 1e40, 0]}, 'eye must contain three finite float32 ENU coordinates'],
    [{minimumPredictedRange: 0}, 'minimumPredictedRange must be a finite number in'],
    [{maximumPredictedRange: Infinity}, 'maximumPredictedRange must be a finite number in'],
    [{maximumPredictedRange: settings.minimumPredictedRange}, 'maximumPredictedRange must exceed'],
    [{minimumTerrainRange: -1}, 'minimumTerrainRange must be a finite number in'],
    [{maximumTerrainRange: Infinity}, 'maximumTerrainRange must be a finite number in'],
    [{maximumTerrainRange: settings.minimumTerrainRange}, 'maximumTerrainRange must exceed'],
    [{nearRadius: 0}, 'nearRadius must be a finite number in'],
    [{objectMargin: 2}, 'objectMargin must be a finite number in'],
    [{minimumObjectGap: -1}, 'minimumObjectGap must be a finite number in'],
    [{correctionSigma: 0}, 'correctionSigma must be a finite number in'],
    [{minimumBinSamples: 0}, 'minimumBinSamples must be an integer in'],
    [{minimumBinSamples: 4.5}, 'minimumBinSamples must be an integer in'],
    [{minimumBinSamples: 2 ** 32}, 'minimumBinSamples must be an integer in'],
    [{maximumCorrectionLogResidual: -1}, 'maximumCorrectionLogResidual must be a finite number in'],
    [{minimumCorrectionWeight: 2}, 'minimumCorrectionWeight must be a finite number in'],
    [{edgeRatio: 0.5}, 'edgeRatio must be a finite number in'],
    [{sigmaFraction: 0}, 'sigmaFraction must be a finite number in'],
    [{flatFraction: 2}, 'flatFraction must be a finite number in'],
    [{maximumStretch: 0}, 'maximumStretch must be a finite number in'],
    [{opacity: -1}, 'opacity must be a finite number in']
  ];
  const target = new Float32Array(GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH).fill(19);
  for (const [change, message] of cases) {
    expect(() => getGPUDepthTerrainAnchorParameterValues({...settings, ...change}, target)).toThrow(
      `gpu-depth-terrain-anchor ${message}`
    );
  }
  expect(target.every(word => word === 19)).toBe(true);
  expect(() => getGPUDepthTerrainAnchorParameterValues(settings, new Float32Array(33))).toThrow(
    'gpu-depth-terrain-anchor target must contain 34 float32 rows'
  );
  expect(getGPUDepthTerrainAnchorParameterValues(settings, target)).toBe(target);
  const packedThreshold = getGPUDepthTerrainAnchorParameterValues({
    ...settings,
    minimumBinSamples: 0x0100ffff
  });
  expect(Array.from(packedThreshold.slice(-2))).toEqual([0xffff, 0x0100]);
  expect(Array.from(target.slice(0, 5))).toEqual([
    12,
    Math.fround(1.2),
    Math.fround(4.4),
    10,
    Math.fround(2.3)
  ]);
});

it('snapshots construction fields, bounds graph expansion and parses the emitted WGSL', () => {
  const {props, graph, view, destroy} = makeGraphFixture({correctionRadius: 1});
  try {
    const contributor = new GPUDepthTerrainAnchor(props);
    const noBlur = new GPUDepthTerrainAnchor({
      ...props,
      id: 'anchor-no-blur',
      correctionRadius: 0,
      terrainComplete: undefined,
      terrainValidity: undefined,
      modelComplete: undefined,
      skyMask: undefined,
      objectMask: undefined,
      normals: undefined,
      colors: undefined
    });
    const noBlurNodes = noBlur.getCommandNodes(graph);
    expect(noBlurNodes.length).toBeLessThanOrEqual(noBlur.estimatedCommandNodeCount);
    expect(getParsedKernelSources(noBlurNodes).has('anchor-no-blur-gaussian-taps')).toBe(false);
    const originalRange = props.output.range;
    props.width = 12;
    props.binCount = 64;
    props.correctionRadius = 0;
    props.output.range = view('float32', 1);
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(sources.constantsById.get('gpu-depth-terrain-anchor-bin-medians')?.['BIN_COUNT']).toBe(
      3
    );
    expect(sources.get('gpu-depth-terrain-anchor-bin-medians')).toContain('SUBBINS = 256u');
    expect(sources.get('gpu-depth-terrain-anchor-seed-correction')).toContain('scanInputOffset');
    expect(sources.get('gpu-depth-terrain-anchor-lift-geometry')).toContain('quaternionFromBasis');
    const coverageKernels = sources.configurations.filter(kernel =>
      kernel.id.includes('-full-support-')
    );
    expect(coverageKernels).toHaveLength(4);
    expect(sources.get('gpu-depth-terrain-anchor-mask-terrain')).toBeDefined();
    expect(
      nodes.some(node =>
        node.resources?.some(resource => 'buffer' in resource && resource.buffer === originalRange)
      )
    ).toBe(true);
    expect(contributor.getCommandNodes(graph)).toBe(nodes);
    expect(() => graph.add(contributor)).not.toThrow();
    for (const kernel of sources.configurations) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    destroy();
  }
});

it('accepts feasible larger bin, stride and radius shapes and refuses actual storage limits', () => {
  const fixture = makeGraphFixture({
    width: 32,
    height: 32,
    binCount: 65,
    stride: 17,
    correctionRadius: 65
  });
  try {
    const {props, graph} = fixture;
    const contributor = new GPUDepthTerrainAnchor(props);
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(
      sources.constantsById.get('gpu-depth-terrain-anchor-quantile-edges')?.['BIN_COUNT']
    ).toBe(65);
    expect(sources.get('gpu-depth-terrain-anchor-merge-color-axis-1')).toBeDefined();
    for (const kernel of sources.configurations) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
    Object.assign(props.device.limits, {maxStorageBufferBindingSize: 65536});
    expect(() => new GPUDepthTerrainAnchor(props)).toThrow(
      /^gpu-depth-terrain-anchor histogram scratch needs 66560 bytes in one binding \(limit 65536\)/
    );
  } finally {
    fixture.destroy();
  }
  const thin = makeGraphFixture({width: 9000, height: 1, stride: 1});
  try {
    expect(() => new GPUDepthTerrainAnchor(thin.props)).not.toThrow();
  } finally {
    thin.destroy();
  }
  const small = makeGraphFixture({correctionRadius: 1024});
  try {
    Object.assign(small.props.device.limits, {maxStorageBufferBindingSize: 4096});
    expect(() => new GPUDepthTerrainAnchor(small.props)).toThrow(
      /^gpu-depth-terrain-anchor Gaussian coefficients needs 8196 bytes in one binding \(limit 4096\)/
    );
  } finally {
    small.destroy();
  }
});

it('preserves the near metric foreground, both correction patches and a zero-range DEM hit', () => {
  const foreground = makeAnchorReviewInput(
    6,
    1,
    [100, 2, 30, 100, 100, 100],
    [800, 10, 10, 800, 800, 800]
  );
  const near = computeDepthTerrainAnchorReference(foreground);
  expect(near.range[1]).toBeCloseTo(2, 6);
  expect(near.pixelClasses[1]).toBe(CLASS.Object);
  expect(near.splats[1]).not.toBeNull();
  expect(near.range[2]).toBeCloseTo(30 * 8 ** (Math.log(2) / Math.log(100 / 15)), 3);

  const patches = makeAnchorReviewInput(
    16,
    8,
    new Array(128).fill(60),
    Array.from({length: 128}, (_, pixel) => (pixel % 16 < 8 ? 70 : 130)),
    {correctionRadius: 2}
  );
  const corrected = computeDepthTerrainAnchorReference(patches);
  // Model z is stored in float32, so its unquantized ray differs slightly at each pixel.
  expect(corrected.range[51]).toBeCloseTo(70, 4);
  expect(corrected.range[60]).toBeCloseTo(130, 4);

  const zero = computeDepthTerrainAnchorReference(makeAnchorReviewInput(1, 1, [NaN], [0]));
  expect(zero.pixelClasses).toEqual([CLASS.Far]);
  expect(zero.range).toEqual([0]);
  expect(zero.validity).toEqual([1]);
  expect(zero.splats).toEqual([null]);
});
