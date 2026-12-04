// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPURasterSimilarityRegistration,
  type GPURasterSimilarityRegistrationProps
} from '../../../src/raster-analysis/similarity-registration/gpu-raster-similarity-registration';
import {getGPURasterSimilarityRegistrationParameterValues} from '../../../src/raster-analysis/similarity-registration/similarity-registration-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  recordShaderModules,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  angleDistance,
  applyAffine,
  grid,
  landmarks,
  makeRegressionPair,
  regressions,
  makePair,
  scenarios,
  tiles,
  transformPoint
} from './similarity-test-data';

function makeProps(
  {view}: KernelAuditContext,
  width = 32,
  height = 32
): GPURasterSimilarityRegistrationProps {
  return {
    id: 'similarity-test',
    grid: {...grid, width, height},
    reference: {
      id: 'reference',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', width * height)}
    },
    moving: {
      id: 'moving',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', width * height)},
      validity: view('uint32', width * height),
      noDataValue: -999,
      scale: 0.5,
      offset: -2
    },
    tiles: [{id: 'tile', column: 1, row: 2, width: 16, height: 16}],
    output: {
      affine: view('float32', 6),
      transform: view('float32x4', 1),
      confidence: view('float32', 1),
      validity: view('uint32', 1),
      tiles: {
        displacement: view('float32x2', 1),
        confidence: view('float32', 1),
        residualError: view('float32', 1),
        overlap: view('uint32', 1),
        validity: view('uint32', 1)
      },
      status: {approximation: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  };
}

type Props = GPURasterSimilarityRegistrationProps;
type MutateProps = (props: Props, context: KernelAuditContext) => unknown;

const refusals: [RegExp, MutateProps][] = [
  [/grid.width.*power of two.*32.*512/, props => ({...props, grid: {...props.grid, width: 48}})],
  [
    /grid.height.*power of two.*32.*512/,
    props => ({...props, grid: {...props.grid, height: 1024}})
  ],
  [
    /grid.affine.*six finite values/,
    props => ({...props, grid: {...props.grid, affine: undefined}})
  ],
  [
    /grid.affine.*nonsingular/,
    props => ({...props, grid: {...props.grid, affine: [1, 1, 0, 1, 1, 0]}})
  ],
  [
    /grid.pixelInterpretation.*area.*point/,
    props => ({...props, grid: {...props.grid, pixelInterpretation: 'unknown'}})
  ],
  [/tiles must be an array/, props => ({...props, tiles: null})],
  [/tiles.length.*1.*16/, props => ({...props, tiles: []})],
  [/tiles.length.*1.*16/, props => ({...props, tiles: Array(17).fill(props.tiles[0])})],
  [/tiles\[0\].*named tile/, props => ({...props, tiles: [null]})],
  [/tiles\[1\].id.*unique/, props => ({...props, tiles: [props.tiles[0], props.tiles[0]]})],
  [
    /tiles\[0\].width.*power of two.*16.*32/,
    props => ({...props, tiles: [{...props.tiles[0], width: 12}]})
  ],
  [
    /tiles\[0\].height.*power of two.*16.*32/,
    props => ({...props, tiles: [{...props.tiles[0], height: 64}]})
  ],
  [/tiles\[0\].column.*0.*16/, props => ({...props, tiles: [{...props.tiles[0], column: -1}]})],
  [/tiles\[0\].row.*0.*16/, props => ({...props, tiles: [{...props.tiles[0], row: 17}]})],
  [/reference must be a packed float32 raster buffer band/, props => ({...props, reference: null})],
  [
    /reference.id must be a nonempty band identifier/,
    props => ({...props, reference: {...props.reference, id: ''}})
  ],
  [
    /reference.format.*float32/,
    props => ({...props, reference: {...props.reference, format: 'uint32'}})
  ],
  [
    /moving.storage.kind.*buffer/,
    props => ({...props, moving: {...props.moving, storage: {kind: 'texture'}}})
  ],
  [
    /reference.storage.values must have 1024 rows/,
    (props, {view}) => ({
      ...props,
      reference: {...props.reference, storage: {kind: 'buffer', values: view('float32', 1023)}}
    })
  ],
  [
    /moving.validity.*packed.*uint32/,
    (props, {view}) => ({
      ...props,
      moving: {...props.moving, validity: view('float32', 1024)}
    })
  ],
  [
    /moving.scale must be a finite number/,
    props => ({...props, moving: {...props.moving, scale: Infinity}})
  ],
  [
    /moving.offset must be a finite number/,
    props => ({...props, moving: {...props.moving, offset: Infinity}})
  ],
  [
    /moving.noDataValue must be a finite number/,
    props => ({...props, moving: {...props.moving, noDataValue: Infinity}})
  ],
  [/parameters must have 3 rows/, (props, {view}) => ({...props, parameters: view('float32', 2)})],
  [/output must contain/, props => ({...props, output: undefined})],
  [/output.tiles must contain/, props => ({...props, output: {...props.output, tiles: undefined}})],
  [
    /output.status must contain/,
    props => ({...props, output: {...props.output, status: undefined}})
  ],
  [
    /output.transform.*packed.*float32x4/,
    (props, {view}) => ({
      ...props,
      output: {...props.output, transform: view('float32x2', 1)}
    })
  ],
  [
    /output.affine must have 6 rows/,
    (props, {view}) => ({
      ...props,
      output: {...props.output, affine: view('float32', 5)}
    })
  ],
  [
    /output.tiles.overlap must have 1 rows/,
    (props, {view}) => ({
      ...props,
      output: {...props.output, tiles: {...props.output.tiles, overlap: view('uint32', 2)}}
    })
  ],
  [
    /output.status.approximation must have 1 rows/,
    (props, {view}) => ({
      ...props,
      output: {...props.output, status: {...props.output.status, approximation: view('uint32', 2)}}
    })
  ],
  [
    /output.status.complete.*unsupported|output.status.*complete/,
    (props, {view}) => ({
      ...props,
      output: {...props.output, status: {...props.output.status, complete: view('uint32', 1)}}
    })
  ],
  [
    /outputs must not share buffers with inputs.*output.confidence/,
    (props, {graph}) => ({
      ...props,
      output: {
        ...props.output,
        confidence: graph.createDataView(props.reference.storage.values.buffer, {
          format: 'float32',
          length: 1
        })
      }
    })
  ],
  [
    /output.*overlap|overlap.*output/,
    props => ({
      ...props,
      output: {...props.output, tiles: {...props.output.tiles, confidence: props.output.confidence}}
    })
  ]
];

it.each(refusals)('refuses malformed construction with %s', (pattern, mutate) => {
  const context = createKernelAuditContext('similarity-construction');
  try {
    const invalid = mutate(makeProps(context), context);
    const before = getAuditResourceCounts(context);
    expect(() => new GPURasterSimilarityRegistration(invalid as Props)).toThrow(
      new RegExp(`^similarity-test .*(?:${pattern.source})`)
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('rejects distinct writable imports and accepts disjoint slices of one handle', () => {
  const context = createKernelAuditContext('similarity-writable-imports');
  const {device, graph} = context;
  const physical = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const first = graph.importBuffer(
      {id: 'first', byteLength: 512, usage: Buffer.STORAGE},
      physical
    );
    const duplicate = graph.importBuffer(
      {id: 'duplicate', byteLength: 512, usage: Buffer.STORAGE},
      physical
    );
    const props = makeProps(context);
    props.output.transform = graph.createDataView(first, {format: 'float32x4', length: 1});
    props.output.affine = graph.createDataView(duplicate, {
      format: 'float32',
      length: 6,
      byteOffset: 256
    });
    const before = getAuditResourceCounts(context);
    expect(() => new GPURasterSimilarityRegistration(props)).toThrow(
      /^similarity-test .*physical buffer.*one imported handle/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);

    props.output.affine = graph.createDataView(first, {
      format: 'float32',
      length: 6,
      byteOffset: 256
    });
    expect(() => new GPURasterSimilarityRegistration(props).getCommandNodes(graph)).not.toThrow();
  } finally {
    physical.destroy();
    device.destroy();
  }
});

it('validates the runtime parameter values before packing', () => {
  expect(
    Array.from(getGPURasterSimilarityRegistrationParameterValues({minimumGlobalConfidence: 0.25}))
  ).toEqual([0.25, Math.fround(0.2), 0.5]);
  expect(() =>
    getGPURasterSimilarityRegistrationParameterValues({minimumGlobalConfidence: 2})
  ).toThrow(/^GPURasterSimilarityRegistration minimumGlobalConfidence/);
  expect(() =>
    getGPURasterSimilarityRegistrationParameterValues({minimumTileConfidence: NaN})
  ).toThrow(/^GPURasterSimilarityRegistration minimumTileConfidence/);
  expect(() =>
    getGPURasterSimilarityRegistrationParameterValues({minimumOverlapFraction: 0})
  ).toThrow(/^GPURasterSimilarityRegistration minimumOverlapFraction/);
});

it('snapshots construction and declares bounded WGSL for both orientations and the tile fit', () => {
  const context = createKernelAuditContext('similarity-shaders');
  try {
    const props = makeProps(context, 32, 64);
    const detachedTiles = [...props.tiles];
    props.tiles = detachedTiles;
    const contributor = new GPURasterSimilarityRegistration(props);
    props.grid.width = 512;
    props.moving.noDataValue = -888;
    detachedTiles[0].column = 13;
    props.output.tiles.residualError = context.view('float32', 2);

    const nodes = [...contributor.getCommandNodes(context.graph)];
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const ids = nodes.map(({id}) => id);
    for (const suffix of [
      'decode-polar',
      'candidate-0-warp',
      'candidate-1-warp',
      'select-orientation',
      'downsample',
      'coarse-select-orientation',
      'refine-warp',
      'select-resolution',
      'publish-global',
      'tile-0-publish-tile-fit',
      'tile-0-publish-residual-error'
    ]) {
      expect(ids).toContain(`similarity-test-${suffix}`);
    }
    // Exercise the resource scheduler separately from the shader recording device below.
    for (const node of nodes) context.graph.add({...node, compile: () => ({encode() {}})});
    const compiled = context.graph.compile();
    try {
      const order = compiled.stats.nodeOrder;
      expect(order.indexOf('similarity-test-downsample')).toBeLessThan(
        order.indexOf('similarity-test-coarse-select-orientation')
      );
      expect(order.indexOf('similarity-test-coarse-select-orientation')).toBeLessThan(
        order.indexOf('similarity-test-refine-warp')
      );
      expect(order.indexOf('similarity-test-refine-resolve-select-shift')).toBeLessThan(
        order.indexOf('similarity-test-select-resolution')
      );
      expect(order.indexOf('similarity-test-select-resolution')).toBeLessThan(
        order.indexOf('similarity-test-align-global')
      );
      expect(order.indexOf('similarity-test-publish-global')).toBeLessThan(
        order.indexOf('similarity-test-tile-0-crop')
      );
      expect(order.indexOf('similarity-test-tile-0-publish-tile-fit')).toBeLessThan(
        order.indexOf('similarity-test-tile-0-publish-residual-error')
      );
    } finally {
      compiled.destroy();
    }
    const sources = new Map<string, string>();
    let usesPublishedCalibration = false;
    recordShaderModules(nodes, module => {
      if (module.nodeId.includes('-phase-')) return;
      if (!module.nodeId.startsWith('similarity-test-')) return;
      if (module.nodeId.includes('-elevation')) {
        usesPublishedCalibration ||=
          module.nodeId.includes('-moving-') && module.source.includes('rawSample != -999.0');
        return;
      }
      // Published reduction and FFT modules have their own upstream audit coverage.
      if (/-reduce-|-sum-|-fft-/.test(module.nodeId)) return;
      expect(() => new WgslReflect(module.source), module.nodeId).not.toThrow();
      expect(
        auditWGSLModule(module.source, module.constants, module.declaredBindings),
        module.nodeId
      ).toEqual([]);
      sources.set(module.nodeId, module.source);
    });
    expect(usesPublishedCalibration).toBe(true);
    expect(sources.get('similarity-test-publish-global')).toContain(
      'orientExact(outputColumn, outputRow'
    );
    expect(sources.get('similarity-test-candidate-0-warp')).toContain('abs(rotation) == halfPi');
    expect(sources.get('similarity-test-tile-0-resolve-1-measure')).toContain(
      'vec2<f32>(wrapped.x, shift.y)'
    );
    expect(sources.get('similarity-test-candidate-0-resolve-1-measure')).toContain(
      'vec2<f32>(wrapped.x, shift.y)'
    );
    for (const stage of ['candidate-0', 'candidate-1', 'tile-0']) {
      const selection = sources.get(`similarity-test-${stage}-resolve-select-shift`);
      expect(selection?.match(/positiveScore\([0-3]u\)/g)).toEqual([
        'positiveScore(0u)',
        'positiveScore(1u)',
        'positiveScore(2u)',
        'positiveScore(3u)'
      ]);
      expect(selection).not.toMatch(/\b(?:for|while|loop)\s*[(\{]/);
    }
    expect(sources.get('similarity-test-candidate-0-resolve-0-centered-groups')).toContain(
      'moments = CenteredMoments(1.0, observed'
    );
    expect(sources.get('similarity-test-refine-warp')).toContain(
      '2.0 * vec2<f32>(polar[polarOffset + 2u], polar[polarOffset + 3u])'
    );
    expect(sources.get('similarity-test-tile-0-measure-residual')).toContain(
      'maximumAmplitude[maximumAmplitudeOffset]'
    );
    expect(sources.get('similarity-test-align-global')).toContain('const GRID_WIDTH = 32u');
    expect(sources.get('similarity-test-tile-0-crop')).toContain('let column = 1u + index');
    expect(sources.get('similarity-test-tile-0-publish-residual-error')).toContain(
      'differenceSum[differenceSumOffset] / total'
    );
  } finally {
    context.device.destroy();
  }
});

it('checks the log-polar storage limit before adding resources to the graph', () => {
  const context = createKernelAuditContext('similarity-device-limit');
  try {
    const contributor = new GPURasterSimilarityRegistration(makeProps(context));
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBufferBindingSize: 16384}
    });
    const before = getAuditResourceCounts(context);
    expect(() => context.graph.add(contributor)).toThrow(
      /^similarity-test grid and log-polar complex scratch/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('bounds declaration work for the largest allowed grid and tile list', () => {
  const context = createKernelAuditContext('similarity-largest');
  try {
    const props = makeProps(context, 512, 512);
    props.tiles = Array.from({length: 16}, (_, index) => ({
      id: `tile-${index}`,
      column: 0,
      row: 0,
      width: 512,
      height: 512
    }));
    props.output.tiles = {
      displacement: context.view('float32x2', 16),
      confidence: context.view('float32', 16),
      residualError: context.view('float32', 16),
      overlap: context.view('uint32', 16),
      validity: context.view('uint32', 16)
    };
    const contributor = new GPURasterSimilarityRegistration(props);
    expect(contributor.getCommandNodes(context.graph).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    context.device.destroy();
  }
});

it.each(scenarios)('checks the compact CPU oracle against exact truth for $name', scenario => {
  const [scale, radians, x, y] = scenario.oracle.transform;
  const [expectedScale, expectedRadians, expectedX, expectedY] = scenario.truth.transform;
  expect(Math.abs(scale - expectedScale)).toBeLessThan(0.005);
  expect(angleDistance(radians, expectedRadians)).toBeLessThan(Math.PI / 180);
  expect(Math.abs(x - expectedX)).toBeLessThan(0.25);
  expect(Math.abs(y - expectedY)).toBeLessThan(0.25);
  expect(scenario.oracle.confidence).toBeGreaterThan(0.45);
  for (const [index, point] of landmarks.entries()) {
    const world = applyAffine(grid.affine, transformPoint(scenario.truth.transform, point));
    expect(world[0]).toBeCloseTo(scenario.truth.worldPoints[index][0], 8);
    expect(world[1]).toBeCloseTo(scenario.truth.worldPoints[index][1], 8);
  }
});

it('encodes shifted, changed and masked tiles separably in the CPU oracle', () => {
  const scenario = scenarios.find(case_ => case_.local)!;
  const [stable, shifted, changed, missing] = scenario.oracle.tiles;
  expect(stable?.displacement).toEqual([0, 0]);
  expect(stable?.overlap).toBe(16 * 16);
  expect(stable?.residualError).toBe(0);
  expect(shifted?.displacement).toEqual([-2, 1]);
  expect(shifted?.overlap).toBe(14 * 15);
  expect(shifted?.residualError).toBe(0);
  expect(changed?.displacement).toEqual([0, 0]);
  expect(changed?.residualError).toBeGreaterThan(0.9);
  expect(missing).toBeNull();

  const images = makePair(scenario);
  const cell = (tiles[1].row + 3) * grid.width + tiles[1].column + 3;
  expect(images.moving[cell - grid.width + 2]).toBe(images.reference[cell]);
  expect(images.movingValidity[tiles[3].row * grid.width + tiles[3].column]).toBe(0);
});

it.each([
  [128, 128],
  [512, 32]
])('keeps fixed %i × %i GPU workloads below 64 MiB of logical buffers', (width, height) => {
  const context = createKernelAuditContext('similarity-fixture-memory');
  try {
    const props = makeProps(context, width, height);
    props.moving.validity = context.view('uint32', width * height);
    props.parameters = context.view('float32', 3);
    props.tiles =
      width === 128
        ? tiles
        : regressions.find(regression => regression.kind === 'rectangle')!.tiles;
    const count = props.tiles.length;
    props.output.tiles = {
      displacement: context.view('float32x2', count),
      confidence: context.view('float32', count),
      residualError: context.view('float32', count),
      overlap: context.view('uint32', count),
      validity: context.view('uint32', count)
    };
    const contributor = new GPURasterSimilarityRegistration(props);
    for (const node of contributor.getCommandNodes(context.graph)) {
      context.graph.add({...node, compile: () => ({encode() {}})});
    }
    const compiled = context.graph.compile();
    try {
      expect(compiled.stats.logicalBufferBytes).toBeLessThan(64 * 1024 * 1024);
    } finally {
      compiled.destroy();
    }
  } finally {
    context.device.destroy();
  }
});

it('checks both real-space half-width corrections and rejects a blank comparison', () => {
  const local = regressions.find(regression => regression.kind === 'wrap-tile')!;
  expect(local.oracle.transform).toEqual([1, 0, 0, 0]);
  expect(local.oracle.tiles[0]).toMatchObject({
    displacement: [-8, 0],
    overlap: 128,
    residualError: 0
  });
  const inputs = makeRegressionPair(local);
  const tile = local.tiles[0];
  // The discarded +8 representative compares the blank right reference/left moving halves.
  for (let row = tile.row; row < tile.row + tile.height; row++) {
    const start = row * local.width + tile.column;
    expect(inputs.reference.slice(start + 8, start + 16)).toEqual(new Float32Array(8));
    expect(inputs.moving.slice(start, start + 8)).toEqual(new Float32Array(8));
  }
  expect(
    regressions.find(regression => regression.kind === 'wrap-global')?.oracle.transform
  ).toEqual([1, 0, -64, 0]);
});

it('checks tile-local dynamic range and calibrated nodata with hand-counted support', () => {
  const dynamic = regressions.find(regression => regression.kind === 'dynamic-range')!;
  const inputs = makeRegressionPair(dynamic);
  expect(inputs.reference.reduce((maximum, value) => Math.max(maximum, value), 0)).toBe(2 ** 30);
  expect([1, 2, 3, 4].map(value => Math.fround(value / 2 ** 30 - 0.5))).toEqual(
    Array(4).fill(-0.5)
  );
  expect(dynamic.oracle.tiles[0]).toMatchObject({
    displacement: [-2, 0],
    overlap: 14 * 16,
    residualError: 0
  });
  expect(
    regressions.find(regression => regression.kind === 'calibration')?.oracle.tiles[0]
  ).toMatchObject({displacement: [0, 0], overlap: 16 * 16 - 1, residualError: 0});
});

it('checks both exterior endpoint bins, the singular rounded affine and the cardinal fit', () => {
  for (const [kind, expectedScale, radialShift] of [
    ['scale-minimum', 0.5, 25.75],
    ['scale-maximum', 2, -25.75]
  ] as const) {
    const regression = regressions.find(candidate => candidate.kind === kind)!;
    expect(regression).toHaveProperty('polarRadialShift', radialShift);
    expect(regression.oracle.transform?.[0]).toBe(expectedScale);
    expect(regression.oracle.tiles[0]).toMatchObject({displacement: [0, 0], overlap: 1024});
    expect(regression.oracle.tiles[0]?.residualError).toBeGreaterThan(0.03);
    expect(regression.oracle.tiles[0]?.residualError).toBeLessThan(0.1);
  }
  const singular = regressions.find(regression => regression.kind === 'singular-affine')!;
  expect(singular).toHaveProperty('roundedAffineDeterminant', 0);
  expect(singular.oracle.transform).not.toBeNull();
  const quarterTurn = regressions.find(regression => regression.kind === 'quarter-turn')!;
  expect(quarterTurn.oracle.transform).toEqual([1, -Math.PI / 2, 0, 0]);
  expect(quarterTurn.oracle.tiles[0]).toMatchObject({overlap: 32 * 32, residualError: 0});
  expect(regressions.find(regression => regression.kind === 'rectangle')?.oracle.transform).toEqual(
    [1, 0, 0, 0]
  );
});

it('checks the nonidentity local oracle and explicit flat and tied outcomes', () => {
  const interior = regressions.find(regression => regression.kind === 'nonidentity-tile')!;
  const [accepted, unresolved] = interior.oracle.tiles;
  expect(accepted?.displacement[0]).toBeCloseTo(2, 0);
  expect(accepted?.displacement[1]).toBeCloseTo(-2, 0);
  expect(accepted?.overlap).toBe(29 * 29);
  expect(accepted?.residualError).toBeLessThan(0.07);
  expect(unresolved).toBeNull();
  for (const kind of ['flat', 'tied']) {
    expect(regressions.find(regression => regression.kind === kind)?.oracle).toEqual({
      transform: null,
      confidence: null,
      tiles: [null]
    });
  }
});

it('recovers identity when valid checkerboard samples have no adjacent pairs', () => {
  const regression = regressions.find(candidate => candidate.kind === 'checkerboard-mask')!;
  const {referenceValidity, movingValidity} = makeRegressionPair(regression);
  expect(referenceValidity).toEqual(movingValidity);
  expect(movingValidity.reduce((count, valid) => count + valid, 0)).toBe((128 * 128) / 2);
  expect(movingValidity.slice(0, 4)).toEqual(Uint32Array.of(1, 0, 1, 0));
  expect(movingValidity.slice(128, 132)).toEqual(Uint32Array.of(0, 1, 0, 1));
  expect(regression.oracle.transform).toEqual([1, 0, 0, 0]);
  expect(regression.oracle.tiles[0]).toMatchObject({displacement: [0, 0], overlap: 512});
});

it('counts full overlap after composing enlargement and translation', () => {
  const regression = regressions.find(candidate => candidate.kind === 'scale-translation')!;
  const [scale, rotation, column, row] = regression.oracle.transform!;
  expect(regression.minimumOverlap).toBe(1);
  expect(scale).toBe(2);
  expect(rotation).toBe(0);
  expect(column).toBeCloseTo(4, 0);
  expect(row).toBeCloseTo(0, 0);
  const center = (regression.width - 1) / 2;
  const movingColumnAtLeftEdge = center + (-column - center) / scale;
  expect(-column).toBeLessThan(0);
  expect(movingColumnAtLeftEdge).toBeGreaterThan(0);
  expect(regression.oracle.confidence).toBeGreaterThan(0.3);
});

it('recovers the noisy similarity with a coarse seed and a full-resolution subpixel shift', () => {
  const regression = regressions.find(candidate => candidate.kind === 'coarse-noise')!;
  expect(regression.directOracle?.transform).toBeNull();
  const [scale, rotation, column, row] = regression.oracle.transform!;
  expect(scale).toBeCloseTo(0.805, 3);
  expect((rotation * 180) / Math.PI).toBeCloseTo(-17.3, 1);
  expect([column, row]).toEqual([1.875, -2.125]);
  expect(regression.oracle.confidence).toBeGreaterThan(0.12);
});

it('retains paired residual energy when a disjoint region is 170 binary exponents brighter', () => {
  const regression = regressions.find(candidate => candidate.kind === 'residual-range')!;
  const {reference} = makeRegressionPair(regression);
  const maximum = reference.reduce((largest, value) => Math.max(largest, value), 0);
  const tile = regression.tiles[0];
  const landmark = reference[(tile.row + 3) * regression.width + tile.column + 2];
  expect(maximum).toBe(2 ** 100);
  expect(landmark).toBe(2 ** -70);
  expect(Math.fround(landmark / maximum)).toBe(0);
  expect(regression.oracle.tiles[0]).toMatchObject({displacement: [-2, 0], overlap: 224});
  expect(regression.oracle.tiles[0]?.residualError).toBeCloseTo(1 / 9, 12);
});

it.each([
  0,
  1.5,
  4,
  Infinity,
  null
])('rejects maximumPyramidLevels %s outside the short side budget', maximumPyramidLevels => {
  const context = createKernelAuditContext('similarity-pyramid-depth');
  try {
    const props = makeProps(context, 128, 256);
    const before = getAuditResourceCounts(context);
    expect(
      () => new GPURasterSimilarityRegistration({...props, maximumPyramidLevels} as Props)
    ).toThrow(/^similarity-test maximumPyramidLevels must be an integer in \[1, 3\]/);
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('keeps the selected Gaussian depth and gates the normal refinement through all three levels', () => {
  const context = createKernelAuditContext('similarity-pyramid-shaders');
  try {
    const props = {...makeProps(context, 128, 128), maximumPyramidLevels: 3};
    props.output.status.converged = context.view('uint32', 1);
    props.output.status.iterationLimitReached = context.view('uint32', 1);
    const contributor = new GPURasterSimilarityRegistration(props);
    props.maximumPyramidLevels = 1;
    const nodes = [...contributor.getCommandNodes(context.graph)];
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.endsWith('-decimate')).map(node => node.id)).toEqual([
      'similarity-test-pyramid-1-decimate',
      'similarity-test-pyramid-2-decimate'
    ]);
    expect(nodes.some(node => node.id === 'similarity-test-downsample')).toBe(false);
    const warps = nodes.filter(node => /-pyramid-fit-\d+-round-\d+-warp$/.test(node.id));
    expect(warps).toHaveLength(18);
    for (const node of warps)
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});

    const sources = new Map<
      string,
      {source: string; constants: Readonly<Record<string, number>>}
    >();
    recordShaderModules(nodes, module => {
      if (!/-pyramid-fit-/.test(module.nodeId)) return;
      expect(() => new WgslReflect(module.source), module.nodeId).not.toThrow();
      expect(
        auditWGSLModule(module.source, module.constants, module.declaredBindings),
        module.nodeId
      ).toEqual([]);
      sources.set(module.nodeId, module);
    });
    expect(
      sources.get('similarity-test-pyramid-fit-2-initialize')?.constants['SEED_MULTIPLIER']
    ).toBe(4);
    expect(
      sources.get('similarity-test-pyramid-fit-1-initialize')?.constants['SEED_MULTIPLIER']
    ).toBe(2);
    expect(sources.get('similarity-test-pyramid-fit-1-initialize')?.source).toContain(
      'columnShift = priorFit[priorFitOffset + 2u]'
    );
    expect(
      sources.get('similarity-test-pyramid-fit-1-round-0-warp')?.constants['PIXEL_SPACING']
    ).toBe(2);
    expect(sources.get('similarity-test-pyramid-fit-0-round-0-update')?.source).toContain(
      'oldScale * exp(damping * update[3])'
    );
  } finally {
    context.device.destroy();
  }
});

it('requires correctly shaped caller-owned refinement status for the Gaussian route', () => {
  const context = createKernelAuditContext('similarity-pyramid-status');
  try {
    const props = {...makeProps(context, 64, 64), maximumPyramidLevels: 2};
    expect(() => new GPURasterSimilarityRegistration(props)).toThrow(
      /^similarity-test output.status.converged must be a one-row uint32/
    );
    props.output.status.converged = context.view('uint32', 1);
    expect(() => new GPURasterSimilarityRegistration(props)).toThrow(
      /^similarity-test output.status.iterationLimitReached must be a one-row uint32/
    );
    props.output.status.iterationLimitReached = context.view('uint32', 2);
    expect(() => new GPURasterSimilarityRegistration(props)).toThrow(
      /^similarity-test output.status.iterationLimitReached must have 1 rows/
    );
    props.output.status.iterationLimitReached = context.view('uint32', 1);
    expect(() => new GPURasterSimilarityRegistration(props)).not.toThrow();
  } finally {
    context.device.destroy();
  }
});
