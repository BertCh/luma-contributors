// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPURasterDenseDisplacement,
  getGPURasterDenseDisplacementParameterValues,
  type GPURasterDenseDisplacementProps
} from '../../../src/raster-analysis/dense-displacement/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  getDeclaredNodes,
  recordShaderModules
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  makeAnisotropicScene,
  makeEncodedQuadraticScene,
  makeFlatRegionScene,
  makeFractionalNoDataScene,
  makeNearParallelScene,
  makeQuadraticScene,
  makeReplayScene,
  makeRotationScene,
  makeSubpixelScene,
  makeTranslationScene
} from './dense-displacement-fixtures';
import {SCIKIT_IMAGE_ROTATION} from './dense-displacement-scikit-image-fixture';
import {computeDenseDisplacementReference} from './dense-displacement-reference';

function makeConstructionFixture(width = 3, height = 3) {
  const context = createKernelAuditContext('dense-displacement');
  const {view} = context;
  const cellCount = width * height;
  const props: GPURasterDenseDisplacementProps = {
    id: 'flow',
    grid: {width, height, affine: [2, 0, 100, 0, -3, 200], pixelInterpretation: 'area'},
    reference: {
      id: 'reference-band',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)}
    },
    moving: {
      id: 'moving-band',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)}
    },
    output: {
      pixelDisplacement: view('float32x2', cellCount),
      worldDisplacement: view('float32x2', cellCount),
      confidence: view('float32', cellCount),
      validity: view('uint32', cellCount),
      status: {
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        converged: view('uint32', 1)
      }
    }
  };
  return {context, props};
}

it('refuses invalid grid shape, affine and warp/window options before allocating', () => {
  const {context, props} = makeConstructionFixture();
  try {
    const cases: [Partial<GPURasterDenseDisplacementProps>, string][] = [
      [{grid: {...props.grid, width: 1}}, 'grid.width must be an integer in [2, 16384]'],
      [{grid: {...props.grid, height: 16385}}, 'grid.height must be an integer in [2, 16384]'],
      [
        {grid: {...props.grid, width: 4096, height: 4096}},
        'grid cell count must be an integer in [4, 4194304]'
      ],
      [
        {grid: {...props.grid, affine: [NaN, 0, 0, 0, 1, 0]}},
        'grid affine must be six finite values'
      ],
      [
        {grid: {...props.grid, affine: [1, 1e80, 0, 0, 1, 0]}},
        'grid.affine[1] must be a finite number'
      ],
      [
        {grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}},
        'grid.affine must be invertible before and after float32 packing'
      ],
      [
        {grid: {...props.grid, affine: [1, 1, 0, 1, 1 + 2 ** -30, 0]}},
        'grid.affine must be invertible before and after float32 packing'
      ],
      [{grid: {...props.grid, pixelInterpretation: 'edge' as never}}, 'grid.pixelInterpretation'],
      [{radius: 0}, 'radius must be an integer in [1, 15]'],
      [{radius: 16}, 'radius must be an integer in [1, 15]'],
      [{gaussian: 1 as never}, 'gaussian must be a boolean'],
      [{prefilter: 'true' as never}, 'prefilter must be a boolean'],
      [{maximumIterations: 65}, 'maximumIterations must be an integer in [0, 64]'],
      [{maximumIterations: -1}, 'maximumIterations must be an integer in [0, 64]'],
      [{maximumPyramidLevels: 0}, 'maximumPyramidLevels must be an integer in [1, 10]'],
      [{maximumPyramidLevels: 11}, 'maximumPyramidLevels must be an integer in [1, 10]']
    ];
    const before = getAuditResourceCounts(context);
    for (const [patch, message] of cases) {
      expect(() => new GPURasterDenseDisplacement({...props, ...patch})).toThrow(`flow ${message}`);
    }
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('validates every writable port, band metadata, packed layouts, and storage aliases', () => {
  const {
    context: {view, device, graph},
    props
  } = makeConstructionFixture();
  try {
    const {reference, moving, output} = props;
    const confidenceWithStride = graph.createDataView(view('float32', 18).buffer, {
      format: 'float32',
      length: 9,
      byteStride: 8
    });
    const cases: [Partial<GPURasterDenseDisplacementProps>, string][] = [
      [{reference: undefined}, 'reference must be a packed raster buffer band'],
      [
        {reference: {...reference, storage: {kind: 'texture'} as never}},
        'reference.storage.kind must be buffer'
      ],
      [{reference: {...reference, format: 'float16' as never}}, 'reference.format'],
      [{reference: {...reference, id: ''}}, 'reference.id must be a nonempty string'],
      [
        {
          moving: {
            ...moving,
            format: 'float32',
            storage: {kind: 'buffer', values: view('float32', 8)}
          }
        },
        'moving.storage.values must have 9 rows'
      ],
      [
        {reference: {...reference, storage: {kind: 'buffer', values: view('uint32', 9)} as never}},
        'reference.storage.values must be packed, uint32-aligned float32 GPU data'
      ],
      [
        {reference: {...reference, validity: view('uint32', 8)}},
        'reference.validity must have 9 rows'
      ],
      [{moving: {...moving, offset: Infinity}}, 'moving.offset must be a finite number'],
      [{moving: {...moving, scale: 1e90}}, 'moving.scale must be a finite number'],
      [{moving: {...moving, noDataValue: Infinity}}, 'moving.noDataValue must be a finite number'],
      [
        {
          moving: {
            id: 'native',
            format: 'uint32',
            storage: {kind: 'buffer', values: view('uint32', 9)},
            noDataValue: -1
          }
        },
        'moving.noDataValue must be an integer in [0, 4294967295]'
      ],
      [
        {
          moving: {
            id: 'native',
            format: 'sint32',
            storage: {kind: 'buffer', values: view('sint32', 9)},
            noDataValue: 2147483648
          }
        },
        'moving.noDataValue must be an integer in [-2147483648, 2147483647]'
      ],
      [{parameters: view('float32', 2)}, 'parameters must have 5 rows'],
      [
        {output: {...output, status: undefined as never}},
        'output.status must contain the iteration words'
      ],
      [
        {
          output: {
            ...output,
            pixelDisplacement: view('float32', 9) as unknown as GraphDataView<'float32x2'>
          }
        },
        'output.pixelDisplacement must be packed, uint32-aligned float32x2 GPU data'
      ],
      [
        {output: {...output, worldDisplacement: view('float32x2', 8)}},
        'output.worldDisplacement must have 9 rows'
      ],
      [
        {output: {...output, confidence: confidenceWithStride}},
        'output.confidence must be packed, uint32-aligned float32 GPU data'
      ],
      [{output: {...output, validity: view('uint32', 8)}}, 'output.validity must have 9 rows'],
      [
        {output: {...output, status: {...output.status, iterationCount: view('uint32', 2)}}},
        'output.status.iterationCount must have 1 rows'
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, iterationLimitReached: view('float32', 1) as never}
          }
        },
        'output.status.iterationLimitReached must be packed, uint32-aligned uint32 GPU data'
      ],
      [
        {output: {...output, status: {...output.status, converged: undefined as never}}},
        'output.status.converged must be one packed view'
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, complete: view('uint32', 1)} as typeof output.status
          }
        },
        'output.status.complete'
      ],
      [
        {output: {...output, worldDisplacement: output.pixelDisplacement}},
        'output.pixelDisplacement'
      ],
      [
        {output: {...output, confidence: reference.storage.values as GraphDataView<'float32'>}},
        'outputs must not share buffers with inputs'
      ]
    ];
    for (const [patch, message] of cases) {
      expect(() => new GPURasterDenseDisplacement({...props, ...patch})).toThrow(`flow ${message}`);
    }
    expect(() => getGPURasterDenseDisplacementParameterValues({tolerance: Infinity})).toThrow(
      'GPURasterDenseDisplacement tolerance must be a finite number in [0, 1]'
    );
    expect(() => getGPURasterDenseDisplacementParameterValues({tolerance: -0.5})).toThrow('[0, 1]');
    expect(
      getGPURasterDenseDisplacementParameterValues({tolerance: 0.25, affine: props.grid.affine})
    ).toEqual(new Float32Array([0.25, 2, 0, 0, -3]));
    expect(() =>
      getGPURasterDenseDisplacementParameterValues({
        affine: [1, 1, 0, 1, 1 + 2 ** -30, 0]
      })
    ).toThrow('affine must be invertible before and after float32 packing');
  } finally {
    device.destroy();
  }
});

it('preflights the largest binding before declaring transient resources', () => {
  const {context, props} = makeConstructionFixture(32, 32);
  try {
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBufferBindingSize: 8192}
    });
    const contributor = new GPURasterDenseDisplacement(props);
    const before = getAuditResourceCounts(context);
    expect(() => context.graph.add(contributor)).toThrow(
      'flow grid moment scratch needs 28672 bytes in one binding (limit 8192)'
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('snapshots ports and bounded settings and declares a pyramid with gated warp passes', () => {
  const {context, props} = makeConstructionFixture(69, 67);
  try {
    props.radius = 2;
    props.gaussian = true;
    props.prefilter = true;
    props.maximumIterations = 2;
    const contributor = new GPURasterDenseDisplacement(props);
    props.radius = 1;
    props.gaussian = false;
    props.maximumIterations = 0;
    props.prefilter = false;
    props.grid.width = 2;
    props.output.status.iterationCount = context.view('uint32', 2);
    context.graph.add(contributor);
    const nodes = getDeclaredNodes(context) as ReturnType<typeof contributor.getCommandNodes>;
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const warpPasses = nodes.filter(node => /-warp-\d+-sample-moving$/.test(node.id));
    expect(warpPasses).toHaveLength(6);
    for (const pass of warpPasses)
      expect(pass.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    expect(nodes.filter(node => node.id.endsWith('-decimate'))).toHaveLength(2);
    expect(nodes.filter(node => node.id.endsWith('-median'))).toHaveLength(6);
    const emitted = new Map<
      string,
      {source: string; constants: Readonly<Record<string, number>>}
    >();
    recordShaderModules([...getDeclaredNodes(context)], module => {
      expect(
        auditWGSLModule(module.source, module.constants, module.declaredBindings),
        module.nodeId
      ).toEqual([]);
      expect(() => new WgslParser().parse(module.source), module.nodeId).not.toThrow();
      emitted.set(module.nodeId, module);
    });
    expect(emitted.get('flow-solve-2-warp-0-solve')?.source).toContain(
      'const WINDOW_RADIUS: i32 = 5;'
    );
    expect(emitted.get('flow-solve-2-warp-0-solve')?.constants['WIDTH']).toBe(69);
    expect(emitted.get('flow-publish-confidence')?.source).toContain('getSmallestSymmetricEigen2');
    expect(emitted.get('flow-publish-flow')?.source).toContain('parameters[parametersOffset + 4u]');
    expect(emitted.get('flow-check-pyramid-range')?.constants['MAXIMUM_INTENSITY']).toBe(2 ** 127);
    expect(emitted.get('flow-publish-flow')?.source).toContain('summary[summaryOffset + 2u] == 0u');
    expect(nodes.some(node => node.id === 'flow-affine-upload')).toBe(false);
  } finally {
    context.device.destroy();
  }
});

it('emits native integer calibration and independently specializes diagnostic products', () => {
  const {context, props} = makeConstructionFixture();
  try {
    const {view, graph} = context;
    graph.add(
      new GPURasterDenseDisplacement({
        ...props,
        reference: {
          id: 'unsigned',
          format: 'uint32',
          offset: -0x80000000,
          noDataValue: 0x80000003,
          storage: {kind: 'buffer', values: view('uint32', 9)}
        },
        moving: {
          id: 'signed',
          format: 'sint32',
          offset: 0x80000000,
          validity: view('uint32', 9),
          storage: {kind: 'buffer', values: view('sint32', 9)}
        },
        maximumIterations: 1
      })
    );
    const emitted = new Map<
      string,
      {source: string; constants: Readonly<Record<string, number>>}
    >();
    recordShaderModules([...getDeclaredNodes(context)], module => {
      expect(
        auditWGSLModule(module.source, module.constants, module.declaredBindings),
        module.nodeId
      ).toEqual([]);
      expect(() => new WgslParser().parse(module.source), module.nodeId).not.toThrow();
      emitted.set(module.nodeId, module);
    });
    expect(emitted.get('flow-reference-calibrate-integers')?.source).toContain(
      'raw != 2147483651u'
    );
    expect(emitted.get('flow-moving-calibrate-integers')?.source).toContain('^ 0x80000000u');
    expect(emitted.get('flow-solve-0-warp-0-products')?.constants['INCLUDE_RESIDUAL']).toBe(1);
    expect(emitted.get('flow-diagnostics-products')?.constants['INCLUDE_RESIDUAL']).toBe(0);
  } finally {
    context.device.destroy();
  }
});

it('matches a hand-computable normal matrix, no-data, and the zero budget', () => {
  const image = Float32Array.from(
    {length: 25},
    (_, index) => 0.5 * (Math.floor(index / 5) - 2) ** 2 + ((index % 5) - 2) ** 2
  );
  const options = {width: 5, height: 5, reference: image, moving: image, radius: 1};
  const fixed = computeDenseDisplacementReference(options);
  expect(fixed.iterationCount).toBe(1);
  expect(fixed.iterationLimitReached).toBe(0);
  expect(fixed.pixelDisplacement.every(value => value === 0)).toBe(true);
  expect(fixed.confidence[12]).toBeCloseTo(2 / 3, 12);

  const missingMoving = image.slice();
  missingMoving[0] = NaN;
  const zero = computeDenseDisplacementReference({
    ...options,
    moving: missingMoving,
    maximumIterations: 0
  });
  expect(zero.iterationCount).toBe(0);
  expect(zero.iterationLimitReached).toBe(1);
  expect(zero.validity[0]).toBe(0);
  expect(zero.pixelDisplacement[0]).toBeNaN();
  expect(zero.confidence[0]).toBe(0);
  // At zero shift, missing corners with zero weight do not invalidate this adjacent cell.
  expect(zero.validity[1]).toBe(1);
  expect(Array.from(zero.pixelDisplacement.slice(2, 4))).toEqual([0, 0]);
});

it('checks the oracle against known subpixel, multi-pixel and rotational displacement', () => {
  for (const scene of [makeSubpixelScene(), makeTranslationScene()]) {
    const estimate = computeDenseDisplacementReference(scene);
    for (const [rowFraction, columnFraction] of [
      [0.4, 0.4],
      [0.5, 0.55],
      [0.6, 0.62]
    ]) {
      const row = Math.floor(scene.height * rowFraction);
      const column = Math.floor(scene.width * columnFraction);
      const address = 2 * (row * scene.width + column);
      expect(Math.abs(estimate.pixelDisplacement[address] - scene.rowShift)).toBeLessThan(0.12);
      expect(Math.abs(estimate.pixelDisplacement[address + 1] - scene.columnShift)).toBeLessThan(
        0.12
      );
    }
  }
  const scene = makeRotationScene();
  const estimate = computeDenseDisplacementReference(scene);
  for (const [row, column] of [
    [12, 14],
    [36, 37],
    [15, 38]
  ]) {
    const [expectedRow, expectedColumn] = scene.displacement(row, column);
    const address = 2 * (row * scene.width + column);
    expect(Math.abs(estimate.pixelDisplacement[address] - expectedRow)).toBeLessThan(0.28);
    expect(Math.abs(estimate.pixelDisplacement[address + 1] - expectedColumn)).toBeLessThan(0.28);
  }
  const flatScene = makeFlatRegionScene();
  const flat = computeDenseDisplacementReference(flatScene);
  expect(flat.validity[flatScene.flatIndex]).toBe(1);
  expect(flat.confidence[flatScene.flatIndex]).toBe(0);
  expect(flat.confidence[flatScene.texturedIndex]).toBeGreaterThan(0.0001);
});

it('distinguishes the one-warp budget from a multi-level warp budget', () => {
  const scene = makeTranslationScene();
  const row = 26;
  const column = 31;
  const word = 2 * (row * scene.width + column);
  const single = computeDenseDisplacementReference({
    ...scene,
    maximumIterations: 1,
    maximumPyramidLevels: 1
  });
  const pyramid = computeDenseDisplacementReference({...scene, maximumIterations: 1});
  expect(single.iterationCount).toBe(1);
  expect(pyramid.iterationCount).toBe(3);
  expect(single.iterationLimitReached).toBe(1);
  expect(pyramid.iterationLimitReached).toBe(1);
  const error = (result: typeof single) =>
    Math.hypot(
      result.pixelDisplacement[word] - scene.rowShift,
      result.pixelDisplacement[word + 1] - scene.columnShift
    );
  expect(error(pyramid)).toBeLessThan(error(single) / 2);
});

it('distinguishes a loose tolerance, an exhausted strict budget and identical replay data', () => {
  const scene = makeReplayScene();
  const loose = computeDenseDisplacementReference(scene);
  expect(loose.iterationCount).toBe(1);
  expect(loose.iterationLimitReached).toBe(0);
  expect(Math.abs(loose.pixelDisplacement[2 * scene.offCenterCell + 1])).toBeGreaterThan(0.005);
  const strict = computeDenseDisplacementReference({...scene, tolerance: 0});
  expect(strict.iterationCount).toBe(3);
  expect(strict.iterationLimitReached).toBe(1);
  const identical = computeDenseDisplacementReference({
    ...scene,
    moving: scene.reference,
    tolerance: 0
  });
  expect(identical.iterationCount).toBe(1);
  expect(identical.iterationLimitReached).toBe(0);
  expect(identical.pixelDisplacement.every(value => value === 0)).toBe(true);
});

it('captures affine and status getters once and names a malformed affine', () => {
  const {context, props} = makeConstructionFixture();
  try {
    let affineReads = 0;
    let statusReads = 0;
    const status = props.output.status;
    const otherStatus = {...status, iterationCount: context.view('uint32', 2)};
    const grid = {
      ...props.grid,
      get affine() {
        affineReads++;
        return affineReads === 1 ? props.grid.affine : ({} as typeof props.grid.affine);
      }
    };
    const output = {
      ...props.output,
      get status() {
        statusReads++;
        return statusReads === 1 ? status : otherStatus;
      }
    };
    context.graph.add(
      new GPURasterDenseDisplacement({...props, grid, output, maximumIterations: 0})
    );
    expect(affineReads).toBe(1);
    expect(statusReads).toBe(1);
    expect(
      () =>
        new GPURasterDenseDisplacement({
          ...props,
          grid: {...props.grid, affine: {} as typeof props.grid.affine}
        })
    ).toThrow('flow grid.affine must be six finite values');
  } finally {
    context.device.destroy();
  }
});

it('solves an unequal-axis normal matrix and preserves large or encoded confidence', () => {
  const anisotropic = computeDenseDisplacementReference(makeAnisotropicScene());
  expect(anisotropic.pixelDisplacement[24]).toBeCloseTo(0, 12);
  expect(anisotropic.pixelDisplacement[25]).toBeCloseTo(1, 12);
  const {scene, encoded, offset} = makeEncodedQuadraticScene();
  expect(Array.from(encoded, value => value + offset)).toEqual(Array.from(scene.reference));
  expect(computeDenseDisplacementReference(scene).confidence[12]).toBeCloseTo(8 / 3, 12);
  const scale = 1.1e19;
  const scaledScene = makeQuadraticScene(scale);
  const expectedConfidence = (2 * scale ** 2) / 3;
  const scaled = computeDenseDisplacementReference(scaledScene);
  expect(scaled.confidence[12] / expectedConfidence).toBeCloseTo(1, 6);
  const residual = {
    ...makeQuadraticScene(1e10),
    reference: new Float32Array(25).fill(2e30)
  };
  expect(computeDenseDisplacementReference(residual).confidence[12] / (2e20 / 3)).toBeCloseTo(1, 6);
});

it('retains an analytically determined one-pixel shift for nearly parallel gradients', () => {
  const scene = makeNearParallelScene();
  const result = computeDenseDisplacementReference(scene);
  // The column gradient and photometric residual are both exactly one at all nine samples.
  expect(result.pixelDisplacement[24]).toBeCloseTo(0, 8);
  expect(result.pixelDisplacement[25]).toBeCloseTo(1, 8);

  const {context, props} = makeConstructionFixture(5, 5);
  try {
    const contributor = new GPURasterDenseDisplacement({
      ...props,
      radius: 1,
      maximumIterations: 1
    });
    context.graph.add(contributor);
    const flow = new Float32Array(50);
    const horizontal = new Float32Array(25 * 7);
    const buffers: Record<string, Float32Array | Uint32Array> = {
      reference: scene.reference,
      warped: scene.moving,
      flow,
      linearization: new Float32Array(25 * 5),
      destination: horizontal,
      source: horizontal,
      parameters: getGPURasterDenseDisplacementParameterValues(),
      status: new Uint32Array(4)
    };
    const suffixes = ['products', 'horizontal', 'solve'];
    const declaredNodes = getDeclaredNodes(context) as ReturnType<
      typeof contributor.getCommandNodes
    >;
    const nodes = declaredNodes.filter(node =>
      suffixes.some(suffix => node.id === `flow-solve-0-warp-0-${suffix}`)
    );
    expect(nodes).toHaveLength(suffixes.length);
    recordShaderModules(nodes, ({source, constants, declaredBindings}) => {
      const bindings = Object.fromEntries(
        declaredBindings!.map(({location, name}) => [location, buffers[name]])
      );
      // The interpreter ignores swizzles on call results, so bind that result first. It
      // also lacks phony assignments and ldexp. These samples use exponent zero.
      const executable = source
        .replace(
          'let gradient = getRegistrationGradient(stencil, scale).yx;',
          'let registrationGradient = getRegistrationGradient(stencil, scale);\n' +
            'let gradient = registrationGradient.yx;'
        )
        .replace(/^\s*_\s*=[^;]*;/gm, '')
        .replace(/@workgroup_size\((\d+)\)/g, '@workgroup_size($1, 1, 1)')
        .replace(
          /ldexp\((ordered\.x|fma\(-slope, ordered\.x, ordered\.y\)|value\.error), shift\)/g,
          '$1'
        )
        .replace('ldexp(ldexp(1e-7, -moments.exponent), -moments.exponent)', '1e-7');
      new WgslExec(new WgslParser().parse(executable)).dispatchWorkgroups(
        'main',
        [1, 1, 1],
        {0: bindings},
        {constants}
      );
    });
    expect(flow[24]).toBeCloseTo(0, 3);
    expect(flow[25]).toBeCloseTo(1, 3);
  } finally {
    context.device.destroy();
  }
});

it('matches independently generated scikit-image float64 flow on an odd rotating pyramid', () => {
  const scene = {...makeRotationScene(), maximumIterations: 1};
  const result = computeDenseDisplacementReference(scene);
  for (const [row, column, rowShift, columnShift] of SCIKIT_IMAGE_ROTATION) {
    const address = 2 * (row * scene.width + column);
    expect(
      Math.abs(result.pixelDisplacement[address] - rowShift),
      `row at ${row}, ${column}`
    ).toBeLessThan(0.004);
    expect(
      Math.abs(result.pixelDisplacement[address + 1] - columnShift),
      `column at ${row}, ${column}`
    ).toBeLessThan(0.004);
  }
});

it('marks an unrepresentable affine displacement invalid with both vectors missing', () => {
  const scene = makeTranslationScene();
  const cell = 26 * scene.width + 31;
  const overflow = computeDenseDisplacementReference({...scene, affine: [1e38, 0, 0, 0, 1, 0]});
  expect(overflow.validity[cell]).toBe(0);
  expect(overflow.confidence[cell]).toBe(0);
  for (const word of [cell * 2, cell * 2 + 1]) {
    expect(overflow.pixelDisplacement[word]).toBeNaN();
    expect(overflow.worldDisplacement[word]).toBeNaN();
  }
});

it('requires a fractional neighbor with positive weight and ignores it at zero weight', () => {
  const {scene, oracleMoving, hole, neighbor} = makeFractionalNoDataScene();
  const input = {...scene, moving: oracleMoving};
  const result = computeDenseDisplacementReference(input);
  const row = Math.floor(neighbor / scene.width) + result.flow.row[neighbor];
  const column = (neighbor % scene.width) + result.flow.column[neighbor];
  expect(Math.abs(row - Math.floor(hole / scene.width))).toBeLessThan(1);
  expect(Math.abs(column - (hole % scene.width))).toBeLessThan(1);
  expect(result.validity[neighbor]).toBe(0);
  expect(result.pixelDisplacement[neighbor * 2]).toBeNaN();
  expect(result.worldDisplacement[neighbor * 2 + 1]).toBeNaN();
  expect(result.confidence[neighbor]).toBe(0);
  const integer = computeDenseDisplacementReference({...input, maximumIterations: 0});
  expect(integer.validity[neighbor]).toBe(1);
  expect(integer.validity[hole]).toBe(0);
});
