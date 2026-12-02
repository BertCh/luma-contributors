// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {ScalarData, WgslExec, WgslParser} from 'wgsl_reflect';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURasterSpectralPoisson,
  getGPURasterSpectralPoissonParameterValues,
  MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA,
  MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA,
  type GPURasterSpectralPoissonProps
} from '../../../src/raster-analysis/spectral-poisson';
import {
  getSpectralPoissonMeanWGSL,
  SPECTRAL_POISSON_ARITHMETIC_WGSL,
  SPECTRAL_POISSON_FFT_INPUT_EXPONENT,
  SPECTRAL_POISSON_MEAN_BIN_COUNT
} from '../../../src/raster-analysis/spectral-poisson/spectral-poisson-arithmetic';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {applyPoissonStencil, makePoissonMode, solvePoissonOnCPU} from './spectral-poisson-oracle';

function createFixture(width = 4, height = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length = width * height) =>
    createTransientView(graph, `poisson-test-${serial++}`, format, length);
  const props: GPURasterSpectralPoissonProps = {
    id: 'poisson-test',
    grid: makeGPURasterMetadata({width, height}),
    input: {id: 'forcing', format: 'float32', storage: {kind: 'buffer', values: view('float32')}},
    boundary: 'periodic',
    parameters: view('float32', 1),
    output: {
      values: view('float32'),
      validity: view('uint32'),
      removedMean: view('float32', 1),
      status: {invalidCount: view('uint32', 1), complete: view('uint32', 1)}
    }
  };
  return {device, graph, view, props};
}

function executeSpectralShader(
  source: string,
  bindings: Record<number, Float32Array | Uint32Array | Int32Array>,
  constants?: Readonly<Record<string, number>>
): void {
  const executable = source.replace(/^\s*_ = [^;]+;$/gm, '');
  const execution = new WgslExec(new WgslParser().parse(executable));
  // wgsl_reflect uses JavaScript's sign-extending right shift even for u32 operands.
  const evaluateBinary = execution._evalBinaryOp.bind(execution);
  execution._evalBinaryOp = (node, context) => {
    if (node.operator === '>>') {
      const left = execution.evalExpression(node.left, context);
      const right = execution.evalExpression(node.right, context);
      if (
        left instanceof ScalarData &&
        right instanceof ScalarData &&
        left.typeInfo.name === 'u32'
      ) {
        return new ScalarData(left.value >>> right.value, left.typeInfo);
      }
    }
    return evaluateBinary(node, context);
  };
  execution.dispatchWorkgroups('main', 1, {0: bindings}, {constants});
}

it('packs zero and the normal float32 alpha endpoints', () => {
  const target = new Float32Array([99, 17]);
  expect(getGPURasterSpectralPoissonParameterValues({}, target)).toBe(target);
  expect([...target]).toEqual([0, 17]);
  for (const alpha of [
    0.5,
    MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA,
    MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA
  ]) {
    expect([...getGPURasterSpectralPoissonParameterValues({alpha})]).toEqual([alpha]);
  }
  for (const alpha of [-1, NaN, Infinity, 1e-43, MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA * 2]) {
    expect(() => getGPURasterSpectralPoissonParameterValues({alpha})).toThrow(
      /^getGPURasterSpectralPoissonParameterValues alpha must be a finite number in/
    );
  }
  expect(() => getGPURasterSpectralPoissonParameterValues({}, new Float32Array(0))).toThrow(
    /^getGPURasterSpectralPoissonParameterValues target must hold 1/
  );
});

it('reports construction refusals with a contributor ID, named port and bound', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const {grid, input, output} = props;
    const cases: [Partial<GPURasterSpectralPoissonProps>, string][] = [
      [{grid: null as unknown as typeof grid}, 'grid must supply raster metadata'],
      [
        {grid: {...grid, affine: null as unknown as typeof grid.affine}},
        'grid.affine must be six finite values'
      ],
      [{grid: {...grid, width: 3}}, 'grid.width must be a power of two in [2, 2048]'],
      [{grid: {...grid, height: 1}}, 'grid.height must be a power of two in [2, 2048]'],
      [
        {grid: {...grid, width: 2048}, boundary: 'neumann'},
        'grid.width must be a power of two in [1, 1024]'
      ],
      [
        {grid: {...grid, height: 2048}, boundary: 'dirichlet'},
        'grid.height must be a power of two in [1, 1024]'
      ],
      [
        {boundary: 'unsupported' as 'periodic'},
        "boundary must be 'periodic', 'neumann' or 'dirichlet'"
      ],
      [{cellSizeMode: 'geographic' as 'uniform'}, "cellSizeMode must be 'uniform'"],
      [
        {grid: {...grid, affine: [1, 1, 0, 0, -1, 0]}},
        'grid.affine must have orthogonal pixel axes'
      ],
      [
        {grid: {...grid, affine: [1, 0, Infinity, 0, -1, 0]}},
        'grid affine must be six finite values'
      ],
      [
        {grid: {...grid, affine: [0, 0, 0, 0, -1, 0]}},
        'grid.affine pixel-axis lengths must be positive and finite'
      ],
      [
        {grid: {...grid, affine: [1e-25, 0, 0, 0, -1, 0]}},
        'grid.affine column 4 / spacing squared must be a finite number in'
      ],
      [
        {grid: {...grid, affine: [1, 0, 0, 0, -1e25, 0]}},
        'grid.affine row 4 / spacing squared must be a finite number in'
      ],
      [{input: null as unknown as typeof input}, 'input must supply a float32 buffer band'],
      [
        {input: {...input, storage: null as unknown as typeof input.storage}},
        'input.storage must supply a buffer'
      ],
      [{input: {...input, format: 'uint32' as 'float32'}}, "input.format must be 'float32'"],
      [
        {input: {...input, storage: {...input.storage, kind: 'texture' as 'buffer'}}},
        "input.storage.kind must be 'buffer'"
      ],
      [{input: {...input, id: ''}}, 'input.id must be a nonempty band identifier'],
      ...(['scale', 'offset', 'noDataValue'] as const).map(
        (name): [Partial<GPURasterSpectralPoissonProps>, string] => [
          {input: {...input, [name]: Infinity}},
          `input.${name} must be a finite number in`
        ]
      ),
      [
        {input: {...input, storage: {kind: 'buffer', values: view('float32', 7)}}},
        'input.storage.values must have at least 8 rows'
      ],
      [
        {input: {...input, validity: view('uint32', 7)}},
        'input.validity must have at least 8 rows'
      ],
      [{output: null as unknown as typeof output}, 'output must supply values and validity views'],
      [{parameters: view('float32', 0)}, 'parameters must have at least 1 rows'],
      [
        {output: {...output, values: view('float32', 7)}},
        'output.values must have at least 8 rows'
      ],
      [
        {output: {...output, validity: view('uint32', 7)}},
        'output.validity must have at least 8 rows'
      ],
      [
        {output: {...output, removedMean: view('float32', 2)}},
        'output.removedMean must have 1 rows'
      ],
      [
        {output: {...output, status: {invalidCount: view('uint32', 0)}}},
        'output.status.invalidCount must have 1 rows'
      ],
      [
        {output: {...output, status: {complete: view('uint32', 2)}}},
        'output.status.complete must have 1 rows'
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, overflow: view('uint32', 1)} as typeof output.status
          }
        },
        'output.status accepts only invalidCount and complete'
      ],
      [
        {output: {...output, values: input.storage.values}},
        'outputs must not share buffers with inputs: output.values conflicts with input.storage.values'
      ],
      [
        {
          output: {
            ...output,
            status: {
              complete: graph.createDataView(output.validity.buffer, {
                format: 'uint32',
                length: 1
              })
            }
          }
        },
        'outputs must not share buffers with inputs: output.validity conflicts with output.status.complete'
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPURasterSpectralPoisson({...props, ...overrides})).toThrow(
        `poisson-test ${message}`
      );
    }
    const wrongFormat = view('uint32') as unknown as typeof input.storage.values;
    expect(
      () =>
        new GPURasterSpectralPoisson({
          ...props,
          input: {...input, storage: {kind: 'buffer', values: wrongFormat}}
        })
    ).toThrow(/^poisson-test input\.storage\.values must be packed, uint32-aligned float32/);
  } finally {
    device.destroy();
  }
});

it('preflights foreign graphs and device binding limits', () => {
  const {device, graph, props} = createFixture();
  try {
    const contributor = new GPURasterSpectralPoisson({...props, boundary: 'neumann'});
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'poisson-test views must belong to the target graph'
    );
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 128});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'poisson-test grid complex scratch needs 256 bytes in one binding (limit 128)'
    );
  } finally {
    device.destroy();
  }
});

it('rejects angular CRS metadata with the default cell size mode', () => {
  const {device, props} = createFixture();
  try {
    const geographic = {
      type: 'GeographicCRS',
      coordinate_system: {subtype: 'ellipsoidal', axis: [{unit: 'degree'}, {unit: 'degree'}]}
    };
    const projected = {
      type: 'ProjectedCRS',
      base_crs: geographic,
      coordinate_system: {subtype: 'Cartesian', axis: [{unit: 'metre'}, {unit: 'metre'}]}
    };
    const vertical = {type: 'VerticalCRS', coordinate_system: {axis: [{unit: 'metre'}]}};
    const geographicWkt =
      'GEOGCRS["WGS 84",CS[ellipsoidal,2],ANGLEUNIT["degree",0.0174532925199433]]';
    const geographicMetadata = [
      {authority: 'EPSG:4326'},
      {projectionJson: {id: {authority: 'EPSG', code: 4269}}},
      {projectionJson: {type: 'GeographicCRS'}},
      {projectionJson: {coordinate_system: {axis: [{unit: 'radian'}]}}},
      {projectionJson: {type: 'CompoundCRS', components: [geographic, vertical]}},
      {projectionJson: {type: 'BoundCRS', source_crs: geographic, target_crs: projected}},
      {
        projectionJson: {
          type: 'CompoundCRS',
          components: [{type: 'BoundCRS', source_crs: geographic, target_crs: projected}, vertical]
        }
      },
      {wellKnownText: geographicWkt},
      {wellKnownText: `COMPOUNDCRS["Geographic with height",${geographicWkt},VERTCRS["Height"]]`},
      {
        wellKnownText: `BOUNDCRS[SOURCECRS[${geographicWkt}],TARGETCRS[PROJCRS["Projected"]],ABRIDGEDTRANSFORMATION["Transform"]]`
      }
    ];
    for (const coordinateReferenceSystem of geographicMetadata) {
      expect(
        () =>
          new GPURasterSpectralPoisson({
            ...props,
            grid: {...props.grid, coordinateReferenceSystem}
          })
      ).toThrow(
        /^poisson-test grid\.coordinateReferenceSystem must identify planar linear coordinates/
      );
    }
    for (const coordinateReferenceSystem of [
      {authority: 'EPSG:32631'},
      {projectionJson: {type: 'CompoundCRS', components: [projected, vertical]}},
      {projectionJson: {type: 'BoundCRS', source_crs: projected, target_crs: geographic}},
      {
        wellKnownText: `BOUNDCRS[SOURCECRS[PROJCRS["Projected",BASEGEOGCRS["WGS 84"]]],TARGETCRS[${geographicWkt}],ABRIDGEDTRANSFORMATION["Transform"]]`
      }
    ]) {
      expect(
        () =>
          new GPURasterSpectralPoisson({
            ...props,
            grid: {...props.grid, coordinateReferenceSystem}
          })
      ).not.toThrow();
    }
  } finally {
    device.destroy();
  }
});

it('uses aligned prefixes for padded inputs and still checks backing allocation size', () => {
  const {device, graph, props, view} = createFixture(2, 2);
  const padded = <Format extends 'float32' | 'uint32'>(format: Format) =>
    graph.createDataView(view(format, 513).buffer, {format, byteOffset: 4, length: 512});
  try {
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 256});
    const contributor = new GPURasterSpectralPoisson({
      ...props,
      parameters: padded('float32'),
      input: {
        ...props.input,
        storage: {kind: 'buffer', values: padded('float32')},
        validity: padded('uint32')
      }
    });
    Object.defineProperty(device.limits, 'maxBufferSize', {value: 1024, configurable: true});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^poisson-test .* buffer byteLength \(device\.limits\.maxBufferSize\) must be at most 1024/
    );
    Object.defineProperty(device.limits, 'maxBufferSize', {value: 4096});
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('refuses an over-limit diagnostics layout before reserving resources on the graph', () => {
  const {device, graph, props} = createFixture(2, 2);
  try {
    Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {
      value: 6,
      configurable: true
    });
    expect(() => new GPURasterSpectralPoisson(props).getCommandNodes(graph)).toThrow(
      'poisson-test output diagnostics and solver need 7 storage bindings (device maxStorageBuffersPerShaderStage 6)'
    );
    const retry = new GPURasterSpectralPoisson({
      ...props,
      output: {...props.output, status: {complete: props.output.status?.complete}}
    });
    expect(retry.getCommandNodes(graph)).toHaveLength(retry.estimatedCommandNodeCount);
    Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
    const allDiagnostics = new GPURasterSpectralPoisson({...props, id: 'seven-bindings'});
    expect(allDiagnostics.getCommandNodes(graph)).toHaveLength(
      allDiagnostics.estimatedCommandNodeCount
    );
  } finally {
    device.destroy();
  }
});

it('snapshots the graph topology and audits the WGSL and node bound for each boundary', () => {
  for (const [boundary, width, height] of [
    ['periodic', 2048, 2048],
    ['neumann', 1024, 1024],
    ['dirichlet', 1, 2]
  ] as const) {
    const {device, graph, props} = createFixture(width, height);
    try {
      props.boundary = boundary;
      props.input.noDataValue = NaN;
      const contributor = new GPURasterSpectralPoisson(props);
      props.boundary = 'periodic';
      props.grid.width = 3;
      props.output.removedMean = undefined;
      props.output.status!.complete = undefined;
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
      expect(nodes.some(node => node.id === 'poisson-test-diagnostics')).toBe(true);
      const sources = getParsedKernelSources(nodes);
      expect(sources.size).toBeGreaterThan(0);
      for (const {source, constants} of sources.configurations) {
        expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
        expect(auditWGSLModule(source, constants)).toEqual([]);
      }
      const pack = [...sources.values()].find(source =>
        source.includes('var<storage, read_write> packed')
      );
      expect(pack).toBeDefined();
      expect(pack?.includes('mirrorRow')).toBe(boundary !== 'periodic');
      expect(pack?.includes('mirrorColumn != mirrorRow')).toBe(boundary === 'dirichlet');
    } finally {
      device.destroy();
    }
  }
});

it('omits the diagnostic pass when the caller supplies only raster outputs', () => {
  const {device, graph, props} = createFixture(2, 2);
  try {
    const {values, validity} = props.output;
    const contributor = new GPURasterSpectralPoisson({...props, output: {values, validity}});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id === 'poisson-test-diagnostics')).toBe(false);
  } finally {
    device.destroy();
  }
});

it('flags the anisotropic spectrum until alpha reduces its conditioning ratio', () => {
  const {device, graph, props} = createFixture();
  try {
    const rowSpacing = 32768;
    const grid = {...props.grid, affine: [1, 0, 0, 0, -rowSpacing, 0] as const};
    const nodes = new GPURasterSpectralPoisson({...props, grid}).getCommandNodes(graph);
    const divide = getParsedKernelSources(nodes).configurations.find(
      ({id}) => id === 'poisson-test-divide'
    )!;
    const rowCoefficient = 4 / rowSpacing ** 2;
    const coefficients = Float32Array.of(4, rowCoefficient, rowCoefficient, 4 + rowCoefficient);
    for (const [alpha, expectedFailure] of [
      [0, 1],
      [0.5, 0]
    ]) {
      const rangeState = new Uint32Array(2);
      executeSpectralShader(
        divide.source,
        {
          0: new Uint32Array(16),
          1: new Float32Array(16),
          2: new Uint32Array(Float32Array.of(alpha).buffer),
          3: coefficients,
          4: rangeState
        },
        divide.constants
      );
      expect(rangeState[0]).toBe(expectedFailure);
    }
  } finally {
    device.destroy();
  }
});

it('centers both signs of a large constant shift before packing the FFT input', () => {
  const {device, graph, props} = createFixture(2, 2);
  try {
    const nodes = new GPURasterSpectralPoisson(props).getCommandNodes(graph);
    const pack = getParsedKernelSources(nodes).configurations.find(
      ({id}) => id === 'poisson-test-pack'
    )!;
    for (const [offset, expected] of [
      [2 ** 24, [2, 0, 0, 0]],
      [-(2 ** 25), [0, -2, -2, -2]],
      [0, [2, 0, 0, 0]]
    ] as const) {
      const calibrated = new Uint32Array(
        Float32Array.of(offset + 2, offset, offset, offset).buffer
      );
      // Seed the calibration reduction results. The Node interpreter lacks workgroup atomics.
      const keys = Array.from(
        calibrated,
        word => ((word & 0x80000000) !== 0 ? ~word : word ^ 0x80000000) >>> 0
      );
      const maximumExponent = Math.max(...Array.from(calibrated, word => (word >>> 23) & 255));
      const statistics = Uint32Array.of(maximumExponent, 0, Math.min(...keys), Math.max(...keys));
      const rangeState = new Uint32Array(2);
      const packed = new Float32Array(8);
      executeSpectralShader(
        pack.source,
        {0: calibrated, 1: statistics, 2: packed, 3: rangeState},
        pack.constants
      );
      const undoScaling = 2 ** (maximumExponent - 127 - SPECTRAL_POISSON_FFT_INPUT_EXPONENT);
      expect(packed.map(value => value * undoScaling)).toEqual(
        Float32Array.from(expected.flatMap(value => [value, 0]))
      );
      expect(rangeState[0]).toBe(0);
    }
  } finally {
    device.destroy();
  }
});

it('distinguishes ghost-cell signs and wrap with a hand-computable corner impulse', () => {
  const grid = {width: 2, height: 2, columnSpacing: 2, rowSpacing: 1, alpha: 0};
  const corner = [1, 0, 0, 0];
  expect([...applyPoissonStencil(corner, {...grid, boundary: 'periodic'})]).toEqual([
    2.5, -0.5, -2, 0
  ]);
  expect([...applyPoissonStencil(corner, {...grid, boundary: 'neumann'})]).toEqual([
    1.25, -0.25, -1, 0
  ]);
  expect([...applyPoissonStencil(corner, {...grid, boundary: 'dirichlet'})]).toEqual([
    3.75, -0.25, -1, 0
  ]);
  const singleton = {...grid, width: 1, height: 1, alpha: 0.5};
  expect([...solvePoissonOnCPU([11], {...singleton, boundary: 'neumann'})]).toEqual([22]);
  expect([...solvePoissonOnCPU([11], {...singleton, boundary: 'dirichlet'})]).toEqual([2]);
  expect([...solvePoissonOnCPU([11], {...singleton, alpha: 0, boundary: 'neumann'})]).toEqual([0]);
});

it('solves the screened constant analytically even below the stencil diagonal ulp', () => {
  const grid = {width: 2, height: 2, columnSpacing: 1, rowSpacing: 1, alpha: 2 ** -60};
  for (const boundary of ['periodic', 'neumann'] as const) {
    expect([...solvePoissonOnCPU([1, 1, 1, 1], {...grid, boundary})]).toEqual(
      Array.from({length: 4}, () => 2 ** 60)
    );
  }
});

it('interprets the exact mean shader with signed carry, cancellation and ties to even', () => {
  const units = (value: number) => BigInt(value / 2 ** -149);
  const cases = [
    {sum: units(2 ** -24), mean: 2 ** -27},
    {sum: -units(2 ** -38), mean: -(2 ** -41)},
    // This midpoint rounds to the even significand of one. One bit below the
    // 32-bit extraction window must push the second case to the next float32.
    {sum: units(8) + units(2 ** -21), mean: 1},
    {sum: units(8) + units(2 ** -21) + 1n, mean: 1 + 2 ** -23},
    {sum: units(2 ** -124), mean: 2 ** -127},
    {sum: units(2 ** 127) * 8n, mean: 2 ** 127},
    {sum: (1n << 25n) + 5n, mean: 2 ** -127 + 2 ** -150, diagnostic: 0x00400001},
    {sum: -((1n << 25n) + 5n), mean: -(2 ** -127 + 2 ** -150), diagnostic: 0x80400001},
    {sum: -3n, mean: -3 * 2 ** -152, diagnostic: 0x80000000},
    {sum: 4n, mean: 2 ** -150, diagnostic: 0},
    {sum: 5n, mean: 5 * 2 ** -152, diagnostic: 1},
    {sum: (1n << 26n) - 4n, mean: 2 ** -126 - 2 ** -150, diagnostic: 0x00800000}
  ];
  const source = `
@group(0) @binding(0) var<storage, read> bins: array<i32>;
@group(0) @binding(1) var<storage, read_write> mean: array<u32>;
const binsOffset = 0u;
const meanOffset = 0u;
${SPECTRAL_POISSON_ARITHMETIC_WGSL}
@compute @workgroup_size(1)
fn main() {
  ${getSpectralPoissonMeanWGSL(8)}
}`;
  for (const {sum, mean, diagnostic} of cases) {
    // Add cancelling terms as separate signed digits so the shader must normalize carries.
    const initial = 1n << 277n;
    const summands = [initial - 1n, -initial, sum + 1n];
    const bins = new Int32Array(SPECTRAL_POISSON_MEAN_BIN_COUNT);
    for (const summand of summands) {
      const magnitude = summand < 0n ? -summand : summand;
      bins.forEach((_, digit) => {
        const contribution = Number((magnitude >> BigInt(8 * digit)) & 255n);
        bins[digit] += summand < 0n ? -contribution : contribution;
      });
    }
    const output = new Uint32Array(3);
    executeSpectralShader(source, {0: bins, 1: output});
    const significand = new Float32Array(output.buffer)[0];
    const exponent = new Int32Array(output.buffer)[1];
    expect(significand * 2 ** exponent).toBe(mean);
    expect(output[2]).toBe(diagnostic ?? new Uint32Array(Float32Array.of(mean).buffer)[0]);
  }
});

it('matches independent eigenmode amplitudes and fixes the singular mean', () => {
  const grid = {width: 8, height: 4, columnSpacing: 2, rowSpacing: 3, alpha: 0};
  for (const boundary of ['periodic', 'neumann', 'dirichlet'] as const) {
    const options = {...grid, boundary};
    const expected = makePoissonMode(options);
    const forcing = applyPoissonStencil(expected, options);
    if (boundary !== 'dirichlet')
      forcing.forEach((value, index) => {
        forcing[index] = value + 4;
      });
    const solution = solvePoissonOnCPU(forcing, options);
    solution.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 10));
  }
  const rowOnly = {...grid, width: 1, rowSpacing: 1, boundary: 'neumann' as const};
  const sample = Float64Array.from({length: 4}, (_, row) => Math.cos((Math.PI * (row + 0.5)) / 4));
  applyPoissonStencil(sample, rowOnly).forEach((value, index) =>
    expect(value).toBeCloseTo((2 - Math.SQRT2) * sample[index], 12)
  );
  const highestDirichletMode = [1, -1, 1, -1];
  const columnOnly = {
    ...grid,
    width: 4,
    height: 1,
    boundary: 'dirichlet' as const
  };
  applyPoissonStencil(highestDirichletMode, columnOnly).forEach((value, index) =>
    expect(value).toBeCloseTo((1 + 4 / 9) * highestDirichletMode[index], 12)
  );
});
