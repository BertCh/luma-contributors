// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  getGPUVariationalHyperbolicLCSParameterValues,
  GPUVariationalHyperbolicLCS,
  GPUVariationalHyperbolicLCSOperation,
  type GPUVariationalHyperbolicLCSOperationProps,
  type GPUVariationalHyperbolicLCSProps
} from '../../../src/raster-analysis/variational-lcs/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeLCSReference,
  makeLCSAxisExchangeFixture,
  makeLCSBoundaryFixture,
  makeLCSDiagonalFixture,
  makeLCSFixture,
  makeLCSSingularFixture,
  makeLCSTinyStepFixture
} from './variational-lcs-reference';

const angularContext = {
  coordinateSpace: 'planar',
  metric: 'none',
  frame: {kind: 'crs', id: 'angular-crs', unit: {name: 'degree', degreesPerUnit: 1}}
} as const;

function createProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const {grid} = makeLCSFixture();
  const words = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
  const pairs = (name: string, length: number) =>
    createTransientView(graph, name, 'float32x2', length);
  const props: GPUVariationalHyperbolicLCSProps = {
    grid,
    positions: pairs('flow-positions', 81),
    validity: words('input-validity', 81),
    seeds: pairs('seeds', 5),
    maximumIterations: 2,
    parameters: createTransientView(graph, 'parameters', 'float32', 12),
    output: {
      eigenvalues: pairs('eigenvalues', 81),
      eigenvectors: createTransientView(graph, 'eigenvectors', 'float32x4', 81),
      conditionMask: words('condition-mask', 81),
      validity: words('condition-validity', 81),
      lines: {
        positions: pairs('line-positions', 20),
        offsets: words('line-offsets', 6),
        sourceFeatureRows: words('source-feature-rows', 5)
      },
      status: {
        count: words('count'),
        requiredCount: words('required-count'),
        overflow: words('overflow'),
        vertexCount: words('vertex-count'),
        requiredVertexCount: words('required-vertex-count'),
        iterationCount: words('iteration-count'),
        converged: words('converged'),
        iterationLimitReached: words('iteration-limit-reached'),
        approximation: words('approximation'),
        validity: words('status-validity'),
        complete: words('complete'),
        unresolvedCount: words('unresolved-count')
      }
    }
  };
  return {graph, props, pairs, words};
}

describe('GPUVariationalHyperbolicLCS construction', () => {
  const prefix = 'variational-hyperbolic-lcs ';

  it('guards dimensions, coordinate model, view shape, trace budget and status fields', () => {
    const {graph, props, pairs, words} = createProps();
    const {output} = props;
    const shortFloat = createTransientView(graph, 'short-parameters', 'float32', 11);
    const cases: [Partial<GPUVariationalHyperbolicLCSProps>, string][] = [
      [{grid: {...props.grid, width: 4}}, 'grid.width must be an integer in [5, 65535]'],
      [{grid: {...props.grid, height: 4}}, 'grid.height must be an integer in [5, 65535]'],
      [
        {grid: {...props.grid, width: 3000, height: 3000}},
        'grid cell count must be at most 4194304'
      ],
      [{grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}}, 'grid.affine must be invertible'],
      [{cellSizeMode: 'web-mercator'}, 'cellSizeMode must be uniform'],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        'spatialContext does not support longitude-latitude'
      ],
      [{spatialContext: angularContext}, 'spatialContext frame units degree are angular'],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
        'spatialContext planar positions need the native metric'
      ],
      [{maximumIterations: 257}, 'maximumIterations must be an integer in [0, 256]'],
      [
        {seeds: words('bad-seed-format', 1) as unknown as GraphDataView<'float32x2'>},
        'seeds must be packed, uint32-aligned float32x2'
      ],
      [
        {seeds: pairs('huge-seed-view', 1048577)},
        'seeds length must be an integer in [0, 1048576]'
      ],
      [
        {seeds: pairs('large-trace-view', 20000), maximumIterations: 256},
        'seeds length * (4 * maximumIterations + 4) trace words must be at most 16777216'
      ],
      [{positions: pairs('short-positions', 80)}, 'positions must have 81 rows'],
      [{validity: words('short-validity', 80)}, 'validity must have 81 rows'],
      [{parameters: shortFloat}, 'parameters must have 12 rows'],
      [{grid: null!}, 'grid must supply dimensions and an affine'],
      [{output: null!}, 'output must supply raster diagnostics, lines and status'],
      [
        {output: {...output, lines: null!}},
        'output.lines must supply positions, offsets and sourceFeatureRows'
      ],
      [{output: {...output, status: null!}}, 'output.status must supply the ten scalar views'],
      [
        {output: {...output, eigenvalues: pairs('short-eigenvalues', 80)}},
        'output.eigenvalues must have 81 rows'
      ],
      [
        {
          output: {
            ...output,
            eigenvectors: pairs('bad-vector-format', 81) as unknown as GraphDataView<'float32x4'>
          }
        },
        'output.eigenvectors must be packed, uint32-aligned float32x4'
      ],
      [
        {output: {...output, conditionMask: words('short-mask', 80)}},
        'output.conditionMask must have 81 rows'
      ],
      [
        {output: {...output, validity: words('short-condition-validity', 80)}},
        'output.validity must have 81 rows'
      ],
      [
        {output: {...output, lines: {...output.lines, offsets: words('short-offsets', 5)}}},
        'output.lines.offsets must have 6 rows'
      ],
      [
        {
          output: {
            ...output,
            lines: {...output.lines, sourceFeatureRows: words('huge-source-rows', 1048577)}
          }
        },
        'output.lines.sourceFeatureRows length must be an integer in [0, 1048576]'
      ],
      [
        {
          output: {
            ...output,
            lines: {...output.lines, positions: pairs('huge-line-positions', 8388609)}
          }
        },
        'output.lines.positions length must be an integer in [0, 8388608]'
      ],
      [
        {output: {...output, status: {...output.status, count: words('long-count', 2)}}},
        'output.status.count must have 1 rows'
      ],
      [
        {output: {...output, status: {...output.status, complete: words('long-complete', 2)}}},
        'output.status.complete must have 1 rows'
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, candidateOverflow: words('unsupported')}
          } as typeof output
        },
        'output.status.candidateOverflow is unsupported'
      ]
    ];
    for (const [patch, message] of cases) {
      expect(() => new GPUVariationalHyperbolicLCS({...props, ...patch})).toThrow(prefix + message);
    }
    expect(
      () =>
        new GPUVariationalHyperbolicLCS({
          ...props,
          output: {...output, validity: output.conditionMask}
        })
    ).toThrow(/variational-hyperbolic-lcs .*logical byte ranges must not overlap/);
    expect(
      () =>
        new GPUVariationalHyperbolicLCS({
          ...props,
          output: {...output, validity: props.validity!}
        })
    ).toThrow(/variational-hyperbolic-lcs .*logical byte ranges must not overlap/);
  });

  it('accepts disjoint imported status subviews across dispatches and rejects overlapping bindings', () => {
    const {graph, props} = createProps();
    const physical = graph.device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
    try {
      const handle = graph.importBuffer(
        {id: 'status-shared', byteLength: 260, usage: Buffer.STORAGE},
        physical
      );
      const count = graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 0});
      const converged = graph.createDataView(handle, {
        format: 'uint32',
        length: 1,
        byteOffset: 256
      });
      const output = {...props.output, status: {...props.output.status, count, converged}};
      const contributor = new GPUVariationalHyperbolicLCS({...props, output});
      expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
      expect(
        () =>
          new GPUVariationalHyperbolicLCS({
            ...props,
            output: {...output, status: {...output.status, converged: count}}
          })
      ).toThrow(/logical byte ranges must not overlap/);
      const requiredCount = graph.createDataView(handle, {
        format: 'uint32',
        length: 1,
        byteOffset: 4
      });
      expect(
        () =>
          new GPUVariationalHyperbolicLCS({
            ...props,
            output: {...output, status: {...output.status, requiredCount}}
          })
      ).toThrow(/aligned binding/);
    } finally {
      physical.destroy();
    }
  });

  it('estimates the command hierarchy on both sides of a packed block boundary', () => {
    const sizes = [256, 257].map(seedCount => {
      const {graph, props, pairs} = createProps();
      const contributor = new GPUVariationalHyperbolicLCS({
        ...props,
        seeds: pairs('sweep-seeds', seedCount)
      });
      const declared = contributor.getCommandNodes(graph).length;
      expect(declared).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      return {declared, estimated: contributor.estimatedCommandNodeCount};
    });
    expect(sizes[1].declared).toBeGreaterThan(sizes[0].declared);
    expect(sizes[1].estimated).toBeGreaterThan(sizes[0].estimated);
  });

  it('declares the named graph layout and refuses conflicting graph values', () => {
    const {props} = createProps();
    const named: GPUVariationalHyperbolicLCSOperationProps = {
      grid: props.grid,
      positions: 'input-endpoints',
      validity: 'input-validity',
      seeds: 'input-seeds',
      parameters: 'input-parameters',
      lineCapacity: 0,
      vertexCapacity: 0,
      output: {
        eigenvalues: 'eigenvalues',
        eigenvectors: 'eigenvectors',
        conditionMask: 'condition-mask',
        validity: 'condition-validity',
        lines: {
          positions: 'line-positions',
          offsets: 'line-offsets',
          sourceFeatureRows: 'seed-rows'
        },
        status: {
          count: 'line-count',
          requiredCount: 'required-line-count',
          overflow: 'overflow',
          vertexCount: 'vertex-count',
          requiredVertexCount: 'required-vertex-count',
          iterationCount: 'iterations',
          iterationLimitReached: 'limit',
          converged: 'converged',
          approximation: 'approximation',
          validity: 'settings-validity',
          complete: 'complete',
          unresolvedCount: 'unresolved-count'
        }
      }
    };
    const operation = new GPUVariationalHyperbolicLCSOperation(named);
    expect(operation.outputs['eigenvalues']).toMatchObject({format: 'float32x2', length: 81});
    expect(operation.outputs['linePositions']).toMatchObject({format: 'float32x2', length: 0});
    expect(operation.outputs['lineOffsets']).toMatchObject({format: 'uint32', length: 1});
    expect(operation.outputs['status.count']).toMatchObject({format: 'uint32', length: 1});
    expect(operation.outputs['status.complete']).toMatchObject({value: 'complete', length: 1});
    const optional = new GPUVariationalHyperbolicLCSOperation({
      ...named,
      output: {
        ...named.output,
        status: {
          ...named.output.status,
          complete: undefined,
          unresolvedCount: undefined
        }
      }
    });
    expect(optional.outputs['status.complete']).toBeUndefined();
    expect(optional.outputs['status.unresolvedCount']).toBeUndefined();
    expect(
      () => new GPUVariationalHyperbolicLCSOperation({...named, spatialContext: angularContext})
    ).toThrow(prefix + 'spatialContext frame units degree are angular');
    expect(
      () =>
        new GPUVariationalHyperbolicLCSOperation({
          ...named,
          output: {...named.output, validity: named.validity!}
        })
    ).toThrow(prefix + 'outputs.validity must name a graph value');
  });

  it('packs center origin, signed axes and controls in shader order', () => {
    const {grid, settings} = makeLCSFixture();
    expect(
      Array.from(
        getGPUVariationalHyperbolicLCSParameterValues(
          {
            ...settings,
            localOrigin: [10, 20],
            relativeEigenvalueGap: 0.125,
            normalGradientTolerance: 0.25,
            minimumNormalCurvature: 0.5
          },
          grid
        )
      )
    ).toEqual([-14, -16, 1, 0, 0, -1, -1, 0, 0.5, 0.125, 0.25, 0.5]);
    expect(() =>
      getGPUVariationalHyperbolicLCSParameterValues(settings, grid, new Float32Array(11))
    ).toThrow(prefix + 'destination must hold at least 12 float32 words');
    expect(() =>
      getGPUVariationalHyperbolicLCSParameterValues(settings, {
        ...grid,
        affine: [1, 1, 0, 1, 1 + 2 ** -23, 0]
      })
    ).toThrow(prefix + 'grid.affine determinant must agree');
    for (const stepLength of [0, Number.MIN_VALUE, 0.51, Infinity]) {
      expect(() => getGPUVariationalHyperbolicLCSParameterValues({stepLength}, grid)).toThrow(
        prefix + 'stepLength must be positive in float32 and at most 0.5'
      );
    }
    for (const [field, value] of [
      ['relativeEigenvalueGap', 1.1],
      ['normalGradientTolerance', -1],
      ['minimumNormalCurvature', NaN]
    ] as const) {
      expect(() =>
        getGPUVariationalHyperbolicLCSParameterValues({...settings, [field]: value}, grid)
      ).toThrow(prefix + field + ' must be a finite number in');
    }
  });

  it('captures shape and nested views before graph declaration', () => {
    const {graph, props, pairs, words} = createProps();
    const contributor = new GPUVariationalHyperbolicLCS(props);
    const originalCount = props.output.status.count;
    const originalVertices = props.output.lines.positions;
    props.grid.width = 21;
    props.maximumIterations = 19;
    props.output.status.count = words('new-count');
    props.output.lines.positions = pairs('new-vertices', 1);
    expect(contributor.props.output.status.count).toBe(originalCount);
    expect(contributor.props.output.lines.positions).toBe(originalVertices);
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    expect(sources.get('variational-hyperbolic-lcs-eigensystem')).toContain('WIDTH: u32 = 9u');
    expect(sources.get('variational-hyperbolic-lcs-trace')).toContain(
      'MAXIMUM_ITERATIONS: u32 = 2u'
    );
    expect(sources.get('variational-hyperbolic-lcs-trace')).toContain(
      'TRACE_WORD_STRIDE: u32 = 12u'
    );
    expect(sources.get('variational-hyperbolic-lcs-publish-vertices')).toContain(
      'VERTEX_CAPACITY: u32 = 20u'
    );
  });
});

describe('variational LCS binary64 reference', () => {
  it('recovers a known normal ridge and orders both branches through the seed', () => {
    const result = computeLCSReference(makeLCSFixture());
    // A unit centered difference of 3x - x³/32 at x=0 is 95/32. The other stretch is 1/2.
    expect(result.cells[40].smaller).toBeCloseTo(0.25, 12);
    expect(result.cells[40].larger).toBeCloseTo((95 / 32) ** 2, 12);
    expect(result.conditionMask[40]).toBe(1);
    expect(result.conditionMask[41]).toBe(0);
    expect(result.conditionValidity[39]).toBe(1);
    expect(result.conditionValidity[31]).toBe(1);
    expect(result.conditionValidity[13]).toBe(0);
    expect(result.lines.map(line => line.seedRow)).toEqual([0, 2]);
    expect(result.lines[0].points.map(point => point[1])).toEqual([-1, -0.5, 0, 0.5, 1]);
    expect(result.lines[1].points.map(point => point[1])).toEqual([0.5, 1, 1.5, 2]);
    expect(result.offsets).toEqual([0, 5, 9]);
    expect(result.status).toMatchObject({
      iterationCount: 2,
      iterationLimitReached: 1,
      converged: 0
    });
  });

  it('requires negative normal curvature, a finite mixed stencil and a distinct stretch direction', () => {
    const valley = computeLCSReference(makeLCSFixture('valley'));
    const sheared = computeLCSReference(makeLCSFixture('sheared'));
    const uniform = computeLCSReference(makeLCSFixture('uniform'));
    const contracting = computeLCSReference(makeLCSFixture('contracting'));
    expect(valley.conditionMask[40]).toBe(0);
    expect(uniform.cells[40].larger).toBeCloseTo(4, 12);
    expect(uniform.cells[40].tangent).toBeUndefined();
    expect(uniform.conditionMask[40]).toBe(0);
    expect(contracting.cells[40].larger).toBeCloseTo((111 / 128) ** 2, 12);
    expect(contracting.conditionMask[40]).toBe(0);
    // x changes by one along each grid axis. The inverse sends the world x normal to (2/3, 1/3).
    // Pixel Hessian diagonals are -9186/65536 and the mixed term is -9132/65536.
    const expectedCurvature = (5 * -9186 + 4 * -9132) / (9 * 65536);
    const curvatureWithoutMixedTerm = (5 * -9186) / (9 * 65536);
    expect(expectedCurvature).toBeLessThan(-0.11);
    expect(curvatureWithoutMixedTerm).toBeGreaterThan(-0.11);
    expect(sheared.conditionMask[40]).toBe(1);
    expect(sheared.lines[0].points.every(([x]) => Math.abs(x) < 1e-10)).toBe(true);
    const missing = makeLCSFixture();
    missing.validity[4] = 0;
    expect(computeLCSReference(missing).conditionValidity[22]).toBe(0);
  });

  it('admits a ridge with a nonzero tangential derivative', () => {
    const result = computeLCSReference(makeLCSFixture('tangential-gradient'));
    // At x=0 the large stretch is 95/32 + y/8. Along y the derivative of its square is 95/128.
    expect((result.cells[31].larger - result.cells[49].larger) / 2).toBeCloseTo(95 / 128, 12);
    expect(result.conditionMask[40]).toBe(1);
    expect(result.lines.map(line => line.seedRow)).toEqual([0, 2]);
  });

  it('rejects a collapsed map and the midpoint of an analytic axis exchange', () => {
    const singular = computeLCSReference(makeLCSSingularFixture());
    expect(singular.cells[40].smaller).toBe(0);
    expect(singular.cells[40].larger).toBeCloseTo((95 / 32) ** 2, 12);
    expect(singular.conditionMask[40]).toBe(0);
    expect(singular.status.count).toBe(0);
    const exchange = computeLCSReference(makeLCSAxisExchangeFixture());
    expect(exchange.cells[44].larger).toBeCloseTo((2 + 3 / 32) ** 2, 12);
    expect(exchange.cells[45].smaller).toBeCloseTo((2 - 3 / 32) ** 2, 12);
    expect(exchange.status.count).toBe(0);
  });

  it('separates a boundary seed from an exterior seed and a stall from a tiny representable step', () => {
    const boundary = computeLCSReference(makeLCSBoundaryFixture());
    expect(boundary.conditionMask[27]).toBe(1);
    expect(boundary.lines.map(line => line.seedRow)).toEqual([0]);
    const tiny = computeLCSReference(makeLCSTinyStepFixture());
    expect(tiny.status).toMatchObject({
      count: 1,
      iterationCount: 2,
      iterationLimitReached: 1,
      unresolvedCount: 0
    });
    const stalled = computeLCSReference(makeLCSTinyStepFixture(2 ** 20));
    expect(stalled.status).toMatchObject({
      count: 0,
      iterationCount: 0,
      converged: 0,
      complete: 0,
      unresolvedCount: 1
    });
  });

  it('keeps the smaller eigenvalue of an analytic high-stretch diagonal map', () => {
    const {cells} = computeLCSReference(makeLCSDiagonalFixture(2 ** 28));
    expect(Math.abs(cells[40].smaller - 1)).toBeLessThan(1e-12);
    expect(Math.abs(cells[40].larger / 2 ** 56 - 1)).toBeLessThan(1e-12);
  });

  it('reports zero budget and retains only whole lines that fit the seed-ordered prefix', () => {
    const fixture = makeLCSFixture();
    expect(computeLCSReference({...fixture, maximumIterations: 0}).status).toMatchObject({
      count: 0,
      requiredCount: 0,
      iterationCount: 0,
      iterationLimitReached: 1,
      converged: 0
    });
    expect(computeLCSReference(fixture, 5, 4).status).toMatchObject({
      count: 0,
      requiredCount: 2,
      overflow: 1,
      vertexCount: 0,
      requiredVertexCount: 9
    });
    expect(
      computeLCSReference({
        ...fixture,
        seeds: Float32Array.of(0, 0),
        maximumIterations: 4
      }).status
    ).toMatchObject({iterationCount: 4, iterationLimitReached: 0, converged: 1, complete: 1});
  });
});
