// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSinkhornDivergence} from '../../../src/gpu-spatial-analysis/optimal-transport/index';
import {
  GPUTransportMorph,
  type GPUTransportMorphPointInput,
  type GPUTransportMorphProps,
  type GPUTransportMorphRasterInput
} from '../../../src/gpu-spatial-analysis/transport-morph/gpu-transport-morph';
import {
  getGPUTransportMorphParameterValues,
  interpolateTransportMorphProjection,
  projectTransportMorphRow
} from '../../../src/gpu-spatial-analysis/transport-morph/transport-morph-parameters';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {coupleQuantiles, morphReference, rasterDensityReference} from './transport-morph-reference';
import {makeMorphOutput, type MorphTestFormat} from './transport-morph-test-views';

function withGraph(run: (graph: GPUCommandGraph) => void) {
  const device = createNullWebGPUDevice();
  try {
    run(new GPUCommandGraph(device));
  } finally {
    device.destroy();
  }
}

function makeViewFactory(graph: GPUCommandGraph) {
  let index = 0;
  return <Format extends MorphTestFormat>(
    name: string,
    format: Format,
    length: number
  ): GraphDataView<Format> => createTransientView(graph, `${name}-${index++}`, format, length);
}

function makePointProps(graph: GPUCommandGraph) {
  const view = makeViewFactory(graph);
  const input: GPUTransportMorphPointInput = {
    kind: 'points',
    source: {positions: view('source', 'float32x2', 2), mass: view('source-mass', 'float32', 2)},
    target: {positions: view('target', 'float32x2', 3), mass: view('target-mass', 'float32', 3)},
    plan: {kind: 'dense', values: view('coupling', 'float32', 6)}
  };
  const props = {
    id: 'morph-check',
    input,
    parameters: view('parameters', 'float32', 2),
    output: makeMorphOutput(view, 3, 2)
  };
  return {props, view};
}

function makeRasterProps(graph: GPUCommandGraph, width = 2, height = 2) {
  const view = makeViewFactory(graph);
  const grid = makeGPURasterMetadata({width, height});
  const cellCount = width * height;
  const input: GPUTransportMorphRasterInput = {
    kind: 'sinkhorn-grid',
    grid,
    source: makeGPURasterBand(view('source-logs', 'float32', cellCount), grid),
    target: makeGPURasterBand(view('target-logs', 'float32', cellCount), grid),
    sourcePotential: view('source-potential', 'float32', cellCount),
    targetPotential: view('target-potential', 'float32', cellCount),
    epsilon: view('epsilon', 'float32', 1),
    sinkhornParameters: view('sinkhorn-parameters', 'float32', 6)
  };
  return {
    props: {
      id: 'raster-check',
      input,
      parameters: view('parameters', 'float32', 8),
      output: makeMorphOutput(view, 8, cellCount, true)
    },
    view
  };
}

it('splits an uneven quantile interval and preserves endpoint marginals through gaps', () => {
  const source = [
    [0, 0],
    [2, 0],
    [4, 0]
  ] as const;
  const target = [
    [-7, 0],
    [10, 0],
    [14, 0],
    [20, 0]
  ] as const;
  const pairs = coupleQuantiles([0, 0.625, 0.375], [0, 0.25, 0.375, 0.375]);
  expect(pairs).toEqual([
    {sourceRow: 1, targetRow: 1, mass: 0.25},
    {sourceRow: 1, targetRow: 2, mass: 0.375},
    {sourceRow: 2, targetRow: 3, mass: 0.375}
  ]);
  const half = morphReference(source, target, pairs, 0.5);
  expect(half.atoms.map(atom => atom.position)).toEqual([
    [6, 0],
    [8, 0],
    [12, 0]
  ]);
  expect(half.barycentric[0]).toEqual([NaN, NaN]);
  expect(half.barycentric[1][0]).toBeCloseTo(12.4, 12);
  expect(half.rowMass).toEqual([0, 0.625, 0.375]);
  expect(half.columnMass).toEqual([0, 0.25, 0.375, 0.375]);
});

it('uses fractional cell-center weights and divides by physical cell area', () => {
  const atoms = morphReference(
    [[0, 0]],
    [
      [0, 0],
      [1, 1]
    ],
    [
      {sourceRow: 0, targetRow: 0, mass: 0.25},
      {sourceRow: 0, targetRow: 1, mass: 0.75}
    ],
    0.5
  ).atoms;
  expect(rasterDensityReference(2, 2, 8, atoms)).toEqual([
    0.0546875, 0.0234375, 0.0234375, 0.0234375
  ]);
});

it('packs time and the unchanged raster affine and interpolates an aligned projected vertex', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 2, origin: [100, 200], cellSize: [2, 3]});
  const destination = new Float32Array(9).fill(7);
  expect(
    getGPUTransportMorphParameterValues({time: 0.25, massTolerance: 0.125, grid}, destination)
  ).toBe(destination);
  expect([...destination]).toEqual([0.25, 0.125, 2, 0, 100, 0, -3, 200, 7]);
  expect(interpolateTransportMorphProjection([1, -2], [5, 6], 0.25)).toEqual([2, 0]);
  // Display coordinates are x squared. Averaging after projection gives 2 instead of 1.
  const projectedTargets = [
    [0, 0],
    [100, 0],
    [4, 0]
  ] as const;
  expect(
    projectTransportMorphRow(
      [0, 0],
      projectedTargets,
      Uint32Array.of(2, 0),
      Float32Array.of(3, 3),
      1
    )
  ).toEqual([2, 0]);
  expect(projectTransportMorphRow([0, 0], projectedTargets, [2, 0], [3, 3], 0.5)).toEqual([1, 0]);
  expect(projectTransportMorphRow([0, 0], projectedTargets, [1], [0], 1)).toBeUndefined();
  for (const time of [-0.01, 1.01, NaN]) {
    expect(() => getGPUTransportMorphParameterValues({time})).toThrow(
      /^GPUTransportMorph time must be in \[0, 1\]/
    );
  }
  expect(() => getGPUTransportMorphParameterValues({time: 0, massTolerance: -1})).toThrow(
    /^GPUTransportMorph massTolerance must be non-negative and finite in float32/
  );
  expect(() => getGPUTransportMorphParameterValues({time: 0, grid}, new Float32Array(7))).toThrow(
    /^GPUTransportMorph parameter destination must hold at least 8 float32 values/
  );
});

it('refuses unsupported point layouts, capacities, aliased ports, and unwritten status at construction', () => {
  withGraph(graph => {
    const {props, view} = makePointProps(graph);
    const {input, output} = props;
    const oversizedSupport = {
      positions: view('large', 'float32x2', 2048),
      mass: view('large-mass', 'float32', 2048)
    };
    const cases: [Partial<GPUTransportMorphProps>, RegExp][] = [
      [
        {input: {...input, kind: 'grid'} as unknown as GPUTransportMorphRasterInput},
        /^morph-check input.kind must be points or sinkhorn-grid/
      ],
      [
        {
          input: {
            ...input,
            plan: {kind: 'missing'} as unknown as GPUTransportMorphPointInput['plan']
          }
        },
        /^morph-check input.plan.kind must be dense or quantile/
      ],
      [
        {input: {...input, plan: undefined} as unknown as GPUTransportMorphPointInput},
        /^morph-check input.plan must supply a dense or quantile plan/
      ],
      [
        {input: {...input, source: 'missing'} as unknown as GPUTransportMorphPointInput},
        /^morph-check input.source must supply positions and mass views/
      ],
      [
        {
          input: {
            ...input,
            source: {mass: input.source.mass}
          } as unknown as GPUTransportMorphPointInput
        },
        /^morph-check input.source.positions must be one packed view/
      ],
      [
        {parameters: view('short-parameters', 'float32', 1)},
        /^morph-check parameters must hold at least 2/
      ],
      [
        {input: {...input, source: {...input.source, mass: view('short-mass', 'float32', 1)}}},
        /^morph-check input.source.mass must have 2 rows/
      ],
      [
        {input: {...input, source: {...input.source, positions: view('empty', 'float32x2', 0)}}},
        /^morph-check input.source.positions length must be an integer in \[1, 65536\]/
      ],
      [
        {
          input: {
            ...input,
            target: {...input.target, positions: view('oversized', 'float32x2', 65_537)}
          }
        },
        /^morph-check input.target.positions length must be an integer in \[1, 65536\]/
      ],
      [
        {input: {...input, plan: {kind: 'dense', values: view('short-matrix', 'float32', 5)}}},
        /^morph-check input.plan.values must have 6 rows/
      ],
      [
        {input: {...input, source: oversizedSupport, target: oversizedSupport}},
        /^morph-check input.plan.values pair count.*1048576/
      ],
      [
        {output: {...output, mass: view('long-atoms', 'float32', 7)}},
        /^morph-check output.mass length must be an integer in \[1, 6\]/
      ],
      [
        {output: {...output, targetRows: view('short-indices', 'uint32', 2)}},
        /^morph-check output.targetRows must have 3 rows/
      ],
      [
        {output: {...output, validity: output.status.complete}},
        /^morph-check output.validity must have 2 rows/
      ],
      [
        {output: {...output, positions: input.target.positions}},
        /^morph-check outputs must not share buffers with inputs/
      ],
      [
        {output: {...output, targetRows: output.sourceRows}},
        /^morph-check .*sourceRows.*targetRows.*overlap/
      ],
      [
        {output: {...output, raster: {density: output.mass, validity: output.validity}}},
        /^morph-check output.raster requires sinkhorn-grid input/
      ],
      [
        {
          output: {
            ...output,
            status: Object.assign({...output.status}, {unresolvedCount: output.status.count})
          }
        },
        /^morph-check .*output.status.unresolvedCount/
      ]
    ];
    for (const [override, message] of cases) {
      expect(() => new GPUTransportMorph({...props, ...override})).toThrow(message);
    }
  });
});

it('refuses malformed raster contracts and unsupported coordinate space', () => {
  withGraph(graph => {
    const {props, view} = makeRasterProps(graph);
    const {input, output} = props;
    const cases: [Partial<GPUTransportMorphProps>, RegExp][] = [
      [
        {parameters: view('short-parameters', 'float32', 7)},
        /^raster-check parameters must hold at least 8/
      ],
      [
        {input: {...input, grid: {...input.grid, width: 0}}},
        /^raster-check grid dimensions must be positive integers/
      ],
      [
        {input: {...input, grid: {...input.grid, affine: [1, 0.5, 0, 0, 1, 0]}}},
        /^raster-check grid.affine must have orthogonal pixel axes/
      ],
      [
        {input: {...input, grid: {...input.grid, affine: [1e-16, 0, 0, 0, 1e-16, 0]}}},
        /^raster-check grid.affine must encode finite cell area of at least 1e-30/
      ],
      [
        {input: {...input, grid: {...input.grid, affine: [1, 0, 2e18, 0, 1, 0]}}},
        /^raster-check grid.affine coordinate magnitude must be at most/
      ],
      [
        {input: {...input, grid: {...input.grid, width: 33, height: 33}}},
        /^raster-check input.grid Cartesian pair count.*1048576/
      ],
      [
        {input: {...input, transportRadius: -1}},
        /^raster-check input.transportRadius must be an integer/
      ],
      [
        {input: {...input, source: {...input.source, scale: 2}}},
        /^raster-check input.source log-mass band must have scale 1 and offset 0/
      ],
      [
        {
          input: {
            ...input,
            source: {...input.source, storage: undefined}
          } as unknown as GPUTransportMorphRasterInput
        },
        /^raster-check input.source.storage must provide a packed float32 view/
      ],
      [
        {input: {...input, sourcePotential: view('short-potential', 'float32', 3)}},
        /^raster-check input.sourcePotential must have 4 rows/
      ],
      [
        {input: {...input, epsilon: view('wide-epsilon', 'float32', 2)}},
        /^raster-check input.epsilon must have 1 rows/
      ],
      [
        {input: {...input, sinkhornParameters: view('short-sinkhorn-parameters', 'float32', 1)}},
        /^raster-check input.sinkhornParameters must hold at least 2/
      ],
      [
        {output: {...output, raster: undefined}},
        /^raster-check output.raster is required for sinkhorn-grid/
      ],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /^raster-check .*longitude-latitude/
      ]
    ];
    for (const [override, message] of cases) {
      expect(() => new GPUTransportMorph({...props, ...override})).toThrow(message);
    }
  });
});

it('snapshots original source and destination bindings on every graph route', () => {
  for (const kind of ['quantile', 'dense', 'sinkhorn-grid'] as const) {
    withGraph(graph => {
      const props: GPUTransportMorphProps =
        kind === 'sinkhorn-grid' ? makeRasterProps(graph).props : makePointProps(graph).props;
      if (kind === 'quantile' && props.input.kind === 'points') props.input.plan = {kind};
      const originalSource =
        props.input.kind === 'points'
          ? props.input.source.positions
          : props.input.source.storage.values;
      const prepareKernel =
        props.input.kind === 'points' ? 'prepare-source-points' : 'prepare-source-grid';
      const bindingName = props.input.kind === 'points' ? 'inputPositions' : 'inputLogarithms';
      const contributor = new GPUTransportMorph(props);
      const destination = props.output.status.complete;
      props.output.status.complete = props.output.status.count;
      props.input.source = props.input.target as typeof props.input.source;
      recordWGSLKernelNodes(graph);
      const nodes = contributor.getCommandNodes(graph);
      expect(contributor.output.status.complete).toBe(destination);
      const prepare = getWGSLKernelNodeRecord(graph, `${contributor.id}-${prepareKernel}`);
      expect(prepare?.bindings.find(binding => binding.name === bindingName)?.view).toBe(
        originalSource
      );
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const sources = getGPUCommandNodeKernelSources(nodes).filter(
        kernel => kernel.operation === 'GPUTransportMorph'
      );
      expect(sources.length).toBeGreaterThan(5);
      for (const kernel of sources)
        expect(getStorageBindingCount(kernel.source)).toBeLessThanOrEqual(8);
      const shader = sources.map(kernel => kernel.source).join('\n');
      expect(shader).toContain('massBalanced[massBalancedOffset]');
      expect(shader).toContain('required[requiredOffset] <= CAPACITY');
      if (kind === 'quantile') {
        expect(shader).toContain('upperBoundSourceEnds');
        expect(shader).toContain('subtractUint64(finish, start)');
        expect(shader).toContain('targetRow = index - SOURCE_COUNT + 1u');
      } else if (kind === 'sinkhorn-grid') {
        expect(shader).toContain('potentialResidual / regularization + (sourceLog + targetLog)');
        expect(shader).toContain('index / 4u');
      }
    });
  }
});

it('reads each discriminator once, even when the getter changes', () => {
  withGraph(graph => {
    const {props} = makePointProps(graph);
    let inputReads = 0;
    let planReads = 0;
    Object.defineProperty(props.input, 'kind', {
      get: () => (++inputReads === 1 ? 'points' : 'sinkhorn-grid')
    });
    Object.defineProperty(props.input.plan, 'kind', {
      get: () => (++planReads === 1 ? 'dense' : 'quantile')
    });
    const morph = new GPUTransportMorph(props);
    expect(morph.props.input.kind).toBe('points');
    if (morph.props.input.kind === 'points') expect(morph.props.input.plan.kind).toBe('dense');
    expect(morph.maximumPairCount).toBe(6);
    expect([inputReads, planReads]).toEqual([1, 1]);
  });
});

it('bounds command counts for fixed shapes that use radix sorts and hierarchical scans', () => {
  for (const kind of ['quantile', 'dense', 'sinkhorn-grid'] as const) {
    withGraph(graph => {
      const points = makePointProps(graph);
      const count = kind === 'quantile' ? 65_536 : 1024;
      const makeSupport = (name: string) => ({
        positions: points.view(name, 'float32x2', count),
        mass: points.view(`${name}-mass`, 'float32', count)
      });
      const props: GPUTransportMorphProps =
        kind === 'sinkhorn-grid'
          ? makeRasterProps(graph, 32, 32).props
          : {
              ...points.props,
              input: {
                kind: 'points',
                source: makeSupport('large-source'),
                target: makeSupport('large-target'),
                plan:
                  kind === 'quantile'
                    ? {kind}
                    : {kind, values: points.view('large-plan', 'float32', count * count)}
              },
              output: makeMorphOutput(points.view, 8, count)
            };
      const morph = new GPUTransportMorph(props);
      const nodes = morph.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(morph.estimatedCommandNodeCount);
      expect(nodes.some(node => node.id.includes('-radix-digit-'))).toBe(true);
      expect(nodes.some(node => node.id.includes('-level-1-scan'))).toBe(true);
    });
  }
});

it('checks the optional Sinkhorn destinations and budgets their extra publication pass', () => {
  withGraph(graph => {
    const view = makeViewFactory(graph);
    const grid = makeGPURasterMetadata({width: 2, height: 1});
    const source = view('solver-source', 'float32', 2);
    const crossPlan = {
      sourceLogMass: view('logs-source', 'float32', 2),
      targetLogMass: view('logs-target', 'float32', 2),
      sourcePotential: view('potential-source', 'float32', 2),
      targetPotential: view('potential-target', 'float32', 2),
      epsilon: view('live-epsilon', 'float32', 1)
    };
    const props = {
      grid,
      source,
      target: view('solver-target', 'float32', 2),
      parameters: view('solver-parameters', 'float32', 6),
      maximumIterations: 1,
      output: {divergence: view('divergence', 'float32', 1), crossPlan}
    };
    expect(
      () =>
        new GPUSinkhornDivergence({
          ...props,
          output: {
            ...props.output,
            crossPlan: {...crossPlan, epsilon: crossPlan.sourcePotential}
          }
        })
    ).toThrow(/^sinkhorn-divergence output.crossPlan.epsilon must have 1 rows/);
    expect(
      () =>
        new GPUSinkhornDivergence({
          ...props,
          output: {
            ...props.output,
            crossPlan: {...crossPlan, sourceLogMass: source}
          }
        })
    ).toThrow(/^sinkhorn-divergence outputs must not share buffers with inputs/);
    const solver = new GPUSinkhornDivergence(props);
    const original = crossPlan.sourceLogMass;
    crossPlan.sourceLogMass = source;
    expect(solver.output.crossPlan?.sourceLogMass).toBe(original);
    const nodes = solver.getCommandNodes(graph);
    expect(nodes.length).toBe(solver.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toContain('sinkhorn-divergence-publish-cross-plan');
  });
});
