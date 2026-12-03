// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUTensorFieldStreetTracing,
  type GPUTensorFieldStreetTracingProps
} from '../../../src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing';
import {
  getGPUTensorFieldStreetTracingParameterValues,
  getGPUTensorStreetBasisValues,
  type GPUTensorStreetBasis
} from '../../../src/gpu-network/tensor-street-tracing/street-tracing-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  getStreetOutputs,
  withStreetFixtureSetup,
  type StreetFormat
} from './street-tracing-fixture';
import {computeStreetReference, GRID_SCENE} from './street-tracing-reference';

function makeContext() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let serial = 0;
  const view = <Format extends StreetFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, `${name}-${serial++}`, format, length);
  const props: GPUTensorFieldStreetTracingProps = {
    grid: {...GRID_SCENE.grid},
    parameters: view('parameters', 'float32', 12),
    basis: view('basis', 'float32', 8),
    seed: view('seed', 'uint32', 1),
    snapTolerance: view('snap-tolerance', 'float32', 1),
    seedColumns: 1,
    seedRows: 1,
    stepsPerDirection: 4,
    maximumIterations: 2,
    intersectionCapacity: 128,
    output: getStreetOutputs(view, 36, 2, 18)
  };
  return {graph, view, props};
}

describe('tensor-street-tracing construction', () => {
  it('packs affine and settings, double-angle grid bases and polynomial radial tags', () => {
    expect(
      Array.from(
        getGPUTensorFieldStreetTracingParameterValues(
          {...GRID_SCENE.settings, localOrigin: [2, 4]},
          GRID_SCENE.grid
        )
      )
    ).toEqual([1, 5, 2, 0, 0, -1, -2, 0, 0.375, 0.25, 1, 0]);
    expect(
      Array.from(
        getGPUTensorStreetBasisValues([
          {kind: 'grid', center: [2, -1], angle: 0, weight: 2, decay: 0.25},
          {kind: 'radial', center: [3, 4]}
        ])
      )
    ).toEqual([2, -1, 1, 0, 2, 0.25, 0, 0, 3, 4, 1, 0, 1, 0, 1, 0]);
    expect(() =>
      getGPUTensorStreetBasisValues([{kind: 'radial', center: [0, 0], decay: -1}])
    ).toThrow(/tensor-street-tracing elements\[0\]\.decay must be a finite number/);
    expect(() => getGPUTensorStreetBasisValues([], new Float32Array(0))).not.toThrow();
    expect(() => getGPUTensorStreetBasisValues(GRID_SCENE.elements!, new Float32Array(7))).toThrow(
      /tensor-street-tracing destination must hold at least 8 basis words/
    );
    const gridBasis = {kind: 'grid', center: [0, 0], angle: 0} as const;
    for (const [basis, name] of [
      [{...gridBasis, kind: 'unknown'}, 'kind'],
      [{...gridBasis, center: [1]}, 'center'],
      [{...gridBasis, center: [Infinity, 0]}, 'center\\[0\\]'],
      [{...gridBasis, center: [0, NaN]}, 'center\\[1\\]'],
      [{...gridBasis, weight: -1}, 'weight'],
      [{...gridBasis, angle: Infinity}, 'angle']
    ] as const) {
      expect(() =>
        getGPUTensorStreetBasisValues([basis as unknown as GPUTensorStreetBasis])
      ).toThrow(new RegExp(`^tensor-street-tracing elements\\[0\\]\\.${name} must`));
    }
    expect(() => getGPUTensorStreetBasisValues(Array(65).fill(gridBasis))).toThrow(
      /tensor-street-tracing elements length must be an integer in \[0, 64\]/
    );
    expect(() =>
      getGPUTensorFieldStreetTracingParameterValues(
        GRID_SCENE.settings,
        GRID_SCENE.grid,
        new Float32Array(11)
      )
    ).toThrow(/tensor-street-tracing destination must hold at least 12 float32 words/);
    expect(() =>
      getGPUTensorFieldStreetTracingParameterValues(
        {...GRID_SCENE.settings, stepLength: 0.75},
        GRID_SCENE.grid
      )
    ).toThrow(/tensor-street-tracing stepLength must be positive and at most 0.5/);
    for (const [name, setting] of [
      ['maximumSlope', {maximumSlope: -1}],
      ['terrainWeight', {terrainWeight: -1}],
      ['seedJitter', {seedJitter: 2}],
      ['separationDistance', {separationDistance: 0}]
    ] as const) {
      expect(() =>
        getGPUTensorFieldStreetTracingParameterValues(
          {...GRID_SCENE.settings, ...setting},
          GRID_SCENE.grid
        )
      ).toThrow(new RegExp(`tensor-street-tracing ${name} must`));
    }
  });

  it('refuses unsupported shapes, formats, contexts, bands and aliased destinations', () => {
    const {props, view} = makeContext();
    const height = {
      id: 'height',
      format: 'float32',
      storage: {kind: 'buffer', values: view('height', 'float32', 36)}
    } as const;
    const water = {
      id: 'water',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('water', 'uint32', 36)}
    } as const;
    const invalid: [Partial<GPUTensorFieldStreetTracingProps>, RegExp][] = [
      [{grid: {...props.grid, width: 0}}, /grid.width must be an integer in \[1, 4096\]/],
      [{grid: {...props.grid, height: 4097}}, /grid.height must be an integer in \[1, 4096\]/],
      [
        {grid: {...props.grid, width: 2048, height: 1024}},
        /grid.width \* grid.height must be at most 1048576/
      ],
      [{grid: {...props.grid, affine: [1, 1, 0, 1, 1, 0]}}, /grid.affine must be invertible/],
      [
        {grid: {...props.grid, affine: [1, 0, 0, 0, 0.000001, 0]}},
        /grid.affine must have absolute float32 determinant/
      ],
      [
        {grid: {...props.grid, affine: [1e12, 0, 0, 0, -1e12, 0]}},
        /grid.affine local coordinate bound must be at most/
      ],
      [{cellSizeMode: 'geographic'}, /cellSizeMode must be uniform/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        /does not support longitude-latitude/
      ],
      [{seedColumns: 0}, /seedColumns must be an integer in \[1, 4096\]/],
      [{seedRows: 0}, /seedRows must be an integer in \[1, 4096\]/],
      [{seedColumns: 128, seedRows: 128}, /seedColumns \* seedRows must be at most 4096/],
      [{stepsPerDirection: 129}, /stepsPerDirection must be an integer in \[1, 128\]/],
      [{maximumIterations: -1}, /maximumIterations must be an integer in \[0, 128\]/],
      [{intersectionCapacity: 262145}, /intersectionCapacity must be an integer in \[1, 262144\]/],
      [{basis: undefined}, /basis or elevation must supply a tensor field/],
      [
        {basis: view('bad-basis', 'float32', 7)},
        /basis row count.*must be an integer in \[1, 64\]/
      ],
      [{parameters: view('bad-parameters', 'float32', 11)}, /parameters must have 12 rows/],
      [{seed: view('bad-seed', 'uint32', 2)}, /seed must have 1 rows/],
      [{snapTolerance: view('bad-tolerance', 'float32', 2)}, /snapTolerance must have 1 rows/],
      [
        {
          elevation: {
            id: 'height',
            format: 'float32',
            storage: {kind: 'buffer', values: view('short', 'float32', 35)}
          }
        },
        /elevation.storage.values must have 36 rows/
      ],
      [
        {elevation: {...height, validity: view('short-validity', 'uint32', 35)}},
        /elevation.validity must have 36 rows/
      ],
      [{elevation: {...height, scale: Infinity}}, /elevation.scale must be a finite number/],
      [{elevation: {...height, offset: Infinity}}, /elevation.offset must be a finite number/],
      [
        {elevation: {...height, noDataValue: Infinity}},
        /elevation.noDataValue must be a finite number/
      ],
      [{waterMask: {...water, scale: 2}}, /waterMask scale and offset must be 1 and 0/],
      [{waterMask: {...water, noDataValue: -1}}, /waterMask.noDataValue must be an integer in/],
      [{waterMask: height as unknown as typeof water}, /waterMask must be a uint32 buffer band/],
      [
        {
          output: {
            ...props.output,
            lines: {...props.output.lines, ids: view('extra-line', 'uint32', 3)}
          }
        },
        /output.lines.ids length must be an integer in \[1, 2\]/
      ],
      [
        {output: {...props.output, lineOffsets: view('bad-offsets', 'uint32', 2)}},
        /output.lineOffsets must have 3 rows/
      ],
      [
        {output: {...props.output, positions: view('short-positions', 'float32x2', 1)}},
        /output.positions length must be an integer in \[2, 18\]/
      ],
      [
        {output: {...props.output, eigenvectors: view('short-field', 'float32x4', 35)}},
        /output.eigenvectors must have 36 rows/
      ],
      [
        {
          output: {
            ...props.output,
            status: Object.assign(
              {...props.output.status},
              {invalidCount: view('extra-status', 'uint32', 1)}
            )
          }
        },
        /output.status.invalidCount must name a supported tracing status/
      ],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, complete: view('long-status', 'uint32', 2)}
          }
        },
        /output.status.complete must have 1 rows/
      ],
      [
        {output: {...props.output, positionCount: props.seed}},
        /outputs must not share buffers with inputs/
      ],
      [
        {output: {...props.output, positionCount: props.output.status.validity}},
        /output.status.validity must use a separate buffer from output.positionCount/
      ]
    ];
    for (const [override, message] of invalid) {
      expect(() => new GPUTensorFieldStreetTracing({...props, ...override})).toThrow(
        new RegExp(`^tensor-street-tracing ${message.source}`)
      );
    }
    const mistyped = view('wrong-format', 'uint32', 12) as unknown as typeof props.parameters;
    expect(() => new GPUTensorFieldStreetTracing({...props, parameters: mistyped})).toThrow(
      /^tensor-street-tracing parameters must be packed, uint32-aligned float32 GPU data/
    );
  });

  it('rejects views from another graph on declaration', () => {
    const {props} = makeContext();
    const {graph} = makeContext();
    expect(() => new GPUTensorFieldStreetTracing(props).getCommandNodes(graph)).toThrow(
      /^tensor-street-tracing views must belong to the target graph/
    );
  });

  it('requires a nearby local origin when packed coordinates would erase spacing', () => {
    const grid = {
      width: 8,
      height: 4,
      affine: [1, 0, 0, 0, 1 / 32, 4000000],
      pixelInterpretation: 'area'
    } as const;
    const settings = {stepLength: 1 / 64, separationDistance: 0.01, seedJitter: 0};
    expect(Math.fround(4000000 + 1 / 32)).toBe(Math.fround(4000000 + 3 / 32));
    expect(() => getGPUTensorFieldStreetTracingParameterValues(settings, grid)).toThrow(
      /^tensor-street-tracing localOrigin must bound float32 coordinate error.*separationDistance/
    );
    expect(
      getGPUTensorFieldStreetTracingParameterValues(
        {...settings, localOrigin: [0, 4000000]},
        grid
      )[1]
    ).toBe(0);
  });

  it('refuses geometry.sourceIds and captures getter-backed noding descriptors once', () => {
    const {props, view} = makeContext();
    const {network} = props.output;
    const unexpected = {...network.pieces.geometry, sourceIds: view('unexpected', 'uint32', 48)};
    expect(
      () =>
        new GPUTensorFieldStreetTracing({
          ...props,
          output: {
            ...props.output,
            network: {...network, pieces: {...network.pieces, geometry: unexpected}}
          }
        })
    ).toThrow(/^tensor-street-tracing output.network.pieces.geometry.sourceIds.*sourceFeatureIds/);

    const pieces = network.pieces;
    const pieceStatus = pieces.status;
    const nodes = network.nodes;
    const nodeStatus = nodes.status;
    const status = network.status;
    const reads: string[] = [];
    const accessorNetwork = {
      ...network,
      get pieces() {
        reads.push('pieces');
        return {
          ...pieces,
          get status() {
            reads.push('piece status');
            return pieceStatus;
          }
        };
      },
      get nodes() {
        reads.push('nodes');
        return {
          ...nodes,
          get status() {
            reads.push('node status');
            return nodeStatus;
          }
        };
      },
      get status() {
        reads.push('network status');
        return status;
      }
    };
    const contributor = new GPUTensorFieldStreetTracing({
      ...props,
      output: {...props.output, network: accessorNetwork}
    });
    expect(reads.sort()).toEqual([
      'network status',
      'node status',
      'nodes',
      'piece status',
      'pieces'
    ]);
    expect(contributor.outputTopology.pieces.status.count).toBe(pieceStatus.count);
    expect(contributor.outputTopology.nodes.status.count).toBe(nodeStatus.count);
    expect(contributor.outputTopology.status?.overflow).toBe(status.overflow);
  });

  it('releases fixture buffers on setup failure and retains them on success', () => {
    const destroyed: string[] = [];
    const buffers = new Map<string, {destroy(): void}>();
    const failure = new Error('injected compilation failure');
    expect(() =>
      withStreetFixtureSetup(buffers, () => {
        buffers.set('parameters', {
          destroy() {
            destroyed.push('parameters');
          }
        });
        buffers.set('positions', {
          destroy() {
            destroyed.push('positions');
          }
        });
        throw failure;
      })
    ).toThrow(failure);
    expect(destroyed).toEqual(['parameters', 'positions']);
    buffers.clear();
    expect(
      withStreetFixtureSetup(buffers, () => {
        buffers.set('retained', {
          destroy() {
            destroyed.push('retained');
          }
        });
        return 'ready';
      })
    ).toBe('ready');
    expect(destroyed).toEqual(['parameters', 'positions']);
  });

  it('captures nested descriptors and declares bounded indirect arbitration', () => {
    const {props, graph, view} = makeContext();
    recordWGSLKernelNodes(graph);
    const positions = props.output.positions;
    const nodesStatus = props.output.network.nodes.status;
    const contributor = new GPUTensorFieldStreetTracing(props);
    props.grid.width = 999;
    props.stepsPerDirection = 99;
    props.maximumIterations = 32;
    props.output.positions = view('replaced', 'float32x2', 100);
    props.output.network.nodes.status = {count: view('replaced-count', 'uint32', 1)};
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.props.output.positions).toBe(positions);
    expect(contributor.outputTopology.nodes.status.count).toBe(nodesStatus.count);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(getWGSLKernelNodeRecord(graph, 'tensor-street-tracing-trace-seeds')?.source).toContain(
      'const STEPS_PER_DIRECTION: u32 = 4u'
    );
    expect(getWGSLKernelNodeRecord(graph, 'tensor-street-tracing-tensor-field')?.source).toContain(
      'const WIDTH: u32 = 6u'
    );
    const eigenvectors = getWGSLKernelNodeRecord(
      graph,
      'tensor-street-tracing-eigenvectors'
    )?.source;
    expect(eigenvectors).toContain('fn getNaN()');
    expect(eigenvectors).toContain('vec4f(getNaN())');
    expect(eigenvectors).not.toContain('bitcast<f32>(NAN_VALUE_BITS)');
    const claim = getWGSLKernelNodeRecord(graph, 'tensor-street-tracing-claim-1');
    expect(claim?.indirect).toBe(true);
    expect(claim?.source).toContain('atomicMax(&claims');
    expect(getWGSLKernelNodeRecord(graph, 'tensor-street-tracing-claim-2')).toBeUndefined();
  });
});

describe('independent street oracle', () => {
  it('traces straight orthogonal lines using signed physical cell lengths', () => {
    const {streets} = computeStreetReference(GRID_SCENE);
    expect(streets.map(street => street.id)).toEqual([0, 1]);
    expect(streets.map(street => street.points[4])).toEqual([
      [9, 6],
      [9, 6]
    ]);
    expect(streets.map(street => [street.points[0], street.points[8]])).toEqual([
      [
        [7.5, 6],
        [10.5, 6]
      ],
      [
        [9, 4.5],
        [9, 7.5]
      ]
    ]);
  });

  it('rejects the radial singularity and orients contours perpendicular to a height ramp', () => {
    const radial = computeStreetReference({
      ...GRID_SCENE,
      grid: {width: 5, height: 5, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
      elements: [{kind: 'radial', center: [2.5, 2.5], decay: 0.25}]
    });
    expect(radial.streets).toEqual([]);
    expect(radial.eigenvectors[12]).toEqual([undefined, undefined]);
    // East of the radial center the major eigenvector is vertical.
    expect(Math.abs(radial.eigenvectors[13]![0]![1])).toBeCloseTo(1);
    const ramp = Float32Array.from(
      {length: 36},
      (_, index) => 2 * (index % 6) + 3 * Math.floor(index / 6)
    );
    const terrain = {...GRID_SCENE, elements: undefined, elevations: ramp};
    const steep = computeStreetReference({
      ...terrain,
      settings: {...terrain.settings, maximumSlope: 2, terrainWeight: 1}
    });
    expect(steep.streets).toEqual([]);
    const traversable = computeStreetReference({
      ...terrain,
      settings: {...terrain.settings, maximumSlope: 4, terrainWeight: 1}
    });
    const major = traversable.eigenvectors[14]![0]!;
    expect(major[0] - 3 * major[1]).toBeCloseTo(0);
    expect(Math.hypot(...major)).toBeCloseTo(1);
  });

  it('cancels the four analytic tensor samples around an interstitial radial center', () => {
    const result = computeStreetReference({
      ...GRID_SCENE,
      grid: {width: 6, height: 6, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
      elements: [{kind: 'radial', center: [3, 3]}]
    });
    expect(result.candidateCount).toBe(0);
    expect(result.streets).toEqual([]);
  });

  it('retains only one line per family when every candidate reserves the same bins', () => {
    const scene = {
      ...GRID_SCENE,
      seedRows: 2,
      settings: {...GRID_SCENE.settings, separationDistance: 4}
    };
    const result = computeStreetReference(scene);
    expect(result.candidateCount).toBe(4);
    expect(result.streets).toHaveLength(2);
    expect(result.streets[0].id % 2).toBe(0);
    expect(result.streets[1].id).toBe(result.streets[0].id + 1);
  });
});
