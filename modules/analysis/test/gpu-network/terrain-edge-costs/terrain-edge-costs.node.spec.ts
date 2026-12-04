// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUTerrainEdgeCosts,
  type GPUTerrainEdgeCostsProps
} from '../../../src/gpu-network/terrain-edge-costs/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  declareTerrainEdgeCostsOutputs,
  GRID,
  RAMP_LINES,
  RAMP_RINGS,
  sampleRamp
} from './terrain-edge-cost-fixtures';
import {getTerrainEdgeCostsReference} from './terrain-edge-cost-reference';

function makeProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const allocate = <Format extends 'float32' | 'uint32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUTerrainEdgeCostsProps = {
    id: 'ramp',
    positions: allocate('input-positions', 'float32x2', 4),
    lineOffsets: allocate('input-line-offsets', 'uint32', 3),
    grid: GRID,
    elevation: {
      id: 'height',
      format: 'float32',
      validity: allocate('input-band-validity', 'uint32', 15),
      storage: {kind: 'buffer', values: allocate('input-band', 'float32', 15)}
    },
    segmentizeParameters: allocate('segmentize-parameters', 'float32', 4),
    samplingParameters: allocate('sampling-parameters', 'float32', 12),
    output: declareTerrainEdgeCostsOutputs(allocate, 2, 12)
  };
  return {graph, props, allocate};
}

it('refuses incompatible input layouts, metric declarations and shape controls at construction', () => {
  const {props, allocate} = makeProps();
  const overrides: Array<[Partial<GPUTerrainEdgeCostsProps>, RegExp]> = [
    [
      {positions: allocate('wrong-position-format', 'float32', 8) as never},
      /^ramp positions must be packed/
    ],
    [{positions: allocate('no-positions', 'float32x2', 0)}, /^ramp positions.length must/],
    [{lineOffsets: allocate('offsets-without-part', 'uint32', 1)}, /^ramp lineOffsets.length must/],
    [
      {sourceFeatureRows: allocate('source-map-short', 'uint32', 1)},
      /^ramp sourceFeatureRows must have 2 rows/
    ],
    [{closedLines: 1 as never}, /^ramp closedLines must be a boolean/],
    [{maximumPieceCount: 0}, /^ramp maximumPieceCount must/],
    [{maximumPieceCount: 2 ** 24 + 1}, /^ramp maximumPieceCount must/],
    [
      {segmentizeParameters: allocate('short-spacing', 'float32', 3)},
      /^ramp segmentizeParameters must hold at least 4/
    ],
    [
      {samplingParameters: allocate('short-sampling', 'float32', 11)},
      /^ramp samplingParameters must hold at least 12/
    ],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'}},
      /^ramp spatialContext.units must be meters/
    ],
    [
      {
        spatialContext: {
          coordinateSpace: 'longitude-latitude',
          metric: 'great-circle',
          units: 'meters'
        }
      },
      /^ramp does not support longitude-latitude coordinates/
    ],
    [{grid: {...GRID, affine: [1, 0.25, 0, 0, -1, 3]}}, /^ramp grid.affine must be axis-aligned/],
    [
      {grid: {...GRID, affine: [1, 0, 0, 0, 2 ** -140, 3]}},
      /^ramp grid.affine.*finite float32 steps and reciprocals/
    ],
    [{grid: undefined as never}, /^ramp grid must provide a raster affine/],
    [{elevation: undefined as never}, /^ramp elevation must be a raster band/],
    [{output: undefined as never}, /^ramp output must provide caller-owned views/]
  ];
  for (const [override, message] of overrides) {
    expect(() => new GPUTerrainEdgeCosts({...props, ...override})).toThrow(message);
  }
});

it('requires declared horizontal metre units for the same numeric raster affine', () => {
  const {props} = makeProps();
  const affine = [0.01, 0, 0, 0, -0.01, 0.03] as const;
  const construct = (coordinateReferenceSystem: typeof props.grid.coordinateReferenceSystem) =>
    new GPUTerrainEdgeCosts({
      ...props,
      grid: {...props.grid, affine, coordinateReferenceSystem}
    });
  const projectedAxes = (name: string, conversionFactor: number) => {
    const unit = {type: 'LinearUnit', name, conversion_factor: conversionFactor};
    return {
      projectionJson: {
        type: 'ProjectedCRS',
        coordinate_system: {axis: [{unit}, {unit}]}
      }
    };
  };

  expect(() => construct({authority: 'EPSG:4326'})).toThrow(
    /^ramp grid\.coordinateReferenceSystem must identify planar linear coordinates/
  );
  expect(() => construct(projectedAxes('foot', 0.3048))).toThrow(
    /^ramp grid\.coordinateReferenceSystem horizontal units must agree with spatialContext/
  );
  expect(construct(projectedAxes('metre', 1)).props.grid.affine).toEqual(affine);
  expect(construct({authority: 'EPSG:32610'}).props.grid.affine).toEqual(affine);
  expect(construct(undefined).props.grid.affine).toEqual(affine);
});

it('refuses incorrectly sized, aliased and unsupported caller-owned destinations', () => {
  const {props, allocate} = makeProps();
  const {output} = props;
  const invalid: Array<[Partial<typeof output>, RegExp]> = [
    [
      {positions: allocate('no-output-positions', 'float32x2', 0)},
      /^ramp output.positions.length must/
    ],
    [
      {lineOffsets: allocate('short-output-offsets', 'uint32', 2)},
      /^ramp output.lineOffsets must have 3 rows/
    ],
    [
      {elevations: allocate('short-elevations', 'float32', 11)},
      /^ramp output.elevations must have 12 rows/
    ],
    [
      {sourceEdgeRows: allocate('wrong-edge-format', 'float32', 12) as never},
      /^ramp output.sourceEdgeRows must be packed/
    ],
    [{grade: allocate('short-grade', 'float32', 1)}, /^ramp output.grade must have 2 rows/],
    [
      {descent: output.ascent},
      /^ramp outputs must not share buffers: output.ascent conflicts with output.descent/
    ],
    [
      {elevations: props.samplingParameters},
      /^ramp outputs must not share buffers with inputs: output.elevations conflicts with samplingParameters/
    ],
    [{status: undefined as never}, /^ramp output.status must provide scalar views/],
    [
      {status: {...output.status, complete: allocate('nonscalar-complete', 'uint32', 2)}},
      /^ramp output.status.complete must have 1 rows/
    ],
    [
      {
        status: {
          ...output.status,
          candidateOverflow: allocate('unwritten', 'uint32', 1)
        } as typeof output.status
      },
      /^ramp output.status.candidateOverflow has no writer/
    ]
  ];
  for (const [override, message] of invalid) {
    expect(() => new GPUTerrainEdgeCosts({...props, output: {...output, ...override}})).toThrow(
      message
    );
  }
});

it('preflights sampling views and raster band ownership before reserving any scratch', () => {
  const {graph, props} = makeProps();
  const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const foreignParameters = createTransientView(foreignGraph, 'sampling', 'float32', 12);
  const foreignElevation = createTransientView(foreignGraph, 'band-values', 'float32', 15);
  const foreignValidity = createTransientView(foreignGraph, 'band-validity', 'uint32', 15);
  const allocateScratch = vi.spyOn(graph, 'createTransientBuffer');
  try {
    const badParameters = new GPUTerrainEdgeCosts({
      ...props,
      samplingParameters: foreignParameters
    });
    expect(() => badParameters.getCommandNodes(graph)).toThrow(
      /^ramp views must belong to the target graph/
    );
    expect(
      () =>
        new GPUTerrainEdgeCosts({
          ...props,
          elevation: {...props.elevation, validity: foreignValidity}
        })
    ).toThrow(
      /^ramp-internal-sampling values\.validity must belong to the same graph as values\.storage/
    );
    const badBand = new GPUTerrainEdgeCosts({
      ...props,
      elevation: {
        ...props.elevation,
        format: 'float32',
        storage: {kind: 'buffer', values: foreignElevation},
        validity: foreignValidity
      }
    });
    expect(() => badBand.getCommandNodes(graph)).toThrow(
      /^ramp views must belong to the target graph/
    );
    expect(allocateScratch).not.toHaveBeenCalled();
    const corrected = new GPUTerrainEdgeCosts(props);
    expect(corrected.getCommandNodes(graph).some(node => node.id === 'ramp-publish-complete')).toBe(
      true
    );
  } finally {
    allocateScratch.mockRestore();
    foreignGraph.device.destroy();
    graph.device.destroy();
  }
});

it('snapshots metadata and declares bounded passes in producer order', () => {
  const {graph, props, allocate} = makeProps();
  props.closedLines = true;
  props.sourceFeatureRows = allocate('feature-rows', 'uint32', 2);
  const affine: [number, number, number, number, number, number] = [...GRID.affine];
  props.grid = {...GRID, affine};
  const originalElevations = props.output.elevations;
  const edgeCosts = new GPUTerrainEdgeCosts(props);
  props.closedLines = false;
  affine[4] = 0;
  props.output.elevations = allocate('replacement-elevations', 'float32', 12);
  expect(edgeCosts.props.grid.affine[4]).toBe(-1);
  expect(edgeCosts.props.output.elevations).toBe(originalElevations);

  const nodes = edgeCosts.getCommandNodes(graph);
  const identifiers = nodes.map(node => node.id);
  const sources = getParsedKernelSources(nodes);
  expect(nodes.length).toBeLessThanOrEqual(edgeCosts.estimatedCommandNodeCount);
  expect(identifiers.indexOf('ramp-internal-segmentize-publish')).toBeGreaterThanOrEqual(0);
  expect(identifiers.indexOf('ramp-canonicalize-profile-vertices')).toBeGreaterThanOrEqual(0);
  expect(identifiers.indexOf('ramp-check-profile-spacing')).toBeGreaterThanOrEqual(0);
  expect(identifiers.indexOf('ramp-internal-segmentize-publish')).toBeLessThan(
    identifiers.indexOf('ramp-canonicalize-profile-vertices')
  );
  expect(identifiers.indexOf('ramp-canonicalize-profile-vertices')).toBeLessThan(
    identifiers.indexOf('ramp-check-profile-spacing')
  );
  expect(identifiers.indexOf('ramp-check-profile-spacing')).toBeLessThan(
    identifiers.indexOf('ramp-internal-sampling-sample')
  );
  expect(identifiers.indexOf('ramp-internal-sampling-sample')).toBeLessThan(
    identifiers.indexOf('ramp-measure-legs')
  );
  expect(identifiers.indexOf('ramp-measure-legs')).toBeLessThan(
    identifiers.indexOf('ramp-sum-run')
  );
  expect(sources.get('ramp-measure-legs')).toContain('const CLOSED_LINES: bool = true');
  expect(sources.get('ramp-canonicalize-profile-vertices')).toContain(
    'select(pieces - piece, piece, followsCanonicalOrder)'
  );
  expect(sources.get('ramp-measure-legs')).toContain('getNextProfileVertex(index, part)');
  expect(sources.get('ramp-walking-columns')).toContain(
    'getGuardedWalkingSeconds(run, -grade, limit)'
  );
  for (const configuration of sources.configurations) {
    expect(getStorageBindingCount(configuration.source), configuration.id).toBeLessThanOrEqual(8);
  }
});

it('matches the hand-derived ramp profile and OSMnx directed grade formula', () => {
  const profile = getTerrainEdgeCostsReference(RAMP_LINES, 1, sampleRamp);
  expect(profile.elevations).toEqual([
    0, 0.25, 0.5, 0.75, 1, 1, 0.75, 0.5, 0.25, 0, 0.25, 0.5, 0.75, 0.5, 0.25
  ]);
  expect(profile.lineOffsets).toEqual([0, 5, 10, 15]);
  expect(profile.sourceEdgeRows).toEqual([0, 0, 0, 0, 1, 2, 2, 2, 2, 3, 4, 4, 5, 5, 6]);
  expect(profile.horizontalLength).toEqual([4, 4, 4]);
  expect(profile.grade).toEqual([0.25, -0.25, 0]);
  expect(profile.ascent).toEqual([1, 0, 0.5]);
  expect(profile.descent).toEqual([0, 1, 0.5]);
  for (const chordLength of profile.length3D) expect(chordLength).toBeCloseTo(Math.sqrt(17), 12);
  const uphillSeconds = 2.4 * Math.exp(1.05);
  const downhillSeconds = 2.4 * Math.exp(0.7);
  expect(profile.forwardCosts[0]).toBeCloseTo(uphillSeconds, 12);
  expect(profile.reverseCosts[0]).toBeCloseTo(downhillSeconds, 12);
  expect(profile.forwardCosts[1]).toBeCloseTo(downhillSeconds, 12);
  expect(profile.reverseCosts[1]).toBeCloseTo(uphillSeconds, 12);
  expect(profile.forwardCosts[2]).toBeCloseTo((uphillSeconds + downhillSeconds) / 2, 12);
  expect(profile.forwardCosts[2]).toBeGreaterThan(2.4 * Math.exp(0.175));
});

it('accounts for the closing leg of each ring and preserves its shared feature row', () => {
  const profile = getTerrainEdgeCostsReference(RAMP_RINGS, 1, sampleRamp, {
    closedLines: true,
    sourceFeatureRows: [7, 7]
  });
  expect(profile.lineOffsets).toEqual([0, 8, 12]);
  expect(profile.sourceFeatureRows).toEqual([7, 7]);
  expect(profile.sourcePartRows).toEqual([0, 1]);
  expect(profile.sourceEdgeRows).toEqual([0, 0, 1, 1, 2, 2, 3, 3, 5, 6, 7, 8]);
  expect(profile.segmentGrades[7]).toBe(-0.125);
  expect(profile.segmentGrades[11]).toBe(-0.25);
  expect(profile.ascent).toEqual([0.75, 0.375]);
  expect(profile.descent).toEqual([0.75, 0.375]);
  expect(profile.grade).toEqual([0, 0]);
  expect(profile.length3D[0]).toBeCloseTo(4 * (Math.hypot(1, 0.25) + Math.hypot(1, 0.125)), 12);
});

it('checks emitted float32 spacing and retains the representable direction in the reference', () => {
  const fine = getTerrainEdgeCostsReference(
    [
      [
        [1_000_000, 0],
        [1_000_001, 0]
      ]
    ],
    0.03125,
    () => 0
  );
  expect(fine.status.vertexCount).toBe(33);
  expect(fine.status.overflow).toBe(0);
  expect(fine.status.approximation).toBe(1);
  expect(fine.status.complete).toBe(0);

  const steep = getTerrainEdgeCostsReference(
    [
      [
        [0, 0],
        [1, 0]
      ]
    ],
    1,
    ([east]) => east * 25.5
  );
  expect(steep.forwardCosts).toEqual([Infinity]);
  const expected = 0.6 * Math.exp(3.5 * 25.45);
  expect(Number.isFinite(steep.reverseCosts[0])).toBe(true);
  expect(steep.reverseCosts[0] / expected).toBeCloseTo(1, 12);
  expect(steep.lineValidity).toEqual([1]);
  expect(steep.status.unresolvedCount).toBe(1);
  expect(steep.status.complete).toBe(0);
});
