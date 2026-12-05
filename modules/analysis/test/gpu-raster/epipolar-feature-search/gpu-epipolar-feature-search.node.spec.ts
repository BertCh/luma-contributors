// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH,
  EPIPOLAR_FEATURE_SEARCH_STATUS,
  GPUEpipolarFeatureSearch,
  getGPUEpipolarFeatureSearchLineParameterValues,
  getGPUEpipolarFeatureSearchParameterValues,
  type GPUEpipolarFeatureSearchProps,
  type GPUEpipolarFeatureSearchParameters
} from '../../../src/raster-analysis/epipolar-feature-search/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  computeEpipolarSearchReference,
  DIAGONAL_FUNDAMENTAL_MATRIX,
  HORIZONTAL_FUNDAMENTAL_MATRIX,
  HORIZONTAL_VIEW_A_TO_B,
  IDENTITY_PINHOLE_RECORD,
  makeNearMatchProblem,
  makeNoisyMatchProblem,
  makePerQueryLineProblem,
  makePlantedEpipolarProblem,
  makeRectifiedBorderProblem,
  makeShortSegmentProblem,
  RECTIFIED_SOURCE_INTRINSICS
} from './epipolar-feature-search-reference';

const devices: Device[] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function makeConstructionFixture(queryCount = 5) {
  const context = createKernelAuditContext('epipolar');
  devices.push(context.device);
  const {view} = context;
  const props: GPUEpipolarFeatureSearchProps = {
    id: 'epipolar-test',
    viewA: {
      width: 6,
      height: 6,
      patchSize: 2,
      patchEmbeddings: view('float32', 18),
      patchValidity: view('uint32', 9)
    },
    viewB: {
      width: 9,
      height: 3,
      patchSize: 3,
      patchEmbeddings: view('float32', 6),
      patchValidity: view('uint32', 3)
    },
    embeddingWidth: 2,
    maximumSteps: 5,
    queryPixels: view('float32x2', queryCount),
    parameters: view('float32', EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH),
    output: {
      matches: view('float32x4', queryCount),
      matchStatus: view('uint32', queryCount),
      status: {approximation: view('uint32', 1)}
    }
  };
  return {...context, props};
}

it('refuses incompatible shapes, formats, contexts and aliases during construction', () => {
  const {props, view, graph} = makeConstructionFixture();
  const {viewA, viewB, output} = props;
  function refusal(change: Partial<GPUEpipolarFeatureSearchProps>, message: string) {
    expect(() => new GPUEpipolarFeatureSearch({...props, ...change})).toThrow(
      `epipolar-test ${message}`
    );
  }
  refusal({embeddingWidth: 1025}, 'embeddingWidth must be an integer in [1, 1024]');
  refusal({maximumSteps: 1}, 'maximumSteps must be an integer in [2, 128]');
  refusal({maximumSteps: 129}, 'maximumSteps must be an integer in [2, 128]');
  refusal(
    {minimumRunnerUpSeparation: -1},
    'minimumRunnerUpSeparation must be a finite number in [0, 131072]'
  );
  refusal(
    {minimumRunnerUpSeparation: 131073},
    'minimumRunnerUpSeparation must be a finite number in [0, 131072]'
  );
  refusal(
    {queryPixels: view('float32x2', 65537)},
    'queryPixels.length must be an integer in [0, 65536]'
  );
  refusal(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    'spatialContext does not support longitude-latitude coordinates'
  );
  refusal(
    {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
    'spatialContext does not support the none metric'
  );
  refusal(
    {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'}},
    'spatialContext units meters are not supported'
  );
  refusal(
    {
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        frame: {id: 'projected', kind: 'crs'}
      }
    },
    'spatialContext.frame must be absent'
  );
  refusal(
    {viewA: undefined} as unknown as Partial<GPUEpipolarFeatureSearchProps>,
    'viewA must supply width, height, patchSize and patchEmbeddings'
  );
  refusal({viewA: {...viewA, width: 65537}}, 'viewA.width must be an integer in [1, 65536]');
  refusal({viewA: {...viewA, height: 0}}, 'viewA.height must be an integer in [1, 65536]');
  refusal({viewA: {...viewA, patchSize: 7}}, 'viewA.patchSize must be an integer in [1, 6]');
  refusal({viewA: {...viewA, width: 5}}, 'viewA.width must be divisible by patchSize');
  refusal({viewA: {...viewA, height: 5}}, 'viewA.height must be divisible by patchSize');
  refusal(
    {viewA: {...viewA, width: 65536, height: 65536}},
    'viewA.patchEmbeddings.length must be an integer in [1, 33554432]'
  );
  refusal(
    {viewB: {...viewB, patchEmbeddings: view('float32', 5)}},
    'viewB.patchEmbeddings must have 6 rows'
  );
  refusal(
    {viewB: {...viewB, patchValidity: view('uint32', 2)}},
    'viewB.patchValidity must have 3 rows'
  );
  refusal(
    {queryPixels: view('uint32x2', 5) as unknown as GraphDataView<'float32x2'>},
    'queryPixels must be packed, uint32-aligned float32x2'
  );
  refusal({parameters: view('float32', 9)}, 'parameters must have 10 rows');
  const copyOnly = graph.createTransientBuffer({
    id: 'no-storage',
    byteLength: 40,
    usage: Buffer.COPY_DST
  });
  refusal(
    {parameters: graph.createDataView(copyOnly, {format: 'float32', length: 10})},
    'parameters buffer usage must include Buffer.STORAGE'
  );
  refusal(
    {output: undefined} as unknown as Partial<GPUEpipolarFeatureSearchProps>,
    'output must supply matches, matchStatus and status.approximation'
  );
  refusal(
    {output: {...output, status: undefined as unknown as typeof output.status}},
    'output.status must supply approximation'
  );
  refusal(
    {
      output: {
        ...output,
        status: {...output.status, complete: view('uint32', 1)} as typeof output.status
      }
    },
    'output.status.complete'
  );
  refusal({output: {...output, matches: view('float32x4', 4)}}, 'output.matches must have 5 rows');
  refusal(
    {output: {...output, matchStatus: view('uint32', 4)}},
    'output.matchStatus must have 5 rows'
  );
  refusal(
    {output: {...output, status: {approximation: view('uint32', 2)}}},
    'output.status.approximation must have 1 rows'
  );
  const alias = graph.createDataView(output.matches.buffer, {format: 'uint32', length: 5});
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...props,
        output: {...output, matchStatus: alias}
      })
  ).toThrow(
    /^epipolar-test output\.matches chunk 0 and output\.matchStatus chunk 0 logical byte ranges must not overlap$/
  );
  const aliasedQuery = graph.createDataView(output.matches.buffer, {
    format: 'float32x2',
    length: 5
  });
  refusal(
    {queryPixels: aliasedQuery},
    'outputs must not share buffers with inputs: output.matches conflicts with queryPixels'
  );
});

it('checks device limits and ownership before declaring work', () => {
  const context = makeConstructionFixture();
  const {graph, device, props} = context;
  const contributor = new GPUEpipolarFeatureSearch(props);
  const other = makeConstructionFixture();
  expect(() => contributor.getCommandNodes(other.graph)).toThrow(
    /^epipolar-test views must belong to the target graph/
  );
  const before = getAuditResourceCounts(context);
  Object.assign(device.limits, {maxComputeWorkgroupStorageSize: 28});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^epipolar-test embeddingWidth and maximumSteps workgroup storage bytes must be at most 28/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('validates the query-aligned line input and selects the one-word parameter layout', () => {
  const {props, graph, view} = makeConstructionFixture();
  const epipolarLines = view('float32x3', 5);
  const direct = {...props, epipolarLines, parameters: view('float32', 1)};
  expect(() => new GPUEpipolarFeatureSearch({...props, epipolarLines})).toThrow(
    'epipolar-test parameters must have 1 rows'
  );
  expect(() => new GPUEpipolarFeatureSearch({...props, parameters: direct.parameters})).toThrow(
    'epipolar-test parameters must have 10 rows'
  );
  expect(
    () => new GPUEpipolarFeatureSearch({...direct, epipolarLines: view('float32x3', 4)})
  ).toThrow('epipolar-test epipolarLines must have 5 rows');
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...direct,
        epipolarLines: view('float32x4', 5) as unknown as GraphDataView<'float32x3'>
      })
  ).toThrow('epipolar-test epipolarLines must be packed, uint32-aligned float32x3');
  const aliasedLines = graph.createDataView(props.output.matches.buffer, {
    format: 'float32x3',
    length: 5
  });
  expect(() => new GPUEpipolarFeatureSearch({...direct, epipolarLines: aliasedLines})).toThrow(
    'epipolar-test outputs must not share buffers with inputs: output.matches conflicts with epipolarLines'
  );

  const producer = new GPUEpipolarFeatureSearch(direct);
  direct.epipolarLines = view('float32x3', 4);
  const nodes = producer.getCommandNodes(graph);
  const [search, classification] = nodes;
  expect(nodes).toHaveLength(3);
  expect(search.resources?.some(use => 'buffer' in use && use.buffer === epipolarLines)).toBe(true);
  expect(search.resources).toHaveLength(8);
  expect(classification.id).toBe('epipolar-test-classify-line-matches');
  expect(
    classification.resources?.some(use => 'buffer' in use && use.buffer === direct.parameters)
  ).toBe(true);
  for (const {source} of getGPUCommandNodeKernelSources(nodes)) {
    expect(() => new WgslReflect(source)).not.toThrow();
  }
  expect(Array.from(getGPUEpipolarFeatureSearchLineParameterValues(0.5))).toEqual([0.5]);
  expect(() => getGPUEpipolarFeatureSearchLineParameterValues(-1)).toThrow(
    'epipolar-feature-search maximumSecondBestRatio must be a finite number in [0, 1]'
  );
});

it('captures original image sizes for supplied lines without adding storage bindings', () => {
  const {props, graph, view} = makeConstructionFixture();
  const originalImageGrids = {viewA: {width: 12, height: 24}, viewB: {width: 36, height: 6}};
  expect(() => new GPUEpipolarFeatureSearch({...props, originalImageGrids})).toThrow(
    'epipolar-test originalImageGrids requires epipolarLines'
  );
  const lineProps = {
    ...props,
    epipolarLines: view('float32x3', 5),
    parameters: view('float32', 1)
  };
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...lineProps,
        originalImageGrids: null as unknown as typeof originalImageGrids
      })
  ).toThrow('epipolar-test originalImageGrids must supply viewA and viewB image sizes');
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...lineProps,
        originalImageGrids: {
          ...originalImageGrids,
          viewB: undefined
        } as unknown as typeof originalImageGrids
      })
  ).toThrow('epipolar-test originalImageGrids.viewB must supply width and height');
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...lineProps,
        originalImageGrids: {...originalImageGrids, viewA: {width: 0, height: 24}}
      })
  ).toThrow('epipolar-test originalImageGrids.viewA.width must be an integer in [1, 65536]');
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...lineProps,
        originalImageGrids: {...originalImageGrids, viewB: {width: 36, height: 65537}}
      })
  ).toThrow('epipolar-test originalImageGrids.viewB.height must be an integer in [1, 65536]');

  const contributor = new GPUEpipolarFeatureSearch({...lineProps, originalImageGrids});
  originalImageGrids.viewA.width = 6;
  originalImageGrids.viewB.height = 3;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(3);
  expect(nodes[0].resources).toHaveLength(8);
  const [{source}] = getGPUCommandNodeKernelSources(nodes);
  expect(() => new WgslReflect(source)).not.toThrow();
  expect(source).toContain('IMAGE_EXTENT_A = vec2f(11.0, 23.0)');
  expect(source).toContain('INVERSE_SCALE_B = vec2f(4.0, 2.0)');
  expect(source).toContain('INVERSE_SHIFT_B = vec2f(1.5, 0.5)');
  expect(source).toContain('let patchCount = vec2f(3.0, 3.0)');
  expect(source).toContain('let originalSize = vec2f(12.0, 24.0)');
  expect(source).toContain('fma(pixel, patchCount, (patchCount - originalSize) * 0.5)');
  expect(source).toContain('numerator == nearestPatch * originalSize');
  expect(source).toContain(
    '(abs(inputLine.z) + abs(shiftTerms.x) + abs(shiftTerms.y)) / lineScale'
  );
  expect(source).toContain('getPatchFootprint(getFeaturePatchPositionA(pixel)');
});

it('snapshots nested ports and emits a bounded cooperative search within eight bindings', () => {
  const {props, graph, view} = makeConstructionFixture();
  const originalApproximation = props.output.status.approximation;
  const contributor = new GPUEpipolarFeatureSearch(props);
  props.maximumSteps = 127;
  props.minimumRunnerUpSeparation = 0;
  props.viewA.width = 64;
  props.viewB.patchValidity = undefined;
  props.output.status.approximation = view('uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  const fill = nodes.find(node => node.id === 'epipolar-test-publish-approximation');
  expect(
    fill?.resources?.some(
      use =>
        'buffer' in use &&
        use.buffer === originalApproximation &&
        use.usage === 'storage-read-write'
    )
  ).toBe(true);
  const pipelines = getGPUCommandNodeKernelSources(nodes);
  expect(pipelines).toHaveLength(2);
  for (const {id, source} of pipelines) {
    expect(() => new WgslReflect(source), id).not.toThrow();
  }
  const [search] = pipelines;
  expect(search.source.match(/@binding\(/g)).toHaveLength(8);
  expect(search.source).toContain('const STEP_COUNT = 5u;');
  expect(search.source).toContain('const MINIMUM_RUNNER_UP_SEPARATION = 3.0;');
  expect(search.source).toContain('const IMAGE_EXTENT_A = vec2f(5.0, 5.0);');
  expect(search.source).toContain('@workgroup_size(32)');
  expect(search.source.match(/workgroupBarrier\(\)/g)).toHaveLength(2);
  expect(search.constants['INVOCATION_COUNT']).toBe(160);

  const empty = makeConstructionFixture(0);
  expect(
    new GPUEpipolarFeatureSearch(empty.props).getCommandNodes(empty.graph).map(node => node.id)
  ).toEqual(['epipolar-test-publish-approximation']);
});

it('allows adjacent status words across dispatches and rejects overlaps within a dispatch', () => {
  const {graph, props} = makeConstructionFixture(1);
  const statusBuffer = graph.createTransientBuffer({
    id: 'shared-epipolar-status',
    byteLength: 20,
    usage: Buffer.STORAGE
  });
  const matchStatus = graph.createDataView(statusBuffer, {format: 'uint32', length: 1});
  const approximation = graph.createDataView(statusBuffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const output = {...props.output, matchStatus, status: {approximation}};
  expect(() =>
    new GPUEpipolarFeatureSearch({...props, output}).getCommandNodes(graph)
  ).not.toThrow();
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...props,
        output: {...output, status: {approximation: matchStatus}}
      })
  ).toThrow(/matchStatus.*approximation.*logical byte ranges must not overlap/);

  const matches = graph.createDataView(statusBuffer, {
    format: 'float32x4',
    length: 1,
    byteOffset: 4
  });
  expect(
    () =>
      new GPUEpipolarFeatureSearch({
        ...props,
        output: {...props.output, matches, matchStatus}
      })
  ).toThrow(
    /^epipolar-test output\.matches chunk 0 and output\.matchStatus chunk 0 aligned binding byte ranges must not overlap$/
  );
});

it('validates caller F, calibrated pinhole matrices, proper rotation and nonzero baseline', () => {
  const calibration = {
    intrinsicsA: IDENTITY_PINHOLE_RECORD,
    intrinsicsB: IDENTITY_PINHOLE_RECORD,
    viewAToViewB: HORIZONTAL_VIEW_A_TO_B
  };
  function refusal(parameters: GPUEpipolarFeatureSearchParameters, message: string) {
    expect(() => getGPUEpipolarFeatureSearchParameterValues(parameters)).toThrow(
      `epipolar-feature-search ${message}`
    );
  }
  refusal({fundamentalMatrix: []}, 'fundamentalMatrix must have 9 entries');
  refusal(
    {fundamentalMatrix: Array(9).fill(0)},
    'fundamentalMatrix must have a positive finite maximum absolute entry'
  );
  refusal(
    {fundamentalMatrix: Array(9).fill(Infinity)},
    'fundamentalMatrix must contain finite numbers'
  );
  refusal(
    {calibration, maximumSecondBestRatio: 1.1},
    'maximumSecondBestRatio must be a finite number in [0, 1]'
  );
  refusal(
    {
      calibration,
      fundamentalMatrix: HORIZONTAL_FUNDAMENTAL_MATRIX
    } as unknown as GPUEpipolarFeatureSearchParameters,
    'parameters must supply exactly one of fundamentalMatrix or calibration'
  );
  refusal(
    {calibration: null} as unknown as GPUEpipolarFeatureSearchParameters,
    'calibration must supply intrinsicsA, intrinsicsB and viewAToViewB'
  );
  refusal(
    {calibration: {...calibration, intrinsicsA: [1, 0, 0, 1, 1, 0, 0, 0, 1]}},
    'calibration.intrinsicsA must have 4 entries'
  );
  refusal({calibration: {...calibration, intrinsicsA: [0, 1, 0, 0]}}, 'calibration.intrinsicsA.fx');
  refusal(
    {calibration: {...calibration, intrinsicsB: [1, 1, 2 ** 25, 0]}},
    'calibration.intrinsicsB.cx must be a finite number in [-16777216, 16777216]'
  );
  refusal(
    {calibration: {...calibration, viewAToViewB: [1, 0, 0, 0, 1, 0, 0, 0, 1]}},
    'calibration.viewAToViewB pose must have 12 rows'
  );
  refusal(
    {calibration: {...calibration, viewAToViewB: [-1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0]}},
    'calibration.viewAToViewB pose rotation must have determinant +1'
  );
  refusal(
    {calibration: {...calibration, viewAToViewB: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]}},
    'calibration.viewAToViewB translation must have a positive finite maximum absolute entry'
  );
});

it('packs the expected line for unequal pinhole records and an A-to-B pose', () => {
  const packed = getGPUEpipolarFeatureSearchParameterValues({
    calibration: {
      intrinsicsA: [2, 4, 3, 1],
      intrinsicsB: [5, 3, 6, 7],
      viewAToViewB: [0, -1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0]
    },
    maximumSecondBestRatio: 0.5
  });
  // Rotation maps (columnA - 3)/2 to Y_B/Z_B. Thus rowB = 7 + 3*(columnA - 3)/2.
  const explicit = [0, 0, 0, 0, 0, -2, 3, 0, 5];
  const scale = packed[8] / 5;
  expect(scale).toBeGreaterThan(0);
  for (const [index, value] of explicit.entries()) {
    expect(Number.isFinite(packed[index])).toBe(true);
    expect(Math.abs(packed[index] - value * scale)).toBeLessThan(1e-7);
  }
  expect(packed[9]).toBe(0.5);
  const large = getGPUEpipolarFeatureSearchParameterValues({
    fundamentalMatrix: HORIZONTAL_FUNDAMENTAL_MATRIX.map(value => value * 2 ** 600)
  });
  expect(Array.from(large.slice(0, 9))).toEqual(HORIZONTAL_FUNDAMENTAL_MATRIX);
});

it('preserves calibrated top-row cancellation at a principal-row difference of 41 pixels', () => {
  const parameters = getGPUEpipolarFeatureSearchParameterValues({
    calibration: {
      intrinsicsA: RECTIFIED_SOURCE_INTRINSICS,
      intrinsicsB: IDENTITY_PINHOLE_RECORD,
      viewAToViewB: HORIZONTAL_VIEW_A_TO_B
    }
  });
  expect([parameters[5], parameters[7], parameters[8]]).toEqual([-1 / 64, 1 / 64, -41 / 64]);
  const problem = makeRectifiedBorderProblem(parameters);
  const [first, second] = computeEpipolarSearchReference(problem);
  // Horizontal translation keeps normalized rows equal.
  const expectedRow =
    problem.queryPixels[0][1] - RECTIFIED_SOURCE_INTRINSICS[3] + IDENTITY_PINHOLE_RECORD[3];
  expect(first.status).toBe('found');
  expect(first.result.slice(0, 2)).toEqual([1, expectedRow]);
  expect(second.status).toBe('lineOutsideImage');
});

it('finds the planted interpolated match and distinguishes outside, missing and a patch-knot match', () => {
  const results = computeEpipolarSearchReference(makePlantedEpipolarProblem());
  expect(EPIPOLAR_FEATURE_SEARCH_STATUS).toEqual({
    found: 0,
    ambiguous: 1,
    lineOutsideImage: 2,
    noFeature: 3
  });
  expect(results.map(entry => entry.status)).toEqual([
    'found',
    'lineOutsideImage',
    'noFeature',
    'noFeature',
    'found'
  ]);
  expect(results[0].result.slice(0, 2)).toEqual([2, 1.5]);
  expect(Math.abs(results[0].result[2] - 1)).toBeLessThan(1e-12);
  expect(Math.abs(results[0].result[3])).toBeLessThan(1e-12);
  expect(results[1].result.every(Number.isNaN)).toBe(true);
  expect(results[4].result.slice(0, 2)).toEqual([4, 0.5]);
  expect(Math.abs(results[4].result[2] - 1)).toBeLessThan(1e-12);

  const unmasked = makePlantedEpipolarProblem();
  unmasked.viewA.patchValidity?.set([1], 2);
  const formerlyMasked = computeEpipolarSearchReference(unmasked)[2];
  expect(formerlyMasked.status).toBe('found');
  expect(formerlyMasked.result.slice(0, 2)).toEqual([0, 0.5]);
});

it('distinguishes a corner tangent, an outside oblique line and an exact tie', () => {
  const diagonal = makePlantedEpipolarProblem(Float32Array.of(...DIAGONAL_FUNDAMENTAL_MATRIX, 0.8));
  const [tangent, outside] = computeEpipolarSearchReference({
    ...diagonal,
    queryPixels: [
      [0, 2],
      [0, 2.25]
    ]
  });
  expect(tangent.status).toBe('found');
  expect(tangent.result[0]).toBeCloseTo(0, 12);
  expect(tangent.result[1]).toBe(2);
  expect(Number.isNaN(tangent.result[3])).toBe(true);
  expect(outside.status).toBe('lineOutsideImage');

  const tie = makePlantedEpipolarProblem();
  tie.viewB.patchEmbeddings = Float32Array.of(1, 0, 1, 0, 1, 0);
  const [ambiguous] = computeEpipolarSearchReference(tie);
  expect(ambiguous.status).toBe('ambiguous');
  expect(ambiguous.result.slice(0, 2)).toEqual([0, 1.5]);
  expect(Math.abs(ambiguous.result[2] - 2 / Math.sqrt(5))).toBeLessThan(1e-12);
  expect(ambiguous.result[3]).toBe(1);
});

it('distinguishes exact descriptor equality from a near match rounded to the same cosine', () => {
  const [best] = computeEpipolarSearchReference(makeNearMatchProblem());
  expect(best.status).toBe('found');
  expect(best.result).toEqual([1, 0, 1, 0]);
});

it('ranks only the five float32 pixels on a 128-step corner segment', () => {
  const [best] = computeEpipolarSearchReference(makeShortSegmentProblem());
  expect(best.status).toBe('found');
  expect(best.result.slice(0, 2)).toEqual([1, 1 - 4 * 2 ** -24]);
  // At the rightmost pixel the second channel is one ULP. At the previous
  // distinct pixel it is approximately two ULPs, giving a squared ratio of 1/4.
  expect(best.result[3]).toBeCloseTo(0.25, 6);
});

it('uses supplied B geometry and preserves missing and degenerate rows', () => {
  const matches = computeEpipolarSearchReference(makePerQueryLineProblem());
  expect(matches.map(match => match.status)).toEqual([
    'found',
    'noFeature',
    'lineOutsideImage',
    'noFeature',
    'ambiguous'
  ]);
  expect(matches[0].result.slice(0, 2)).toEqual([2, 2]);
  expect(matches[1].result.every(Number.isNaN)).toBe(true);
  expect(matches[3].result.every(Number.isNaN)).toBe(true);
  expect(matches[4].result[0]).toBe(2);
});

it('compares a noisy winner to a distinct correspondence one destination patch away', () => {
  const problem = makeNoisyMatchProblem();
  const [separated] = computeEpipolarSearchReference(problem);
  const [adjacent] = computeEpipolarSearchReference({...problem, minimumRunnerUpSeparation: 0.25});
  const [isolated] = computeEpipolarSearchReference({...problem, minimumRunnerUpSeparation: 8});
  const cosine = 1 / Math.hypot(1, 0.6);
  expect(separated.status).toBe('found');
  expect(separated.result.slice(0, 2)).toEqual([2.5, 0]);
  expect(separated.result[2]).toBeCloseTo(cosine, 6);
  expect(separated.result[3]).toBeCloseTo(1 - cosine, 6);
  expect(adjacent.status).toBe('ambiguous');
  expect(adjacent.result[3]).toBeCloseTo((1 - cosine) / (1 - (cosine * 7) / Math.sqrt(50)), 6);
  expect(isolated.status).toBe('found');
  expect(isolated.result[3]).toBeNaN();
});
