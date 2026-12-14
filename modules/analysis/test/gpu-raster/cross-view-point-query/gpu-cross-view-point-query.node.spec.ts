// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPinholeRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUCrossViewPointQuery,
  GPUCrossViewPointQueryOperation,
  GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS,
  getGPUCrossViewPointQueryParameterValues,
  type CrossViewPointQueryOperationProps,
  type GPUCrossViewPointQueryProps
} from '../../../src/raster-analysis/cross-view-point-query/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  IDENTITY_TRANSFORM,
  makeEpipoleCutoffFixture,
  makeEpipolarFixture,
  makeIdentityDepthEdgeFixture,
  makeIntegerPixelCentreFixture,
  makeObservedDepthFixture,
  makePrincipalPointFixture,
  makeTwoPlaneFixture,
  makeVerticalTranslationDepthEdgeFixture,
  referenceCrossViewPoint,
  REFERENCE_STATUS
} from './cross-view-point-query-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function makeProps() {
  const context = createKernelAuditContext('cross-view-query');
  devices.push(context.device);
  const {view} = context;
  const depth = (size: number) => ({
    id: 'depth',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', size)},
    validity: view('uint32', size)
  });
  const props = {
    id: 'cross-view-node',
    firstGrid: {width: 6, height: 3},
    secondGrid: {width: 7, height: 4},
    queryPixels: view('float32x2', 3),
    firstDepth: depth(18),
    secondDepth: depth(28),
    viewAToViewB: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    viewAToViewBValidity: view('uint32', 1),
    parameters: view('float32', 9),
    output: {
      pixels: view('float32x2', 3),
      rowStatus: view('uint32', 3),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  } satisfies GPUCrossViewPointQueryProps;
  return {...context, props};
}

it('rejects invalid view shapes, band calibration, port topology, status and aliases', () => {
  const {props, view, graph} = makeProps();
  const invalidCases: readonly [Partial<GPUCrossViewPointQueryProps>, RegExp][] = [
    [{firstGrid: {...props.firstGrid, width: 0}}, /firstGrid\.width.*1.*4096/],
    [{secondGrid: {...props.secondGrid, height: 4097}}, /secondGrid\.height.*1.*4096/],
    [{firstGrid: undefined}, /firstGrid must supply width and height/],
    [{queryPixels: view('float32x2', 1048577)}, /queryPixels length.*1.*1048576/],
    [{queryPixels: undefined}, /queryPixels length.*1.*1048576/],
    [
      {queryPixels: view('float32', 3) as unknown as GraphDataView<'float32x2'>},
      /queryPixels.*packed.*float32x2/
    ],
    [{firstDepth: undefined}, /firstDepth must be a float32 buffer band/],
    [
      {firstDepth: {...props.firstDepth, format: 'uint32'} as unknown as typeof props.firstDepth},
      /firstDepth must be a float32 buffer band/
    ],
    [{firstDepth: {...props.firstDepth, scale: 2}}, /firstDepth\.scale and offset.*identity/],
    [{secondDepth: {...props.secondDepth, noDataValue: -1}}, /secondDepth\.noDataValue.*validity/],
    [
      {
        firstDepth: {
          ...props.firstDepth,
          storage: {...props.firstDepth.storage, values: view('float32', 17)}
        }
      },
      /firstDepth\.storage\.values.*18 rows/
    ],
    [
      {secondDepth: {...props.secondDepth, validity: view('uint32', 27)}},
      /secondDepth\.validity.*28 rows/
    ],
    [
      {secondDepth: undefined, secondDepthPropagatedFraction: view('float32', 28)},
      /secondDepthPropagatedFraction requires secondDepth\.validity/
    ],
    [
      {
        secondDepth: {...props.secondDepth, validity: undefined},
        secondDepthPropagatedFraction: view('float32', 28)
      },
      /secondDepthPropagatedFraction requires secondDepth\.validity/
    ],
    [
      {secondDepthPropagatedFraction: view('float32', 27)},
      /secondDepthPropagatedFraction.*28 rows/
    ],
    [
      {secondDepthPropagatedFraction: view('uint32', 28) as unknown as GraphDataView<'float32'>},
      /secondDepthPropagatedFraction.*packed.*float32/
    ],
    [{parameters: view('float32', 8)}, /parameters.*9 rows/],
    [{viewAToViewB: view('float32', 16)}, /viewAToViewB.*12 rows/],
    [{viewAToViewBValidity: view('uint32', 2)}, /viewAToViewBValidity.*1 rows/],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'}},
      /spatialContext.*meters/
    ],
    [{output: undefined}, /output must supply pixels, rowStatus and status/],
    [{secondDepth: undefined}, /output\.epipolarLines.*secondDepth is absent/],
    [
      {output: {...props.output, epipolarLines: view('float32x3', 3)}},
      /output\.epipolarLines.*secondDepth is absent/
    ],
    [
      {secondDepth: undefined, output: {...props.output, epipolarLines: view('float32x3', 2)}},
      /output\.epipolarLines.*3 rows/
    ],
    [{output: {...props.output, pixels: view('float32x2', 2)}}, /output\.pixels.*3 rows/],
    [{output: {...props.output, rowStatus: view('uint32', 2)}}, /output\.rowStatus.*3 rows/],
    [
      {output: {...props.output, status: undefined} as unknown as typeof props.output},
      /output\.status must supply complete and approximation/
    ],
    [
      {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
      /output\.status\.complete.*1 rows/
    ],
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
      /output\.status\.overflow has no writer/
    ],
    [
      {output: {...props.output, pixels: props.queryPixels}},
      /output\.pixels conflicts with queryPixels/
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, approximation: props.output.status.complete}
        }
      },
      /output\.status\..*output\.status\..*overlap/
    ]
  ];
  for (const [changes, message] of invalidCases) {
    expect(() => new GPUCrossViewPointQuery({...props, ...changes})).toThrow(
      new RegExp(`^cross-view-node .*${message.source}`)
    );
  }
  const otherGraph = createKernelAuditContext('cross-view-other-graph');
  devices.push(otherGraph.device);
  const query = new GPUCrossViewPointQuery({
    ...props,
    parameters: otherGraph.view('float32', 9)
  });
  expect(() => query.getCommandNodes(graph)).toThrow(
    /^cross-view-node views must belong to the target graph/
  );
});

it('names malformed JavaScript records before attempting to capture fields', () => {
  const {props} = makeProps();
  const invalidCases = [
    [{firstGrid: 42}, 'firstGrid must supply width and height in an object'],
    [{secondGrid: 'grid'}, 'secondGrid must supply width and height in an object'],
    [{firstDepth: 42}, 'firstDepth must be a float32 buffer band object'],
    [{secondDepth: 'depth'}, 'secondDepth must be a float32 buffer band object'],
    [{output: 42}, 'output must supply pixels, rowStatus and status in an object'],
    [
      {output: {...props.output, status: 42}},
      'output.status must supply complete and approximation in an object'
    ]
  ] as const;
  for (const [changes, message] of invalidCases) {
    expect(
      () =>
        new GPUCrossViewPointQuery({...props, ...changes} as unknown as GPUCrossViewPointQueryProps)
    ).toThrow(`cross-view-node ${message}`);
  }
  expect(() => new GPUCrossViewPointQuery(42 as unknown as GPUCrossViewPointQueryProps)).toThrow(
    /^cross-view-point-query props must be an object/
  );
});

it('packs camera intrinsics in documented order and refuses invalid float32 parameters', () => {
  const {first, second} = makeEpipolarFixture();
  const cameras = {first: first.intrinsics, second: second.intrinsics};
  const encoded = getGPUCrossViewPointQueryParameterValues(cameras);
  const {wordCount} = GPU_PINHOLE_RECORD_LAYOUT;
  expect(encoded).toEqual(Float32Array.of(4, 2, 1, 1, 8, 4, 2, 1, 0.02));
  expect(encoded.slice(0, wordCount)).toEqual(packGPUPinholeRecord(cameras.first));
  expect(encoded.slice(wordCount, 2 * wordCount)).toEqual(packGPUPinholeRecord(cameras.second));
  expect(() =>
    getGPUCrossViewPointQueryParameterValues({
      ...cameras,
      first: {...cameras.first, fx: 0}
    })
  ).toThrow(/^cross-view-point-query parameters\.first intrinsics\.fx.*finite number in/);
  expect(() =>
    getGPUCrossViewPointQueryParameterValues({
      ...cameras,
      second: {...cameras.second, cy: 2 ** 25}
    })
  ).toThrow(/^cross-view-point-query parameters\.second\.cy.*finite number in/);
  expect(() =>
    getGPUCrossViewPointQueryParameterValues({...cameras, relativeDepthTolerance: -1})
  ).toThrow(/^cross-view-point-query parameters\.relativeDepthTolerance.*\[0, 1\]/);
});

it('captures the validated shapes and declares two bounded kernels for each mode', () => {
  const {props, graph, view} = makeProps();
  const query = new GPUCrossViewPointQuery(props);
  props.firstGrid.width = 1;
  props.firstDepth.validity = view('uint32', 1);
  const nodes = query.getCommandNodes(graph);
  expect(query.getCommandNodes(graph)).toBe(nodes);
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources.map(({source}) => getStorageBindingCount(source))).toEqual([6, 8]);
  expect(sources[1].constants).toMatchObject({
    FIRST_WIDTH: 6,
    SECOND_HEIGHT: 4,
    INVOCATION_COUNT: 3
  });
  expect(sources[0].source).toContain('loadViewAToViewB(viewAToViewBOffset)');
  expect(sources[1].source).toContain('unprojectPinhole(pixelA, 1.0, firstIntrinsics)');

  const prediction = new GPUCrossViewPointQuery({
    ...props,
    id: 'cross-view-prediction',
    firstGrid: {width: 6, height: 3},
    firstDepth: {...props.firstDepth, validity: undefined},
    secondDepth: undefined,
    output: {...props.output, epipolarLines: view('float32x3', 3)}
  });
  const predictionSources = getGPUCommandNodeKernelSources(prediction.getCommandNodes(graph));
  expect(predictionSources.map(({source}) => getStorageBindingCount(source))).toEqual([6, 6]);
  expect(predictionSources[1].source).toContain('getEpipolarLine');
  expect(predictionSources[1].source).not.toContain('secondValues');
  expect(sources[1].source).not.toContain('epipolarLines');
  // Inspect the ordering too: some devices happen to return infinity after overflow and
  // would pass the headless invalid-row assertion with only a post-divide finite check.
  const querySource = sources[1].source;
  const guardIndex = querySource.indexOf('any(abs(numerator) >');
  expect(guardIndex).toBeGreaterThan(-1);
  expect(querySource.indexOf('numerator / depthB')).toBeGreaterThan(guardIndex);
  for (const {id, source} of [...sources, ...predictionSources]) {
    expect(new WgslReflect(source).entry.compute, id).toHaveLength(1);
  }
});

it('declares the logical operation with named destinations in both modes', () => {
  const props: CrossViewPointQueryOperationProps = {
    queryCount: 3,
    firstGrid: {width: 6, height: 3},
    secondGrid: {width: 7, height: 4},
    queryPixels: 'queries',
    firstDepth: {values: 'depthA', validity: 'depthMaskA'},
    secondDepth: {values: 'depthB'},
    viewAToViewB: 'pose',
    parameters: 'calibration',
    output: {
      pixels: 'projection',
      rowStatus: 'classification',
      status: {complete: 'complete', approximation: 'approximation'}
    }
  };
  expect(() => new GPUCrossViewPointQueryOperation(props)).not.toThrow();
  expect(
    () =>
      new GPUCrossViewPointQueryOperation({
        ...props,
        secondDepth: undefined,
        output: {...props.output, epipolarLines: 'lines'}
      })
  ).not.toThrow();
  expect(
    () =>
      new GPUCrossViewPointQueryOperation({
        ...props,
        secondDepthPropagatedFraction: 'propagatedFraction'
      })
  ).toThrow(/^cross-view-point-query secondDepthPropagatedFraction requires secondDepth\.validity/);
  const observed = new GPUCrossViewPointQueryOperation({
    ...props,
    secondDepth: {...props.secondDepth, values: 'depthB', validity: 'depthMaskB'},
    secondDepthPropagatedFraction: 'propagatedFraction'
  });
  expect(observed.inputs['secondDepthPropagatedFraction']).toBe('propagatedFraction');
  expect(() => new GPUCrossViewPointQueryOperation({...props, queryCount: 0})).toThrow(
    /^cross-view-point-query queryCount.*1.*1048576/
  );
  expect(
    () =>
      new GPUCrossViewPointQueryOperation({
        ...props,
        output: {...props.output, pixels: 'queries'}
      })
  ).toThrow(/^cross-view-point-query outputs\.pixels.*no other port uses/);

  const invalidCases = [
    [{firstDepth: 42}, 'firstDepth must supply a values name in an object'],
    [{secondDepth: 42}, 'secondDepth must supply a values name in an object when provided'],
    [{output: 42}, 'output must supply pixels, rowStatus and status names in an object'],
    [
      {output: {...props.output, status: 42}},
      'output.status must supply complete and approximation names in an object'
    ],
    [{spatialContext: 42}, 'spatialContext must be an object when provided']
  ] as const;
  for (const [changes, message] of invalidCases) {
    expect(
      () =>
        new GPUCrossViewPointQueryOperation({
          ...props,
          ...changes
        } as unknown as CrossViewPointQueryOperationProps)
    ).toThrow(`cross-view-point-query ${message}`);
  }
  expect(
    () => new GPUCrossViewPointQueryOperation(42 as unknown as CrossViewPointQueryOperationProps)
  ).toThrow(/^cross-view-point-query props must be an object/);
});

it('independently derives the hidden answer and raster boundaries in the two-plane scene', () => {
  expect(GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS).toEqual(REFERENCE_STATUS);
  const fixture = makeTwoPlaneFixture();
  const classify = (column: number, row: number) => referenceCrossViewPoint(fixture, [column, row]);
  expect(classify(2, 0)).toMatchObject({pixel: [4, 0], status: REFERENCE_STATUS.hidden});
  expect(classify(3, 0)).toMatchObject({pixel: [5, 0], status: REFERENCE_STATUS.visible});
  expect(classify(0.25, 0)).toMatchObject({pixel: [3.25, 0], status: REFERENCE_STATUS.visible});
  expect(classify(1.5, 0)).toMatchObject({pixel: [3.5, 0], status: REFERENCE_STATUS.hidden});
  expect(classify(4, 2)).toMatchObject({pixel: [6, 2], status: REFERENCE_STATUS.unavailable});
  expect(classify(4.5, 1)).toMatchObject({pixel: [6.5, 1], status: REFERENCE_STATUS.outsideImage});
  expect(classify(0.5 - 2 ** -25, 2).status).toBe(REFERENCE_STATUS.unavailable);
  expect(classify(0.5, 2).status).toBe(REFERENCE_STATUS.visible);
  expect(fixture.queryPixels.slice(128)).toEqual(Float32Array.of(2.5, 0, 4.25, 1, 4, 2));
  expect(classify(2.5, 0)).toMatchObject({pixel: [4.5, 0], status: REFERENCE_STATUS.visible});
  fixture.relativeDepthTolerance = 1;
  expect(classify(2, 0).status).toBe(REFERENCE_STATUS.visible);
});

it('places the projected point on the oblique epipolar line and keeps the line at a depth hole', () => {
  const fixture = makeEpipolarFixture();
  const predicted = referenceCrossViewPoint(fixture, [3, 2]);
  expect(predicted.status).toBe(REFERENCE_STATUS.predicted);
  expect(predicted.pixel).toEqual([Math.fround(-0.4), Math.fround(2.8)]);
  for (const [index, value] of [-1, -8, 22].entries()) {
    expect(predicted.line[index]).toBeCloseTo(value / Math.sqrt(65), 12);
  }
  const missing = referenceCrossViewPoint(fixture, [2, 2]);
  expect(missing.status).toBe(REFERENCE_STATUS.unavailable);
  expect(missing.pixel).toEqual([NaN, NaN]);
  expect(missing.line.every(Number.isFinite)).toBe(true);
  // This is within the geometry footprint and outside the matrix-mode feature-search centre domain.
  const edge = referenceCrossViewPoint(fixture, [-0.25, 1]);
  expect(edge.status).toBe(REFERENCE_STATUS.unavailable);
  expect(edge.line.every(Number.isFinite)).toBe(true);
  fixture.viewAToViewB = IDENTITY_TRANSFORM;
  expect(referenceCrossViewPoint(fixture, [3, 2]).line).toEqual([NaN, NaN, NaN]);
  fixture.viewAToViewB = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -4);
  expect(referenceCrossViewPoint(fixture, [1, 1])).toMatchObject({
    pixel: [NaN, NaN],
    line: [NaN, NaN, NaN],
    status: REFERENCE_STATUS.outsideImage
  });
});

it('uses the side of a depth edge given by the original pixel for identical cameras', () => {
  const fixture = makeIdentityDepthEdgeFixture();
  for (const column of [0.5 - 2 ** -25, 0.5]) {
    expect(referenceCrossViewPoint(fixture, [column, 0])).toMatchObject({
      pixel: [column, 0],
      status: REFERENCE_STATUS.visible
    });
  }
});

it('keeps the two sides of a column tie separate through pure vertical translation', () => {
  const fixture = makeVerticalTranslationDepthEdgeFixture();
  const justBelowTie = 0.5 - 2 ** -25;
  expect(referenceCrossViewPoint(fixture, [justBelowTie, 0])).toMatchObject({
    pixel: [justBelowTie, 1],
    status: REFERENCE_STATUS.visible
  });
  expect(referenceCrossViewPoint(fixture, [0.5, 0])).toMatchObject({
    pixel: [0.5, 1],
    status: REFERENCE_STATUS.hidden
  });
});

it('projects the integer-centred principal pixel through different focal lengths', () => {
  expect(referenceCrossViewPoint(makeIntegerPixelCentreFixture(), [0, 0])).toMatchObject({
    pixel: [1, 0],
    status: REFERENCE_STATUS.visible
  });
});

it('combines B depth validity and provenance in a separate pass within the binding budget', () => {
  const {props, graph, view} = makeProps();
  const observed = new GPUCrossViewPointQuery({
    ...props,
    secondDepthPropagatedFraction: view('float32', 28)
  });
  const nodes = observed.getCommandNodes(graph);
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(nodes).toHaveLength(observed.estimatedCommandNodeCount);
  expect(sources.map(({source}) => getStorageBindingCount(source))).toEqual([6, 3, 8]);
  expect(sources[1].constants).toMatchObject({INVOCATION_COUNT: 28});
  expect(sources[1].source).toContain('depthValidity[depthValidityOffset + index] != 0u && fresh');
  expect(sources[2].source).toContain('secondValidity[secondValidityOffset + observedIndex]');
  for (const {source} of sources) {
    expect(new WgslReflect(source).entry.compute).toHaveLength(1);
  }

  const fixture = makeObservedDepthFixture();
  expect([0, 1, 2, 3].map(column => referenceCrossViewPoint(fixture, [column, 0]).status)).toEqual([
    REFERENCE_STATUS.hidden,
    REFERENCE_STATUS.unavailable,
    REFERENCE_STATUS.unavailable,
    REFERENCE_STATUS.unavailable
  ]);
  expect(referenceCrossViewPoint(fixture, [1, 0]).pixel).toEqual([1, 0]);
});

it('uses transformed axial depth and refuses an offset above the float32 projection limit', () => {
  const fixture = makePrincipalPointFixture();
  for (const [translationZ, status] of [
    [1, REFERENCE_STATUS.hidden],
    [-1, REFERENCE_STATUS.visible]
  ] as const) {
    fixture.viewAToViewB[11] = translationZ;
    expect(referenceCrossViewPoint(fixture, [0, 0])).toMatchObject({pixel: [0, 0], status});
  }
  fixture.viewAToViewB[11] = 0;
  fixture.first.depth[0] = 2 ** -100;
  fixture.viewAToViewB[3] = 2 ** 26;
  expect(referenceCrossViewPoint(fixture, [0, 0])).toMatchObject({
    pixel: [2 ** 126, 0],
    status: REFERENCE_STATUS.outsideImage
  });
  fixture.viewAToViewB[3] = 2 ** 40;
  expect(referenceCrossViewPoint(fixture, [0, 0])).toMatchObject({
    pixel: [NaN, NaN],
    status: REFERENCE_STATUS.invalidInput
  });
});

it('withholds lines whose scaled camera-plane normal falls below 1e-6', () => {
  const fixture = makeEpipoleCutoffFixture();
  const below = referenceCrossViewPoint(fixture, [2 ** -22, 0]);
  const above = referenceCrossViewPoint(fixture, [2 ** -19, 0]);
  // The baseline and rays have unit max norm and their cross product is (0, column, 0).
  expect(below.status).toBe(REFERENCE_STATUS.predicted);
  expect(below.line).toEqual([NaN, NaN, NaN]);
  expect(above.status).toBe(REFERENCE_STATUS.predicted);
  expect(above.line.map(Math.abs)).toEqual([0, 1, 0]);
});
