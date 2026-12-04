// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getGPUSpatialContextCompatibility} from '../../../src/analysis-core/contracts/spatial-context';
import {
  GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT,
  GPUPointCloudCoordinateViews,
  type GPUPointCloudCoordinateViewsProps
} from '../../../src/pointcloud-analysis/coordinate-views/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  ABSOLUTE_CROP_CONTEXT,
  CLOUD_ORIGIN,
  GEOGRAPHIC_CROP_CONTEXT,
  evaluateCloudFixture,
  makeCloudFixture,
  makeCloudSpatialContext
} from './pointcloud-coordinate-views-reference';

function makeViews(pointCount = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    id: 'fixture-coordinate-views',
    positions: view('xyz', 'float32x3', pointCount),
    mask: view('mask', 'uint32', pointCount),
    pointCount: view('point-count', 'uint32', 1),
    output: {
      positions: view('xy', 'float32x2', pointCount),
      elevations: view('elevations', 'float32', pointCount),
      sourceRows: view('source-rows', 'uint32', pointCount),
      validity: view('validity', 'uint32', pointCount),
      elevationValidity: view('elevation-validity', 'uint32', pointCount),
      status: {complete: view('complete', 'uint32', 1)}
    }
  } satisfies GPUPointCloudCoordinateViewsProps;
  return {graph, props, view};
}

it('derives the closed crop and north-up nearest samples on a hand-checkable fixture', () => {
  const fixture = makeCloudFixture();
  const result = evaluateCloudFixture(fixture, fixture.points.length);
  expect(result.cropRows).toEqual([0, 1, 3, 7, 8, 10]);
  expect(result.croppedParentRows).toEqual([8, 2, 14, 13, 1, 15]);
  expect(result.croppedIntensities).toEqual([91, 72, 47, 56, 25, 12]);
  expect(result.rows.map(row => row.sample)).toEqual([
    150,
    152,
    132,
    130,
    NaN,
    NaN,
    NaN,
    152,
    140,
    NaN,
    150,
    NaN
  ]);
  expect(result.rows.map(row => row.validity)).toEqual([1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0]);
  expect(result.rows.map(row => row.elevationValidity)).toEqual([
    1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1
  ]);
  expect(result.rows[10].elevation).toBe(-0);
  expect(result.rows[11]).toMatchObject({
    position: [NaN, NaN],
    validity: 0,
    elevation: 11,
    elevationValidity: 1,
    sample: NaN
  });
  const shortened = evaluateCloudFixture(fixture, 2);
  expect(shortened.cropRows).toEqual([0, 1]);
  expect(shortened.rows[2]).toMatchObject({position: [NaN, NaN], elevation: NaN, row: 2});
  expect(evaluateCloudFixture(fixture, fixture.points.length + 1).complete).toBe(0);
});

it('requires packed views of the declared formats and exact row counts', () => {
  const {props, view} = makeViews();
  expect(() => new GPUPointCloudCoordinateViews({...props, positions: undefined as never})).toThrow(
    'fixture-coordinate-views positions must be a data graph view of float32x3'
  );
  expect(() => new GPUPointCloudCoordinateViews({...props, output: undefined as never})).toThrow(
    'fixture-coordinate-views output must contain packed destinations'
  );
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        output: {...props.output, status: undefined as never}
      })
  ).toThrow('fixture-coordinate-views output.status must contain a one-row uint32 complete view');
  const wrongFormat = view('wrong-format', 'float32', 3);
  expect(
    () => new GPUPointCloudCoordinateViews({...props, positions: wrongFormat as never})
  ).toThrow('fixture-coordinate-views positions must have format float32x3');
  for (const name of ['mask', 'pointCount'] as const) {
    expect(() => new GPUPointCloudCoordinateViews({...props, [name]: wrongFormat})).toThrow(
      `fixture-coordinate-views ${name} must have format uint32`
    );
  }
  expect(
    () => new GPUPointCloudCoordinateViews({...props, mask: view('short-mask', 'uint32', 2)})
  ).toThrow('fixture-coordinate-views mask must have 3 rows');
  expect(
    () => new GPUPointCloudCoordinateViews({...props, pointCount: view('long-count', 'uint32', 2)})
  ).toThrow('fixture-coordinate-views pointCount must have 1 rows');
  const wrongOutput = view('wrong-output', 'float32x3', 3);
  for (const name of [
    'positions',
    'elevations',
    'sourceRows',
    'validity',
    'elevationValidity'
  ] as const) {
    const output = props.output[name];
    expect(
      () =>
        new GPUPointCloudCoordinateViews({...props, output: {...props.output, [name]: wrongOutput}})
    ).toThrow(`fixture-coordinate-views output.${name} must have format ${output.format}`);
    expect(
      () =>
        new GPUPointCloudCoordinateViews({
          ...props,
          output: {...props.output, [name]: view(`short-${name}`, output.format, 2)}
        })
    ).toThrow(`fixture-coordinate-views output.${name} must have 3 rows`);
  }
  const stridedAlias = {...props.output.positions, buffer: props.positions.buffer, byteStride: 12};
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        output: {...props.output, positions: stridedAlias}
      })
  ).toThrow(
    'fixture-coordinate-views output.positions must be packed, uint32-aligned float32x2 GPU data'
  );
  const unaligned = {...props.positions, byteOffset: 2};
  expect(() => new GPUPointCloudCoordinateViews({...props, positions: unaligned})).toThrow(
    'fixture-coordinate-views positions must be packed, uint32-aligned float32x3 GPU data'
  );
  const maximum = GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT;
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        positions: {...props.positions, length: maximum + 1}
      })
  ).toThrow(`fixture-coordinate-views positions.length must be an integer in [0, ${maximum}]`);
});

it('refuses unsupported status words, incorrectly shaped status, and writable aliasing', () => {
  const {props, view} = makeViews();
  const makeWithComplete = (complete: typeof props.output.status.complete) =>
    new GPUPointCloudCoordinateViews({...props, output: {...props.output, status: {complete}}});
  expect(() => makeWithComplete(undefined as never)).toThrow(
    'fixture-coordinate-views output.status.complete must be a data graph view of uint32'
  );
  expect(() => makeWithComplete(view('wrong-complete', 'float32', 1) as never)).toThrow(
    'fixture-coordinate-views output.status.complete must have format uint32'
  );
  expect(() => makeWithComplete(view('long-complete', 'uint32', 2))).toThrow(
    'fixture-coordinate-views output.status.complete must have 1 rows'
  );
  const status = {...props.output.status, overflow: view('unwritten-overflow', 'uint32', 1)};
  expect(
    () => new GPUPointCloudCoordinateViews({...props, output: {...props.output, status}})
  ).toThrow(
    'fixture-coordinate-views output.status.overflow has no writer; supported fields: complete'
  );
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        output: {...props.output, sourceRows: props.mask}
      })
  ).toThrow(
    'fixture-coordinate-views outputs must not share buffers with inputs: output.sourceRows conflicts with mask'
  );
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        output: {...props.output, validity: props.output.sourceRows}
      })
  ).toThrow(
    'fixture-coordinate-views output.sourceRows chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
  );
});

it('snapshots the float64 origin, planar frame and caller port maps', () => {
  const {graph, props, view} = makeViews();
  const spatialContext = makeCloudSpatialContext();
  const origin: [number, number, number] = [...CLOUD_ORIGIN];
  const originalRows = props.output.sourceRows;
  const originalStatus = props.output.status.complete;
  const split = new GPUPointCloudCoordinateViews({...props, origin, spatialContext});
  origin[0] = 0;
  spatialContext.frame!.origin![1] = 0;
  props.output.sourceRows = view('replacement-rows', 'uint32', 1);
  props.output.status.complete = view('replacement-status', 'uint32', 2);
  expect(split.origin).toEqual(CLOUD_ORIGIN);
  expect(split.spatialContext.frame?.origin).toEqual(CLOUD_ORIGIN.slice(0, 2));
  expect(split.output.sourceRows).toBe(originalRows);
  expect(split.output.status.complete).toBe(originalStatus);

  const nodes = split.getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  const source = sources.get('fixture-coordinate-views-split');
  expect(source).toContain('sourcePositionsOffset + 3u * index');
  expect(source).toContain('positionsOutOffset + 2u * index');
  expect(source).toContain('sourceRowsOut[sourceRowsOutOffset + index] = index;');
  expect(source).toContain('let elevationValid = isFiniteValueBits(elevationWord);');
  expect(sources.get('fixture-coordinate-views-completeness')).toContain(
    'pointCount[pointCountOffset] <= POINT_CAPACITY'
  );
  expect(() => split.getCommandNodes(makeViews().graph)).toThrow(
    'fixture-coordinate-views views must belong to the target graph'
  );
});

it('refuses malformed origins, unrepresentable offsets and unsupported contexts', () => {
  const {props} = makeViews();
  expect(new GPUPointCloudCoordinateViews(props).origin).toEqual([0, 0, 0]);
  const spatialContext = makeCloudSpatialContext();
  expect(new GPUPointCloudCoordinateViews({...props, spatialContext}).origin).toEqual([
    CLOUD_ORIGIN[0],
    CLOUD_ORIGIN[1],
    0
  ]);
  expect(() => new GPUPointCloudCoordinateViews({...props, origin: [0, 1] as never})).toThrow(
    'fixture-coordinate-views origin must contain three float64 coordinates'
  );
  expect(() => new GPUPointCloudCoordinateViews({...props, origin: [0, 1, Infinity]})).toThrow(
    'fixture-coordinate-views origin[2] must be a finite float64 number'
  );
  expect(
    () => new GPUPointCloudCoordinateViews({...props, origin: [0, 0, 0], spatialContext})
  ).toThrow(
    'fixture-coordinate-views origin XY must equal spatialContext.frame.origin for a relative storage frame'
  );
  const originError =
    'fixture-coordinate-views origin XY must be [0, 0] unless spatialContext.frame can declare a relative storage origin';
  expect(() => new GPUPointCloudCoordinateViews({...props, origin: [100, 0, 0]})).toThrow(
    originError
  );
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        origin: [100, 0, 0],
        spatialContext: GEOGRAPHIC_CROP_CONTEXT
      })
  ).toThrow(originError);
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        origin: [100, 0, 0],
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {
            id: 'local-projection',
            kind: 'local-azimuthal-equidistant',
            anchor: 'projection-center',
            precision: 'float32-origin-relative',
            origin: [-73, 40]
          }
        }
      })
  ).toThrow(originError);
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        spatialContext: {coordinateSpace: 'topology-only', metric: 'none'}
      })
  ).toThrow('fixture-coordinate-views does not support topology-only coordinates');
  expect(
    () =>
      new GPUPointCloudCoordinateViews({
        ...props,
        spatialContext: {...GEOGRAPHIC_CROP_CONTEXT, metric: 'great-circle'}
      })
  ).toThrow('fixture-coordinate-views does not support the great-circle metric');
});

it('publishes a relative CRS frame and preserves a zero-offset geographic context', () => {
  const {props} = makeViews();
  const relative = new GPUPointCloudCoordinateViews({
    ...props,
    origin: [100, 0, 0],
    spatialContext: ABSOLUTE_CROP_CONTEXT
  });
  expect(relative.spatialContext.frame).toEqual({
    ...ABSOLUTE_CROP_CONTEXT.frame,
    origin: [100, 0],
    anchor: 'relative-origin',
    precision: 'float32-origin-relative'
  });
  expect(relative.spatialContext.frame?.id).toBe(ABSOLUTE_CROP_CONTEXT.frame.id);
  expect(getGPUSpatialContextCompatibility(relative.spatialContext, ABSOLUTE_CROP_CONTEXT)).toEqual(
    {compatible: false, reason: 'relative storage origins differ'}
  );
  expect(ABSOLUTE_CROP_CONTEXT.frame).not.toHaveProperty('origin');
  const geographic = new GPUPointCloudCoordinateViews({
    ...props,
    spatialContext: GEOGRAPHIC_CROP_CONTEXT
  });
  expect(geographic.origin).toEqual([0, 0, 0]);
  expect(geographic.spatialContext).toEqual(GEOGRAPHIC_CROP_CONTEXT);
});

it('declares only scalar publication for an empty source view', () => {
  const {graph, props} = makeViews(0);
  const split = new GPUPointCloudCoordinateViews({
    ...props,
    pointCount: undefined,
    mask: undefined
  });
  const nodes = split.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual(['fixture-coordinate-views-completeness']);
  expect(getParsedKernelSources(nodes).get(nodes[0].id)).toContain(
    'completeOut[completeOutOffset] = 1u;'
  );
});
