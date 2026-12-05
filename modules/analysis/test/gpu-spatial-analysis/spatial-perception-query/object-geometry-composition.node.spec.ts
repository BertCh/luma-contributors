// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  readMolmoGrounding,
  SpatialPerceptionQuery,
  type SpatialQueryPixel
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/index';
import {
  combineQueryStatus,
  getBoxDistanceStatus
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-objects';
import {
  getCompositionReference,
  makeBoxSamples,
  MEDIA
} from './object-geometry-composition-fixture';

it('derives the rotated asymmetric boxes and off-axis metric attributes from the fixed samples', () => {
  const reference = getCompositionReference(makeBoxSamples());
  expect(reference.boxes).toEqual([
    {lower: [0, 0, 6], upper: [2, 4, 7], center: [1, 2, 6.5]},
    {lower: [0, -5, 6], upper: [2, -1, 7], center: [1, -3, 6.5]}
  ]);
  expect(reference.clearance).toBe(1);
  expect(reference.sampleDepth).toBe(4);
  expect(reference.sampleRange).toBe(5);
  expect(reference.sampleDistance).toBe(3);
});

it('routes box measurements to the pair publication and relation requests to the scene publication', async () => {
  const {clearance} = getCompositionReference(makeBoxSamples());
  const query = new SpatialPerceptionQuery({
    openQuery: () => ({
      objectDistance(first, second) {
        expect([first, second]).toEqual([0, 27]);
        return {read: () => ({value: {distanceMeters: clearance}, status: {complete: 1}})};
      },
      objectRelations(first, second) {
        expect([first, second]).toEqual([0, 27]);
        return {
          read: () => ({
            value: {distanceMeters: clearance, relations: ['left']},
            status: {complete: 0, invalidCount: 1}
          })
        };
      },
      submit() {},
      close() {}
    })
  });
  expect(
    await query.dispatch({
      name: 'measure',
      arguments: {a: {kind: 'object', objectId: 0}, b: {kind: 'object', objectId: 27}}
    })
  ).toEqual({
    name: 'measure',
    value: {kind: 'box-to-box', distanceMeters: 1},
    status: {complete: 1}
  });
  expect(await query.dispatch({name: 'relate', arguments: {a: 0, b: 27}})).toMatchObject({
    value: {relations: ['left'], distanceMeters: 1},
    status: {complete: 0, invalidCount: 1}
  });
});

it('retains the largest invalid count from overlapping stage reports and clears pair completeness', () => {
  expect(combineQueryStatus({}, {}).invalidCount).toBeUndefined();
  expect(combineQueryStatus({}, {invalidCount: 0}).invalidCount).toBe(0);
  expect(combineQueryStatus({invalidCount: 2}, {invalidCount: 0}).invalidCount).toBe(2);
  expect(combineQueryStatus({invalidCount: 1}, {invalidCount: 3}).invalidCount).toBe(3);
  expect(getBoxDistanceStatus({invalidCount: 1}, true)).toMatchObject({
    complete: 0,
    invalidCount: 1
  });
});

it('writes original-media edge coordinates once and carries native axial depth into grounding', async () => {
  const {sampleDepth, sampleDistance} = getCompositionReference(makeBoxSamples());
  const query = new SpatialPerceptionQuery<SpatialQueryPixel>({
    openQuery: () => ({
      samplePoint: point => point,
      pointDistance: (first, second) => ({
        read: () => ({
          value: {
            distanceMeters: sampleDistance,
            depthPoints: [first, second].map(({x, y}) => ({
              mm_ix: 0,
              x,
              y,
              media: MEDIA,
              pixelOrigin: 'center',
              depth: sampleDepth
            }))
          },
          status: {complete: 1}
        })
      }),
      submit() {},
      close() {}
    })
  });
  const request = {
    name: 'measure',
    arguments: {
      a: {kind: 'point', point: {x: 5, y: 1, view: 'source'}},
      b: {kind: 'point', point: {x: 6, y: 1, view: 'source'}}
    }
  } as const;
  const native = await query.dispatch(request);
  expect(native.value.depthPoints?.[0]).toMatchObject({
    x: 5,
    y: 1,
    depth: 4,
    pixelOrigin: 'center'
  });
  const grounding = readMolmoGrounding(await query.dispatchGrounding(request));
  expect(grounding.multi_modal[0]).toMatchObject({
    type: 'points_3d',
    coordinates: [
      {x: 5.5, y: 1.5, x_norm: 5.5 / 12, y_norm: 1.5 / 4, depth: 4},
      {x: 6.5, y: 1.5, x_norm: 6.5 / 12, y_norm: 1.5 / 4, depth: 4}
    ]
  });
});
