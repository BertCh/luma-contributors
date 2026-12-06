// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  decodeCocoMaskRuns,
  encodeCocoLabelMask
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/coco-mask-rle';
import {
  readMolmoGrounding,
  writeMolmoGrounding,
  type MolmoGroundingDocument
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/molmo-grounding';
import {formatSpatialPerceptionGrounding} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-query-grounding';
import {LABEL_RLE, LABEL_RUNS, LABELS} from './spatial-query-oracle';

const PIXEL = {mm_ix: 1, x: 30, y: 40, x_norm: 0.3, y_norm: 0.8} as const;
const CAMERA_CENTER = [0, 1, 4] as const;
const ROTATION = [
  [0, -1, 0],
  [1, 0, 0],
  [0, 0, 1]
] as const;

it('round-trips every supported Ai2 grounding type, including null and omitted data', () => {
  const fixture = {
    type: 'text',
    text: 'Fixture <points id="1">seat</points>',
    multi_modal: [
      {
        type: 'points',
        grounding_id: 1,
        label: 'seat',
        confidence: 0,
        ordered: false,
        coordinates: [PIXEL]
      },
      {
        type: 'points_3d',
        label: null,
        coordinates: [
          {...PIXEL, depth: 4},
          {...PIXEL, depth: -1}
        ]
      },
      {
        type: 'points_normal',
        confidence: null,
        coordinates: [
          {...PIXEL, nx: 0, ny: -1, nz: 0},
          {...PIXEL, nx: null, ny: null, nz: null}
        ],
        flags: [1, 1]
      },
      {
        type: 'segmentation',
        masks: [LABEL_RLE, {...LABEL_RLE, counts: LABEL_RUNS}],
        mm_ids: [0, 1]
      },
      {
        type: 'bounding_boxes_3d',
        K: null,
        coordinates: [
          {
            mm_ix: 1,
            center_2d: [30, 40],
            depth: 4,
            size: [2, 3, 1],
            rotation: ROTATION,
            center: CAMERA_CENTER,
            camera_center: CAMERA_CENTER,
            time: null,
            object_id: null,
            bbox_2d: null,
            bbox_2d_norm: null,
            mask_2d: null
          },
          {
            mm_ix: 0,
            center_2d: [12, 15],
            depth: 4,
            size: [2, 3, 1],
            center: null,
            rotation: ROTATION
          }
        ]
      },
      {type: 'camera_intrinsics', label: null, coordinates: [{mm_ix: 1, hfov: 90, vfov: 45}]},
      {type: 'video_points', coordinates: [{...PIXEL, mm_ix: 0, time: 0.25}]},
      {
        type: 'video_tracks',
        coordinates: [
          {...PIXEL, mm_ix: 0, time: 0, object_id: 7},
          {...PIXEL, mm_ix: 0, time: 0.5, object_id: 27}
        ]
      }
    ]
  } as const satisfies MolmoGroundingDocument;
  const fixtureJSON = JSON.stringify({...fixture, fixture_annotation: 'preserved'});
  const read = readMolmoGrounding(fixtureJSON);
  expect(read.multi_modal).toEqual(fixture.multi_modal);
  expect(JSON.parse(writeMolmoGrounding(read))).toEqual({
    ...fixture,
    fixture_annotation: 'preserved',
    multi_modal: fixture.multi_modal.map(element =>
      element.type === 'segmentation' ? {...element, masks: [LABEL_RLE, LABEL_RLE]} : element
    )
  });
  expect(
    readMolmoGrounding({type: 'text', text: 'No grounding', multi_modal: []}).multi_modal
  ).toEqual([]);
});

it('validates malformed fixture fields before admitting them to the evaluation boundary', () => {
  const base = {type: 'text', text: '', multi_modal: []};
  const readElement = (element: unknown) => readMolmoGrounding({...base, multi_modal: [element]});
  expect(() => readMolmoGrounding('{')).toThrow(
    'spatial-perception-query grounding document must be valid JSON'
  );
  expect(() => readMolmoGrounding([])).toThrow('grounding document must be an object');
  expect(() => readMolmoGrounding({...base, type: 'points'})).toThrow('document type must be text');
  expect(() => readMolmoGrounding({...base, text: 1})).toThrow('document text must be a string');
  expect(() => readMolmoGrounding({...base, multi_modal: null})).toThrow(
    'multi_modal must be an array'
  );
  expect(() => readElement(null)).toThrow('must be a grounding object');
  expect(() => readElement({type: 'toString'})).toThrow(
    'type must be a supported Molmo grounding type'
  );
  expect(() => readElement({type: 'points', confidence: 1.01})).toThrow(
    'confidence must be in [0, 1] or null'
  );
  expect(() => readElement({type: 'points', label: 5})).toThrow('label must be text or null');
  expect(() => readElement({type: 'points', grounding_id: -1})).toThrow(
    'grounding_id must be a nonnegative safe integer'
  );
  expect(() => readElement({type: 'points', text: null})).toThrow('text must be a string');
  expect(() => readElement({type: 'points', coordinates: null})).toThrow(
    'coordinates must be an array'
  );
  expect(() => readElement({type: 'points', ordered: 1, coordinates: [PIXEL]})).toThrow(
    'ordered must be boolean'
  );
  expect(() =>
    readElement({type: 'points_3d', coordinates: [{...PIXEL, depth: Infinity}]})
  ).toThrow('valid points_3d fields');
  expect(() =>
    readElement({type: 'points_normal', coordinates: [{...PIXEL, nx: null, ny: 1, nz: null}]})
  ).toThrow('valid points_normal fields');
  expect(() =>
    readElement({type: 'points_normal', coordinates: [{...PIXEL, nx: 0, ny: 1, nz: 0}], flags: []})
  ).toThrow('flags must contain one nonnegative integer per normal or be null');
  expect(() => readElement({type: 'bounding_boxes_3d', coordinates: [], K: [1, 0, 0]})).toThrow(
    'K must be a finite 3x3 matrix or null'
  );
  expect(() => readElement({type: 'video_tracks', coordinates: [{...PIXEL, time: 0}]})).toThrow(
    'valid video_tracks fields'
  );
  expect(() =>
    readElement({type: 'camera_intrinsics', coordinates: [{mm_ix: 0, hfov: 180, vfov: 90}]})
  ).toThrow('valid camera_intrinsics fields');
  expect(() => readElement({type: 'segmentation', masks: null})).toThrow('masks must be an array');
  expect(() => readElement({type: 'segmentation', masks: [LABEL_RLE], mm_ids: []})).toThrow(
    'mm_ids must contain one nonnegative media index per mask or be null'
  );
  expect(() => readElement({type: 'segmentation', masks: [null]})).toThrow(
    'must be a COCO RLE object'
  );
  expect(() => readElement({type: 'segmentation', masks: [{size: [4], counts: '4'}]})).toThrow(
    'size must be a [height, width] integer pair'
  );
  expect(() => readElement({type: 'segmentation', masks: [{size: [1, 1], counts: [1.5]}]})).toThrow(
    'counts must be a compressed string or nonnegative integer runs'
  );
});

it('encodes COCO counts in column order with signed deltas after the third run', () => {
  expect(encodeCocoLabelMask(LABELS, 4, 3, 7)).toEqual(LABEL_RLE);
  expect(decodeCocoMaskRuns(LABEL_RLE)).toEqual(LABEL_RUNS);
  expect(decodeCocoMaskRuns({size: [3, 4], counts: LABEL_RUNS})).toEqual(LABEL_RUNS);
  expect(encodeCocoLabelMask(LABELS, 4, 3, 99)).toEqual({size: [3, 4], counts: '<'});
  expect(encodeCocoLabelMask(new Uint32Array(33), 33, 1, 0)).toEqual({
    size: [1, 33],
    counts: '0Q1'
  });
  expect(decodeCocoMaskRuns({size: [1, 2 ** 31], counts: 'PPPPPP2'})).toEqual([2 ** 31]);
});

it('writes escaped markers with matching IDs, metric box coordinates and view metadata', () => {
  const document = formatSpatialPerceptionGrounding({
    name: 'describeScene',
    value: {
      objects: [
        {
          objectId: 27,
          className: 'seat <left> & back',
          confidence: 0,
          point: {...PIXEL, x: 29.5, y: 39.5, media: {kind: 'image', width: 100, height: 50}},
          box: {
            mm_ix: 1,
            center_2d: [29.5, 39.5],
            depth: 4,
            size: [2, 3, 1],
            rotation: ROTATION,
            camera_center: CAMERA_CENTER
          }
        }
      ],
      cameraIntrinsics: [{mm_ix: 1, hfov: 90, vfov: 45}]
    },
    status: {complete: 1}
  });
  const wire = readMolmoGrounding(writeMolmoGrounding(document));
  expect(wire.text).toContain('<points id="1">seat &lt;left&gt; &amp; back</points>');
  expect(wire.text).toContain('<box3d id="2">seat &lt;left&gt; &amp; back</box3d>');
  expect(wire.multi_modal).toMatchObject([
    {type: 'points', grounding_id: 1, confidence: 0, coordinates: [PIXEL]},
    {
      type: 'bounding_boxes_3d',
      grounding_id: 2,
      confidence: 0,
      coordinates: [
        {object_id: 27, center_2d: [30, 40], center: CAMERA_CENTER, camera_center: CAMERA_CENTER}
      ]
    },
    {type: 'camera_intrinsics', coordinates: [{mm_ix: 1, hfov: 90, vfov: 45}]}
  ]);
});

it('compresses nested box masks on write and rejects conflicting camera centers', () => {
  const baseBox = {
    mm_ix: 0,
    center_2d: [0, 0],
    depth: 4,
    size: [2, 3, 1],
    rotation: ROTATION
  } as const;
  const coordinate = {
    ...baseBox,
    camera_center: CAMERA_CENTER,
    mask_2d: {size: [1, 1], counts: [0, 1]}
  } as const;
  const document = {
    type: 'text',
    text: '',
    multi_modal: [{type: 'bounding_boxes_3d', coordinates: [coordinate]}]
  } as const;
  expect(readMolmoGrounding(writeMolmoGrounding(document)).multi_modal).toMatchObject([
    {coordinates: [{center: CAMERA_CENTER, mask_2d: {counts: '01'}}]}
  ]);
  expect(() =>
    writeMolmoGrounding({
      ...document,
      multi_modal: [{type: 'bounding_boxes_3d', coordinates: [{...coordinate, center: [0, 1, 5]}]}]
    })
  ).toThrow('center and camera_center must agree');
});

it('rejects wrong mask shape, missing label IDs and malformed counts', () => {
  expect(() => encodeCocoLabelMask(LABELS, 0, 3, 7)).toThrow(
    'label mask size must have positive integer dimensions'
  );
  expect(() => encodeCocoLabelMask(LABELS, 4, 2, 7)).toThrow(
    'labels length must equal width * height'
  );
  expect(() => encodeCocoLabelMask(LABELS, 4, 3, 0xffffffff)).toThrow(
    'objectId must be a uint32 other than the missing ID'
  );
  expect(() => decodeCocoMaskRuns({size: [1, 0], counts: ''})).toThrow(
    'RLE size must have positive integer dimensions'
  );
  expect(() => decodeCocoMaskRuns({size: [3, 4], counts: 'P'})).toThrow(
    'counts must use complete COCO base-32 runs'
  );
  expect(() => decodeCocoMaskRuns({size: [3, 4], counts: 'O'})).toThrow(
    'counts must be nonnegative integer runs within the declared mask size'
  );
  expect(() => decodeCocoMaskRuns({size: [3, 4], counts: '3'})).toThrow(
    'counts must cover exactly height * width pixels'
  );
});

it.each([
  'center',
  'edge'
] as const)('keeps coincident custom box coordinates together for %s origin', pixelOrigin => {
  const box = {
    mm_ix: 0,
    center_2d: [1, 1],
    reference_point_2d: [1, 1],
    bbox_2d: [0, 2, 5, 7],
    depth: 4,
    size: [2, 3, 5],
    rotation: ROTATION,
    pixelOrigin
  } as const;
  const document = formatSpatialPerceptionGrounding({
    name: 'describeScene',
    value: {objects: [{objectId: 11, box}]},
    status: {complete: 1}
  });
  const shift = pixelOrigin === 'center' ? 0.5 : 0;
  expect(readMolmoGrounding(writeMolmoGrounding(document)).multi_modal[0]).toMatchObject({
    type: 'bounding_boxes_3d',
    coordinates: [
      {
        center_2d: [1 + shift, 1 + shift],
        reference_point_2d: [1 + shift, 1 + shift],
        bbox_2d: [shift, 2 + shift, 5 + shift, 7 + shift]
      }
    ]
  });
});

it('round-trips random asymmetric label rasters against column-major membership', () => {
  let seed = 0x9ca5d13b;
  const draw = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed;
  };
  for (let trial = 0; trial < 24; trial++) {
    const width = (trial % 6) + 1;
    const height = Math.floor(trial / 6) * 2 + 1;
    const labels = Uint32Array.from({length: width * height}, () => (draw() >>> 16) % 4);
    const selected = trial % 4;
    const encoded = encodeCocoLabelMask(labels, width, height, selected);
    const decoded = decodeCocoMaskRuns(encoded).flatMap((length, run) =>
      new Array<number>(length).fill(run % 2)
    );
    const expected = Array.from({length: width}, (_, column) =>
      Array.from({length: height}, (_, row) => Number(labels[row * width + column] === selected))
    ).flat();
    expect(encoded.size).toEqual([height, width]);
    expect(decoded).toEqual(expected);
    expect(encodeCocoLabelMask(labels, width, height, selected)).toEqual(encoded);
  }
});

it('retains a video mask timestamp independently of its label pixels', () => {
  const answer = {
    name: 'findObjects',
    value: {objects: [{objectId: 0, className: 'chair'}]},
    status: {complete: 1}
  } as const;
  const exportFrame = (timestampMicroseconds: number) =>
    readMolmoGrounding(
      writeMolmoGrounding(
        formatSpatialPerceptionGrounding(answer, {
          status: {complete: 1},
          value: [
            {
              labels: Uint32Array.of(0),
              width: 1,
              height: 1,
              objectId: 0,
              labelValue: 0,
              mediaIndex: 4,
              timestampMicroseconds
            }
          ]
        })
      )
    ).multi_modal[0];
  expect(exportFrame(0)).toMatchObject({
    type: 'segmentation',
    mm_ids: [4],
    times: [0],
    masks: [{size: [1, 1], counts: '01'}]
  });
  expect(exportFrame(500_000)).toMatchObject({
    type: 'segmentation',
    mm_ids: [4],
    times: [0.5],
    masks: [{size: [1, 1], counts: '01'}]
  });
});

it('refuses to serialize a timestamp that would collide after conversion to clip seconds', () => {
  const timestampMicroseconds = 2n ** 53n + 1n;
  const point = {
    mm_ix: 0,
    x: 0,
    y: 0,
    depth: 3,
    media: {kind: 'video' as const, width: 1, height: 1, timestampMicroseconds}
  };
  expect(() =>
    formatSpatialPerceptionGrounding({
      name: 'measure',
      value: {kind: 'point-to-point', distanceMeters: 0, depthPoints: [point]},
      status: {complete: 1}
    })
  ).toThrow(/spatial-perception-query video grounding timestamp.*microsecond precision/);
});

it('checks microsecond precision for video points, boxes and tracks', () => {
  const document = (timestampMicroseconds: number | bigint) => {
    const point = {
      mm_ix: 0,
      x: 0,
      y: 0,
      media: {kind: 'video' as const, width: 2, height: 3, timestampMicroseconds}
    };
    const box = {
      mm_ix: 0,
      center_2d: [0, 0],
      size: [1, 2, 3],
      rotation: ROTATION,
      depth: 4,
      timestampMicroseconds
    } as const;
    return [
      () =>
        formatSpatialPerceptionGrounding({
          name: 'findObjects',
          value: {objects: [{objectId: 7, point}]},
          status: {}
        }),
      () =>
        formatSpatialPerceptionGrounding({
          name: 'findObjects',
          value: {objects: [{objectId: 7, box}]},
          status: {}
        }),
      () =>
        formatSpatialPerceptionGrounding({
          name: 'track',
          value: {
            objectId: 7,
            frame: 'world',
            samples: [
              {
                timestampMicroseconds,
                position: [0, 1, 4],
                point,
                visibility: 'observed'
              }
            ]
          },
          status: {}
        })
    ];
  };
  for (const timestamp of [0, 500_000, 2n ** 53n]) {
    for (const exportFrame of document(timestamp)) {
      expect(readMolmoGrounding(writeMolmoGrounding(exportFrame())).multi_modal[0]).toMatchObject({
        coordinates: [{time: Number(timestamp) / 1_000_000}]
      });
    }
  }
  for (const exportFrame of document(2n ** 53n + 1n)) {
    expect
      .soft(exportFrame)
      .toThrow(/spatial-perception-query video grounding timestamp.*microsecond precision/);
  }
});

it('rejects malformed optional clip times while retaining zero-time coordinates and masks', () => {
  const readElement = (element: unknown) =>
    readMolmoGrounding({type: 'text', text: '', multi_modal: [element]});
  for (const [type, coordinate] of [
    ['points_3d', {...PIXEL, depth: 4}],
    ['points_normal', {...PIXEL, nx: 0, ny: -1, nz: 0}]
  ] as const) {
    expect(() => readElement({type, coordinates: [{...coordinate, time: -1}]})).toThrow();
    expect(
      readElement({type, coordinates: [{...coordinate, time: 0}]}).multi_modal[0]
    ).toMatchObject({coordinates: [{time: 0}]});
  }
  const mask = {type: 'segmentation', masks: [{size: [1, 1], counts: '01'}], mm_ids: [0]};
  expect(() => readElement({...mask, times: []})).toThrow(
    /times must contain one nonnegative clip time per mask/
  );
  expect(readElement({...mask, times: [0]}).multi_modal[0]).toMatchObject({times: [0]});
});
