// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createGPUCopyCommandNode, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  createGPUQueryScene,
  decodeCocoMaskRuns,
  readMolmoGrounding,
  readSpatialPerceptionToolCall,
  SPATIAL_PERCEPTION_TOOLS,
  SpatialPerceptionQuery,
  type SpatialPerceptionQueryStages,
  type SpatialPerceptionToolCall,
  type SpatialQueryPublication
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPU_BACKGROUND_LABEL} from '../../../src/analysis-core/contracts/camera-geometry';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  FIRST_PIXEL,
  LABEL_RLE,
  LABELS,
  OBJECT_PAIR,
  SCENE_OBJECTS,
  SECOND_PIXEL,
  oraclePointDistance
} from './spatial-query-oracle';

const SECOND_POINT = {
  x: 1.5,
  y: 0.5,
  mm_ix: 1,
  media: {kind: 'image', width: 4, height: 3}
} as const;
const FIND_CHAIRS = {name: 'findObjects', arguments: {class: 'chair'}} as const;

it('composes the public query dispatcher with Molmo JSON and COCO for zero-based identities', async () => {
  const missing = GPU_BACKGROUND_LABEL;
  const objectId = 0;
  const mediaIndex = 3;
  const labelValue = 5;
  const selectionHandle = 7;
  const labels = Uint32Array.of(missing, labelValue, missing, labelValue, missing, labelValue);
  const media = {kind: 'image', width: 3, height: 2} as const;
  const events: string[] = [];
  const query = new SpatialPerceptionQuery<never, number>({
    openQuery: () => ({
      submit() {
        events.push('submit');
      },
      close() {
        events.push('close');
      },
      selectObjects: () => ({
        rows: selectionHandle,
        read() {
          events.push('read objects');
          return {
            value: {
              objects: [
                {objectId, point: {x: 2, y: 1, mm_ix: mediaIndex, media, pixelOrigin: 'center'}}
              ]
            },
            status: {complete: 0}
          };
        }
      }),
      selectMasks(rows) {
        expect(rows).toBe(selectionHandle);
        return {
          read() {
            events.push('read masks');
            return {
              value: [
                {labels, width: media.width, height: media.height, mediaIndex, objectId, labelValue}
              ],
              status: {complete: 1}
            };
          }
        };
      }
    })
  });
  const document = readMolmoGrounding(
    await query.dispatchGrounding({name: 'describeScene', arguments: {}}, {includeMasks: true})
  );
  expect(events).toEqual(['submit', 'read objects', 'read masks', 'close']);
  expect(document.multi_modal[0]).toMatchObject({
    type: 'points',
    coordinates: [{mm_ix: 3, x: 2.5, y: 1.5, x_norm: 2.5 / 3, y_norm: 0.75}]
  });
  const segmentation = document.multi_modal[1];
  if (segmentation?.type !== 'segmentation') throw new Error('Expected the mask for object zero');
  expect(segmentation.mm_ids).toEqual([3]);
  expect(segmentation.masks[0].size).toEqual([2, 3]);
  // Transpose the 3 × 2 raster by traversal: background, two foreground, two background, foreground.
  // COCO's fourth code represents the signed delta 1 - 2, encoded as 'O'.
  expect(segmentation.masks[0].counts).toBe('122O');
  expect(decodeCocoMaskRuns(segmentation.masks[0])).toEqual([1, 2, 2, 1]);
  expect(document.spatial_query_status).toEqual({
    answer: {complete: 0},
    segmentation: {complete: 1}
  });
});

function createQueryFixture() {
  const events: string[] = [];
  const query = new SpatialPerceptionQuery<string, readonly number[]>({
    openQuery() {
      events.push('open');
      let submitted = false;
      const result = <Value>(event: string, value: Value): SpatialQueryPublication<Value> => ({
        read() {
          if (!submitted) throw new Error('Fixture publication before submit');
          events.push(event);
          return {value, status: {complete: 1}};
        }
      });
      const stages: SpatialPerceptionQueryStages<string, readonly number[]> = {
        selectObjects(className) {
          events.push(`select:${className ?? 'scene'}`);
          const objects = SCENE_OBJECTS.filter(
            object => !className || object.className === className
          );
          return {...result('objects', {objects}), rows: objects.map(object => object.objectId)};
        },
        pointByText(text) {
          events.push(`text:${text}`);
          return {
            ...result('text points', {objects: [{...SCENE_OBJECTS[2], point: SECOND_POINT}]}),
            rows: [7]
          };
        },
        countObjects(className) {
          events.push(`count:${className}`);
          return result('count scalar', className === 'chair' ? 2 : 0);
        },
        objectRelations(first, second) {
          events.push(`pair:${first},${second}`);
          return result(
            'pair row',
            first === 27 && second === 5 ? OBJECT_PAIR : {distanceMeters: 1, relations: ['right']}
          );
        },
        samplePoint(point) {
          events.push(`sample:${point.view}/${point.x},${point.y}`);
          return point.x === 0 ? 'first' : 'second';
        },
        objectCenter(objectId) {
          events.push(`center:${objectId}`);
          return 'first';
        },
        pointDistance(first, second) {
          events.push(`distance:${first},${second}`);
          const expectedDistance = oraclePointDistance(
            first === 'first' ? FIRST_PIXEL : SECOND_PIXEL,
            second === 'first' ? FIRST_PIXEL : SECOND_PIXEL
          );
          return result('distance scalar', {distanceMeters: expectedDistance});
        },
        crossView(point, viewB) {
          events.push(`project:${point.view}->${viewB}`);
          return {
            read: () => ({
              value: {point: SECOND_POINT, visibility: 'hidden', epipolarLine: [0, 1, -1]},
              status: {complete: 0, approximation: 1}
            })
          };
        },
        objectTrack(objectId) {
          events.push(`track:${objectId}`);
          return result('track rows', {
            objectId,
            frame: 'scene-meters',
            samples: [
              {time: 0, position: [1, 2, 3], visibility: 'observed', point: SECOND_POINT},
              {time: 0.5, position: null, visibility: 'occluded', point: SECOND_POINT}
            ] as const
          });
        },
        selectMasks(rows) {
          events.push(`masks:${rows.join(',')}`);
          return result('dense label read', [
            {labels: LABELS, width: 4, height: 3, mediaIndex: 0, objectId: 27, labelValue: 7}
          ]);
        },
        submit() {
          events.push('submit');
          submitted = true;
        },
        close() {
          events.push('close');
        }
      };
      return stages;
    }
  });
  return {query, events};
}

it('uses the same schema for tool declarations and untrusted calls', () => {
  expect(SPATIAL_PERCEPTION_TOOLS.map(tool => tool.name)).toEqual([
    'findObjects',
    'measure',
    'relate',
    'count',
    'locateInView',
    'track',
    'describeScene'
  ]);
  expect(
    SPATIAL_PERCEPTION_TOOLS.find(tool => tool.name === 'locateInView')?.description
  ).toContain('integer pixel centers');
  expect(readSpatialPerceptionToolCall(FIND_CHAIRS)).toEqual(FIND_CHAIRS);
  expect(() => readSpatialPerceptionToolCall(null)).toThrow('tool call must be an object');
  expect(() => readSpatialPerceptionToolCall({name: 'constructor', arguments: {}})).toThrow(
    'tool call name must be a supported spatial tool'
  );
  expect(() => readSpatialPerceptionToolCall({name: 'count', arguments: {}, extra: true})).toThrow(
    'tool call must contain only name and arguments'
  );

  for (const call of [
    {name: 'findObjects', arguments: {class: 'chair', text: 'chair by window'}},
    {name: 'findObjects', arguments: {}},
    {
      name: 'measure',
      arguments: {
        a: {kind: 'point', point: {...FIRST_PIXEL, x: Infinity}},
        b: {kind: 'object', objectId: 5}
      }
    },
    {name: 'relate', arguments: {a: -1, b: 5}},
    {name: 'count', arguments: {class: ''}},
    {name: 'locateInView', arguments: {point: FIRST_PIXEL, viewB: ''}},
    {name: 'track', arguments: {object: 0xffffffff}},
    {name: 'describeScene', arguments: {view: 'camera-a'}}
  ]) {
    expect(() => readSpatialPerceptionToolCall(call)).toThrow(
      `spatial-perception-query ${call.name} arguments must match the published tool schema`
    );
  }
});

it('selects class, text and full-scene routes independently of scalar count', async () => {
  const {query, events} = createQueryFixture();
  expect(await query.dispatch(FIND_CHAIRS)).toEqual({
    name: 'findObjects',
    value: {objects: [SCENE_OBJECTS[0], SCENE_OBJECTS[2]]},
    status: {complete: 1}
  });
  expect(events.splice(0)).toEqual(['open', 'select:chair', 'submit', 'objects', 'close']);
  expect(await query.dispatch({name: 'count', arguments: {class: 'chair'}})).toMatchObject({
    value: 2
  });
  expect(events.splice(0)).toEqual(['open', 'count:chair', 'submit', 'count scalar', 'close']);
  expect(await query.dispatch({name: 'describeScene', arguments: {}})).toMatchObject({
    value: {objects: SCENE_OBJECTS}
  });
  expect(events.splice(0)).toEqual(['open', 'select:scene', 'submit', 'objects', 'close']);
  const call = {name: 'findObjects', arguments: {text: 'chair by window'}};
  expect(await query.dispatch(call)).toMatchObject({
    value: {objects: [{objectId: 7, point: SECOND_POINT}]}
  });
  expect(events).toEqual(['open', 'text:chair by window', 'submit', 'text points', 'close']);
});

it('measures solid-to-solid distance and composes point endpoints before reading the answer', async () => {
  const {query, events} = createQueryFixture();
  const table = {kind: 'object', objectId: 5} as const;
  const chair = {kind: 'object', objectId: 27} as const;
  const first = {kind: 'point', point: FIRST_PIXEL} as const;
  const second = {kind: 'point', point: SECOND_PIXEL} as const;
  expect(await query.dispatch({name: 'measure', arguments: {a: chair, b: table}})).toMatchObject({
    value: {kind: 'box-to-box', distanceMeters: 1}
  });
  expect(events.splice(0)).toEqual(['open', 'pair:27,5', 'submit', 'pair row', 'close']);
  expect(await query.dispatch({name: 'relate', arguments: {a: 5, b: 27}})).toMatchObject({
    value: {distanceMeters: 1, relations: ['right']}
  });
  expect(events.splice(0)).toEqual(['open', 'pair:5,27', 'submit', 'pair row', 'close']);
  expect(await query.dispatch({name: 'measure', arguments: {a: first, b: second}})).toMatchObject({
    value: {kind: 'point-to-point', distanceMeters: 13}
  });
  expect(events.splice(0)).toEqual([
    'open',
    'sample:camera-a/0,0',
    'sample:camera-a/1,0',
    'distance:first,second',
    'submit',
    'distance scalar',
    'close'
  ]);
  expect(await query.dispatch({name: 'measure', arguments: {a: second, b: chair}})).toMatchObject({
    value: {kind: 'center-to-point', distanceMeters: 13}
  });
  expect(events).toEqual([
    'open',
    'sample:camera-a/1,0',
    'center:27',
    'distance:second,first',
    'submit',
    'distance scalar',
    'close'
  ]);
});

it('preserves cross-view status and trajectory gaps and exports only observed video coordinates', async () => {
  const {query} = createQueryFixture();
  const locate = {
    name: 'locateInView',
    arguments: {point: FIRST_PIXEL, viewB: 'camera-b'}
  } as const;
  expect(await query.dispatch(locate)).toEqual({
    name: 'locateInView',
    value: {visibility: 'hidden', point: SECOND_POINT, epipolarLine: [0, 1, -1]},
    status: {complete: 0, approximation: 1}
  });
  const locateGrounding = readMolmoGrounding(await query.dispatchGrounding(locate));
  expect(locateGrounding.text).toContain('Correspondence: hidden. Result incomplete.');
  expect(locateGrounding.multi_modal).toEqual([]);

  const track = {name: 'track', arguments: {object: 27}} as const;
  const answer = await query.dispatch(track);
  expect(answer).toMatchObject({
    value: {
      objectId: 27,
      samples: [{position: [1, 2, 3]}, {position: null, visibility: 'occluded'}]
    }
  });
  const ground = readMolmoGrounding(await query.dispatchGrounding(track));
  expect(ground.multi_modal).toEqual([
    {
      type: 'video_tracks',
      grounding_id: 1,
      coordinates: [{mm_ix: 1, x: 2, y: 1, x_norm: 0.5, y_norm: 1 / 3, object_id: 27, time: 0}]
    }
  ]);
});

it('reads dense labels only for explicit JSON mask export and closes failed query scopes', async () => {
  const {query, events} = createQueryFixture();
  const ordinary = readMolmoGrounding(await query.dispatchGrounding(FIND_CHAIRS));
  expect(ordinary.multi_modal).toEqual([]);
  expect(ordinary.text).toContain('chair #27');
  expect(ordinary.text).toContain('chair #7');
  expect(events.splice(0)).toEqual(['open', 'select:chair', 'submit', 'objects', 'close']);
  const json = await query.dispatchGrounding(FIND_CHAIRS, {includeMasks: true});
  expect(readMolmoGrounding(json).multi_modal).toEqual([
    {type: 'segmentation', label: 'chair', grounding_id: 1, masks: [LABEL_RLE], mm_ids: [0]}
  ]);
  expect(events.splice(0)).toEqual([
    'open',
    'select:chair',
    'masks:27,7',
    'submit',
    'objects',
    'dense label read',
    'close'
  ]);

  const count = {
    name: 'count',
    arguments: {class: 'chair'}
  } as const satisfies SpatialPerceptionToolCall;
  await expect(query.dispatchGrounding(count, {includeMasks: true})).rejects.toThrow(
    'includeMasks requires findObjects or describeScene'
  );
  await expect(query.dispatch({name: 'track', arguments: {object: -1}})).rejects.toThrow(
    'track arguments must match the published tool schema'
  );
  expect(events).toEqual([]);

  const missing = new SpatialPerceptionQuery({
    id: 'fixture-query',
    openQuery: () => ({
      submit: () => {
        throw new Error('Unexpected submit');
      },
      close: () => {
        events.push('close');
      }
    })
  });
  await expect(missing.dispatch(count)).rejects.toThrow(
    'fixture-query stages.countObjects must be configured for this query'
  );
  expect(events).toEqual(['close']);

  const failed = new SpatialPerceptionQuery({
    openQuery: () => ({
      countObjects: () => ({
        read() {
          throw new Error('Failed publication');
        }
      }),
      submit: () => {
        events.push('submit');
      },
      close: () => {
        events.push('close');
      }
    })
  });
  await expect(failed.dispatch(count)).rejects.toThrow('Failed publication');
  expect(events).toEqual(['close', 'submit', 'close']);
});

it('rejects invalid construction with named limits', () => {
  const openQuery = () => ({submit() {}, close() {}});
  expect(() => new SpatialPerceptionQuery({id: '', openQuery})).toThrow(
    'spatial-perception-query id must be a nonempty string'
  );
  expect(
    () => new SpatialPerceptionQuery({openQuery: null as unknown as typeof openQuery})
  ).toThrow('spatial-perception-query openQuery must be a query scope factory');
});

it('validates the scene adapter factory and reports unavailable view bindings', async () => {
  const device = createNullWebGPUDevice();
  const bindScene = () => ({});
  try {
    expect(() => createGPUQueryScene({id: '', device, bindScene})).toThrow(
      'spatial-perception-query id must be a nonempty string'
    );
    expect(() =>
      createGPUQueryScene({device, bindScene: null as unknown as typeof bindScene})
    ).toThrow('spatial-perception-query bindScene must be a scene view factory');
    await expect(createGPUQueryScene({device, bindScene}).dispatch(FIND_CHAIRS)).rejects.toThrow(
      'spatial-perception-query stages.selectObjects must be configured for this query'
    );
  } finally {
    device.destroy();
  }
});

it('releases encoder-owned resources and closes the query after an encode failure', async () => {
  const device = createNullWebGPUDevice();
  const encoder = device.createCommandEncoder();
  const staging = device.createBuffer({byteLength: 4, usage: Buffer.COPY_SRC});
  const finish = vi.spyOn(encoder, 'finish');
  const submit = vi.spyOn(device, 'submit');
  const createEncoder = vi.spyOn(device, 'createCommandEncoder').mockReturnValue(encoder);
  const destroyNode = vi.fn();
  try {
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        graph.add(
          createGPUCopyCommandNode({
            id: 'query-encode-fault',
            compile: () => ({
              encode({commandEncoder}) {
                staging.transferOwnershipTo(commandEncoder);
                throw new Error('fixture throws during query encoding');
              },
              destroy: destroyNode
            })
          })
        );
        return {
          objects: {
            boxes: createTransientView(graph, 'empty-boxes', 'uint32', 0),
            identities: createTransientView(graph, 'empty-identities', 'uint32x2', 0),
            classNames: new Map(),
            metricFrame: 'fixture'
          }
        };
      }
    });
    await expect(query.dispatch({name: 'describeScene', arguments: {}})).rejects.toThrow(
      'fixture throws during query encoding'
    );
    expect(finish).not.toHaveBeenCalled();
    expect(submit).not.toHaveBeenCalled();
    expect(encoder.destroyed).toBe(true);
    expect(staging.destroyed).toBe(true);
    expect(destroyNode).toHaveBeenCalledTimes(1);
  } finally {
    createEncoder.mockRestore();
    finish.mockRestore();
    submit.mockRestore();
    encoder.destroy();
    staging.destroy();
    device.destroy();
  }
});

it('normalizes original video pixels and excludes box masks unless exported separately', async () => {
  const boxWithUntrustedMask = {
    mm_ix: 0,
    center_2d: [29.5, 39.5],
    depth: 4,
    size: [2, 3, 1],
    rotation: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ],
    camera_center: [0, 1, 4],
    mask_2d: {size: [1, 1], counts: '01'}
  } as const;
  const {mask_2d: nestedMask, ...typedBox} = boxWithUntrustedMask;
  const untypedBox = {...typedBox, ['mask_2d' as string]: nestedMask};
  const query = new SpatialPerceptionQuery<never, null>({
    openQuery: () => ({
      selectObjects: () => ({
        rows: null,
        read: () => ({
          value: {
            objects: [
              {
                objectId: 27,
                box: untypedBox,
                point: {
                  mm_ix: 0,
                  x: 29.5,
                  y: 39.5,
                  media: {kind: 'video', width: 100, height: 50, timestampMicroseconds: 1_250_000}
                }
              }
            ]
          },
          status: {requiredCount: 2}
        })
      }),
      selectMasks: () => ({read: () => ({value: [], status: {requiredCount: 1}})}),
      submit() {},
      close() {}
    })
  });
  const ordinary = readMolmoGrounding(await query.dispatchGrounding(FIND_CHAIRS));
  expect(ordinary.text).toContain('Result incomplete.');
  expect(ordinary.spatial_query_status).toEqual({answer: {requiredCount: 2}});
  expect(ordinary.multi_modal).toMatchObject([
    {
      type: 'video_points',
      coordinates: [{mm_ix: 0, x: 30, y: 40, x_norm: 0.3, y_norm: 0.8, time: 1.25, object_id: 27}]
    },
    {
      type: 'bounding_boxes_3d',
      coordinates: [{center: [0, 1, 4], center_2d: [30, 40], object_id: 27}]
    }
  ]);
  expect(ordinary.multi_modal[1]).not.toHaveProperty('coordinates.0.mask_2d');
  expect(ordinary.multi_modal[0]).not.toHaveProperty('coordinates.0.media');
  const masks = readMolmoGrounding(
    await query.dispatchGrounding(FIND_CHAIRS, {includeMasks: true})
  );
  expect(masks.spatial_query_status).toEqual({
    answer: {requiredCount: 2},
    segmentation: {requiredCount: 1}
  });
  expect(masks.multi_modal[1]).not.toHaveProperty('coordinates.0.mask_2d');
});

it('marks unresolved relations and standalone mask loss incomplete', async () => {
  const query = new SpatialPerceptionQuery<never, null>({
    openQuery: () => ({
      selectObjects: () => ({
        rows: null,
        read: () => ({value: {objects: [SCENE_OBJECTS[0]]}, status: {complete: 1}})
      }),
      selectMasks: () => ({read: () => ({value: [], status: {requiredCount: 1}})}),
      objectRelations: () => ({
        read: () => ({value: {distanceMeters: null, relations: []}, status: {unresolvedCount: 1}})
      }),
      submit() {},
      close() {}
    })
  });
  const relation = readMolmoGrounding(
    await query.dispatchGrounding({name: 'relate', arguments: {a: 27, b: 5}})
  );
  expect(relation.text).toContain('Result incomplete.');
  expect(relation.spatial_query_status).toEqual({answer: {unresolvedCount: 1}});
  const mask = readMolmoGrounding(await query.dispatchGrounding(FIND_CHAIRS, {includeMasks: true}));
  expect(mask.text).toContain('Result incomplete.');
  expect(mask.spatial_query_status).toEqual({
    answer: {complete: 1},
    segmentation: {requiredCount: 1}
  });
});
