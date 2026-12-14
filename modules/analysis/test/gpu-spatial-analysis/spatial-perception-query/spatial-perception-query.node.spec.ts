// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core';
import {createTransientView} from '@luma.gl/graph/api';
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
import {GPUQueryScope} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-scope';
import {
  captureQueryObjects,
  selectQueryObjects
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-objects';
import {formatSpatialPerceptionGrounding} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-query-grounding';
import {writeMolmoGrounding} from '../../../src/gpu-spatial-analysis/spatial-perception-query/molmo-grounding';
import {
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX,
  GPU_OBJECT_BOX_STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS} from '../../../src/raster-analysis/cross-view-point-query/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  GPU_BACKGROUND_LABEL,
  packGPUFrameStamp
} from '../../../src/analysis-core/contracts/camera-geometry';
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
        graph.add({
          type: 'copy',
          id: 'query-encode-fault',
          compile: () => ({
            encode({commandEncoder}) {
              staging.transferOwnershipTo(commandEncoder);
              throw new Error('fixture throws during query encoding');
            },
            destroy: destroyNode
          })
        } satisfies GPUCommandGraphCopyNode);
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

it('round-trips the frame time of both video measurement coordinate types', () => {
  const times = [0, 500_000];
  const points = times.map(timestampMicroseconds => ({
    x: 1,
    y: 2,
    mm_ix: 3,
    media: {
      kind: 'video' as const,
      width: 4,
      height: 8,
      timestampMicroseconds
    }
  }));
  const document = formatSpatialPerceptionGrounding({
    name: 'measure',
    value: {
      kind: 'point-to-point',
      distanceMeters: 0,
      depthPoints: points.map(point => ({...point, depth: 4})),
      normalPoints: points.map(point => ({...point, nx: 0, ny: -1, nz: 0}))
    },
    status: {complete: 1}
  });
  const wire = readMolmoGrounding(writeMolmoGrounding(document));
  expect(wire.multi_modal).toMatchObject([
    {
      type: 'points_3d',
      coordinates: [
        {mm_ix: 3, x: 1.5, y: 2.5, depth: 4, time: 0},
        {mm_ix: 3, x: 1.5, y: 2.5, depth: 4, time: 0.5}
      ]
    },
    {
      type: 'points_normal',
      coordinates: [
        {mm_ix: 3, nx: 0, ny: -1, nz: 0, time: 0},
        {mm_ix: 3, nx: 0, ny: -1, nz: 0, time: 0.5}
      ]
    }
  ]);
});

it('keeps class names with the query snapshot across deferred readback', async () => {
  const {device} = createKernelAuditContext('class-snapshot');
  const scope = new GPUQueryScope(device, 'class-snapshot');
  const view = <Format extends 'uint32' | 'uint32x2' | 'float32' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(scope.graph, scope.name('fixture'), format, length);
  const classNames = new Map([[9, 'chair']]);
  const bindings = {
    identities: view('uint32x2', 1),
    boxes: view('uint32', BOX.strideWords),
    classNames,
    metricFrame: 'world'
  };
  const output = scope.output.bind(scope);
  vi.spyOn(scope, 'output').mockImplementation((name, length) => {
    const result = output(name, length);
    if (name === 'selected-objects') {
      return {
        ...result,
        read: async () => {
          const words = new Uint32Array(length);
          words[0] = 23;
          words[2 + BOX.classId] = 9;
          return words;
        }
      };
    }
    return {...result, read: async () => Uint32Array.of(1)};
  });
  try {
    const first = selectQueryObjects(scope, captureQueryObjects(scope, bindings), 'chair').read();
    classNames.set(9, 'table');
    expect((await first).value[0].object).toMatchObject({
      objectId: 23,
      className: 'chair'
    });
    const next = selectQueryObjects(scope, captureQueryObjects(scope, bindings), 'table');
    expect((await next.read()).value[0].object).toMatchObject({
      objectId: 23,
      className: 'table'
    });
  } finally {
    scope.close();
    device.destroy();
  }
});

it('reports a certified empty text selection when no detector rows map to a spare output slot', async () => {
  const {device} = createKernelAuditContext('empty-text');
  const scope = new GPUQueryScope(device, 'empty-text');
  const view = <Format extends 'uint32' | 'uint32x2' | 'float32' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(scope.graph, scope.name('fixture'), format, length);
  const count = view('uint32', 1);
  const complete = view('uint32', 1);
  vi.spyOn(scope, 'copyWords').mockImplementation(
    source => async () => Uint32Array.of(source === complete ? 1 : 0)
  );
  try {
    const objects = captureQueryObjects(scope, {
      identities: view('uint32x2', 1),
      boxes: view('uint32', BOX.strideWords),
      classNames: new Map(),
      metricFrame: 'world',
      status: {complete}
    });
    const read = (liveCount: 0 | 1, certified = true) => {
      vi.mocked(scope.copyWords).mockImplementation(
        source => async () => Uint32Array.of(source === complete ? 1 : liveCount)
      );
      return selectQueryObjects(scope, objects, undefined, {
        points: view('float32x4', 1),
        confidence: view('float32', 1),
        instance: view('uint32', 1),
        detectorObjectRows: view('uint32', 0),
        status: {count, complete: certified ? complete : undefined},
        media: {kind: 'image', width: 1, height: 1, mediaIndex: 0}
      }).read();
    };
    const unknown = await read(0, false);
    expect(unknown.value).toEqual([]);
    expect.soft(unknown.status.complete).toBeUndefined();
    expect(await read(0)).toEqual({
      value: [],
      status: expect.objectContaining({complete: 1, unresolvedCount: 0})
    });
    expect(await read(1)).toEqual({
      value: [],
      status: expect.objectContaining({complete: 0, unresolvedCount: 1})
    });
  } finally {
    scope.close();
    device.destroy();
  }
});

it('rejects duplicate class names in either catalog order', () => {
  const {device} = createKernelAuditContext('duplicate-catalog');
  const scope = new GPUQueryScope(device, 'duplicate-catalog');
  try {
    const identities = createTransientView(scope.graph, 'catalog-identities', 'uint32x2', 2);
    const boxes = createTransientView(scope.graph, 'catalog-boxes', 'uint32', 2 * BOX.strideWords);
    for (const order of [
      [3, 9],
      [9, 3]
    ]) {
      expect(() =>
        captureQueryObjects(scope, {
          identities,
          boxes,
          metricFrame: 'world',
          classNames: new Map(order.map(id => [id, 'chair']))
        })
      ).toThrow(/duplicate-catalog objects\.classNames.*unique.*chair/);
    }
  } finally {
    scope.close();
    device.destroy();
  }
});

it('names the media and point-port limits before submitting a malformed scene', async () => {
  const {device} = createKernelAuditContext('scene-contract');
  const media = {kind: 'image', width: 2, height: 3, mediaIndex: 0} as const;
  const request = {
    name: 'measure',
    arguments: {
      a: {kind: 'point', point: {x: 0, y: 0, view: 'first'}},
      b: {kind: 'point', point: {x: 1, y: 2, view: 'second'}}
    }
  } as const;
  const submit = vi.spyOn(device, 'submit');
  try {
    for (const [changedMedia, message] of [
      [{...media, width: 4097}, /scene-contract view\.media\.width.*4096/],
      [{...media, height: 0}, /scene-contract view\.media\.height.*4096/],
      [
        {...media, mediaIndex: GPU_BACKGROUND_LABEL},
        /scene-contract view\.media\.mediaIndex.*4294967294/
      ],
      [
        {...media, kind: 'video' as const, timestampMicroseconds: -1},
        /scene-contract view\.media\.timestampMicroseconds.*nonnegative/
      ]
    ] as const) {
      const query = createGPUQueryScene({
        device,
        id: 'scene-contract',
        bindScene: () => ({
          views: new Map([['first', {media: changedMedia, metricFrame: 'world'}]])
        })
      });
      await expect(query.dispatch(request)).rejects.toThrow(message);
    }
    for (const [port, message] of [
      ['positions', /scene-contract pointSamples\.positions.*6 rows/],
      ['depth', /scene-contract pointSamples\.depth.*6 rows/],
      ['normals', /scene-contract pointSamples\.normals.*6 rows/],
      ['validity', /scene-contract pointSamples\.validity.*6 rows/]
    ] as const) {
      const query = createGPUQueryScene({
        device,
        id: 'scene-contract',
        bindScene(graph) {
          const pointGrid = {
            positions: createTransientView(
              graph,
              'test-positions',
              'float32x3',
              port === 'positions' ? 5 : 6
            ),
            depth: createTransientView(graph, 'test-depth', 'float32', port === 'depth' ? 5 : 6),
            normals: createTransientView(
              graph,
              'test-normals',
              'float32x3',
              port === 'normals' ? 5 : 6
            ),
            validity: createTransientView(
              graph,
              'test-validity',
              'uint32',
              port === 'validity' ? 5 : 6
            )
          };
          return {views: new Map([['first', {media, metricFrame: 'world', pointGrid}]])};
        }
      });
      await expect(query.dispatch(request)).rejects.toThrow(message);
    }
    expect(submit).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('publishes text, box and mask metadata from the frame captured before pending GPU readback', async () => {
  const {device} = createKernelAuditContext('frame-snapshot');
  const media = {
    kind: 'video' as const,
    width: 1,
    height: 2,
    mediaIndex: 2,
    timestampMicroseconds: 0
  };
  const readbacks = new Map<object, Uint32Array>();
  let unblock = () => {};
  let signalReadback = () => {};
  const blocked = new Promise<void>(resolve => {
    unblock = resolve;
  });
  const reading = new Promise<void>(resolve => {
    signalReadback = resolve;
  });
  let firstRead = true;
  const output = GPUQueryScope.prototype.output;
  const mockOutput = vi.spyOn(GPUQueryScope.prototype, 'output').mockImplementation(function (
    this: GPUQueryScope,
    name,
    length
  ) {
    const result = output.call(this, name, length);
    if (name !== 'selected-objects') return result;
    return {
      ...result,
      read: async () => {
        if (firstRead) {
          firstRead = false;
          signalReadback();
          await blocked;
        }
        const words = new Uint32Array(length);
        const floats = new Float32Array(words.buffer);
        words.set([7, 11]);
        floats.set([0, 0, 3], 2 + BOX.center);
        floats.set([1, 2, 3], 2 + BOX.size);
        const projected = 2 + BOX.strideWords + 2;
        floats.set([0, 1], projected);
        floats.set([1, 0, 0, 0, 1, 0, 0, 0, 1], projected + 2);
        return words;
      }
    };
  });
  const mockCopy = vi
    .spyOn(GPUQueryScope.prototype, 'copyWords')
    .mockImplementation(source => async () => readbacks.get(source) ?? Uint32Array.of(1));
  const mockSubmit = vi.spyOn(GPUQueryScope.prototype, 'submit').mockImplementation(() => {});
  try {
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        const pixels = createTransientView(graph, 'labels', 'uint32', 2);
        readbacks.set(
          pixels,
          media.timestampMicroseconds === 0
            ? Uint32Array.of(11, GPU_BACKGROUND_LABEL)
            : Uint32Array.of(GPU_BACKGROUND_LABEL, 11)
        );
        return {
          objects: {
            identities: createTransientView(graph, 'identities', 'uint32x2', 1),
            boxes: createTransientView(graph, 'boxes', 'uint32', BOX.strideWords),
            classNames: new Map(),
            metricFrame: 'world',
            labels: {pixels, media},
            camera: {media, intrinsics: [2, 3, 0, 0]}
          },
          textPointing: () => ({
            points: createTransientView(graph, 'points', 'float32x4', 1),
            confidence: createTransientView(graph, 'confidence', 'float32', 1),
            instance: createTransientView(graph, 'instance', 'uint32', 1),
            detectorObjectRows: createTransientView(graph, 'detector', 'uint32', 1),
            media,
            status: {count: createTransientView(graph, 'count', 'uint32', 1)}
          })
        };
      }
    });
    const call = {name: 'findObjects', arguments: {text: 'chair'}};
    const first = query.dispatchGrounding(call, {includeMasks: true});
    await reading;
    Object.assign(media, {timestampMicroseconds: 500_000, mediaIndex: 4, width: 2, height: 1});
    unblock();
    expect(readMolmoGrounding(await first).multi_modal).toMatchObject([
      {type: 'video_points', coordinates: [{mm_ix: 2, time: 0, x_norm: 0.5, y_norm: 0.25}]},
      {type: 'bounding_boxes_3d', coordinates: [{mm_ix: 2, time: 0, center_2d: [0.5, 1.5]}]},
      {type: 'segmentation', times: [0], mm_ids: [2], masks: [{size: [2, 1], counts: '011'}]}
    ]);
    expect(
      readMolmoGrounding(await query.dispatchGrounding(call, {includeMasks: true})).multi_modal
    ).toMatchObject([
      {type: 'video_points', coordinates: [{mm_ix: 4, time: 0.5, x_norm: 0.25, y_norm: 0.5}]},
      {type: 'bounding_boxes_3d', coordinates: [{mm_ix: 4, time: 0.5, center_2d: [0.5, 1.5]}]},
      {type: 'segmentation', times: [0.5], mm_ids: [4], masks: [{size: [1, 2], counts: '11'}]}
    ]);
  } finally {
    unblock();
    mockSubmit.mockRestore();
    mockCopy.mockRestore();
    mockOutput.mockRestore();
    device.destroy();
  }
});

it('keeps location, track and scene metadata from each pending query snapshot', async () => {
  const {device} = createKernelAuditContext('pending-metadata');
  const media = {
    kind: 'video' as const,
    width: 640,
    height: 480,
    mediaIndex: 1,
    timestampMicroseconds: 0
  };
  const intrinsics = [{mm_ix: 1, hfov: 60, vfov: 45}];
  const projected = new Uint32Array(Float32Array.of(159.5, 119.5).buffer);
  const readbacks = new Map<object, Uint32Array>();
  let release = () => {};
  const pending = new Promise<void>(resolve => {
    release = resolve;
  });
  const submit = vi.spyOn(GPUQueryScope.prototype, 'submit').mockImplementation(() => pending);
  const copy = vi.spyOn(GPUQueryScope.prototype, 'copyWords').mockImplementation(source => {
    const words = readbacks.get(source);
    if (!words) throw new Error('Unexpected fixture readback');
    return async () => words;
  });
  const originalOutput = GPUQueryScope.prototype.output;
  const output = vi.spyOn(GPUQueryScope.prototype, 'output').mockImplementation(function (
    this: GPUQueryScope,
    name,
    length
  ) {
    const result = originalOutput.call(this, name, length);
    switch (name) {
      case 'track-frames':
        return {...result, read: async () => Uint32Array.of(1, 1, 0, 0, 0, 0, 0, 0, 0, 0)};
      case 'track-video-pixels':
        return {...result, read: async () => projected};
      default:
        throw new Error(`Unexpected fixture output ${name}`);
    }
  });
  try {
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        const projectedPixels = createTransientView(graph, 'pixels', 'float32x2', 1);
        const rowStatus = createTransientView(graph, 'row-status', 'uint32', 1);
        const stamps = createTransientView(graph, 'stamps', 'uint32x4', 1);
        readbacks.set(projectedPixels, projected);
        readbacks.set(rowStatus, Uint32Array.of(GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.visible));
        readbacks.set(
          stamps,
          packGPUFrameStamp({
            frameIndex: media.mediaIndex,
            timestampMicroseconds: media.timestampMicroseconds
          })
        );
        return {
          views: new Map([
            [
              'source',
              {media: {kind: 'image', width: 8, height: 4, mediaIndex: 0}, metricFrame: 'world'}
            ],
            ['video', {media, metricFrame: 'world'}]
          ]),
          projectPoint: () => ({pixels: projectedPixels, rowStatus}),
          tracks: {
            frameCount: 1,
            frame: 'world',
            frameStamps: stamps,
            objectId: createTransientView(graph, 'ids', 'uint32', 1),
            xyz: createTransientView(graph, 'xyz', 'float32x3', 1),
            velocity: createTransientView(graph, 'velocity', 'float32x3', 1),
            validity: createTransientView(graph, 'validity', 'uint32', 1),
            velocityValidity: createTransientView(graph, 'velocity-validity', 'uint32', 1),
            occlusion: createTransientView(graph, 'occlusion', 'uint32', 1),
            projection: {pixels: projectedPixels, media}
          },
          objects: {
            boxes: createTransientView(graph, 'empty-boxes', 'uint32', 0),
            identities: createTransientView(graph, 'empty-identities', 'uint32x2', 0),
            metricFrame: 'world',
            classNames: new Map()
          },
          cameraIntrinsics: intrinsics
        };
      }
    });
    const calls: SpatialPerceptionToolCall[] = [
      {name: 'locateInView', arguments: {point: {x: 1, y: 2, view: 'source'}, viewB: 'video'}},
      {name: 'track', arguments: {object: 27}},
      {name: 'describeScene', arguments: {}}
    ];
    const first = calls.map(call => query.dispatchGrounding(call));
    expect(submit).toHaveBeenCalledTimes(3);
    Object.assign(media, {width: 320, height: 240, mediaIndex: 2, timestampMicroseconds: 500_000});
    Object.assign(intrinsics[0], {mm_ix: 2, hfov: 75, vfov: 55});
    release();
    const second = calls.map(call => query.dispatchGrounding(call));
    // The same integer-centred readback becomes (160, 120) in edge-origin pixels.
    for (const {results, mediaIndex, time, normalized, hfov, vfov} of [
      {results: first, mediaIndex: 1, time: 0, normalized: 0.25, hfov: 60, vfov: 45},
      {results: second, mediaIndex: 2, time: 0.5, normalized: 0.5, hfov: 75, vfov: 55}
    ]) {
      const [location, track, scene] = (await Promise.all(results)).map(readMolmoGrounding);
      const point = {
        mm_ix: mediaIndex,
        time,
        x: 160,
        y: 120,
        x_norm: normalized,
        y_norm: normalized
      };
      expect
        .soft(location.multi_modal)
        .toMatchObject([{type: 'video_points', coordinates: [point]}]);
      expect
        .soft(track.multi_modal)
        .toMatchObject([{type: 'video_tracks', coordinates: [{...point, object_id: 27}]}]);
      expect
        .soft(scene.multi_modal)
        .toMatchObject([
          {type: 'camera_intrinsics', coordinates: [{mm_ix: mediaIndex, hfov, vfov}]}
        ]);
    }
  } finally {
    release();
    output.mockRestore();
    copy.mockRestore();
    submit.mockRestore();
    device.destroy();
  }
});

it('publishes the full v1 box flags word and reports approximation independently', async () => {
  const {device} = createKernelAuditContext('record-flag-publication');
  const originalOutput = GPUQueryScope.prototype.output;
  const submit = vi.spyOn(GPUQueryScope.prototype, 'submit').mockImplementation(() => {});
  const copy = vi
    .spyOn(GPUQueryScope.prototype, 'copyWords')
    .mockImplementation(() => async () => Uint32Array.of(1));
  let flags = 0;
  const output = vi.spyOn(GPUQueryScope.prototype, 'output').mockImplementation(function (
    this: GPUQueryScope,
    name,
    length
  ) {
    const result = originalOutput.call(this, name, length);
    if (name === 'selected-count') return {...result, read: async () => Uint32Array.of(1)};
    if (name !== 'selected-objects') throw new Error(`Unexpected fixture output ${name}`);
    const words = new Uint32Array(length);
    words.set([27, 11]);
    words[2 + BOX.flags] = flags;
    words[2 + BOX.status] = GPU_OBJECT_BOX_STATUS.ok;
    return {...result, read: async () => words};
  });
  try {
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        return {
          objects: {
            boxes: createTransientView(graph, 'boxes', 'uint32', BOX.strideWords),
            identities: createTransientView(graph, 'identities', 'uint32x2', 1),
            status: {complete: createTransientView(graph, 'scene-complete', 'uint32', 1)},
            metricFrame: 'world',
            classNames: new Map()
          }
        };
      }
    });
    for (const [word, approximation] of [
      [4096, undefined],
      [4097, undefined],
      [4128, 1]
    ] as const) {
      flags = word;
      const answer = await query.dispatch({name: 'describeScene', arguments: {}});
      expect
        .soft(answer.value.objects)
        .toMatchObject([{objectId: 27, geometryStatus: 'ok', geometryFlags: word}]);
      expect(answer.status.complete).toBe(1);
      expect(answer.status.approximation).toBe(approximation);
    }
  } finally {
    output.mockRestore();
    copy.mockRestore();
    submit.mockRestore();
    device.destroy();
  }
});
