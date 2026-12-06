// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {packGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {readPackedBuffer} from '../../../src/analysis-core/kernels/packed-readback';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createGPUQueryScene,
  formatSpatialPerceptionGrounding,
  readMolmoGrounding,
  writeMolmoGrounding,
  type GPUQueryView
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/index';
import {
  GPUObjectBoxes3D,
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {GPUObjectBoxTransform} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {GPUObjectRelations} from '../../../src/pointcloud-analysis/object-relations/index';
import {GPUPointAttributeSample} from '../../../src/raster-analysis/point-attribute-sample/index';
import {createInputBuffer, createOutputBuffer} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  FIRST_BOX_PIXEL,
  FIRST_TRANSLATION,
  getCompositionReference,
  GRID,
  makeBoxSamples,
  MEDIA,
  OBJECT_COUNT,
  POINT_LOCATIONS,
  SECOND_TRANSLATION
} from './object-geometry-composition-fixture';

function makeRelationTable(graph: GPUCommandGraph, objectCount: number) {
  const pairCount = objectCount ** 2;
  return {
    flags: createTransientView(graph, 'relation-flags', 'uint32', pairCount),
    distance: createTransientView(graph, 'relation-distance', 'float32', pairCount),
    nearestRows: createTransientView(graph, 'nearest-rows', 'uint32', pairCount),
    visibility: createTransientView(graph, 'visibility', 'uint32', objectCount),
    status: {
      complete: createTransientView(graph, 'relation-complete', 'uint32', 1),
      invalidCount: createTransientView(graph, 'invalid-box-count', 'uint32', 1),
      unresolvedCount: createTransientView(graph, 'unresolved-pair-count', 'uint32', 1)
    }
  };
}

it('feeds fitted and transformed boxes to real relations and binds real point samples to query', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const sample = makeBoxSamples();
  const reference = getCompositionReference(sample);
  const owned: Buffer[] = [];
  function upload(data: Float32Array | Uint32Array) {
    const buffer = createInputBuffer(device, data);
    owned.push(buffer);
    return buffer;
  }
  try {
    const positionBuffer = upload(sample.pointMap);
    const normalBuffer = upload(sample.normals);
    const validityBuffer = upload(sample.validity);
    const labelBuffer = upload(sample.labels);
    const objectIds = upload(Uint32Array.of(0, 27));
    const classBuffer = upload(Uint32Array.of(4, 5));
    const poseBuffer = upload(
      Float32Array.of(
        ...[SECOND_TRANSLATION, FIRST_TRANSLATION].flatMap(([x, y, z]) =>
          Array.from(packGPUPoseRecord([0, 1, 0, x, -1, 0, 0, y, 0, 0, 1, z]))
        )
      )
    );
    const poseIndices = upload(Uint32Array.of(1, 0));
    const pairCompleteBuffer = upload(Uint32Array.of(1));
    const completeBuffer = upload(Uint32Array.of(1));
    const fittedBuffer = createOutputBuffer(device, OBJECT_COUNT * BOX.strideWords);
    owned.push(fittedBuffer);
    const ranges = POINT_LOCATIONS.map(() => {
      const buffer = createOutputBuffer(device, 1);
      owned.push(buffer);
      return buffer;
    });

    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        function input<Format extends GPUVectorFormat>(
          name: string,
          buffer: Buffer,
          format: Format
        ) {
          return importGraphBuffer(graph, name, buffer, format);
        }
        const pointMap = input('source-positions', positionBuffer, 'float32x3');
        const normals = input('source-normals', normalBuffer, 'float32x3');
        const validity = input('source-validity', validityBuffer, 'uint32');
        const labels = input('instance-labels', labelBuffer, 'uint32');
        const pairComplete = input('pair-complete', pairCompleteBuffer, 'uint32');
        const membershipComplete = input('object-membership-complete', completeBuffer, 'uint32');
        const length = OBJECT_COUNT * BOX.strideWords;
        const fitted = input('fitted-boxes', fittedBuffer, 'uint32');
        const transformed = createTransientView(graph, 'target-boxes', 'uint32', length);
        graph.add(
          new GPUObjectBoxes3D({
            grid: GRID,
            objectCount: OBJECT_COUNT,
            labels,
            pointMap,
            validity,
            classIds: input('class-ids', classBuffer, 'uint32'),
            objectIds: input('object-ids', objectIds, 'uint32'),
            up: [0, -1, 0],
            lowerPercentile: 0,
            upperPercentile: 1,
            invalidFractionThreshold: 0,
            output: {boxes: fitted}
          })
        );
        graph.add(
          new GPUObjectBoxTransform({
            objectCount: OBJECT_COUNT,
            boxes: fitted,
            sourceToTarget: input('source-to-target', poseBuffer, 'float32'),
            poseIndices: input('box-pose-indices', poseIndices, 'uint32'),
            output: {boxes: transformed}
          })
        );
        const identities = createTransientView(
          graph,
          'transformed-identities',
          'uint32x2',
          OBJECT_COUNT
        );
        graph.add(
          createWGSLKernelNode(graph, {
            id: 'read-transformed-object-ids',
            operation: 'geometry-composition-fixture',
            invocationCount: OBJECT_COUNT,
            bindings: [
              getWGSLKernelBinding('boxes', transformed),
              getWGSLKernelBinding('identities', identities, 'read_write')
            ],
            body: /* wgsl */ `
let boxWord = boxesOffset + index * ${BOX.strideWords}u;
let identityWord = identitiesOffset + 2u * index;
identities[identityWord] = boxes[boxWord + ${BOX.objectId}u];
identities[identityWord + 1u] = index;
`
          })
        );
        const relations = makeRelationTable(graph, OBJECT_COUNT);
        graph.add(
          new GPUObjectRelations({
            boxes: transformed,
            cameraRight: [0, -1, 0],
            cameraForward: [0, 0, 1],
            viewpoint: FIRST_TRANSLATION,
            output: relations
          })
        );
        let sampleNumber = 0;
        function makeView(metricFrame: string, translateToTarget: boolean): GPUQueryView {
          return {
            media: MEDIA,
            metricFrame,
            samplePoints(points) {
              const rangeBuffer = ranges[sampleNumber];
              const name = `point-attributes-${sampleNumber++}`;
              const output = {
                positions: createTransientView(graph, `${name}-xyz`, 'float32x3', points.length),
                depth: createTransientView(graph, `${name}-depth`, 'float32', points.length),
                range: input(`${name}-range`, rangeBuffer, 'float32'),
                normals: createTransientView(graph, `${name}-normal`, 'float32x3', points.length),
                validity: createTransientView(graph, `${name}-validity`, 'uint32', points.length)
              };
              graph.add(
                new GPUPointAttributeSample({
                  id: name,
                  grid: GRID,
                  searchRadius: 0,
                  points,
                  pointMap,
                  normals,
                  validity,
                  output
                })
              );
              const status = {complete: membershipComplete};
              if (!translateToTarget) return {...output, status};
              const positions = createTransientView(
                graph,
                `${name}-target-xyz`,
                'float32x3',
                points.length
              );
              graph.add(
                createWGSLKernelNode(graph, {
                  id: `${name}-translate-for-distance`,
                  operation: 'geometry-composition-fixture',
                  invocationCount: points.length,
                  bindings: [
                    getWGSLKernelBinding('sourcePositions', output.positions),
                    getWGSLKernelBinding('targetPositions', positions, 'read_write')
                  ],
                  body: /* wgsl */ `
let sourceWord = sourcePositionsOffset + 3u * index;
let targetWord = targetPositionsOffset + 3u * index;
targetPositions[targetWord] = sourcePositions[sourceWord];
targetPositions[targetWord + 1u] = sourcePositions[sourceWord + 1u];
targetPositions[targetWord + 2u] = sourcePositions[sourceWord + 2u] + 2.0;
`
                })
              );
              return {...output, positions, status};
            }
          };
        }
        return {
          objects: {
            boxes: transformed,
            identities,
            status: {complete: membershipComplete},
            classNames: new Map([
              [4, 'table'],
              [5, 'chair']
            ]),
            metricFrame: 'target-camera',
            camera: {media: MEDIA, intrinsics: [1, 1, 5.5, 1.5]}
          },
          relations: {...relations, pairStatus: {complete: pairComplete}},
          views: new Map([
            ['source', makeView('source-camera', false)],
            ['target', makeView('target-camera', true)]
          ])
        };
      }
    });

    const pair = await query.dispatch({name: 'relate', arguments: {a: 0, b: 27}});
    expect(pair.value.distanceMeters).toBeCloseTo(reference.clearance, 5);
    expect(pair.value.relations).toEqual(['left', 'nearest-of-class', 'visible']);
    expect(pair.status).toMatchObject({complete: 1, invalidCount: 0, unresolvedCount: 0});
    const reversed = await query.dispatch({name: 'relate', arguments: {a: 27, b: 0}});
    expect(reversed.value.relations).toContain('right');
    const chair = await query.dispatch({name: 'findObjects', arguments: {class: 'chair'}});
    expect(chair.value.metricFrame).toBe('target-camera');
    const fittedFlags = (
      await readPackedBuffer(fittedBuffer, (BOX.strideWords + BOX.flags) * 4, 'uint32', 1)
    )[0];
    expect(fittedFlags).toBe(GPU_OBJECT_BOX_FLAGS.occupied);
    expect(chair.value.objects[0]).toMatchObject({
      objectId: 27,
      geometryFlags: fittedFlags,
      geometryStatus: 'ok'
    });
    expect(chair.status.complete).toBe(1);
    expect(chair.status.approximation).toBeUndefined();
    const box = chair.value.objects[0].box;
    if (!box) throw new Error('The transformed chair must project in its common frame.');
    for (const [axis, center] of reference.boxes[1].center.entries()) {
      expect(box.center?.[axis]).toBeCloseTo(center, 5);
      expect(box.size[axis]).toBeCloseTo([4, 2, 1][axis], 5);
    }
    const [[headingX, upX, sideX], [headingY, upY, sideY], [headingZ, upZ, sideZ]] = box.rotation;
    expect(upX).toBeCloseTo(-1, 5);
    expect(Math.abs(headingY)).toBeCloseTo(1, 5);
    const crossX = headingY * upZ - headingZ * upY;
    const crossY = headingZ * upX - headingX * upZ;
    const crossZ = headingX * upY - headingY * upX;
    expect(sideX).toBeCloseTo(crossX, 5);
    expect(sideY).toBeCloseTo(crossY, 5);
    expect(sideZ).toBeCloseTo(crossZ, 5);
    expect(crossX * sideX + crossY * sideY + crossZ * sideZ).toBeCloseTo(1, 5);
    const [firstPoint, secondPoint] = POINT_LOCATIONS.map(([x, y]) => ({
      kind: 'point' as const,
      point: {x, y, view: 'source'}
    }));
    const measured = {
      name: 'measure',
      arguments: {a: firstPoint, b: secondPoint}
    } as const;
    const distance = await query.dispatch(measured);
    expect(distance.value.distanceMeters).toBeCloseTo(reference.sampleDistance, 5);
    expect(distance.value.depthPoints?.map(point => point.depth)).toEqual([
      reference.sampleDepth,
      4
    ]);
    expect(await readPackedBuffer(ranges[0], 0, 'float32', 1)).toEqual(
      Float32Array.of(reference.sampleRange)
    );
    const grounding = formatSpatialPerceptionGrounding(distance);
    expect(grounding.multi_modal[0]).toMatchObject({
      type: 'points_3d',
      coordinates: [
        {x: 5.5, y: 1.5, depth: 4},
        {x: 6.5, y: 1.5, depth: 4}
      ]
    });

    const boxesArgument = {
      a: {kind: 'object', objectId: 0},
      b: {kind: 'object', objectId: 27}
    } as const;
    await expect(
      query.dispatch({name: 'measure', arguments: {a: boxesArgument.a, b: firstPoint}})
    ).rejects.toThrow(/measure endpoints must use the same metric frame/);
    const mixedRequest = {
      name: 'measure',
      arguments: {
        a: boxesArgument.a,
        b: {...firstPoint, point: {...firstPoint.point, view: 'target'}}
      }
    } as const;
    // Common-frame point (3, 0, 6) minus box centre (1, 2, 6.5) is (2, -2, -0.5).
    const mixed = await query.dispatch(mixedRequest);
    expect(mixed.status.complete).toBe(1);
    expect(mixed.value.distanceMeters).toBeCloseTo(Math.sqrt(8.25), 5);
    const mixedGrounding = readMolmoGrounding(
      writeMolmoGrounding(formatSpatialPerceptionGrounding(mixed))
    );
    expect(mixedGrounding.multi_modal[0]).toMatchObject({
      type: 'points_3d',
      coordinates: [{x: 5.5, y: 1.5, depth: 4}]
    });
    expect(await query.dispatch({name: 'measure', arguments: boxesArgument})).toMatchObject({
      status: {complete: 1}
    });

    pairCompleteBuffer.write(Uint32Array.of(0));
    const inheritedLoss = await query.dispatch({name: 'measure', arguments: boxesArgument});
    expect(inheritedLoss.status.complete).toBe(0);
    expect(inheritedLoss.value.distanceMeters).toBeCloseTo(reference.clearance, 5);
    const inheritedRelationLoss = await query.dispatch({name: 'relate', arguments: {a: 0, b: 27}});
    expect(inheritedRelationLoss.status).toMatchObject({
      complete: 0,
      invalidCount: 0,
      unresolvedCount: 0
    });
    expect(inheritedRelationLoss.value).toMatchObject({relations: ['left']});
    expect(inheritedRelationLoss.value.distanceMeters).toBeCloseTo(reference.clearance, 5);

    pairCompleteBuffer.write(Uint32Array.of(1));
    sample.validity[FIRST_BOX_PIXEL] = 0;
    validityBuffer.write(sample.validity);
    const partialPair = await query.dispatch({name: 'relate', arguments: {a: 0, b: 27}});
    expect(partialPair.value.relations).toEqual(['left']);
    expect(partialPair.status).toMatchObject({complete: 0, invalidCount: 0});
    const partialDistance = await query.dispatch({name: 'measure', arguments: boxesArgument});
    expect(partialDistance.status.complete).toBe(0);
    expect(partialDistance.value.distanceMeters).toBeCloseTo(reference.clearance, 5);
    const partialMixed = await query.dispatch(mixedRequest);
    expect(partialMixed.status.complete).toBe(0);
    expect(partialMixed.value.distanceMeters).toBeCloseTo(Math.sqrt(8.25), 5);
    expect(
      await query.dispatch({name: 'measure', arguments: {a: boxesArgument.a, b: boxesArgument.a}})
    ).toMatchObject({value: {distanceMeters: 0}, status: {complete: 0}});
  } finally {
    for (const buffer of owned) buffer.destroy();
  }
}, 60_000);

it('reports gravity leveling for relations and preserves invalid-input counts across clearance stages', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const records = new Uint32Array(2 * BOX.strideWords);
  const geometry = new Float32Array(records.buffer);
  const tilt = (0.5 * Math.PI) / 180;
  geometry.set([0, -2, 5], BOX.center);
  geometry.set([2, 2, 2], BOX.size);
  geometry.set([0, -1, 0], BOX.up);
  geometry.set([0, 0, 5], BOX.strideWords + BOX.center);
  geometry.set([2, 2, 2], BOX.strideWords + BOX.size);
  geometry.set([Math.sin(tilt), -Math.cos(tilt), 0], BOX.strideWords + BOX.up);
  records[BOX.classId] = 1;
  records[BOX.strideWords + BOX.classId] = 1;
  records[BOX.strideWords + BOX.objectId] = 27;
  const boxesBuffer = createInputBuffer(device, records);
  const identitiesBuffer = createInputBuffer(device, Uint32Array.of(0, 0, 27, 1));
  const pairInvalidBuffer = createInputBuffer(device, Uint32Array.of(0));
  const objectInvalidBuffer = createInputBuffer(device, Uint32Array.of(0));
  let usePairStatus = false;
  try {
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        const boxes = importGraphBuffer(graph, 'stacked-boxes', boxesBuffer, 'uint32');
        const relations = makeRelationTable(graph, 2);
        graph.add(new GPUObjectRelations({boxes, output: relations}));
        return {
          objects: {
            boxes,
            identities: importGraphBuffer(
              graph,
              'stacked-identities',
              identitiesBuffer,
              'uint32x2'
            ),
            classNames: new Map([[1, 'box']]),
            metricFrame: 'camera',
            status: {
              invalidCount: importGraphBuffer(
                graph,
                'object-invalid',
                objectInvalidBuffer,
                'uint32'
              )
            }
          },
          relations: {
            ...relations,
            pairStatus: usePairStatus
              ? {
                  invalidCount: importGraphBuffer(
                    graph,
                    'pair-invalid',
                    pairInvalidBuffer,
                    'uint32'
                  )
                }
              : undefined
          }
        };
      }
    });
    const relationCall = {name: 'relate', arguments: {a: 0, b: 27}} as const;
    const measureCall = {
      name: 'measure',
      arguments: {a: {kind: 'object', objectId: 0}, b: {kind: 'object', objectId: 27}}
    } as const;
    // The half-degree tilt is within the default tolerance. The leveled footprints overlap
    // and the center height is within contact tolerance. The original solids also intersect.
    const relation = await query.dispatch(relationCall);
    expect(relation.value.relations).toContain('on');
    expect(relation.value.distanceMeters).toBeCloseTo(0, 5);
    expect(relation.status).toMatchObject({complete: 1, approximation: 1, invalidCount: 0});
    const clearance = await query.dispatch(measureCall);
    expect(clearance.value.distanceMeters).toBeCloseTo(0, 5);
    expect(clearance.status.complete).toBe(1);
    expect(clearance.status.approximation).toBeUndefined();

    usePairStatus = true;
    pairInvalidBuffer.write(Uint32Array.of(1));
    const pairInvalid = await query.dispatch(measureCall);
    expect(pairInvalid.value.distanceMeters).toBeCloseTo(0, 5);
    expect(pairInvalid.status).toMatchObject({complete: 0, invalidCount: 1});
    expect(await query.dispatch(relationCall)).toMatchObject({
      status: {complete: 0, invalidCount: 1, approximation: 1}
    });

    pairInvalidBuffer.write(Uint32Array.of(0));
    objectInvalidBuffer.write(Uint32Array.of(2));
    expect(await query.dispatch(measureCall)).toMatchObject({
      status: {complete: 0, invalidCount: 2}
    });
    expect(await query.dispatch(relationCall)).toMatchObject({
      status: {complete: 0, invalidCount: 2}
    });
  } finally {
    for (const buffer of [boxesBuffer, identitiesBuffer, pairInvalidBuffer, objectInvalidBuffer])
      buffer.destroy();
  }
}, 30_000);

it('keeps an in-bounds outer-half-pixel query when the native sampler uses a float32 port', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const points = createInputBuffer(device, Float32Array.of(0, 0, 2, 3, 0, 2));
  const normals = createInputBuffer(device, Float32Array.of(0, -1, 0, 0, -1, 0));
  const validity = createInputBuffer(device, Uint32Array.of(1, 1));
  try {
    const grid = {width: 2, height: 1};
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        const pointMap = importGraphBuffer(graph, 'point-map', points, 'float32x3');
        const normalMap = importGraphBuffer(graph, 'normal-map', normals, 'float32x3');
        const availability = importGraphBuffer(graph, 'validity', validity, 'uint32');
        let sampleCount = 0;
        const view: GPUQueryView = {
          media: {kind: 'image', ...grid, mediaIndex: 0},
          metricFrame: 'camera',
          samplePoints(queryPoints) {
            const name = `border-${sampleCount++}`;
            const output = {
              positions: createTransientView(graph, `${name}-xyz`, 'float32x3', 1),
              normals: createTransientView(graph, `${name}-normal`, 'float32x3', 1),
              depth: createTransientView(graph, `${name}-depth`, 'float32', 1),
              validity: createTransientView(graph, `${name}-validity`, 'uint32', 1)
            };
            graph.add(
              new GPUPointAttributeSample({
                id: name,
                grid,
                searchRadius: 1,
                points: queryPoints,
                pointMap,
                normals: normalMap,
                validity: availability,
                output
              })
            );
            return output;
          }
        };
        return {views: new Map([['camera', view]])};
      }
    });
    const measure = (x: number) =>
      query.dispatch({
        name: 'measure',
        arguments: {
          a: {kind: 'point', point: {view: 'camera', x: 0, y: 0}},
          b: {kind: 'point', point: {view: 'camera', x, y: 0}}
        }
      });
    const inside = 1.5 - 2 ** -27;
    expect((await measure(inside)).value).toMatchObject({
      distanceMeters: 3,
      depthPoints: [{depth: 2}, {x: inside, depth: 2}]
    });
    expect((await measure(1.5)).value).toMatchObject({
      distanceMeters: null,
      depthPoints: [{depth: 2}, {x: 1.5, depth: -1}]
    });
  } finally {
    for (const buffer of [points, normals, validity]) buffer.destroy();
  }
});
