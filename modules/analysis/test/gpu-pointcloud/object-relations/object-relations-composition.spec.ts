// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_BACKGROUND_LABEL,
  packGPUPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createGPUQueryScene} from '../../../src/gpu-spatial-analysis/spatial-perception-query/index';
import {GPUObjectBoxTransform} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {
  GPUObjectBoxes3D,
  GPU_OBJECT_BOX_RECORD_LAYOUT
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {GPUObjectRelations} from '../../../src/pointcloud-analysis/object-relations/index';
import {createInputBuffer} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it.each([
  false,
  true
])('queries real fitted box relations with target-frame transform %s', async transform => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);

  const grid = {width: 10, height: 4};
  const pixelCount = grid.width * grid.height;
  const objectCount = 2;
  const pairCount = objectCount ** 2;
  const boxWordCount = objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords;
  const labels = new Uint32Array(pixelCount).fill(GPU_BACKGROUND_LABEL);
  const points = new Float32Array(pixelCount * 3);
  const validity = new Uint32Array(pixelCount);
  const centers = [
    [0, 1, 8],
    [0.5, -1.125, 7.75]
  ];
  const halfSizes = [
    [2, 1, 3],
    [1, 1, 0.5]
  ];
  for (let object = 0; object < objectCount; object++) {
    for (let corner = 0; corner < 8; corner++) {
      // Put each eight-corner support set entirely inside the labeled image.
      const pixel = (object + 1) * grid.width + 1 + corner;
      labels[pixel] = object;
      validity[pixel] = 1;
      for (let axis = 0; axis < 3; axis++) {
        const sign = (corner & (1 << axis)) === 0 ? -1 : 1;
        points[pixel * 3 + axis] = centers[object][axis] + sign * halfSizes[object][axis];
      }
    }
  }

  const labelBuffer = createInputBuffer(device, labels);
  const pointBuffer = createInputBuffer(device, points);
  const validityBuffer = createInputBuffer(device, validity);
  const classBuffer = createInputBuffer(device, new Uint32Array([3, 9]));
  const objectIdBuffer = createInputBuffer(device, new Uint32Array([17, 29]));
  const identityBuffer = createInputBuffer(device, new Uint32Array([17, 0, 29, 1]));
  const poseBuffer = transform
    ? createInputBuffer(device, packGPUPoseRecord([0, 0, 1, 1, 0, 1, 0, 0, -1, 0, 0, 20]))
    : undefined;
  try {
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        const fittedBoxes = createTransientView(graph, 'fitted-boxes', 'uint32', boxWordCount);
        graph.add(
          new GPUObjectBoxes3D({
            grid,
            objectCount,
            lowerPercentile: 0,
            upperPercentile: 1,
            labels: importGraphBuffer(graph, 'labels', labelBuffer, 'uint32'),
            pointMap: importGraphBuffer(graph, 'points', pointBuffer, 'float32x3'),
            validity: importGraphBuffer(graph, 'validity', validityBuffer, 'uint32'),
            classIds: importGraphBuffer(graph, 'classes', classBuffer, 'uint32'),
            objectIds: importGraphBuffer(graph, 'box-object-ids', objectIdBuffer, 'uint32'),
            output: {boxes: fittedBoxes}
          })
        );

        const boxes = poseBuffer
          ? createTransientView(graph, 'target-boxes', 'uint32', boxWordCount)
          : fittedBoxes;
        if (poseBuffer) {
          graph.add(
            new GPUObjectBoxTransform({
              objectCount,
              boxes: fittedBoxes,
              sourceToTarget: importGraphBuffer(graph, 'camera-to-rig', poseBuffer, 'float32'),
              output: {boxes}
            })
          );
        }

        const relations = {
          flags: createTransientView(graph, 'relation-flags', 'uint32', pairCount),
          distance: createTransientView(graph, 'relation-distance', 'float32', pairCount),
          nearestRows: createTransientView(graph, 'relation-nearest', 'uint32', pairCount),
          visibility: createTransientView(graph, 'relation-visibility', 'uint32', objectCount),
          status: {
            complete: createTransientView(graph, 'relation-complete', 'uint32', 1),
            invalidCount: createTransientView(graph, 'relation-invalid', 'uint32', 1),
            unresolvedCount: createTransientView(graph, 'relation-unresolved', 'uint32', 1)
          }
        };
        graph.add(
          new GPUObjectRelations({
            boxes,
            contactTolerance: 0.2,
            output: relations,
            ...(poseBuffer
              ? ({
                  viewpoint: [1, 0, 20],
                  cameraRight: [0, 0, -1],
                  cameraForward: [1, 0, 0]
                } as const)
              : {})
          })
        );
        return {
          objects: {
            boxes,
            metricFrame: poseBuffer ? 'rig' : 'camera',
            identities: importGraphBuffer(graph, 'query-identities', identityBuffer, 'uint32x2'),
            classNames: new Map([
              [3, 'base'],
              [9, 'top']
            ])
          },
          relations
        };
      }
    });

    const upper = await query.dispatch({name: 'relate', arguments: {a: 29, b: 17}});
    const lower = await query.dispatch({name: 'relate', arguments: {a: 17, b: 29}});
    expect(upper).toMatchObject({
      value: {
        distanceMeters: 0.125,
        relations: ['above', 'on', 'right', 'in-front', 'nearest-of-class', 'visible']
      },
      status: {complete: 1, invalidCount: 0, unresolvedCount: 0}
    });
    expect(lower).toMatchObject({
      value: {
        distanceMeters: 0.125,
        relations: ['below', 'left', 'behind', 'nearest-of-class', 'visible']
      },
      status: {complete: 1, invalidCount: 0, unresolvedCount: 0}
    });
    expect(await query.dispatch({name: 'findObjects', arguments: {class: 'top'}})).toMatchObject({
      value: {objects: [{objectId: 29, className: 'top', geometryStatus: 'ok'}]}
    });
  } finally {
    for (const buffer of [
      labelBuffer,
      pointBuffer,
      validityBuffer,
      classBuffer,
      objectIdBuffer,
      identityBuffer,
      poseBuffer
    ]) {
      buffer?.destroy();
    }
  }
});
