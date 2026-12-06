// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  packGPUFrameStamp,
  validateGPUPinholeRecord
} from '../../analysis-core/contracts/camera-geometry';
import {SpatialPerceptionQuery} from './spatial-perception-query';
import {
  publishCrossView,
  publishQueryTrack,
  queryPointDistance,
  sampleQueryPoint,
  type GPUQueryEndpoint
} from './gpu-query-geometry';
import {
  captureQueryObjects,
  combineQueryStatus,
  countQueryObjects,
  getBoxDistanceStatus,
  queryObjectCenter,
  queryObjectRelation,
  QUERY_OBJECT_CENTER_COMPLETE_WORD,
  queryStatusWithoutRequiredCount,
  selectQueryObjects,
  type QueryObjectRows
} from './gpu-query-objects';
import type {
  GPUQueryMedia,
  GPUQueryScene,
  GPUQuerySceneProps,
  GPUQueryView
} from './gpu-query-scene-ports';
import {GPUQueryScope, MISSING_ID} from './gpu-query-scope';
import type {SpatialPerceptionQueryStages, SpatialQueryLabelMask} from './spatial-query-stages';

const ID = 'spatial-perception-query';
// Bounds scalar copy indices and permits native producer images through 4096 × 4096.
const MAXIMUM_MEDIA_PIXELS = 4096 * 4096;

function checkMedia(scope: GPUQueryScope, media: GPUQueryMedia, name: string): void {
  validateCapacity(scope.id, `${name}.width`, media.width, 1, 4096);
  validateCapacity(scope.id, `${name}.height`, media.height, 1, 4096);
  validateCapacity(scope.id, `${name}.mediaIndex`, media.mediaIndex, 0, 0xfffffffe);
  if (media.kind === 'video') {
    const {timestampMicroseconds} = media;
    validateRequirement(
      scope.id,
      timestampMicroseconds >= 0,
      `${name}.timestampMicroseconds must be a nonnegative clip timestamp in integer microseconds`
    );
    packGPUFrameStamp({frameIndex: media.frameIndex ?? 0, timestampMicroseconds}, scope.id);
  }
}

function bindStages(
  scope: GPUQueryScope,
  scene: GPUQueryScene
): SpatialPerceptionQueryStages<GPUQueryEndpoint, QueryObjectRows> {
  const objects = scene.objects && captureQueryObjects(scope, scene.objects);
  const {views, textPointing, projectPoint, relations, tracks} = scene;

  if (objects?.camera) {
    checkMedia(scope, objects.camera.media, 'objects.camera.media');
    validateGPUPinholeRecord(scope.id, 'objects.camera.intrinsics', objects.camera.intrinsics);
  }
  function getView(name: string): GPUQueryView {
    const view = views?.get(name);
    validateRequirement(scope.id, view !== undefined, 'view must name a configured scene view');
    checkMedia(scope, view.media, 'view.media');
    return view;
  }

  function select(
    objectInputs: NonNullable<typeof objects>,
    className: string | undefined,
    text?: ReturnType<NonNullable<GPUQueryScene['textPointing']>>
  ) {
    if (text) checkMedia(scope, text.media, 'textPointing.media');
    const cameraIntrinsics = scene.cameraIntrinsics?.map(intrinsics => ({...intrinsics}));
    const rows = selectQueryObjects(scope, objectInputs, className, text);
    return {
      rows,
      read: async () => {
        const {value, status} = await rows.read();
        return {
          value: {
            objects: value.map(({object}) => object),
            metricFrame: objectInputs.metricFrame,
            cameraIntrinsics
          },
          status
        };
      }
    };
  }

  const labels = objects?.labels;
  return {
    selectObjects: objects && (className => select(objects, className)),
    pointByText:
      objects && textPointing && (text => select(objects, undefined, textPointing(text))),
    countObjects: objects && (className => countQueryObjects(scope, objects, className)),
    objectRelations:
      objects &&
      relations &&
      ((first, second) => queryObjectRelation(scope, objects, relations, first, second)),
    objectDistance:
      objects &&
      relations &&
      ((first, second) => queryObjectRelation(scope, objects, relations, first, second, 'measure')),
    objectCenter:
      objects &&
      (objectId => ({
        words: queryObjectCenter(scope, objects, objectId, true),
        frame: objects.metricFrame,
        unresolvedCountView: objects.status?.unresolvedCount,
        readStatus: scope.status(queryStatusWithoutRequiredCount(objects.status))
      })),
    selfDistance:
      objects &&
      (objectId => {
        const endpoint = queryObjectCenter(scope, objects, objectId, true);
        const readEndpoint = scope.copyWords(endpoint, endpoint.length);
        const status = scope.status(queryStatusWithoutRequiredCount(objects.status));
        const pairStatus = scope.status(queryStatusWithoutRequiredCount(relations?.pairStatus));
        return {
          read: async () => {
            const words = await readEndpoint();
            return {
              value: {distanceMeters: words[3] !== 0 ? 0 : null},
              status: getBoxDistanceStatus(
                combineQueryStatus(await status(), await pairStatus()),
                words[QUERY_OBJECT_CENTER_COMPLETE_WORD] === 1
              )
            };
          }
        };
      }),
    samplePoint: views && (point => sampleQueryPoint(scope, getView(point.view), point)),
    pointDistance: (first, second) => queryPointDistance(scope, first, second),
    crossView:
      projectPoint &&
      ((point, viewB) => {
        getView(point.view);
        const destinationMedia = {...getView(viewB).media};
        const input = scope.pixels(point.x, point.y);
        return publishCrossView(scope, projectPoint(point.view, viewB, input), destinationMedia);
      }),
    objectTrack: tracks && (objectId => publishQueryTrack(scope, tracks, objectId)),
    selectMasks:
      labels &&
      (rows => {
        const maskMedia = {...labels.media};
        checkMedia(scope, maskMedia, 'objects.labels.media');
        const pixelCount = maskMedia.width * maskMedia.height;
        validateCapacity(
          scope.id,
          'objects.labels pixel count',
          pixelCount,
          1,
          MAXIMUM_MEDIA_PIXELS
        );
        scope.check('objects.labels.pixels', labels.pixels, 'uint32', pixelCount);
        const readLabels = scope.copyWords(labels.pixels, pixelCount);
        const readStatus = scope.status(labels.status);
        return {
          read: async () => {
            const selected = (await rows.read()).value;
            const withLabels = selected.filter(({labelValue}) => labelValue !== MISSING_ID);
            const missing = selected.length - withLabels.length;
            const pixels = withLabels.length ? await readLabels() : undefined;
            const value: SpatialQueryLabelMask[] = pixels
              ? withLabels.map(({object, labelValue}) => ({
                  labels: pixels,
                  width: maskMedia.width,
                  height: maskMedia.height,
                  mediaIndex: maskMedia.mediaIndex,
                  ...(maskMedia.kind === 'video' && {
                    timestampMicroseconds: maskMedia.timestampMicroseconds
                  }),
                  objectId: object.objectId,
                  labelValue
                }))
              : [];
            return {
              value,
              status: combineQueryStatus(
                await readStatus(),
                {
                  requiredCount: selected.length,
                  complete: missing > 0 ? 0 : undefined
                },
                missing
              )
            };
          }
        };
      }),
    submit: () => scope.submit(),
    close: () => scope.close()
  };
}

/** Build the seven query routes from documented SP producer GPU views. */
export function createGPUQueryScene(
  props: GPUQuerySceneProps
): SpatialPerceptionQuery<GPUQueryEndpoint, QueryObjectRows> {
  const {id = ID, device, bindScene} = props;
  validateRequirement(ID, typeof id === 'string' && id.length > 0, 'id must be a nonempty string');
  validateRequirement(
    id,
    typeof bindScene === 'function',
    'bindScene must be a scene view factory'
  );
  validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
  return new SpatialPerceptionQuery<GPUQueryEndpoint, QueryObjectRows>({
    id,
    openQuery() {
      const scope = new GPUQueryScope(device, id);
      try {
        return bindStages(scope, bindScene(scope.graph));
      } catch (error) {
        scope.close();
        throw error;
      }
    }
  });
}
