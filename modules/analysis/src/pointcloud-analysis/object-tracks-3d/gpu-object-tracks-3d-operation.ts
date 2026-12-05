// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_FRAME_STAMP_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUObjectTracks3D,
  OBJECT_TRACKS_3D_OUTPUT_FIELDS,
  OBJECT_TRACKS_3D_STATUS_FIELDS,
  type GPUObjectTracks3DProps
} from './gpu-object-tracks-3d';
import {
  MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT,
  OBJECT_TRACKS_3D_ID,
  resolveObjectTracks3DGrid
} from './object-tracks-3d-parameters';

export type GPUObjectTracks3DOperationProps = Pick<
  GPUObjectTracks3DProps,
  'id' | 'grid' | 'frameCount' | 'spatialContext' | 'labelEncoding'
> & {
  /** Declared number of rows in objectIds, used to size the logical outputs. */
  objectCount: number;
  objectIds: string;
  frameStamps: string;
  geometry: {validity?: string} & (
    | {kind: 'depth'; depth: string; intrinsics: string}
    | {kind: 'point-map'; pointMap: string}
  );
  labels?: string;
  /** Optional packed [frame, label slot] stable IDs for zero-based labels. */
  labelSlotObjectIds?: string;
  pointTracks?: {
    queryCount: number;
    positions: string;
    occlusion: string;
    validity: string;
    objectIds: string;
  };
  cameraToWorld?: {transform: string; validity?: string};
  inputComplete?: string;
  output: {
    frameStamps: string;
    objectId: string;
    xyz: string;
    velocity: string;
    velocityValidity: string;
    validity: string;
    gap: string;
    occlusion: string;
    pointCount: string;
    status: {complete: string};
  };
};

/** Object trajectories as a command operation with named values in a published GPUGraph. */
export class GPUObjectTracks3DOperation extends GPUContributorOperation {
  constructor(props: GPUObjectTracks3DOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'frameCount',
      'objectCount',
      'objectIds',
      'frameStamps',
      'spatialContext',
      'geometry',
      'labels',
      'labelEncoding',
      'labelSlotObjectIds',
      'pointTracks',
      'cameraToWorld',
      'inputComplete',
      'output'
    ]);
    const {
      id = OBJECT_TRACKS_3D_ID,
      frameCount,
      objectCount,
      labels,
      labelEncoding,
      labelSlotObjectIds,
      inputComplete,
      geometry,
      pointTracks,
      cameraToWorld,
      spatialContext
    } = fields;
    const {width, height} = resolveObjectTracks3DGrid(id, fields.grid, frameCount);
    validateCapacity(id, 'objectCount', objectCount, 1, MAXIMUM_OBJECT_TRACKS_3D_OBJECT_COUNT);
    const rowCount = frameCount * objectCount;
    validateRequirement(
      id,
      labels !== undefined || pointTracks !== undefined,
      'labels or pointTracks must be supplied'
    );
    validateRequirement(
      id,
      labelSlotObjectIds === undefined || labels !== undefined,
      'labelSlotObjectIds requires labels'
    );
    validateRequirement(
      id,
      labelSlotObjectIds === undefined || labelEncoding !== 'object-id',
      "labelSlotObjectIds requires labelEncoding 'slot'"
    );
    const geometryNames = captureGeometryNames(id, geometry);
    const trackingNames =
      pointTracks &&
      captureConstructionFields(pointTracks, [
        'queryCount',
        'positions',
        'occlusion',
        'validity',
        'objectIds'
      ]);
    const poseNames =
      cameraToWorld && captureConstructionFields(cameraToWorld, ['transform', 'validity']);
    const positionContext = spatialContext && snapshotConstructionSpatialContext(spatialContext);
    validateRequirement(id, Boolean(fields.output), 'output must supply trajectory value names');
    const output = captureConstructionFields(fields.output, OBJECT_TRACKS_3D_OUTPUT_FIELDS);
    validateRequirement(
      id,
      Boolean(output.status),
      'output.status must supply a complete value name'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      OBJECT_TRACKS_3D_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    super({
      id,
      inputs: {
        objectIds: fields.objectIds,
        inputFrameStamps: fields.frameStamps,
        ...(labels === undefined ? {} : {labels}),
        ...(labelSlotObjectIds === undefined ? {} : {labelSlotObjectIds}),
        ...(inputComplete === undefined ? {} : {inputComplete}),
        ...(geometryNames.kind === 'point-map'
          ? {pointMap: geometryNames.pointMap}
          : {depth: geometryNames.depth, intrinsics: geometryNames.intrinsics}),
        ...(geometryNames.validity === undefined ? {} : {geometryValidity: geometryNames.validity}),
        ...(trackingNames
          ? {
              queryPositions: trackingNames.positions,
              queryOcclusion: trackingNames.occlusion,
              queryValidity: trackingNames.validity,
              queryObjectIds: trackingNames.objectIds
            }
          : {}),
        ...(poseNames ? {poseTransform: poseNames.transform} : {}),
        ...(poseNames?.validity === undefined ? {} : {poseValidity: poseNames.validity})
      },
      outputs: {
        frameStamps: {
          value: output.frameStamps,
          format: 'uint32',
          length: rowCount * GPU_FRAME_STAMP_LAYOUT.wordCount
        },
        objectId: {value: output.objectId, format: 'uint32', length: rowCount},
        xyz: {value: output.xyz, format: 'float32x3', length: rowCount},
        velocity: {value: output.velocity, format: 'float32x3', length: rowCount},
        velocityValidity: {value: output.velocityValidity, format: 'uint32', length: rowCount},
        validity: {value: output.validity, format: 'uint32', length: rowCount},
        gap: {value: output.gap, format: 'uint32', length: rowCount},
        occlusion: {value: output.occlusion, format: 'uint32', length: rowCount},
        pointCount: {value: output.pointCount, format: 'uint32', length: rowCount},
        complete: {value: status.complete, format: 'uint32', length: 1}
      },
      createContributor: getView => {
        const objectIds = getView('objectIds', 'uint32');
        validateCapacity(id, 'objectIds.length', objectIds.length, objectCount, objectCount);
        const validity =
          geometryNames.validity === undefined ? undefined : getView('geometryValidity', 'uint32');
        return new GPUObjectTracks3D({
          id,
          grid: {width, height},
          frameCount,
          objectIds,
          frameStamps: getView('inputFrameStamps', 'uint32'),
          spatialContext: positionContext,
          labels: labels === undefined ? undefined : getView('labels', 'uint32'),
          labelEncoding,
          labelSlotObjectIds:
            labelSlotObjectIds === undefined ? undefined : getView('labelSlotObjectIds', 'uint32'),
          inputComplete:
            inputComplete === undefined ? undefined : getView('inputComplete', 'uint32'),
          geometry:
            geometryNames.kind === 'point-map'
              ? {kind: 'point-map', pointMap: getView('pointMap', 'float32x3'), validity}
              : {
                  kind: 'depth',
                  depth: getView('depth', 'float32'),
                  intrinsics: getView('intrinsics', 'float32x4'),
                  validity
                },
          pointTracks: trackingNames && {
            queryCount: trackingNames.queryCount,
            positions: getView('queryPositions', 'float32'),
            occlusion: getView('queryOcclusion', 'float32'),
            validity: getView('queryValidity', 'uint32'),
            objectIds: getView('queryObjectIds', 'uint32')
          },
          cameraToWorld: poseNames && {
            transform: getView('poseTransform', 'float32'),
            validity:
              poseNames.validity === undefined ? undefined : getView('poseValidity', 'uint32')
          },
          output: {
            frameStamps: getView<'uint32'>('frameStamps'),
            objectId: getView<'uint32'>('objectId'),
            xyz: getView<'float32x3'>('xyz'),
            velocity: getView<'float32x3'>('velocity'),
            velocityValidity: getView<'uint32'>('velocityValidity'),
            validity: getView<'uint32'>('validity'),
            gap: getView<'uint32'>('gap'),
            occlusion: getView<'uint32'>('occlusion'),
            pointCount: getView<'uint32'>('pointCount'),
            status: {complete: getView<'uint32'>('complete')}
          }
        });
      }
    });
  }
}

function captureGeometryNames(
  id: string,
  geometry: GPUObjectTracks3DOperationProps['geometry']
): GPUObjectTracks3DOperationProps['geometry'] {
  const ports: {
    kind: 'depth' | 'point-map';
    depth?: string;
    intrinsics?: string;
    pointMap?: string;
    validity?: string;
  } = geometry;
  validateRequirement(
    id,
    typeof ports === 'object' && ports !== null,
    "geometry.kind must be 'depth' or 'point-map'"
  );
  const {kind, validity} = captureConstructionFields(ports, ['kind', 'validity']);
  validateRequirement(
    id,
    kind === 'depth' || kind === 'point-map',
    "geometry.kind must be 'depth' or 'point-map'"
  );
  if (kind === 'point-map') {
    const {pointMap} = captureConstructionFields(ports, ['pointMap']);
    validateRequirement(
      id,
      typeof pointMap === 'string',
      'geometry.pointMap must name a graph value'
    );
    return {kind, pointMap, validity};
  }
  const {depth, intrinsics} = captureConstructionFields(ports, ['depth', 'intrinsics']);
  validateRequirement(id, typeof depth === 'string', 'geometry.depth must name a graph value');
  validateRequirement(
    id,
    typeof intrinsics === 'string',
    'geometry.intrinsics must name a graph value'
  );
  return {kind, depth, intrinsics, validity};
}
