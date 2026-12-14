// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {GPU_CAMERA_GEOMETRY_WGSL} from '../../analysis-core/contracts/camera-geometry';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {ObjectTracks3DPlan} from './gpu-object-tracks-3d';
import {
  getCoordinateKeyBody,
  getLiftBody,
  getLiftDeclarations,
  getMaskLocationsBody,
  getMedianBody,
  getObjectSlotDeclaration,
  getPublishCentroidBody,
  getPublishObservationBody,
  getTrackLocationsBody,
  getTransformBody,
  getValidateMetadataBody,
  getVelocityBody,
  OBJECT_TRACKS_COORDINATE_KEY_WGSL,
  OBJECT_TRACKS_MEDIAN_WGSL,
  OBJECT_TRACKS_POSE_TRANSLATION_WGSL,
  OBJECT_TRACKS_POSE_VALIDATION_WGSL,
  OBJECT_TRACKS_PUBLISH_CENTROID_WGSL,
  OBJECT_TRACKS_STAMP_VALIDATION_WGSL,
  OBJECT_TRACKS_TRANSFORM_WGSL,
  OBJECT_TRACKS_VELOCITY_WGSL
} from './object-tracks-3d-kernels';
import {OBJECT_TRACKS_3D_FRAME_MOTION_WORD_COUNT} from './object-tracks-3d-parameters';

const OPERATION = 'GPUObjectTracks3D';

export function createObjectTracks3DNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ObjectTracks3DPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    frameCount,
    objectCount,
    objectIds,
    frameStamps,
    inputComplete,
    labels,
    labelSlotObjectIds,
    pointTracks,
    geometry,
    cameraToWorld,
    maskSampleCount,
    trackSampleCount,
    sampleCount,
    rowCount,
    output
  } = plan;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratchId = `${id}-internal`;
  const scratch = <Format extends 'uint32' | 'uint32x2' | 'float32x3'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${scratchId}-${name}`, format, length);
  const kernel = (name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...props}));
  };
  const binding = getWGSLKernelBinding;

  const metadata = scratch('metadata', 'uint32', 1);
  // Shared four-word stamp, the original translation bits and validated pose status.
  const frameMotion = scratch(
    'frame-motion',
    'uint32',
    frameCount * OBJECT_TRACKS_3D_FRAME_MOTION_WORD_COUNT
  );
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-metadata`,
      operation: OPERATION,
      view: metadata,
      type: 'u32',
      value: '0u'
    })
  );
  kernel('validate-metadata', {
    bindings: [
      binding('objectIds', objectIds),
      binding('frameStamps', frameStamps),
      ...(cameraToWorld ? [binding('poses', cameraToWorld.transform)] : []),
      binding('frameMotion', frameMotion, 'read_write'),
      binding('metadata', metadata, 'atomic')
    ],
    invocationCount: Math.max(frameCount, objectCount),
    declarations:
      OBJECT_TRACKS_STAMP_VALIDATION_WGSL +
      (cameraToWorld
        ? OBJECT_TRACKS_POSE_TRANSLATION_WGSL + OBJECT_TRACKS_POSE_VALIDATION_WGSL
        : ''),
    body: getValidateMetadataBody(plan)
  });

  // [trajectory row, global raster pixel] per candidate, with masks preceding queries.
  const locations = scratch('sample-locations', 'uint32x2', sampleCount);
  const visibilityEvidence = pointTracks
    ? scratch('visibility-evidence', 'uint32', rowCount)
    : undefined;
  const objectSlots = getObjectSlotDeclaration(objectCount);
  if (labels) {
    kernel('locate-mask-pixels', {
      bindings: [
        binding('labels', labels),
        ...(labelSlotObjectIds ? [binding('labelSlotObjectIds', labelSlotObjectIds)] : []),
        binding('objectIds', objectIds),
        binding('metadata', metadata),
        binding('locations', locations, 'read_write')
      ],
      invocationCount: maskSampleCount,
      declarations: objectSlots,
      body: getMaskLocationsBody(plan)
    });
  }
  if (pointTracks && visibilityEvidence) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-visibility`,
        operation: OPERATION,
        view: visibilityEvidence,
        type: 'u32',
        value: '0u'
      })
    );
    kernel('locate-queries', {
      bindings: [
        binding('queryPositions', pointTracks.positions),
        binding('occlusionLogits', pointTracks.occlusion),
        binding('trackingValidity', pointTracks.validity),
        binding('queryObjectIds', pointTracks.objectIds),
        binding('objectIds', objectIds),
        binding('metadata', metadata),
        binding('locations', locations, 'read_write'),
        binding('visibilityEvidence', visibilityEvidence, 'atomic')
      ],
      invocationCount: trackSampleCount,
      declarations: `${objectSlots}\n${IS_FINITE_VALUE_WGSL}\n${GPU_CAMERA_GEOMETRY_WGSL}`,
      body: getTrackLocationsBody(plan)
    });
  }

  const lifted = scratch('lifted', 'float32x3', sampleCount);
  const groupKeys = scratch('group-keys', 'uint32', sampleCount);
  kernel('lift', {
    bindings: [
      binding('locations', locations),
      ...(geometry.validity ? [binding('geometryValidity', geometry.validity)] : []),
      ...(geometry.kind === 'depth'
        ? [
            binding('depth', geometry.depth),
            binding('intrinsics', geometry.intrinsics),
            ...(pointTracks ? [binding('queryPositions', pointTracks.positions)] : [])
          ]
        : [binding('pointMap', geometry.pointMap)]),
      binding('groupKeys', groupKeys, 'read_write'),
      binding('lifted', lifted, 'read_write')
    ],
    invocationCount: sampleCount,
    declarations: getLiftDeclarations(geometry.kind === 'depth'),
    body: getLiftBody(plan)
  });
  if (cameraToWorld) {
    kernel('apply-camera-poses', {
      bindings: [
        binding('poses', cameraToWorld.transform),
        binding('frameMotion', frameMotion),
        ...(cameraToWorld.validity ? [binding('poseValidity', cameraToWorld.validity)] : []),
        binding('groupKeys', groupKeys, 'read_write'),
        binding('lifted', lifted, 'read_write')
      ],
      invocationCount: sampleCount,
      declarations: OBJECT_TRACKS_TRANSFORM_WGSL,
      body: getTransformBody(plan)
    });
  }

  const coordinateKeys = scratch('coordinate-keys', 'uint32', sampleCount);
  const coordinatesByCoordinate = scratch('coordinates-by-coordinate', 'uint32', sampleCount);
  const groupsByCoordinate = scratch('groups-by-coordinate', 'uint32', sampleCount);
  const sortedGroups = scratch('sorted-groups', 'uint32', sampleCount);
  const sortedCoordinates = scratch('sorted-coordinates', 'uint32', sampleCount);
  const segmentOffsets = scratch('segment-offsets', 'uint32', rowCount + 1);
  const medians = scratch('medians', 'float32x3', cameraToWorld ? rowCount * 2 : rowCount);
  for (const axis of [0, 1, 2]) {
    kernel(`pack-coordinate-${axis}`, {
      bindings: [
        binding('groupKeys', groupKeys),
        binding('lifted', lifted),
        binding('coordinateKeys', coordinateKeys, 'read_write')
      ],
      invocationCount: sampleCount,
      declarations: OBJECT_TRACKS_COORDINATE_KEY_WGSL,
      body: getCoordinateKeyBody(axis, rowCount)
    });
    nodes.push(
      ...new GPUSort({
        id: `${scratchId}-sort-coordinate-${axis}`,
        keys: coordinateKeys,
        values: groupKeys,
        outputKeys: coordinatesByCoordinate,
        outputValues: groupsByCoordinate
      }).getCommandNodes(graph)
    );
    // Stability preserves the coordinate order among observations in the same trajectory row.
    nodes.push(
      ...new GPUSort({
        id: `${scratchId}-sort-group-${axis}`,
        keys: groupsByCoordinate,
        values: coordinatesByCoordinate,
        outputKeys: sortedGroups,
        outputValues: sortedCoordinates,
        keyBits: getSortKeyBits(rowCount)
      }).getCommandNodes(graph)
    );
    if (axis === 0) {
      // Each axis sorts the same group keys, so their segment offsets agree.
      nodes.push(
        createSortedSegmentOffsetsNode(graph, {
          id: `${id}-segment-offsets`,
          operation: OPERATION,
          segmentCount: rowCount,
          sortedKeys: sortedGroups,
          segmentOffsets
        })
      );
    }
    kernel(`median-${axis}`, {
      bindings: [
        binding('segmentOffsets', segmentOffsets),
        binding('sortedCoordinates', sortedCoordinates),
        binding('medians', medians, 'read_write')
      ],
      invocationCount: rowCount,
      declarations: OBJECT_TRACKS_MEDIAN_WGSL,
      body: getMedianBody(axis, Boolean(cameraToWorld))
    });
  }
  kernel('publish-observations', {
    bindings: [
      binding('segmentOffsets', segmentOffsets),
      ...(visibilityEvidence ? [binding('visibilityEvidence', visibilityEvidence)] : []),
      binding('pointCount', output.pointCount, 'read_write'),
      binding('validity', output.validity, 'read_write'),
      binding('gaps', output.gap, 'read_write'),
      binding('occlusions', output.occlusion, 'read_write')
    ],
    invocationCount: rowCount,
    body: getPublishObservationBody(Boolean(pointTracks))
  });
  kernel('publish-centroids', {
    bindings: [
      binding('objectIds', objectIds),
      binding('frameMotion', frameMotion),
      binding('metadata', metadata),
      binding('medians', medians),
      binding('xyz', output.xyz, 'read_write'),
      binding('outputObjectId', output.objectId, 'read_write'),
      binding('outputFrameStamps', output.frameStamps, 'read_write')
    ],
    invocationCount: rowCount,
    declarations: OBJECT_TRACKS_PUBLISH_CENTROID_WGSL,
    body: getPublishCentroidBody(frameCount, Boolean(cameraToWorld))
  });
  kernel('publish-complete', {
    bindings: [
      binding('metadata', metadata),
      ...(inputComplete ? [binding('upstreamComplete', inputComplete)] : []),
      binding('complete', output.status.complete, 'read_write')
    ],
    invocationCount: 1,
    body: /* wgsl */ `
    let accepted = metadata[metadataOffset] == 0u ${inputComplete ? '&& upstreamComplete[upstreamCompleteOffset] == 1u' : ''};
    complete[completeOffset] = select(0u, 1u, accepted);
    `
  });

  const prefixes = scratch('observed-prefixes', 'uint32', rowCount);
  const observedRows = scratch('observed-rows', 'uint32', rowCount);
  nodes.push(
    ...new GPUScan({
      id: `${scratchId}-scan-observed`,
      input: output.validity,
      output: prefixes,
      mode: 'exclusive'
    }).getCommandNodes(graph)
  );
  kernel('scatter-observed', {
    bindings: [
      binding('validity', output.validity),
      binding('prefixes', prefixes),
      binding('observedRows', observedRows, 'read_write')
    ],
    invocationCount: rowCount,
    body: /* wgsl */ `
    if (validity[validityOffset + index] != 0u) {
      observedRows[observedRowsOffset + prefixes[prefixesOffset + index]] = index;
    }
    `
  });
  kernel('publish-velocity', {
    bindings: [
      binding('validity', output.validity),
      binding('metadata', metadata),
      binding('prefixes', prefixes),
      binding('observedRows', observedRows),
      binding('frameMotion', frameMotion),
      binding('medians', medians),
      binding('velocity', output.velocity, 'read_write'),
      binding('velocityValidity', output.velocityValidity, 'read_write')
    ],
    invocationCount: rowCount,
    declarations: OBJECT_TRACKS_VELOCITY_WGSL,
    body: getVelocityBody(frameCount, Boolean(cameraToWorld))
  });
  return nodes;
}
