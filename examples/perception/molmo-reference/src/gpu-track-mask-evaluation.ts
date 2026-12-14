// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPU_BACKGROUND_LABEL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateCapacity,
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../../modules/analysis/src/analysis-core/index';
import {createContributorTransientView} from '../../../../modules/analysis/src/analysis-core/kernels/contributor-transient-view';
import {
  GPUObjectTracks3D,
  GPUPointTrackPixelCentres,
  type GPUObjectTracks3DProps
} from '../../../../modules/analysis/src/pointcloud-analysis/object-tracks-3d/index';
import {
  GPUPerceptionLabelMaskStack,
  GPUPerceptionMaskLabelStack,
  GPUPerceptionMetrics,
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  type GPUPerceptionMaskLabel,
  type GPUPerceptionMaskLabelStackProps
} from '../../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import type {GPUVideoPointTrackingOutput} from '../../../../modules/analysis/src/raster-analysis/video-point-tracking/index';

const ID = 'track-mask-evaluation';

export type TrackMaskLabelSource = Omit<GPUPerceptionMaskLabel, 'slot'> & {objectId: number};

/** Shared slot order for the GPU objectIds upload, mask producers and reference planes. */
export function prepareTrackMaskSlots(
  objectIds: ArrayLike<number>,
  frames: readonly (readonly TrackMaskLabelSource[])[]
): {objectIds: Uint32Array; frames: GPUPerceptionMaskLabel[][]} {
  validateCapacity(
    ID,
    'objectIds.length',
    objectIds.length,
    1,
    MAXIMUM_PERCEPTION_METRIC_INSTANCES
  );
  const ordered = Array.from(objectIds).sort((first, second) => first - second);
  const slots = new Map<number, number>();
  for (const [slot, objectId] of ordered.entries()) {
    validateCapacity(ID, 'objectIds[]', objectId, 0, GPU_BACKGROUND_LABEL - 1);
    validateRequirement(ID, !slots.has(objectId), 'objectIds must be unique');
    slots.set(objectId, slot);
  }
  return {
    objectIds: Uint32Array.from(ordered),
    frames: frames.map(frame =>
      frame.map(({objectId, maskLogits, complete}) => {
        const slot = slots.get(objectId);
        validateRequirement(
          ID,
          slot !== undefined,
          'each frame mask objectId must appear in objectIds'
        );
        return {slot, maskLogits, complete};
      })
    )
  };
}

export type TrackMaskEvaluationProps = {
  id?: string;
  tracks: Omit<
    GPUObjectTracks3DProps,
    'id' | 'labels' | 'labelEncoding' | 'labelSlotObjectIds' | 'pointTracks'
  >;
  labels: Pick<GPUPerceptionMaskLabelStackProps, 'frames' | 'inputComplete' | 'output'>;
  pointTracks?: {
    source: Pick<GPUVideoPointTrackingOutput, 'positions' | 'occlusion' | 'validity'> & {
      status: Pick<GPUVideoPointTrackingOutput['status'], 'complete'>;
    };
    objectIds: GraphDataView<'uint32'>;
    /** Caller-owned converted centre-origin XY, same linear order and length as source.positions. */
    positions: GraphDataView<'float32'>;
  };
  maskEvaluation?: {
    /** Aligned binary [slot, frame, y, x] annotations. */
    reference: GraphDataView<'uint32'>;
    /** Optional aligned annotation mask. Zero excludes a cell whose reference is unknown. */
    mask?: GraphDataView<'uint32'>;
    /** Caller-owned expanded prediction planes in the same order. */
    prediction: GraphDataView<'uint32'>;
    /** One clip-wide IoU per slot. Treat as provisional whenever labels.output.status.complete is zero. */
    iou: GraphDataView<'float32'>;
  };
};

/** Adds the format boundaries and consumers after the tracker and per-frame mask producers. */
export function addTrackMaskEvaluation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id = ID, tracks, labels, pointTracks, maskEvaluation}: TrackMaskEvaluationProps
): void {
  validateRequirement(
    id,
    labels.frames.length === tracks.frameCount,
    'labels.frames must match tracks.frameCount'
  );
  const {
    grid,
    frameCount,
    objectIds,
    frameStamps,
    spatialContext,
    geometry,
    cameraToWorld,
    inputComplete,
    output
  } = tracks;
  const {width, height} = grid;
  const objectCount = objectIds.length;
  const trackerSource = pointTracks?.source;
  const trackerComplete = trackerSource?.status.complete;
  const maskComplete = labels.output.status.complete;
  const labelView = labels.output.labels;
  const externalInputs: Record<string, GraphDataView | undefined> = {
    'tracks.objectIds': objectIds,
    'tracks.frameStamps': frameStamps,
    'tracks.inputComplete': inputComplete,
    'labels.inputComplete': labels.inputComplete,
    'tracks.geometry.validity': geometry.validity,
    'tracks.geometry.depth': geometry.kind === 'depth' ? geometry.depth : undefined,
    'tracks.geometry.intrinsics': geometry.kind === 'depth' ? geometry.intrinsics : undefined,
    'tracks.geometry.pointMap': geometry.kind === 'point-map' ? geometry.pointMap : undefined,
    'tracks.cameraToWorld.transform': cameraToWorld?.transform,
    'tracks.cameraToWorld.validity': cameraToWorld?.validity,
    'pointTracks.source.positions': trackerSource?.positions,
    'pointTracks.source.occlusion': trackerSource?.occlusion,
    'pointTracks.source.validity': trackerSource?.validity,
    'pointTracks.source.status.complete': trackerComplete,
    'pointTracks.objectIds': pointTracks?.objectIds,
    'maskEvaluation.reference': maskEvaluation?.reference,
    'maskEvaluation.mask': maskEvaluation?.mask
  };
  for (const [frameIndex, masks] of labels.frames.entries()) {
    for (const [maskIndex, mask] of masks.entries()) {
      const path = `labels.frames[${frameIndex}][${maskIndex}]`;
      externalInputs[`${path}.maskLogits`] = mask.maskLogits;
      externalInputs[`${path}.complete`] = mask.complete;
    }
  }
  const trackOutputs = {
    'tracks.output.frameStamps': output.frameStamps,
    'tracks.output.objectId': output.objectId,
    'tracks.output.xyz': output.xyz,
    'tracks.output.velocity': output.velocity,
    'tracks.output.velocityValidity': output.velocityValidity,
    'tracks.output.validity': output.validity,
    'tracks.output.gap': output.gap,
    'tracks.output.occlusion': output.occlusion,
    'tracks.output.pointCount': output.pointCount,
    'tracks.output.status.complete': output.status.complete
  };
  const intermediateOutputs = {
    'pointTracks.positions': pointTracks?.positions,
    'labels.output.labels': labelView,
    'labels.output.status.complete': maskComplete,
    'maskEvaluation.prediction': maskEvaluation?.prediction
  };
  const scoreOutputs = {'maskEvaluation.iou': maskEvaluation?.iou};
  const allOutputs = {...intermediateOutputs, ...trackOutputs, ...scoreOutputs};
  validateGraphOutputsDisjointFromInputs(id, allOutputs, externalInputs);
  validateDisjointWritableViews(id, allOutputs, {separateDispatches: true});
  validateGraphOutputsDisjointFromInputs(id, trackOutputs, intermediateOutputs);
  validateGraphOutputsDisjointFromInputs(id, scoreOutputs, intermediateOutputs);

  const certificatePorts = {
    'tracks.inputComplete': inputComplete,
    'pointTracks.source.status.complete': trackerComplete
  };
  for (const [name, view] of Object.entries(certificatePorts)) {
    if (view === undefined) continue;
    validateSinglePackedView(view, ['uint32'], {id, contributor: 'addTrackMaskEvaluation'}, name);
    validateViewLength(id, name, view, 1);
  }
  validateGraphChunkBindingRanges(graph, id, {...externalInputs, ...allOutputs});

  const converter =
    pointTracks &&
    new GPUPointTrackPixelCentres({
      id: `${id}-pixel-centres`,
      positions: pointTracks.source.positions,
      output: pointTracks.positions
    });
  const labelStack = new GPUPerceptionMaskLabelStack({
    id: `${id}-labels`,
    cellCount: width * height,
    objectCount,
    frames: labels.frames,
    inputComplete: labels.inputComplete,
    output: labels.output
  });
  const expansion =
    maskEvaluation &&
    new GPUPerceptionLabelMaskStack({
      id: `${id}-expand`,
      labels: labelView,
      objectCount,
      output: maskEvaluation.prediction
    });
  const metrics =
    maskEvaluation &&
    new GPUPerceptionMetrics({
      id: `${id}-mask-iou`,
      metric: 'masks',
      cellCount: width * height * frameCount,
      prediction: maskEvaluation.prediction,
      reference: maskEvaluation.reference,
      mask: maskEvaluation.mask,
      output: {iou: maskEvaluation.iou}
    });
  const trackComplete =
    inputComplete || trackerComplete
      ? createContributorTransientView(graph, `${id}-internal-track-input-complete`, 'uint32', 1)
      : maskComplete;
  const trackContributor = new GPUObjectTracks3D({
    id: `${id}-tracks`,
    grid,
    frameCount,
    objectIds,
    frameStamps,
    spatialContext,
    geometry,
    cameraToWorld,
    output,
    labels: labelView,
    labelEncoding: 'slot',
    inputComplete: trackComplete,
    pointTracks: pointTracks && {
      queryCount: pointTracks.objectIds.length,
      objectIds: pointTracks.objectIds,
      positions: pointTracks.positions,
      occlusion: pointTracks.source.occlusion,
      validity: pointTracks.source.validity
    }
  });
  if (converter) graph.add(converter);
  graph.add(labelStack);
  if (inputComplete || trackerComplete) {
    const certificates = {
      maskComplete,
      ...(inputComplete && {inputComplete}),
      ...(trackerComplete && {trackerComplete})
    };
    const checks = Object.keys(certificates).map(name => `${name}[${name}Offset] == 1u`);
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-track-input-complete`,
        operation: 'addTrackMaskEvaluation',
        invocationCount: 1,
        bindings: [
          ...Object.entries(certificates).map(([name, view]) => getWGSLKernelBinding(name, view)),
          getWGSLKernelBinding('trackComplete', trackComplete, 'read_write')
        ],
        body: `trackComplete[trackCompleteOffset] = u32(${checks.join(' && ')});`
      })
    );
  }
  graph.add(trackContributor);
  if (expansion && metrics) {
    graph.add(expansion);
    graph.add(metrics);
  }
}
