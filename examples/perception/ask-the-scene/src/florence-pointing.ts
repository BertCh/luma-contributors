// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {hashGPUComputationText} from '@luma-contributors/analysis/computation-record';
import {GPU_BACKGROUND_LABEL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {validateRequirement} from '../../../../modules/analysis/src/analysis-core/kernels/analysis-validation-error';
import {
  getFlorence2TextPointingProposals,
  type decodeFlorence2Boxes
} from '../../../../modules/analysis/src/raster-analysis/florence2/index';
import {
  getGPUTextPointingParameterValues,
  GPUTextPointing,
  packGPUTextPointingPhraseProposals,
  uploadGPUTextPointingPhraseProposals,
  type GPUTextPointingMask
} from '../../../../modules/analysis/src/raster-analysis/text-pointing/index';
import type {ImageSize} from './room';
import type {SceneBuffers} from './scene-buffers';

const ID = 'ask-the-scene-florence-pointing';

export type FlorencePhotoPointingProps = {
  sourceSize: ImageSize;
  /** SHA-256 of the original image bytes. */
  sourceSha256: string;
  proposals: ReturnType<typeof decodeFlorence2Boxes>;
  phrase: string;
  /** One scene box row per decoded proposal. Use 0xffffffff for an unassociated proposal. */
  proposalObjectRows: Uint32Array;
  /** Optional source-grid mask views indexed by decoded proposal row, on this graph. */
  proposalMasks?: readonly (GPUTextPointingMask | undefined)[];
  /** Required with GPU masks. Update when their association, contents or status changes. */
  proposalMaskRevision?: string;
  capacity?: number;
};

/** Declare source-grid pointing for an Ask the Scene text selection after compact token decoding. */
export function addFlorencePhotoPointing(buffers: SceneBuffers, props: FlorencePhotoPointingProps) {
  const {
    sourceSize,
    sourceSha256,
    proposals,
    phrase,
    proposalObjectRows,
    proposalMasks,
    proposalMaskRevision,
    capacity
  } = props;
  validateRequirement(
    ID,
    typeof sourceSha256 === 'string' && /^[0-9a-f]{64}$/.test(sourceSha256),
    'sourceSha256 must be a lowercase SHA-256 digest'
  );
  validateRequirement(
    ID,
    proposalObjectRows.length === proposals.boxes.length,
    'proposalObjectRows must have one entry per decoded proposal'
  );
  validateRequirement(
    ID,
    (proposalMasks?.length ?? 0) <= proposals.boxes.length,
    'proposalMasks must have at most one entry per decoded proposal'
  );
  validateRequirement(
    ID,
    !proposalMasks?.some(mask => mask !== undefined) ||
      (typeof proposalMaskRevision === 'string' && proposalMaskRevision.trim().length > 0),
    'proposalMaskRevision must identify the supplied GPU masks and their status'
  );
  const observed = buffers.observedObjectRows;
  const associatedRows = observed
    ? proposalObjectRows.map(row => (observed[row] === true ? row : GPU_BACKGROUND_LABEL))
    : proposalObjectRows;
  const edgeProposals = getFlorence2TextPointingProposals(proposals);
  const originalRows: number[] = [];
  let unresolvedCount = 0;
  const associated = edgeProposals.boxes.filter((proposal, row) => {
    if (proposal.phrase !== phrase) return false;
    if (associatedRows[row] === GPU_BACKGROUND_LABEL) {
      unresolvedCount++;
      return false;
    }
    originalRows.push(row);
    return true;
  });
  const packed = packGPUTextPointingPhraseProposals(
    {
      boxes: associated,
      status: unresolvedCount === 0 ? edgeProposals.status : {...edgeProposals.status, complete: 0}
    },
    phrase,
    capacity
  );
  const liveCount = packed.status.count[0];
  for (let slot = 0; slot < liveCount; slot++) {
    packed.sourceRows[slot] = originalRows[packed.sourceRows[slot]];
  }
  const masks =
    proposalMasks &&
    Array.from(packed.sourceRows.subarray(0, liveCount), row => proposalMasks[row]);
  const pointCapacity = Math.min(packed.sourceRows.length, proposals.boxes.length);
  const parameters = getGPUTextPointingParameterValues({
    intersectionOverUnionThreshold: 0.5,
    minimumSimilarity: -1,
    confidenceMidpoint: 0,
    confidenceScale: 1
  });
  const output = {
    points: buffers.view(`${ID}-points`, 'float32x4', pointCapacity),
    confidence: buffers.view(`${ID}-confidence`, 'float32', pointCapacity),
    instance: buffers.view(`${ID}-instance`, 'uint32', pointCapacity),
    status: buffers.status(ID, 'count', 'requiredCount', 'overflow', 'complete', 'invalidCount')
  };
  const {detections, query} = buffers.own(
    uploadGPUTextPointingPhraseProposals(buffers.graph, packed, `${ID}-proposals`)
  );
  const pointing = new GPUTextPointing({
    id: ID,
    width: sourceSize.width,
    height: sourceSize.height,
    detections,
    query,
    masks,
    output,
    parameters: buffers.view(`${ID}-parameters`, 'float32', parameters.length, parameters)
  });
  buffers.graph.add(pointing);
  buffers.groundingInputRevisions.set(
    ID,
    hashGPUComputationText(
      JSON.stringify([
        sourceSha256,
        sourceSize.width,
        sourceSize.height,
        phrase,
        capacity,
        proposals.boxes.map(({phrase, box}) => [phrase, box]),
        proposals.status.complete,
        proposals.status.invalidCount,
        Array.from(associatedRows),
        proposalMasks?.map(mask => mask !== undefined),
        proposalMaskRevision
      ])
    )
  );
  return {
    ...pointing.output,
    status: {
      ...pointing.output.status,
      // NMS sees only the packed prefix, so its overflow does not account for host truncation.
      overflow:
        packed.status.overflow[0] === 1
          ? buffers.view(`${ID}-packed-overflow`, 'uint32', 1, packed.status.overflow)
          : pointing.output.status.overflow,
      ...(unresolvedCount > 0 && {
        unresolvedCount: buffers.view(
          `${ID}-unassociated-count`,
          'uint32',
          1,
          Uint32Array.of(unresolvedCount)
        )
      })
    },
    sourceSize: {...sourceSize},
    sourceSha256,
    detectorObjectRows: buffers.view(
      `${ID}-scene-rows`,
      'uint32',
      associatedRows.length,
      associatedRows
    )
  };
}
