// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPU_BACKGROUND_LABEL} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {requireTestDevice} from '../../../modules/analysis/src/testing/index';
import {createTrackMaskReplay} from './src/track-mask-replay';

it('composes tracker pixels, stable labels, mask IoU and stamped HOTA and clears clipped evidence on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const replay = createTrackMaskReplay(device);
  try {
    const baseline = await replay.run({diagnostics: true});
    expect(baseline.masksCertified).toBe(1);
    expect(baseline.tracksCertified).toBe(1);
    expect(Array.from(baseline.trackIds)).toEqual([7, 7, 42, 42]);
    // Stable ID 7 owns slot 0 regardless of the incoming direct tracker's object-ID encoding.
    // The sole positive subnormal in the third cell is below the declared normal-logit limit.
    expect(Array.from(baseline.evidence!.labels)).toEqual([0, 0, GPU_BACKGROUND_LABEL, 1, 0, 1]);
    // Axial depth equals focal length. The first object's medians are median(0,1,2.25)
    // and 1 (its second query is hidden). The second's medians are -0.25 and median(0,2,2).
    expect(Array.from(baseline.evidence!.pointCount)).toEqual([3, 1, 1, 3]);
    expect(Array.from(baseline.positions)).toEqual([1, 0, 2, 1, 0, 2, -0.25, 0, 2, 2, 0, 2]);
    expect(Array.from(baseline.evidence!.velocity.slice(9))).toEqual([1.125, 0, 0]);
    // Respectively two shared cells among three, and one shared cell among three.
    expect(baseline.maskIoU[0]).toBeCloseTo(2 / 3, 6);
    expect(baseline.maskIoU[1]).toBeCloseTo(1 / 3, 6);
    expect(baseline.hota?.hota).toBe(1);

    const clipOnly = {maskInventoryComplete: false, diagnostics: true};
    const incompleteInventory = await replay.run(clipOnly);
    expect(incompleteInventory.evidence!.labels).toEqual(baseline.evidence!.labels);
    expect(incompleteInventory.positions).toEqual(baseline.positions);
    expect(incompleteInventory.maskIoU).toEqual(baseline.maskIoU);
    expect(incompleteInventory.masksCertified).toBe(0);
    expect(incompleteInventory.tracksCertified).toBe(0);
    expect(incompleteInventory.hota).toBeUndefined();
    const completeInventory = await replay.run({diagnostics: true});
    expect(completeInventory).toEqual(baseline);

    const missingMask = await replay.run({maskComplete: false, diagnostics: true});
    expect(Array.from(missingMask.evidence!.labels)).toEqual([
      0,
      0,
      GPU_BACKGROUND_LABEL,
      GPU_BACKGROUND_LABEL,
      0,
      0
    ]);
    expect(missingMask.masksCertified).toBe(0);
    expect(missingMask.tracksCertified).toBe(0);
    expect(missingMask.hota).toBeUndefined();

    const [missingTracker, missingGeometry] = await Promise.all([
      replay.run({pointTracksComplete: false, diagnostics: true}),
      replay.run({geometryComplete: false, diagnostics: true})
    ]);
    for (const provisional of [missingTracker, missingGeometry]) {
      expect(provisional.evidence!.labels).toEqual(baseline.evidence!.labels);
      expect(provisional.evidence!.pointCount).toEqual(baseline.evidence!.pointCount);
      expect(provisional.positions).toEqual(baseline.positions);
      expect(provisional.maskIoU).toEqual(baseline.maskIoU);
      expect(provisional.masksCertified).toBe(1);
      expect(provisional.tracksCertified).toBe(0);
      expect(provisional.hota).toBeUndefined();
    }
    const invalidQuery = await replay.run({
      pointTracksComplete: false,
      invalidateFirstQuery: true,
      diagnostics: true
    });
    expect(Array.from(invalidQuery.evidence!.pointCount)).toEqual([2, 1, 1, 3]);
    expect(Array.from(invalidQuery.positions.slice(0, 3))).toEqual([0.5, 0, 2]);

    const displaced = await replay.run({displacePrediction: true});
    expect(displaced.tracksCertified).toBe(1);
    expect(displaced.positions[6]).toBe(0.5);
    expect(displaced.hota).toBeDefined();
    for (const score of displaced.hota!.perThreshold) {
      expect(score).toMatchObject({
        truePositiveCount: 3,
        falsePositiveCount: 1,
        falseNegativeCount: 1
      });
      expect(score.detectionAccuracy).toBeCloseTo(3 / 5, 12);
      // The two consistent matches contribute 1 each. The remaining association is 1 / (2 + 2 - 1).
      expect(score.associationAccuracy).toBeCloseTo(7 / 9, 12);
    }
    expect(displaced.hota!.hota).toBeCloseTo(Math.sqrt(7 / 15), 12);

    const [completeEvidence, incompleteEvidence] = await Promise.all([
      replay.run({diagnostics: true}),
      replay.run({maskComplete: false, diagnostics: true})
    ]);
    expect(completeEvidence.masksCertified).toBe(1);
    expect(completeEvidence.evidence!.labels).toEqual(baseline.evidence!.labels);
    expect(incompleteEvidence.masksCertified).toBe(0);
    expect(incompleteEvidence.evidence!.labels).toEqual(missingMask.evidence!.labels);
    expect(incompleteEvidence.evidence!.pointCount).toEqual(missingMask.evidence!.pointCount);

    // Object 7 disappears from the second reference frame. Its remaining prediction
    // penalizes a known absence, while an unknown frame contributes no comparison cells.
    const exhaustive = await replay.run({annotation: 'exhaustive'});
    const partial = await replay.run({annotation: 'partial'});
    expect(exhaustive.maskIoU[0]).toBeCloseTo(1 / 3, 6);
    expect(partial.maskIoU[0]).toBeCloseTo(1 / 2, 6);
    expect((await replay.run({annotation: 'unknown-track'})).maskIoU[0]).toBeNaN();

    const recovered = await replay.run();
    expect(recovered.masksCertified).toBe(1);
    expect(recovered.tracksCertified).toBe(1);
    expect(recovered.hota?.hota).toBe(1);
  } finally {
    replay.destroy();
  }
});
