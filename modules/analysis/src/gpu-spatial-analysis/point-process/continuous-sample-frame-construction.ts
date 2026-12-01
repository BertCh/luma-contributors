// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

type ContinuousSampleFrame = {positions?: unknown; legacySites?: unknown} & (
  | {type: 'line'}
  | {type: 'area'; bounds: readonly [number, number, number, number]}
);

type FrameBounds = Extract<ContinuousSampleFrame, {type: 'area'}>['bounds'];

type CapturedFrame<Frame> = Frame extends ContinuousSampleFrame
  ? Readonly<
      Pick<Frame, Extract<keyof Frame, 'positions' | 'legacySites'>> &
        (Frame extends {type: 'area'} ? {type: 'area'; bounds: FrameBounds} : {type: 'line'})
    >
  : never;

/** @internal Capture a variant once, copying bounds while retaining resource identities. */
export function snapshotContinuousSampleFrame<Frame extends ContinuousSampleFrame>(
  id: string,
  callerFrame: Frame
): CapturedFrame<Frame> {
  const frame: ContinuousSampleFrame = callerFrame;
  const frameType = frame.type;
  validateRequirement(
    id,
    frameType !== 'line' || !('bounds' in frame),
    'frame.bounds is only supported for area frames; omit bounds for a line frame'
  );
  const keys = [
    'positions',
    'legacySites'
  ] as const satisfies readonly (keyof ContinuousSampleFrame)[];
  const fields = captureConstructionFields<Frame, typeof keys>(callerFrame, keys);
  const captured =
    frameType === 'area'
      ? {
          ...fields,
          type: frameType,
          bounds: Object.freeze([...frame.bounds] as const)
        }
      : {...fields, type: frameType};
  return Object.freeze(captured) as CapturedFrame<Frame>;
}
