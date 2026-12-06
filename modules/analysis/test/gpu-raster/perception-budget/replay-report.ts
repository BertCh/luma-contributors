// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const REPLAY_STAGE_CONTRIBUTORS = {
  preprocessing: 'GPUVideoFrameTensor',
  depth: 'GPURasterMonocularDepth',
  opticalFlow: 'GPURasterOpticalFlow',
  maskPropagation: 'GPUObjectPropagation',
  depthReprojection: 'GPUDepthReprojection',
  unprojection: 'GPUDepthUnprojection',
  fusion: 'GPUDepthTSDFFusion'
} as const;

export const CONTENTION_REPLAY_PLAN = [
  {depthInterval: 4, separateCopy: false},
  {depthInterval: 4, separateCopy: true},
  {depthInterval: 4, separateCopy: true},
  {depthInterval: 4, separateCopy: false}
] as const;
export const COMPETING_COPY_BYTES = 4 * 1024 * 1024;
export const COMPETING_COPY_SENTINEL = 0x01234567;

export function getResidentMemoryEvidence(
  callerBufferBytes: number,
  callerTextureBytes: number,
  graphTransientBytes: number
) {
  return {
    callerBufferBytes,
    callerTextureBytes,
    graphTransientBytes,
    knownResidentLowerBoundBytes: callerBufferBytes + callerTextureBytes + graphTransientBytes,
    peakResidentBytes: null
  };
}

export function getPerceptionReportPath(
  recordedAt: string,
  adapter: string,
  revision: string | null,
  captureId: string
): string {
  const fields = [recordedAt, adapter, revision ?? 'unknown-revision', captureId];
  const slug = (value: string) =>
    value
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 64) || 'unknown';
  return `.typecheck/perception-budget/perception-budget-${fields.map(slug).join('_')}.json`;
}
