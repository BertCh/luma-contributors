// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Deliberately staged documentation: remove each entry when its GPU capture lands. */
export const PENDING_LENS_RECORDS: Readonly<Record<string, string>> = {
  'gpu-spatial-analysis.chunked-spatial-weights-algebra':
    'Browser capture pending for the row-local subgraph scenario',
  'gpu-spatial-analysis.trajectory-closest-approach.synthetic-crossing':
    'Browser capture pending for the synthetic crossing',
  'gpu-spatial-analysis.trajectory-recursions':
    'Browser capture pending for the synthetic trajectory recursion',
  'splat-analysis.splat-relight': 'SPL-08 browser capture pending for the synthetic summit mast',
  'splat-analysis.splat-walkable-surface': 'SPL-08 browser capture pending for the headroom strip',
  'splat-analysis.splat-training-step': 'SPL-08 browser capture pending for the two-layer pixel',
  'splat-analysis.splat-training-step.candidate-overflow':
    'SPL-08 browser capture pending for the resumed Adam refusal',
  'splat-analysis.splat-collision-query': 'SPL-08 browser capture pending for the two-sigma poses'
};

export function collectPendingRecordFailures(
  scenarioIds: ReadonlySet<string>,
  pending: Readonly<Record<string, string>>,
  hasRecord: (scenarioId: string) => boolean
): string[] {
  const failures: string[] = [];
  for (const scenarioId of scenarioIds) {
    if (!hasRecord(scenarioId) && !pending[scenarioId]?.trim()) {
      failures.push(`${scenarioId}: missing record without a documented pending entry`);
    }
  }
  for (const [scenarioId, reason] of Object.entries(pending)) {
    if (!scenarioIds.has(scenarioId))
      failures.push(`${scenarioId}: pending entry has no directive`);
    if (!reason.trim()) failures.push(`${scenarioId}: pending entry needs a reason`);
    if (hasRecord(scenarioId)) failures.push(`${scenarioId}: captured; remove pending entry`);
  }
  return failures.sort();
}
