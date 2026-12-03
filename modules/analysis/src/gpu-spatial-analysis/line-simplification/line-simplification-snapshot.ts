// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  isRootObjectPrototype,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotTrajectoryTemporalContext} from '../trajectory-analysis/trajectory-common';
import type {GPULineSimplificationProps} from './gpu-line-simplification';
import type {LineSimplificationOperationProps} from './gpu-line-simplification-operation';

export const LINE_SIMPLIFICATION_STATUS_FIELDS = [
  'count',
  'overflow',
  'candidateOverflow',
  'requiredCount',
  'converged',
  'iterationCount'
] as const;

const LINE_SIMPLIFICATION_OUTPUT_FIELDS = [
  'ids',
  'outputMask',
  'lineCounts',
  'lineStarts',
  'status'
] as const;

type LineSimplificationOutputFields = Partial<
  Record<Exclude<(typeof LINE_SIMPLIFICATION_OUTPUT_FIELDS)[number], 'status'>, unknown>
> & {
  status?: Partial<Record<(typeof LINE_SIMPLIFICATION_STATUS_FIELDS)[number], unknown>>;
};

type LineSimplificationStatusSnapshot<Status> = Status extends object
  ? Readonly<
      Pick<Status, Extract<keyof Status, (typeof LINE_SIMPLIFICATION_STATUS_FIELDS)[number]>>
    >
  : Status;

type LineSimplificationOutputSnapshot<Output> = Output extends LineSimplificationOutputFields
  ? Readonly<
      Pick<
        Output,
        Extract<keyof Output, Exclude<(typeof LINE_SIMPLIFICATION_OUTPUT_FIELDS)[number], 'status'>>
      >
    > & {readonly status: LineSimplificationStatusSnapshot<Output['status']>}
  : never;

// Apply the same field lists to each output variant so direct selection retains its
// required count and overflow, while named-operation destinations remain optional.
function snapshotOutput<Output extends LineSimplificationOutputFields>(
  id: string,
  output: Output | undefined,
  computeImportance: boolean
): LineSimplificationOutputSnapshot<Output> | undefined;
function snapshotOutput(
  id: string,
  output: LineSimplificationOutputFields | undefined,
  computeImportance: boolean
) {
  if (!output) return undefined;
  const captured = captureConstructionFields(output, LINE_SIMPLIFICATION_OUTPUT_FIELDS);
  const status = captured.status;
  if (status) {
    const checkName = (name: string | symbol) =>
      validateRequirement(
        id,
        typeof name === 'string' &&
          (LINE_SIMPLIFICATION_STATUS_FIELDS as readonly string[]).includes(name),
        `output.status.${String(name)} is unsupported; use the named selection or convergence diagnostics`
      );
    for (
      let descriptor = status;
      descriptor && !isRootObjectPrototype(descriptor);
      descriptor = Object.getPrototypeOf(descriptor)
    ) {
      for (const name of Reflect.ownKeys(descriptor)) {
        if (descriptor !== status) {
          const property = Object.getOwnPropertyDescriptor(descriptor, name);
          if (name === 'constructor' || (property && typeof property.value === 'function'))
            continue;
        }
        checkName(name);
      }
    }
  }
  // Explicit names include inherited/non-enumerable getters. Capture values once,
  // before any validation or deferred operation factory can reread the caller.
  const capturedStatus =
    status && captureConstructionFields(status, LINE_SIMPLIFICATION_STATUS_FIELDS);
  const hasSelection = captured.ids !== undefined;
  for (const field of ['count', 'overflow', 'requiredCount', 'candidateOverflow'] as const) {
    validateRequirement(
      id,
      hasSelection || capturedStatus?.[field] === undefined,
      `output.status.${field} requires output.ids for selection; omit selection diagnostics in importance-only mode`
    );
  }
  for (const field of ['outputMask', 'lineCounts', 'lineStarts'] as const) {
    validateRequirement(
      id,
      hasSelection || captured[field] === undefined,
      `output.${field} requires output.ids for selection`
    );
  }
  validateRequirement(
    id,
    computeImportance ||
      (capturedStatus?.converged === undefined && capturedStatus?.iterationCount === undefined),
    'output.status.converged and iterationCount require computeImportance'
  );
  return Object.freeze({...captured, status: capturedStatus});
}

export function snapshotLineSimplificationProps(props: GPULineSimplificationProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'positions',
    'lineOffsets',
    'spatialContext',
    'timestamps',
    'temporalContext',
    'method',
    'metric',
    'neighborhoodRadius',
    'importance',
    'computeImportance',
    'parameters',
    'maximumIterations',
    'finishSpanLimit',
    'output'
  ]);
  return Object.freeze({
    ...captured,
    spatialContext:
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext),
    temporalContext: snapshotTrajectoryTemporalContext(captured.temporalContext),
    output: snapshotOutput(
      captured.id ?? 'line-simplification',
      captured.output,
      captured.computeImportance !== false
    )
  });
}

export function snapshotLineSimplificationOperationProps(props: LineSimplificationOperationProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'positions',
    'lineOffsets',
    'spatialContext',
    'timestamps',
    'temporalContext',
    'method',
    'metric',
    'neighborhoodRadius',
    'importance',
    'computeImportance',
    'parameters',
    'maximumIterations',
    'finishSpanLimit',
    'rowCount',
    'lineCount',
    'capacity',
    'output'
  ]);
  const output = snapshotOutput(
    captured.id ?? 'line-simplification',
    captured.output,
    captured.computeImportance !== false
  );
  validateRequirement(
    captured.id ?? 'line-simplification',
    captured.computeImportance !== false || output?.ids !== undefined,
    'computeImportance=false requires output.ids for selection'
  );
  validateRequirement(
    captured.id ?? 'line-simplification',
    output?.ids === undefined ||
      (captured.parameters !== undefined &&
        output.status?.count !== undefined &&
        output.status?.overflow !== undefined),
    'output.ids requires parameters and status.count/overflow'
  );
  return Object.freeze({
    ...captured,
    spatialContext:
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext),
    temporalContext: snapshotTrajectoryTemporalContext(captured.temporalContext),
    output
  });
}
