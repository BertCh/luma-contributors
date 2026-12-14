// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'invalidCount',
  'invalidCellCount',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'invalidEdgeCount'
] as const;

// A scalar status view is kept by identity; a status map keeps only the declared status fields.
type CapturedStatus<Status> =
  Status extends GraphDataView<infer Format>
    ? GraphDataView<Format>
    : Status extends object
      ? Readonly<Pick<Status, Extract<keyof Status, (typeof STATUS_FIELDS)[number]>>>
      : Status;

type CapturedOverlays<Overlays> = Overlays extends readonly (infer Overlay)[]
  ? Overlay[]
  : Overlays;

type CapturedDestinations<Outputs> = {
  readonly [Field in keyof Outputs]: Field extends 'status'
    ? CapturedStatus<Outputs[Field]>
    : Field extends 'overlays'
      ? CapturedOverlays<Outputs[Field]>
      : Outputs[Field];
};

/** Capture every declared destination, including inactive ports, before any side effects. @internal */
export function captureUrbanLandscapeDestinations<
  Outputs extends object,
  const Keys extends readonly (keyof Outputs)[]
>(
  id: string,
  props: {output?: Outputs},
  fields: Keys & (number extends Keys['length'] ? never : unknown)
): CapturedDestinations<Pick<Outputs, Keys[number]>> | undefined {
  const output = props.output;
  if (!output) return undefined;
  const captured = {...captureConstructionFields<Outputs, Keys>(output, fields)};
  const records = captured as Record<string, unknown>;
  const status = records['status'];
  if (status && typeof status === 'object' && !(status instanceof GraphDataView)) {
    records['status'] = captureConstructionFields(status as Record<string, unknown>, STATUS_FIELDS);
  }
  // Keep caller-owned overlay records while capturing the array of destinations.
  if (Array.isArray(records['overlays'])) {
    records['overlays'] = Array.from(records['overlays']);
  }
  return captured as CapturedDestinations<Pick<Outputs, Keys[number]>>;
}
