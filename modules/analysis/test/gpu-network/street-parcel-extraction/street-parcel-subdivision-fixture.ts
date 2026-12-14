// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUStreetParcelSubdivisionOutput} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/street-parcel-subdivision/index';
import {getParcelOutputs, type FixtureFormat} from './street-parcel-fixture';

export const COMPLETE_SUBDIVISION = {
  count: 0,
  requiredCount: 0,
  overflow: 0,
  inputIncomplete: 0,
  candidateOverflow: 0,
  invalidCount: 0,
  unresolvedCount: 0,
  complete: 1
} satisfies Record<keyof GPUStreetParcelSubdivisionOutput['status'], number>;

export function getSubdivisionOutputs(
  view: <Format extends FixtureFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  {
    parents = 6,
    children = 6,
    vertices = 32
  }: {
    parents?: number;
    children?: number;
    vertices?: number;
  } = {}
): GPUStreetParcelSubdivisionOutput {
  return {
    ...getParcelOutputs((name, format, length) => view(`children-${name}`, format, length), {
      parcels: children,
      rings: children,
      vertices
    }),
    subdivisionCodes: view('parent-codes', 'uint32', parents)
  };
}
