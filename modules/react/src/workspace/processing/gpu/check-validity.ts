// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  GPU_GEOMETRY_VALIDITY_BIT,
  GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {ToolImplementation, ToolInput} from '../types';
import {preserveVectorSummary, requireOutputFields} from '../vector-common';
import {
  packTopologyGeometry,
  planValidity,
  POLYGON_VALIDITY_LIMITS,
  readGeometryIssues,
  requireTopologyDevice,
  splitGeometryRows,
  supportsTopology,
  type TopologyAdmissionInput,
  topologyResult
} from './gv-3-geometry';

const CONTRIBUTORS = ['GPUGeometryValidity'] as const;
const VALIDITY_FIELDS = ['invalid', 'validityIssue'];
const ISSUE_MESSAGES = [
  [GPU_GEOMETRY_VALIDITY_BIT.nonFinite, 'Invalid coordinate'],
  [GPU_GEOMETRY_VALIDITY_BIT.unclosedRing, 'Ring is not closed'],
  [GPU_GEOMETRY_VALIDITY_BIT.shortRing, 'Too few points in geometry component'],
  [GPU_GEOMETRY_VALIDITY_BIT.tooFewPoints, 'Too few points in geometry component'],
  [GPU_GEOMETRY_VALIDITY_BIT.selfIntersection, 'Ring self-intersection'],
  [GPU_GEOMETRY_VALIDITY_BIT.crossingRings, 'Polygon rings cross or share a segment'],
  [GPU_GEOMETRY_VALIDITY_BIT.holeOutsideShell, 'Hole lies outside shell']
] as const;

export function describeValidityIssue(code: number) {
  if (code & GPU_GEOMETRY_VALIDITY_BIT.uncertain)
    throw new Error('GPUGeometryValidity could not certify an orientation. Choose CPU.');
  if (!(code & GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK)) return null;
  return ISSUE_MESSAGES.find(([bit]) => code & bit)?.[1] ?? 'Invalid geometry';
}

function planValidityBatches(input: ToolInput, device?: Device) {
  return splitGeometryRows(input).batches.map(batch => ({
    batch,
    capacity: planValidity(device, batch)
  }));
}

export default {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU reports issue names without locations and uses rounded coordinates. ' +
    POLYGON_VALIDITY_LIMITS,
  supports(input: TopologyAdmissionInput) {
    return supportsTopology(input, () => planValidityBatches(input, input.device));
  },
  async run(input) {
    const device = requireTopologyDevice(input);
    requireOutputFields(input.layer, VALIDITY_FIELDS);
    const {layer, rows, progress, signal} = input;
    progress?.(0, 'Packing geometry for WebGPU validity checks');
    const planned = planValidityBatches(input, device);
    const issues: (string | null)[] = Array(rows.length).fill(null);
    for (const [index, {batch, capacity}] of planned.entries()) {
      signal.throwIfAborted();
      progress?.(index / planned.length, `Checking ${batch.kind} validity on WebGPU`);
      const geometry = packTopologyGeometry(batch, undefined);
      const codes = await readGeometryIssues(device, signal, geometry, capacity);
      batch.outputRows.forEach((outputRow, row) => {
        issues[outputRow] = describeValidityIssue(codes[row]);
      });
    }
    const features = rows.map((row, index) => {
      const feature = layer.features[row];
      const issue = issues[index];
      return {
        ...feature,
        properties: {...feature.properties, invalid: Number(issue !== null), validityIssue: issue}
      };
    });
    progress?.(1, 'Checked geometry validity');
    return preserveVectorSummary(
      layer,
      topologyResult(input, 'Check validity', CONTRIBUTORS, features, 'invalid'),
      VALIDITY_FIELDS
    );
  }
} satisfies ToolImplementation;
