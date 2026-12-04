// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUNetworkAudit,
  GPU_NETWORK_AUDIT_ISSUE,
  GPU_NETWORK_AUDIT_NONE
} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './network-audit.parameters';

const ISSUE = GPU_NETWORK_AUDIT_ISSUE;
const EDGE_ISSUES =
  ISSUE.zeroLengthEdge |
  ISSUE.duplicateEdge |
  ISSUE.parallelEdge |
  ISSUE.invalidEdge |
  ISSUE.unresolvedEdgeMatch;
const ISSUE_NAMES = Object.entries(ISSUE).map(([name, bit]) => ({
  name: name.replace(/[A-Z]/g, letter => ` ${letter.toLowerCase()}`),
  bit
}));

export default defineOperationRun({
  parameters,
  caption: 'Inspect source node and edge issues on a synthetic street network.',
  createInputs: ({world}) => ({
    positions: Float32Array.of(
      0.12,
      0.52,
      0.34,
      0.71,
      0.47,
      0.69,
      0.61,
      0.55,
      0.81,
      0.62,
      0.91,
      0.81,
      0.75,
      0.29,
      0.18,
      0.27,
      0.36,
      0.2,
      0.53,
      0.13,
      0.55,
      0.86,
      0.14,
      0.82
    ).map((coordinate, index) => (index % 2 === 0 ? coordinate * world.width : coordinate)),
    // Physical rows, direction masks, and equivalence keys from the headless audit fixture.
    edges: Uint32Array.of(
      0,
      1,
      1,
      0,
      1,
      0,
      1,
      2,
      2,
      3,
      3,
      4,
      5,
      4,
      3,
      6,
      7,
      8,
      10,
      10,
      4,
      4,
      0,
      11
    ),
    lengths: Float32Array.of(4, 4, 6, 1, 2, 1, 1, 1, 1, 2, 0, 1),
    directions: Uint32Array.of(3, 3, 3, 3, 3, 1, 1, 1, 1, 3, 3, 0),
    groups: Uint32Array.of(41, 41, 42, 80, 81, ...new Uint32Array(7).fill(GPU_NETWORK_AUDIT_NONE)),
    preserved: Uint32Array.of(0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0),
    selected: -1
  }),
  build(builder, inputs, values) {
    const {allocate, upload} = builder;
    const capacity = values.outputCapacity;
    const ids = allocate('issue-ids', 'uint32', capacity);
    const flags = allocate('issue-flags', 'uint32', capacity);
    const count = allocate('issue-count', 'uint32', 1);
    const requiredCount = allocate('required-count', 'uint32', 1);
    const complete = allocate('complete', 'uint32', 1);
    const scalar = (id: string) => allocate(id, 'uint32', 1).view;
    const fromNodes = inputs.edges.filter((_, index) => index % 2 === 0);
    const toNodes = inputs.edges.filter((_, index) => index % 2 === 1);
    builder.graph.add(
      new GPUNetworkAudit({
        network: {
          nodeCount: inputs.preserved.length,
          edges: {
            fromNodes: upload('from-nodes', 'uint32', fromNodes).view,
            toNodes: upload('to-nodes', 'uint32', toNodes).view,
            lengths: upload('edge-lengths', 'float32', inputs.lengths).view
          }
        },
        edgeDirections: upload('edge-directions', 'uint32', inputs.directions).view,
        edgeGroups: upload('edge-groups', 'uint32', inputs.groups).view,
        preservedNodes: upload('preserved-nodes', 'uint32', inputs.preserved).view,
        maximumIterations: values.maximumIterations,
        output: {
          ids: ids.view,
          issueFlags: flags.view,
          relatedRows: allocate('related-rows', 'uint32', capacity).view,
          degrees: allocate('degrees', 'uint32x3', capacity).view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: scalar('overflow'),
            complete: complete.view,
            converged: scalar('converged'),
            iterationCount: scalar('iteration-count'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            invalidCount: scalar('invalid-count'),
            inputIncomplete: scalar('input-incomplete')
          }
        }
      })
    );
    return {
      outputs: {
        nodes: upload('nodes', 'float32x2', inputs.positions),
        edges: upload('physical-edges', 'uint32x2', inputs.edges),
        ids,
        flags,
        count,
        requiredCount,
        complete
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const readWords = async (buffer: typeof outputs.ids) => {
      const bytes = await read(buffer);
      return new Uint32Array(bytes.buffer, bytes.byteOffset, buffer.length);
    };
    const [ids, flags, [count], [requiredCount], [complete]] = await Promise.all([
      readWords(outputs.ids),
      readWords(outputs.flags),
      readWords(outputs.count),
      readWords(outputs.requiredCount),
      readWords(outputs.complete)
    ]);
    const positions = new Float32Array(count * 2);
    const categories = new Uint32Array(count);
    const labels: string[] = [];
    for (let row = 0; row < count; row++) {
      const id = ids[row];
      const mask = flags[row];
      const isEdge = Boolean(mask & EDGE_ISSUES);
      const from = isEdge ? inputs.edges[id * 2] : id;
      const to = isEdge ? inputs.edges[id * 2 + 1] : id;
      // Give the coincident physical rows separate label positions along the same road.
      const fraction = isEdge && id < 3 ? [0.25, 0.5, 0.25][id] : 0.5;
      for (let axis = 0; axis < 2; axis++) {
        positions[row * 2 + axis] =
          inputs.positions[from * 2 + axis] * (1 - fraction) +
          inputs.positions[to * 2 + axis] * fraction;
      }
      if (isEdge && from === to) positions[row * 2 + 1] += 0.055;
      const priority = (mask & (ISSUE.island | ISSUE.duplicateEdge | ISSUE.zeroLengthEdge)) !== 0;
      categories[row] = priority ? 0 : isEdge ? 1 : 2;
      const issues = ISSUE_NAMES.filter(issue => (mask & issue.bit) !== 0).map(issue => issue.name);
      labels.push(`${isEdge ? 'Edge' : 'Node'} ${id} · ${issues.join(', ')}`);
    }
    return {
      positions,
      labels,
      index: count > 0 ? createPointIndex(positions) : null,
      marks: count > 0 ? upload('issue-positions', 'float32x2', positions) : undefined,
      categories: count > 0 ? upload('issue-categories', 'uint32', categories) : undefined,
      summary: complete ? `${count} rows` : `${count}/${requiredCount} rows · partial`
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe an issue',
    rest: [0.47, 0.31],
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra}) {
      if (!extra?.index) return {readout: extra?.summary ?? 'Reading audit'};
      inputs.selected = chooseSticky(extra.index, pointer.x, pointer.y, inputs.selected);
      const row = inputs.selected;
      if (row < 0) return {readout: extra.summary};
      return {
        readout: `${extra.labels[row]} · ${extra.summary}`,
        glyphs: [
          {
            shape: 'ring',
            at: [extra.positions[row * 2], extra.positions[row * 2 + 1]],
            radius: 0.026
          }
        ]
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'segments', context: true, nodes: outputs.nodes, edges: outputs.edges},
    {layer: 'dots', context: true, positions: outputs.nodes, radius: 2},
    ...(extra?.marks
      ? [{layer: 'dots' as const, positions: extra.marks, values: extra.categories, radius: 5}]
      : [])
  ]
});
