// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterWatershedSeamEvidence,
  type GPURasterWatershedSeamEvidenceProps
} from '../../../src/raster-analysis/raster-watershed/seam-evidence/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeWatershedSeamEvidence,
  getWatershedStripSeamLabels,
  HIGH_WATERSHED_LABEL,
  MISSING_WATERSHED_EVIDENCE,
  UNRESOLVED_WATERSHED_LABEL,
  WATERSHED_STRIP_PAIRS
} from './watershed-seam-evidence-oracle';

const ID = 'watershed-seam-evidence-test';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  const view = <Format extends 'uint32' | 'sint32'>(format: Format, length: number) =>
    createTransientView(graph, `watershed-fixture-${viewCount++}`, format, length);
  const props: GPURasterWatershedSeamEvidenceProps = {
    id: ID,
    labels: view('uint32', 6),
    inputComplete: view('uint32', 1),
    markerLabels: view('uint32', 2),
    globalMarkerIds: view('uint32', 2),
    output: {
      keys: view('uint32', 6),
      validity: view('uint32', 6),
      status: {complete: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

it('maps only resolved labels and distinguishes missing identities from a valid zero key', () => {
  const missing = MISSING_WATERSHED_EVIDENCE;
  const labels = [0, 6, 7, 8, 12, HIGH_WATERSHED_LABEL, UNRESOLVED_WATERSHED_LABEL, missing];
  expect(computeWatershedSeamEvidence(labels, [7, 12], [0, missing], 1)).toEqual({
    keys: [missing, missing, 0, missing, missing, missing, missing, missing],
    validity: [0, 1, 1, 1, 1, 1, 0, 0],
    complete: 1
  });
  expect(computeWatershedSeamEvidence(labels, [HIGH_WATERSHED_LABEL], [0xfffffffe], 0)).toEqual({
    keys: [missing, missing, missing, missing, missing, 0xfffffffe, missing, missing],
    validity: [0, 1, 1, 1, 1, 1, 0, 0],
    complete: 0
  });
  expect(computeWatershedSeamEvidence([7], [], [], 1)).toEqual({
    keys: [missing],
    validity: [1],
    complete: 1
  });
  for (const markerLabels of [
    [7, 7],
    [12, 7],
    [0, 7],
    [7, UNRESOLVED_WATERSHED_LABEL]
  ]) {
    expect(computeWatershedSeamEvidence([7], markerLabels, [0, 33], 1)).toEqual({
      keys: [missing],
      validity: [1],
      complete: 0
    });
  }
});

it('derives the two seam decisions from global marker identity', () => {
  const equivalences = WATERSHED_STRIP_PAIRS.map(pair => {
    const [leftLabel, rightLabel] = pair.localLabels;
    const [leftId, rightId] = pair.globalMarkerIds;
    const [leftKey] = computeWatershedSeamEvidence([leftLabel], [leftLabel], [leftId], 1).keys;
    const [rightKey] = computeWatershedSeamEvidence([rightLabel], [rightLabel], [rightId], 1).keys;
    return leftKey !== MISSING_WATERSHED_EVIDENCE && leftKey === rightKey;
  });
  expect(equivalences).toEqual([false, true]);
  expect(getWatershedStripSeamLabels([false, true])[1]).toEqual([
    2,
    2,
    MISSING_WATERSHED_EVIDENCE,
    MISSING_WATERSHED_EVIDENCE,
    8,
    8
  ]);
});

it('refuses malformed packed ports, lengths, unsupported status and aliases', () => {
  const {device, props, view} = createFixture();
  const reject = (changes: Partial<GPURasterWatershedSeamEvidenceProps>, message: string) =>
    expect(() => new GPURasterWatershedSeamEvidence({...props, ...changes})).toThrow(
      `${ID} ${message}`
    );
  try {
    reject({output: undefined}, 'output must contain keys, validity and status');
    reject(
      {output: {...props.output, status: undefined!}},
      'output.status must contain a one-row uint32 complete view'
    );
    const unsupportedStatus = {...props.output.status, iterationCount: view('uint32', 1)};
    reject(
      {output: {...props.output, status: unsupportedStatus}},
      'output.status.iterationCount has no writer; supported fields: complete'
    );
    const wrongFormat = view('sint32', 6) as unknown as GraphDataView<'uint32'>;
    reject({labels: wrongFormat}, 'labels must be packed, uint32-aligned uint32 GPU data');
    reject({labels: view('uint32', 0)}, 'labels.length must be an integer in [1, 4294967295]');
    reject({globalMarkerIds: view('uint32', 1)}, 'globalMarkerIds must have 2 rows');
    reject({inputComplete: view('uint32', 2)}, 'inputComplete must have 1 rows');
    reject({output: {...props.output, keys: view('uint32', 5)}}, 'output.keys must have 6 rows');
    reject(
      {output: {...props.output, validity: view('uint32', 7)}},
      'output.validity must have 6 rows'
    );
    reject(
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    );
    reject(
      {output: {...props.output, keys: props.labels}},
      'outputs must not share buffers with inputs: output.keys conflicts with labels'
    );
    reject(
      {output: {...props.output, validity: props.output.keys}},
      'output.keys chunk 0 and output.validity chunk 0 logical byte ranges must not overlap'
    );
  } finally {
    device.destroy();
  }
});

it('accepts adjacent key and status words written by separate dispatches', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const packed = view('uint32', 2);
    const keys = graph.createDataView(packed.buffer, {format: 'uint32', length: 1});
    const complete = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: Uint32Array.BYTES_PER_ELEMENT
    });
    const singleCell = {
      ...props,
      labels: view('uint32', 1),
      output: {keys, validity: view('uint32', 1), status: {complete}}
    };
    expect(() => graph.add(new GPURasterWatershedSeamEvidence(singleCell))).not.toThrow();
    expect(
      () =>
        new GPURasterWatershedSeamEvidence({
          ...singleCell,
          output: {...singleCell.output, status: {complete: keys}}
        })
    ).toThrow(
      `${ID} output.keys chunk 0 and output.status.complete chunk 0 logical byte ranges must not overlap`
    );
    expect(
      () =>
        new GPURasterWatershedSeamEvidence({
          ...singleCell,
          output: {keys, validity: complete, status: {complete: view('uint32', 1)}}
        })
    ).toThrow(
      `${ID} output.keys chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap`
    );
  } finally {
    device.destroy();
  }
});

it('retries occupied scratch without reserving separate search buffers', () => {
  const {device, graph, props} = createFixture();
  const ownerId = 'tile-a';
  const scratchPrefix = `${ownerId}-internal`;
  const resourceId = `${scratchPrefix}-search-errors`;
  try {
    createTransientView(graph, resourceId, 'uint32', 1);
    graph.add(new GPURasterWatershedSeamEvidence({...props, id: ownerId}));
    expect(() => createTransientView(graph, `${resourceId}-1`, 'uint32', 1)).toThrow(
      'already in use'
    );
    expect(() =>
      createTransientView(graph, `${scratchPrefix}-search-rows`, 'uint32', 6)
    ).not.toThrow();
    expect(() =>
      createTransientView(graph, `${scratchPrefix}-search-segment`, 'uint32', 4)
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('snapshots ports and declares bounded lookup, equality checking and status publication', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const originalKeys = props.output.keys;
    const evidence = new GPURasterWatershedSeamEvidence(props);
    props.markerLabels = view('uint32', 3);
    props.output.keys = view('uint32', 1);
    props.output.status.complete = view('uint32', 2);
    const nodes = evidence.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      `${ID}-clear-search-errors`,
      `${ID}-validate-marker-table`,
      `${ID}-publish-keys`,
      `${ID}-publish-status`
    ]);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-clear-search-errors`)).toContain('errors[errorsOffset] = 0u');
    expect(sources.get(`${ID}-validate-marker-table`)).toContain('atomicOr(&errors[errorsOffset]');
    expect(sources.get(`${ID}-publish-keys`)).toContain('lowerBoundMarkerLabels(0u, 2u, label)');
    expect(sources.get(`${ID}-publish-keys`)).toContain('markerRow < 2u &&');
    expect(sources.get(`${ID}-publish-status`)).toContain(
      'inputComplete[inputCompleteOffset] == 1u'
    );
    expect(
      nodes[2].resources?.some(resource => 'buffer' in resource && resource.buffer === originalKeys)
    ).toBe(true);
  } finally {
    device.destroy();
  }
});
