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
  GPURedcapSSDForestCut,
  GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_PAIRS
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-forest-cut/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {makeForestFixture} from './redcap-ssd-forest-cut-oracle';
import {enumerateForestPairCuts, FOREST_PAIR_CASES} from './redcap-ssd-pair-cut-oracle';

it.each(FOREST_PAIR_CASES)('enumerates exact pairs for $name', fixture => {
  const {values, edges, firstRoot, minimumRegionSize, expected} = fixture;
  const {orderedEdges} = makeForestFixture(values.length, edges, firstRoot);
  const result = enumerateForestPairCuts(values, edges, orderedEdges, minimumRegionSize);
  if (!expected) {
    expect(result).toBeUndefined();
    return;
  }
  expect(result?.cuts).toEqual(expected.cuts);
  expect(result?.labels).toEqual(expected.labels);
  expect(result?.objective).toBeCloseTo(expected.objective, 10);
});

it('validates and snapshots the pair budget and candidate-overflow view', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `forest-pair-port-${serial++}`, format, length);
  const rowCount = 258;
  const parameters = view('uint32', 2);
  const regionCount = view('uint32', 1);
  const props = {
    forest: {
      rowOrder: view('uint32', rowCount),
      parentPositions: view('uint32', rowCount),
      subtreeEnds: view('uint32', rowCount)
    },
    values: view('float32', rowCount),
    parameters,
    maximumPairCount: 400,
    output: {
      labels: view('uint32', rowCount),
      regionCount,
      status: {candidateOverflow: view('uint32', 1)}
    }
  };
  try {
    for (const maximumPairCount of [
      -1,
      0.5,
      Infinity,
      GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_PAIRS + 1
    ]) {
      expect(() => new GPURedcapSSDForestCut({...props, maximumPairCount})).toThrow(
        /^GPURedcapSSDForestCut maximumPairCount must be an integer in \[0, 1048576\]/
      );
    }
    expect(
      () =>
        new GPURedcapSSDForestCut({
          ...props,
          output: {...props.output, status: {candidateOverflow: parameters}}
        })
    ).toThrow(/^GPURedcapSSDForestCut output.status.candidateOverflow must have 1 rows/);
    expect(
      () =>
        new GPURedcapSSDForestCut({
          ...props,
          output: {
            ...props.output,
            status: {
              candidateOverflow: view('float32', 1) as unknown as GraphDataView<'uint32'>
            }
          }
        })
    ).toThrow(/^GPURedcapSSDForestCut output.status.candidateOverflow must be packed/);
    expect(
      () =>
        new GPURedcapSSDForestCut({
          ...props,
          output: {...props.output, status: {candidateOverflow: regionCount}}
        })
    ).toThrow(
      /output.status.candidateOverflow.*output.regionCount|output.regionCount.*output.status.candidateOverflow/
    );

    const contributor = new GPURedcapSSDForestCut(props);
    const originalOverflow = props.output.status.candidateOverflow;
    props.maximumPairCount = 0;
    props.output.status.candidateOverflow = view('uint32', 1);
    expect(contributor.props.output.status?.candidateOverflow).toBe(originalOverflow);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const source = (name: string) =>
      getGPUCommandNodeKernelSources(nodes.filter(node => node.id.endsWith(name)))[0].source;
    expect(source('plan-pairs')).toContain('const PAIR_CAPACITY: u32 = 400u;');
    expect(source('plan-pairs')).toContain('edgeCount > (2u * PAIR_CAPACITY) / (edgeCount - 1u)');
    expect(source('plan-pairs')).toContain('state[stateOffset + FLOOR_REGION_UPPER_BOUND]');
    expect(source('validate-forest')).toContain('componentSize / floorSize');
    expect(source('flag-pair-edges')).toContain('positions[positionsOffset + index] = index;');
    expect(nodes.some(node => node.id.endsWith('internal-pair-edge-compaction-scatter'))).toBe(
      true
    );
    expect(source('score-pairs')).toContain('if (index >= plan[planOffset])');
    expect(source('score-pairs')).toContain('if (second < firstPast)');
    expect(source('score-pairs')).toContain('secondComponentCount - secondCount < floorSize');
    expect(source('score-pairs')).toContain('remainderCount < floorSize');
    expect(source('score-pairs')).toContain('getAdditionRoundingError(gain.x, contribution, sum)');
    expect(source('retain-best-pair-gains')).toContain('candidatesOffset + PAIR_CAPACITY + index');
    expect(source('tie-break-pairs')).toContain(
      'ordinals.x * plan[planOffset + PAIR_EDGE_COUNT] + ordinals.y'
    );
    expect(source('publish-labels')).toContain('return second;');
    const zeroBudget = new GPURedcapSSDForestCut({...props, id: 'forest-no-pair-capacity'});
    const zeroBudgetNodes = zeroBudget.getCommandNodes(graph);
    expect(zeroBudgetNodes.some(node => node.id.endsWith('plan-pairs'))).toBe(true);
    expect(zeroBudgetNodes.some(node => node.id.endsWith('score-pairs'))).toBe(false);
    expect(zeroBudgetNodes.length).toBeLessThanOrEqual(zeroBudget.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});
