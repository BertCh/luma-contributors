// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../../threshold';
import type {MapFeature} from '../../../map/features';
import {reportProgress} from '../motion-progress';
import {buildStreets, packStreets, snapStops} from '../network-topology';
import type {ToolImplementation} from '../types';
import {createWorkflowBudget} from '../workflow-model';

const networkReachability: ToolImplementation = {
  difference:
    'The CPU reference searches to completion with float32 rounding after each edge. WebGPU has a round limit and may flush subnormal costs to zero.',
  async run(input) {
    const {layer, layers, rows, signal, values, outputLimits} = input;
    signal.throwIfAborted();
    const graph = buildStreets(input);
    const facilities = layers.find(candidate => candidate.id === values['facilities']);
    if (!facilities || facilities.kind !== 'point')
      throw new Error('Choose a point layer for facilities.');
    const originRow = values['origin'] ?? 1;
    const [[origin]] = await snapStops(graph, [{layer: facilities, row: Number(originRow)}], input);
    if (outputLimits) {
      // Each snapped network node has four output fields.
      const outputRows = graph.positions.length;
      createWorkflowBudget(outputLimits).check(outputRows, outputRows * (1 + 2 * 4));
    }
    const budget = Number(values['budget'] ?? 5);
    const {computeNetworkReachabilityOnCPU} = await import(
      '@luma-contributors/analysis/gpu-network'
    );
    await reportProgress(input, 0.6, 'Computing travel times');
    const {costs} = computeNetworkReachabilityOnCPU({
      topology: packStreets(graph),
      startNodes: Uint32Array.of(origin.node),
      costPrecision: 'float32-per-edge'
    });
    const features: MapFeature[] = [];
    for (const [node, coordinates] of graph.positions.entries()) {
      if (node % 8192 === 0)
        await reportProgress(input, 0.8 + (0.2 * node) / costs.length, 'Mapping travel times');
      const travelMinutes = Number.isFinite(costs[node]) ? costs[node] : null;
      features.push({
        type: 'Feature',
        geometry: {type: 'Point', coordinates},
        properties: {
          node,
          travelMinutes,
          withinBudget: travelMinutes !== null && compareWithThreshold(travelMinutes, '<=', budget),
          origin: node === origin.node
        }
      });
    }
    const cost =
      values['cost'] === 'field'
        ? 'minutes from ' + values['minutes']
        : (values['speed'] ?? 30) + ' km/h';
    await reportProgress(input, 1, 'Mapped travel times');
    return {
      name: 'Reachability · ' + layer.name,
      source:
        layer.name +
        ' · ' +
        rows.length +
        ' streets · ' +
        cost +
        ' · CPU · ' +
        facilities.name +
        ' row ' +
        originRow +
        ' · ' +
        budget +
        ' min',
      features,
      summary: [{label: 'float32Fields', value: JSON.stringify(['travelMinutes'])}],
      style: {field: 'travelMinutes', palette: 'Viridis', size: 6, classes: 5, opacity: 0.93}
    };
  }
};

export default networkReachability;
