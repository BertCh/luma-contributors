// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCoverageSimplification,
  GPU_COVERAGE_SIMPLIFICATION_TOPOLOGY_STATISTICS_LENGTH,
  GPUGeometryValidity,
  GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK,
  getGPUSegmentIntersectionMaximumVertexCount,
  type GPUGeometryValidityProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core/api';
import type {MapFeature} from '../../../map/features';
import type {ToolRun} from '../types';
import {hasNoncollinearVertices, runVectorGraph, type VectorGraphResources} from './gv-2-graph';
import {checkGeometryCapacity, samePlanarPosition} from './gv-2-limits';
import {getOpenRingVertices, getPolygonSimplificationSizing} from './gv-2-simplify-plan';
import {checkStatusWord, packPolygonRings, readUint32Buffer} from './pack';

const CONTRIBUTOR = 'GPUCoverageSimplification';

export function planPolygonSimplification(device: Device, geometry: GeoJSON.Polygon) {
  if (!geometry.coordinates.length || geometry.coordinates.length > 2)
    throw new Error('WebGPU simplification requires one shell with at most one hole. Choose CPU.');
  let vertexCount = 0;
  const coordinates = geometry.coordinates.map(ring => {
    if (ring.length < 4 || !samePlanarPosition(ring[0], ring[ring.length - 1]))
      throw new Error(
        'WebGPU simplification requires closed polygon rings with at least three vertices.'
      );
    const opened = Array.from(getOpenRingVertices(ring));
    if (!hasNoncollinearVertices(opened))
      throw new Error('Invalid geometry. A polygon ring needs three noncollinear vertices.');
    vertexCount += opened.length;
    return opened;
  });
  const limit = getGPUSegmentIntersectionMaximumVertexCount(device);
  if (vertexCount > limit)
    throw new RangeError(
      `${CONTRIBUTOR} exceeds its ${limit.toLocaleString()} vertex limit. Choose CPU.`
    );
  const {pairCapacity, largestBuffer, workingBytes} = getPolygonSimplificationSizing(vertexCount);
  checkGeometryCapacity(CONTRIBUTOR, device.limits, largestBuffer, workingBytes);
  // The compacted rows retain their original input positions for mask-based assembly.
  return {
    vertexCount,
    pairCapacity,
    opened: {type: 'Polygon', coordinates} satisfies GeoJSON.Polygon
  };
}

export function assembleSimplifiedPolygon(
  opened: GeoJSON.Polygon,
  mask: Uint32Array
): GeoJSON.Polygon {
  let vertex = 0;
  const coordinates = opened.coordinates.map(ring => {
    const retained = ring.filter(() => mask[vertex++] === 1);
    if (!hasNoncollinearVertices(retained))
      throw new Error(CONTRIBUTOR + ' returned a collapsed ring. Choose CPU.');
    return [...retained, [...retained[0]]];
  });
  if (vertex !== mask.length) throw new Error(CONTRIBUTOR + ' returned an invalid vertex mask.');
  return {type: 'Polygon', coordinates};
}

function addPolygonValidityCheck(
  {graph, storage}: VectorGraphResources,
  polygons: NonNullable<GPUGeometryValidityProps['polygons']>,
  intersectionCapacity: number,
  stage: 'input' | 'output'
) {
  const issueCode = storage(stage + '-issues', 'uint32', 1);
  const overflow = storage(stage + '-validity-overflow', 'uint32', 1);
  const intersectionCount = storage(stage + '-intersection-count', 'uint32', 1);
  graph.add(
    new GPUGeometryValidity({
      polygons,
      intersectionCapacity,
      ringClosure: 'implicit',
      orientation: 'ignore',
      output: {
        issueCode: issueCode.view,
        status: {overflow: overflow.view, intersectionCount: intersectionCount.view}
      }
    })
  );
  return async (signal: AbortSignal) => {
    checkStatusWord(
      await readUint32Buffer(overflow.buffer, signal, 1),
      'GPUGeometryValidity ' + stage + ' intersection capacity (choose CPU)'
    );
    const [issues] = await readUint32Buffer(issueCode.buffer, signal, 1);
    if (issues & GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK) {
      throw new Error(
        stage === 'input'
          ? 'Invalid geometry. Run Check validity and repair the layer first.'
          : 'WebGPU simplification produced invalid geometry. Choose CPU.'
      );
    }
    // With at most one hole, zero segment intersections rules out the ring contact
    // configurations the validity contributor does not certify.
    const [contacts] = await readUint32Buffer(intersectionCount.buffer, signal, 1);
    if (contacts) throw new Error('WebGPU cannot certify touching polygon rings. Choose CPU.');
  };
}

export async function runPolygonSimplification(
  input: ToolRun,
  device: Device,
  feature: MapFeature,
  settings: Float32Array,
  {opened, vertexCount, pairCapacity}: ReturnType<typeof planPolygonSimplification>
) {
  const {layer, signal} = input;
  const data = packPolygonRings({
    ...input,
    layer: {...layer, features: [{...feature, geometry: opened}]},
    rows: [0]
  });
  const bindPolygon = ({storage}: VectorGraphResources) => ({
    kind: 'polygons' as const,
    positions: storage('positions', 'float32x2', data.vertices).view,
    ringOffsets: storage('rings', 'uint32', data.ringOffsets).view,
    polygonOffsets: storage('polygons', 'uint32', data.polygonOffsets).view,
    featureOffsets: storage('features', 'uint32', data.featureOffsets).view
  });

  await runVectorGraph(device, signal, 'workspace-validate-polygon', async resources => {
    const check = addPolygonValidityCheck(resources, bindPolygon(resources), pairCapacity, 'input');
    await resources.submit();
    await check(signal);
  });

  return runVectorGraph(device, signal, 'workspace-simplify-polygon', async resources => {
    const {graph, storage, submit} = resources;
    const source = bindPolygon(resources);
    const mask = storage('keep-mask', 'uint32', vertexCount);
    const converged = storage('converged', 'uint32', 1);
    const overflow = storage('overflow', 'uint32', 1);
    const uncertain = storage('uncertain', 'uint32', 1);
    const topology = storage(
      'topology-status',
      'uint32',
      GPU_COVERAGE_SIMPLIFICATION_TOPOLOGY_STATISTICS_LENGTH
    );
    const positions = storage('output-positions', 'float32x2', 2 * vertexCount).view;
    const ringOffsets = storage('output-rings', 'uint32', data.ringOffsets.length).view;
    graph.add(
      new GPUCoverageSimplification({
        positions: source.positions,
        ringOffsets: source.ringOffsets,
        polygonOffsets: source.polygonOffsets,
        featureOffsets: source.featureOffsets,
        parameters: storage('parameters', 'float32', settings).view,
        topologyPairCapacity: pairCapacity,
        output: {
          positions,
          ringOffsets,
          outputMask: mask.view,
          topologyStatistics: topology.view,
          status: {
            overflow: overflow.view,
            converged: converged.view,
            uncertainCount: uncertain.view
          }
        }
      })
    );
    const check = addPolygonValidityCheck(
      resources,
      {...source, positions, ringOffsets},
      pairCapacity,
      'output'
    );
    await submit();
    checkStatusWord(
      await readUint32Buffer(overflow.buffer, signal, 1),
      CONTRIBUTOR + ' vertex capacity'
    );
    const [complete] = await readUint32Buffer(converged.buffer, signal, 1);
    if (complete !== 1) throw new Error(CONTRIBUTOR + ' reached its iteration limit. Choose CPU.');
    checkStatusWord(
      await readUint32Buffer(uncertain.buffer, signal, 1),
      CONTRIBUTOR + ' coordinate precision'
    );
    const [, remaining, , pairOverflow] = await readUint32Buffer(
      topology.buffer,
      signal,
      GPU_COVERAGE_SIMPLIFICATION_TOPOLOGY_STATISTICS_LENGTH
    );
    checkStatusWord(pairOverflow, CONTRIBUTOR + ' topology pair capacity (choose CPU)');
    checkStatusWord(remaining, CONTRIBUTOR + ' unresolved topology (choose CPU)');
    await check(signal);
    return assembleSimplifiedPolygon(
      opened,
      await readUint32Buffer(mask.buffer, signal, vertexCount)
    );
  });
}
