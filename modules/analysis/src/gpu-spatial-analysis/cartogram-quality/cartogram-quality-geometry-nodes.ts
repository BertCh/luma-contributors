// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getCartogramGeometryWGSL} from './cartogram-quality-kernels';
import {
  MAXIMUM_CARTOGRAM_QUALITY_COORDINATE,
  MAXIMUM_CARTOGRAM_QUALITY_VERTICES_PER_REGION
} from './cartogram-quality-parameters';
import type {GPUCartogramQualityGeometry} from './gpu-cartogram-quality-report';

export function getCartogramGeometryBindings(geometry: GPUCartogramQualityGeometry) {
  return [
    getWGSLKernelBinding('positions', geometry.positions),
    getWGSLKernelBinding('featureOffsets', geometry.featureOffsets),
    getWGSLKernelBinding('polygonOffsets', geometry.polygonOffsets),
    getWGSLKernelBinding('ringOffsets', geometry.ringOffsets)
  ];
}

/** Check hierarchy globally before dereferencing it, then check coordinates per region. */
export function createCartogramGeometryValidationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  prefix: string,
  geometry: GPUCartogramQualityGeometry
) {
  const offsetCount = Math.max(
    geometry.featureOffsets.length,
    geometry.polygonOffsets.length,
    geometry.ringOffsets.length
  );
  const regionCount = geometry.featureOffsets.length - 1;
  const layoutErrors = createTransientView(graph, `${prefix}-layout-errors`, 'uint32', offsetCount);
  const malformed = createTransientView(graph, `${prefix}-malformed`, 'uint32', 1);
  const invalidRegions = createTransientView(
    graph,
    `${prefix}-invalid-regions`,
    'uint32',
    regionCount
  );
  const incompleteCount = createTransientView(graph, `${prefix}-incomplete-regions`, 'uint32', 1);
  const offsetBindings = getCartogramGeometryBindings(geometry).slice(1);
  const declarations = getCartogramGeometryWGSL(geometry, false);
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${prefix}-validate-hierarchy`,
      operation: id,
      bindings: [
        ...offsetBindings,
        getWGSLKernelBinding('layoutErrors', layoutErrors, 'read_write')
      ],
      invocationCount: offsetCount,
      declarations: `${declarations}
fn validRange(start: u32, end: u32, limit: u32) -> bool {
  return end <= limit && start <= end;
}`,
      body: /* wgsl */ `
var valid = true;
if (index == 0u) {
  valid = featureOffset(0u) == 0u && polygonOffset(0u) == 0u && ringOffset(0u) == 0u &&
    featureOffset(REGION_COUNT) == POLYGON_COUNT && polygonOffset(POLYGON_COUNT) == RING_COUNT &&
    ringOffset(RING_COUNT) == VERTEX_COUNT;
}
if (index < REGION_COUNT) {
  valid = valid && validRange(featureOffset(index), featureOffset(index + 1u), POLYGON_COUNT);
}
if (index < POLYGON_COUNT) {
  valid = valid && validRange(polygonOffset(index), polygonOffset(index + 1u), RING_COUNT);
}
if (index < RING_COUNT) {
  valid = valid && validRange(ringOffset(index), ringOffset(index + 1u), VERTEX_COUNT);
}
layoutErrors[layoutErrorsOffset + index] = u32(!valid);
`
    }),
    ...new GPUReduction({
      id: `${prefix}-reduce-layout-errors`,
      input: layoutErrors,
      output: malformed,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${prefix}-validate-regions`,
      operation: id,
      bindings: [
        ...offsetBindings,
        {name: 'positionWords', view: geometry.positions, type: 'u32', access: 'read'},
        getWGSLKernelBinding('malformed', malformed),
        getWGSLKernelBinding('invalidRegions', invalidRegions, 'read_write')
      ],
      invocationCount: regionCount,
      declarations: `${declarations}
fn supportedCoordinate(value: u32) -> bool {
  let magnitude = value & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u &&
    magnitude <= bitcast<u32>(${getWGSLFloatLiteral(MAXIMUM_CARTOGRAM_QUALITY_COORDINATE)}));
}`,
      body: /* wgsl */ `
var valid = malformed[malformedOffset] == 0u;
if (valid) {
  let firstPolygon = featureOffset(index);
  let endPolygon = featureOffset(index + 1u);
  let firstRing = polygonOffset(firstPolygon);
  let endRing = polygonOffset(endPolygon);
  let first = ringOffset(firstRing);
  let end = ringOffset(endRing);
  let capacity = ${MAXIMUM_CARTOGRAM_QUALITY_VERTICES_PER_REGION}u;
  valid = endPolygon > firstPolygon && endPolygon - firstPolygon <= capacity / 3u &&
    endRing - firstRing <= capacity / 3u && end - first <= capacity;
  for (var polygon = firstPolygon; valid && polygon < endPolygon; polygon++) {
    valid = polygonOffset(polygon + 1u) > polygonOffset(polygon);
  }
  for (var ring = firstRing; valid && ring < endRing; ring++) {
    valid = ringOffset(ring + 1u) - ringOffset(ring) >= 3u;
  }
  if (valid) {
    for (var vertex = first; vertex < end; vertex++) {
      let word = positionWordsOffset + 2u * vertex;
      if (!supportedCoordinate(positionWords[word]) || !supportedCoordinate(positionWords[word + 1u])) {
        valid = false;
        break;
      }
    }
  }
}
invalidRegions[invalidRegionsOffset + index] = u32(!valid);
`
    }),
    ...new GPUReduction({
      id: `${prefix}-count-incomplete-regions`,
      input: invalidRegions,
      output: incompleteCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
  return {nodes, invalidRegions, incompleteCount};
}
