// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {MASK_POLYGON_NODATA_WORD} from '../mask-polygons/mask-polygons-parameters';
import type {GPURasterObjectClassificationOutput} from './object-classification-recipe';

const OPERATION = 'addRasterObjectClassificationRecipe';
const MISSING = '0xffffffffu';

export function createSegmentRowNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPURasterObjectClassificationOutput
) {
  const {segmentLabels, segmentIds, status} = output;
  const cellCount = segmentLabels.length;
  const segmentCapacity = segmentIds.length;
  const wordPlane = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', cellCount);
  const keys = wordPlane('keys');
  const sourceCells = wordPlane('source-cells');
  const sortedKeys = wordPlane('sorted-keys');
  const sortedCells = wordPlane('sorted-cells');
  const heads = wordPlane('run-heads');
  const prefix = wordPlane('run-prefix');
  const segmentRows = wordPlane('segment-rows');
  const patchLabels = wordPlane('patch-labels');

  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-sort-inputs`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('labels', segmentLabels),
        getWGSLKernelBinding('converged', status.watershed.converged),
        getWGSLKernelBinding('keys', keys, 'read_write'),
        getWGSLKernelBinding('sourceCells', sourceCells, 'read_write')
      ],
      body: `let label = labels[labelsOffset + index];
let usable = converged[convergedOffset] != 0u && label != 0u && label < 0xfffffffeu;
keys[keysOffset + index] = select(${MISSING}, label, usable);
sourceCells[sourceCellsOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-sort`,
      keys,
      values: sourceCells,
      outputKeys: sortedKeys,
      outputValues: sortedCells
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-run-heads`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('heads', heads, 'read_write')
      ],
      body: `let key = sortedKeys[sortedKeysOffset + index];
var startsRun = true;
if (index > 0u) { startsRun = sortedKeys[sortedKeysOffset + index - 1u] != key; }
heads[headsOffset + index] = u32(startsRun && key != ${MISSING});`
    }),
    ...new GPUScan({
      id: `${id}-scan`,
      input: heads,
      output: prefix,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createFillNode(graph, {
      id: `${id}-clear-ids`,
      operation: OPERATION,
      view: segmentIds,
      type: 'u32',
      value: MISSING
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-scatter`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('sortedKeys', sortedKeys),
        getWGSLKernelBinding('sortedCells', sortedCells),
        getWGSLKernelBinding('heads', heads),
        getWGSLKernelBinding('prefix', prefix),
        getWGSLKernelBinding('segmentIds', segmentIds, 'read_write'),
        getWGSLKernelBinding('segmentRows', segmentRows, 'read_write'),
        getWGSLKernelBinding('patchLabels', patchLabels, 'read_write')
      ],
      body: `let cell = sortedCells[sortedCellsOffset + index];
let key = sortedKeys[sortedKeysOffset + index];
let denseLabel = prefix[prefixOffset + index];
var row = ${MISSING};
var patchLabel = 0u;
if (key != ${MISSING} && denseLabel <= ${segmentCapacity}u) {
  // Valid keys have a run head at or before this position, so denseLabel is at least one.
  row = denseLabel - 1u;
  patchLabel = denseLabel;
  if (heads[headsOffset + index] != 0u) { segmentIds[segmentIdsOffset + row] = key; }
}
segmentRows[segmentRowsOffset + cell] = row;
patchLabels[patchLabelsOffset + cell] = patchLabel;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-counts`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('prefix', prefix),
        getWGSLKernelBinding('count', status.segments.count, 'read_write'),
        getWGSLKernelBinding('requiredCount', status.segments.requiredCount, 'read_write'),
        getWGSLKernelBinding('overflow', status.segments.overflow, 'read_write')
      ],
      body: `let total = prefix[prefixOffset + ${cellCount - 1}u];
count[countOffset] = min(total, ${segmentCapacity}u);
requiredCount[requiredCountOffset] = total;
overflow[overflowOffset] = u32(total > ${segmentCapacity}u);`
    })
  ];
  return {nodes, segmentRows, patchLabels};
}

export function createShapeFeatureNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPURasterObjectClassificationOutput,
  cellCount: GraphDataView<'uint32'>,
  perimeterFaceCount: GraphDataView<'uint32'>,
  invalidMeanCounts: GraphDataView<'uint32'>,
  mask: GraphDataView<'uint32'>,
  bandCount: number
) {
  const segmentCapacity = output.segmentIds.length;
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    invocationCount: segmentCapacity,
    bindings: [
      getWGSLKernelBinding('cellCount', cellCount),
      getWGSLKernelBinding('perimeterFaces', perimeterFaceCount),
      getWGSLKernelBinding('invalidMeanCounts', invalidMeanCounts),
      getWGSLKernelBinding('features', output.features, 'read_write'),
      getWGSLKernelBinding('rowMask', mask, 'read_write')
    ],
    declarations: GET_NAN_WGSL,
    body: `let cells = cellCount[cellCountOffset + index];
let live = cells != 0u;
features[featuresOffset + ${bandCount * segmentCapacity}u + index] = select(getNaN(), f32(cells), live);
features[featuresOffset + ${(bandCount + 1) * segmentCapacity}u + index] =
  select(getNaN(), f32(perimeterFaces[perimeterFacesOffset + index]), live);
rowMask[rowMaskOffset + index] = u32(live && invalidMeanCounts[invalidMeanCountsOffset + index] == 0u);`
  });
}

export function createBandMeanDiagnosticNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  mean: GraphDataView<'float32'>,
  validCount: GraphDataView<'uint32'>,
  invalidMeanCounts: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    invocationCount: mean.length,
    bindings: [
      getWGSLKernelBinding('bandMean', mean),
      getWGSLKernelBinding('validCount', validCount),
      getWGSLKernelBinding('invalidMeanCounts', invalidMeanCounts, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    // A missing band has zero support and may still be handled by the forest. Any loss in a
    // computed mean suppresses the row, including NaN produced by opposing infinities.
    body: `let hasSupport = validCount[validCountOffset + index] != 0u;
let invalidMean = !isFiniteValue(bandMean[bandMeanOffset + index]);
invalidMeanCounts[invalidMeanCountsOffset + index] += u32(hasSupport && invalidMean);`
  });
}

export function createClassRasterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPURasterObjectClassificationOutput,
  segmentRows: GraphDataView<'uint32'>,
  mask: GraphDataView<'uint32'>
) {
  const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', mask.length);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-gather`,
      operation: OPERATION,
      invocationCount: segmentRows.length,
      bindings: [
        getWGSLKernelBinding('segmentRows', segmentRows),
        getWGSLKernelBinding('predictions', output.segmentPredictions),
        getWGSLKernelBinding('segmentValidity', output.segmentValidity),
        getWGSLKernelBinding('classIds', output.classIds, 'read_write'),
        getWGSLKernelBinding('classValidity', output.validity, 'read_write')
      ],
      body: `let row = segmentRows[segmentRowsOffset + index];
var classId = ${MISSING};
if (row != ${MISSING} && segmentValidity[segmentValidityOffset + row] != 0u) {
  classId = u32(predictions[predictionsOffset + row]);
}
classIds[classIdsOffset + index] = classId;
classValidity[classValidityOffset + index] = u32(classId != ${MISSING});`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-invalid-rows`,
      operation: OPERATION,
      invocationCount: mask.length,
      bindings: [
        getWGSLKernelBinding('rowMask', mask),
        getWGSLKernelBinding('segmentValidity', output.segmentValidity),
        getWGSLKernelBinding('invalidRows', invalidRows, 'read_write')
      ],
      body: `invalidRows[invalidRowsOffset + index] = u32(
  rowMask[rowMaskOffset + index] != 0u && segmentValidity[segmentValidityOffset + index] == 0u
);`
    }),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      operation: 'sum',
      input: invalidRows,
      output: output.status.classification.invalidCount
    }).getCommandNodes(graph)
  ];
}

export function createObjectClassificationCompleteNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPURasterObjectClassificationOutput,
  featureInvalidCount: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('converged', output.status.watershed.converged),
      getWGSLKernelBinding('segmentOverflow', output.status.segments.overflow),
      getWGSLKernelBinding('featureInvalidCount', featureInvalidCount),
      getWGSLKernelBinding('invalidCount', output.status.classification.invalidCount),
      getWGSLKernelBinding('polygonComplete', output.polygons.status.complete),
      getWGSLKernelBinding('complete', output.status.complete, 'read_write')
    ],
    body: `complete[completeOffset] = u32(
  converged[convergedOffset] != 0u && segmentOverflow[segmentOverflowOffset] == 0u &&
  featureInvalidCount[featureInvalidCountOffset] == 0u && invalidCount[invalidCountOffset] == 0u &&
  polygonComplete[polygonCompleteOffset] != 0u
);`
  });
}

export function createPolygonPlacementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  placement: GraphDataView<'float32'>
) {
  const parameters = createTransientView(graph, id, 'float32', placement.length);
  const node = createWGSLKernelNode(graph, {
    id: `${id}-copy`,
    operation: OPERATION,
    invocationCount: parameters.length,
    // Preserve the packed affine bits and reserve only the recipe's existing missing class.
    bindings: [
      {name: 'placement', view: placement, type: 'u32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'u32', access: 'read_write'}
    ],
    body: `parameters[parametersOffset + index] = select(
  placement[placementOffset + index], ${MISSING}, index == ${MASK_POLYGON_NODATA_WORD}u
);`
  });
  return {parameters, nodes: [node]};
}
