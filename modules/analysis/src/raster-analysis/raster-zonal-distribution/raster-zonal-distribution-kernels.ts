// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGroupAggregation, GPUSegmentedReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUGroupStatisticsMaximumGroupCount,
  GPUGroupStatistics
} from '../../dataframe-analysis/group-statistics/index';
import {GROUP_DISPATCH_PARAMETER_BYTE_LENGTH} from '../../dataframe-analysis/group-statistics/group-statistics-kernel';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {getRasterProducerCompletenessNodes} from '../raster-zonal-statistics/raster-producer-completeness';
import type {
  GPURasterZonalDistributionOutput,
  GPURasterZonalDistributionProps
} from './gpu-raster-zonal-distribution';
import {
  needsRasterZonalDistributionConversion,
  RASTER_ZONAL_DISTRIBUTION_ID,
  RASTER_ZONAL_DISTRIBUTION_NO_ZONE
} from './raster-zonal-distribution-parameters';

const ORDERED_VALUE_WGSL = `${GET_ORDERED_KEY_WGSL}
fn getDistributionKey(value: f32) -> u32 {
  let magnitudeBits = bitcast<u32>(value) & 0x7fffffffu;
  return select(getOrderedKey(value), 0x80000000u, magnitudeBits == 0u);
}
`;

export function getRasterZonalDistributionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterZonalDistributionProps,
  cellCount: number,
  binCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, values, zones, parameters, zoneCapacity, histogramEdges, output} = props;
  const {complete, overflow: outputOverflow, inputIncomplete, invalidInput} = output.status ?? {};
  const useGroupedMajority =
    Boolean(output.majority) &&
    zoneCapacity <= getGPUGroupStatisticsMaximumGroupCount(graph.device) &&
    graph.device.limits.maxUniformBufferBindingSize >= GROUP_DISPATCH_PARAMETER_BYTE_LENGTH;
  // The grouped quantile uses rounded float ranks and interpolates low + (high - low) / 2.
  // The raster median retains integer ranks and computes the midpoint directly.
  const needsSortedValues = Boolean(output.median || (output.majority && !useGroupedMajority));
  const canonical = needsRasterZonalDistributionConversion(values)
    ? getRasterBufferBandNodes(graph, `${id}-values`, values, grid, true)
    : {band: values, nodes: []};
  const band = canonical.band as GPURasterBufferBand<'float32'>;
  const nodes: GPUCommandNode<Parameters>[] = [...canonical.nodes];
  const overflow =
    outputOverflow ??
    (complete ? createTransientView(graph, `${id}-overflow`, 'uint32', 1) : undefined);

  if (overflow) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-overflow-reset`,
        operation: RASTER_ZONAL_DISTRIBUTION_ID,
        view: overflow,
        type: 'u32',
        value: '0u'
      })
    );
  }
  nodes.push(
    ...getRasterProducerCompletenessNodes(
      graph,
      id,
      props.producerOverflow,
      inputIncomplete,
      {},
      props.incompleteSources
    )
  );

  const zoneKeys = createTransientView(graph, `${id}-zone-keys`, 'uint32', cellCount);
  const valueKeys = needsSortedValues
    ? createTransientView(graph, `${id}-value-keys`, 'uint32', cellCount)
    : undefined;
  const prepareBindings: WGSLKernelBinding[] = [
    {name: 'values', view: band.storage.values, type: 'f32', access: 'read'},
    {name: 'zones', view: zones, type: 'u32', access: 'read'},
    {name: 'zoneKeys', view: zoneKeys, type: 'u32', access: 'read_write'}
  ];
  if (valueKeys) {
    prepareBindings.push({name: 'valueKeys', view: valueKeys, type: 'u32', access: 'read_write'});
  }
  if (parameters) {
    prepareBindings.push({name: 'parameters', view: parameters, type: 'u32', access: 'read'});
  }
  if (band.validity) {
    prepareBindings.push({
      name: 'sourceValidity',
      view: band.validity,
      type: 'u32',
      access: 'read'
    });
  }
  if (overflow) {
    prepareBindings.push({
      name: 'overflowFlag',
      view: overflow,
      type: 'atomic<u32>',
      access: 'read_write'
    });
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      variant: 'prepare',
      bindings: prepareBindings,
      invocationCount: cellCount,
      declarations: `${IS_FINITE_VALUE_WGSL}
${valueKeys ? ORDERED_VALUE_WGSL : ''}
const ZONE_COUNT: u32 = ${zoneCapacity}u;`,
      body: `let zone = zones[zonesOffset + index];
  let ignoredZone = ${parameters ? 'parameters[parametersOffset]' : `${RASTER_ZONAL_DISTRIBUTION_NO_ZONE}u`};
  let assigned = zone != ignoredZone;
  let value = values[valuesOffset + index];
  let includeValue = assigned && zone < ZONE_COUNT && isFiniteValue(value)${band.validity ? ' && sourceValidity[sourceValidityOffset + index] != 0u' : ''};
  zoneKeys[zoneKeysOffset + index] = select(ZONE_COUNT, zone, includeValue);
  ${valueKeys ? 'valueKeys[valueKeysOffset + index] = select(0u, getDistributionKey(value), includeValue);' : ''}
  ${overflow ? 'if (assigned && zone >= ZONE_COUNT) { atomicStore(&overflowFlag[overflowFlagOffset], 1u); }' : ''}`
    })
  );

  if (histogramEdges) {
    nodes.push(
      ...getHistogramNodes(graph, id, {
        edges: histogramEdges,
        histogram: output.histogram!,
        invalidInput: invalidInput!,
        inputIncomplete,
        values: band.storage.values,
        zoneKeys,
        zoneCapacity,
        binCount
      })
    );
  }
  const sorted = valueKeys
    ? getSortedDistribution(graph, id, zoneKeys, valueKeys, zoneCapacity)
    : undefined;
  if (sorted) nodes.push(...sorted.nodes);

  let groupedCounts: GraphDataView<'uint32'> | undefined;
  let groupedMajority: GraphDataView<'float32'> | undefined;
  let majorityKeys: GraphDataView<'uint32'> | undefined;
  if (useGroupedMajority) {
    groupedCounts = createTransientView(graph, `${id}-grouped-counts`, 'uint32', zoneCapacity);
    groupedMajority = createTransientView(graph, `${id}-grouped-majority`, 'float32', zoneCapacity);
    nodes.push(
      ...new GPUGroupStatistics({
        id: `${id}-grouped`,
        keys: zoneKeys,
        keyCount: zoneCapacity,
        columns: [
          {values: band.storage.values, statistics: ['mode'], output: {modes: groupedMajority}}
        ],
        output: {
          keys: createTransientView(graph, `${id}-grouped-keys`, 'uint32', zoneCapacity),
          rowCount: groupedCounts,
          status: {
            count: createTransientView(graph, `${id}-grouped-count`, 'uint32', 1),
            overflow: createTransientView(graph, `${id}-grouped-overflow`, 'uint32', 1)
          }
        }
      }).getCommandNodes(graph)
    );
  } else if (output.majority && sorted) {
    majorityKeys = createTransientView(graph, `${id}-majority-keys`, 'uint32', zoneCapacity);
    nodes.push(
      ...getMajorityNodes(graph, id, {
        cellCount,
        zoneCapacity,
        sortedZones: sorted.sortedZones,
        sortedValues: sorted.sortedValues,
        segmentOffsets: sorted.segmentOffsets,
        majorityKeys
      })
    );
  }

  if (output.median || output.majority || output.validCount || output.validity) {
    // The grouped table counts only accepted rows because prepare sends all other keys out of range.
    let counts = sorted ? undefined : groupedCounts;
    if (!sorted && !counts) {
      counts = createTransientView(graph, `${id}-accepted-counts`, 'uint32', zoneCapacity);
      nodes.push(
        ...new GPUGroupAggregation({
          id: `${id}-count-accepted`,
          keys: zoneKeys,
          output: counts,
          operation: 'count'
        }).getCommandNodes(graph)
      );
    }
    nodes.push(
      getZoneSummaryNode(graph, id, zoneCapacity, {
        output,
        counts,
        segmentOffsets: sorted?.segmentOffsets,
        sortedValues: sorted?.sortedValues,
        majorityKeys,
        groupedMajority
      })
    );
  }
  if (complete) {
    const lossBindings: WGSLKernelBinding[] = [
      {name: 'overflowFlag', view: overflow!, type: 'u32', access: 'read'}
    ];
    if (inputIncomplete) {
      lossBindings.push({
        name: 'inputIncomplete',
        view: inputIncomplete,
        type: 'u32',
        access: 'read'
      });
    }
    if (invalidInput) {
      lossBindings.push({name: 'invalidInput', view: invalidInput, type: 'u32', access: 'read'});
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-complete`,
        operation: RASTER_ZONAL_DISTRIBUTION_ID,
        variant: 'complete',
        bindings: [
          ...lossBindings,
          {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
        ],
        invocationCount: 1,
        body: `complete[completeOffset] = u32(${lossBindings
          .map(({name}) => `${name}[${name}Offset] == 0u`)
          .join(' && ')});`
      })
    );
  }

  return nodes;
}

function getSortedDistribution<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  zoneKeys: GraphDataView<'uint32'>,
  valueKeys: GraphDataView<'uint32'>,
  zoneCapacity: number
) {
  const cellCount = zoneKeys.length;
  const valueOrder = createTransientView(graph, `${id}-value-order`, 'uint32', cellCount);
  const zonesInValueOrder = createTransientView(
    graph,
    `${id}-zones-in-value-order`,
    'uint32',
    cellCount
  );
  const sortedZones = createTransientView(graph, `${id}-sorted-zones`, 'uint32', cellCount);
  const sortedValues = createTransientView(graph, `${id}-sorted-values`, 'uint32', cellCount);
  const segmentOffsets = createTransientView(
    graph,
    `${id}-segment-offsets`,
    'uint32',
    zoneCapacity + 1
  );
  const nodes = [
    ...new GPUSort({
      id: `${id}-sort-value`,
      keys: valueKeys,
      values: zoneKeys,
      outputKeys: valueOrder,
      outputValues: zonesInValueOrder
    }).getCommandNodes(graph),
    // Stable zone sorting retains the first sort's value order inside each zone.
    ...new GPUSort({
      id: `${id}-sort-zone`,
      keys: zonesInValueOrder,
      values: valueOrder,
      outputKeys: sortedZones,
      outputValues: sortedValues,
      keyBits: getSortKeyBits(zoneCapacity)
    }).getCommandNodes(graph),
    createSortedSegmentOffsetsNode(graph, {
      id: `${id}-find-segment-offsets`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      segmentCount: zoneCapacity,
      sortedKeys: sortedZones,
      segmentOffsets
    })
  ];
  return {nodes, sortedZones, sortedValues, segmentOffsets};
}

function getHistogramNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: {
    edges: GraphDataView<'float32'>;
    histogram: GraphDataView<'uint32'>;
    invalidInput: GraphDataView<'uint32'>;
    inputIncomplete?: GraphDataView<'uint32'>;
    values: GraphDataView<'float32'>;
    zoneKeys: GraphDataView<'uint32'>;
    zoneCapacity: number;
    binCount: number;
  }
): GPUCommandNode<Parameters>[] {
  const {
    edges,
    histogram,
    invalidInput,
    inputIncomplete,
    values,
    zoneKeys,
    zoneCapacity,
    binCount
  } = props;
  const edgeKeys = createTransientView(graph, `${id}-edge-keys`, 'uint32', edges.length);
  const binKeys = createTransientView(graph, `${id}-bin-keys`, 'uint32', zoneKeys.length);
  const histogramGuardBindings: WGSLKernelBinding[] = [
    {name: 'invalidEdges', view: invalidInput, type: 'u32', access: 'read'},
    {name: 'histogram', view: histogram, type: 'u32', access: 'read_write'}
  ];
  if (inputIncomplete) {
    histogramGuardBindings.push({
      name: 'inputIncomplete',
      view: inputIncomplete,
      type: 'u32',
      access: 'read'
    });
  }
  return [
    createFillNode(graph, {
      id: `${id}-invalid-edges-reset`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      view: invalidInput,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-edges`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      variant: 'check-edges',
      bindings: [
        {name: 'edges', view: edges, type: 'f32', access: 'read'},
        {name: 'edgeKeys', view: edgeKeys, type: 'u32', access: 'read_write'},
        {name: 'invalidEdges', view: invalidInput, type: 'atomic<u32>', access: 'read_write'}
      ],
      invocationCount: edges.length,
      declarations: `${IS_FINITE_VALUE_WGSL}
${ORDERED_VALUE_WGSL}`,
      body: `let edge = edges[edgesOffset + index];
  let key = getDistributionKey(edge);
  edgeKeys[edgeKeysOffset + index] = key;
  if (!isFiniteValue(edge) || (index > 0u && getDistributionKey(edges[edgesOffset + index - 1u]) >= key)) {
    atomicStore(&invalidEdges[invalidEdgesOffset], 1u);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-bin-keys`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      variant: 'bin-keys',
      bindings: [
        {name: 'invalidEdges', view: invalidInput, type: 'u32', access: 'read'},
        {name: 'edgeKeys', view: edgeKeys, type: 'u32', access: 'read'},
        {name: 'zoneKeys', view: zoneKeys, type: 'u32', access: 'read'},
        {name: 'values', view: values, type: 'f32', access: 'read'},
        {name: 'binKeys', view: binKeys, type: 'u32', access: 'read_write'}
      ],
      invocationCount: zoneKeys.length,
      declarations: `const ZONE_COUNT: u32 = ${zoneCapacity}u;
const BIN_COUNT: u32 = ${binCount}u;
${ORDERED_VALUE_WGSL}
${getBinarySearchWGSL('edgeKeys')}`,
      body: `let zone = zoneKeys[zoneKeysOffset + index];
  var binKey = 0xffffffffu;
  if (zone < ZONE_COUNT && invalidEdges[invalidEdgesOffset] == 0u) {
    let key = getDistributionKey(values[valuesOffset + index]);
    if (key >= edgeKeys[edgeKeysOffset] && key <= edgeKeys[edgeKeysOffset + BIN_COUNT]) {
      // Upper bound puts an interior edge in the next bin. Only the final edge is clamped back.
      let bin = min(upperBoundEdgeKeys(1u, BIN_COUNT + 1u, key) - 1u, BIN_COUNT - 1u);
      binKey = zone * BIN_COUNT + bin;
    }
  }
  binKeys[binKeysOffset + index] = binKey;`
    }),
    ...new GPUGroupAggregation({
      id: `${id}-histogram-counts`,
      keys: binKeys,
      output: histogram,
      operation: 'count'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-histogram-guard`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      variant: 'histogram-guard',
      bindings: histogramGuardBindings,
      invocationCount: histogram.length,
      body: `if (invalidEdges[invalidEdgesOffset] != 0u${inputIncomplete ? ' || inputIncomplete[inputIncompleteOffset] != 0u' : ''}) {
    histogram[histogramOffset + index] = 0xffffffffu;
  }`
    })
  ];
}

function getMajorityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: {
    cellCount: number;
    zoneCapacity: number;
    sortedZones: GraphDataView<'uint32'>;
    sortedValues: GraphDataView<'uint32'>;
    segmentOffsets: GraphDataView<'uint32'>;
    majorityKeys: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {cellCount, zoneCapacity, sortedZones, sortedValues, segmentOffsets, majorityKeys} = props;
  const frequencies = createTransientView(graph, `${id}-run-frequencies`, 'uint32', cellCount);
  const candidates = createTransientView(graph, `${id}-majority-candidates`, 'uint32', cellCount);
  const maximumFrequency = createTransientView(
    graph,
    `${id}-maximum-frequency`,
    'uint32',
    zoneCapacity
  );
  const sortedZoneBinding: WGSLKernelBinding = {
    name: 'sortedZones',
    view: sortedZones,
    type: 'u32',
    access: 'read'
  };
  const sortedValueBinding: WGSLKernelBinding = {
    name: 'sortedValues',
    view: sortedValues,
    type: 'u32',
    access: 'read'
  };
  const zoneDeclaration = `const ZONE_COUNT: u32 = ${zoneCapacity}u;`;
  // Store a nonzero frequency only at the first row of each equal-value run. Searching
  // to the zone's end finds the whole run even if it crosses workgroup boundaries.
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-run-frequencies`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      variant: 'run-frequencies',
      invocationCount: cellCount,
      bindings: [
        sortedZoneBinding,
        sortedValueBinding,
        {name: 'segmentOffsets', view: segmentOffsets, type: 'u32', access: 'read'},
        {name: 'frequencies', view: frequencies, type: 'u32', access: 'read_write'}
      ],
      declarations: `${zoneDeclaration}
${getBinarySearchWGSL('sortedValues')}`,
      body: `let zone = sortedZones[sortedZonesOffset + index];
  var frequency = 0u;
  if (zone < ZONE_COUNT) {
    let key = sortedValues[sortedValuesOffset + index];
    let first = segmentOffsets[segmentOffsetsOffset + zone];
    if (index == first || sortedValues[sortedValuesOffset + index - 1u] != key) {
      let last = segmentOffsets[segmentOffsetsOffset + zone + 1u];
      frequency = upperBoundSortedValues(index + 1u, last, key) - index;
    }
  }
  frequencies[frequenciesOffset + index] = frequency;`
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-maximum-frequency`,
      input: frequencies,
      segmentOffsets,
      output: maximumFrequency,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-majority-candidates`,
      operation: RASTER_ZONAL_DISTRIBUTION_ID,
      variant: 'majority-candidates',
      invocationCount: cellCount,
      bindings: [
        sortedZoneBinding,
        sortedValueBinding,
        {name: 'frequencies', view: frequencies, type: 'u32', access: 'read'},
        {name: 'maximumFrequency', view: maximumFrequency, type: 'u32', access: 'read'},
        {name: 'candidates', view: candidates, type: 'u32', access: 'read_write'}
      ],
      declarations: zoneDeclaration,
      body: `let zone = sortedZones[sortedZonesOffset + index];
  let frequency = frequencies[frequenciesOffset + index];
  var key = 0xffffffffu;
  if (zone < ZONE_COUNT && frequency == maximumFrequency[maximumFrequencyOffset + zone]) {
    key = sortedValues[sortedValuesOffset + index];
  }
  candidates[candidatesOffset + index] = key;`
    }),
    ...new GPUSegmentedReduction({
      id: `${id}-majority-tie-break`,
      input: candidates,
      segmentOffsets,
      output: majorityKeys,
      operation: 'min'
    }).getCommandNodes(graph)
  ];
}

function getZoneSummaryNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  zoneCapacity: number,
  props: {
    output: GPURasterZonalDistributionOutput;
    counts?: GraphDataView<'uint32'>;
    segmentOffsets?: GraphDataView<'uint32'>;
    sortedValues?: GraphDataView<'uint32'>;
    majorityKeys?: GraphDataView<'uint32'>;
    groupedMajority?: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  const {output, counts, segmentOffsets, sortedValues, majorityKeys, groupedMajority} = props;
  const {median, majority, validity, validCount} = output;
  const inputIncomplete = output.status?.inputIncomplete;
  const bindings: WGSLKernelBinding[] = segmentOffsets
    ? [{name: 'segmentOffsets', view: segmentOffsets, type: 'u32', access: 'read'}]
    : [{name: 'counts', view: counts!, type: 'u32', access: 'read'}];
  if (median) {
    bindings.push({name: 'sortedValues', view: sortedValues!, type: 'u32', access: 'read'});
  }
  if (groupedMajority) {
    bindings.push({name: 'groupedMajority', view: groupedMajority, type: 'u32', access: 'read'});
  } else if (majorityKeys) {
    bindings.push({name: 'majorityKeys', view: majorityKeys, type: 'u32', access: 'read'});
  }
  if (inputIncomplete) {
    bindings.push({name: 'inputIncomplete', view: inputIncomplete, type: 'u32', access: 'read'});
  }
  for (const [name, view] of Object.entries({median, majority, validity, validCount})) {
    if (view) bindings.push({name, view, type: 'u32', access: 'read_write'});
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-summary`,
    operation: RASTER_ZONAL_DISTRIBUTION_ID,
    variant: 'summary',
    bindings,
    invocationCount: zoneCapacity,
    declarations: `${median || majorityKeys ? DECODE_ORDERED_KEY_WGSL : ''}
${
  median
    ? `
fn halveLargeMidpointOperand(bits: u32) -> f32 {
  // Only used for a large same-sign midpoint. An operand whose half is subnormal
  // is too small to affect that result.
  if ((bits & 0x7fffffffu) < 0x01000000u) {
    return 0.0;
  }
  // Halve a normal f32 by decrementing its exponent. An integer operation
  // keeps the backend from moving the division after the addition.
  return bitcast<f32>(bits - 0x00800000u);
}

fn middleAverage(lower: f32, upper: f32) -> f32 {
  let lowerBits = bitcast<u32>(lower);
  let upperBits = bitcast<u32>(upper);
  let sameSign = ((lowerBits ^ upperBits) & 0x80000000u) == 0u;
  let maximumMagnitude = max(lowerBits & 0x7fffffffu, upperBits & 0x7fffffffu);
  // 0x7effffff is half the largest finite f32.
  if (sameSign && maximumMagnitude > 0x7effffffu) {
    return halveLargeMidpointOperand(lowerBits) + halveLargeMidpointOperand(upperBits);
  }
  // Add first for ordinary values and for opposite-sign cancellation.
  return (lower + upper) * 0.5;
}`
    : ''
}`,
    body: `${
      segmentOffsets
        ? `let first = segmentOffsets[segmentOffsetsOffset + index];
  let last = segmentOffsets[segmentOffsetsOffset + index + 1u];
  let acceptedCount = last - first;`
        : 'let acceptedCount = counts[countsOffset + index];'
    }
  let incomplete = ${inputIncomplete ? 'inputIncomplete[inputIncompleteOffset] != 0u' : 'false'};
  let usable = acceptedCount != 0u && !incomplete;
  ${validity ? 'validity[validityOffset + index] = u32(usable);' : ''}
  ${validCount ? 'validCount[validCountOffset + index] = select(acceptedCount, 0xffffffffu, incomplete);' : ''}
  ${
    majority
      ? `var majorityBits = 0x7fc00000u;
  if (usable) {
    majorityBits = ${groupedMajority ? 'groupedMajority[groupedMajorityOffset + index]' : 'bitcast<u32>(decodeOrderedKey(majorityKeys[majorityKeysOffset + index]))'};
  }
  majority[majorityOffset + index] = majorityBits;`
      : ''
  }
  ${
    median
      ? `var medianBits = 0x7fc00000u;
  if (usable) {
    let lower = sortedValues[sortedValuesOffset + first + (acceptedCount - 1u) / 2u];
    let upper = sortedValues[sortedValuesOffset + first + acceptedCount / 2u];
    if (lower == upper) {
      medianBits = bitcast<u32>(decodeOrderedKey(lower));
    } else {
      medianBits = bitcast<u32>(middleAverage(decodeOrderedKey(lower), decodeOrderedKey(upper)));
    }
  }
  median[medianOffset + index] = select(medianBits, 0u, (medianBits & 0x7fffffffu) == 0u);`
      : ''
  }`
  });
}
