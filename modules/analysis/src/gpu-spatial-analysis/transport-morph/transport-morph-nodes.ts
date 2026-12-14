// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUCompaction, GPUReduction, GPUScanUint64} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {getSortedSegmentSumNodes} from '../../analysis-core/kernels/sorted-segment-sums';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {SINKHORN_DIVERGENCE_MASKED_LOG} from '../optimal-transport/sinkhorn-divergence-wgsl';
import type {GPUTransportMorph, GPUTransportMorphPointDistribution} from './gpu-transport-morph';
import {TRANSPORT_MORPH_OPERATION} from './transport-morph-parameters';
import {
  DEPOSIT_RASTER_MORPH_WGSL,
  MORPH_INTERPOLATION_WGSL,
  POINT_VALIDITY_WGSL,
  QUANTILE_EVENTS_WGSL,
  QUANTILE_MASS_BITS_WGSL,
  QUANTILE_MASS_ENCODING_WGSL,
  RASTER_COORDINATES_WGSL,
  RASTER_INDEX_WGSL,
  WRITE_QUANTILE_EVENTS_WGSL
} from './transport-morph-wgsl';

type Scalar = GraphDataView<'float32'>;

const read = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view);
const write = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view, 'read_write');

export function getTransportMorphNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUTransportMorph
): GPUCommandNode<Parameters>[] {
  const {id, sourceCount, targetCount, maximumPairCount: pairCount, output} = contributor;
  const {input, parameters} = contributor.props;
  const raster = input.kind === 'sinkhorn-grid' ? input : undefined;
  const points = input.kind === 'points' ? input : undefined;
  const quantile = points?.plan.kind === 'quantile';
  const dense = points?.plan.kind === 'dense';
  const status = output.status;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scalar = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const word = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const kernel = (
    name: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${id}-${name}`,
        operation: TRANSPORT_MORPH_OPERATION,
        variant: name
      })
    );
  };
  const sum = (name: string, values: Scalar) => {
    const total = scalar(name, 1);
    nodes.push(
      ...new GPUReduction({
        id: `${id}-${name}`,
        input: values,
        output: total,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    return total;
  };

  const invalid = word('invalid', 1);
  const invalidBinding = getWGSLKernelBinding('invalid', invalid, 'atomic');
  const frameValid = word('frame-valid', 1);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-invalid`,
      operation: TRANSPORT_MORPH_OPERATION,
      view: invalid,
      type: 'u32',
      value: '0u'
    })
  );
  // Raster georeference is construction metadata. Compare uploaded words to that metadata,
  // while all raster kernels read the affine entirely from the parameter buffer.
  const affineMatches = raster?.grid.affine
    .map(
      (coefficient, slot) =>
        `bitcast<u32>(parameters[parametersOffset + ${slot + 2}u]) == ${new Uint32Array(Float32Array.of(coefficient).buffer)[0]}u`
    )
    .join(' && ');
  const metricMatches =
    raster &&
    [
      Math.hypot(raster.grid.affine[0], raster.grid.affine[3]),
      Math.hypot(raster.grid.affine[1], raster.grid.affine[4])
    ]
      .map(
        (length, slot) =>
          `metricMatches(sinkhornParameters[sinkhornParametersOffset + ${slot}u], ${new Uint32Array(Float32Array.of(length).buffer)[0]}u)`
      )
      .join(' && ');
  kernel('validate-frame', {
    invocationCount: 1,
    bindings: [
      read('parameters', parameters),
      write('frameValid', frameValid),
      ...(raster
        ? [read('epsilon', raster.epsilon), read('sinkhornParameters', raster.sinkhornParameters)]
        : [])
    ],
    declarations: `${IS_FINITE_VALUE_WGSL}${
      raster
        ? `
fn metricMatches(value: f32, expected: u32) -> bool {
  let bits = bitcast<u32>(value);
  // Positive float32 bit patterns are ordered. Allow four ULPs for packing rotated axes.
  return bits > 0u && bits < 0x7f800000u && max(bits, expected) - min(bits, expected) <= 4u;
}`
        : ''
    }`,
    body: `let time = parameters[parametersOffset];
  let tolerance = parameters[parametersOffset + 1u];
  let valid = isFiniteValue(time) && time >= 0.0 && time <= 1.0 &&
    isFiniteValue(tolerance) && tolerance >= 0.0${
      raster
        ? ` && isFiniteValue(epsilon[epsilonOffset]) && epsilon[epsilonOffset] > 0.0 &&
    ${metricMatches} && ${affineMatches}`
        : ''
    };
  frameValid[frameValidOffset] = u32(valid);`
  });

  const preparePoints = (name: string, side: GPUTransportMorphPointDistribution) => {
    const mass = scalar(`${name}-mass`, side.mass.length);
    const accepted = dense ? word(`${name}-accepted`, side.mass.length) : undefined;
    kernel(`prepare-${name}-points`, {
      invocationCount: side.mass.length,
      bindings: [
        read('inputPositions', side.positions),
        read('inputMass', side.mass),
        write('preparedMass', mass),
        invalidBinding,
        ...(accepted ? [write('accepted', accepted)] : [])
      ],
      declarations: POINT_VALIDITY_WGSL,
      body: `let coordinates = vec2<f32>(inputPositions[inputPositionsOffset + 2u * index],
    inputPositions[inputPositionsOffset + 2u * index + 1u]);
  let mass = inputMass[inputMassOffset + index];
  var valid = isMorphPosition(coordinates) && isMorphMass(mass);
  ${
    quantile
      ? `let massBits = bitcast<u32>(mass) & 0x7fffffffu;
  valid = valid && coordinates.y == 0.0 && (massBits == 0u || massBits >= 0x00800000u);
  if (index > 0u) {
    let previous = inputPositions[inputPositionsOffset + 2u * (index - 1u)];
    if (isFiniteValue(previous) && previous > coordinates.x) { valid = false; }
  }`
      : ''
  }
  if (!valid) { atomicAdd(&invalid[invalidOffset], 1u); }
  ${accepted ? 'accepted[acceptedOffset + index] = u32(valid);' : ''}
  preparedMass[preparedMassOffset + index] = select(0.0, mass, valid);`
    });
    return {mass, accepted};
  };
  const prepareRaster = (name: string, band: GPURasterBufferBand<'float32'>, count: number) => {
    const mass = scalar(`${name}-mass`, count);
    const logarithms = scalar(`${name}-logarithms`, count);
    const noDataValue = band.noDataValue === undefined ? undefined : Math.fround(band.noDataValue);
    const noData =
      noDataValue === Infinity
        ? ' || bitcast<u32>(logarithm) == 0x7f800000u'
        : noDataValue !== undefined && Number.isFinite(noDataValue)
          ? ` || logarithm == ${getWGSLFloatLiteral(noDataValue)}`
          : '';
    kernel(`prepare-${name}-grid`, {
      invocationCount: count,
      bindings: [
        read('inputLogarithms', band.storage.values),
        ...(band.validity ? [read('inputValidity', band.validity)] : []),
        write('preparedMass', mass),
        write('preparedLogarithms', logarithms),
        invalidBinding
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}
${IS_NAN_VALUE_WGSL}
const MASKED_LOG: f32 = ${getWGSLFloatLiteral(SINKHORN_DIVERGENCE_MASKED_LOG)};`,
      body: `let logarithm = inputLogarithms[inputLogarithmsOffset + index];
  let unusable = isNanValue(logarithm) || logarithm <= MASKED_LOG / 2.0${noData}${
    band.validity ? ' || inputValidity[inputValidityOffset + index] == 0u' : ''
  };
  preparedMass[preparedMassOffset + index] = 0.0;
  preparedLogarithms[preparedLogarithmsOffset + index] = MASKED_LOG;
  if (unusable) { return; }
  if (!isFiniteValue(logarithm) || logarithm > 0.0) {
    atomicAdd(&invalid[invalidOffset], 1u);
    return;
  }
  preparedMass[preparedMassOffset + index] = exp(logarithm);
  preparedLogarithms[preparedLogarithmsOffset + index] = logarithm;`
    });
    return {mass, logarithms};
  };
  const sourceGrid = raster && prepareRaster('source', raster.source, sourceCount);
  const targetGrid = raster && prepareRaster('target', raster.target, targetCount);
  const sourcePoints = points && preparePoints('source', points.source);
  const targetPoints = points && preparePoints('target', points.target);
  const sourceMass = sourcePoints?.mass ?? sourceGrid!.mass;
  const targetMass = targetPoints?.mass ?? targetGrid!.mass;

  const sourceKeys = word('source-keys', pairCount);
  const targetKeys = word('target-keys', pairCount);
  const pairMass = scalar('pair-mass', pairCount);
  const targetCountDeclaration = `const TARGET_COUNT: u32 = ${targetCount}u;`;
  const gridWidthDeclaration = raster ? `const GRID_WIDTH: u32 = ${raster.grid.width}u;` : '';
  const rasterDeclarations = raster
    ? `${gridWidthDeclaration}
const GRID_HEIGHT: u32 = ${raster.grid.height}u;
const PIXEL_CENTER: f32 = ${raster.grid.pixelInterpretation === 'area' ? '0.5' : '0.0'};
${RASTER_COORDINATES_WGSL}`
    : '';

  const quantileChecks = quantile ? word('quantile-checks', 2) : undefined;
  if (quantileChecks) {
    const maxima = [sourceMass, targetMass].map((mass, index) => {
      const maximum = scalar(`maximum-mass-${index}`, 1);
      nodes.push(
        ...new GPUReduction({
          id: `${id}-maximum-mass-${index}`,
          input: mass,
          output: maximum,
          operation: 'max'
        }).getCommandNodes(graph)
      );
      return maximum;
    });
    const minimumExponents = [sourceMass, targetMass].map((mass, index) => {
      const required = createTransientView(
        graph,
        `${id}-mass-bit-exponents-${index}`,
        'sint32',
        mass.length
      );
      kernel(`quantile-mass-bits-${index}`, {
        invocationCount: mass.length,
        bindings: [read('massValues', mass), write('required', required)],
        declarations: QUANTILE_MASS_BITS_WGSL,
        body: `let bits = bitcast<u32>(massValues[massValuesOffset + index]);
  let significand = quantileSignificand(bits);
  required[requiredOffset + index] = select(149, quantileBitExponent(bits) +
    i32(countTrailingZeros(significand)), significand != 0u);`
      });
      const minimum = createTransientView(graph, `${id}-minimum-mass-bit-${index}`, 'sint32', 1);
      nodes.push(
        ...new GPUReduction({
          id: `${id}-minimum-mass-bit-${index}`,
          input: required,
          output: minimum,
          operation: 'min'
        }).getCommandNodes(graph)
      );
      return minimum;
    });
    const quantum = createTransientView(graph, `${id}-quantum-exponent`, 'sint32', 1);
    kernel('quantile-quantum', {
      invocationCount: 1,
      bindings: [
        read('sourceMaximum', maxima[0]),
        read('targetMaximum', maxima[1]),
        read('sourceMinimumBit', minimumExponents[0]),
        read('targetMinimumBit', minimumExponents[1]),
        write('quantum', quantum)
      ],
      body: `let maximum = max(sourceMaximum[sourceMaximumOffset], targetMaximum[targetMaximumOffset]);
  let biasedExponent = (bitcast<u32>(maximum) >> 23u) & 255u;
  let required = min(sourceMinimumBit[sourceMinimumBitOffset], targetMinimumBit[targetMinimumBitOffset]);
  // Preserve every occupied bit that fits per row. Check actual prefix sums for carry below
  // rather than reserving bits for the hypothetical case of every row carrying the maximum.
  quantum[quantumOffset] = max(required, max(i32(biasedExponent) - 127, -126) - 63);`
    });
    const prefixOverflow = word('quantile-prefix-overflow', 1);
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-quantile-prefix-overflow`,
        operation: TRANSPORT_MORPH_OPERATION,
        view: prefixOverflow,
        type: 'u32',
        value: '0u'
      })
    );
    const scan = (name: string, mass: Scalar) => {
      const count = mass.length;
      const encodedLow = word(`${name}-encoded-low`, count);
      const encodedHigh = word(`${name}-encoded-high`, count);
      kernel(`encode-${name}-quantiles`, {
        invocationCount: count,
        bindings: [
          read('massValues', mass),
          read('quantum', quantum),
          write('encodedLow', encodedLow),
          write('encodedHigh', encodedHigh),
          invalidBinding
        ],
        declarations: QUANTILE_MASS_ENCODING_WGSL,
        body: `let value = massValues[massValuesOffset + index];
  let exponent = quantum[quantumOffset];
  let encoded = encodeQuantileMass(value, exponent);
  if (!encoded.exact) {
    atomicAdd(&invalid[invalidOffset], 1u);
  }
  encodedLow[encodedLowOffset + index] = encoded.units.y;
  encodedHigh[encodedHighOffset + index] = encoded.units.x;`
      });
      const prefixLow = word(`${name}-prefix-low`, count);
      const prefixHigh = word(`${name}-prefix-high`, count);
      nodes.push(
        ...new GPUScanUint64({
          id: `${id}-scan-${name}`,
          inputLow: encodedLow,
          inputHigh: encodedHigh,
          outputLow: prefixLow,
          outputHigh: prefixHigh
        }).getCommandNodes(graph)
      );
      const ends = word(`${name}-ends`, 2 * count);
      kernel(`pack-${name}-quantiles`, {
        invocationCount: count,
        bindings: [
          read('prefixLow', prefixLow),
          read('prefixHigh', prefixHigh),
          read('encodedLow', encodedLow),
          read('encodedHigh', encodedHigh),
          write('ends', ends),
          getWGSLKernelBinding('prefixOverflow', prefixOverflow, 'atomic')
        ],
        declarations: UINT64_WGSL,
        body: `let prefix = vec2<u32>(prefixHigh[prefixHighOffset + index], prefixLow[prefixLowOffset + index]);
  let units = vec2<u32>(encodedHigh[encodedHighOffset + index], encodedLow[encodedLowOffset + index]);
  if (isLessUint64(prefix, units)) { atomicStore(&prefixOverflow[prefixOverflowOffset], 1u); }
  ends[endsOffset + 2u * index] = prefix.y;
  ends[endsOffset + 2u * index + 1u] = prefix.x;`
      });
      return ends;
    };
    const sourceEnds = scan('source', sourceMass);
    const targetEnds = scan('target', targetMass);
    kernel('check-quantile-totals', {
      invocationCount: 1,
      bindings: [
        read('sourceEnds', sourceEnds),
        read('targetEnds', targetEnds),
        read('prefixOverflow', prefixOverflow),
        read('frameValid', frameValid),
        write('quantileChecks', quantileChecks),
        invalidBinding
      ],
      body: `let overflowed = prefixOverflow[prefixOverflowOffset] != 0u;
  let sourceLast = sourceEndsOffset + ${2 * (sourceCount - 1)}u;
  let targetLast = targetEndsOffset + ${2 * (targetCount - 1)}u;
  let sameTotal = sourceEnds[sourceLast] == targetEnds[targetLast] &&
    sourceEnds[sourceLast + 1u] == targetEnds[targetLast + 1u];
  quantileChecks[quantileChecksOffset] = u32(!overflowed && frameValid[frameValidOffset] != 0u);
  quantileChecks[quantileChecksOffset + 1u] = u32(!overflowed && sameTotal);
  if (overflowed) { atomicAdd(&invalid[invalidOffset], 1u); }`
    });
    kernel('quantile-events', {
      invocationCount: pairCount,
      bindings: [
        read('sourceEnds', sourceEnds),
        read('targetEnds', targetEnds),
        read('quantum', quantum),
        read('quantileChecks', quantileChecks),
        write('sourceKeys', sourceKeys),
        write('targetKeys', targetKeys),
        write('pairMass', pairMass),
        invalidBinding
      ],
      declarations: `${targetCountDeclaration}
const SOURCE_COUNT: u32 = ${sourceCount}u;
${QUANTILE_EVENTS_WGSL}`,
      body: WRITE_QUANTILE_EVENTS_WGSL
    });
  } else if (points?.plan.kind === 'dense') {
    kernel('dense-coupling', {
      invocationCount: pairCount,
      bindings: [
        read('planValues', points.plan.values),
        read('sourceAccepted', sourcePoints!.accepted!),
        read('targetAccepted', targetPoints!.accepted!),
        read('frameValid', frameValid),
        write('sourceKeys', sourceKeys),
        write('targetKeys', targetKeys),
        write('pairMass', pairMass),
        invalidBinding
      ],
      declarations: `${targetCountDeclaration}\n${POINT_VALIDITY_WGSL}`,
      body: `let sourceRow = index / TARGET_COUNT;
  let targetRow = index % TARGET_COUNT;
  let mass = planValues[planValuesOffset + index];
  let validMass = isMorphMass(mass);
  if (!validMass) { atomicAdd(&invalid[invalidOffset], 1u); }
  let retained = frameValid[frameValidOffset] != 0u && validMass && mass > 0.0 &&
    sourceAccepted[sourceAcceptedOffset + sourceRow] != 0u &&
    targetAccepted[targetAcceptedOffset + targetRow] != 0u;
  sourceKeys[sourceKeysOffset + index] = select(0xffffffffu, sourceRow, retained);
  targetKeys[targetKeysOffset + index] = select(0xffffffffu, targetRow, retained);
  pairMass[pairMassOffset + index] = select(0.0, mass, retained);`
    });
  } else if (raster) {
    const candidates = scalar('reconstructed-coupling', pairCount);
    kernel('sinkhorn-coupling', {
      invocationCount: pairCount,
      bindings: [
        read('sourceLogarithms', sourceGrid!.logarithms),
        read('targetLogarithms', targetGrid!.logarithms),
        read('sourcePotential', raster.sourcePotential),
        read('targetPotential', raster.targetPotential),
        read('epsilon', raster.epsilon),
        read('sinkhornParameters', raster.sinkhornParameters),
        read('frameValid', frameValid),
        write('candidates', candidates)
      ],
      declarations: `${targetCountDeclaration}\n${gridWidthDeclaration}
${RASTER_INDEX_WGSL}
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
const RADIUS: u32 = ${raster.transportRadius ?? 0}u;
const MASKED_LIMIT: f32 = ${getWGSLFloatLiteral(SINKHORN_DIVERGENCE_MASKED_LOG / 2)};`,
      body: `let sourceRow = index / TARGET_COUNT;
  let targetRow = index % TARGET_COUNT;
  candidates[candidatesOffset + index] = 0.0;
  if (frameValid[frameValidOffset] == 0u) { return; }
  let sourceLog = sourceLogarithms[sourceLogarithmsOffset + sourceRow];
  let targetLog = targetLogarithms[targetLogarithmsOffset + targetRow];
  let distanceInCells = cellIndexPosition(sourceRow) - cellIndexPosition(targetRow);
  if (sourceLog <= MASKED_LIMIT || targetLog <= MASKED_LIMIT ||
    any(abs(distanceInCells) > vec2<f32>(f32(RADIUS)))) { return; }
  let first = sourcePotential[sourcePotentialOffset + sourceRow];
  let second = targetPotential[targetPotentialOffset + targetRow];
  if (!isFiniteValue(first) || !isFiniteValue(second)) {
    candidates[candidatesOffset + index] = getNaN();
    return;
  }
  let regularization = epsilon[epsilonOffset];
  let cellSize = vec2<f32>(sinkhornParameters[sinkhornParametersOffset],
    sinkhornParameters[sinkhornParametersOffset + 1u]);
  let metricDelta = distanceInCells * cellSize;
  let axisCost = metricDelta * metricDelta;
  let cost = axisCost.x + axisCost.y;
  let potentialSum = first + second;
  let correction = getAdditionRoundingError(first, second, potentialSum) -
    getAdditionRoundingError(axisCost.x, axisCost.y, cost);
  let potentialResidual = (potentialSum - cost) + correction;
  let logWeight = potentialResidual / regularization + (sourceLog + targetLog);
  if (!isFiniteValue(logWeight) || logWeight > 0.6931472) {
    candidates[candidatesOffset + index] = getNaN();
    return;
  }
  candidates[candidatesOffset + index] = exp(logWeight);`
    });
    kernel('accept-sinkhorn-coupling', {
      invocationCount: pairCount,
      bindings: [
        read('candidates', candidates),
        write('sourceKeys', sourceKeys),
        write('targetKeys', targetKeys),
        write('pairMass', pairMass),
        invalidBinding
      ],
      declarations: `${targetCountDeclaration}\n${IS_FINITE_VALUE_WGSL}`,
      body: `let mass = candidates[candidatesOffset + index];
  let valid = isFiniteValue(mass) && mass >= 0.0 && mass <= 2.0;
  if (!valid) { atomicAdd(&invalid[invalidOffset], 1u); }
  let retained = valid && mass > 0.0;
  sourceKeys[sourceKeysOffset + index] = select(0xffffffffu, index / TARGET_COUNT, retained);
  targetKeys[targetKeysOffset + index] = select(0xffffffffu, index % TARGET_COUNT, retained);
  pairMass[pairMassOffset + index] = select(0.0, mass, retained);`
    });
  }

  const firstMoment = scalar('first-moment', pairCount);
  const secondMoment = scalar('second-moment', pairCount);
  const flags = word('atom-flags', pairCount);
  const atomIndices = word('atom-indices', pairCount);
  const rowMass = scalar('row-mass', sourceCount);
  const columnMass = scalar('column-mass', targetCount);
  nodes.push(
    ...getSortedSegmentSumNodes(graph, {
      id: `${id}-source-marginal`,
      operation: TRANSPORT_MORPH_OPERATION,
      segmentCount: sourceCount,
      segmentKeys: sourceKeys,
      sumContributions: pairMass,
      sums: rowMass
    }),
    ...getSortedSegmentSumNodes(graph, {
      id: `${id}-target-marginal`,
      operation: TRANSPORT_MORPH_OPERATION,
      segmentCount: targetCount,
      segmentKeys: targetKeys,
      sumContributions: pairMass,
      sums: columnMass
    })
  );

  const targetAddress = raster
    ? 'worldPosition(targetRow)'
    : `vec2<f32>(targetPositions[targetPositionsOffset + 2u * targetRow],
      targetPositions[targetPositionsOffset + 2u * targetRow + 1u])`;
  kernel('atom-moments', {
    invocationCount: pairCount,
    bindings: [
      read('pairMass', pairMass),
      read('targetKeys', targetKeys),
      read('sourceKeys', sourceKeys),
      read('rowMass', rowMass),
      ...(raster
        ? [read('parameters', parameters)]
        : [read('targetPositions', points!.target.positions)]),
      write('firstMoment', firstMoment),
      write('secondMoment', secondMoment)
    ],
    declarations: raster ? rasterDeclarations : undefined,
    body: `let mass = pairMass[pairMassOffset + index];
  var moment = vec2<f32>(0.0);
  if (mass > 0.0) {
    let sourceRow = sourceKeys[sourceKeysOffset + index];
    let targetRow = targetKeys[targetKeysOffset + index];
    let total = rowMass[rowMassOffset + sourceRow];
    // Normalize before multiplication to keep small but positive rows from underflowing.
    if (total > 0.0) { moment = (mass / total) * ${targetAddress}; }
  }
  firstMoment[firstMomentOffset + index] = moment.x;
  secondMoment[secondMomentOffset + index] = moment.y;`
  });

  const rowFirstMoment = scalar('row-first-moment', sourceCount);
  const rowSecondMoment = scalar('row-second-moment', sourceCount);
  nodes.push(
    ...getSortedSegmentSumNodes(graph, {
      id: `${id}-barycentric-moments`,
      operation: TRANSPORT_MORPH_OPERATION,
      segmentCount: sourceCount,
      segmentKeys: sourceKeys,
      reductions: [
        {name: 'first-moment', contributions: firstMoment, output: rowFirstMoment},
        {name: 'second-moment', contributions: secondMoment, output: rowSecondMoment}
      ]
    })
  );

  kernel('atom-selection', {
    invocationCount: pairCount,
    bindings: [
      read('pairMass', pairMass),
      write('flags', flags),
      write('atomIndices', atomIndices)
    ],
    body: `flags[flagsOffset + index] = u32(pairMass[pairMassOffset + index] > 0.0);
  atomIndices[atomIndicesOffset + index] = index;`
  });

  const compacted = word('compact-atom-indices', pairCount);
  const required = word('required', 1);
  nodes.push(
    ...new GPUCompaction({
      id: `${id}-compact-atoms`,
      input: atomIndices,
      flags,
      output: compacted,
      count: required
    }).getCommandNodes(graph)
  );
  const atomCapacity = output.mass.length;
  kernel('publish-counts', {
    invocationCount: 1,
    bindings: [
      read('required', required),
      write('count', status.count),
      write('requiredCount', status.requiredCount),
      write('overflow', status.overflow)
    ],
    declarations: 'override CAPACITY: u32;',
    constants: {CAPACITY: atomCapacity},
    body: `let total = required[requiredOffset];
  count[countOffset] = min(total, CAPACITY);
  requiredCount[requiredCountOffset] = total;
  overflow[overflowOffset] = u32(total > CAPACITY);`
  });

  kernel('publish-atom-rows', {
    invocationCount: atomCapacity,
    bindings: [
      read('compacted', compacted),
      read('required', required),
      read('sourceKeys', sourceKeys),
      read('targetKeys', targetKeys),
      write('sourceRows', output.sourceRows),
      write('targetRows', output.targetRows)
    ],
    body: `if (index >= required[requiredOffset]) { return; }
  let slot = compacted[compactedOffset + index];
  sourceRows[sourceRowsOffset + index] = sourceKeys[sourceKeysOffset + slot];
  targetRows[targetRowsOffset + index] = targetKeys[targetKeysOffset + slot];`
  });

  const sourceAddress = raster
    ? 'worldPosition(sourceRow)'
    : `vec2<f32>(sourcePositions[sourcePositionsOffset + 2u * sourceRow],
    sourcePositions[sourcePositionsOffset + 2u * sourceRow + 1u])`;
  // Split mass publication from coordinates so point input stays within eight storage bindings.
  kernel('publish-atom-mass', {
    invocationCount: atomCapacity,
    bindings: [
      read('compacted', compacted),
      read('required', required),
      read('pairMass', pairMass),
      write('atomMass', output.mass)
    ],
    body: `if (index >= required[requiredOffset]) { return; }
  atomMass[atomMassOffset + index] = pairMass[pairMassOffset + compacted[compactedOffset + index]];`
  });
  kernel('publish-atom-positions', {
    invocationCount: atomCapacity,
    bindings: [
      read('compacted', compacted),
      read('required', required),
      read('sourceKeys', sourceKeys),
      read('targetKeys', targetKeys),
      read('parameters', parameters),
      ...(points
        ? [
            read('sourcePositions', points.source.positions),
            read('targetPositions', points.target.positions)
          ]
        : []),
      write('positions', output.positions)
    ],
    declarations: `${MORPH_INTERPOLATION_WGSL}\n${raster ? rasterDeclarations : ''}`,
    body: `if (index >= required[requiredOffset]) { return; }
  let slot = compacted[compactedOffset + index];
  let sourceRow = sourceKeys[sourceKeysOffset + slot];
  let targetRow = targetKeys[targetKeysOffset + slot];
  let position = getMorphPosition(${sourceAddress}, ${targetAddress}, parameters[parametersOffset]);
  positions[positionsOffset + 2u * index] = position.x;
  positions[positionsOffset + 2u * index + 1u] = position.y;`
  });
  kernel('publish-barycentric-map', {
    invocationCount: sourceCount,
    bindings: [
      read('rowMass', rowMass),
      read('rowFirstMoment', rowFirstMoment),
      read('rowSecondMoment', rowSecondMoment),
      read('parameters', parameters),
      ...(points ? [read('sourcePositions', points.source.positions)] : []),
      write('barycentric', output.barycentricPositions),
      write('projected', output.projectedPositions),
      write('validity', output.validity)
    ],
    declarations: `${GET_NAN_WGSL}\n${MORPH_INTERPOLATION_WGSL}\n${raster ? rasterDeclarations : ''}`,
    body: `let mass = rowMass[rowMassOffset + index];
  let sourceRow = index;
  var mean = vec2<f32>(getNaN());
  var position = mean;
  if (mass > 0.0) {
    mean = vec2<f32>(rowFirstMoment[rowFirstMomentOffset + index],
      rowSecondMoment[rowSecondMomentOffset + index]);
    position = getMorphPosition(${sourceAddress}, mean, parameters[parametersOffset]);
  }
  barycentric[barycentricOffset + 2u * index] = mean.x;
  barycentric[barycentricOffset + 2u * index + 1u] = mean.y;
  projected[projectedOffset + 2u * index] = position.x;
  projected[projectedOffset + 2u * index + 1u] = position.y;
  validity[validityOffset + index] = u32(mass > 0.0);`
  });

  const marginalError = (
    name: string,
    actual: Scalar,
    expected: Scalar,
    maximumContributions: number
  ) => {
    const errors = scalar(`${name}-error-by-row`, actual.length);
    const bounds = scalar(`${name}-bound-by-row`, actual.length);
    // A sum of n nonnegative terms takes at most n-1 additions on any path. Twice the
    // unit roundoff per addition bounds gamma/(1-gamma), even when expressed in terms of the
    // rounded mass. Quantile intervals can also round once before entering this reduction.
    const additionCount = maximumContributions - 1;
    const relativeSlack = (additionCount + (quantile && additionCount > 0 ? 2 : 0)) * 2 ** -23;
    kernel(`${name}-error-by-row`, {
      invocationCount: actual.length,
      bindings: [
        read('actual', actual),
        read('expected', expected),
        write('errors', errors),
        write('bounds', bounds)
      ],
      body: `let mass = actual[actualOffset + index];
  let observed = abs(mass - expected[expectedOffset + index]);
  errors[errorsOffset + index] = observed;
  bounds[boundsOffset + index] = observed * 1.00000024 +
    mass * ${getWGSLFloatLiteral(relativeSlack)};`
    });
    return {
      observed: sum(`${name}-error`, errors),
      bound: sum(`${name}-error-bound`, bounds),
      // Reserve a normal-float allowance for input, operation and reduction underflow.
      absoluteSlack: (maximumContributions + 4) * actual.length * 2 ** -124,
      // Tighten the caller's tolerance to cover the final sum and bound computation rounding.
      toleranceScale: 1 - (actual.length + 4) * 2 ** -22
    };
  };
  const sourceError = marginalError('source', rowMass, sourceMass, targetCount);
  const targetError = marginalError('target', columnMass, targetMass, sourceCount);
  const marginalCertified = word('marginal-certified', 1);
  kernel('certify-marginals', {
    invocationCount: 1,
    bindings: [
      read('parameters', parameters),
      read('sourceBound', sourceError.bound),
      read('targetBound', targetError.bound),
      write('marginalCertified', marginalCertified)
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `let tolerance = parameters[parametersOffset + 1u];
  let first = sourceBound[sourceBoundOffset];
  let second = targetBound[targetBoundOffset];
  let firstLimit = tolerance * ${getWGSLFloatLiteral(sourceError.toleranceScale)} -
    ${getWGSLFloatLiteral(sourceError.absoluteSlack)};
  let secondLimit = tolerance * ${getWGSLFloatLiteral(targetError.toleranceScale)} -
    ${getWGSLFloatLiteral(targetError.absoluteSlack)};
  marginalCertified[marginalCertifiedOffset] = u32(isFiniteValue(first) && first <= firstLimit &&
    isFiniteValue(second) && second <= secondLimit);`
  });
  const totalMass = sum('total-mass', pairMass);
  let rasterMass = totalMass;
  if (raster) {
    const depositionKeys = word('deposition-keys', 4 * pairCount);
    const depositionMass = scalar('deposition-mass', 4 * pairCount);
    kernel('deposit-raster', {
      invocationCount: 4 * pairCount,
      bindings: [
        read('pairMass', pairMass),
        read('sourceKeys', sourceKeys),
        read('targetKeys', targetKeys),
        read('parameters', parameters),
        write('depositionKeys', depositionKeys),
        write('depositionMass', depositionMass)
      ],
      declarations: `${rasterDeclarations}\n${MORPH_INTERPOLATION_WGSL}`,
      body: DEPOSIT_RASTER_MORPH_WGSL
    });
    const cellMass = scalar('deposited-cell-mass', sourceCount);
    nodes.push(
      ...getSortedSegmentSumNodes(graph, {
        id: `${id}-collect-raster`,
        operation: TRANSPORT_MORPH_OPERATION,
        segmentCount: sourceCount,
        segmentKeys: depositionKeys,
        sumContributions: depositionMass,
        sums: cellMass
      })
    );
    const checkedMass = scalar('published-raster-cell-mass', sourceCount);
    kernel('publish-raster', {
      invocationCount: sourceCount,
      bindings: [
        read('cellMass', cellMass),
        read('frameValid', frameValid),
        read('parameters', parameters),
        read('totalMass', totalMass),
        write('density', output.raster!.density),
        write('validity', output.raster!.validity),
        write('checkedMass', checkedMass)
      ],
      declarations: `${rasterDeclarations}\n${GET_NAN_WGSL}`,
      body: `let valid = frameValid[frameValidOffset] != 0u && totalMass[totalMassOffset] > 0.0;
  var value = getNaN();
  var integrated = 0.0;
  if (valid) {
    let area = cellArea();
    value = cellMass[cellMassOffset + index] / area;
    integrated = value * area;
  }
  density[densityOffset + index] = value;
  validity[validityOffset + index] = u32(valid);
  checkedMass[checkedMassOffset + index] = integrated;`
    });
    rasterMass = sum('raster-integral', checkedMass);
  }

  const massBalanced = word('mass-balanced', 1);
  kernel('publish-mass-diagnostics', {
    invocationCount: 1,
    bindings: [
      read('totalMass', totalMass),
      read('sourceError', sourceError.observed),
      read('targetError', targetError.observed),
      read('marginalCertified', marginalCertified),
      read('parameters', parameters),
      ...(raster ? [read('rasterMass', rasterMass)] : []),
      write('diagnostics', output.massDiagnostics),
      write('massBalanced', massBalanced)
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `let transported = totalMass[totalMassOffset];
  let sourceResidual = sourceError[sourceErrorOffset];
  let targetResidual = targetError[targetErrorOffset];
  let rasterIntegral = ${raster ? 'rasterMass[rasterMassOffset]' : 'transported'};
  diagnostics[diagnosticsOffset] = transported;
  diagnostics[diagnosticsOffset + 1u] = sourceResidual;
  diagnostics[diagnosticsOffset + 2u] = targetResidual;
  diagnostics[diagnosticsOffset + 3u] = rasterIntegral;
  let tolerance = parameters[parametersOffset + 1u];
  let balanced = marginalCertified[marginalCertifiedOffset] != 0u &&
    isFiniteValue(transported) && transported > 0.0 &&
    isFiniteValue(sourceResidual) && sourceResidual <= tolerance &&
    isFiniteValue(targetResidual) && targetResidual <= tolerance${
      raster
        ? ` &&
    isFiniteValue(rasterIntegral) && abs(rasterIntegral - transported) <= tolerance &&
    abs(transported - 1.0) <= tolerance`
        : ''
    };
  massBalanced[massBalancedOffset] = u32(balanced);`
  });
  const upstreamComplete = points?.plan.kind === 'dense' ? points.plan.complete : raster?.converged;
  const upstreamInvalid = raster?.invalidCount;
  const upstreamApproximation =
    points?.plan.kind === 'dense' ? points.plan.approximation : undefined;
  kernel('publish-input-status', {
    invocationCount: 1,
    bindings: [
      read('localInvalid', invalid),
      write('invalidCount', status.invalidCount),
      write('approximation', status.approximation),
      ...(upstreamInvalid ? [read('upstreamInvalid', upstreamInvalid)] : []),
      ...(upstreamApproximation ? [read('upstreamApproximation', upstreamApproximation)] : [])
    ],
    body: `let local = localInvalid[localInvalidOffset];
  invalidCount[invalidCountOffset] = local${
    upstreamInvalid ? ' + min(0xffffffffu - local, upstreamInvalid[upstreamInvalidOffset])' : ''
  };
  approximation[approximationOffset] = ${
    raster
      ? '1u'
      : upstreamApproximation
        ? 'u32(upstreamApproximation[upstreamApproximationOffset] != 0u)'
        : '0u'
  };`
  });
  kernel('publish-completeness', {
    invocationCount: 1,
    bindings: [
      read('massBalanced', massBalanced),
      read('localInvalid', invalid),
      read('required', required),
      read('frameValid', frameValid),
      write('complete', status.complete),
      ...(upstreamInvalid ? [read('upstreamInvalid', upstreamInvalid)] : []),
      ...(upstreamComplete ? [read('upstreamComplete', upstreamComplete)] : []),
      ...(quantileChecks ? [read('quantileChecks', quantileChecks)] : [])
    ],
    declarations: 'override CAPACITY: u32;',
    constants: {CAPACITY: atomCapacity},
    body: `complete[completeOffset] = u32(massBalanced[massBalancedOffset] != 0u &&
    frameValid[frameValidOffset] != 0u && localInvalid[localInvalidOffset] == 0u &&
    required[requiredOffset] <= CAPACITY${
      upstreamInvalid ? ' && upstreamInvalid[upstreamInvalidOffset] == 0u' : ''
    }${upstreamComplete ? ' && upstreamComplete[upstreamCompleteOffset] == 1u' : ''}${
      quantileChecks ? ' && quantileChecks[quantileChecksOffset + 1u] == 1u' : ''
    });`
  });
  return nodes;
}
