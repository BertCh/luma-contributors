// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT,
  GPU_NEIGHBORHOOD_STATUS_TRUNCATED
} from '../../analysis-core/contracts/neighborhoods';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_DENSITY_FLAGS} from './gpu-splat-density';
import type {GPUSplatOutlierDetectionProps} from './gpu-splat-outlier-detection';
import {SPLAT_SHAPE_FLAG_WGSL} from './gpu-splat-shape-statistics-numerics';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {SPLAT_DENSITY_WGSL} from './splat-density-wgsl';

/** ISOLATED reason bit: the radius query has too few eligible neighbors. */
export const GPU_SPLAT_OUTLIER_REASON_ISOLATED = 1;
/** SPARSE reason bit: mean nearest-neighbor distance is above the population threshold. */
export const GPU_SPLAT_OUTLIER_REASON_SPARSE = 2;
/** UNSUPPORTED reason bit: the surrounding field at this center is below its threshold. */
export const GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED = 4;
/** OVERSIZED reason bit: the largest scale exceeds an absolute or neighbor-relative limit. */
export const GPU_SPLAT_OUTLIER_REASON_OVERSIZED = 8;
/** FAINT reason bit: opacity is below its threshold. */
export const GPU_SPLAT_OUTLIER_REASON_FAINT = 16;
/** NEEDLE reason bit: the middle scale divided by the largest scale is below its threshold. */
export const GPU_SPLAT_OUTLIER_REASON_NEEDLE = 32;
/** NO_OVERLAP reason bit: the largest listed Bhattacharyya coefficient is below the threshold. */
export const GPU_SPLAT_OUTLIER_REASON_NO_OVERLAP = 64;
/** Row status bit: the producer or the input count reported a truncated list. */
export const GPU_SPLAT_OUTLIER_STATUS_TRUNCATED = 1;
/** Row status bit: the producer reported an invalid query or incomplete coverage. */
export const GPU_SPLAT_OUTLIER_STATUS_INCOMPLETE_NEIGHBORHOOD = 2;
/** Row status bit: the supplied field value or its producer evidence is unusable. */
export const GPU_SPLAT_OUTLIER_STATUS_FIELD_UNAVAILABLE = 4;
/** Row status bit: a required distance is missing or unrepresentable. */
export const GPU_SPLAT_OUTLIER_STATUS_DISTANCE_UNAVAILABLE = 8;
/** Row status bit: the supplied maximum overlap is outside [0, 1] or is nonfinite. */
export const GPU_SPLAT_OUTLIER_STATUS_OVERLAP_UNAVAILABLE = 16;

const VALID_ROW = 128;
const DISTANCE_UNAVAILABLE = 256;
const FIELD_UNAVAILABLE = 512;
const OVERLAP_UNAVAILABLE = 1024;
const UNAVAILABLE_REFERENCE = 0xfffffffe;
const UNUSABLE_FIELD_BITS =
  GPU_SPLAT_DENSITY_FLAGS.INVALID |
  GPU_SPLAT_DENSITY_FLAGS.MASKED |
  GPU_SPLAT_DENSITY_FLAGS.TRUNCATED |
  GPU_SPLAT_DENSITY_FLAGS.INVALID_PARAMETERS |
  GPU_SPLAT_DENSITY_FLAGS.NEIGHBORHOOD_INCOMPLETE;
const PARAMETER_WORDS = {
  minimumNeighbors: 0,
  neighborCount: 1,
  multiplier: 2,
  minimumFieldDensity: 3,
  maximumScale: 4,
  scaleMultiplier: 5,
  minimumOpacity: 6,
  minimumAxisRatio: 7
} as const;

const READ_SCENE_WGSL = /* wgsl */ `
fn getPosition(row: u32) -> vec3f {
  let address = positionsOffset + row * 3u;
  return vec3f(positions[address], positions[address + 1u], positions[address + 2u]);
}
`;
const READ_SHAPE_WGSL = /* wgsl */ `
fn getScale(row: u32) -> vec3f {
  let address = scalesOffset + row * 3u;
  return vec3f(scales[address], scales[address + 1u], scales[address + 2u]);
}
fn getRotation(row: u32) -> vec4f {
  let address = rotationsOffset + row * 4u;
  return vec4f(rotations[address], rotations[address + 1u], rotations[address + 2u],
    rotations[address + 3u]);
}
`;

const DISTANCE_GAP_WGSL = /* wgsl */ `
fn getScaledSmallSquare(word: u32) -> f32 {
  if (word < 0x00800000u) { return f32(word) * 0x1p-125f; }
  return bitcast<f32>(word) * 0x1p24f;
}

fn getDistanceGap(distanceWord: u32, referenceWord: u32) -> f32 {
  if (distanceWord <= referenceWord) { return 0.0; }
  let divisor = getSplatDensityDistance(distanceWord) + getSplatDensityDistance(referenceWord);
  // Recover small gaps from the squares, even when both rounded roots are the same.
  // The larger square is positive, so its decoded root and both divisors are normal.
  if (distanceWord < 0x0d000000u) {
    return (getScaledSmallSquare(distanceWord) - getScaledSmallSquare(referenceWord)) /
      (divisor * 0x1p24f);
  }
  return (bitcast<f32>(distanceWord) - bitcast<f32>(referenceWord)) / divisor;
}
`;

/** @internal Declares one bounded neighbor walk per active evidence route and fixed-tree reductions. */
export function getSplatOutlierNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSplatOutlierDetectionProps,
  literals?: Float32Array,
  overlapDefaults?: Float32Array
): GPUCommandNode<Parameters>[] {
  const {
    scene,
    neighbors,
    output,
    criteria,
    parameters: parameterView,
    fieldDensities,
    density: densityPort,
    maximumOverlaps,
    overlapParameters
  } = props;
  const rowCount = scene.positions.length;
  if (!rowCount) {
    return Object.entries(output.status).map(([name, view]) =>
      createFillNode(graph, {
        id: `${id}-clear-${name}`,
        operation: id,
        view,
        type: 'u32',
        value: '0u'
      })
    );
  }
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'outlier row scratch',
    rowCount * 8,
    'use a smaller packed scene'
  );
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const scratch = <Format extends 'float32' | 'uint32x2' | 'uint32'>(
    name: string,
    format: Format,
    length = rowCount
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const useParameters =
    criteria.isolated ||
    criteria.sparse ||
    criteria.unsupported ||
    criteria.oversized ||
    criteria.faint ||
    criteria.needle;
  const ownedParameterBytes = Math.max(
    useParameters ? (literals?.byteLength ?? 0) : 0,
    overlapDefaults?.byteLength ?? 0
  );
  if (ownedParameterBytes) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'outlier parameters',
      ownedParameterBytes,
      'provide a device with storage bindings for outlier parameters'
    );
  }
  const initialParameters = useParameters
    ? createSpatialStatisticsParameterNodes(graph, `${id}-parameters`, parameterView ?? literals!)
    : undefined;
  const initialOverlap = criteria.noOverlap
    ? createSpatialStatisticsParameterNodes(
        graph,
        `${id}-overlap-parameters`,
        overlapParameters ?? overlapDefaults!
      )
    : undefined;
  const parameters = initialParameters?.parameters;
  const parameter = (name: keyof typeof PARAMETER_WORDS) =>
    `parameters[parametersOffset + ${PARAMETER_WORDS[name]}u]`;
  const parameterBindings = parameters ? [read('parameters', parameters)] : [];
  const rowEvidence = scratch('row-evidence', 'uint32');
  const neighborhood = scratch('neighborhood', 'uint32x2');
  const neighborEvidence = scratch('neighbor-evidence', 'uint32');
  const invalidFlags = scratch('invalid-flags', 'uint32');
  const flagged = scratch('flagged', 'uint32');
  const lossFlags = scratch('loss-flags', 'uint32');
  const distanceParts =
    criteria.sparse || criteria.oversized ? scratch('distance-parts', 'uint32x2') : undefined;
  const suppliedField = densityPort?.fieldDensities ?? fieldDensities;
  const density = criteria.unsupported
    ? (suppliedField ?? scratch('density', 'float32'))
    : undefined;
  const sceneBindings = [
    read('positions', scene.positions),
    read('scales', scene.scales),
    read('rotations', scene.rotations),
    read('opacities', scene.opacities)
  ];

  const nodes = [
    ...(initialParameters?.nodes ?? []),
    ...(initialOverlap?.nodes ?? []),
    createWGSLKernelNode(graph, {
      id: `${id}-scene-evidence`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        ...sceneBindings,
        ...(scene.mask ? [read('mask', scene.mask)] : []),
        ...(criteria.oversized || criteria.faint || criteria.needle ? parameterBindings : []),
        write('rowEvidence', rowEvidence),
        write('invalidFlags', invalidFlags)
      ],
      declarations:
        SPLAT_COVARIANCE_WGSL +
        READ_SCENE_WGSL +
        READ_SHAPE_WGSL +
        (criteria.needle ? SPLAT_SHAPE_FLAG_WGSL : ''),
      body: /* wgsl */ `
        rowEvidence[rowEvidenceOffset + index] = 0u;
        invalidFlags[invalidFlagsOffset + index] = 0u;
        ${scene.mask ? 'if (mask[maskOffset + index] == 0u) { return; }' : ''}
        let scale = getScale(index);
        let opacity = opacities[opacitiesOffset + index];
        if (!isSplatRowValid(getPosition(index), scale, getRotation(index), opacity)) {
          invalidFlags[invalidFlagsOffset + index] = 1u;
          return;
        }
        var evidence = ${VALID_ROW}u;
        ${
          criteria.needle || criteria.oversized
            ? `
          let scaleWords = bitcast<vec3u>(scale);
          let largest = max(max(scaleWords.x, scaleWords.y), scaleWords.z);
        `
            : ''
        }
        ${
          criteria.oversized
            ? `
          let maximumScale = ${parameter('maximumScale')};
          if (bitcast<f32>(largest) > maximumScale) { evidence |= ${GPU_SPLAT_OUTLIER_REASON_OVERSIZED}u; }
        `
            : ''
        }
        ${
          criteria.faint
            ? `
          // Compare the stored words to preserve subnormals and treat either signed zero as zero.
          let opacityWord = bitcast<u32>(opacity) & 0x7fffffffu;
          let minimumOpacityWord = bitcast<u32>(${parameter('minimumOpacity')}) & 0x7fffffffu;
          if (opacityWord < minimumOpacityWord) { evidence |= ${GPU_SPLAT_OUTLIER_REASON_FAINT}u; }
        `
            : ''
        }
        ${
          criteria.needle
            ? `
          let minimumAxisRatio = ${parameter('minimumAxisRatio')};
          let middle = max(min(scaleWords.x, scaleWords.y), min(max(scaleWords.x, scaleWords.y), scaleWords.z));
          if (isSplatNeedle(middle, largest, minimumAxisRatio)) { evidence |= ${GPU_SPLAT_OUTLIER_REASON_NEEDLE}u; }
        `
            : ''
        }
        rowEvidence[rowEvidenceOffset + index] = evidence;
      `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-neighborhood-status`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        read('counts', neighbors.counts),
        ...(neighbors.status ? [read('inputStatus', neighbors.status)] : []),
        write('neighborhood', neighborhood)
      ],
      body: /* wgsl */ `
        let status = ${neighbors.status ? 'inputStatus[inputStatusOffset + index]' : '0u'};
        let found = counts[countsOffset + index];
        let truncated = found > ${neighbors.capacity}u ||
          (status & ${GPU_NEIGHBORHOOD_STATUS_TRUNCATED}u) != 0u;
        let incomplete = (status & ${GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT}u) != 0u;
        let flags = select(0u, ${GPU_SPLAT_OUTLIER_STATUS_TRUNCATED}u, truncated) |
          select(0u, ${GPU_SPLAT_OUTLIER_STATUS_INCOMPLETE_NEIGHBORHOOD}u, incomplete);
        let address = neighborhoodOffset + index * 2u;
        neighborhood[address] = found;
        neighborhood[address + 1u] = flags;
      `
    })
  ];

  if (criteria.isolated || distanceParts) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-neighbor-evidence`,
        operation: id,
        // contract-allow: single-invocation Each query serially scans its own nearest-first slots, bounded by GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64.
        invocationCount: rowCount,
        bindings: [
          read('rowEvidence', rowEvidence),
          read('neighborhood', neighborhood),
          read('indices', neighbors.indices),
          ...(distanceParts
            ? [
                read('squaredDistances', neighbors.squaredDistances!),
                read('positions', scene.positions)
              ]
            : []),
          ...parameterBindings,
          write('neighborEvidence', neighborEvidence),
          ...(distanceParts ? [write('distanceParts', distanceParts)] : [])
        ],
        declarations: distanceParts
          ? SPLAT_COVARIANCE_WGSL + SPLAT_DENSITY_WGSL + DISTANCE_GAP_WGSL + READ_SCENE_WGSL
          : '',
        body: /* wgsl */ `
        neighborEvidence[neighborEvidenceOffset + index] = 0u;
        ${
          distanceParts
            ? `
          let distanceAddress = distancePartsOffset + index * 2u;
          distanceParts[distanceAddress] = 0xffffffffu;
          distanceParts[distanceAddress + 1u] = 0u;
        `
            : ''
        }
        if ((rowEvidence[rowEvidenceOffset + index] & ${VALID_ROW}u) == 0u) { return; }
        let address = neighborhoodOffset + index * 2u;
        let flags = neighborhood[address + 1u];
        if ((flags & ${GPU_SPLAT_OUTLIER_STATUS_INCOMPLETE_NEIGHBORHOOD}u) != 0u) {
          ${distanceParts ? `distanceParts[distanceAddress] = ${UNAVAILABLE_REFERENCE}u;` : ''}
          return;
        }
        let found = neighborhood[address];
        let retained = min(found, ${neighbors.capacity}u);
        let truncated = (flags & ${GPU_SPLAT_OUTLIER_STATUS_TRUNCATED}u) != 0u;
        ${criteria.isolated ? 'var eligibleCount = 0u;' : ''}
        ${
          distanceParts
            ? `
          let nearestCount = max(1u, u32(${parameter('neighborCount')}));
          var usableCount = 0u;
          var reference = 0u;
          var offsetSum = 0.0;
          var unusableDistance = false;
          let queryCenter = getPosition(index);
        `
            : ''
        }
        for (var slot = 0u; slot < retained${distanceParts && !criteria.isolated ? ' && usableCount < nearestCount' : ''}; slot++) {
          let address = index * ${neighbors.capacity}u + slot;
          let neighbor = indices[indicesOffset + address];
          if (neighbor >= ${rowCount}u || neighbor == index) { continue; }
          if ((rowEvidence[rowEvidenceOffset + neighbor] & ${VALID_ROW}u) == 0u) { continue; }
          ${criteria.isolated ? 'eligibleCount += 1u;' : ''}
          ${
            distanceParts
              ? `
            if (usableCount < nearestCount) {
              let distanceWord = bitcast<u32>(squaredDistances[squaredDistancesOffset + address]);
              if (distanceWord < 0x7f800000u || distanceWord == 0x80000000u) {
                let square = distanceWord & 0x7fffffffu;
                if (usableCount == 0u) {
                  reference = square;
                } else if (square < reference) {
                  // The refined ordering and the rounded squared-distance ordering can differ.
                  offsetSum += f32(usableCount) * getDistanceGap(reference, square);
                  reference = square;
                }
                offsetSum += getDistanceGap(square, reference);
                if (square == 0u) {
                  let center = getPosition(neighbor);
                  let distance = getSplatDensityNeighborDistance(square, queryCenter, center);
                  if (distance == 0.0 && !areSplatDensityCentersCoincident(queryCenter, center)) {
                    unusableDistance = true;
                  }
                  offsetSum += distance;
                }
                usableCount += 1u;
              } else {
                unusableDistance = true;
              }
            }
          `
              : ''
          }
        }
        ${
          criteria.isolated
            ? `
          let minimumNeighbors = ${parameter('minimumNeighbors')};
          let omittedCount = found - retained;
          // When only the producer truncation bit is available, the missing count is unknown.
          if ((!truncated || omittedCount > 0u) && eligibleCount + omittedCount < u32(minimumNeighbors)) {
            neighborEvidence[neighborEvidenceOffset + index] = ${GPU_SPLAT_OUTLIER_REASON_ISOLATED}u;
          }
        `
            : ''
        }
        ${
          distanceParts
            ? `
          if (unusableDistance || (truncated && usableCount < nearestCount)) {
            distanceParts[distanceAddress] = ${UNAVAILABLE_REFERENCE}u;
            if (unusableDistance) {
              neighborEvidence[neighborEvidenceOffset + index] |= ${DISTANCE_UNAVAILABLE}u;
            }
          } else if (usableCount > 0u) {
            distanceParts[distanceAddress] = reference;
            distanceParts[distanceAddress + 1u] = bitcast<u32>(offsetSum / f32(usableCount));
          }
        `
            : ''
        }
      `
      })
    );
  } else {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-neighbor-evidence`,
        operation: id,
        view: neighborEvidence,
        type: 'u32',
        value: '0u'
      })
    );
  }

  if (distanceParts && criteria.oversized) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-relative-scale`,
        operation: id,
        invocationCount: rowCount,
        bindings: [
          read('distanceParts', distanceParts),
          read('scales', scene.scales),
          ...parameterBindings,
          write('neighborEvidence', neighborEvidence)
        ],
        declarations: SPLAT_COVARIANCE_WGSL + SPLAT_DENSITY_WGSL,
        body: /* wgsl */ `
        let distanceAddress = distancePartsOffset + index * 2u;
        let reference = distanceParts[distanceAddress];
        if (reference >= ${UNAVAILABLE_REFERENCE}u) { return; }
        let meanDistance = getSplatDensityDistance(reference) + bitcast<f32>(distanceParts[distanceAddress + 1u]);
        let scaleMultiplier = ${parameter('scaleMultiplier')};
        let address = scalesOffset + index * 3u;
        let largest = max(max(scales[address], scales[address + 1u]), scales[address + 2u]);
        let relativeLimit = scaleMultiplier * meanDistance;
        if (isSplatFinite(relativeLimit) && largest > relativeLimit) {
          neighborEvidence[neighborEvidenceOffset + index] |= ${GPU_SPLAT_OUTLIER_REASON_OVERSIZED}u;
        }
      `
      })
    );
  }

  if (density && !suppliedField) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-surrounding-field`,
        operation: id,
        // contract-allow: single-invocation Each query serially visits its own listed Gaussians, bounded by GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64.
        invocationCount: rowCount,
        bindings: [
          ...sceneBindings,
          read('rowEvidence', rowEvidence),
          read('indices', neighbors.indices),
          read('counts', neighbors.counts),
          write('density', density)
        ],
        declarations:
          SPLAT_COVARIANCE_WGSL + READ_SCENE_WGSL + READ_SHAPE_WGSL + SPLAT_DENSITY_WGSL,
        body: /* wgsl */ `
        density[densityOffset + index] = 0.0;
        if ((rowEvidence[rowEvidenceOffset + index] & ${VALID_ROW}u) == 0u) { return; }
        let position = getPosition(index);
        let retained = min(counts[countsOffset + index], ${neighbors.capacity}u);
        var field = vec2f(0.0);
        for (var slot = 0u; slot < retained; slot++) {
          let neighbor = indices[indicesOffset + index * ${neighbors.capacity}u + slot];
          if (neighbor >= ${rowCount}u || neighbor == index) { continue; }
          if ((rowEvidence[rowEvidenceOffset + neighbor] & ${VALID_ROW}u) == 0u) { continue; }
          let squaredOffset = getSplatDensitySquaredOffset(
            position, getPosition(neighbor), getScale(neighbor), getRotation(neighbor));
          let contribution = opacities[opacitiesOffset + neighbor] * exp(-0.5 * squaredOffset);
          field = addSplatDensityWide(field, vec2f(contribution, 0.0));
        }
        density[densityOffset + index] = field.x + field.y;
      `
      })
    );
  }

  if (distanceParts && criteria.sparse) {
    nodes.push(
      ...getSparseNodes(graph, {
        id,
        distanceParts,
        neighborEvidence,
        scores: output.scores,
        parameters,
        multiplier: parameter('multiplier')
      })
    );
  } else {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-scores`,
        operation: id,
        view: output.scores,
        type: 'f32',
        value: '0.0'
      })
    );
  }
  if (density) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-field-evidence`,
        operation: id,
        invocationCount: rowCount,
        bindings: [
          read('rowEvidence', rowEvidence),
          read('neighborhood', neighborhood),
          read('density', density),
          ...(densityPort ? [read('densityStatus', densityPort.rowStatus)] : []),
          ...parameterBindings,
          write('neighborEvidence', neighborEvidence)
        ],
        declarations: SPLAT_COVARIANCE_WGSL,
        body: /* wgsl */ `
          if ((rowEvidence[rowEvidenceOffset + index] & ${VALID_ROW}u) == 0u) { return; }
          let field = density[densityOffset + index];
          let unusableField = !isSplatFinite(field) || field < 0.0
            ${densityPort ? `|| (densityStatus[densityStatusOffset + index] & ${UNUSABLE_FIELD_BITS}u) != 0u` : ''};
          if (unusableField) {
            neighborEvidence[neighborEvidenceOffset + index] |= ${FIELD_UNAVAILABLE}u;
            return;
          }
          let minimumFieldDensity = ${parameter('minimumFieldDensity')};
          if (neighborhood[neighborhoodOffset + index * 2u + 1u] == 0u && field < minimumFieldDensity) {
            neighborEvidence[neighborEvidenceOffset + index] |= ${GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED}u;
          }
        `
      })
    );
  }
  if (initialOverlap && maximumOverlaps) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-overlap-evidence`,
        operation: id,
        invocationCount: rowCount,
        bindings: [
          read('rowEvidence', rowEvidence),
          read('neighborhood', neighborhood),
          read('maximumOverlaps', maximumOverlaps),
          read('overlapParameters', initialOverlap.parameters),
          write('neighborEvidence', neighborEvidence)
        ],
        declarations: SPLAT_COVARIANCE_WGSL,
        body: /* wgsl */ `
        if ((rowEvidence[rowEvidenceOffset + index] & ${VALID_ROW}u) == 0u ||
            neighborhood[neighborhoodOffset + index * 2u + 1u] != 0u) { return; }
        let overlap = maximumOverlaps[maximumOverlapsOffset + index];
        let minimumOverlap = overlapParameters[overlapParametersOffset];
        if (!isSplatFinite(overlap) || overlap < 0.0 || overlap > 1.0) {
          neighborEvidence[neighborEvidenceOffset + index] |= ${OVERLAP_UNAVAILABLE}u;
        } else if (overlap < minimumOverlap) {
          neighborEvidence[neighborEvidenceOffset + index] |= ${GPU_SPLAT_OUTLIER_REASON_NO_OVERLAP}u;
        }
      `
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        read('rowEvidence', rowEvidence),
        read('neighborEvidence', neighborEvidence),
        read('neighborhood', neighborhood),
        write('reasons', output.reasons),
        write('mask', output.mask),
        write('rowStatus', output.rowStatus),
        write('lossFlags', lossFlags),
        write('flagged', flagged)
      ],
      body: /* wgsl */ `
        let base = rowEvidence[rowEvidenceOffset + index];
        let nearby = neighborEvidence[neighborEvidenceOffset + index];
        let valid = (base & ${VALID_ROW}u) != 0u;
        let reason = (base | nearby) & ${VALID_ROW - 1}u;
        let status = neighborhood[neighborhoodOffset + index * 2u + 1u] |
          select(0u, ${GPU_SPLAT_OUTLIER_STATUS_FIELD_UNAVAILABLE}u, (nearby & ${FIELD_UNAVAILABLE}u) != 0u) |
          select(0u, ${GPU_SPLAT_OUTLIER_STATUS_DISTANCE_UNAVAILABLE}u, (nearby & ${DISTANCE_UNAVAILABLE}u) != 0u) |
          select(0u, ${GPU_SPLAT_OUTLIER_STATUS_OVERLAP_UNAVAILABLE}u, (nearby & ${OVERLAP_UNAVAILABLE}u) != 0u);
        reasons[reasonsOffset + index] = reason;
        mask[maskOffset + index] = u32(valid && reason == 0u);
        flagged[flaggedOffset + index] = u32(reason != 0u);
        rowStatus[rowStatusOffset + index] = status;
        lossFlags[lossFlagsOffset + index] = u32(status != 0u);
      `
    }),
    ...new GPUReduction({
      id: `${id}-flagged-count`,
      input: flagged,
      output: output.status.flaggedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: invalidFlags,
      output: output.status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-candidate-overflow`,
      input: lossFlags,
      output: output.status.candidateOverflow,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  return nodes;
}

function getSparseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    distanceParts,
    neighborEvidence,
    scores,
    parameters,
    multiplier
  }: {
    id: string;
    distanceParts: GraphDataView<'uint32x2'>;
    neighborEvidence: GraphDataView<'uint32'>;
    scores: GraphDataView<'float32'>;
    parameters?: GraphDataView<'float32'>;
    multiplier: string;
  }
): readonly GPUCommandNode<Parameters>[] {
  const rowCount = distanceParts.length;
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const originCandidates = createTransientView(graph, `${id}-distance-origins`, 'uint32', rowCount);
  const origin = createTransientView(graph, `${id}-distance-origin`, 'uint32', 1);
  const distanceLossFlags = createTransientView(
    graph,
    `${id}-distance-loss-flags`,
    'uint32',
    rowCount
  );
  const distanceLoss = createTransientView(graph, `${id}-distance-loss`, 'uint32', 1);
  const meanDistances = createTransientView(graph, `${id}-distance-means`, 'float32', rowCount);
  const valid = createTransientView(graph, `${id}-valid-distances`, 'uint32', rowCount);
  const count = createTransientView(graph, `${id}-distance-count`, 'uint32', 1);
  const extent = createTransientView(graph, `${id}-distance-extent`, 'float32', 2);
  const terms = createTransientView(graph, `${id}-moment-terms`, 'float32', rowCount);
  const mean = createTransientView(graph, `${id}-distance-mean`, 'float32', 1);
  const variance = createTransientView(graph, `${id}-distance-variance`, 'float32', 1);
  const sum = (name: string, output: GraphDataView<'float32'>) =>
    new GPUReduction({id: `${id}-${name}`, input: terms, output, operation: 'sum'}).getCommandNodes(
      graph
    );
  // Center row means before rounding them to a scalar. Then center on the smallest row mean
  // and scale by the range, preserving zero spread exactly and keeping samples in [0, 1].
  const normalizedDistance = /* wgsl */ `
    let distance = meanDistances[meanDistancesOffset + index];
    let smallest = extent[extentOffset];
    let range = extent[extentOffset + 1u] - smallest;
    if (distance < 0.0 || !(range > 0.0)) { return; }
    let normalized = (distance - smallest) / range;
  `;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-distance-origins`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        read('distanceParts', distanceParts),
        write('originCandidates', originCandidates),
        write('distanceLossFlags', distanceLossFlags)
      ],
      body: /* wgsl */ `
        let reference = distanceParts[distancePartsOffset + index * 2u];
        originCandidates[originCandidatesOffset + index] = reference;
        distanceLossFlags[distanceLossFlagsOffset + index] = u32(reference == ${UNAVAILABLE_REFERENCE}u);
      `
    }),
    ...new GPUReduction({
      id: `${id}-distance-origin`,
      input: originCandidates,
      output: origin,
      operation: 'min'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-distance-loss`,
      input: distanceLossFlags,
      output: distanceLoss,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-distance-means`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        read('distanceParts', distanceParts),
        read('origin', origin),
        write('meanDistances', meanDistances),
        write('valid', valid)
      ],
      declarations: SPLAT_COVARIANCE_WGSL + SPLAT_DENSITY_WGSL + DISTANCE_GAP_WGSL,
      body: /* wgsl */ `
        let address = distancePartsOffset + index * 2u;
        let reference = distanceParts[address];
        meanDistances[meanDistancesOffset + index] = -1.0;
        valid[validOffset + index] = u32(reference < ${UNAVAILABLE_REFERENCE}u);
        if (reference < ${UNAVAILABLE_REFERENCE}u) {
          let centeredReference = getDistanceGap(reference, origin[originOffset]);
          meanDistances[meanDistancesOffset + index] = centeredReference + bitcast<f32>(distanceParts[address + 1u]);
        }
      `
    }),
    ...new GPUReduction({
      id: `${id}-distance-support`,
      input: valid,
      output: count,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-distance-range`,
      input: meanDistances,
      mask: valid,
      output: extent,
      operation: 'extent'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-mean-terms`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        read('meanDistances', meanDistances),
        read('extent', extent),
        read('count', count),
        write('terms', terms)
      ],
      body: /* wgsl */ `
        terms[termsOffset + index] = 0.0;
        ${normalizedDistance}
        terms[termsOffset + index] = normalized / f32(max(count[countOffset], 1u));
      `
    }),
    ...sum('mean', mean),
    createWGSLKernelNode(graph, {
      id: `${id}-variance-terms`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        read('meanDistances', meanDistances),
        read('extent', extent),
        read('count', count),
        read('mean', mean),
        write('terms', terms)
      ],
      body: /* wgsl */ `
        terms[termsOffset + index] = 0.0;
        ${normalizedDistance}
        let difference = normalized - mean[meanOffset];
        terms[termsOffset + index] = (difference * difference) / f32(max(count[countOffset], 1u));
      `
    }),
    ...sum('variance', variance),
    createWGSLKernelNode(graph, {
      id: `${id}-sparse-score`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        read('meanDistances', meanDistances),
        read('extent', extent),
        read('mean', mean),
        read('variance', variance),
        read('distanceLoss', distanceLoss),
        ...(parameters ? [read('parameters', parameters)] : []),
        write('neighborEvidence', neighborEvidence),
        write('scores', scores)
      ],
      body: /* wgsl */ `
        scores[scoresOffset + index] = 0.0;
        ${normalizedDistance}
        let deviation = sqrt(max(variance[varianceOffset], 0.0));
        if (!(deviation > 0.0)) { return; }
        let difference = normalized - mean[meanOffset];
        scores[scoresOffset + index] = difference / deviation;
        let multiplier = ${multiplier};
        if (distanceLoss[distanceLossOffset] == 0u && difference > multiplier * deviation) {
          neighborEvidence[neighborEvidenceOffset + index] |= ${GPU_SPLAT_OUTLIER_REASON_SPARSE}u;
        }
      `
    })
  ];
}
