// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_QUIET_NAN_SEEDED_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatToPointCloudOutput} from './gpu-splat-to-point-cloud';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import type {GPUSplatScene} from './splat-scene';

// Bounds per-point work. At the least efficient cutoff (sigma = 2), the cube
// accepts about 18% of proposals and the chance of exhaustion is below 10^-11.
const MAXIMUM_SAMPLE_ATTEMPTS = 128;

/** Internal node inputs, with all port shapes already validated. */
type SampleNodeProps = {
  id: string;
  scene: GPUSplatScene;
  output: GPUSplatToPointCloudOutput;
  samplesPerSplat: number;
  includeCenters: boolean;
  compact: boolean;
  parameters?: GraphDataView<'uint32'>;
  literalParameters?: Uint32Array;
};

const READ_GAUSSIAN = /* wgsl */ `
  let centreBase = positionsOffset + 3u * row;
  let scaleBase = scalesOffset + 3u * row;
  let rotationBase = rotationsOffset + 4u * row;
  let centre = vec3f(positions[centreBase], positions[centreBase + 1u], positions[centreBase + 2u]);
  let scale = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
  let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
    rotations[rotationBase + 2u], rotations[rotationBase + 3u]);`;

const DRAW_TRUNCATED_NORMAL = /* wgsl */ `
override PHILOX_SAMPLING_PURPOSE: u32;

struct TruncatedNormalDraw {
  normal: vec3f,
  fallback: u32
}

fn drawSplatNormal(row: u32, sampleIndex: u32, seed: u32, sigma: f32) -> TruncatedNormalDraw {
  let sigmaSquared = sigma * sigma;
  let key = vec2u(seed, PHILOX_SAMPLING_PURPOSE);
  for (var attempt = 0u; attempt < ${MAXIMUM_SAMPLE_ATTEMPTS}u; attempt += 1u) {
    let words = philox4x32(vec4u(row, sampleIndex, attempt, 0u), key);
    if (sigma <= 2.0) {
      let unitCube = 2.0 * vec3f(philoxOpenUnitFloat(words.x), philoxOpenUnitFloat(words.y),
        philoxOpenUnitFloat(words.z)) - vec3f(1.0);
      let unitRadiusSquared = dot(unitCube, unitCube);
      if (unitRadiusSquared <= 1.0 &&
          philoxOpenUnitFloat(words.w) <= exp(-0.5 * sigmaSquared * unitRadiusSquared)) {
        return TruncatedNormalDraw(unitCube * sigma, 0u);
      }
    } else {
      let firstRadius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
      let firstAngle = 6.283185307179586 * philoxOpenUnitFloat(words.y);
      let secondRadius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.z)));
      let secondAngle = 6.283185307179586 * philoxOpenUnitFloat(words.w);
      let normal = vec3f(firstRadius * cos(firstAngle), firstRadius * sin(firstAngle),
        secondRadius * cos(secondAngle));
      if (dot(normal, normal) <= sigmaSquared) { return TruncatedNormalDraw(normal, 0u); }
    }
  }
  return TruncatedNormalDraw(vec3f(0.0), 1u);
}
`;

const STORED_SUPPORT_WGSL = /* wgsl */ `
fn isStoredSplatPointInSupport(
  storedPoint: vec3f, centre: vec3f, scale: vec3f, rotation: vec4f, sigma: f32
) -> bool {
  if (all(bitcast<vec3u>(storedPoint) == bitcast<vec3u>(centre))) { return true; }
  // A device can flush subnormal support widths before arithmetic. Only the exact centre is
  // certified in this case. The caller has already validated finite, positive scene scales.
  if (bitcast<u32>(sigma) < 0x00800000u ||
      any(bitcast<vec3u>(scale) < vec3u(0x00800000u))) { return false; }
  let localOffset = transpose(getSplatRotationMatrix(rotation)) * (storedPoint - centre);
  if (!isSplatFinite(localOffset.x) || !isSplatFinite(localOffset.y) ||
      !isSplatFinite(localOffset.z)) { return false; }
  // Divide by both widths without forming scale * sigma or sigma squared, which can underflow.
  let relative = vec3f(
    getScaledQuotient(localOffset.x, scale.x, sigma, 0),
    getScaledQuotient(localOffset.y, scale.y, sigma, 0),
    getScaledQuotient(localOffset.z, scale.z, sigma, 0)
  );
  return isSplatFinite(relative.x) && isSplatFinite(relative.y) && isSplatFinite(relative.z)
    && all(abs(relative) <= vec3f(1.0)) && dot(relative, relative) <= 1.0;
}
`;

/** Declares a fixed or stable compact point sampler from its validated ports. @internal */
export function getSplatToPointCloudNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: SampleNodeProps
): GPUCommandNode<Parameters>[] {
  const {
    id,
    scene,
    output,
    samplesPerSplat,
    includeCenters,
    compact,
    parameters,
    literalParameters
  } = props;
  const {positions, scales, rotations, opacities, mask, colors} = scene;
  const {status} = output;
  const rowCount = positions.length;
  const pointCount = rowCount * samplesPerSplat;
  const capacity = output.positions.length;
  const canDraw = capacity > 0 && samplesPerSplat > Number(includeCenters);
  const pointViews = {
    'output.positions': output.positions,
    'output.sourceRows': output.sourceRows,
    'output.validity': output.validity,
    'output.colors': output.colors,
    'output.weights': output.weights
  };
  const statusViews = Object.entries(status).filter(
    (entry): entry is [string, GraphDataView<'uint32'>] => entry[1] !== undefined
  );
  validateGraphViewsBelongToGraph(id, graph, [
    ...Object.values(scene),
    parameters,
    ...Object.values(pointViews)
  ]);
  validateGraphChunkBindingRanges(graph, id, {
    ...(rowCount > 0 && {
      'scene.positions': positions,
      'scene.scales': scales,
      'scene.rotations': rotations,
      'scene.opacities': opacities,
      'scene.mask': mask,
      parameters
    }),
    ...(capacity > 0 && {...pointViews, 'scene.colors': output.colors ? colors : undefined}),
    ...Object.fromEntries(statusViews.map(([name, view]) => [`output.status.${name}`, view]))
  });
  if (rowCount === 0) {
    return statusViews.map(([name, view]) =>
      createFillNode(graph, {
        id: `${id}-empty-${name}`,
        operation: id,
        view,
        type: 'u32',
        value: name === 'complete' ? '1u' : '0u'
      })
    );
  }
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'row flag scratch',
    rowCount * 4,
    'use a smaller packed scene'
  );
  if (canDraw) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'fallback flag scratch',
      pointCount * 4,
      'reduce samplesPerSplat or the scene row count'
    );
  }
  if (literalParameters) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'packed parameters',
      literalParameters.byteLength,
      'use a device that supports the three parameter words'
    );
  }
  const {parameters: parameterView, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    parameters ?? literalParameters!
  );
  const kept = createTransientView(graph, `${id}-kept`, 'uint32', rowCount);
  const invalid = createTransientView(graph, `${id}-invalid`, 'uint32', rowCount);
  const rowOffsets = compact
    ? createTransientView(graph, `${id}-offsets`, 'uint32', rowCount)
    : undefined;
  const keptCount = compact
    ? undefined
    : createTransientView(graph, `${id}-kept-count`, 'uint32', 1);
  const fallbackFlags = canDraw
    ? createTransientView(graph, `${id}-fallback-flags`, 'uint32', pointCount)
    : undefined;
  const fallback = canDraw ? createTransientView(graph, `${id}-fallback`, 'uint32', 1) : undefined;

  const parameterBinding = getWGSLKernelBinding('parameters', parameterView);
  const gaussianBindings = [
    getWGSLKernelBinding('positions', positions),
    getWGSLKernelBinding('scales', scales),
    getWGSLKernelBinding('rotations', rotations)
  ];
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        ...gaussianBindings,
        getWGSLKernelBinding('opacities', opacities),
        parameterBinding,
        ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
        getWGSLKernelBinding('kept', kept, 'read_write'),
        getWGSLKernelBinding('invalid', invalid, 'read_write')
      ],
      declarations: SPLAT_COVARIANCE_WGSL,
      body: /* wgsl */ `
        let row = index;
        ${
          mask
            ? `if (mask[maskOffset + row] == 0u) {
          kept[keptOffset + row] = 0u;
          invalid[invalidOffset + row] = 0u;
          return;
        }`
            : ''
        }
        ${READ_GAUSSIAN}
        let opacity = opacities[opacitiesOffset + row];
        let rowValid = isSplatRowValid(centre, scale, rotation, opacity);
        kept[keptOffset + row] = u32(rowValid &&
          opacity >= bitcast<f32>(parameters[parametersOffset + 2u]));
        invalid[invalidOffset + row] = u32(!rowValid);`
    }),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: invalid,
      output: status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  if (rowOffsets) {
    nodes.push(
      ...new GPUScan({id: `${id}-scan`, input: kept, output: rowOffsets}).getCommandNodes(graph)
    );
  } else if (keptCount) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-kept-count`,
        input: kept,
        output: keptCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }

  if (capacity > 0) {
    const indexBindings = [
      getWGSLKernelBinding('kept', kept),
      ...(rowOffsets ? [getWGSLKernelBinding('rowOffsets', rowOffsets)] : [])
    ];
    const selectPoint = /* wgsl */ `
      let row = index / ${samplesPerSplat}u;
      let sampleIndex = index % ${samplesPerSplat}u;
      let isKept = kept[keptOffset + row] != 0u;
      ${
        compact
          ? `if (!isKept) { return; }
      let pointIndex = rowOffsets[rowOffsetsOffset + row] * ${samplesPerSplat}u + sampleIndex;
      if (pointIndex >= ${capacity}u) { return; }`
          : 'let pointIndex = index;'
      }`;
    const positionBinding = getWGSLKernelBinding('pointPositions', output.positions, 'read_write');
    const sampleBindings = [
      ...indexBindings,
      ...gaussianBindings,
      parameterBinding,
      positionBinding,
      ...(fallbackFlags ? [getWGSLKernelBinding('fallbackFlags', fallbackFlags, 'read_write')] : [])
    ];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-draw`,
        operation: id,
        variant: compact ? 'compact-draw' : 'fixed-draw',
        // contract-allow: single-invocation one point can try at most MAXIMUM_SAMPLE_ATTEMPTS = 128 Philox proposals.
        invocationCount: pointCount,
        bindings: canDraw
          ? sampleBindings
          : [...indexBindings, gaussianBindings[0], positionBinding],
        declarations:
          GET_QUIET_NAN_SEEDED_WGSL +
          (canDraw ? SPLAT_COVARIANCE_WGSL + PHILOX_WGSL + DRAW_TRUNCATED_NORMAL : ''),
        constants: canDraw ? {PHILOX_SAMPLING_PURPOSE: PHILOX_PURPOSES.splatToPointCloud.id} : {},
        body: /* wgsl */ `
          ${fallbackFlags ? 'fallbackFlags[fallbackFlagsOffset + index] = 0u;' : ''}
          ${selectPoint}
          var point = vec3f(getQuietNaN(index));
          if (isKept) {
            ${
              canDraw
                ? READ_GAUSSIAN
                : `let centreBase = positionsOffset + 3u * row;
            let centre = vec3f(positions[centreBase], positions[centreBase + 1u], positions[centreBase + 2u]);`
            }
            point = centre;
            ${
              canDraw
                ? `let sigma = bitcast<f32>(parameters[parametersOffset + 1u]);
            if (${includeCenters ? 'sampleIndex != 0u && ' : ''}sigma > 0.0) {
              let draw = drawSplatNormal(row, sampleIndex, parameters[parametersOffset], sigma);
              fallbackFlags[fallbackFlagsOffset + index] = draw.fallback;
              if (draw.fallback == 0u) {
                let candidate = centre + getSplatRotationMatrix(rotation) * (scale * draw.normal);
                if (isSplatFinite(candidate.x) && isSplatFinite(candidate.y) && isSplatFinite(candidate.z)) {
                  point = candidate;
                } else {
                  fallbackFlags[fallbackFlagsOffset + index] = 1u;
                }
              }
            }`
                : ''
            }
          }
          let pointBase = pointPositionsOffset + 3u * pointIndex;
          pointPositions[pointBase] = point.x;
          pointPositions[pointBase + 1u] = point.y;
          pointPositions[pointBase + 2u] = point.z;`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-point-attributes`,
        operation: id,
        invocationCount: pointCount,
        bindings: [
          ...indexBindings,
          getWGSLKernelBinding('sourceRows', output.sourceRows, 'read_write'),
          ...(compact ? [] : [getWGSLKernelBinding('validity', output.validity, 'read_write')]),
          ...(output.weights
            ? [
                getWGSLKernelBinding('opacities', opacities),
                getWGSLKernelBinding('weights', output.weights, 'read_write')
              ]
            : []),
          ...(output.colors
            ? [
                getColorBinding('rowColors', colors!, 'read'),
                getColorBinding('pointColors', output.colors, 'read_write')
              ]
            : [])
        ],
        body: /* wgsl */ `
          ${selectPoint}
          sourceRows[sourceRowsOffset + pointIndex] = select(0xffffffffu, row, isKept);
          ${compact ? '' : 'validity[validityOffset + pointIndex] = u32(isKept);'}
          ${
            output.weights
              ? `weights[weightsOffset + pointIndex] = select(
            0.0, opacities[opacitiesOffset + row] / ${samplesPerSplat}.0, isKept);`
              : ''
          }
          ${output.colors ? getColorCopies(output.colors.format === 'unorm8x4' ? 1 : 4) : ''}`
      })
    );
    if (canDraw) {
      // Reading from storage in a separate dispatch checks the rounded point that the caller will
      // see, even if the shader compiler would reassociate (centre + offset) - centre.
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-stored-support`,
          operation: id,
          invocationCount: pointCount,
          bindings: sampleBindings,
          declarations: SPLAT_COVARIANCE_WGSL + SCALED_QUOTIENT_WGSL + STORED_SUPPORT_WGSL,
          body: /* wgsl */ `
            ${selectPoint}
            if (!isKept || fallbackFlags[fallbackFlagsOffset + index] != 0u) { return; }
            ${includeCenters ? 'if (sampleIndex == 0u) { return; }' : ''}
            let sigma = bitcast<f32>(parameters[parametersOffset + 1u]);
            if (sigma <= 0.0) { return; }
            ${READ_GAUSSIAN}
            let pointBase = pointPositionsOffset + 3u * pointIndex;
            let storedPoint = vec3f(pointPositions[pointBase], pointPositions[pointBase + 1u],
              pointPositions[pointBase + 2u]);
            if (!isStoredSplatPointInSupport(storedPoint, centre, scale, rotation, sigma)) {
              pointPositions[pointBase] = centre.x;
              pointPositions[pointBase + 1u] = centre.y;
              pointPositions[pointBase + 2u] = centre.z;
              fallbackFlags[fallbackFlagsOffset + index] = 1u;
            }`
        })
      );
    }
  }
  if (fallbackFlags && fallback) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-approximation`,
        input: fallbackFlags,
        output: fallback,
        operation: 'max'
      }).getCommandNodes(graph)
    );
  }

  const totalRows = rowOffsets
    ? `rowOffsets[rowOffsetsOffset + ${rowCount - 1}u] + kept[keptOffset + ${rowCount - 1}u]`
    : 'keptCount[keptCountOffset]';
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: id,
      invocationCount: 1,
      bindings: [
        ...(rowOffsets
          ? [getWGSLKernelBinding('kept', kept), getWGSLKernelBinding('rowOffsets', rowOffsets)]
          : [getWGSLKernelBinding('keptCount', keptCount!)]),
        ...(fallback ? [getWGSLKernelBinding('fallback', fallback)] : []),
        ...statusViews
          .filter(([name]) => name !== 'invalidCount')
          .map(([name, view]) => getWGSLKernelBinding(name, view, 'read_write'))
      ],
      body: /* wgsl */ `
      let rowTotal = ${totalRows};
      let required = rowTotal * ${samplesPerSplat}u;
      let clipped = required > ${capacity}u;
      let approximated = ${fallback ? 'fallback[fallbackOffset]' : '0u'};
      count[countOffset] = min(required, ${capacity}u);
      requiredCount[requiredCountOffset] = required;
      overflow[overflowOffset] = u32(clipped);
      approximation[approximationOffset] = approximated;
      ${status.complete ? 'complete[completeOffset] = u32(!clipped && approximated == 0u);' : ''}`
    })
  );
  if (rowOffsets && capacity > 0) {
    const pointColors = output.colors;
    const colorWords = pointColors?.format === 'unorm8x4' ? 1 : 4;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-compact-tail`,
        operation: id,
        invocationCount: capacity,
        bindings: [
          getWGSLKernelBinding('kept', kept),
          getWGSLKernelBinding('rowOffsets', rowOffsets),
          getWGSLKernelBinding('validity', output.validity, 'read_write'),
          getWGSLKernelBinding('pointPositions', output.positions, 'read_write'),
          getWGSLKernelBinding('sourceRows', output.sourceRows, 'read_write'),
          ...(output.weights
            ? [getWGSLKernelBinding('weights', output.weights, 'read_write')]
            : []),
          ...(pointColors ? [getColorBinding('pointColors', pointColors, 'read_write')] : [])
        ],
        declarations: GET_QUIET_NAN_SEEDED_WGSL,
        body: /* wgsl */ `
          let rowTotal = ${totalRows};
          let isKept = index < rowTotal * ${samplesPerSplat}u;
          validity[validityOffset + index] = u32(isKept);
          if (isKept) { return; }
          let pointBase = pointPositionsOffset + 3u * index;
          let missing = getQuietNaN(index);
          pointPositions[pointBase] = missing;
          pointPositions[pointBase + 1u] = missing;
          pointPositions[pointBase + 2u] = missing;
          sourceRows[sourceRowsOffset + index] = 0xffffffffu;
          ${output.weights ? 'weights[weightsOffset + index] = 0.0;' : ''}
          ${pointColors ? getPointColorStores(colorWords, () => '0u', 'index') : ''}`
      })
    );
  }
  return nodes;
}

function getColorBinding(
  name: string,
  view: NonNullable<GPUSplatScene['colors']>,
  access: 'read' | 'read_write'
): WGSLKernelBinding {
  // Treat both float32 RGBA and packed unorm8 RGBA as raw words, preserving bit patterns.
  return {name, view, type: 'u32', access};
}

function getColorCopies(wordCount: number): string {
  return (
    `let rowColorBase = rowColorsOffset + ${wordCount}u * row;\n` +
    getPointColorStores(
      wordCount,
      word => `select(0u, rowColors[rowColorBase + ${word}u], isKept)`,
      'pointIndex'
    )
  );
}

function getPointColorStores(
  wordCount: number,
  getWord: (wordIndex: number) => string,
  pointIndex: string
): string {
  return (
    `let pointColorBase = pointColorsOffset + ${wordCount}u * ${pointIndex};\n` +
    Array.from(
      {length: wordCount},
      (_, word) => `pointColors[pointColorBase + ${word}u] = ${getWord(word)};`
    ).join('\n')
  );
}
