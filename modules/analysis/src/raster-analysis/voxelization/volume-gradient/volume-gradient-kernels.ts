// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUFiniteDifference3D,
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUFiniteDifference3DPlanProps,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUVolumeGradientBoundary, GPUVolumeGradientOutput} from './gpu-volume-gradient';
import {
  VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS,
  type GPUVolumeGradientGrid
} from './volume-gradient-parameters';

type VolumeDimensions = GPUVolumeGradientGrid['dimensions'];

type VolumeGradientNodeProps = {
  id: string;
  dimensions: VolumeDimensions;
  differenceDimensions: VolumeDimensions | undefined;
  sampleCount: number;
  boundary: GPUVolumeGradientBoundary;
  spacing: GraphDataView<'float32'> | Float32Array;
  values: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'> | undefined;
  output: GPUVolumeGradientOutput;
};

const OPERATION = 'GPUVolumeGradient';

const VOLUME_INDEX_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;

fn getVolumeDimensions() -> vec3u {
  return vec3u(WIDTH, HEIGHT, DEPTH);
}

fn getVolumeCoordinate(row: u32, dimensions: vec3u) -> vec3u {
  return vec3u(row % dimensions.x, (row / dimensions.x) % dimensions.y,
    row / (dimensions.x * dimensions.y));
}

fn getVolumeRow(coordinate: vec3u, dimensions: vec3u) -> u32 {
  return coordinate.x + dimensions.x * (coordinate.y + dimensions.y * coordinate.z);
}
`;

const DIFFERENCE_DIMENSIONS_WGSL = /* wgsl */ `
override DIFFERENCE_WIDTH: u32;
override DIFFERENCE_HEIGHT: u32;
override DIFFERENCE_DEPTH: u32;

fn getDifferenceDimensions() -> vec3u {
  return vec3u(DIFFERENCE_WIDTH, DIFFERENCE_HEIGHT, DIFFERENCE_DEPTH);
}
`;

const VALID_GRADIENT_WGSL = /* wgsl */ `
override PERIODIC: u32;

fn isValidSpacing(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  return bits >= 0x00800000u && bits < 0x7f800000u;
}

fn getAxisGradient(row: u32, position: u32, extent: u32, stride: u32,
  centerValue: f32, axisSpacing: f32, unitDifference: f32) -> f32 {
  if (extent == 1u) { return 0.0; }
  let lineStart = row - position * stride;
  var firstPosition: u32;
  var secondPosition: u32;
  // Edge stencils address the nearer and farther inward samples. The coefficient on their
  // difference is signed according to the increasing coordinate direction.
  var direction = 0.0;
  if (PERIODIC != 0u) {
    firstPosition = (position + extent - 1u) % extent;
    secondPosition = (position + 1u) % extent;
  } else if (extent == 2u) {
    firstPosition = 0u;
    secondPosition = 1u;
  } else if (position == 0u) {
    firstPosition = 1u;
    secondPosition = 2u;
    direction = 1.0;
  } else if (position + 1u == extent) {
    firstPosition = position - 1u;
    secondPosition = position - 2u;
    direction = -1.0;
  } else {
    firstPosition = position - 1u;
    secondPosition = position + 1u;
  }

  let firstRow = lineStart + firstPosition * stride;
  let secondRow = lineStart + secondPosition * stride;
  let firstValue = field[fieldOffset + firstRow];
  let secondValue = field[fieldOffset + secondRow];
  if (!isUsableVolumeValue(firstRow, firstValue) || !isUsableVolumeValue(secondRow, secondValue)) {
    return getNaN();
  }
  if (direction != 0.0) {
    // Center each sample before weighting so a constant field has zero derivative at the edge.
    let inwardDifference = 2.0 * (firstValue - centerValue) - 0.5 * (secondValue - centerValue);
    return (direction * inwardDifference) / axisSpacing;
  }
  if (extent >= ${VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS}u) {
    if (!isFiniteValue(unitDifference)) { return getNaN(); }
    return unitDifference / axisSpacing;
  }
  if (firstPosition == secondPosition) { return 0.0; }
  if (PERIODIC == 0u && extent == 2u) { return (secondValue - firstValue) / axisSpacing; }
  return (0.5 * (secondValue - firstValue)) / axisSpacing;
}
`;

/** @internal The gradient pass works in sample-index units so spacing can change on replay. */
export function getVolumeGradientDifferencePlan(
  [width, height, depth]: VolumeDimensions,
  boundary: GPUVolumeGradientBoundary
): GPUFiniteDifference3DPlanProps {
  return {width, height, depth, operator: 'gradient', boundary, spacing: [1, 1, 1]};
}

/** @internal */
export function getVolumeGradientNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: VolumeGradientNodeProps
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    dimensions,
    differenceDimensions,
    sampleCount,
    boundary,
    spacing,
    values,
    validity,
    output
  } = props;
  const {nodes, parameters} = declareVolumeGradientResource(`${id}-spacing`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, spacing)
  );
  const [width, height, depth] = dimensions;
  const gridConstants = {WIDTH: width, HEIGHT: height, DEPTH: depth};
  let unitGradient: GraphDataView<'float32x4'> | undefined;
  let differenceConstants: Record<string, number> = {};
  if (differenceDimensions) {
    const [differenceWidth, differenceHeight, differenceDepth] = differenceDimensions;
    differenceConstants = {
      DIFFERENCE_WIDTH: differenceWidth,
      DIFFERENCE_HEIGHT: differenceHeight,
      DIFFERENCE_DEPTH: differenceDepth
    };
    const differenceCount = differenceWidth * differenceHeight * differenceDepth;
    const differenceField = declareVolumeGradientResource(`${id}-field`, resourceId =>
      createTransientView(graph, resourceId, 'float32', differenceCount)
    );
    unitGradient = declareVolumeGradientResource(`${id}-unit-gradient`, resourceId =>
      createTransientView(graph, resourceId, 'float32x4', differenceCount)
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prepare`,
        operation: OPERATION,
        invocationCount: differenceCount,
        bindings: [
          getWGSLKernelBinding('field', values),
          getWGSLKernelBinding('differenceField', differenceField, 'read_write')
        ],
        constants: {...gridConstants, ...differenceConstants},
        declarations: `${IS_FINITE_VALUE_WGSL}${VOLUME_INDEX_WGSL}${DIFFERENCE_DIMENSIONS_WGSL}`,
        // Padding is only along short axes. No stencil along a retained axis sees those rows.
        body: /* wgsl */ `
  let coordinate = getVolumeCoordinate(index, getDifferenceDimensions());
  var value = 0.0;
  if (all(coordinate < getVolumeDimensions())) {
    let sourceRow = getVolumeRow(coordinate, getVolumeDimensions());
    let sourceValue = field[fieldOffset + sourceRow];
    if (isFiniteValue(sourceValue)) { value = sourceValue; }
  }
  differenceField[differenceFieldOffset + index] = value;`
      }),
      ...new GPUFiniteDifference3D({
        ...getVolumeGradientDifferencePlan(differenceDimensions, boundary),
        id: `${id}-differences`,
        input: differenceField,
        output: unitGradient
      }).getCommandNodes(graph)
    );
  }

  const readUnitGradient = unitGradient
    ? /* wgsl */ `
    let word = unitGradientOffset + 4u * getVolumeRow(coordinate, getDifferenceDimensions());
    let unitDifference = vec3f(unitGradient[word], unitGradient[word + 1u], unitGradient[word + 2u]);`
    : 'let unitDifference = vec3f(0.0);';
  const publishNode = createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: OPERATION,
    invocationCount: sampleCount,
    bindings: [
      getWGSLKernelBinding('field', values),
      ...(validity ? [getWGSLKernelBinding('sourceValidity', validity)] : []),
      getWGSLKernelBinding('spacing', parameters),
      ...(unitGradient ? [getWGSLKernelBinding('unitGradient', unitGradient)] : []),
      getWGSLKernelBinding('gradient', output.gradient, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      getWGSLKernelBinding('complete', output.status.complete, 'read_write')
    ],
    constants: {...gridConstants, ...differenceConstants, PERIODIC: Number(boundary === 'periodic')},
    declarations: /* wgsl */ `
${GET_NAN_WGSL}${IS_FINITE_VALUE_WGSL}${VOLUME_INDEX_WGSL}
${unitGradient ? DIFFERENCE_DIMENSIONS_WGSL : ''}
fn isUsableVolumeValue(row: u32, value: f32) -> bool {
  return isFiniteValue(value)${validity ? ' && sourceValidity[sourceValidityOffset + row] != 0u' : ''};
}
${VALID_GRADIENT_WGSL}`,
    body: /* wgsl */ `
  let spacingX = spacing[spacingOffset];
  let spacingY = spacing[spacingOffset + 1u];
  let spacingZ = spacing[spacingOffset + 2u];
  let settingsValid = isValidSpacing(spacingX) && isValidSpacing(spacingY) && isValidSpacing(spacingZ);
  if (index == 0u) { complete[completeOffset] = select(0u, 1u, settingsValid); }
  var gradientValue = vec3f(getNaN());
  var rowValid = false;
  let centerValue = field[fieldOffset + index];
  if (settingsValid && isUsableVolumeValue(index, centerValue)) {
    let coordinate = getVolumeCoordinate(index, getVolumeDimensions());
    ${readUnitGradient}
    let derivativeX = getAxisGradient(index, coordinate.x, WIDTH, 1u,
      centerValue, spacingX, unitDifference.x);
    let derivativeY = getAxisGradient(index, coordinate.y, HEIGHT, WIDTH,
      centerValue, spacingY, unitDifference.y);
    let derivativeZ = getAxisGradient(index, coordinate.z, DEPTH, WIDTH * HEIGHT,
      centerValue, spacingZ, unitDifference.z);
    rowValid = isFiniteValue(derivativeX) && isFiniteValue(derivativeY) && isFiniteValue(derivativeZ);
    if (rowValid) { gradientValue = vec3f(derivativeX, derivativeY, derivativeZ); }
  }
  let gradientWord = gradientOffset + 3u * index;
  gradient[gradientWord] = gradientValue.x;
  gradient[gradientWord + 1u] = gradientValue.y;
  gradient[gradientWord + 2u] = gradientValue.z;
  validity[validityOffset + index] = select(0u, 1u, rowValid);`
  });
  nodes.push(publishNode);
  return nodes;
}

function declareVolumeGradientResource<Resource>(
  label: string,
  create: (resourceId: string) => Resource
): Resource {
  for (let suffix = 0; ; suffix++) {
    const resourceId = suffix === 0 ? label : `${label}-${suffix}`;
    try {
      return create(resourceId);
    } catch (error) {
      // Graph registration rejects an occupied ID before claiming it.
      if (
        !(error instanceof Error) ||
        error.message !== `GPUCommandGraph resource id "${resourceId}" is already in use`
      ) {
        throw error;
      }
    }
  }
}
