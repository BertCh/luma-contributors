// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GalileoConfiguration} from './gpu-raster-galileo-encoder';
import {
  GALILEO_MAXIMUM_RESOLUTION_METERS,
  GALILEO_MAXIMUM_TIME_COUNT,
  GALILEO_MINIMUM_RESOLUTION_METERS,
  GALILEO_MONTH_COUNT
} from './galileo-parameters';

type Group = GalileoConfiguration['groupPlans'][number];

export function getGalileoGatherBody(
  group: Group,
  band: Group['bands'][number],
  bandIndex: number,
  grid: GalileoConfiguration['grid'],
  patchSize: number
): string {
  const area = group.spatial ? patchSize ** 2 : 1;
  const sourcePosition = group.spatial
    ? /* wgsl */ `
let patchIndex = token / ${group.acquisitions}u;
let element = index % ${area}u;
let column = (patchIndex % ${grid.width / patchSize}u) * ${patchSize}u + element % ${patchSize}u;
let row = (patchIndex / ${grid.width / patchSize}u) * ${patchSize}u + element / ${patchSize}u;
let sourceIndex = (row * ${grid.width}u + column) * ${group.acquisitions}u + token % ${group.acquisitions}u;
`
    : 'let sourceIndex = token;';
  const noData = band.noDataValue;
  const usable =
    'finite(value)' +
    (band.validity === undefined
      ? ''
      : ' && sourceValidity[sourceValidityOffset + sourceIndex] != 0u') +
    (noData === undefined || Number.isNaN(noData)
      ? ''
      : ` && value != ${getWGSLFloatLiteral(noData)}`);
  return /* wgsl */ `
let token = index / ${area}u;
${sourcePosition}
let value = values[valuesOffset + sourceIndex];
let feature = ${bandIndex * area}u + index % ${area}u;
groupSamples[groupSamplesOffset + token * ${group.elements}u + feature] =
  select(missing(), value, ${usable});
`;
}

export function getGalileoGroupMaskBody(group: Group): string {
  return /* wgsl */ `
let resolution = parameters[parametersOffset];
var visible = finite(resolution) &&
  resolution >= ${getWGSLFloatLiteral(GALILEO_MINIMUM_RESOLUTION_METERS)} &&
  resolution <= ${getWGSLFloatLiteral(GALILEO_MAXIMUM_RESOLUTION_METERS)};
${
  group.temporal
    ? `
visible = visible && months[monthsOffset + index % ${group.acquisitions}u] < ${GALILEO_MONTH_COUNT}u;
`
    : ''
}
let base = groupSamplesOffset + index * ${group.elements}u;
for (var feature = 0u; feature < ${group.elements}u && visible; feature += 1u) {
  visible = finite(groupSamples[base + feature]);
}
attentionMask[attentionMaskOffset + ${group.start}u + index] =
  bitcast<f32>(select(0xff800000u, 0u, visible));
`;
}

export function getGalileoEncodingBody(
  group: Group,
  width: number,
  patchColumns: number,
  patchSize: number
): string {
  const quarter = width / 4;
  const axisWidth = quarter / 2;
  const frequencyCount = axisWidth / 2;
  const temporalEncoding = group.temporal
    ? /* wgsl */ `
  case 1u: {
    encoding = temporal[temporalOffset + (token % ${group.acquisitions}u) * ${quarter}u + feature];
  }
  case 2u: {
    let month = months[monthsOffset + token % ${group.acquisitions}u];
    encoding = temporal[temporalOffset + (${GALILEO_MAXIMUM_TIME_COUNT}u + month) * ${quarter}u + feature];
  }
`
    : '';
  const spatialEncoding = group.spatial
    ? /* wgsl */ `
  case 3u: {
    let patchIndex = token / ${group.acquisitions}u;
    let coordinate = select(patchIndex / ${patchColumns}u, patchIndex % ${patchColumns}u, feature < ${axisWidth}u);
    let axisFeature = feature % ${axisWidth}u;
    let frequency = pow(10000.0, -f32(axisFeature % ${frequencyCount}u) / ${2 * axisWidth}.0);
    let spacing = parameters[parametersOffset] * ${patchSize}.0 / 10.0;
    let angle = f32(coordinate) * spacing * frequency;
    encoding = select(cos(angle), sin(angle), axisFeature < ${frequencyCount}u);
  }
`
    : '';
  return /* wgsl */ `
let token = index / ${width}u;
let outputIndex = ${group.start * width}u + index;
if (bitcast<u32>(attentionMask[attentionMaskOffset + ${group.start}u + token]) != 0u) {
  hidden[hiddenOffset + outputIndex] = 0.0;
  return;
}
let channel = index % ${width}u;
let feature = channel % ${quarter}u;
var encoding = 0.0;
switch channel / ${quarter}u {
  case 0u: { encoding = channelEmbedding[channelEmbeddingOffset + ${group.channel * quarter}u + feature]; }
  ${temporalEncoding}
  ${spatialEncoding}
  default: {}
}
hidden[hiddenOffset + outputIndex] = matrix[matrixOffset + index] + bias[biasOffset + channel] + encoding;
`;
}

export function getGalileoPoolBody(groups: readonly Group[], width: number): string {
  const poolGroups = groups.map(
    group => /* wgsl */ `
{
  let firstToken = ${group.start}u${group.spatial ? ` + patchIndex * ${group.acquisitions}u` : ''};
  for (var time = 0u; time < ${group.acquisitions}u; time += 1u) {
    let token = firstToken + time;
    if (bitcast<u32>(attentionMask[attentionMaskOffset + token]) == 0u) {
      total += source[sourceOffset + token * ${width}u + channel];
      count += 1u;
    }
  }
}
`
  );
  return /* wgsl */ `
let patchIndex = index / ${width}u;
let channel = index % ${width}u;
var total = 0.0;
var count = 0u;
${poolGroups.join('\n')}
pooled[pooledOffset + index] =
  select(missing(), total / f32(max(count, 1u)), count > 0u && finite(total));
`;
}
