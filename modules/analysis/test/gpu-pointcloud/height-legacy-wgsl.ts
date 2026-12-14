// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {planGraphChunkDispatch} from '../../src/analysis-core/kernels/graph-chunk-dispatch';
import {IS_FINITE_VALUE_WGSL} from '../../src/analysis-core/kernels/wgsl-common';
import {getPointCloudCellSource} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-surfaces';
import {getPointCloudChunkKernelNodes} from '../../src/pointcloud-analysis/operations/pointcloud-chunk-kernel-nodes';
import {HEIGHT_COVERAGE_BIT, HEIGHT_GRID, IDW_SETTINGS} from './height-extreme-reference';

type LegacyHeightInputs = {
  positions: GraphDataView<'float32x3'>;
  terrain: GraphDataView<'float32'>;
  coverage: GraphDataView<'uint32'>;
  parameters?: GraphDataView<'uint32'>;
  gridParameters?: GraphDataView<'float32'>;
};

/** Pre-change arithmetic and tap order, specialized to the fixed parity-test grid and settings. */
export function addLegacyHeightNodes(
  graph: GPUCommandGraph,
  inputs: LegacyHeightInputs,
  outputs: {heights: GraphDataView<'float32'>; status: GraphDataView<'uint32'>},
  method?: 'bilinear' | 'idw'
): void {
  const id = 'legacy-height-parity';
  const {positions, terrain, coverage, parameters, gridParameters} = inputs;
  const {width, height, cellSize} = HEIGHT_GRID;
  const coverageMask = parameters ? 'readParameters(0u)' : `${HEIGHT_COVERAGE_BIT}u`;
  const supported = `(readCoverage(sampleIndex)&${coverageMask})!=0u && isFiniteValue(readTerrain(sampleIndex))`;
  let sample = `elevation = readTerrain(cellIndex);
if ((readCoverage(cellIndex) & ${coverageMask}) == 0u || !isFiniteValue(elevation)) { writeStatus(index, 2u); return; }`;
  if (method === 'bilinear') {
    sample = `
let centered=coordinate-vec2f(0.5);let lower=vec2i(floor(centered));let fraction=fract(centered);
var valid=true;
for(var vertical=0;vertical<2;vertical++){for(var horizontal=0;horizontal<2;horizontal++){
 let weight=select(1.0-fraction.x,fraction.x,horizontal==1)*select(1.0-fraction.y,fraction.y,vertical==1);
 if(weight==0.0){continue;}let location=lower+vec2i(horizontal,vertical);
 if(any(location<vec2i(0))||any(location>=vec2i(${width},${height}))){valid=false;continue;}
 let sampleIndex=u32(location.y)*${width}u+u32(location.x);
 if(!(${supported})){valid=false;continue;}elevation+=weight*readTerrain(sampleIndex);
}}
if(!valid){writeStatus(index, 2u);return;}`;
  }
  if (method === 'idw') {
    const reach = gridParameters
      ? '(i32(ceil(getScaledQuotient(sqrt(radiusSquared), readGridParameters(3u), 1.0, 0))) + 1)'
      : Math.ceil(IDW_SETTINGS.radius / cellSize) + 1;
    const radiusSquared = parameters
      ? 'bitcast<f32>(readParameters(1u))'
      : IDW_SETTINGS.radius ** 2;
    const halfPower = parameters ? 'bitcast<f32>(readParameters(2u))' : IDW_SETTINGS.power / 2;
    const minimumSupport = parameters ? 'readParameters(3u)' : `${IDW_SETTINGS.minimumSupport}u`;
    sample = `${
      gridParameters
        ? `let radiusSquared = ${radiusSquared};
if (!(getScaledQuotient(sqrt(radiusSquared), readGridParameters(3u), 1.0, 0) <= 64.0)) { writeStatus(index, 2u); return; }`
        : ''
    }
let center=vec2i(floor(coordinate));var meanElevation=0.0;var totalWeight=0.0;var minimumSquaredDistance=3.402823e38;var support=0u;var exact=false;
for(var row=max(0,center.y-${reach});row<=min(${height - 1},center.y+${reach});row++){
 for(var column=max(0,center.x-${reach});column<=min(${width - 1},center.x+${reach});column++){
  let sampleIndex=u32(row)*${width}u+u32(column);if(!(${supported})){continue;}
  let difference=(vec2f(f32(column),f32(row))+vec2f(0.5)-coordinate)*${gridParameters ? 'readGridParameters(3u)' : cellSize};
  let distanceSquared=dot(difference,difference);if(distanceSquared>${radiusSquared}){continue;}
  support++;if(distanceSquared==0.0){exact=true;elevation=readTerrain(sampleIndex);continue;}
  if(distanceSquared<minimumSquaredDistance){
   totalWeight*=pow(getScaledQuotient(distanceSquared,minimumSquaredDistance,1.0,0),${halfPower});
   minimumSquaredDistance=distanceSquared;
  }
  let weight=pow(getScaledQuotient(minimumSquaredDistance,distanceSquared,1.0,0),${halfPower});
  let combinedWeight=totalWeight+weight;
  meanElevation=meanElevation*(totalWeight/combinedWeight)+readTerrain(sampleIndex)*(weight/combinedWeight);
  totalWeight=combinedWeight;
 }}
let valid=exact||(support>=${minimumSupport}&&totalWeight>0.0);
if(!exact&&totalWeight>0.0){elevation=meanElevation;}if(!valid){writeStatus(index, 2u);return;}`;
  }
  const nodes = getPointCloudChunkKernelNodes(graph, {
    id,
    length: positions.length,
    plan: planGraphChunkDispatch(id, {positions, ...outputs}),
    inputs: {
      positions,
      terrain,
      coverage,
      ...(parameters ? {parameters} : {}),
      ...(gridParameters ? {gridParameters} : {})
    },
    outputs,
    declarations: IS_FINITE_VALUE_WGSL,
    body: `let position = readPositions(index);
${getPointCloudCellSource(HEIGHT_GRID, 'position', Boolean(gridParameters))}
writeHeights(index, 0.0);
if (!inside || !isFiniteValue(position.x) || !isFiniteValue(position.y) || !isFiniteValue(position.z)) { writeStatus(index, 1u); return; }
var elevation=0.0;
${sample}
let height=position.z-elevation;
if(!isFiniteValue(elevation)||!isFiniteValue(height)){writeStatus(index, 3u);return;}
writeHeights(index,height);writeStatus(index, 0u);`
  });
  for (const node of nodes) graph.add(node);
}
