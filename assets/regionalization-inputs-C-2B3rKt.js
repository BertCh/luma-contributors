import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r}from"./wgsl-common-BKrfDSni.js";import{t as i}from"./pairwise-sum-wgsl-iErcC5Or.js";import{t as a}from"./regional-moment-wgsl-BUdJYT1Y.js";import{C as o,O as s,_ as c,f as l,j as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./gpu-spatial-weights-transpose-BTBTqXLs.js";import{t as f}from"./spatial-weights-PUAK1p6Y.js";var p=256,m=256,h=16;function g(e,t,n,r){if(n.information?.symmetric===!0)return;let i=n.neighbors.length;for(let[n,a]of[[`adjacency offsets`,(r+1)*4],[`adjacency neighbors and weights`,Math.max(1,2*i)*4],[`transpose sort histogram`,i>m?Math.ceil(i/m)*h*4:0],[`transpose parameters`,4]])o(e.device,t,n,a,`reduce rows or weights slot capacity`)}function _(e,t=0){return c(e,`seed`,t,0),Uint32Array.of(t)}function v(e){return l(e,8)}function y(e,t,n){s(e,`weights.neighbors rows`,t.neighbors.length,n)}function b(t,n,r){u(n,[`uint32`],`${t} parameters`),n.length<r&&e(t,!1,`parameters must hold ${r} words; received parameters.length=${n.length}`)}function x(e,t){let{rowCount:o,columnCount:s}=t;return n(e,{id:t.id,operation:t.operation,variant:`standardize`,bindings:[{name:`values`,view:t.values,type:`f32`,access:`read`},{name:`scaled`,view:t.scaled,type:`atomic<u32>`,access:`read_write`}],workgroupSize:p,invocationCount:s*p,guardIndex:!1,declarations:`const ROWS: u32 = ${o}u;
const COLUMNS: u32 = ${s}u;
const LANES: u32 = ${p}u;
${r}
${a}
var<workgroup> partials: array<f32, ${p}>;
var<workgroup> momentPartials: array<vec2<f32>, ${p}>;

fn reduceMomentLanes(lane: u32, value: vec2<f32>, zero: u32) -> vec2<f32> {
  momentPartials[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      momentPartials[lane] = addRegionalMoment(momentPartials[lane], momentPartials[lane + stride], zero);
    }
    workgroupBarrier();
  }
  let total = momentPartials[0];
  workgroupBarrier();
  return total;
}

fn reduceMaximumLanes(lane: u32, value: f32) -> f32 {
  partials[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) { partials[lane] = max(partials[lane], partials[lane + stride]); }
    workgroupBarrier();
  }
  let maximum = partials[0];
  workgroupBarrier();
  return maximum;
}

// Sum of one value per lane over the workgroup, available to every lane.
fn reduceLanes(lane: u32, value: f32) -> f32 {
  partials[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      partials[lane] = partials[lane] + partials[lane + stride];
    }
    workgroupBarrier();
  }
  let total = partials[0];
  workgroupBarrier();
  return total;
}`,body:`let column = index / LANES;
  let lane = localInvocationIndex;
  // Temporarily use this column's first output word as a storage-atomic runtime zero.
  // All lanes capture it before any final output is written. Atomic loads keep this opaque
  // to fast-math optimization; the rounded-difference barriers must not fold to plain algebra.
  if (lane == 0u) { atomicStore(&scaled[scaledOffset + column], 0u); }
  storageBarrier();
  let runtimeZero = atomicLoad(&scaled[scaledOffset + column]);
  storageBarrier();
  // Center before reducing: a rounded mean of a constant column can otherwise
  // create a nonzero deviation and normalize every row to +1 or -1. The origin is the first
  // finite entry; statistics skip non-finite entries, which stay as they are.
  var origin = 0.0;
  for (var row = 0u; row < ROWS; row++) {
    let candidate = values[valuesOffset + row * COLUMNS + column];
    if (isFiniteFloat(candidate)) { origin = candidate; break; }
  }
  var laneMaximum = 0.0;
  for (var row = lane; row < ROWS; row += LANES) {
    let value = values[valuesOffset + row * COLUMNS + column];
    if (isFiniteFloat(value)) { laneMaximum = max(laneMaximum, abs(value)); }
  }
  let maximum = reduceMaximumLanes(lane, laneMaximum);
  // Each centered deviation is at most twice the column range (4 * maximum). Reserve that
  // factor before summing squares. Division by 1 preserves the existing safe-range arithmetic.
  // A one-ULP difference among otherwise equal rows must also have a normal squared deviation
  // after division by ROWS. Use the conservative relative spacing 2^-24 for that lower bound.
  let safeMagnitude = sqrt(3.402823466e+38 / (16.0 * f32(ROWS)));
  let minimumMagnitude = sqrt(1.175494351e-38 * f32(ROWS)) * 16777216.0;
  let needsScaling = maximum > safeMagnitude || (maximum > 0.0 && maximum < minimumMagnitude);
  // Clamp the exponent to normal, finite powers of two. Divide values directly: the reciprocal
  // can be a flushed subnormal. Power-of-two division introduces no new significand rounding.
  let magnitudeExponent = clamp((bitcast<u32>(maximum) >> 23u) & 255u, 1u, 253u);
  let normalizer = select(1.0, bitcast<f32>(magnitudeExponent << 23u), needsScaling);
  origin = origin / normalizer;
  var count = 0.0;
  let laneTermCount = (ROWS + LANES - 1u - lane) / LANES;
  var sum = vec2<f32>(0.0);
  for (var item = 0u; item < laneTermCount; item++) {
    let row = lane + item * LANES;
    let value = values[valuesOffset + row * COLUMNS + column];
    if (isFiniteFloat(value)) {
      count += 1.0;
      sum = addRegionalMoment(sum, subtractRegionalValue(value / normalizer, origin, runtimeZero), runtimeZero);
    }
  }
  let finiteCount = max(reduceLanes(lane, count), 1.0);
  // Carry the subtraction error as well as the sum error. Correcting a mean using already
  // rounded residuals can move it past a genuine small positive residual.
  let mean = divideRegionalMoment(reduceMomentLanes(lane, sum, runtimeZero), finiteCount, runtimeZero);
  ${i({name:`squares`,count:`laneTermCount`,setup:`let row = lane + squaresItem * LANES;
    let value = values[valuesOffset + row * COLUMNS + column];
    let centered = subtractRegionalValue(value / normalizer, origin, runtimeZero);
    let residual = addRegionalMoment(centered, -mean, runtimeZero);
    let delta = residual.x + residual.y;`,term:`select(0.0, delta * delta, isFiniteFloat(value))`})}
  let deviation = sqrt(reduceLanes(lane, squares) / finiteCount);
  let inverse = select(0.0, 1.0 / deviation, deviation > 1e-20);
  for (var row = lane; row < ROWS; row += LANES) {
    let value = values[valuesOffset + row * COLUMNS + column];
    let centered = subtractRegionalValue(value / normalizer, origin, runtimeZero);
    let residual = addRegionalMoment(centered, -mean, runtimeZero);
    let corrected = residual.x + residual.y;
    atomicStore(&scaled[scaledOffset + row * COLUMNS + column],
      bitcast<u32>(select(value, corrected * inverse, isFiniteFloat(value))));
  }`})}function S(e,r){let{id:i,operation:a,weights:o,rowCount:s}=r;if(o.information?.symmetric===!0)return{weights:o,nodes:[]};let c=o.neighbors.length,l=t(e,`${i}-adjacency-t-offsets`,`uint32`,s+1),u=t(e,`${i}-adjacency-t-neighbors`,`uint32`,c),p=t(e,`${i}-adjacency-t-weights`,`float32`,c),m=t(e,`${i}-adjacency-offsets`,`uint32`,s+1),h=t(e,`${i}-adjacency-neighbors`,`uint32`,2*c),g=t(e,`${i}-adjacency-weights`,`float32`,2*c),_=`const ROWS: u32 = ${s}u;
const CAPACITY: u32 = ${2*c}u;`,v=[...new d({id:`${i}-adjacency-transpose`,weights:{offsets:o.offsets,neighbors:o.neighbors,weights:o.weights},output:{offsets:l,neighbors:u,weights:p}}).getCommandNodes(e),n(e,{id:`${i}-adjacency-offsets`,operation:a,variant:`adjacency-offsets`,bindings:[{name:`offsets`,view:o.offsets,type:`u32`,access:`read`},{name:`transposeOffsets`,view:l,type:`u32`,access:`read`},{name:`adjacencyOffsets`,view:m,type:`u32`,access:`read_write`}],invocationCount:s+1,body:`adjacencyOffsets[adjacencyOffsetsOffset + index] = offsets[offsetsOffset + index] + transposeOffsets[transposeOffsetsOffset + index];`}),n(e,{id:`${i}-adjacency-neighbors`,operation:a,variant:`adjacency-neighbors`,bindings:[{name:`offsets`,view:o.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:o.neighbors,type:`u32`,access:`read`},{name:`transposeOffsets`,view:l,type:`u32`,access:`read`},{name:`transposeNeighbors`,view:u,type:`u32`,access:`read`},{name:`adjacencyOffsets`,view:m,type:`u32`,access:`read`},{name:`adjacencyNeighbors`,view:h,type:`u32`,access:`read_write`}],invocationCount:2*c,declarations:`${_}
// Row that owns adjacency slot \`slot\`: the first row whose range ends after it.
fn findAdjacencyRow(slot: u32) -> u32 {
  var low = 0u;
  var high = ROWS - 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (adjacencyOffsets[adjacencyOffsetsOffset + middle + 1u] > slot) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  return low;
}`,body:`var neighbor = 0u;
  if (index < adjacencyOffsets[adjacencyOffsetsOffset + ROWS]) {
    let row = findAdjacencyRow(index);
    let local = index - adjacencyOffsets[adjacencyOffsetsOffset + row];
    let ownCount = offsets[offsetsOffset + row + 1u] - offsets[offsetsOffset + row];
    if (local < ownCount) {
      neighbor = neighbors[neighborsOffset + offsets[offsetsOffset + row] + local];
      if (neighbor >= ROWS) { neighbor = row; }
    } else {
      neighbor = transposeNeighbors[transposeNeighborsOffset + transposeOffsets[transposeOffsetsOffset + row] + local - ownCount];
    }
  }
  adjacencyNeighbors[adjacencyNeighborsOffset + index] = neighbor;`})];return{weights:f({offsets:m,neighbors:h,weights:g},{information:{rowCount:s,transform:`unknown`,symmetric:!0}}),nodes:v}}export{b as a,_ as i,S as n,y as o,v as r,g as s,x as t};