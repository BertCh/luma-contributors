import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t}from"./dense-solve-wgsl-TACaV1qx.js";import{s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as i}from"./spatial-regression-solve-BI7Ti-Za.js";import{t as a}from"./geodesic-wgsl-BfTTZBab.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-grid-index-_DhdjU3a.js";import{t as c}from"./gpu-reduction-3lRYdrui.js";import{n as l,o as u,r as d,s as f}from"./gwr-scalability-utils-BLP4NZ7k.js";import{_ as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./grid-cell-row-order-DEK5hPiD.js";import{p as h,u as g}from"./wgsl-common-BKrfDSni.js";import{S as _}from"./spatial-context-DmS4L1rK.js";var v=.05,y=.38197,b=1e-6,x=4e-6,S=65536,C=16777216,w=1048576,T=1024,E=1024,D=1.00001,O=1e-30,k={gaussian:0,bisquare:1},A={fixed:0,adaptive:1},j={OK:0,SINGULAR:1,EXCLUDED:2},M={LOWER:0,LOWER_INTERIOR:1,UPPER:2,UPPER_INTERIOR:3,LOWER_INTERIOR_ROW:4,UPPER_INTERIOR_ROW:5,ITERATION_COUNT:6,ACTIVE:7,OPTIMUM_ROW:8,EVALUATION_COUNT:9,CONVERGED:10,RESERVED:11};function N(e=32){return 4+e}function P(e,t=32,n=new Float32Array(N(t))){let r=N(t);if(n.length<r)throw Error(`GWR parameter target must hold ${r} elements`);let{bandwidths:i}=e,a=i.length;if(!Number.isInteger(a)||a<1||a>t)throw Error(`GWR bandwidths must hold 1 to ${t} values`);let o=e.kernel??`bisquare`,s=e.bandwidthMode??`fixed`;if(!Object.hasOwn(k,o)||!Object.hasOwn(A,s))throw Error(`GWR kernel or bandwidth mode is not recognized`);let c=k[o],l=A[s],u=e.significanceLevel===void 0?void 0:Math.fround(e.significanceLevel);if(u!==void 0&&!(u>0&&u<1))throw Error(`GWR significanceLevel must be in (0, 1) after float32 packing`);let d=new Float32Array(a);for(let t=0;t<d.length;t++){if(d[t]=i[t],!Number.isFinite(d[t]))throw Error(`GWR bandwidths must be finite after float32 packing`);l===A.fixed&&_(`GPUGeographicallyWeightedRegression`,e.spatialContext,d[t])}return n.fill(0,0,r),n[0]=c,n[1]=l,n[2]=d.length,n[3]=u??0,n.set(d,4),n}var F=`
fn getBinIndex(value: f32, lower: f32, upper: f32, binCount: u32) -> u32 {
  if (!(upper > lower)) { return 0u; }
  let fraction = clamp((value - lower) / (upper - lower), 0.0, 1.0);
  return min(u32(fraction * f32(binCount)), binCount - 1u);
}
`;function I(e){if(e<1024)return;let t=Math.min(Math.max(1,Math.ceil(Math.sqrt(e/8))),E);return[t,t]}var L=256,R=4294967294;function z(t,r){let{id:i,operation:a,positions:_,rowCount:v,gridSize:y}=r;p(i,`rowCount`,v,0),e(i,_.length===v,`positions.length must equal rowCount`),p(i,`gridSize[0]`,y[0],1,R),p(i,`gridSize[1]`,y[1],1,R);let b=Math.ceil(v/L),x=y[0]*y[1];p(i,`gridSize cell count`,x,1,R),d(t.device,i,[_],l(v,y));let S=(e,n,r)=>o(t,`${i}-${e}`,n,Math.max(r,1)),C=Math.ceil(b/64)*64,w=S(`tile-bounds`,`float32`,C*f),T=S(`grid-bounds`,`float32`,f),E=o(t,`${i}-unit-positions`,`float32x2`,v),D=S(`cell-offsets`,`uint32`,x+1),O=S(`object-ids`,`uint32`,v),k=S(`sorted-ids`,`uint32`,v+f),A=S(`index-count`,`uint32`,1),j=S(`index-overflow`,`uint32`,1),M=u.map(({name:e})=>S(e,`float32`,1)),N=M.flatMap((e,n)=>new c({id:`${i}-extent-component-${n}`,operation:u[n].operation,input:t.createDataView(w.buffer,{format:`float32`,length:b,byteOffset:n*C*4}),output:e}).getCommandNodes(t)),P=`const ROW_COUNT: u32 = ${v}u;
const TILE_ROWS: u32 = ${L}u;
const TILE_COUNT: u32 = ${b}u;
const SENTINEL: f32 = 3.402823466e+38;
${g}`,I=m(t,{id:`${i}-cell-row-order`,operation:a,cellOffsets:D,objectIds:O,indexCount:A,rowCount:v}),z=I.sortedRows;return{nodes:[n(t,{id:`${i}-tile-bounds`,operation:a,variant:`tile-bounds`,bindings:[{name:`positions`,view:_,type:`f32`,access:`read`},{name:`tileBounds`,view:w,type:`f32`,access:`read_write`}],invocationCount:b,declarations:P,body:`let firstRow = index * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var bounds = vec4f(SENTINEL, SENTINEL, -SENTINEL, -SENTINEL);
  for (var row = firstRow; row < endRow; row++) {
    let x = positions[positionsOffset + 2u * row];
    let y = positions[positionsOffset + 2u * row + 1u];
    if (isFiniteBits(x) && isFiniteBits(y)) {
      bounds = vec4f(min(bounds.x, x), min(bounds.y, y), max(bounds.z, x), max(bounds.w, y));
    }
  }
  for (var component = 0u; component < ${f}u; component++) {
    tileBounds[tileBoundsOffset + component * ${C}u + index] = bounds[component];
  }`}),...N,n(t,{id:`${i}-grid-bounds`,operation:a,variant:`grid-bounds`,bindings:[...M.map((e,t)=>({name:`component${t}`,view:e,type:`f32`,access:`read`})),{name:`gridBounds`,view:T,type:`f32`,access:`read_write`}],invocationCount:f,declarations:P,body:`let bounds = vec4f(component0[component0Offset], component1[component1Offset], component2[component2Offset], component3[component3Offset]);
  let isEmpty = ROW_COUNT == 0u || bounds.x > bounds.z || bounds.y > bounds.w;
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  gridBounds[gridBoundsOffset + index] = select(bounds[index], invalid, isEmpty);`}),n(t,{id:`${i}-unit-positions`,operation:a,variant:`unit-positions`,bindings:[{name:`positions`,view:_,type:`f32`,access:`read`},{name:`gridBounds`,view:T,type:`f32`,access:`read`},{name:`unitPositions`,view:E,type:`f32`,access:`read_write`}],invocationCount:v,declarations:`${h}${F}`,body:`let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let minimum = vec2f(gridBounds[gridBoundsOffset], gridBounds[gridBoundsOffset + 1u]);
  let maximum = vec2f(gridBounds[gridBoundsOffset + 2u], gridBounds[gridBoundsOffset + 3u]);
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  let extent = maximum - minimum;
  let included = isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(minimum.x) && isFiniteValue(minimum.y);
  let unit = select(vec2f(0.0), (position - minimum) / extent, extent > vec2f(0.0));
  unitPositions[unitPositionsOffset + 2u * index] = select(invalid, unit.x, included);
  unitPositions[unitPositionsOffset + 2u * index + 1u] = select(invalid, unit.y, included);`}),...new s({id:`${i}-grid-index`,positions:E,gridSize:[y[0],y[1]],bounds:[0,0,1,1],cellOffsets:D,objectIds:O,count:A,overflow:j}).getCommandNodes(t),...I.nodes,n(t,{id:`${i}-publish-sorted-ids`,operation:a,variant:`publish-sorted-ids`,bindings:[{name:`sortedRows`,view:z,type:`u32`,access:`read`},{name:`gridBounds`,view:T,type:`f32`,access:`read`},{name:`sortedIds`,view:k,type:`u32`,access:`read_write`}],invocationCount:Math.max(v,f),declarations:`const ROW_COUNT: u32 = ${v}u;`,body:`if (index < ROW_COUNT) {
    sortedIds[sortedIdsOffset + index] = sortedRows[sortedRowsOffset + index];
  }
  if (index < ${f}u) {
    sortedIds[sortedIdsOffset + ROW_COUNT + index] = bitcast<u32>(gridBounds[gridBoundsOffset + index]);
  }`})],cellOffsets:D,sortedIds:k}}function B(e){return`
const INDEX_WIDTH: u32 = ${e[0]}u;
const INDEX_HEIGHT: u32 = ${e[1]}u;

${h}${F}
// Inclusive cell range (columnLow, columnHigh, rowLow, rowHigh) covering distance < bandwidth.
// The reach is padded for f32 rounding of the box edges; rows in the padding get weight 0 or
// a weight below 1e-8 and the exact distance test in the weight rejects the rest.
fn getGridRange(origin: vec2f, bandwidth: f32) -> vec4u {
  let boundsBase = sortedIdsOffset + ROW_COUNT;
  let minimum = vec2f(bitcast<f32>(sortedIds[boundsBase]), bitcast<f32>(sortedIds[boundsBase + 1u]));
  let maximum = vec2f(bitcast<f32>(sortedIds[boundsBase + 2u]), bitcast<f32>(sortedIds[boundsBase + 3u]));
  let reach = vec2f(bandwidth * 1.0001) + abs(origin) * 2.4e-7;
  let low = clamp(origin - reach, minimum, maximum);
  let high = clamp(origin + reach, minimum, maximum);
  return vec4u(
    getBinIndex(low.x, minimum.x, maximum.x, INDEX_WIDTH),
    getBinIndex(high.x, minimum.x, maximum.x, INDEX_WIDTH),
    getBinIndex(low.y, minimum.y, maximum.y, INDEX_HEIGHT),
    getBinIndex(high.y, minimum.y, maximum.y, INDEX_HEIGHT)
  );
}
`}function V(e=`selectNeighborDistances`,t=!1){return`
fn ${e}(i: u32, maximumK: u32, list: ptr<function, array<f32, MAXIMUM_NEIGHBORS>>) {
  for (var slot = 0u; slot < MAXIMUM_NEIGHBORS; slot++) {
    (*list)[slot] = SENTINEL;
  }
  let origin = getPosition(i);
  let boundsBase = sortedIdsOffset + ROW_COUNT;
  let minimum = vec2f(bitcast<f32>(sortedIds[boundsBase]), bitcast<f32>(sortedIds[boundsBase + 1u]));
  let maximum = vec2f(bitcast<f32>(sortedIds[boundsBase + 2u]), bitcast<f32>(sortedIds[boundsBase + 3u]));
  let cellExtent = (maximum - minimum) / vec2f(f32(INDEX_WIDTH), f32(INDEX_HEIGHT));
  let cellSlack = min(cellExtent.x, cellExtent.y);
  let lastColumn = i32(INDEX_WIDTH) - 1;
  let lastRow = i32(INDEX_HEIGHT) - 1;
  let centerColumn = i32(getBinIndex(clamp(origin.x, minimum.x, maximum.x), minimum.x, maximum.x, INDEX_WIDTH));
  let centerRow = i32(getBinIndex(clamp(origin.y, minimum.y, maximum.y), minimum.y, maximum.y, INDEX_HEIGHT));
  let lastRing = max(max(centerColumn, lastColumn - centerColumn), max(centerRow, lastRow - centerRow));
  for (var ring = 0; ring <= lastRing; ring++) {
    let ringColumnLow = max(centerColumn - ring, 0);
    let ringColumnHigh = min(centerColumn + ring, lastColumn);
    for (var cellRow = max(centerRow - ring, 0); cellRow <= min(centerRow + ring, lastRow); cellRow++) {
      let isEdgeRow = cellRow == centerRow - ring || cellRow == centerRow + ring;
      for (var side = 0; side < 2; side++) {
        var firstColumn = ringColumnLow;
        var endColumn = ringColumnHigh;
        if (isEdgeRow) {
          if (side == 1) { continue; }
        } else {
          let column = select(centerColumn + ring, centerColumn - ring, side == 0);
          if (column < 0 || column > lastColumn) { continue; }
          firstColumn = column;
          endColumn = column;
        }
        let rowBase = u32(cellRow) * INDEX_WIDTH;
        let start = cellOffsets[cellOffsetsOffset + rowBase + u32(firstColumn)];
        let end = cellOffsets[cellOffsetsOffset + rowBase + u32(endColumn) + 1u];
        for (var slot = start; slot < end; slot++) {
          let row = sortedIds[sortedIdsOffset + slot];
          let delta = getPosition(row) - origin;
          let squared = dot(delta, delta);
          if (${t?`squared > 0.0 && `:``}squared < (*list)[maximumK - 1u]) {
            var position = maximumK - 1u;
            loop {
              if (position == 0u || (*list)[position - 1u] <= squared) {
                break;
              }
              (*list)[position] = (*list)[position - 1u];
              position = position - 1u;
            }
            (*list)[position] = squared;
          }
        }
      }
    }
    if ((*list)[maximumK - 1u] < SENTINEL) {
      var gap = 3.0e38;
      if (centerColumn - ring > 0) {
        gap = min(gap, origin.x - (minimum.x + f32(centerColumn - ring) * cellExtent.x));
      }
      if (centerColumn + ring < lastColumn) {
        gap = min(gap, minimum.x + f32(centerColumn + ring + 1) * cellExtent.x - origin.x);
      }
      if (centerRow - ring > 0) {
        gap = min(gap, origin.y - (minimum.y + f32(centerRow - ring) * cellExtent.y));
      }
      if (centerRow + ring < lastRow) {
        gap = min(gap, minimum.y + f32(centerRow + ring + 1) * cellExtent.y - origin.y);
      }
      gap = gap - cellSlack;
      if (gap > 0.0 && (*list)[maximumK - 1u] < gap * gap) {
        break;
      }
    }
  }
}
`}function H(e=null){return`${e===null?``:`// Gaussian weights vanish beyond this many bandwidths (compile-time gaussianCutoff).
const GAUSSIAN_CUTOFF: f32 = ${r(e)};
`}
fn getLocalKernelWeight(distance: f32, bandwidth: f32, isBisquare: bool) -> f32 {
  let ratio = distance / bandwidth;
  if (isBisquare) {
    if (distance >= bandwidth) {
      return 0.0;
    }
    let t = 1.0 - ratio * ratio;
    return t * t;
  }${e===null?``:`
  if (distance > GAUSSIAN_CUTOFF * bandwidth) {
    return 0.0;
  }`}
  return exp(-0.5 * ratio * ratio);
}
`}function U(e){return t(e,i)}function W(e){return e===null?`fn getDistance(pointA: vec2f, pointB: vec2f) -> f32 {
  let delta = pointB - pointA;
  return sqrt(dot(delta, delta));
}

fn getSquaredDistance(pointA: vec2f, pointB: vec2f) -> f32 {
  let delta = pointB - pointA;
  return dot(delta, delta);
}`:`${a}
// Great-circle distance in the units of the sphere radius; positions are (longitude, latitude).
fn getDistance(pointA: vec2f, pointB: vec2f) -> f32 {
  return geodesicHaversineDistance(pointA, pointB, ${r(e)});
}

fn getSquaredDistance(pointA: vec2f, pointB: vec2f) -> f32 {
  let distance = getDistance(pointA, pointB);
  return distance * distance;
}`}function G(e,t,n=`rowValid[rowValidOffset + row] != 0u`){return t?`let useGrid = isGridBandwidth(bandwidth);
  let range = select(vec4u(0u, 0u, 0u, 0u), getGridRange(origin, getSupportRadius(bandwidth)), useGrid);
  let gridRowCount = select(1u, range.w - range.z + 1u, useGrid);
  for (var gridRowStep = 0u; gridRowStep < gridRowCount; gridRowStep++) {
    var firstSlot = 0u;
    var endSlot = ROW_COUNT;
    if (useGrid) {
      let cellRow = (range.z + gridRowStep) * INDEX_WIDTH;
      firstSlot = cellOffsets[cellOffsetsOffset + cellRow + range.x];
      endSlot = cellOffsets[cellOffsetsOffset + cellRow + range.y + 1u];
    }
    for (var slot = firstSlot; slot < endSlot; slot++) {
      var row = slot;
      if (useGrid) {
        row = sortedIds[sortedIdsOffset + slot];
      }
      if (!(${n})) {
        continue;
      }
      ${e}
    }
  }`:`for (var row = 0u; row < ROW_COUNT; row++) {
    if (!(${n})) {
      continue;
    }
    ${e}
  }`}function K(e,t){return`
${B(e)}

// Bisquare has bounded support (fixed or adaptive), so the grid is exact for it; the Gaussian
// kernel is bounded only with a compile-time cutoff.
fn isGridBandwidth(bandwidth: f32) -> bool {
  return ${t===null?`getIsBisquare()`:`true`} && bandwidth > 0.0 && isFiniteBits(bandwidth);
}

// Distance beyond which the weight is exactly 0.
fn getSupportRadius(bandwidth: f32) -> f32 {
  ${t===null?`return bandwidth;`:`return select(bandwidth * GAUSSIAN_CUTOFF, bandwidth, getIsBisquare());`}
}

// Included rows in grid-cell order: invocation \`slot\` fits the slot-th indexed row.
fn getFocalCount() -> u32 {
  return min(cellOffsets[cellOffsetsOffset + INDEX_WIDTH * INDEX_HEIGHT], ROW_COUNT);
}

fn getFocalRow(slot: u32) -> u32 {
  return sortedIds[sortedIdsOffset + slot];
}
`}export{j as C,M as S,P as T,w as _,H as a,T as b,B as c,D as d,v as f,E as g,b as h,K as i,V as l,x as m,U as n,z as o,y as p,W as r,I as s,G as t,F as u,C as v,N as w,O as x,S as y};