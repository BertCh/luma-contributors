import{n as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./raster-view-validation-CV1Y_wvR.js";import{r as n}from"./raster-storage-preflight-7PdhsIKy.js";import{b as r,n as i}from"./spatial-context-DmS4L1rK.js";import{i as a}from"./scan-total-B7xJNn_n.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-scan-DYqXBYCv.js";import{t as c}from"./gpu-sort-DJW-ayr2.js";import{s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as u}from"./raster-grid-metadata-DO6MhI3g.js";import{a as d}from"./sorted-segment-sums-CXGMYNg_.js";import{D as f,O as p,j as m,l as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{v as _}from"./raster-band-utils-CSuUYOxG.js";import{i as v,n as y,t as ee}from"./polygon-rasterization-parameters-CjfCVhIk.js";var b=`GPUPolygonRasterization`,x=`0xffffffffu`,S=2**23;function C(e,t){p(e,`grid.width`,t.width,S),p(e,`grid.height`,t.height,S)}var w=class{id;spatialContext;props;featureCount;polygonCount;ringCount;singleSort;useRasterLocalIntersections;constructor(n){this.id=n.id??`polygon-rasterization`,this.spatialContext=r(this.id,n.spatialContext,{coordinateSpaces:[`planar`,`longitude-latitude`],metrics:[`none`,`native`],edgeModels:i}),this.props=n;let{id:a}=this,{output:o}=n,s=u(a,n.grid),{width:c,height:l}=n.grid,f=n.intersectionCoordinates??`world`;if(e(a,`intersectionCoordinates`,f,[`world`,`raster-local`]),this.useRasterLocalIntersections=f===`raster-local`,this.useRasterLocalIntersections&&C(a,n.grid),l*(c+1)>4294967295)throw Error(`${a} height * (width + 1) must fit in uint32`);if(_(a,n.parameters,4),m(n.positions,[`float32x2`],`${a} positions`),n.positions.length<1)throw Error(`${a} positions must not be empty`);for(let[e,t]of[[`featureOffsets`,n.featureOffsets],[`polygonOffsets`,n.polygonOffsets],[`ringOffsets`,n.ringOffsets]])if(m(t,[`uint32`],`${a} ${e}`),t.length<2)throw Error(`${a} ${e} requires at least one range and a terminal entry`);if(this.featureCount=n.featureOffsets.length-1,this.polygonCount=n.polygonOffsets.length-1,this.ringCount=n.ringOffsets.length-1,this.featureCount>=4294967295)throw Error(`${a} feature count must be below the no-zone sentinel`);if(!Number.isSafeInteger(n.crossingCapacity)||n.crossingCapacity<2||n.crossingCapacity>=4294967295)throw Error(`${a} crossingCapacity must be an integer of at least 2`);for(let[e,t,n]of[[`zones`,o.zones,s],[`boundary`,o.boundary,s],[`status.overflow`,o.status.overflow,1],[`status.crossingCount`,o.status.crossingCount,1]])if(t&&(m(t,[`uint32`],`${a} output.${e}`),t.length!==n))throw Error(`${a} output.${e} must contain ${n} uint32 rows`);t(a,h(n),h(o),[{inputs:[],outputs:h({zones:o.zones,boundary:o.boundary})},{inputs:[],outputs:h(o.status)},...h(o).map(e=>({inputs:h(n),outputs:[e]}))]),g(a,[o.zones,o.boundary,o.status.overflow,o.status.crossingCount],[n.parameters,n.positions,n.featureOffsets,n.polygonOffsets,n.ringOffsets]),this.singleSort=d(this.polygonCount)+d(s+l-1)<=32}getCommandNodes(e){let t=this.props;n(e,this.id,[t.parameters,t.positions,t.featureOffsets,t.polygonOffsets,t.ringOffsets,...h(t.output)],{"crossing and sort planes":t.crossingCapacity*4,"edge planes":t.positions.length*(this.spatialContext.coordinateSpace===`longitude-latitude`?3:1)*4,"crossing total":4});let{id:r,props:i,polygonCount:u,ringCount:p,featureCount:m,singleSort:g}=this,{parameters:_,positions:S,output:C}=i,{zones:w,boundary:T}=C,{overflow:E,crossingCount:D}=C.status,{width:O,height:k}=i.grid;f(r,e,[_,S,i.featureOffsets,i.polygonOffsets,i.ringOffsets,w,T,E,D]);let A=S.length,j=this.spatialContext.coordinateSpace===`longitude-latitude`,M=j?A*3:A,N=j?`index % ${A}u`:`index`,P=j?`let longitudeShift = f32(i32(index / ${A}u) - 1) * 360.0;`:``,F=e=>j?`loadPosition(${e}) + vec2<f32>(longitudeShift, 0.0)`:`loadPosition(${e})`,I=i.crossingCapacity,te=O*k,ne=O+1,L=k*ne,R=d(L-1),z=`const WIDTH: u32 = ${O}u;
const HEIGHT: u32 = ${k}u;
const ROW_STRIDE: u32 = ${ne}u;
const CAPACITY: u32 = ${I}u;
const POLYGON_COUNT: u32 = ${u}u;
const SINGLE_SORT: bool = ${g};
// Only the single-sort key packs polygons above the row-column bits.
const ROW_COLUMN_BITS: u32 = ${g?R:0}u;
const ROW_COLUMN_LIMIT: u32 = ${L}u;`,B=[],V=o(e,`${r}-primary`,`uint32`,I),H=o(e,`${r}-secondary`,`uint32`,I),re=`${g?u*2**R:L}u`,ie=g?`0u`:`${u}u`,U=[{name:`zonesOut`,view:w,type:`u32`,access:`read_write`},{name:`primary`,view:V,type:`u32`,access:`read_write`},{name:`secondary`,view:H,type:`u32`,access:`read_write`}];T&&U.push({name:`boundaryOut`,view:T,type:`u32`,access:`read_write`}),B.push(l(e,{id:`${r}-reset`,operation:b,variant:`reset`,bindings:U,invocationCount:Math.max(te,I),declarations:`const CELL_COUNT: u32 = ${te}u;
const CAPACITY: u32 = ${I}u;`,body:`if (index < CELL_COUNT) {
    zonesOut[zonesOutOffset + index] = ${ee}u;
    ${T?`boundaryOut[boundaryOutOffset + index] = 0u;`:``}
  }
  if (index < CAPACITY) {
    primary[primaryOffset + index] = ${re};
    secondary[secondaryOffset + index] = ${ie};
  }`}));let W=o(e,`${r}-edge-counts`,`uint32`,M),G=o(e,`${r}-edge-next`,`uint32`,M),K=o(e,`${r}-edge-polygons`,`uint32`,M),ae=`${y}
fn getRowThreshold(y: f32, rasterExtent: RasterExtent) -> u32 {
  // Smallest row whose center line is at or above y.
  let row = ceil((y - rasterExtent.origin.y) / rasterExtent.cellSize.y - 0.5);
  return u32(clamp(row, 0.0, f32(HEIGHT)));
}
fn loadPosition(vertex: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
fn isFinitePosition(position: vec2<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}`;B.push(l(e,{id:`${r}-edges`,operation:b,variant:j?`edges-longitude-latitude`:`edges`,bindings:[{name:`positions`,view:S,type:`f32`,access:`read`},{name:`ringOffsets`,view:i.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:i.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:i.featureOffsets,type:`u32`,access:`read`},{name:`extent`,view:_,type:`f32`,access:`read`},{name:`edgeCounts`,view:W,type:`u32`,access:`read_write`},{name:`edgeNext`,view:G,type:`u32`,access:`read_write`},{name:`edgePolygons`,view:K,type:`u32`,access:`read_write`}],invocationCount:M,declarations:`${z}
${ae}
${v(`findRing`,`ringOffsets`,p)}
${v(`findPolygon`,`polygonOffsets`,u)}
${v(`findFeature`,`featureOffsets`,m)}`,body:`var next = ${x};
  var polygon = ${x};
  var count = 0u;
  ${P}
  let ring = findRing(${N});
  if (ring != ${x}) {
    polygon = findPolygon(ring);
  }
  if (polygon != ${x} && findFeature(polygon) != ${x}) {
    let ringStart = ringOffsets[ringOffsetsOffset + ring];
    let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
    next = select(${N} + 1u, ringStart, ${N} + 1u >= ringEnd);
    let start = ${F(N)};
    let end = ${F(`next`)};
    let rasterExtent = getRasterExtent();
    if (rasterExtent.valid && isFinitePosition(start) && isFinitePosition(end)) {
      let low = getRowThreshold(min(start.y, end.y), rasterExtent);
      let high = getRowThreshold(max(start.y, end.y), rasterExtent);
      count = high - min(low, high);
      ${j?`// Select longitude strips, retaining off-grid crossings to preserve even-odd parity.
      let gridMaximumX = rasterExtent.origin.x + f32(WIDTH) * rasterExtent.cellSize.x;
      if (gridMaximumX <= longitudeShift - 180.0 || rasterExtent.origin.x >= longitudeShift + 180.0) {
        count = 0u;
        next = ${x};
      }`:``}
    } else {
      next = ${x};
    }
  } else {
    polygon = ${x};
  }
  edgeCounts[edgeCountsOffset + index] = count;
  edgeNext[edgeNextOffset + index] = next;
  edgePolygons[edgePolygonsOffset + index] = polygon;`}));let q=o(e,`${r}-edge-offsets`,`uint32`,M);B.push(...new s({id:`${r}-edge-scan`,input:W,output:q,mode:`exclusive`}).getCommandNodes(e));let J=o(e,`${r}-total`,`uint32`,1),oe=[{name:`total`,view:J,type:`u32`,access:`read`},{name:`overflowOut`,view:E,type:`u32`,access:`read_write`}];D&&oe.push({name:`crossingCountOut`,view:D,type:`u32`,access:`read_write`}),B.push(...a(e,{id:r,operation:b,counts:W,offsets:q,rowCount:M,total:J}),l(e,{id:`${r}-publish`,operation:b,variant:`publish`,bindings:oe,invocationCount:1,declarations:`const LAST_EDGE: u32 = ${A-1}u;
const CAPACITY: u32 = ${I}u;`,body:`let crossings = total[totalOffset];
  overflowOut[overflowOutOffset] = select(0u, 1u, crossings > CAPACITY);
  ${D?`crossingCountOut[crossingCountOutOffset] = crossings;`:``}`}));let Y=this.useRasterLocalIntersections,se=Y?`
  let lowerOffset = lower - rasterExtent.origin;
  let edgeDelta = upper - lower;`:``,ce=Y?`
    let centerOffsetY = (f32(row) + 0.5) * rasterExtent.cellSize.y;
    let t = clamp((centerOffsetY - lowerOffset.y) / edgeDelta.y, 0.0, 1.0);
    let crossingOffsetX = lowerOffset.x + edgeDelta.x * t;
    let column = u32(clamp(ceil(crossingOffsetX / rasterExtent.cellSize.x - 0.5), 0.0, f32(WIDTH)));`:`
    let centerY = rasterExtent.origin.y + (f32(row) + 0.5) * rasterExtent.cellSize.y;
    let t = clamp((centerY - lower.y) / (upper.y - lower.y), 0.0, 1.0);
    // The cell size is positive. Preserve the rounded world crossing before subtracting origin.
    let signMask = bitcast<u32>(rasterExtent.cellSize.x) & 0x80000000u;
    let crossingX = bitcast<f32>(bitcast<u32>(lower.x + (upper.x - lower.x) * t) ^ signMask);
    let column = u32(clamp(ceil((crossingX - rasterExtent.origin.x) / rasterExtent.cellSize.x - 0.5), 0.0, f32(WIDTH)));`;B.push(l(e,{id:`${r}-emit`,operation:b,variant:`emit${j?`-longitude-latitude`:``}${Y?`-raster-local`:``}`,bindings:[{name:`positions`,view:S,type:`f32`,access:`read`},{name:`extent`,view:_,type:`f32`,access:`read`},{name:`total`,view:J,type:`u32`,access:`read`},{name:`edgeNext`,view:G,type:`u32`,access:`read`},{name:`edgePolygons`,view:K,type:`u32`,access:`read`},{name:`edgeOffsets`,view:q,type:`u32`,access:`read`},{name:`primary`,view:V,type:`u32`,access:`read_write`},{name:`secondary`,view:H,type:`u32`,access:`read_write`}],invocationCount:M,declarations:`${z}
${ae}`,body:`// The uint32 edge scan may have wrapped. Never write any slots on overflow.
  if (total[totalOffset] > CAPACITY) {
    return;
  }
  let next = edgeNext[edgeNextOffset + index];
  if (next == ${x}) {
    return;
  }
  let polygon = edgePolygons[edgePolygonsOffset + index];
  let rasterExtent = getRasterExtent();
  ${P}
  let first = ${F(N)};
  let second = ${F(`next`)};
  // Orient bottom to top so both traversal directions compute bitwise identical crossings.
  let lower = select(second, first, first.y < second.y);
  let upper = select(first, second, first.y < second.y);
  let firstRow = getRowThreshold(lower.y, rasterExtent);
  // Recompute the span length here so the saturated total fits in the eight storage bindings.
  let count = getRowThreshold(upper.y, rasterExtent) - firstRow;${se}
  let base = edgeOffsets[edgeOffsetsOffset + index];
  for (var step = 0u; step < count; step++) {
    let slot = base + step;
    if (slot >= CAPACITY) {
      break;
    }
    let row = firstRow + step;
    // First column whose center is at or right of the crossing.${ce}
    let rowColumn = row * ROW_STRIDE + column;
    if (SINGLE_SORT) {
      primary[primaryOffset + slot] = (polygon << ROW_COLUMN_BITS) | rowColumn;
      secondary[secondaryOffset + slot] = rowColumn;
    } else {
      primary[primaryOffset + slot] = rowColumn;
      secondary[secondaryOffset + slot] = polygon;
    }
  }`}));let X=o(e,`${r}-sorted-keys`,`uint32`,I),Z=o(e,`${r}-sorted-values`,`uint32`,I),Q,$;if(g)B.push(...new c({id:`${r}-sort`,keys:V,values:H,outputKeys:X,outputValues:Z,keyBits:d(u)+R}).getCommandNodes(e)),Q=X,$=Z;else{let t=o(e,`${r}-polygon-keys`,`uint32`,I),n=o(e,`${r}-row-columns`,`uint32`,I);B.push(...new c({id:`${r}-sort-row-column`,keys:V,values:H,outputKeys:X,outputValues:Z,keyBits:d(L)}).getCommandNodes(e),...new c({id:`${r}-sort-polygon`,keys:Z,values:X,outputKeys:t,outputValues:n,keyBits:d(u)}).getCommandNodes(e)),Q=t,$=n}let le=`fn getRecordPolygon(record: u32) -> u32 {
  let key = recordKeys[recordKeysOffset + record];
  return select(key, key >> ROW_COLUMN_BITS, SINGLE_SORT);
}
fn getRecordRowColumn(record: u32) -> u32 {
  return recordRowColumns[recordRowColumnsOffset + record];
}`,ue=o(e,`${r}-segment-flags`,`uint32`,I),de=o(e,`${r}-ones`,`uint32`,I),fe=o(e,`${r}-ranks`,`uint32`,I);return B.push(l(e,{id:`${r}-segments`,operation:b,variant:`segments`,bindings:[{name:`recordKeys`,view:Q,type:`u32`,access:`read`},{name:`recordRowColumns`,view:$,type:`u32`,access:`read`},{name:`segmentFlags`,view:ue,type:`u32`,access:`read_write`},{name:`ones`,view:de,type:`u32`,access:`read_write`}],invocationCount:I,declarations:`${z}
${le}`,body:`var isHead = index == 0u;
  if (!isHead) {
    isHead = getRecordPolygon(index) != getRecordPolygon(index - 1u) ||
      getRecordRowColumn(index) / ROW_STRIDE != getRecordRowColumn(index - 1u) / ROW_STRIDE;
  }
  segmentFlags[segmentFlagsOffset + index] = select(0u, 1u, isHead);
  ones[onesOffset + index] = 1u;`})),B.push(...new s({id:`${r}-rank-scan`,input:de,output:fe,mode:`exclusive`,segmentFlags:ue}).getCommandNodes(e)),B.push(l(e,{id:`${r}-fill`,operation:b,variant:`fill`,bindings:[{name:`recordKeys`,view:Q,type:`u32`,access:`read`},{name:`recordRowColumns`,view:$,type:`u32`,access:`read`},{name:`ranks`,view:fe,type:`u32`,access:`read`},{name:`featureOffsets`,view:i.featureOffsets,type:`u32`,access:`read`},{name:`total`,view:J,type:`u32`,access:`read`},{name:`extent`,view:_,type:`f32`,access:`read`},{name:`zonesOut`,view:w,type:`atomic<u32>`,access:`read_write`}],invocationCount:I-1,declarations:`${z}
${y}
${le}
${v(`findFeature`,`featureOffsets`,m)}`,body:`if (total[totalOffset] > CAPACITY || (ranks[ranksOffset + index] & 1u) != 0u) {
    return;
  }
  let polygon = getRecordPolygon(index);
  if (polygon >= POLYGON_COUNT || getRecordPolygon(index + 1u) != polygon) {
    return;
  }
  let start = getRecordRowColumn(index);
  let end = getRecordRowColumn(index + 1u);
  let row = start / ROW_STRIDE;
  if (end / ROW_STRIDE != row) {
    return;
  }
  let feature = findFeature(polygon);
  let rowBase = getStoredRow(row, getRasterExtent()) * WIDTH;
  for (var column = start % ROW_STRIDE; column < end % ROW_STRIDE; column++) {
    atomicMin(&zonesOut[zonesOutOffset + rowBase + column], feature);
  }`})),T&&B.push(l(e,{id:`${r}-boundary`,operation:b,variant:j?`boundary-longitude-latitude`:`boundary`,bindings:[{name:`positions`,view:S,type:`f32`,access:`read`},{name:`extent`,view:_,type:`f32`,access:`read`},{name:`edgeNext`,view:G,type:`u32`,access:`read`},{name:`boundaryOut`,view:T,type:`atomic<u32>`,access:`read_write`}],invocationCount:M,declarations:`${z}
${y}
// Cell padding that keeps the marking conservative under float32 rounding: a fixed part plus
// about 8 ulps of the largest magnitude involved, in cell units.
const BASE_PADDING: f32 = 1e-3;
const RELATIVE_PADDING: f32 = 1e-6;
fn loadPosition(vertex: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
fn clampCell(value: f32, limit: u32) -> i32 {
  return i32(clamp(floor(value), -1.0, f32(limit)));
}`,body:`let next = edgeNext[edgeNextOffset + index];
  if (next == ${x}) {
    return;
  }
  let rasterExtent = getRasterExtent();
  ${P}
  let startPosition = ${F(N)};
  let endPosition = ${F(`next`)};
  // Edge in cell units.
  let start = (startPosition - rasterExtent.origin) / rasterExtent.cellSize;
  let end = (endPosition - rasterExtent.origin) / rasterExtent.cellSize;
  let magnitude = (max(abs(startPosition), abs(endPosition)) + abs(rasterExtent.origin)) / rasterExtent.cellSize;
  let padding = BASE_PADDING + RELATIVE_PADDING * max(magnitude.x, magnitude.y);
  let lower = select(end, start, start.y < end.y);
  let upper = select(start, end, start.y < end.y);
  let firstRow = max(clampCell(lower.y - padding, HEIGHT), 0);
  let lastRow = min(clampCell(upper.y + padding, HEIGHT), i32(HEIGHT) - 1);
  for (var row = firstRow; row <= lastRow; row++) {
    // x extent of the segment inside the padded row slab.
    var slabX = vec2<f32>(lower.x, upper.x);
    let deltaY = upper.y - lower.y;
    if (deltaY > 0.0) {
      let t0 = clamp((f32(row) - padding - lower.y) / deltaY, 0.0, 1.0);
      let t1 = clamp((f32(row + 1) + padding - lower.y) / deltaY, 0.0, 1.0);
      slabX = vec2<f32>(lower.x + (upper.x - lower.x) * t0, lower.x + (upper.x - lower.x) * t1);
    }
    let firstColumn = max(clampCell(min(slabX.x, slabX.y) - padding, WIDTH), 0);
    let lastColumn = min(clampCell(max(slabX.x, slabX.y) + padding, WIDTH), i32(WIDTH) - 1);
    for (var column = firstColumn; column <= lastColumn; column++) {
      atomicStore(&boundaryOut[boundaryOutOffset + getStoredRow(u32(row), rasterExtent) * WIDTH + u32(column)], 1u);
    }
  }`})),B}};export{C as n,w as t};