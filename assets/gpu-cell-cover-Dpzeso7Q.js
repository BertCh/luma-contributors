import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./cell-construction-snapshot-BWI0c0_F.js";import{i as n,r}from"./cell-dispatch-validation--MeYF3T2.js";import{t as i}from"./common-BvC4CAOY.js";import{d as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{d as s,i as c,o as l,r as u}from"./s2-hilbert-tables-D0rMRerU.js";import{t as d}from"./dggs-DHUGOOTR.js";import{r as f,s as p,t as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as g,r as _}from"./gpu-cell-geometry-JGsTKtPP.js";import{i as v,n as y,r as b,t as x}from"./s2-covering-support-Dggs18Wm.js";import{t as S}from"./lon-lat-ring-wgsl-Dipgc8Pt.js";import{n as C,t as w}from"./exact-geometry-wgsl-CRlROAfp.js";import{n as T}from"./exact-orientation-wgsl-Dp1z44NC.js";import{i as E}from"./gpu-point-to-cell-C0ltrvVT.js";import{i as D,n as O,r as k,t as A}from"./polygon-edge-slabs-9tNOwXgl.js";import{t as ee}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{a as te}from"./sorted-segment-sums-CXGMYNg_.js";import{b as j,i as M,n as N,r as ne}from"./spatial-context-DmS4L1rK.js";import{D as P,O as F,_ as I,f as L,j as R,v as z,w as B}from"./gpu-contributor-utils-OuVhDNj4.js";var V=[3.7,.56,.5,.32,.12,.046,.017,.0066,.00245,94e-5,35e-5,...[1,2,3,4,5].map(e=>35e-5/Math.sqrt(7)**e)].map(e=>Math.fround(.5*e)),H=2**20,re=4e-5,U=1e-6,ie=2e-4,W=3e-5,G=6e-5;function K(e,t,n){let r=Math.max(e,1);return t?r*8+3*t.slotCapacity*8:r*n}var q=`0xffffffffu`;function ae(e,t,n,r){let i=n.length,s=a(e,`${t}-wraps`,`uint32`,i),c=a(e,`${t}-wrap-counts`,`uint32`,i);return[...new o({id:t,input:n,output:r,mode:`exclusive`}).getCommandNodes(e),p(e,{id:`${t}-wrap-flags`,operation:`GPUCellCover`,variant:`saturated-scan-flags`,bindings:[{name:`starts`,view:r,type:`u32`,access:`read`},{name:`wraps`,view:s,type:`u32`,access:`read_write`}],invocationCount:i,body:`var wrapped = false;
  if (index > 0u) {
    wrapped = starts[startsOffset + index] < starts[startsOffset + index - 1u];
  }
  wraps[wrapsOffset + index] = select(0u, 1u, wrapped);`}),...new o({id:`${t}-wrap-scan`,input:s,output:c,mode:`inclusive`}).getCommandNodes(e),p(e,{id:`${t}-saturate`,operation:`GPUCellCover`,variant:`saturated-scan-saturate`,bindings:[{name:`wrapCounts`,view:c,type:`u32`,access:`read`},{name:`starts`,view:r,type:`u32`,access:`read_write`}],invocationCount:i,body:`if (wrapCounts[wrapCountsOffset + index] != 0u) {
    starts[startsOffset + index] = 0xffffffffu;
  }`})]}function J(e,t,n){return`
fn ${e}(value: u32) -> u32 {
  var low = 0u;
  var high = ${n}u;
  while (low < high) {
    let middle = (low + high) >> 1u;
    if (${t}[${t}Offset + middle] <= value) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low == 0u) { return ${q}; }
  let range = low - 1u;
  if (value >= ${t}[${t}Offset + range + 1u]) { return ${q}; }
  return range;
}`}function oe(e){let t=`
const X_SLACK_BASE: f32 = ${h(re)};
const X_SLACK_RELATIVE: f32 = ${h(U)};
fn coverFloorToInt(value: f32) -> i32 { return i32(clamp(floor(value), -2.0e9, 2.0e9)); }
fn coverCeilToInt(value: f32) -> i32 { return i32(clamp(ceil(value), -2.0e9, 2.0e9)); }
`;if(e.family===`quadbin`){let n=e.resolution;return`${t}${u}${c}
const TILE_WIDTH: f32 = ${h(45*2**(3-n))};
const ROW_SCALE: f32 = ${h(2**(1-n))};
const PI: f32 = 3.14159265358979;
const RESOLUTION: u32 = ${n}u;
const Y_SLACK: f32 = ${h(ie)};
fn coverTileLatitude(row: f32) -> f32 {
  let t = PI * (1.0 - row * ROW_SCALE);
  return (2.0 * atan(exp(t)) - PI * 0.5) * 57.29577951308232;
}
fn coverRowCount(rb: u32) -> u32 { return ranges[rb + 3u]; }
fn coverColumnCount(rb: u32) -> u32 { return ranges[rb + 2u]; }
fn coverRowLine(rb: u32, row: u32) -> f32 {
  return coverTileLatitude(f32(ranges[rb + 1u] + row) + 0.5);
}
fn coverRowBand(rb: u32, row: u32) -> vec2f {
  let y = ranges[rb + 1u] + row;
  return vec2f(coverTileLatitude(f32(y + 1u)) - Y_SLACK, coverTileLatitude(f32(y)) + Y_SLACK);
}
fn coverEdgeRows(rb: u32, lowY: f32, highY: f32) -> vec2i {
  let origin = i32(ranges[rb + 1u]);
  let first = i32(quadbinGetTileY(highY + Y_SLACK, RESOLUTION)) - origin - 1;
  let last = i32(quadbinGetTileY(lowY - Y_SLACK, RESOLUTION)) - origin + 1;
  return vec2i(max(first, 0), min(last, i32(ranges[rb + 3u]) - 1));
}
fn coverColumnRange(rb: u32, lowX: f32, highX: f32) -> vec2i {
  let origin = i32(ranges[rb]);
  let first = coverFloorToInt((lowX - X_SLACK_BASE + 180.0) / TILE_WIDTH) - 1 - origin;
  let last = coverFloorToInt((highX + X_SLACK_BASE + 180.0) / TILE_WIDTH) + 1 - origin;
  return vec2i(max(first, 0), min(last, i32(ranges[rb + 2u]) - 1));
}
`}let n=V[e.resolution];return`${t}
const LATTICE_SPACING: f32 = ${h(n)};
const Y_SLACK: f32 = ${h(W)};
const X_MARGIN_SLACK: f32 = ${h(G)};
fn coverRowCount(rb: u32) -> u32 { return ranges[rb + 1u]; }
fn coverColumnCount(rb: u32) -> u32 { return ranges[rb]; }
fn coverOriginLng(rb: u32) -> f32 { return bitcast<f32>(ranges[rb + 2u]); }
fn coverOriginLat(rb: u32) -> f32 { return bitcast<f32>(ranges[rb + 3u]); }
fn coverSpacingLng(rb: u32) -> f32 { return bitcast<f32>(ranges[rb + 4u]); }
fn coverRowLine(rb: u32, row: u32) -> f32 {
  return coverOriginLat(rb) + f32(row) * LATTICE_SPACING;
}
// An accepted cell's centre rounds to its lattice row: its latitude is within half a spacing of the
// row line, plus the f32 error of the rounding quotient (3e-7 of a spacing per row) and of the line.
fn coverRowHalfBand(rb: u32) -> f32 {
  return LATTICE_SPACING * (0.501 + 3.0e-7 * f32(ranges[rb + 1u])) + Y_SLACK;
}
fn coverRowBand(rb: u32, row: u32) -> vec2f {
  let line = coverRowLine(rb, row);
  let half = coverRowHalfBand(rb);
  return vec2f(line - half, line + half);
}
fn coverEdgeRows(rb: u32, lowY: f32, highY: f32) -> vec2i {
  let origin = coverOriginLat(rb);
  let half = coverRowHalfBand(rb);
  let first = coverFloorToInt((lowY - half - origin) / LATTICE_SPACING) - 1;
  let last = coverCeilToInt((highY + half - origin) / LATTICE_SPACING) + 1;
  return vec2i(max(first, 0), min(last, i32(ranges[rb + 1u]) - 1));
}
fn coverColumnMargin(rb: u32) -> f32 {
  return coverSpacingLng(rb) * (0.501 + 3.0e-7 * f32(ranges[rb])) + X_MARGIN_SLACK;
}
fn coverColumnRange(rb: u32, lowX: f32, highX: f32) -> vec2i {
  let origin = coverOriginLng(rb);
  let spacing = coverSpacingLng(rb);
  let margin = coverColumnMargin(rb) + X_SLACK_BASE;
  let first = coverFloorToInt((lowX - margin - origin) / spacing) - 1;
  let last = coverCeilToInt((highX + margin - origin) / spacing) + 1;
  return vec2i(max(first, 0), min(last, i32(ranges[rb]) - 1));
}
`}var se=`
fn coverSortableKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn coverFromSortableKey(key: u32) -> f32 {
  return bitcast<f32>(select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u));
}
`,ce=`${se}
fn coverGetVertex(vertex: u32) -> vec2f {
  let base = positionsOffset + 2u * vertex;
  return vec2f(positions[base], positions[base + 1u]);
}

/** (valid, xLow, xHigh): x extent of the part of edge a-b inside the latitude band, with slack. */
fn coverClipEdge(a: vec2f, b: vec2f, band: vec2f) -> vec3f {
  let aIsLower = a.y <= b.y;
  let lower = select(b, a, aIsLower);
  let upper = select(a, b, aIsLower);
  if ((upper.y < band.x) || (lower.y > band.y)) {
    return vec3f(0.0, 0.0, 0.0);
  }
  var x0 = lower.x;
  var x1 = upper.x;
  let dy = upper.y - lower.y;
  if (dy > 0.0) {
    let dx = upper.x - lower.x;
    x0 = lower.x + dx * clamp((band.x - lower.y) / dy, 0.0, 1.0);
    x1 = lower.x + dx * clamp((band.y - lower.y) / dy, 0.0, 1.0);
  }
  let slack = X_SLACK_BASE + X_SLACK_RELATIVE * abs(upper.x - lower.x);
  return vec3f(1.0, min(x0, x1) - slack, max(x0, x1) + slack);
}

/** x where edge a-b crosses latitude line; only called when (a.y <= line) != (b.y <= line). */
fn coverGetCrossing(a: vec2f, b: vec2f, line: f32) -> f32 {
  let aIsLower = a.y <= b.y;
  let lower = select(b, a, aIsLower);
  let upper = select(a, b, aIsLower);
  let t = clamp((line - lower.y) / (upper.y - lower.y), 0.0, 1.0);
  return lower.x + (upper.x - lower.x) * t;
}

`;function Y(e,t,n){let{id:r,featureCount:i,candidateCapacity:s,positions:c}=t,{slotCapacity:l,force:u}=t.scanline,{counts:d,ranges:f}=n,g=`GPUCellCover`,_=c.length,v=3*l,y=`rangesOffset + ${i}u * 8u`,b=[],x=oe(t),S=e=>`${r}-scanline-${e}`,C=(t,n)=>a(e,S(t),`uint32`,Math.max(n,1)),w=`const FEATURE_COUNT: u32 = ${i}u;
const VERTEX_COUNT: u32 = ${_}u;
const STRIDE: u32 = 8u;
const SLOT_CAPACITY: u32 = ${l}u;
const INVALID_ROW: u32 = ${l}u;`,T=[{name:`positions`,view:c,type:`f32`,access:`read`}],E=C(`edge-feature`,_+1),D=C(`edge-next`,_+1);b.push(p(e,{id:S(`edges`),operation:g,variant:`scanline-edges`,bindings:[{name:`ringOffsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`},{name:`ranges`,view:f,type:`u32`,access:`read`},{name:`counts`,view:d,type:`u32`,access:`read`},{name:`edgeFeature`,view:E,type:`u32`,access:`read_write`},{name:`edgeNext`,view:D,type:`u32`,access:`read_write`}],invocationCount:_+1,declarations:`${w}
${J(`coverFindRing`,`ringOffsets`,t.ringOffsets.length-1)}
${J(`coverFindPolygon`,`polygonOffsets`,t.polygonOffsets.length-1)}
${J(`coverFindFeatureOfPolygon`,`featureOffsets`,i)}`,body:`var feature = ${q};
  var next = ${q};
  if (index < VERTEX_COUNT) {
    let ring = coverFindRing(index);
    if (ring != ${q}) {
      let polygon = coverFindPolygon(ring);
      if (polygon != ${q}) {
        let candidate = coverFindFeatureOfPolygon(polygon);
        if (candidate != ${q}) {
          let rb = rangesOffset + candidate * STRIDE;
          // Non-finite vertices (flag bit 0) or no lattice: the feature keeps the bounding box.
          if (counts[countsOffset + candidate] > 0u && (ranges[rb + 5u] & 1u) == 0u) {
            let ringStart = ringOffsets[ringOffsetsOffset + ring];
            let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
            feature = candidate;
            next = select(index + 1u, ringStart, (index + 1u) >= ringEnd);
          }
        }
      }
    }
  }
  edgeFeature[edgeFeatureOffset + index] = feature;
  edgeNext[edgeNextOffset + index] = next;`}));let O=C(`edge-slots`,_+1),k=C(`demand`,2*i);b.push(m(e,{id:S(`clear-demand`),operation:g,view:k,type:`u32`,value:`0u`}),p(e,{id:S(`rows`),operation:g,variant:`scanline-rows`,bindings:[...T,{name:`ranges`,view:f,type:`u32`,access:`read`},{name:`edgeFeature`,view:E,type:`u32`,access:`read`},{name:`edgeNext`,view:D,type:`u32`,access:`read`},{name:`edgeSlots`,view:O,type:`u32`,access:`read_write`},{name:`demand`,view:k,type:`atomic<u32>`,access:`read_write`}],invocationCount:_+1,declarations:`${w}
${x}${ce}`,body:`var count = 0u;
  let feature = edgeFeature[edgeFeatureOffset + index];
  if (feature != ${q}) {
    let a = coverGetVertex(index);
    let b = coverGetVertex(edgeNext[edgeNextOffset + index]);
    let rows = coverEdgeRows(rangesOffset + feature * STRIDE, min(a.y, b.y), max(a.y, b.y));
    if (rows.x <= rows.y) {
      count = u32(rows.y - rows.x + 1);
      // Exact 64-bit total: a wrapped low word carries one into the high word.
      let before = atomicAdd(&demand[demandOffset + 2u * feature], count);
      if (before + count < before) {
        atomicAdd(&demand[demandOffset + 2u * feature + 1u], 1u);
      }
    }
  }
  edgeSlots[edgeSlotsOffset + index] = count;`}));let A=C(`cost`,i+1),j=C(`cost-starts`,i+1);b.push(p(e,{id:S(`choose`),operation:g,variant:`scanline-choose`,bindings:[{name:`counts`,view:d,type:`u32`,access:`read`},{name:`ranges`,view:f,type:`u32`,access:`read`},{name:`demand`,view:k,type:`u32`,access:`read`},{name:`cost`,view:A,type:`u32`,access:`read_write`}],invocationCount:i+1,declarations:`${w}
const FORCE: bool = ${u};
const COST_RATIO: f32 = ${h(4)};
${x}`,body:`var featureCost = 0u;
  if (index < FEATURE_COUNT) {
    let rb = rangesOffset + index * STRIDE;
    if (counts[countsOffset + index] > 0u && (ranges[rb + 5u] & 1u) == 0u) {
      let rows = coverRowCount(rb);
      let slots = select(demand[demandOffset + 2u * index], 0xffffffffu, (demand[demandOffset + 2u * index + 1u] != 0u));
      let cells = f32(rows) * f32(coverColumnCount(rb));
      // Work of the scanline enumeration (events and runs per row, one slot per edge row) against
      // the cells of the bounding box. The row count and the slots must also fit the stage.
      let cheaper = cells > COST_RATIO * (2.0 * f32(rows) + f32(slots));
      if ((FORCE || cheaper) && rows <= SLOT_CAPACITY && slots <= SLOT_CAPACITY) {
        featureCost = min(slots + rows, SLOT_CAPACITY + 1u);
      }
    }
  }
  cost[costOffset + index] = featureCost;`}),...ae(e,S(`cost-scan`),A,j));let M=C(`count-carry`,i);b.push(p(e,{id:S(`select`),operation:g,variant:`scanline-select`,bindings:[{name:`counts`,view:d,type:`u32`,access:`read_write`},{name:`ranges`,view:f,type:`u32`,access:`read_write`},{name:`cost`,view:A,type:`u32`,access:`read`},{name:`costStarts`,view:j,type:`u32`,access:`read`},{name:`countCarry`,view:M,type:`u32`,access:`read_write`}],invocationCount:i,declarations:w,body:`let rb = rangesOffset + index * STRIDE;
  countCarry[countCarryOffset + index] = 0u;
  let featureCost = cost[costOffset + index];
  // costStarts saturates at 0xffffffff, so compare without forming the possibly wrapping sum.
  let costStart = costStarts[costStartsOffset + index];
  let selected = featureCost > 0u && featureCost <= SLOT_CAPACITY && costStart <= SLOT_CAPACITY - featureCost;
  ranges[rb + 5u] = (ranges[rb + 5u] & 1u) | select(0u, 2u, selected);
  ranges[rb + 6u] = 0u;
  ranges[rb + 7u] = 0u;
  if (selected) {
    counts[countsOffset + index] = 0u;
  }`}));let N=C(`edge-offsets`,_+1);b.push(p(e,{id:S(`slots`),operation:g,variant:`scanline-slots`,bindings:[{name:`ranges`,view:f,type:`u32`,access:`read`},{name:`edgeFeature`,view:E,type:`u32`,access:`read`},{name:`edgeSlots`,view:O,type:`u32`,access:`read_write`}],invocationCount:_+1,declarations:w,body:`let feature = edgeFeature[edgeFeatureOffset + index];
  if (feature == ${q} || (ranges[rangesOffset + feature * STRIDE + 5u] & 2u) == 0u) {
    edgeSlots[edgeSlotsOffset + index] = 0u;
  }`}),...new o({id:S(`edge-scan`),input:O,output:N,mode:`exclusive`}).getCommandNodes(e));let ne=C(`event-row`,v),P=C(`event-position`,v);b.push(p(e,{id:S(`events`),operation:g,variant:`scanline-events`,bindings:[...T,{name:`ranges`,view:f,type:`u32`,access:`read`},{name:`edgeFeature`,view:E,type:`u32`,access:`read`},{name:`edgeNext`,view:D,type:`u32`,access:`read`},{name:`edgeOffsets`,view:N,type:`u32`,access:`read`},{name:`costStarts`,view:j,type:`u32`,access:`read`},{name:`eventRow`,view:ne,type:`u32`,access:`read_write`},{name:`eventPosition`,view:P,type:`u32`,access:`read_write`}],invocationCount:l,declarations:`${w}
${x}${ce}`,body:`var rowOpen = INVALID_ROW;
  var rowClose = INVALID_ROW;
  var rowCross = INVALID_ROW;
  var keyOpen = 0u;
  var keyClose = 0u;
  var keyCross = 0u;
  if (index < edgeOffsets[edgeOffsetsOffset + VERTEX_COUNT]) {
    // The edge owning slot index: the last edge whose first slot is at most index.
    var low = 0u;
    var high = VERTEX_COUNT;
    while (low < high) {
      let middle = (low + high) >> 1u;
      if (edgeOffsets[edgeOffsetsOffset + middle] <= index) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    let edge = low - 1u;
    let feature = edgeFeature[edgeFeatureOffset + edge];
    if (feature != ${q}) {
      let rb = rangesOffset + feature * STRIDE;
      let a = coverGetVertex(edge);
      let b = coverGetVertex(edgeNext[edgeNextOffset + edge]);
      let rows = coverEdgeRows(rb, min(a.y, b.y), max(a.y, b.y));
      let row = rows.x + i32(index - edgeOffsets[edgeOffsetsOffset + edge]);
      if (row <= rows.y) {
        let rowKey = costStarts[costStartsOffset + feature] + u32(row);
        let clip = coverClipEdge(a, b, coverRowBand(rb, u32(row)));
        if (clip.x > 0.0) {
          rowOpen = rowKey;
          rowClose = rowKey;
          keyOpen = coverSortableKey(clip.y);
          keyClose = coverSortableKey(clip.z);
        }
        let line = coverRowLine(rb, u32(row));
        if ((a.y <= line) != (b.y <= line)) {
          rowCross = rowKey;
          keyCross = coverSortableKey(coverGetCrossing(a, b, line));
        }
      }
    }
  }
  let base = 3u * index;
  eventRow[eventRowOffset + base] = rowOpen;
  eventRow[eventRowOffset + base + 1u] = rowClose;
  eventRow[eventRowOffset + base + 2u] = rowCross;
  eventPosition[eventPositionOffset + base] = keyOpen;
  eventPosition[eventPositionOffset + base + 1u] = keyClose;
  eventPosition[eventPositionOffset + base + 2u] = keyCross;`}));let F=C(`event-ids`,v);b.push(p(e,{id:S(`iota`),operation:g,variant:`scanline-iota`,bindings:[{name:`eventIds`,view:F,type:`u32`,access:`read_write`}],invocationCount:v,body:`eventIds[eventIdsOffset + index] = index;`}));let I=ee(e,{id:S(`sort`),operation:g,indices:F,keys:[{view:ne,keyBits:te(l)},{view:P}]});b.push(...I.nodes);let L=I.sortedIndices,R=I.sortedPrimaryKeys,z=C(`depth-delta`,v),B=C(`crossing-flag`,v),V=C(`segment-flags`,v),H=C(`depth-sum`,v),re=C(`crossing-sum`,v);b.push(p(e,{id:S(`flags`),operation:g,variant:`scanline-flags`,bindings:[{name:`sortedIndices`,view:L,type:`u32`,access:`read`},{name:`sortedRows`,view:R,type:`u32`,access:`read`},{name:`depthDelta`,view:z,type:`u32`,access:`read_write`},{name:`crossingFlag`,view:B,type:`u32`,access:`read_write`},{name:`segmentFlags`,view:V,type:`u32`,access:`read_write`}],invocationCount:v,declarations:w,body:`let row = sortedRows[sortedRowsOffset + index];
  let valid = row < INVALID_ROW;
  // Event e is slot e / 3: kind 0 opens a span, 1 closes it, 2 is a crossing.
  let kind = sortedIndices[sortedIndicesOffset + index] % 3u;
  var head = index == 0u;
  if (!head) {
    head = row != sortedRows[sortedRowsOffset + index - 1u];
  }
  segmentFlags[segmentFlagsOffset + index] = select(0u, 1u, head);
  depthDelta[depthDeltaOffset + index] = select(0u, select(0u, select(0xffffffffu, 1u, (kind == 0u)), (kind < 2u)), valid);
  crossingFlag[crossingFlagOffset + index] = select(0u, 1u, (valid && kind == 2u));`}),...new o({id:S(`depth-scan`),input:z,output:H,mode:`inclusive`,segmentFlags:V}).getCommandNodes(e),...new o({id:S(`crossing-scan`),input:B,output:re,mode:`inclusive`,segmentFlags:V}).getCommandNodes(e));let U=C(`covered`,v),ie=C(`gap-columns`,2*v);b.push(p(e,{id:S(`cover-state`),operation:g,variant:`scanline-cover-state`,bindings:[{name:`sortedRows`,view:R,type:`u32`,access:`read`},{name:`depthSum`,view:H,type:`u32`,access:`read`},{name:`crossingSum`,view:re,type:`u32`,access:`read`},{name:`covered`,view:U,type:`u32`,access:`read_write`}],invocationCount:v,declarations:`${w}
const EVENT_COUNT: u32 = ${v}u;`,body:`let row = sortedRows[sortedRowsOffset + index];
  var keep = false;
  // Depth is never negative after all events of one position, so nonzero means a span covers.
  if (row < INVALID_ROW && (index + 1u) < EVENT_COUNT && sortedRows[sortedRowsOffset + index + 1u] == row) {
    keep = depthSum[depthSumOffset + index] != 0u || (crossingSum[crossingSumOffset + index] & 1u) != 0u;
  }
  covered[coveredOffset + index] = select(0u, 1u, keep);`}),p(e,{id:S(`gaps`),operation:g,variant:`scanline-gaps`,bindings:[{name:`sortedIndices`,view:L,type:`u32`,access:`read`},{name:`sortedRows`,view:R,type:`u32`,access:`read`},{name:`eventPosition`,view:P,type:`u32`,access:`read`},{name:`ranges`,view:f,type:`u32`,access:`read`},{name:`costStarts`,view:j,type:`u32`,access:`read`},{name:`covered`,view:U,type:`u32`,access:`read_write`},{name:`gapColumns`,view:ie,type:`u32`,access:`read_write`}],invocationCount:v,declarations:`${w}
${x}${se}
${J(`coverFindCostFeature`,`costStarts`,i)}`,body:`if (covered[coveredOffset + index] == 0u) {
    return;
  }
  let lowKey = eventPosition[eventPositionOffset + sortedIndices[sortedIndicesOffset + index]];
  let highKey = eventPosition[eventPositionOffset + sortedIndices[sortedIndicesOffset + index + 1u]];
  var keep = 0u;
  // Zero-length gaps add no cell the neighbouring gaps and spans do not already contain.
  if (lowKey < highKey) {
    let feature = coverFindCostFeature(sortedRows[sortedRowsOffset + index]);
    let columns = coverColumnRange(rangesOffset + feature * STRIDE, coverFromSortableKey(lowKey), coverFromSortableKey(highKey));
    if (columns.x <= columns.y) {
      keep = 1u;
      gapColumns[gapColumnsOffset + 2u * index] = u32(columns.x);
      gapColumns[gapColumnsOffset + 2u * index + 1u] = u32(columns.y);
    }
  }
  covered[coveredOffset + index] = keep;`}));let W=C(`gap-slots`,v);b.push(...new o({id:S(`gap-scan`),input:U,output:W,mode:`exclusive`}).getCommandNodes(e),p(e,{id:S(`compact`),operation:g,variant:`scanline-compact`,bindings:[{name:`covered`,view:U,type:`u32`,access:`read`},{name:`gapSlots`,view:W,type:`u32`,access:`read`},{name:`sortedRows`,view:R,type:`u32`,access:`read`},{name:`gapColumns`,view:ie,type:`u32`,access:`read`},{name:`ranges`,view:f,type:`u32`,access:`read_write`}],invocationCount:v,declarations:w,body:`if (covered[coveredOffset + index] == 0u) {
    return;
  }
  let run = ${y} + gapSlots[gapSlotsOffset + index] * 8u;
  ranges[run] = sortedRows[sortedRowsOffset + index];
  ranges[run + 1u] = gapColumns[gapColumnsOffset + 2u * index];
  ranges[run + 2u] = gapColumns[gapColumnsOffset + 2u * index + 1u];`}));let G=C(`run-lengths`,v),K=C(`run-offsets`,v),Y=C(`run-flags`,v),X=`(gapSlots[gapSlotsOffset + ${v-1}u] + covered[coveredOffset + ${v-1}u])`;return b.push(p(e,{id:S(`runs`),operation:g,variant:`scanline-runs`,bindings:[{name:`ranges`,view:f,type:`u32`,access:`read_write`},{name:`costStarts`,view:j,type:`u32`,access:`read`},{name:`covered`,view:U,type:`u32`,access:`read`},{name:`gapSlots`,view:W,type:`u32`,access:`read`},{name:`runLengths`,view:G,type:`u32`,access:`read_write`},{name:`runFlags`,view:Y,type:`u32`,access:`read_write`}],invocationCount:v,declarations:`${w}
${J(`coverFindCostFeature`,`costStarts`,i)}`,body:`var runLength = 0u;
  var isHead = false;
  if (index < ${X}) {
    let run = ${y} + index * 8u;
    let rowKey = ranges[run];
    let columnLow = ranges[run + 1u];
    let columnHigh = ranges[run + 2u];
    let feature = coverFindCostFeature(rowKey);
    var start = columnLow;
    isHead = true;
    if (index > 0u) {
      let previous = run - 8u;
      let previousRow = ranges[previous];
      if (previousRow == rowKey) {
        start = max(start, ranges[previous + 2u] + 1u);
      }
      isHead = coverFindCostFeature(previousRow) != feature;
    }
    runLength = select(0u, columnHigh + 1u - start, (columnHigh >= start));
    ranges[run + 3u] = feature;
    ranges[run + 5u] = start;
    ranges[run + 6u] = rowKey - costStarts[costStartsOffset + feature];
  }
  runLengths[runLengthsOffset + index] = runLength;
  runFlags[runFlagsOffset + index] = select(0u, 1u, isHead);`}),...new o({id:S(`run-scan`),input:G,output:K,mode:`exclusive`,segmentFlags:Y}).getCommandNodes(e),p(e,{id:S(`finish`),operation:g,variant:`scanline-finish`,bindings:[{name:`ranges`,view:f,type:`atomic<u32>`,access:`read_write`},{name:`runOffsets`,view:K,type:`u32`,access:`read`},{name:`runLengths`,view:G,type:`u32`,access:`read`},{name:`covered`,view:U,type:`u32`,access:`read`},{name:`gapSlots`,view:W,type:`u32`,access:`read`},{name:`counts`,view:d,type:`atomic<u32>`,access:`read_write`},{name:`countCarry`,view:M,type:`atomic<u32>`,access:`read_write`}],invocationCount:v,declarations:w,body:`if (index >= ${X}) {
    return;
  }
  let run = ${y} + index * 8u;
  let feature = atomicLoad(&ranges[run + 3u]);
  atomicStore(&ranges[run + 4u], runOffsets[runOffsetsOffset + index]);
  let featureBase = rangesOffset + feature * STRIDE;
  if (index == 0u || atomicLoad(&ranges[run - 8u + 3u]) != feature) {
    atomicStore(&ranges[featureBase + 6u], index);
  }
  atomicAdd(&ranges[featureBase + 7u], 1u);
  // Exact 64-bit candidate count: a wrapped low word carries one into the high word.
  let runLength = runLengths[runLengthsOffset + index];
  let before = atomicAdd(&counts[countsOffset + feature], runLength);
  if (before + runLength < before) {
    atomicAdd(&countCarry[countCarryOffset + feature], 1u);
  }`}),p(e,{id:S(`clamp`),operation:g,variant:`scanline-clamp`,bindings:[{name:`ranges`,view:f,type:`u32`,access:`read_write`},{name:`counts`,view:d,type:`u32`,access:`read_write`},{name:`countCarry`,view:M,type:`u32`,access:`read`}],invocationCount:i,declarations:`${w}
const CAPACITY_PLUS_ONE: u32 = ${s+1}u;`,body:`let flagIndex = rangesOffset + index * STRIDE + 5u;
  if ((ranges[flagIndex] & 2u) != 0u) {
    counts[countsOffset + index] = min(counts[countsOffset + index], CAPACITY_PLUS_ONE);
    // 2^32 or more candidates: far beyond any capacity, and the 32-bit run offsets of the feature
    // wrapped. Its count saturates (candidate overflow) and it falls back to the bounding box.
    if (countCarry[countCarryOffset + index] != 0u) {
      counts[countsOffset + index] = CAPACITY_PLUS_ONE;
      ranges[flagIndex] = ranges[flagIndex] & 1u;
    }
  }`})),b}function X(e,t){let n=`rangesOffset + ${e}u * 8u`;return`var column = candidateLocal % ${t};
  var row = candidateLocal / ${t};
  if ((ranges[rangeBase + 5u] & 2u) != 0u) {
    // Runs of this feature are [first, first + runCount); offsets are local to the feature, and
    // the run holding the candidate is the last one that starts at or before it.
    let firstRun = ranges[rangeBase + 6u];
    var low = firstRun;
    var high = firstRun + ranges[rangeBase + 7u];
    while (low < high) {
      let middle = (low + high) >> 1u;
      if (ranges[${n} + middle * 8u + 4u] <= candidateLocal) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    let run = ${n} + (low - 1u) * 8u;
    column = ranges[run + 5u] + (candidateLocal - ranges[run + 4u]);
    row = ranges[run + 6u];
  }`}var Z=`GPUCellCover`,le={center:0,full:1,intersects:2},ue=2147483648,de=2e-4;function fe(e){return e.scanline?8:5}function pe(e){return[{name:`positions`,view:e.positions,type:`f32`,access:`read`},{name:`featureOffsets`,view:e.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:e.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:e.ringOffsets,type:`u32`,access:`read`}]}var me=`${T}
${w}
fn coverGetVertex(vertex: u32) -> vec2f {
  let rangeBase = positionsOffset + 2u * vertex;
  return vec2f(positions[rangeBase], positions[rangeBase + 1u]);
}

fn coverIsFinite(p: vec2f) -> bool {
  return isFiniteBits(p.x) && isFiniteBits(p.y) && abs(p.x) < 1e30 && abs(p.y) < 1e30;
}

/** Whether the closed segment a-b meets the open rectangle (lo, hi). */
fn coverSegmentHitsRect(a: vec2f, b: vec2f, lo: vec2f, hi: vec2f) -> bool {
  if (!coverIsFinite(a) || !coverIsFinite(b)) { return false; }
  var lower = -1e30;
  var upper = 1e30;
  let d = b - a;
  if (d.x == 0.0) {
    if (!(lo.x < a.x && a.x < hi.x)) { return false; }
  } else {
    let t1 = (lo.x - a.x) / d.x;
    let t2 = (hi.x - a.x) / d.x;
    lower = max(lower, min(t1, t2));
    upper = min(upper, max(t1, t2));
  }
  if (d.y == 0.0) {
    if (!(lo.y < a.y && a.y < hi.y)) { return false; }
  } else {
    let t1 = (lo.y - a.y) / d.y;
    let t2 = (hi.y - a.y) / d.y;
    lower = max(lower, min(t1, t2));
    upper = min(upper, max(t1, t2));
  }
  return lower < upper && lower < 1.0 && upper > 0.0;
}
`,Q=`${me}
${S}
struct CoverFeatureInfo {
  bounds: vec4f,
  vertexCount: u32,
  vertexBegin: u32,
  vertexEnd: u32,
  hasNonFinite: bool,
  hasCrossingEdge: bool
}

fn coverGetFeatureInfo(feature: u32) -> CoverFeatureInfo {
  var info = CoverFeatureInfo(vec4f(1e30, 1e30, -1e30, -1e30), 0u, 0u, 0u, false, false);
  var isFirstRing = true;
  let firstPolygon = featureOffsets[featureOffsetsOffset + feature];
  let endPolygon = featureOffsets[featureOffsetsOffset + feature + 1u];
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
    let endRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffsets[ringOffsetsOffset + ring];
      let endVertex = ringOffsets[ringOffsetsOffset + ring + 1u];
      if (isFirstRing) {
        info.vertexBegin = firstVertex;
        isFirstRing = false;
      }
      info.vertexEnd = endVertex;
      if (endVertex > firstVertex) {
        info.vertexCount += endVertex - firstVertex;
      }
      for (var vertex = firstVertex; vertex < endVertex; vertex++) {
        let p = coverGetVertex(vertex);
        let next = coverGetVertex(select(vertex + 1u, firstVertex, vertex + 1u == endVertex));
        info.hasCrossingEdge = info.hasCrossingEdge || lonLatIsCrossingEdge(p, next);
        if (coverIsFinite(p)) {
          info.bounds = vec4f(min(info.bounds.xy, p), max(info.bounds.zw, p));
        } else {
          info.hasNonFinite = true;
        }
      }
    }
  }
  return info;
}

${C(`coverGetRingWinding`,`coverGetVertex`)}
// Even-odd containment of the SoS-perturbed point p over every ring of the feature.
fn coverContains(feature: u32, p: vec2f) -> bool {
  let probe = ExactProbe(p, p, p, EXACT_PROBE_POINT);
  var winding = 0;
  let firstPolygon = featureOffsets[featureOffsetsOffset + feature];
  let endPolygon = featureOffsets[featureOffsetsOffset + feature + 1u];
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
    let endRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffsets[ringOffsetsOffset + ring];
      let endVertex = ringOffsets[ringOffsetsOffset + ring + 1u];
      // Rings of two vertices or fewer enclose nothing (the helper returns 0 for them).
      winding += coverGetRingWinding(probe, firstVertex, endVertex).x;
    }
  }
  return (winding & 1) != 0;
}

fn coverEdgesHitRect(feature: u32, lo: vec2f, hi: vec2f) -> bool {
  let firstPolygon = featureOffsets[featureOffsetsOffset + feature];
  let endPolygon = featureOffsets[featureOffsetsOffset + feature + 1u];
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
    let endRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffsets[ringOffsetsOffset + ring];
      let endVertex = ringOffsets[ringOffsetsOffset + ring + 1u];
      for (var vertex = firstVertex; vertex < endVertex; vertex++) {
        let a = coverGetVertex(vertex);
        let b = coverGetVertex(select(vertex + 1u, firstVertex, vertex + 1u == endVertex));
        if (coverSegmentHitsRect(a, b, lo, hi)) { return true; }
      }
    }
  }
  return false;
}
`;function he(e){return`${me}${D(e)}
// Even-odd containment of the SoS-perturbed point p. Slabbed and walked features share one edge
// loop, so the exact crossing helper has a single call site.
fn coverContains(feature: u32, p: vec2f) -> bool {
  let probe = ExactProbe(p, p, p, EXACT_PROBE_POINT);
  var winding = 0;
  ${O({owner:`feature`,lowY:`p.y`,highY:`p.y`,getVertex:`coverGetVertex`,body:`winding += exactProbeCrossing(probe, a, b).x;`})}
  return (winding & 1) != 0;
}

fn coverEdgesHitRect(feature: u32, lo: vec2f, hi: vec2f) -> bool {
  ${O({owner:`feature`,lowY:`lo.y`,highY:`hi.y`,getVertex:`coverGetVertex`,body:`if (coverSegmentHitsRect(a, b, lo, hi)) { return true; }`})}
  return false;
}
`}function ge(e){return`
const FEATURE_COUNT: u32 = ${e}u;

/** Feature whose candidate range [starts[f], starts[f + 1]) contains \`candidate\`. */
fn coverFindFeature(candidate: u32) -> u32 {
  var low = 0u;
  var high = FEATURE_COUNT;
  while (low < high) {
    let middle = (low + high) >> 1u;
    if (starts[startsOffset + middle + 1u] > candidate) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  return min(low, FEATURE_COUNT - 1u);
}
`}function _e(e){let t=e.resolution;return`
const TILE_WIDTH: f32 = ${h(45*2**(3-t))};
const ROW_SCALE: f32 = ${h(2**(1-t))};
const PI: f32 = 3.14159265358979;
`}function ve(e,t){let n=t.invalidCount?`if (hasCrossingEdge) { atomicAdd(&invalidCount[invalidCountOffset], 1u); }`:``,r=e===`h3`?89:85.051129;return`let hasCrossingEdge = info.hasCrossingEdge;
  ${n}
  ${t.uncertainCount?`if (!hasCrossingEdge && bounds.x <= bounds.z && (bounds.w > ${h(r)} || bounds.y < -${h(r)})) { atomicAdd(&uncertainCount[uncertainCountOffset], 1u); }`:``}`}function ye(e){return[`invalidCount`,`uncertainCount`].flatMap(t=>{let n=e[t];return n?[{name:t,view:n,type:`atomic<u32>`,access:`read_write`}]:[]})}function be(e,t,n,r,i={}){let{resolution:a,candidateCapacity:o,family:s}=t,l=ve(s,i),d=o+1,f=t.scanline?`ranges[rangeBase + 5u] = select(0u, 1u, info.hasNonFinite);`:``,m=`${Q}
const CAPACITY_PLUS_ONE: u32 = ${d}u;
const RANGE_STRIDE: u32 = ${fe(t)}u;
fn coverClampCount(width: u32, height: u32) -> u32 {
  if (width == 0u || height == 0u) { return 0u; }
  if (width > CAPACITY_PLUS_ONE || height > CAPACITY_PLUS_ONE) { return CAPACITY_PLUS_ONE; }
  if (width > CAPACITY_PLUS_ONE / height) { return CAPACITY_PLUS_ONE; }
  return width * height;
}
`,g;if(s===`quadbin`)m+=`${u}${c}const RESOLUTION: u32 = ${a}u;`,g=`if (index == FEATURE_COUNT) { counts[countsOffset + index] = 0u; return; }
  let info = coverGetFeatureInfo(index);
  let bounds = info.bounds;
  let rangeBase = rangesOffset + index * RANGE_STRIDE;
  var count = 0u;
  ${f}
  ${l}
  if (!hasCrossingEdge && bounds.x <= bounds.z && bounds.y <= bounds.w) {
    // Point indexing wraps +180 to column zero; bounds must retain the easternmost column.
    let lastColumn = (1u << RESOLUTION) - 1u;
    let x0 = select(quadbinGetTileX(bounds.x, RESOLUTION), lastColumn, bounds.x >= 180.0);
    let x1 = select(quadbinGetTileX(bounds.z, RESOLUTION), lastColumn, bounds.z >= 180.0);
    let y0 = quadbinGetTileY(bounds.w, RESOLUTION);
    let y1 = quadbinGetTileY(bounds.y, RESOLUTION);
    if (x1 >= x0 && y1 >= y0) {
      ranges[rangeBase] = x0;
      ranges[rangeBase + 1u] = y0;
      ranges[rangeBase + 2u] = x1 - x0 + 1u;
      ranges[rangeBase + 3u] = y1 - y0 + 1u;
      count = coverClampCount(x1 - x0 + 1u, y1 - y0 + 1u);
    }
  }
  counts[countsOffset + index] = count;`;else{let e=V[a];m+=`const LATTICE_SPACING: f32 = ${h(e)};
const MAXIMUM_LATITUDE: f32 = ${h(89)};
const DEGREES_TO_RADIANS: f32 = 0.017453292519943295;
fn coverToCount(value: f32) -> u32 {
  return u32(clamp(value, 1.0, 4.0e9));
}`,g=`if (index == FEATURE_COUNT) { counts[countsOffset + index] = 0u; return; }
  let info = coverGetFeatureInfo(index);
  let bounds = info.bounds;
  let rangeBase = rangesOffset + index * RANGE_STRIDE;
  var count = 0u;
  ${f}
  let originLat = max(bounds.y - LATTICE_SPACING, -MAXIMUM_LATITUDE);
  let endLat = min(bounds.w + LATTICE_SPACING, MAXIMUM_LATITUDE);
  ${l}
  if (!hasCrossingEdge && bounds.x <= bounds.z && bounds.y <= bounds.w && originLat <= endLat) {
    // Longitude spacing from the most equatorward latitude of the band, where a degree of longitude
    // is longest: a spacing taken from the poleward edge is too coarse for the rows nearer the
    // equator and loses cells there.
    let equatorwardLat = select(min(abs(originLat), abs(endLat)), 0.0, originLat <= 0.0 && endLat >= 0.0);
    let spacingLng = LATTICE_SPACING / cos(equatorwardLat * DEGREES_TO_RADIANS);
    let originLng = bounds.x - spacingLng;
    let width = coverToCount(ceil((bounds.z + spacingLng - originLng) / spacingLng) + 1.0);
    let height = coverToCount(ceil((endLat - originLat) / LATTICE_SPACING) + 1.0);
    ranges[rangeBase] = width;
    ranges[rangeBase + 1u] = height;
    ranges[rangeBase + 2u] = bitcast<u32>(originLng);
    ranges[rangeBase + 3u] = bitcast<u32>(originLat);
    ranges[rangeBase + 4u] = bitcast<u32>(spacingLng);
    count = coverClampCount(width, height);
  }
  counts[countsOffset + index] = count;`}return m+=`const FEATURE_COUNT: u32 = ${t.featureCount}u;`,p(e,{id:`${t.id}-count`,operation:Z,variant:`count`,bindings:[...pe(t),{name:`counts`,view:n,type:`u32`,access:`read_write`},{name:`ranges`,view:r,type:`u32`,access:`read_write`},...ye(i)],invocationCount:t.featureCount+1,declarations:m,body:g})}function xe(e,t,n){let{family:r,resolution:i,candidateCapacity:a,edgeSlabs:o}=t,s=le[t.containment],f=t.scanline?X(t.featureCount,`width`):`let column = candidateLocal % width;
  let row = candidateLocal / width;`,m=o?A(o):[],g=`${o?he(o):Q}${ge(t.featureCount)}
const CANDIDATE_CAPACITY: u32 = ${a}u;
const RANGE_STRIDE: u32 = ${fe(t)}u;
const MODE: u32 = ${s}u;
const RESOLUTION: u32 = ${i}u;
const CORE_BIT: u32 = ${ue}u;
const CORE_MARGIN: f32 = ${h(de)};
`,v;if(r===`quadbin`){let e=l(`quadbin`,i);g+=`${_e(t)}${u}${c}
fn coverTileLatitude(row: f32) -> f32 {
  let t = PI * (1.0 - row * ROW_SCALE);
  return (2.0 * atan(exp(t)) - PI * 0.5) * 57.29577951308232;
}
`,v=`let width = ranges[rangeBase + 2u];
  ${f}
  let x = ranges[rangeBase] + column;
  let y = ranges[rangeBase + 1u] + row;
  let lng0 = f32(x) * TILE_WIDTH - 180.0;
  let lng1 = f32(x + 1u) * TILE_WIDTH - 180.0;
  let latNorth = coverTileLatitude(f32(y));
  let latSouth = coverTileLatitude(f32(y + 1u));
  let centre = vec2f((f32(x) + 0.5) * TILE_WIDTH - 180.0, coverTileLatitude(f32(y) + 0.5));
  // One call site for the exact containment test (see COMMON_WGSL).
  let centreInside = coverContains(feature, centre);
  var accepted = false;
  if (MODE == 0u) {
    accepted = centreInside;
  } else {
    let hit = coverEdgesHitRect(feature, vec2f(lng0, latSouth), vec2f(lng1, latNorth));
    if (MODE == 1u) {
      accepted = !hit && centreInside;
    } else {
      accepted = hit || centreInside;
    }
  }
  var key = vec2u(0u);
  if (accepted) {
    key = cellGetKey(quadbinGetCompactKey(x, y), ${e.headerHigh}u, RESOLUTION, ${e.lowBit}u);
    ${t.computeCore?`// Core: the centre is inside and no polygon edge enters the cell grown by a safety margin.
    let slack = vec2f(CORE_MARGIN + 0.001 * (lng1 - lng0));
    if (centreInside && !coverEdgesHitRect(feature, vec2f(lng0, latSouth) - slack, vec2f(lng1, latNorth) + slack)) {
      key.x = key.x | CORE_BIT;
    }`:``}
  }`}else g+=`${d.source}\n${E}\n${t.computeCore?_:``}`,v=`let width = ranges[rangeBase];
  let originLng = bitcast<f32>(ranges[rangeBase + 2u]);
  let originLat = bitcast<f32>(ranges[rangeBase + 3u]);
  let spacingLng = bitcast<f32>(ranges[rangeBase + 4u]);
  let spacingLat = ${h(V[i])};
  ${f}
  let point = vec2f(originLng + f32(column) * spacingLng, originLat + f32(row) * spacingLat);
  var key = vec2u(0u);
  let cell = cellIndexH3FromLngLat(point, RESOLUTION);
  if (cell.x != 0u || cell.y != 0u) {
    let centre = dggs_h3_get_center_lnglat(cell);
    // Shift the center by whole turns next to the lattice, then round it to the nearest lattice
    // index with one floating point expression of the center alone, so exactly one lattice point
    // claims each cell (no tie ambiguity between neighbouring points).
    let middleLng = originLng + 0.5 * f32(width) * spacingLng;
    let centreLng = centre.x + 360.0 * round((middleLng - centre.x) / 360.0);
    let nearestColumn = floor((centreLng - originLng) / spacingLng + 0.5);
    let nearestRow = floor((centre.y - originLat) / spacingLat + 0.5);
    if (nearestColumn == f32(column) && nearestRow == f32(row) && coverContains(feature, centre)) {
      key = cell;
      ${t.computeCore?`// Core: no polygon edge enters the bounding box of the cell boundary, grown by a margin.
      let boundary = cellIndexH3GetBoundary(cell);
      var lo = boundary.points[0];
      var hi = boundary.points[0];
      for (var vertex = 1u; vertex < boundary.count; vertex++) {
        lo = min(lo, boundary.points[vertex]);
        hi = max(hi, boundary.points[vertex]);
      }
      let slack = vec2f(CORE_MARGIN) + 0.001 * (hi - lo);
      if (boundary.count > 0u && hi.x - lo.x < 90.0 && !coverEdgesHitRect(feature, lo - slack, hi + slack)) {
        key.x = key.x | CORE_BIT;
      }`:``}
    }
  }
  let accepted = key.x != 0u || key.y != 0u;`;return p(e,{id:`${t.id}-test`,operation:Z,variant:o?`test-slabs`:`test`,bindings:[...o?[{name:`positions`,view:t.positions,type:`f32`,access:`read`}]:pe(t),{name:`ranges`,view:n.ranges,type:`u32`,access:`read`},{name:`starts`,view:n.starts,type:`u32`,access:`read`},{name:`flags`,view:n.flags,type:`u32`,access:`read_write`},{name:`candidateCells`,view:n.candidateCells,type:`u32`,access:`read_write`},...m],invocationCount:a,declarations:g,body:`let activeCount = min(starts[startsOffset + FEATURE_COUNT], CANDIDATE_CAPACITY);
  if (index >= activeCount) {
    flags[flagsOffset + index] = 0u;
    return;
  }
  let feature = coverFindFeature(index);
  let candidateLocal = index - starts[startsOffset + feature];
  let rangeBase = rangesOffset + feature * RANGE_STRIDE;
  ${v}
  flags[flagsOffset + index] = select(0u, 1u, accepted);
  candidateCells[candidateCellsOffset + 2u * index] = key.y;
  candidateCells[candidateCellsOffset + 2u * index + 1u] = key.x;`})}function Se(e,t,n){let r=[{name:`starts`,view:n.starts,type:`u32`,access:`read`},{name:`accepted`,view:n.accepted,type:`u32`,access:`read`},{name:`candidateCells`,view:n.candidateCells,type:`u32`,access:`read`}];return n.featureIds&&r.push({name:`featureIds`,view:n.featureIds,type:`u32`,access:`read`}),r.push({name:`outputFeatureIds`,view:n.outputFeatureIds,type:`u32`,access:`read_write`},{name:`outputCells`,view:n.outputCells,type:`u32`,access:`read_write`}),n.outputCore&&r.push({name:`outputCore`,view:n.outputCore,type:`u32`,access:`read_write`}),p(e,{id:`${t.id}-write`,operation:Z,variant:`write`,bindings:r,invocationCount:t.candidateCapacity,declarations:`${ge(t.featureCount)}
const OUTPUT_CAPACITY: u32 = ${n.outputFeatureIds.length}u;
const CORE_BIT: u32 = ${ue}u;`,body:`var beforeCount = 0u;
  if (index > 0u) { beforeCount = accepted[acceptedOffset + index - 1u]; }
  let afterCount = accepted[acceptedOffset + index];
  if (afterCount == beforeCount) { return; }
  let slot = afterCount - 1u;
  if (slot >= OUTPUT_CAPACITY) { return; }
  let feature = coverFindFeature(index);
  outputFeatureIds[outputFeatureIdsOffset + slot] = ${n.featureIds?`featureIds[featureIdsOffset + feature]`:`feature`};
  outputCells[outputCellsOffset + 2u * slot] = candidateCells[candidateCellsOffset + 2u * index];
  let highWord = candidateCells[candidateCellsOffset + 2u * index + 1u];
  outputCells[outputCellsOffset + 2u * slot + 1u] = highWord & ~CORE_BIT;
  ${n.outputCore?`outputCore[outputCoreOffset + slot] = select(0u, 1u, (highWord & CORE_BIT) != 0u);`:``}`})}function Ce(e,t,n){return p(e,{id:`${t.id}-finalize`,operation:Z,variant:`finalize`,bindings:[{name:`starts`,view:n.starts,type:`u32`,access:`read`},{name:`accepted`,view:n.accepted,type:`u32`,access:`read`},{name:`total`,view:n.total,type:`u32`,access:`read_write`},{name:`candidateOverflow`,view:n.candidateOverflow,type:`u32`,access:`read_write`},...n.candidateCount?[{name:`candidateCount`,view:n.candidateCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:`const FEATURE_COUNT: u32 = ${t.featureCount}u;
const CANDIDATE_CAPACITY: u32 = ${t.candidateCapacity}u;`,body:`total[totalOffset] = accepted[acceptedOffset + CANDIDATE_CAPACITY - 1u];
  candidateOverflow[candidateOverflowOffset] =
    select(0u, 1u, starts[startsOffset + FEATURE_COUNT] > CANDIDATE_CAPACITY);
  ${n.candidateCount?`candidateCount[candidateCountOffset] = starts[startsOffset + FEATURE_COUNT];`:``}`})}function we(e,t,n){return p(e,{id:`${t.id}-completeness`,operation:Z,variant:`completeness`,invocationCount:1,bindings:[{name:`invalidCount`,view:n.invalidCount,type:`u32`,access:`read`},{name:`uncertainCount`,view:n.uncertainCount,type:`u32`,access:`read`},...n.complete?[{name:`starts`,view:n.starts,type:`u32`,access:`read`},{name:`total`,view:n.total,type:`u32`,access:`read`},{name:`complete`,view:n.complete,type:`u32`,access:`read_write`}]:[{name:`count`,view:n.count,type:`u32`,access:`read_write`}]],body:`let coverageLoss = invalidCount[invalidCountOffset] != 0u || uncertainCount[uncertainCountOffset] != 0u;
  ${n.complete?`complete[completeOffset] = select(1u, 0u, coverageLoss || starts[startsOffset + ${t.featureCount}u] > ${t.candidateCapacity}u || total[totalOffset] > ${n.outputCapacity}u);`:`if (coverageLoss) { count[countOffset] = 0u; }`}`})}var Te=1073741823,Ee=715827882,De=.001,Oe=6;function ke(e){return 5+Number(!!e.output.status.invalidCount)+Number(!!e.output.status.uncertainCount)+(e.resolution+1)*(1+y(e.candidateCapacity+1))+e.resolution}function Ae(e,t,n){let i=n.featureOffsets.length-1,a=n.candidateCapacity;b(e,t,n.resolution+1),r(e,t,{positions:n.positions,featureOffsets:n.featureOffsets,polygonOffsets:n.polygonOffsets,ringOffsets:n.ringOffsets,featureIds:n.featureIds,outputFeatureIds:n.output.featureIds,outputCells:n.output.cells,outputCore:n.output.core,...n.output.status},[[`S2 frontier cells`,a*8],[`S2 frontier feature rows`,a*4],[`S2 split scan`,(a+1)*4],[`S2 feature metadata`,(i*Oe+1)*4],[`S2 control`,8],[`S2 round parameters`,(n.resolution+1)*64*4]])}function je(e,t,n){let{output:r,candidateCapacity:i,resolution:s}=n,c=n.featureOffsets.length-1,l=s+1,u=x(e,t,l),f=u.slots.map(t=>e.createDataView(t.buffer,{format:`uint32`,length:2,byteOffset:t.byteOffset})),h=e.createDataView(u.slots[0].buffer,{format:`uint32`,length:l*64}),_=[a(e,`${t}-s2-cells-a`,`uint32x2`,i),a(e,`${t}-s2-cells-b`,`uint32x2`,i)],y=[a(e,`${t}-s2-features-a`,`uint32`,i),a(e,`${t}-s2-features-b`,`uint32`,i)],b=a(e,`${t}-s2-feature-metadata`,`uint32`,Oe*c+1),S=a(e,`${t}-s2-counts`,`uint32`,i+1),C=a(e,`${t}-s2-offsets`,`uint32`,i+1),w=a(e,`${t}-s2-control`,`uint32`,2),T=[...u.nodes];for(let n of[`invalidCount`,`uncertainCount`]){let i=r.status[n];i&&T.push(m(e,{id:`${t}-s2-clear-${n}`,operation:`GPUCellCover`,view:i,type:`u32`,value:`0u`,componentCount:1}))}let E=[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`featureOffsets`,view:n.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:n.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`}];T.push(p(e,{id:`${t}-s2-features`,operation:`GPUCellCover`,variant:`s2-features`,invocationCount:c+1,bindings:[...E,{name:`metadata`,view:b,type:`u32`,access:`read_write`},...n.featureIds?[{name:`sourceIds`,view:n.featureIds,type:`u32`,access:`read`}]:[],...r.status.invalidCount?[{name:`invalidCount`,view:r.status.invalidCount,type:`atomic<u32>`,access:`read_write`}]:[]],declarations:Q,body:`metadata[metadataOffset + index] = featureOffsets[featureOffsetsOffset + index];
  if (index < ${c}u) {
    let info = coverGetFeatureInfo(index);
    let valid = !info.hasCrossingEdge && !info.hasNonFinite && info.bounds.x <= info.bounds.z && info.bounds.y <= info.bounds.w;
    let bounds = select(vec4f(1.0, 1.0, -1.0, -1.0), info.bounds, valid);
    let base = metadataOffset + ${c+1}u + 5u * index;
    for (var axis = 0u; axis < 4u; axis++) { metadata[base + axis] = bitcast<u32>(bounds[axis]); }
    metadata[base + 4u] = ${n.featureIds?`sourceIds[sourceIdsOffset + index]`:`index`};
    ${r.status.invalidCount?`if (info.hasCrossingEdge) { atomicAdd(&invalidCount[invalidCountOffset], 1u); }`:``}
  }`}),p(e,{id:`${t}-s2-start`,operation:`GPUCellCover`,variant:`s2-start`,invocationCount:i,bindings:[{name:`cells`,view:_[0],type:`u32`,access:`read_write`},{name:`features`,view:y[0],type:`u32`,access:`read_write`},{name:`parameters`,view:h,type:`u32`,access:`read_write`},{name:`control`,view:w,type:`u32`,access:`read_write`}],body:`if (index == 0u) { parameters[parametersOffset + 1u] = ${Math.min(c*6,i)}u;
    control[controlOffset] = ${Number(c*6>i)}u; control[controlOffset + 1u] = 0u; }
  if (index < ${Math.min(c*6,i)}u) {
    cells[cellsOffset + 2u * index] = 0u;
    cells[cellsOffset + 2u * index + 1u] = (2u * (index % 6u) + 1u) << 28u;
    features[featuresOffset + index] = index / 6u;
  }`}));let D=`${d.source}\n${g}\n${v}\n${Q}
fn s2CoverCellBounds(cell: vec2u) -> vec4f {
  let surface = dggs_s2_ij_to_st(dggs_s2_get_ij(cell), dggs_s2_get_level(cell), vec2f(0.5));
  let center = normalize(dggs_s2_face_uv_to_xyz(dggs_s2_get_face(cell), dggs_s2_st_to_uv(surface)));
  var radius = 0.0;
  for (var vertex = 0u; vertex < 4u; vertex++) { radius = max(radius, s2AnalysisAngle(center, s2AnalysisVertex(cell, vertex))); }
  let angularMargin = ${De} * 0.017453292519943295;
  radius += angularMargin;
  let longitudeLatitude = geometryS2XyzToLngLat(center);
  let latitudeMargin = radius * 57.29577951308232;
  var lowerLongitude = -180.0; var upperLongitude = 180.0;
  if (abs(longitudeLatitude.y) + latitudeMargin < 90.0) {
    let width = asin(clamp(sin(radius) / cos(radians(longitudeLatitude.y)), 0.0, 1.0)) * 57.29577951308232 + ${De};
    if (longitudeLatitude.x - width > -180.0 && longitudeLatitude.x + width < 180.0) {
      lowerLongitude = longitudeLatitude.x - width; upperLongitude = longitudeLatitude.x + width;
    }
  }
  return vec4f(lowerLongitude, max(-90.0, longitudeLatitude.y - latitudeMargin), upperLongitude, min(90.0, longitudeLatitude.y + latitudeMargin));
}`;for(let n=0;n<l;n++){let a=_[n%2],l=y[n%2];T.push(p(e,{id:`${t}-s2-classify-${n}`,operation:`GPUCellCover`,variant:`s2-classify`,invocationCount:i+1,bindings:[E[0],{name:`featureOffsets`,view:b,type:`u32`,access:`read`},E[2],E[3],{name:`cells`,view:a,type:`u32`,access:`read`},{name:`features`,view:l,type:`u32`,access:`read_write`},{name:`counts`,view:S,type:`u32`,access:`read_write`},{name:`parameters`,view:f[n],type:`u32`,access:`read`}],declarations:D,body:`var count = 0u;
  if (index < min(parameters[parametersOffset + 1u], ${i}u)) {
    let feature = features[featuresOffset + index];
    let base = featureOffsetsOffset + ${c+1}u + 5u * feature;
    let bounds = vec4f(bitcast<f32>(featureOffsets[base]), bitcast<f32>(featureOffsets[base + 1u]), bitcast<f32>(featureOffsets[base + 2u]), bitcast<f32>(featureOffsets[base + 3u]));
    let cell = vec2u(cells[cellsOffset + 2u * index + 1u], cells[cellsOffset + 2u * index]);
    let cellBounds = s2CoverCellBounds(cell);
    if (bounds.x <= bounds.z && all(cellBounds.xy <= bounds.zw) && all(bounds.xy <= cellBounds.zw)) {
      if (parameters[parametersOffset] < ${s}u) { count = 4u; }
      else if (coverContains(feature, geometryGetCenter(cell))) {
        count = 1u;
        ${r.core?`if (!coverEdgesHitRect(feature, cellBounds.xy, cellBounds.zw)) { features[featuresOffset + index] = feature | 0x80000000u; }`:``}
      }
    }
  }
  counts[countsOffset + index] = count;`}),...new o({id:`${t}-s2-scan-${n}`,input:S,output:C,mode:`exclusive`}).getCommandNodes(e)),n<s&&T.push(p(e,{id:`${t}-s2-write-${n}`,operation:`GPUCellCover`,variant:`s2-write`,invocationCount:i,bindings:[{name:`cells`,view:a,type:`u32`,access:`read`},{name:`features`,view:l,type:`u32`,access:`read`},{name:`counts`,view:S,type:`u32`,access:`read`},{name:`offsets`,view:C,type:`u32`,access:`read`},{name:`nextCells`,view:_[(n+1)%2],type:`u32`,access:`read_write`},{name:`nextFeatures`,view:y[(n+1)%2],type:`u32`,access:`read_write`},{name:`parameters`,view:h,type:`u32`,access:`read_write`},{name:`control`,view:w,type:`atomic<u32>`,access:`read_write`}],declarations:d.source,body:`if (index == 0u) {
    let required = offsets[offsetsOffset + ${i}u];
    let roundIndex = atomicAdd(&control[controlOffset + 1u], 1u);
    parameters[parametersOffset + (roundIndex + 1u) * 64u + 1u] = min(required, ${i}u);
    if (required > ${i}u) { atomicOr(&control[controlOffset], 1u); }
  }
  if (counts[countsOffset + index] != 0u) {
    let cell = vec2u(cells[cellsOffset + 2u * index + 1u], cells[cellsOffset + 2u * index]);
    let level = dggs_s2_get_level(cell);
    let marker = dggs_u64_shift_left(vec2u(0u, 1u), 2u * (30u - level));
    let childMarker = dggs_u64_shift_right(marker, 2u);
    var child = dggs_u64_add(dggs_u64_subtract(cell, marker), childMarker);
    for (var slot = 0u; slot < 4u; slot++) {
      let destination = offsets[offsetsOffset + index] + slot;
      if (destination < ${i}u) { nextCells[nextCellsOffset + 2u * destination] = child.y; nextCells[nextCellsOffset + 2u * destination + 1u] = child.x; nextFeatures[nextFeaturesOffset + destination] = features[featuresOffset + index]; }
      child = dggs_u64_add(child, dggs_u64_shift_left(childMarker, 1u));
    }
  }`}))}let O=_[s%2],k=y[s%2];return T.push(p(e,{id:`${t}-s2-emit`,operation:`GPUCellCover`,variant:`s2-emit`,invocationCount:i,bindings:[{name:`cells`,view:O,type:`u32`,access:`read`},{name:`features`,view:k,type:`u32`,access:`read`},{name:`counts`,view:S,type:`u32`,access:`read`},{name:`offsets`,view:C,type:`u32`,access:`read`},{name:`metadata`,view:b,type:`u32`,access:`read`},{name:`outputCells`,view:r.cells,type:`u32`,access:`read_write`},{name:`outputIds`,view:r.featureIds,type:`u32`,access:`read_write`},...r.core?[{name:`core`,view:r.core,type:`u32`,access:`read_write`}]:[]],body:`let destination = offsets[offsetsOffset + index];
  if (counts[countsOffset + index] != 0u && destination < ${r.cells.length}u) {
    let featureWord = features[featuresOffset + index];
    let feature = featureWord & 0x7fffffffu;
    outputCells[outputCellsOffset + 2u * destination] = cells[cellsOffset + 2u * index];
    outputCells[outputCellsOffset + 2u * destination + 1u] = cells[cellsOffset + 2u * index + 1u];
    outputIds[outputIdsOffset + destination] = metadata[metadataOffset + ${c+1}u + 5u * feature + 4u];
    ${r.core?`core[coreOffset + destination] = featureWord >> 31u;`:``}
  }`}),p(e,{id:`${t}-s2-publish`,operation:`GPUCellCover`,variant:`s2-publish`,invocationCount:1,bindings:[{name:`offsets`,view:C,type:`u32`,access:`read`},{name:`control`,view:w,type:`u32`,access:`read`},{name:`parameters`,view:f[s],type:`u32`,access:`read`},{name:`count`,view:r.status.count,type:`u32`,access:`read_write`},{name:`overflow`,view:r.status.overflow,type:`u32`,access:`read_write`},{name:`candidateOverflow`,view:r.status.candidateOverflow,type:`u32`,access:`read_write`},...r.status.requiredCount?[{name:`requiredCount`,view:r.status.requiredCount,type:`u32`,access:`read_write`}]:[],...r.status.candidateCount?[{name:`candidateCount`,view:r.status.candidateCount,type:`u32`,access:`read_write`}]:[]],body:`let required = offsets[offsetsOffset + ${i}u];
  count[countOffset] = min(required, ${r.cells.length}u); overflow[overflowOffset] = select(0u, 1u, required > ${r.cells.length}u);
  candidateOverflow[candidateOverflowOffset] = control[controlOffset];
  ${r.status.requiredCount?`requiredCount[requiredCountOffset] = required;`:``}
  ${r.status.candidateCount?`candidateCount[candidateCountOffset] = parameters[parametersOffset + 1u];`:``}`})),T}function Me(e){return L(e,8)}function Ne(e){return L(e,8)}var Pe=`cell-cover`,$=4294967295,Fe=4e6,Ie=class{id;props;spatialContext;featureCount;containment;edgeSlabs;candidateEnumeration;scanline;scanlineSlotCapacity;estimatedCommandNodeCount;constructor(r){r=t(r,[`id`,`family`,`spatialContext`,`resolution`,`containment`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`featureIds`,`candidateCapacity`,`candidateEnumeration`,`scanlineSlotCapacity`,`edgeSlabs`,`edgeSlabEntryCapacity`,[`output`,[`featureIds`,`cells`,`core`,[`status`,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`,`candidateCount`,`invalidCount`,`uncertainCount`]]]]]),this.id=r.id??Pe,this.props=r;let{id:i}=this;if(e(i,r.family!==`s2`||r.output.status.complete===void 0,`output.status.complete is supported on H3/Quadbin; for S2 use its capacity flags and diagnostics`),this.spatialContext=j(i,r.spatialContext??ne,{...M,edgeModels:N}),![`quadbin`,`h3`,`s2`].includes(r.family))throw Error(`${i} family must be 'quadbin', 'h3' or 's2'`);if(s(i,r.family,r.resolution),r.family===`s2`?I(i,`s2 resolution`,r.resolution,0,15):l(r.family,r.resolution),this.containment=r.containment??`center`,![`center`,`full`,`intersects`].includes(this.containment))throw Error(`${i} containment must be 'center', 'full' or 'intersects'`);if(r.family!==`quadbin`&&this.containment!==`center`)throw Error(`${i} ${r.family} supports only containment 'center'`);R(r.positions,[`float32x2`],`${i} positions`),I(i,`positions components`,r.positions.length*2,0,$);for(let[e,t]of[[`featureOffsets`,r.featureOffsets],[`polygonOffsets`,r.polygonOffsets],[`ringOffsets`,r.ringOffsets]])if(R(t,[`uint32`],`${i} ${e}`),I(i,`${e}.length`,t.length,1,$),t.length<1)throw Error(`${i} ${e} requires a terminal entry`);if(this.featureCount=r.featureOffsets.length-1,r.family===`s2`&&(I(i,`featureCount`,this.featureCount,0,Ee),I(i,`candidateCapacity`,r.candidateCapacity,1,Te)),this.edgeSlabs=r.family!==`s2`&&(r.edgeSlabs??r.candidateCapacity*r.positions.length>=Fe)&&r.ringOffsets.length>=2&&r.polygonOffsets.length>=2,r.edgeSlabEntryCapacity!==void 0&&I(i,`edgeSlabEntryCapacity`,r.edgeSlabEntryCapacity),r.featureIds&&(R(r.featureIds,[`uint32`],`${i} featureIds`),r.featureIds.length!==this.featureCount))throw Error(`${i} featureIds length must equal the feature count`);if(I(i,`candidateCapacity`,r.candidateCapacity),this.candidateEnumeration=r.candidateEnumeration??`auto`,![`bounds`,`scanline`,`auto`].includes(this.candidateEnumeration))throw Error(`${i} candidateEnumeration must be 'bounds', 'scanline' or 'auto'`);this.scanline=r.family!==`s2`&&(this.candidateEnumeration===`scanline`||this.candidateEnumeration===`auto`&&r.candidateCapacity>=65536)&&this.featureCount>=1&&r.positions.length>=1&&r.ringOffsets.length>=2&&r.polygonOffsets.length>=2,this.scanlineSlotCapacity=r.scanlineSlotCapacity??Math.min(r.candidateCapacity,H,Math.max(16*r.positions.length,16384)),r.family!==`s2`&&(r.scanlineSlotCapacity!==void 0||this.scanline)&&I(i,`scanlineSlotCapacity`,this.scanlineSlotCapacity,1,Math.min(r.candidateCapacity,H));let{output:a}=r,{status:o}=a;if(R(a.featureIds,[`uint32`],`${i} output.featureIds`),R(a.cells,[`uint32x2`],`${i} output.cells`),I(i,`output.cells components`,a.cells.length*2,1,$),a.cells.length!==a.featureIds.length)throw Error(`${i} output.cells and output.featureIds must have equal lengths`);if(a.featureIds.length<1)throw Error(`${i} output capacity must be at least 1`);if(a.core&&(R(a.core,[`uint32`],`${i} output.core`),a.core.length!==a.featureIds.length))throw Error(`${i} output.core must have the same length as output.featureIds`);for(let[e,t]of[[`status.count`,o.count],[`status.requiredCount`,o.requiredCount],[`status.overflow`,o.overflow],[`status.candidateOverflow`,o.candidateOverflow],[`status.complete`,o.complete],[`status.candidateCount`,o.candidateCount],[`status.invalidCount`,o.invalidCount],[`status.uncertainCount`,o.uncertainCount]])if(t&&(R(t,[`uint32`],`${i} output.${e}`),t.length<1))throw Error(`${i} output.${e} must contain one uint32 row`);n(i,{featureIds:a.featureIds,cells:a.cells,core:a.core,...o},[{featureIds:a.featureIds,cells:a.cells,core:a.core},r.family===`s2`?{count:o.count,overflow:o.overflow,requiredCount:o.requiredCount,candidateOverflow:o.candidateOverflow,candidateCount:o.candidateCount}:{candidateOverflow:o.candidateOverflow,candidateCount:o.candidateCount},r.family===`s2`?{}:{invalidCount:o.invalidCount,uncertainCount:o.uncertainCount},{count:o.count,overflow:o.overflow,requiredCount:o.requiredCount}]),B(i,[a.featureIds,a.cells,a.core,o.count,o.requiredCount,o.overflow,o.candidateOverflow,o.complete,o.candidateCount,o.invalidCount,o.uncertainCount],[r.positions,r.featureOffsets,r.polygonOffsets,r.ringOffsets,r.featureIds]),r.family===`s2`&&(this.estimatedCommandNodeCount=ke(r),z(i,this.estimatedCommandNodeCount))}getCommandNodes(e){let{id:t,props:n,featureCount:s}=this,{output:c,candidateCapacity:l}=n;if(n.family===`s2`)return Ae(e,t,n),je(e,t,n);let u=this.scanline?{slotCapacity:this.scanlineSlotCapacity,force:this.candidateEnumeration===`scanline`}:void 0,d=K(s,u,5),h=Ne(e.device);I(t,`candidateCapacity`,l,1,Me(e.device)),this.edgeSlabs&&F(t,`positions rows + edgeSlabEntryCapacity`,n.positions.length+(n.edgeSlabEntryCapacity??1),h);let g=n.edgeSlabEntryCapacity??i(h-n.positions.length,1,Math.max(4*n.positions.length,1024)),_=[[`feature count scan scratch`,(s+1)*4],[`candidate cells scratch`,l*8],[`range scratch`,d*4],[`total scratch`,4]];u&&_.push([`scanline edge scratch`,(n.positions.length+1)*4],[`scanline demand scratch`,s*8],[`scanline event and sort scratch`,this.scanlineSlotCapacity*24]),this.edgeSlabs&&_.push([`edge slab parameters`,Math.max(s,1)*24],[`edge slab owner scan`,(s+1)*4],[`edge slab ring owners`,Math.max(n.ringOffsets.length-1,1)*4],[`edge slab vertex owners`,n.positions.length*4],[`edge slab offsets`,(Math.floor(n.positions.length/4)+2)*4],[`edge slab entries`,(n.positions.length+g)*8]),r(e,t,{positions:n.positions,featureOffsets:n.featureOffsets,polygonOffsets:n.polygonOffsets,ringOffsets:n.ringOffsets,featureIds:n.featureIds,outputFeatureIds:c.featureIds,outputCells:c.cells,outputCore:c.core,...c.status},_),P(t,e,[n.positions,n.featureOffsets,n.polygonOffsets,n.ringOffsets,n.featureIds,c.featureIds,c.cells,c.core,c.status.count,c.status.requiredCount,c.status.overflow,c.status.candidateOverflow,c.status.complete,c.status.candidateCount,c.status.invalidCount,c.status.uncertainCount]);let v=a(e,`${t}-counts`,`uint32`,s+1),y=a(e,`${t}-starts`,`uint32`,s+1);F(t,`range table words`,d,L(e.device,4));let b=a(e,`${t}-ranges`,`uint32`,d),x=a(e,`${t}-flags`,`uint32`,l),S=a(e,`${t}-accepted`,`uint32`,l),C=a(e,`${t}-candidate-cells`,`uint32x2`,l),w=a(e,`${t}-total`,`uint32`,1),T=this.edgeSlabs?k(e,{id:t,operation:`GPUCellCover`,owner:`feature`,positions:n.positions,featureOffsets:n.featureOffsets,polygonOffsets:n.polygonOffsets,ringOffsets:n.ringOffsets,entryCapacity:g,gate:{counts:v,minimum:16}}):void 0,E={id:t,family:n.family,resolution:n.resolution,containment:this.containment,computeCore:!!c.core,featureCount:s,candidateCapacity:l,edgeSlabs:T?.slabs,scanline:u,positions:n.positions,featureOffsets:n.featureOffsets,polygonOffsets:n.polygonOffsets,ringOffsets:n.ringOffsets},D={invalidCount:a(e,`${t}-private-status-invalid-count`,`uint32`,1),uncertainCount:a(e,`${t}-private-status-uncertain-count`,`uint32`,1)};return[...[`invalidCount`,`uncertainCount`].flatMap(n=>{let r=D[n];return r?[m(e,{id:`${t}-clear-${n}`,operation:`GPUCellCover`,view:r,type:`u32`,value:`0u`,componentCount:1})]:[]}),be(e,E,v,b,D),...u?Y(e,{...E,scanline:u},{counts:v,ranges:b}):[],...ae(e,`${t}-candidate-scan`,v,y),...T?.nodes??[],xe(e,E,{ranges:b,starts:y,flags:x,candidateCells:C}),...new o({id:`${t}-accept-scan`,input:x,output:S,mode:`inclusive`}).getCommandNodes(e),Se(e,E,{starts:y,accepted:S,candidateCells:C,featureIds:n.featureIds,outputFeatureIds:c.featureIds,outputCells:c.cells,outputCore:c.core}),Ce(e,E,{starts:y,accepted:S,total:w,candidateOverflow:c.status.candidateOverflow,candidateCount:c.status.candidateCount}),f(e,{id:`${t}-publish`,operation:`GPUCellCover`,requiredCount:w,output:{ids:c.featureIds,status:{count:c.status.count,overflow:c.status.overflow,requiredCount:c.status.requiredCount}},overflowSources:[]}),we(e,E,{...D,starts:y,total:w,count:c.status.count,complete:c.status.complete,outputCapacity:c.cells.length}),...[`invalidCount`,`uncertainCount`].flatMap(n=>{let r=c.status[n];return r?[p(e,{id:`${t}-publish-${n}-diagnostics`,operation:`GPUCellCover`,variant:`diagnostics`,invocationCount:1,bindings:[{name:`source`,view:D[n],type:`u32`,access:`read`},{name:`destination`,view:r,type:`u32`,access:`read_write`}],body:`destination[destinationOffset] = source[sourceOffset];`})]:[]})]}};export{Ie as t};