import{l as e}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{r}from"./scan-total-B7xJNn_n.js";import{r as i,s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as o,c as s,i as c,n as l,o as u,r as d,s as f,t as p}from"./raster-algebra-utils-Dg4-pR1C.js";import{a as m}from"./raster-grid-metadata-DO6MhI3g.js";import{n as h,r as g,t as _}from"./contour-placement-B36hL2nA.js";import{a as v,i as y,o as b,r as x,s as S,t as C}from"./raster-algebra-input-BHpCKD9G.js";import{l as w}from"./raster-band-utils-CSuUYOxG.js";import{t as T}from"./isolines-utils-us4PdN-L.js";var E=13;function D(e,t,n=new Float32Array(E)){w(`getGPUIsobandsParameterValues`,n,E);let r=e.firstBand??0,i=e.lastBand??e.breakCount;for(let[t,n]of[[`breakCount`,e.breakCount],[`firstBand`,r],[`lastBand`,i]])if(!Number.isSafeInteger(n)||n<0)throw Error(`Isobands ${t} must be a non-negative integer`);let{width:a,height:o}=t;if(!Number.isSafeInteger(a)||!Number.isSafeInteger(o)||a<1||o<1)throw Error(`getGPUIsobandsParameterValues grid width and height must be positive`);return e.geometry===!1?n.fill(0,3,E):g(`isobands`,n,3,t,e.localOrigin),n[0]=e.breakCount,n[1]=r,n[2]=i,n}function O(e,t){return`${T}
${h(3)}
const CELL_COLUMNS: u32 = ${e-1}u;
const NO_EVENT: u32 = 0xffffffffu;

// Event kinds in bits 0..1: 0 corner, 1 entry crossing, 2 exit crossing. Bit 2 is the level
// (0 low, 1 high), bits 3..5 the corner index (corners) or canonical edge index (crossings).
var<private> cornerValues: array<f32, 4>;
var<private> bandStates: array<u32, 4>;
var<private> bandMasks: array<u32, 2>;
var<private> bandJoined: array<bool, 2>;
var<private> cellEvents: array<u32, 12>;
var<private> cellEventCount: u32;
var<private> cellColumn: u32;
var<private> cellRow: u32;
var<private> bandLow: f32;
var<private> bandHigh: f32;
var<private> pieceVertexCount: u32;
var<private> pieceFirst: vec2<f32>;
var<private> piecePrevious: vec2<f32>;
var<private> emittedTriangles: u32;
var<private> cellEventWalks: array<u32, 12>;
var<private> pieceNextIsLevel: bool;
var<private> pieceLastWalk: u32;
var<private> cellEdgeCount: u32;
var<private> bandHasLow: bool;
var<private> bandHasHigh: bool;
var<private> bandIsSliver: bool;
var<private> edgeBase: u32;
var<private> EDGE_START: array<u32, 4> = array<u32, 4>(0u, 1u, 3u, 0u);
var<private> EDGE_END: array<u32, 4> = array<u32, 4>(1u, 2u, 2u, 3u);

fn getParameterCount(value: f32) -> u32 {
  return min(u32(clamp(select(0.0, value, isFiniteValue(value)), 0.0, 4294967040.0)), MAXIMUM_BREAK_COUNT);
}

fn getCornerPosition(corner: u32) -> vec2<f32> {
  let dx = select(0u, 1u, corner == 1u || corner == 2u);
  let dy = select(0u, 1u, corner >= 2u);
  return getWorldPosition(
    f32(i32(cellColumn + dx) - getContourColumnAnchor()),
    f32(i32(cellRow + dy) - getContourRowAnchor())
  );
}

// Crossing of the band's low (level 0) or high (level 1) break on a canonical edge: horizontal
// edges run +x, vertical edges +y, from the lower-index sample to the higher-index sample.
fn getCrossingPosition(level: u32, edge: u32) -> vec2<f32> {
  let boundary = select(bandLow, bandHigh, level == 1u);
  let startValue = cornerValues[EDGE_START[edge]];
  let endValue = cornerValues[EDGE_END[edge]];
  let t = (boundary - startValue) / (endValue - startValue);
  let columnAnchor = getContourColumnAnchor();
  let rowAnchor = getContourRowAnchor();
  let baseX = f32(i32(cellColumn) - columnAnchor);
  let baseY = f32(i32(cellRow) - rowAnchor);
  if (edge == 0u) {
    return getWorldPosition(baseX + t, baseY);
  }
  if (edge == 1u) {
    return getWorldPosition(f32(i32(cellColumn + 1u) - columnAnchor), baseY + t);
  }
  if (edge == 2u) {
    return getWorldPosition(baseX + t, f32(i32(cellRow + 1u) - rowAnchor));
  }
  return getWorldPosition(baseX, baseY + t);
}

fn getEventPosition(cellEvent: u32) -> vec2<f32> {
  let index = (cellEvent >> 3u) & 7u;
  if ((cellEvent & 3u) == 0u) {
    return getCornerPosition(index);
  }
  return getCrossingPosition((cellEvent >> 2u) & 1u, index);
}

fn pushEvent(cellEvent: u32, walk: u32) {
  cellEvents[cellEventCount] = cellEvent;
  cellEventWalks[cellEventCount] = walk;
  cellEventCount++;
}

fn buildEvents() {
  cellEventCount = 0u;
  for (var walk = 0u; walk < 4u; walk++) {
    let startState = bandStates[walk];
    let endState = bandStates[(walk + 1u) % 4u];
    if (startState == 1u) {
      pushEvent(walk << 3u, walk);
    }
    if (startState < endState) {
      if (startState == 0u) {
        pushEvent(1u | (walk << 3u), walk);
      }
      if (endState == 2u) {
        pushEvent(2u | 4u | (walk << 3u), walk);
      }
    } else if (startState > endState) {
      if (startState == 2u) {
        pushEvent(1u | 4u | (walk << 3u), walk);
      }
      if (endState == 0u) {
        pushEvent(2u | (walk << 3u), walk);
      }
    }
  }
}

fn isEdgeCrossed(mask: u32, edge: u32) -> bool {
  let startHigh = ((mask >> EDGE_START[edge]) & 1u) != 0u;
  let endHigh = ((mask >> EDGE_END[edge]) & 1u) != 0u;
  return startHigh != endHigh;
}

// Other endpoint of the level segment through the crossing on 'edge'. Saddles (high corners on one
// diagonal) pair edges by the bilinear saddle rule (isSaddleJoined): joined cuts off the low
// corners, separated the high.
fn getPartnerEdge(level: u32, edge: u32) -> u32 {
  let mask = bandMasks[level];
  if (mask == 5u || mask == 10u) {
    let pairsAdjacent = (mask == 5u) == bandJoined[level];
    return select(3u - edge, edge ^ 1u, pairsAdjacent);
  }
  for (var other = 0u; other < 4u; other++) {
    if (other != edge && isEdgeCrossed(mask, other)) {
      return other;
    }
  }
  return edge;
}

fn findCrossingEvent(level: u32, edge: u32) -> u32 {
  for (var i = 0u; i < cellEventCount; i++) {
    let cellEvent = cellEvents[i];
    if ((cellEvent & 3u) != 0u && ((cellEvent >> 2u) & 1u) == level && ((cellEvent >> 3u) & 7u) == edge) {
      return i;
    }
  }
  return NO_EVENT;
}

fn getBandState(value: f32) -> u32 {
  if (bandHasLow && value < bandLow) {
    return 0u;
  }
  if (bandHasHigh && value >= bandHigh) {
    return 2u;
  }
  return 1u;
}

// True when the current band's region in a cell with these corner values has zero area: one or two
// corners are in the band (so every region vertex lies on the segment between them), every in-band
// corner equals the lower break exactly (so the crossings sit on those corners), and none is above
// the band.
fn isSliverBand(corners: array<f32, 4>) -> bool {
  var bandCornerCount = 0u;
  for (var corner = 0u; corner < 4u; corner++) {
    let state = getBandState(corners[corner]);
    if (state == 2u) {
      return false;
    }
    if (state == 1u) {
      if (!bandHasLow || corners[corner] != bandLow) {
        return false;
      }
      bandCornerCount++;
    }
  }
  return bandCornerCount == 1u || bandCornerCount == 2u;
}

// True when the neighbouring cell across the cell border 'walk' (0 bottom, 1 right, 2 top, 3 left)
// exists and has no nodata corner, so it carries the same border edge in the same band.
fn isBorderShared(walk: u32) -> bool {
  var neighbourColumn = i32(cellColumn);
  var neighbourRow = i32(cellRow);
  if (walk == 0u) {
    neighbourRow -= 1;
  } else if (walk == 1u) {
    neighbourColumn += 1;
  } else if (walk == 2u) {
    neighbourRow += 1;
  } else {
    neighbourColumn -= 1;
  }
  if (neighbourColumn < 0 || neighbourRow < 0 || neighbourColumn >= i32(CELL_COLUMNS) || neighbourRow >= i32(HEIGHT - 1u)) {
    return false;
  }
  let neighbour = u32(neighbourRow) * CELL_COLUMNS + u32(neighbourColumn);
  // The neighbour's two corners on the shared border are this (valid) cell's border corners;
  // only its two far corners, which sit at the same corner indices as the border, are loaded.
  // isSliverBand does not depend on the corner order.
  var neighbourValues: array<f32, 4>;
  neighbourValues[0] = cornerValues[EDGE_START[walk]];
  neighbourValues[1] = cornerValues[EDGE_END[walk]];
  for (var farCorner = 0u; farCorner < 2u; farCorner++) {
    let sample = getSampleIndex(neighbour, select(EDGE_START[walk], EDGE_END[walk], farCorner == 1u));
    if (!isSampleValid(sample)) {
      return false;
    }
    neighbourValues[2u + farCorner] = values[valuesOffset + sample];
  }
  // A zero-area neighbour region writes no edges, so this cell must keep its own.
  return !isSliverBand(neighbourValues);
}

fn emitPieceEdge(a: vec2<f32>, b: vec2<f32>, isLevel: bool, walk: u32, shouldWrite: bool, band: u32) {
  if (a.x == b.x && a.y == b.y) {
    return;
  }
  if (bandIsSliver || (!isLevel && isBorderShared(walk))) {
    return;
  }
  if (shouldWrite) {
    let reflected = isContourReflected();
    writeEdge(edgeBase + cellEdgeCount, select(a, b, reflected), select(b, a, reflected), band);
  }
  cellEdgeCount++;
}

fn pushPieceVertex(cellEvent: u32, walk: u32, shouldWrite: bool, baseTriangle: u32, band: u32) {
  var position = vec2<f32>(0.0, 0.0);
  if (shouldWrite || EMIT_EDGES) {
    position = getEventPosition(cellEvent);
  }
  if (pieceVertexCount == 0u) {
    pieceFirst = position;
  } else {
    if (EMIT_EDGES) {
      emitPieceEdge(piecePrevious, position, pieceNextIsLevel, pieceLastWalk, shouldWrite, band);
    }
    if (pieceVertexCount >= 2u) {
      if (shouldWrite) {
        let reflected = isContourReflected();
        writeTriangle(baseTriangle + emittedTriangles, pieceFirst,
          select(piecePrevious, position, reflected), select(position, piecePrevious, reflected), band);
      }
      emittedTriangles++;
    }
  }
  pieceNextIsLevel = false;
  pieceLastWalk = walk;
  piecePrevious = position;
  pieceVertexCount++;
}

// Closing edge of the piece: a level segment when the piece has crossings, else a border edge.
fn finishPiece(isLevel: bool, shouldWrite: bool, band: u32) {
  if (EMIT_EDGES && pieceVertexCount >= 3u) {
    emitPieceEdge(piecePrevious, pieceFirst, isLevel, pieceLastWalk, shouldWrite, band);
  }
}

fn setupBand(band: u32, breakCount: u32) -> bool {
  let hasLow = band > 0u;
  let hasHigh = band < breakCount;
  bandLow = select(0.0, breaks[breaksOffset + max(band, 1u) - 1u], hasLow);
  bandHigh = select(0.0, breaks[breaksOffset + min(band, MAXIMUM_BREAK_COUNT - 1u)], hasHigh);
  if (hasLow && hasHigh && bandLow >= bandHigh) {
    return false;
  }
  var lowMask = 0u;
  var highMask = 0u;
  for (var corner = 0u; corner < 4u; corner++) {
    let value = cornerValues[corner];
    var state = 1u;
    if (hasLow && value < bandLow) {
      state = 0u;
    } else if (hasHigh && value >= bandHigh) {
      state = 2u;
    }
    bandStates[corner] = state;
    lowMask |= select(0u, 1u << corner, state >= 1u);
    highMask |= select(0u, 1u << corner, state == 2u);
  }
  bandHasLow = hasLow;
  bandHasHigh = hasHigh;
  bandIsSliver = isSliverBand(cornerValues);
  bandMasks[0] = lowMask;
  bandMasks[1] = highMask;
  let saddleCorners = vec4<f32>(cornerValues[0], cornerValues[1], cornerValues[2], cornerValues[3]);
  bandJoined[0] = isSaddleJoined(saddleCorners, bandLow);
  bandJoined[1] = isSaddleJoined(saddleCorners, bandHigh);
  return true;
}

// Triangles of one band in the loaded cell; writes them from 'baseTriangle' when 'shouldWrite' is set.
fn processBand(shouldWrite: bool, baseTriangle: u32, band: u32, breakCount: u32) -> u32 {
  emittedTriangles = 0u;
  if (!setupBand(band, breakCount)) {
    return 0u;
  }
  buildEvents();
  var hasCrossing = false;
  for (var i = 0u; i < cellEventCount; i++) {
    if ((cellEvents[i] & 3u) != 0u) {
      hasCrossing = true;
    }
  }
  if (!hasCrossing) {
    if (cellEventCount == 4u) {
      pieceVertexCount = 0u;
      for (var i = 0u; i < 4u; i++) {
        pushPieceVertex(cellEvents[i], cellEventWalks[i], shouldWrite, baseTriangle, band);
      }
      finishPiece(false, shouldWrite, band);
    }
    return emittedTriangles;
  }
  var visited = 0u;
  for (var i = 0u; i < cellEventCount; i++) {
    if ((cellEvents[i] & 3u) != 1u || ((visited >> i) & 1u) != 0u) {
      continue;
    }
    pieceVertexCount = 0u;
    var current = i;
    pieceNextIsLevel = false;
    for (var arc = 0u; arc < 8u; arc++) {
      if (arc > 0u) {
        pieceNextIsLevel = true;
      }
      visited |= 1u << current;
      var exitIndex = current;
      for (var stepIndex = 0u; stepIndex < 12u; stepIndex++) {
        pushPieceVertex(cellEvents[exitIndex], cellEventWalks[exitIndex], shouldWrite, baseTriangle, band);
        if ((cellEvents[exitIndex] & 3u) == 2u) {
          break;
        }
        exitIndex = (exitIndex + 1u) % cellEventCount;
      }
      let exitEvent = cellEvents[exitIndex];
      let level = (exitEvent >> 2u) & 1u;
      current = findCrossingEvent(level, getPartnerEdge(level, (exitEvent >> 3u) & 7u));
      if (current == i || current == NO_EVENT) {
        break;
      }
    }
    finishPiece(true, shouldWrite, band);
  }
  return emittedTriangles;
}

fn getSampleIndex(cell: u32, corner: u32) -> u32 {
  let column = cell % CELL_COLUMNS + select(0u, 1u, corner == 1u || corner == 2u);
  let row = cell / CELL_COLUMNS + select(0u, 1u, corner >= 2u);
  return row * WIDTH + column;
}

fn isSampleValid(sample: u32) -> bool {
  // Infinities cannot be interpolated: they are nodata, like NaN.
  let sampleValue = values[valuesOffset + sample];
  var isValid = isFiniteValue(sampleValue) && !isNoDataValue(sampleValue);
  ${t?`isValid = isValid && validity[validityOffset + sample] != 0u;`:``}
  return isValid;
}

// Loads the four corners of a marching-squares cell; false when any corner is nodata.
fn loadCell(cell: u32) -> bool {
  cellColumn = cell % CELL_COLUMNS;
  cellRow = cell / CELL_COLUMNS;
  for (var corner = 0u; corner < 4u; corner++) {
    let sample = getSampleIndex(cell, corner);
    if (!isSampleValid(sample)) {
      return false;
    }
    cornerValues[corner] = values[valuesOffset + sample];
  }
  return true;
}

// Triangles of every emitted band in a cell, in band order.

fn processCell(cell: u32, shouldWrite: bool, baseTriangle: u32) -> u32 {
  cellEdgeCount = 0u;
  if (!loadCell(cell)) {
    return 0u;
  }
  let breakCount = getParameterCount(params[paramsOffset]);
  var minimumClass = 0xffffffffu;
  var maximumClass = 0u;
  for (var corner = 0u; corner < 4u; corner++) {
    let bandClass = countBreaksBelow(0u, breakCount, cornerValues[corner], false);
    minimumClass = min(minimumClass, bandClass);
    maximumClass = max(maximumClass, bandClass);
  }
  let firstBand = max(minimumClass, getParameterCount(params[paramsOffset + 1u]));
  let lastBand = min(maximumClass, min(getParameterCount(params[paramsOffset + 2u]), breakCount));
  var total = 0u;
  for (var band = firstBand; band <= lastBand; band++) {
    total += processBand(shouldWrite, baseTriangle + total, band, breakCount);
  }
  return total;
}`}var k=`GPUIsobands`,A=class{id;props;requiredHalo;maximumBreakCount;cellCount;triangleCapacity;edgeCapacity;constructor(e){this.id=e.id??`isobands`,this.props=e;let{id:t}=this,{output:n}=e;this.requiredHalo=n.edges?2:+!!n.triangles;let r=m(t,e.grid),{width:i,height:a}=e.grid;o(t,`grid width`,i,2,2147483647),o(t,`grid height`,a,2,2147483647),this.cellCount=(i-1)*(a-1),b(t,`values`,e.values,e.grid,r),f(t,e.noDataValue),s(t,`mask`,e.mask,`uint32`,r),s(t,`breaks`,e.breaks,`float32`,1),this.maximumBreakCount=e.breaks.length,s(t,`parameters`,e.parameters,`float32`,E),s(t,`output.bandClasses`,n.bandClasses,`uint32`,r);let u=[n.triangles,n.triangleBands,n.status?.count,n.status?.overflow],d=u.some(e=>e!==void 0);if(d&&u.some(e=>e===void 0))throw Error(`${t} geometry output needs triangles, triangleBands, status.count and status.overflow together`);let p=[n.edges,n.edgeBands,n.status?.edgeCount,n.status?.edgeOverflow],h=p.some(e=>e!==void 0);if(h&&p.some(e=>e===void 0))throw Error(`${t} edge output needs edges, edgeBands, status.edgeCount and status.edgeOverflow together`);if(!h&&n.status?.edgeRequiredCount)throw Error(`${t} status.edgeRequiredCount belongs to the edge output`);if(!n.bandClasses&&!d&&!h)throw Error(`${t} needs output.bandClasses, the geometry output or the edge output`);if((d||h)&&_(t,e.grid),this.edgeCapacity=n.edgeBands?.length??0,h){if(n.edges.format!==`float32x4`)throw Error(`${t} output.edges must be float32x4`);if(s(t,`output.edgeBands`,n.edgeBands,`uint32`,1),n.edges.length<this.edgeCapacity)throw Error(`${t} output.edges must hold edgeBands.length (${this.edgeCapacity}) rows`);for(let[e,r]of[[`status.edgeCount`,n.status?.edgeCount],[`status.edgeOverflow`,n.status?.edgeOverflow],[`status.edgeRequiredCount`,n.status?.edgeRequiredCount]])s(t,`output.${e}`,r,`uint32`,1);if(n.edges.byteStride!==16||n.edges.rowByteLength!==16)throw Error(`${t} output.edges must be packed float32x4`)}if(!d&&(n.status?.requiredCount||n.status?.vertexCount))throw Error(`${t} status.requiredCount and status.vertexCount belong to the geometry output`);if(this.triangleCapacity=n.triangleBands?.length??0,d){if(n.triangles.format!==`float32x2`)throw Error(`${t} output.triangles must be float32x2`);if(s(t,`output.triangleBands`,n.triangleBands,`uint32`,1),n.triangles.length<3*this.triangleCapacity)throw Error(`${t} output.triangles must hold 3 * triangleBands.length (${3*this.triangleCapacity}) rows`);for(let[e,r]of[[`status.count`,n.status?.count],[`status.overflow`,n.status?.overflow],[`status.requiredCount`,n.status?.requiredCount],[`status.vertexCount`,n.status?.vertexCount]])s(t,`output.${e}`,r,`uint32`,1);let e=n.triangles;if(e.byteStride!==8||e.rowByteLength!==8)throw Error(`${t} output.triangles must be packed float32x2`)}c(t,l(n),{...C(e.values,`values`),mask:e.mask,breaks:e.breaks,parameters:e.parameters})}getCommandNodes(o){let s=this.props;S(o,this.id,[s.values],s.grid),t(o,this.id,[s.mask,s.breaks,s.parameters,...e(s.output)],{"cell counts and offsets":s.output.triangles||s.output.edges?this.cellCount*4:0,"geometry totals":s.output.triangles||s.output.edges?4:0});let{id:c,props:l,maximumBreakCount:f,cellCount:m,triangleCapacity:h,edgeCapacity:g}=this,{output:_}=l,{width:b,height:C}=l.grid;u(c,o,[...y(l.values),l.mask,l.breaks,l.parameters,_.bandClasses,_.triangles,_.triangleBands,_.status?.count,_.status?.overflow,_.status?.requiredCount,_.status?.vertexCount,_.edges,_.edgeBands,_.status?.edgeCount,_.status?.edgeOverflow,_.status?.edgeRequiredCount]);let w=x(o,`${c}-source`,l.values,l.grid),T=`const EMIT_EDGES: bool = false;
fn writeEdge(index: u32, start: vec2<f32>, end: vec2<f32>, band: u32) {}`,E=`fn writeTriangle(index: u32, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, band: u32) {}`,D=`const WIDTH: u32 = ${b}u;
const HEIGHT: u32 = ${C}u;
const MAXIMUM_BREAK_COUNT: u32 = ${f}u;
const NO_DATA_CLASS: u32 = 0xffffffffu;
${d(v(l.values)?void 0:l.noDataValue)}
${p(`countBreaksBelow`,`breaks`)}`,A=[{name:`values`,view:w.values,type:`f32`,access:`read`},{name:`breaks`,view:l.breaks,type:`f32`,access:`read`},{name:`params`,view:l.parameters,type:`f32`,access:`read`}];l.mask&&A.push({name:`validity`,view:l.mask,type:`u32`,access:`read`});let j=[...w.nodes];if(_.bandClasses&&j.push(a(o,{id:`${c}-classes`,operation:k,variant:`classes`,bindings:[...A,{name:`classesOut`,view:_.bandClasses,type:`u32`,access:`read_write`}],invocationCount:b*C,declarations:D,body:`let value = values[valuesOffset + index];
  var isValid = isFiniteValue(value) && !isNoDataValue(value);
  ${l.mask?`isValid = isValid && validity[validityOffset + index] != 0u;`:``}
  let breakCountValue = params[paramsOffset];
  let breakCount = min(u32(clamp(select(0.0, breakCountValue, isFiniteValue(breakCountValue)), 0.0, 4294967040.0)), MAXIMUM_BREAK_COUNT);
  classesOut[classesOutOffset + index] = select(NO_DATA_CLASS, countBreaksBelow(0u, breakCount, value, false), isValid);`})),_.triangles&&_.triangleBands&&_.status?.count&&_.status?.overflow){let e=O(b,!!l.mask),t=n(o,`${c}-cell-counts`,`uint32`,m),s=n(o,`${c}-cell-offsets`,`uint32`,m),u=n(o,`${c}-total`,`uint32`,1);j.push(a(o,{id:`${c}-count`,operation:k,variant:`count`,bindings:[...A,{name:`cellCountsOut`,view:t,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${D}
${E}
${T}
${e}`,body:`cellCountsOut[cellCountsOutOffset + index] = processCell(index, false, 0u);`})),j.push(...r(o,{id:`${c}-scan`,operation:k,counts:t,offsets:s,rowCount:m,total:u})),j.push(a(o,{id:`${c}-scatter`,operation:k,variant:`scatter`,bindings:[...A,{name:`cellOffsets`,view:s,type:`u32`,access:`read`},{name:`trianglesOut`,view:_.triangles,type:`f32`,access:`read_write`},{name:`bandsOut`,view:_.triangleBands,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${D}
const CAPACITY: u32 = ${h}u;
${T}
fn writeTriangle(index: u32, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, band: u32) {
  if (index >= CAPACITY) {
    return;
  }
  let offset = trianglesOutOffset + index * 6u;
  trianglesOut[offset] = a.x;
  trianglesOut[offset + 1u] = a.y;
  trianglesOut[offset + 2u] = b.x;
  trianglesOut[offset + 3u] = b.y;
  trianglesOut[offset + 4u] = c.x;
  trianglesOut[offset + 5u] = c.y;
  bandsOut[bandsOutOffset + index] = band;
}
${e}`,body:`let start = cellOffsets[cellOffsetsOffset + index];
  if (start < CAPACITY) { processCell(index, true, start); }`})),j.push(i(o,{id:`${c}-publish`,operation:k,requiredCount:u,output:{ids:_.triangleBands,status:{count:_.status.count,overflow:_.status.overflow,requiredCount:_.status.requiredCount}}})),_.status?.vertexCount&&j.push(a(o,{id:`${c}-vertex-count`,operation:k,variant:`vertex-count`,bindings:[{name:`countIn`,view:_.status?.count,type:`u32`,access:`read`},{name:`vertexCountOut`,view:_.status?.vertexCount,type:`u32`,access:`read_write`}],invocationCount:1,body:`vertexCountOut[vertexCountOutOffset] = 3u * countIn[countInOffset];`}))}if(_.edges&&_.edgeBands&&_.status?.edgeCount&&_.status?.edgeOverflow){let e=O(b,!!l.mask),t=n(o,`${c}-edge-cell-counts`,`uint32`,m),s=n(o,`${c}-edge-cell-offsets`,`uint32`,m),u=n(o,`${c}-edge-total`,`uint32`,1);j.push(a(o,{id:`${c}-edge-count`,operation:k,variant:`edge-count`,bindings:[...A,{name:`edgeCountsOut`,view:t,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${D}
${E}
const EMIT_EDGES: bool = true;
fn writeEdge(index: u32, start: vec2<f32>, end: vec2<f32>, band: u32) {}
${e}`,body:`processCell(index, false, 0u);
  edgeCountsOut[edgeCountsOutOffset + index] = cellEdgeCount;`})),j.push(...r(o,{id:`${c}-edge-scan`,operation:k,counts:t,offsets:s,rowCount:m,total:u})),j.push(a(o,{id:`${c}-edge-scatter`,operation:k,variant:`edge-scatter`,bindings:[...A,{name:`cellOffsets`,view:s,type:`u32`,access:`read`},{name:`edgesOut`,view:_.edges,type:`f32`,access:`read_write`},{name:`edgeBandsOut`,view:_.edgeBands,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${D}
const EDGE_CAPACITY: u32 = ${g}u;
${E}
const EMIT_EDGES: bool = true;
fn writeEdge(index: u32, start: vec2<f32>, end: vec2<f32>, band: u32) {
  if (index >= EDGE_CAPACITY) {
    return;
  }
  let offset = edgesOutOffset + index * 4u;
  edgesOut[offset] = start.x;
  edgesOut[offset + 1u] = start.y;
  edgesOut[offset + 2u] = end.x;
  edgesOut[offset + 3u] = end.y;
  edgeBandsOut[edgeBandsOutOffset + index] = band;
}
${e}`,body:`edgeBase = cellOffsets[cellOffsetsOffset + index];
  if (edgeBase < EDGE_CAPACITY) { processCell(index, true, 0u); }`})),j.push(i(o,{id:`${c}-edge-publish`,operation:k,requiredCount:u,output:{ids:_.edgeBands,status:{count:_.status.edgeCount,overflow:_.status.edgeOverflow,requiredCount:_.status.edgeRequiredCount}}}))}return j}};export{E as n,D as r,A as t};