import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{C as n,P as r,_ as i,j as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as c}from"./spatial-context-DmS4L1rK.js";import{n as l}from"./exact-orientation-wgsl-Dp1z44NC.js";import{a as u,t as d,u as f}from"./wgsl-common-BKrfDSni.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./cell-construction-snapshot-BWI0c0_F.js";import{s as g}from"./point-observations-CeqP-hIo.js";import{n as _}from"./define-run-CmSjKmXo.js";import{r as v}from"./lines-Dx6x66hs.js";import{tp as y}from"./entry-preview-BpX85BBF.js";var b=`GPUGridGenerator`;function x(e,t=new Float32Array(4)){if(t.length<4)throw Error(`Grid generator target must hold 4 elements`);let{minX:n,minY:r,cellWidth:i,cellHeight:a}=e;for(let e of[n,r,i,a])if(!Number.isFinite(Math.fround(e)))throw Error(`Grid generator settings must be finite`);if(Math.fround(i)<=0||Math.fround(a)<=0)throw Error(`Grid generator cellWidth and cellHeight must be positive`);return t.set([n,r,i,a]),t}function S(t,n,r){e(t,r.includes(n),`gridType must be ${r.join(` or `)}; received ${String(n)}`)}function C(e){switch(S(`getGPUGridVerticesPerCell`,e,[`square`,`hex`,`triangle`,`point`]),e){case`square`:return 4;case`hex`:return 6;case`triangle`:return 3;case`point`:return 0;default:throw Error(`Unknown grid type ${String(e)}`)}}function w(e,t,n){return S(`getGPUGridCellCount`,e,[`square`,`hex`,`triangle`,`point`]),t*n*(e===`triangle`?2:1)}var T=2**24,E=2**23;function D(e,t,n){let r=T;switch(e){case`triangle`:return{columns:r/2-1,rows:r};case`hex`:{let e=Math.floor((r-1)/2),n=Math.floor((r-1)/3);return t?{columns:n,rows:e}:{columns:e,rows:n}}default:return n||e===`point`?{columns:E,rows:E}:{columns:r,rows:r}}}function O(e,t,n){return S(`getGPUGridCornerCount`,e,[`square`,`hex`]),e===`square`?(t+1)*(n+1):2*(t*n+t+n)}var k=class g{static getMaximumAxisCellCounts(t){let n=t.id??`grid-generator`;return e(n,[`square`,`hex`,`triangle`,`point`].includes(t.gridType),`gridType must be 'square', 'hex', 'triangle' or 'point'; received ${String(t.gridType)}`),e(n,t.hexOrientation===void 0||t.hexOrientation===`pointy`||t.hexOrientation===`flat`,`hexOrientation must be 'pointy' or 'flat'; received ${String(t.hexOrientation)}`),e(n,t.hexOrientation!==`flat`||t.gridType===`hex`,`hexOrientation 'flat' needs gridType 'hex'; received ${t.gridType}`),D(t.gridType,t.hexOrientation===`flat`,t.centers??!1)}id;props;spatialContext;cellCount;verticesPerCell;cornerCount;constructor(t){t=h(t,[`id`,`gridType`,`columns`,`rows`,`hexOrientation`,`spatialContext`,[`extent`,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`]],`parameters`,[`output`,[`positions`,`centers`,`corners`,`cornerIntersects`,`intersects`]]]),this.id=t.id??`grid-generator`,this.props=t;let{id:n}=this;this.spatialContext=c(n,t.spatialContext);let s=g.getMaximumAxisCellCounts({id:n,gridType:t.gridType,hexOrientation:t.hexOrientation,centers:!!t.output.centers});if(t.gridType===`point`||t.gridType===`square`&&t.output.centers)for(let r of[`columns`,`rows`])e(n,t[r]<=E,`${r} for square/point centers must be at most ${E}; received ${t[r]}; split the grid into tiles, or use square output without centers for integer corners`);if(i(n,`columns`,t.columns,1,s.columns),i(n,`rows`,t.rows,1,s.rows),this.verticesPerCell=C(t.gridType),this.cellCount=w(t.gridType,t.columns,t.rows),this.cornerCount=t.gridType===`square`||t.gridType===`hex`?O(t.gridType,t.columns,t.rows):0,this.cellCount*Math.max(this.verticesPerCell,1)>2147483647)throw Error(`${n} grid is too large`);if(a(t.parameters,[`float32`],`${n} parameters`),t.parameters.length<4)throw Error(`${n} parameters must hold 4 float32 values`);let{positions:l,centers:u,corners:d,cornerIntersects:f}=t.output;if(d&&(a(d,[`float32x2`],`${n} output.corners`),!this.cornerCount||this.cornerCount>2147483647||d.length!==this.cornerCount))throw Error(`${n} output.corners needs a correctly sized square or hex grid`);if(f&&(a(f,[`uint32`],`${n} output.cornerIntersects`),!d||f.length!==this.cornerCount))throw Error(`${n} output.cornerIntersects needs one row per output corner`);if(t.gridType===`point`){if(!u)throw Error(`${n} point grids need output.centers`);if(l)throw Error(`${n} point grids have no output.positions`)}else if(!l&&!d)throw Error(`${n} ${t.gridType} grids need output.positions`);if(l&&(a(l,[`float32x2`],`${n} output.positions`),l.length!==this.cellCount*this.verticesPerCell))throw Error(`${n} output.positions must hold ${this.cellCount*this.verticesPerCell} rows`);if(u&&(a(u,[`float32x2`],`${n} output.centers`),u.length!==this.cellCount))throw Error(`${n} output.centers must hold ${this.cellCount} rows`);let{intersects:p}=t.output,{extent:_}=t;if(!!(p||f)!=!!_)throw Error(`${n} extent needs an intersection output and vice versa`);if(_){if(p&&a(p,[`uint32`],`${n} output.intersects`),a(_.positions,[`float32x2`],`${n} extent.positions`),a(_.featureOffsets,[`uint32`],`${n} extent.featureOffsets`),a(_.polygonOffsets,[`uint32`],`${n} extent.polygonOffsets`),a(_.ringOffsets,[`uint32`],`${n} extent.ringOffsets`),p&&p.length!==this.cellCount)throw Error(`${n} output.intersects must hold ${this.cellCount} rows`);if(_.ringOffsets.length<2)throw Error(`${n} extent.ringOffsets needs at least one ring`);if(p&&(t.gridType===`point`?!u:!l))throw Error(`${n} output.intersects needs the cell geometry output`)}let v={"output.positions":l,"output.centers":u,"output.corners":d,"output.intersects":p,"output.cornerIntersects":f};if(m(n,v,{separateDispatches:!0}),m(n,{"output.positions":l,"output.centers":u}),p){let e=t.gridType===`point`?{"output.centers":u}:{"output.positions":l};m(n,{...e,"output.intersects":p}),r(n,{"output.intersects":p},e)}f&&(m(n,{"output.corners":d,"output.cornerIntersects":f}),r(n,{"output.cornerIntersects":f},{"output.corners":d})),o(n,v,{parameters:t.parameters,"extent.positions":_?.positions,"extent.featureOffsets":_?.featureOffsets,"extent.polygonOffsets":_?.polygonOffsets,"extent.ringOffsets":_?.ringOffsets})}getCommandNodes(e){let{props:r,id:i}=this,{positions:a,centers:o,corners:c,cornerIntersects:m}=r.output,{intersects:h}=r.output,{extent:g}=r;p(e,i,{parameters:r.parameters,positions:a,centers:o,corners:c,cornerIntersects:m,intersects:h,extentPositions:h||m?g?.positions:void 0,extentRingOffsets:h||m?g?.ringOffsets:void 0}),g&&(h||m)&&n(e.device,i,`extent bounds scratch`,16,`use a device supporting four storage words`);let _=r.gridType===`hex`&&r.hexOrientation===`flat`,v=[{name:`parameters`,view:r.parameters,type:`f32`,access:`read`}];a&&v.push({name:`positionsOut`,view:a,type:`f32`,access:`read_write`}),o&&v.push({name:`centersOut`,view:o,type:`f32`,access:`read_write`});let y=[];(a||o)&&y.push(s(e,{id:`${i}-generate`,operation:b,variant:_?`hex-flat`:r.gridType,bindings:v,invocationCount:this.cellCount,declarations:`const COLUMNS: u32 = ${r.columns}u;
const SQRT3: f32 = 1.7320508;
const CELLS_PER_ROW: u32 = ${r.gridType===`triangle`?2*r.columns:r.columns}u;
${A}
${r.gridType===`triangle`?j:``}
${r.gridType===`hex`&&o?M:``}
${r.gridType===`hex`&&a?P(_):``}

${a?`fn writeVertex(cell: u32, slot: u32, p: vec2<f32>) {
  let base = positionsOutOffset + 2u * (cell * `+this.verticesPerCell+`u + slot);
  positionsOut[base] = p.x;
  positionsOut[base + 1u] = p.y;
}`:``}`,body:`let origin = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let w = parameters[parametersOffset + 2u];
  let h = parameters[parametersOffset + 3u];
  let row = index / CELLS_PER_ROW;
  let column = index % CELLS_PER_ROW;
  var center = vec2<f32>(0.0);
${I(r.gridType,!!a,!!o,_)}
  ${o?`centersOut[centersOutOffset + 2u * index] = center.x;
  centersOut[centersOutOffset + 2u * index + 1u] = center.y;`:``}`})),c&&y.push(s(e,{id:`${i}-corners`,operation:b,variant:_?`corners-hex-flat`:`corners-${r.gridType}`,bindings:[{name:`parameters`,view:r.parameters,type:`f32`,access:`read`},{name:`cornersOut`,view:c,type:`f32`,access:`read_write`}],invocationCount:this.cornerCount,declarations:`const COLUMNS: u32 = ${_?r.rows:r.columns}u;
${A}
${r.gridType===`square`?``:P(_)}`,body:`let origin = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let width = parameters[parametersOffset + 2u];
  let height = parameters[parametersOffset + 3u];
  ${N(r.gridType===`square`,_)}
  cornersOut[cornersOutOffset + 2u * index] = corner.x;
  cornersOut[cornersOutOffset + 2u * index + 1u] = corner.y;`}));let x;g&&(h||m)&&(x=t(e,`${i}-extent-bounds`,`uint32`,4),y.push(s(e,{id:`${i}-extent-bounds-initialize`,operation:b,variant:`extent-bounds-initialize`,bindings:[{name:`bounds`,view:x,type:`u32`,access:`read_write`}],invocationCount:1,body:`bounds[boundsOffset] = 0xffffffffu; bounds[boundsOffset + 1u] = 0xffffffffu; bounds[boundsOffset + 2u] = 0u; bounds[boundsOffset + 3u] = 0u;`}),s(e,{id:`${i}-extent-bounds`,operation:b,variant:`extent-bounds`,bindings:[{name:`extentPositions`,view:g.positions,type:`f32`,access:`read`},{name:`bounds`,view:x,type:`atomic<u32>`,access:`read_write`}],invocationCount:g.positions.length,declarations:`${f}
${u}`,body:`let point = vec2f(extentPositions[extentPositionsOffset + 2u * index], extentPositions[extentPositionsOffset + 2u * index + 1u]);
  if (isFiniteBits(point.x) && isFiniteBits(point.y)) {
    atomicMin(&bounds[boundsOffset], getOrderedKey(point.x));
    atomicMin(&bounds[boundsOffset + 1u], getOrderedKey(point.y));
    atomicMax(&bounds[boundsOffset + 2u], getOrderedKey(point.x));
    atomicMax(&bounds[boundsOffset + 3u], getOrderedKey(point.y));
  }`})));for(let[t,n,u,f,p]of[[h,r.gridType===`point`?o:a,this.cellCount,r.gridType===`point`,`intersects`],[m,c,this.cornerCount,!0,`corner-intersects`]])t&&g&&y.push(s(e,{id:`${i}-${p}`,operation:b,variant:`intersects`,bindings:[{name:`cellVertices`,view:n,type:`f32`,access:`read`},{name:`extentPositions`,view:g.positions,type:`f32`,access:`read`},{name:`extentRingOffsets`,view:g.ringOffsets,type:`u32`,access:`read`},{name:`intersectsOut`,view:t,type:`u32`,access:`read_write`},{name:`extentBounds`,view:x,type:`u32`,access:`read`}],invocationCount:u,declarations:`const VERTICES_PER_CELL: u32 = ${f?1:this.verticesPerCell}u;
const IS_POINT: bool = ${f};
const RING_COUNT: u32 = ${g.ringOffsets.length-1}u;
const EXTENT_VERTEX_COUNT: u32 = ${g.positions.length}u;
${l}
${d}
${F}`,body:`intersectsOut[intersectsOutOffset + index] = select(0u, 1u, cellIntersectsExtent(index));`}));return y}},A=`
fn gridLatticeProductMayOverflow(index: f32, spacing: f32) -> bool {
  let spacingExponent = (bitcast<u32>(spacing) >> 23u) & 255u;
  let indexExponent = (bitcast<u32>(index) >> 23u) & 255u;
  // 381 = 127 + 2 * 127: a product with unbiased exponent sum 127 can overflow.
  return spacingExponent + indexExponent >= 381u;
}

fn gridLatticeCoordinate(origin: f32, index: f32, spacing: f32) -> f32 {
  // Only a large product that can cancel against the origin needs scaled arithmetic.
  if (origin < 0.0 && spacing > 0.0 && gridLatticeProductMayOverflow(index, spacing)) {
    return ldexp(ldexp(origin, -2i) + index * ldexp(spacing, -2i), 2i);
  }
  return origin + index * spacing;
}
`,j=`
fn gridTriangleMean(first: f32, second: f32, third: f32) -> f32 {
  let lower = min(first, min(second, third));
  let upper = max(first, max(second, third));
  let magnitude = max(abs(lower), abs(upper));
  let exponent = bitcast<u32>(magnitude) & 0x7f800000u;
  if (exponent >= 0x7e800000u && exponent < 0x7f800000u) {
    let scaledFirst = ldexp(first, -2i);
    let scaledSecond = ldexp(second, -2i);
    let scaledThird = ldexp(third, -2i);
    var mean = (scaledFirst + scaledSecond + scaledThird) / 3.0;
    // Close, same-sign vertices retain local precision by averaging their offsets.
    if (lower >= 0.0 || upper <= 0.0) {
      mean = scaledFirst + ((scaledSecond - scaledFirst) + (scaledThird - scaledFirst)) / 3.0;
    }
    return ldexp(clamp(mean, ldexp(lower, -2i), ldexp(upper, -2i)), 2i);
  }
  return (first + second + third) / 3.0;
}
`,M=`
fn gridHexCenter(origin: vec2f, width: f32, column: u32, row: u32) -> vec2f {
  let halfWidth = 0.5 * width;
  let circumradius = width / SQRT3;
  let stagger = row & 1u;
  let columnIndex = f32(2u * column + 1u + stagger);
  let rowIndex = f32(3u * row + 2u);
  let rowSpacing = halfWidth / SQRT3;
  var along: f32;
  var across: f32;
  if (origin.x < 0.0 && gridLatticeProductMayOverflow(columnIndex, halfWidth)) {
    along = gridLatticeCoordinate(origin.x, columnIndex, halfWidth);
  } else {
    along = origin.x + (halfWidth + f32(column) * width + select(0.0, halfWidth, stagger != 0u));
  }
  if (origin.y < 0.0 && gridLatticeProductMayOverflow(rowIndex, rowSpacing)) {
    across = gridLatticeCoordinate(origin.y, rowIndex, rowSpacing);
  } else {
    across = origin.y + (circumradius + f32(row) * 1.5 * circumradius);
  }
  return vec2f(along, across);
}
`;function N(e,t){return e?`let corner = vec2f(
    gridLatticeCoordinate(origin.x, f32(index % (COLUMNS + 1u)), width),
    gridLatticeCoordinate(origin.y, f32(index / (COLUMNS + 1u)), height));`:`var row = 0u;
  var column = 0u;
  var slot = index;
  let firstRowCount = 4u * COLUMNS + 2u;
  if (index < firstRowCount) {
    if (index >= 6u) {
      column = 1u + (index - 6u) / 4u;
      slot = (index - 6u) % 4u;
      slot = select(slot, slot + 2u, slot >= 2u);
    }
  } else {
    let rowCount = 2u * COLUMNS + 2u;
    row = 1u + (index - firstRowCount) / rowCount;
    let local = (index - firstRowCount) % rowCount;
    let firstCellCount = select(4u, 3u, (row & 1u) == 1u);
    slot = local;
    if (local >= firstCellCount) {
      column = 1u + (local - firstCellCount) / 2u;
      slot = (local - firstCellCount) % 2u;
    }
    // The right boundary of an odd row adds the bottom-right vertex of its final cell.
    if ((row & 1u) == 1u && local == rowCount - 1u) {
      column = COLUMNS - 1u;
      slot = 5u;
    }
  }
  let corner = hexLatticeVertex(origin, width, column, row, slot);`}function P(e){return`fn hexLatticeVertex(origin: vec2f, width: f32, latticeColumn: u32, latticeRow: u32, slot: u32) -> vec2f {
  let horizontal = array<i32, 6>(1, 0, -1, -1, 0, 1);
  let vertical = array<i32, 6>(1, 2, 1, -1, -2, -1);
  let lattice = vec2f(f32(2u * latticeColumn + (latticeRow & 1u)) + f32(horizontal[slot]) + 1.0,
    f32(3u * latticeRow) + f32(vertical[slot]) + 2.0);
  let spacing = vec2f(0.5 * width, 0.5 * width / 1.7320508)${e?`.yx`:``};
  let indices = lattice${e?`.yx`:``};
  return vec2f(gridLatticeCoordinate(origin.x, indices.x, spacing.x),
    gridLatticeCoordinate(origin.y, indices.y, spacing.y));
}`}var F=`
fn cellVertex(cell: u32, slot: u32) -> vec2f {
  let base = cellVerticesOffset + 2u * (cell * VERTICES_PER_CELL + slot);
  return vec2f(cellVertices[base], cellVertices[base + 1u]);
}
fn extentVertex(vertex: u32) -> vec2f {
  let base = extentPositionsOffset + 2u * vertex;
  return vec2f(extentPositions[base], extentPositions[base + 1u]);
}
fn ringStart(ring: u32) -> u32 { return extentRingOffsets[extentRingOffsetsOffset + ring]; }
fn ringEnd(ring: u32) -> u32 {
  return min(extentRingOffsets[extentRingOffsetsOffset + ring + 1u], EXTENT_VERTEX_COUNT);
}
// Second vertex of the edge leaving 'vertex' in its ring (the ring closes implicitly).
fn nextVertex(vertex: u32, first: u32, last: u32) -> u32 {
  return select(vertex + 1u, first, vertex + 1u >= last);
}
fn insideBox(a: vec2f, b: vec2f, c: vec2f) -> bool {
  return c.x >= min(a.x, b.x) && c.x <= max(a.x, b.x) && c.y >= min(a.y, b.y) && c.y <= max(a.y, b.y);
}
// True when the closed segments p1p2 and q1q2 share a point.
fn segmentsTouch(p1: vec2f, p2: vec2f, q1: vec2f, q2: vec2f) -> bool {
  let o1 = orientSign(p1, p2, q1);
  let o2 = orientSign(p1, p2, q2);
  let o3 = orientSign(q1, q2, p1);
  let o4 = orientSign(q1, q2, p2);
  if (o1 == 2 || o2 == 2 || o3 == 2 || o4 == 2) { return false; }
  if (o1 != o2 && o3 != o4) { return true; }
  if (o1 == 0 && insideBox(p1, p2, q1)) { return true; }
  if (o2 == 0 && insideBox(p1, p2, q2)) { return true; }
  if (o3 == 0 && insideBox(q1, q2, p1)) { return true; }
  if (o4 == 0 && insideBox(q1, q2, p2)) { return true; }
  return false;
}
// Even-odd containment of 'point' in the extent rings; boundary counts as inside.
fn extentContains(point: vec2f) -> bool {
  var isInside = false;
  for (var ring = 0u; ring < RING_COUNT; ring++) {
    let first = ringStart(ring);
    let last = ringEnd(ring);
    for (var vertex = first; vertex < last; vertex++) {
      let a = extentVertex(vertex);
      let b = extentVertex(nextVertex(vertex, first, last));
      let side = orientSign(a, b, point);
      if (side == 2) { continue; }
      if (side == 0 && insideBox(a, b, point)) { return true; }
      if (a.y <= point.y && b.y > point.y && side > 0) { isInside = !isInside; }
      if (b.y <= point.y && a.y > point.y && side < 0) { isInside = !isInside; }
    }
  }
  return isInside;
}
// Convex counter-clockwise cell contains 'point' (boundary included).
fn cellContains(cell: u32, point: vec2f) -> bool {
  for (var slot = 0u; slot < VERTICES_PER_CELL; slot++) {
    let side = orientSign(cellVertex(cell, slot), cellVertex(cell, (slot + 1u) % VERTICES_PER_CELL), point);
    if (side < 0 || side == 2) { return false; }
  }
  return true;
}
// The extent bounding box rejects most cells of a view-filling grid before any edge is read. A
// bounds word that was never written decodes to NaN, which fails every comparison and rejects
// nothing.
fn missesExtentBounds(low: vec2f, high: vec2f) -> bool {
  let extentLow = vec2f(decodeOrderedKey(extentBounds[extentBoundsOffset]), decodeOrderedKey(extentBounds[extentBoundsOffset + 1u]));
  let extentHigh = vec2f(decodeOrderedKey(extentBounds[extentBoundsOffset + 2u]), decodeOrderedKey(extentBounds[extentBoundsOffset + 3u]));
  return high.x < extentLow.x || low.x > extentHigh.x || high.y < extentLow.y || low.y > extentHigh.y;
}
fn cellIntersectsExtent(cell: u32) -> bool {
  if (IS_POINT) {
    let point = cellVertex(cell, 0u);
    if (missesExtentBounds(point, point)) { return false; }
    return extentContains(point);
  }
  var low = cellVertex(cell, 0u);
  var high = low;
  for (var slot = 1u; slot < VERTICES_PER_CELL; slot++) {
    let corner = cellVertex(cell, slot);
    low = min(low, corner);
    high = max(high, corner);
  }
  if (missesExtentBounds(low, high)) { return false; }
  // Contact test: an extent edge whose box misses the cell box cannot touch the cell, so only the
  // few edges near the cell pay for exact predicates.
  for (var ring = 0u; ring < RING_COUNT; ring++) {
    let first = ringStart(ring);
    let last = ringEnd(ring);
    for (var vertex = first; vertex < last; vertex++) {
      let q1 = extentVertex(vertex);
      let q2 = extentVertex(nextVertex(vertex, first, last));
      if (max(q1.x, q2.x) < low.x || min(q1.x, q2.x) > high.x ||
          max(q1.y, q2.y) < low.y || min(q1.y, q2.y) > high.y) {
        continue;
      }
      for (var slot = 0u; slot < VERTICES_PER_CELL; slot++) {
        if (segmentsTouch(cellVertex(cell, slot), cellVertex(cell, (slot + 1u) % VERTICES_PER_CELL), q1, q2)) {
          return true;
        }
      }
    }
  }
  // No contact, so the cell outline lies wholly inside or wholly outside the extent (it never
  // crosses the boundary): one corner decides, instead of one containment scan per corner.
  if (extentContains(cellVertex(cell, 0u))) { return true; }
  // No contact: a ring is either wholly inside the cell or wholly outside it.
  for (var ring = 0u; ring < RING_COUNT; ring++) {
    if (ringEnd(ring) > ringStart(ring) && cellContains(cell, extentVertex(ringStart(ring)))) {
      return true;
    }
  }
  return false;
}`;function I(e,t,n,r){let i=e=>t?e:``;switch(e){case`square`:case`point`:{let t=`let lower = vec2f(gridLatticeCoordinate(origin.x, f32(column), w),
    gridLatticeCoordinate(origin.y, f32(row), h));
  center = lower + 0.5 * vec2<f32>(w, h);`;return e===`point`?t:`${t}
  ${i(`// Every vertex from the lattice expression (as the corner output), so neighbours share bits.
  let upper = vec2f(gridLatticeCoordinate(origin.x, f32(column + 1u), w),
    gridLatticeCoordinate(origin.y, f32(row + 1u), h));
  writeVertex(index, 0u, lower);
  writeVertex(index, 1u, vec2<f32>(upper.x, lower.y));
  writeVertex(index, 2u, upper);
  writeVertex(index, 3u, vec2<f32>(lower.x, upper.y));`)}`}case`hex`:return r?`${n?`center = gridHexCenter(origin.yx, w, row, column).yx;`:``}
  ${i(`for (var corner = 0u; corner < 6u; corner++) {
    // Flat top: first corner at angle 0, counter-clockwise. Pointy-frame slot (7 - corner) % 6 is
    // that corner after the axis swap.
    writeVertex(index, corner, hexLatticeVertex(origin, w, row, column, (7u - corner) % 6u));
  }`)}`:`${n?`center = gridHexCenter(origin, w, column, row);`:``}
  ${i(`for (var corner = 0u; corner < 6u; corner++) {
    // Pointy top: first corner at 30 degrees, counter-clockwise.
    writeVertex(index, corner, hexLatticeVertex(origin, w, column, row, corner));
  }`)}`;case`triangle`:return`let pairIndex = column / 2u;
  let half = 0.5 * w;
  let step = 2u * pairIndex + (row & 1u);
  let y0 = gridLatticeCoordinate(origin.y, f32(row), h);
  let y1 = gridLatticeCoordinate(origin.y, f32(row + 1u), h);
  var a: vec2<f32>;
  var b: vec2<f32>;
  var c: vec2<f32>;
  if ((column & 1u) == 0u) {
    a = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step), half), y0);
    b = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 2u), half), y0);
    c = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 1u), half), y1);
  } else {
    a = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 2u), half), y0);
    b = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 3u), half), y1);
    c = vec2<f32>(gridLatticeCoordinate(origin.x, f32(step + 1u), half), y1);
  }
  center = vec2f(gridTriangleMean(a.x, b.x, c.x), gridTriangleMean(a.y, b.y, c.y));
  ${i(`writeVertex(index, 0u, a);
  writeVertex(index, 1u, b);
  writeVertex(index, 2u, c);`)}`;default:throw Error(`Unknown grid type ${String(e)}`)}}var L=[`square`,`hex`,`triangle`],R=20,z=12,B=_({parameters:y,caption:`Sampling grid over Carolina rain gauges. Cell spacing changes while station locations stay fixed.`,createInputs:({random:e,world:t})=>{let{positions:n,rain:r}=g(e,t,180,!0),i=n.filter((e,t)=>t%2==0),a=n.filter((e,t)=>t%2==1);return{positions:n,rain:r,minX:Math.min(...i),minY:Math.min(...a),shift:[0,0]}},build(e,t,n){let r=L[n.gridType],i=w(r,R,z),a=C(r),o=e.allocate(`cell-positions`,`float32x2`,i*a),s=e.allocate(`cell-centers`,`float32x2`,i),c=e.allocate(`grid-parameters`,`float32`,4);e.graph.add(new k({gridType:r,columns:R,rows:z,hexOrientation:r===`hex`?n.hexOrientation===0?`pointy`:`flat`:void 0,parameters:c.view,output:{positions:o.view,centers:s.view}}));let l=e.upload(`ring-offsets`,`uint32`,Uint32Array.from({length:i+1},(e,t)=>t*a));return{outputs:{centers:s,...v(e,`cells`,o,l,{closed:!0}),stations:e.upload(`stations`,`float32x2`,t.positions),rainfall:e.upload(`rainfall-mm`,`float32`,t.rain)},update:e=>{let n=r===`hex`;c.write(x({minX:t.minX+t.shift[0],minY:t.minY+t.shift[1],cellWidth:e.cellWidth,cellHeight:n?e.cellWidth*.8660254:e.cellWidth}))}}},rebuildOn:[`gridType`,`hexOrientation`],interaction:{kind:`drag`,hint:`slide the grid origin`,rest:({inputs:e,toUnit:t})=>t([e.minX,e.minY]),resolve(e,{inputs:t,values:n}){let r=n.cellWidth,i=n.gridType===1?r*.8660254:r,a=(e,t)=>(e%t+t)%t;t.shift=[a(e.x-t.minX,r),a(e.y-t.minY,i)];let o=[t.minX+t.shift[0],t.minY+t.shift[1]];return{rerun:!0,glyphs:[{shape:`box`,minimum:o,maximum:[o[0]+r,o[1]+i]},{shape:`crosshair`,at:o}],readout:`origin ${o[0].toFixed(2)}, ${o[1].toFixed(2)} · cellWidth ${r.toFixed(3)}`}}},draw:({outputs:e})=>[{layer:`segments`,nodes:e.points,edges:e.edges,color:[.4,.53,.65,.65],radius:1.4},{layer:`dots`,positions:e.centers,color:[.5,.6,.7,.65],radius:2},{layer:`dots`,positions:e.stations,values:e.rainfall,context:!0,ramp:`sequential`,radius:5.5}]});export{B as default};