import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,s as r,t as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as a,a as o,c as s,d as c,f as l,g as u,h as d,i as f,l as p,m,n as h,o as g,p as _,r as v,s as y,t as b,u as x,v as S}from"./voxelization-kernels-TXSgzFnu.js";import{b as C}from"./spatial-context-DmS4L1rK.js";import{d as w,n as T,r as E}from"./construction-snapshot-DoJVhTks.js";import{D,N as ee,O,P as k,_ as A,j as te,v as ne,w as re}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as ie}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as ae}from"./raster-storage-preflight-7PdhsIKy.js";import{t as oe}from"./raster-view-validation-CV1Y_wvR.js";import{t as se}from"./gpu-reduction-3lRYdrui.js";import{t as ce}from"./gpu-polygon-rasterization-DFOO54oP.js";import{i as le,t as ue}from"./polygon-rasterization-parameters-CjfCVhIk.js";import{t as de}from"./gpu-scan-DYqXBYCv.js";import{t as fe}from"./load-balanced-for-each-CnGbwNEl.js";import{r as pe}from"./scan-total-B7xJNn_n.js";import{n as me}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as j}from"./gpu-pointcloud-voxel-downsample-CFYTawtc.js";import{n as M}from"./define-run-CmSjKmXo.js";import{a as N}from"./pointer-overlay-BrluZLp7.js";import{Ks as P}from"./entry-preview-BpX85BBF.js";var F=`
// Keep GPUPolygonRasterization's row ranges and crossing budget exact even when both
// sides of a scene-space row center round to the same normalized ordinate.
fn preserveFootprintRow(value: f32, normalized: f32, origin: f32, size: f32) -> f32 {
  let row = u32(clamp(ceil(normalized - 0.5), 0.0, f32(HEIGHT)));
  if ((row == 0u || compareVoxelPlane(value, origin, size, f32(row) - 0.5) > 0) &&
      (row == HEIGHT || compareVoxelPlane(value, origin, size, f32(row) + 0.5) <= 0)) {
    return normalized;
  }
  let exactRow = getVoxelThreshold(value, origin, size, HEIGHT, 0.5, false);
  if (exactRow < row) { return f32(exactRow) + 0.5; }
  // The next float above the preceding center has the exact desired ceil(y - 0.5).
  return bitcast<f32>(bitcast<u32>(f32(exactRow) - 0.5) + 1u);
}
`,I=`
fn crossesFootprintRay(first: vec2f, second: vec2f, origin: vec2f, size: f32, center: vec2f) -> bool {
  let firstAbove = compareVoxelPlane(first.y, origin.y, size, center.y) > 0;
  let secondAbove = compareVoxelPlane(second.y, origin.y, size, center.y) > 0;
  if (firstAbove == secondAbove) { return false; }
  // Count crossings strictly to the right. The lower endpoint belongs to the row.
  let side = orientVoxelGridProjection(first, second, origin, size, center);
  // Parentheses keep WGSL template disambiguation from consuming the comparisons.
  return select((side < 0), (side > 0), secondAbove);
}

fn loadFootprintPosition(vertex: u32) -> vec2f {
  let start = positionsOffset + 2u * vertex;
  return vec2f(positions[start], positions[start + 1u]);
}

fn coversFootprintCenter(firstPolygon: u32, endPolygon: u32, origin: vec2f, size: f32, center: vec2f) -> bool {
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
    let endRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
    var covered = false;
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffsets[ringOffsetsOffset + ring];
      let endVertex = ringOffsets[ringOffsetsOffset + ring + 1u];
      var previous = loadFootprintPosition(endVertex - 1u);
      for (var vertex = firstVertex; vertex < endVertex; vertex++) {
        let current = loadFootprintPosition(vertex);
        covered = covered != crossesFootprintRay(previous, current, origin, size, center);
        previous = current;
      }
    }
    if (covered) { return true; }
  }
  return false;
}
`,L=6;function R(e,t,s,c,l,u){let{WIDTH:d,HEIGHT:p}=x(s),m=l.density.length,_=w(e,`${t}-normalized-footprints`,`float32x2`,c.positions.length),y=z(c),S={positions:w(e,`${t}-footprint-positions`,`float32x2`,c.positions.length),featureOffsets:w(e,`${t}-safe-feature-offsets`,`uint32`,c.featureOffsets.length),polygonOffsets:w(e,`${t}-safe-polygon-offsets`,`uint32`,c.polygonOffsets.length),ringOffsets:w(e,`${t}-safe-ring-offsets`,`uint32`,c.ringOffsets.length),ranges:w(e,`${t}-feature-ranges`,`uint32`,c.heightRanges.length*L),parameters:w(e,`${t}-footprint-affine`,`float32`,4),zones:w(e,`${t}-footprint-zones`,`uint32`,d*p),boundary:w(e,`${t}-footprint-boundary`,`uint32`,d*p),overflow:w(e,`${t}-footprint-overflow`,`uint32`,1)},C=[i(e,{id:`${t}-clear-occupancy`,operation:o,view:l.occupancy,type:`u32`,value:`0u`}),r(e,{id:`${t}-footprint-affine-values`,operation:o,variant:`unit-footprint-affine`,bindings:[n(`extent`,S.parameters,`read_write`)],invocationCount:4,body:`extent[extentOffset + index] = select(0.0, 1.0, index >= 2u);`}),r(e,{id:`${t}-normalize-footprint`,operation:o,variant:`normalize-footprint`,bindings:[n(`positions`,c.positions),n(`parameters`,s.parameters),n(`normalized`,_,`read_write`),n(`diagnostics`,u,`atomic`)],invocationCount:c.positions.length,declarations:`${v}
override HEIGHT: u32;
${F}`,constants:{HEIGHT:p},body:`if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  let start = positionsOffset + index * 2u;
  let position = getLocalVoxelPosition(vec3f(positions[start], positions[start + 1u], getOrigin().z));
  if (!position.valid) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    atomicStore(&diagnostics[diagnosticsOffset + 3u], 1u);
    return;
  }
  let destination = normalizedOffset + index * 2u;
  normalized[destination] = position.coordinates.x;
  normalized[destination + 1u] =
    preserveFootprintRow(positions[start + 1u], position.coordinates.y, getOrigin().y, getVoxelSize());`}),he(e,t,u,y),r(e,{id:`${t}-sanitize-offsets`,operation:o,variant:`sanitize-footprint-offsets`,bindings:[n(`diagnostics`,u),...y.flatMap(([e,t])=>[n(e,t),n(`${e}Safe`,S[e],`read_write`)])],invocationCount:Math.max(...y.map(([,e])=>e.length)),body:`let valid = (diagnostics[diagnosticsOffset + 2u] | diagnostics[diagnosticsOffset + 3u]) == 0u;
  ${y.map(([e,t,n])=>`if (index < ${t.length}u) {
    // A zero-based partition with the correct terminal stays safe even on invalid input.
    let emptyOffset = select(${n}u, 0u, index == 0u);
    ${e}Safe[${e}SafeOffset + index] = select(emptyOffset, ${e}[${e}Offset + index], valid);
  }`).join(`
  `)}`}),r(e,{id:`${t}-prepare-feature-ranges`,operation:o,variant:`prepare-footprint-and-height`,bindings:[n(`featureOffsets`,S.featureOffsets),n(`polygonOffsets`,S.polygonOffsets),n(`ringOffsets`,S.ringOffsets),n(`heightRanges`,c.heightRanges),n(`parameters`,s.parameters),n(`diagnostics`,u,`atomic`),n(`ranges`,S.ranges,`read_write`)],invocationCount:c.heightRanges.length,declarations:`${h}
${a}
override DEPTH: u32;`,constants:{DEPTH:s.dimensions[2]},body:`let range = rangesOffset + index * ${L}u;
  ranges[range] = 0u;
  ranges[range + 1u] = 0u;
  ranges[range + 2u] = 0u;
  ranges[range + 3u] = 0u;
  ranges[range + 4u] = 0u;
  ranges[range + 5u] = 0u;
  if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  let rangeStart = heightRangesOffset + index * 2u;
  let base = heightRanges[rangeStart];
  let top = heightRanges[rangeStart + 1u];
  if (!isFiniteValue(base) || !isFiniteValue(top) || compareVoxelCoordinates(base, top) >= 0) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  if (atomicLoad(&diagnostics[diagnosticsOffset + 3u]) != 0u) { return; }
  let origin = getOrigin().z;
  let size = getVoxelSize();
  let first = getVoxelThreshold(base, origin, size, DEPTH, 0.5, false);
  let end = getVoxelThreshold(top, origin, size, DEPTH, 0.5, false);
  if (first == end) { return; }
  let polygonStart = featureOffsets[featureOffsetsOffset + index];
  let polygonEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
  let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
  ranges[range] = ringOffsets[ringOffsetsOffset + ringStart];
  ranges[range + 1u] = ringOffsets[ringOffsetsOffset + ringEnd];
  ranges[range + 2u] = first;
  ranges[range + 3u] = end;
  ranges[range + 4u] = polygonStart;
  ranges[range + 5u] = polygonEnd;`})];for(let i=0;i<c.heightRanges.length;i++){let g=`${t}-feature-${i}`,v=e.createDataView(S.ranges.buffer,{format:`uint32`,byteOffset:i*L*Uint32Array.BYTES_PER_ELEMENT,length:L});C.push(...c.positions.length*p>=2**32?ge(e,g,_,S.ringOffsets,v,u,p):[],r(e,{id:`${g}-mask-footprint`,operation:o,variant:`mask-inactive-footprint`,bindings:[n(`normalized`,_),n(`ranges`,v),n(`diagnostics`,u),n(`masked`,S.positions,`read_write`)],invocationCount:c.positions.length,body:`var position = vec2f(-2.0);
  if (diagnostics[diagnosticsOffset + 1u] == 0u &&
      index >= ranges[rangesOffset] && index < ranges[rangesOffset + 1u]) {
    let source = normalizedOffset + index * 2u;
    position = vec2f(normalized[source], normalized[source + 1u]);
  }
  let destination = maskedOffset + index * 2u;
  masked[destination] = position.x;
  masked[destination + 1u] = position.y;`}),...new ce({id:`${g}-rasterize`,grid:{width:d,height:p,affine:[1,0,0,0,1,0],pixelInterpretation:`area`},parameters:S.parameters,positions:S.positions,featureOffsets:S.featureOffsets,polygonOffsets:S.polygonOffsets,ringOffsets:S.ringOffsets,crossingCapacity:c.crossingCapacity,output:{zones:S.zones,boundary:S.boundary,status:{overflow:S.overflow}}}).getCommandNodes(e),r(e,{id:`${g}-refine-footprint`,operation:o,variant:`refine-translated-footprint-boundary`,bindings:[n(`parameters`,s.parameters),n(`positions`,c.positions),n(`ranges`,v),n(`polygonOffsets`,S.polygonOffsets),n(`ringOffsets`,S.ringOffsets),n(`boundary`,S.boundary),n(`rasterOverflow`,S.overflow),n(`zones`,S.zones,`read_write`)],invocationCount:d*p,constants:{WIDTH:d,FEATURE_ROW:i},declarations:`${h}
${a}
override WIDTH: u32;
override FEATURE_ROW: u32;
${I}`,body:`if (boundary[boundaryOffset + index] == 0u ||
      rasterOverflow[rasterOverflowOffset] != 0u) { return; }
  let firstPolygon = ranges[rangesOffset + 4u];
  let endPolygon = ranges[rangesOffset + 5u];
  let origin = getOrigin().xy;
  let size = getVoxelSize();
  if (firstPolygon == endPolygon ||
      (size == 1.0 && all((bitcast<vec2u>(origin) & vec2u(0x7fffffffu)) == vec2u(0u)))) { return; }
  let center = vec2f(f32(index % WIDTH), f32(index / WIDTH)) + vec2f(0.5);
  let covered = coversFootprintCenter(firstPolygon, endPolygon, origin, size, center);
  zones[zonesOffset + index] = select(${ue}u, FEATURE_ROW, covered);`}),r(e,{id:`${g}-fill`,operation:o,variant:`extrude-footprint`,bindings:[n(`zones`,S.zones),n(`rasterOverflow`,S.overflow),n(`ranges`,v),n(`diagnostics`,u,`atomic`),n(`occupancy`,l.occupancy,`atomic`)],invocationCount:m,constants:{...x(s),FEATURE_ROW:i},declarations:`${b}
override FEATURE_ROW: u32;
${f}`,body:`if (rasterOverflow[rasterOverflowOffset] != 0u) {
    if (index == 0u) { atomicStore(&diagnostics[diagnosticsOffset + 1u], 1u); }
    return;
  }
  let columns = WIDTH * HEIGHT;
  let layer = index / columns;
  if (layer >= ranges[rangesOffset + 2u] && layer < ranges[rangesOffset + 3u] &&
      zones[zonesOffset + index % columns] == FEATURE_ROW) {
    markOccupied(index);
  }`}))}return C.push(g(e,t,u,m,l)),C}function z(e){return[[`featureOffsets`,e.featureOffsets,e.polygonOffsets.length-1,1],[`polygonOffsets`,e.polygonOffsets,e.ringOffsets.length-1,1],[`ringOffsets`,e.ringOffsets,e.positions.length,3]]}function he(e,t,i,a){return r(e,{id:`${t}-validate-offsets`,operation:o,variant:`validate-footprint-offsets`,bindings:[...a.map(([e,t])=>n(e,t)),n(`diagnostics`,i,`atomic`)],invocationCount:Math.max(...a.map(([,e])=>e.length)),body:`if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  var invalidRows = 0u;
  ${a.map(([e,t,n,r])=>`if (index < ${t.length}u) {
    let value = ${e}[${e}Offset + index];
    var invalid = value > ${n}u || (index == 0u && value != 0u);
    if (index + 1u < ${t.length}u) {
      let next = ${e}[${e}Offset + index + 1u];
      invalid = invalid || next < value || next - value < ${r}u;
    } else {
      invalid = invalid || value != ${n}u;
    }
    invalidRows += select(0u, 1u, invalid);
  }`).join(`
  `)}
  if (invalidRows != 0u) {
    atomicAdd(&diagnostics[diagnosticsOffset], invalidRows);
    atomicStore(&diagnostics[diagnosticsOffset + 3u], 1u);
  }`})}var B=256;function ge(e,t,a,s,c,l,u){let d=w(e,`${t}-crossing-stripes`,`uint32`,B),f=w(e,`${t}-rounded-crossing-stripes`,`uint32`,B),p=w(e,`${t}-crossing-budget-total`,`uint32`,1);return[i(e,{id:`${t}-clear-crossing-stripes`,operation:o,view:d,type:`u32`,value:`0u`}),r(e,{id:`${t}-count-crossing-stripes`,operation:o,variant:`count-crossings-before-rasterizer`,bindings:[n(`positions`,a),n(`ringOffsets`,s),n(`ranges`,c),n(`diagnostics`,l),n(`stripes`,d,`atomic`)],invocationCount:a.length,declarations:`override HEIGHT: u32;
${le(`findFootprintRing`,`ringOffsets`,s.length-1)}
fn getFootprintRowThreshold(vertex: u32) -> u32 {
  // GPUPolygonRasterization's row threshold for the unit, area-pixel affine.
  let y = positions[positionsOffset + vertex * 2u + 1u];
  return u32(clamp(ceil(y - 0.5), 0.0, f32(HEIGHT)));
}`,constants:{HEIGHT:u},body:`if (diagnostics[diagnosticsOffset + 1u] != 0u ||
      index < ranges[rangesOffset] || index >= ranges[rangesOffset + 1u]) { return; }
  let ring = findFootprintRing(index);
  if (ring == 0xffffffffu) { return; }
  let first = ringOffsets[ringOffsetsOffset + ring];
  let end = ringOffsets[ringOffsetsOffset + ring + 1u];
  let next = select(index + 1u, first, index + 1u == end);
  if (positions[positionsOffset + index * 2u + 1u] == positions[positionsOffset + next * 2u + 1u]) { return; }
  let left = getFootprintRowThreshold(index);
  let right = getFootprintRowThreshold(next);
  // One extra row at either endpoint covers f32 threshold evaluation at integer ties.
  let count = min(HEIGHT, max(left, right) - min(left, right) + 2u);
  atomicAdd(&stripes[stripesOffset + index % ${B}u], count);`}),r(e,{id:`${t}-round-crossing-stripes`,operation:o,variant:`round-crossing-counts-up`,bindings:[n(`stripes`,d),n(`rounded`,f,`read_write`)],invocationCount:B,body:`rounded[roundedOffset + index] = (stripes[stripesOffset + index] + 255u) / 256u;`}),...new se({id:`${t}-sum-crossing-stripes`,input:f,output:p,operation:`sum`}).getCommandNodes(e),r(e,{id:`${t}-guard-footprint-crossings`,operation:o,variant:`guard-footprint-crossing-emission`,bindings:[n(`total`,p),n(`diagnostics`,l,`read_write`)],invocationCount:1,body:`if (total[totalOffset] >= 16777216u) { diagnostics[diagnosticsOffset + 1u] = 1u; }`})]}function _e(e,t){return`
${v}
override POSITION_COUNT: u32;
fn getTriangleRows(triangle: u32) -> vec3u {
  ${e?`let start = indicesOffset + triangle * 3u;
  return vec3u(indices[start], indices[start + 1u], indices[start + 2u]);`:`return vec3u(triangle * 3u) + vec3u(0u, 1u, 2u);`}
}
fn loadMeshVertex(vertex: u32) -> LocalVoxelPosition {
  let start = positionsOffset + vertex * 3u;
  let position = vec3f(positions[start], positions[start + 1u], positions[start + 2u]);
  ${t?`return getLocalVoxelPosition(position);`:`return LocalVoxelPosition(position, isWithinLocalVoxelBounds(position));`}
}
fn storeMeshVertex(vertex: u32, position: vec3f) {
  let start = trianglesOffset + vertex * 3u;
  triangles[start] = position.x;
  triangles[start + 1u] = position.y;
  triangles[start + 2u] = position.z;
}
`}var V=`
${me}
struct Triangle {
  first: vec3f,
  second: vec3f,
  third: vec3f,
}

fn orientVoxelPlane(triangle: Triangle, point: vec3f) -> i32 {
  let first = triangle.first - point;
  let second = triangle.second - point;
  let third = triangle.third - point;
  let positive = second.yzx * third.zxy;
  let negative = second.zxy * third.yzx;
  let determinant = dot(first, positive - negative);
  // With a cleared filter, the threshold is far above any flushed product in the local frame.
  let permanent = dot(abs(first), abs(positive) + abs(negative));
  if (abs(determinant) > max(1.0e-20, 0.000002 * permanent)) {
    return select(-1, 1, determinant > 0.0);
  }

  // det(a-q, b-q, c-q) is det(a,b,c) minus the three determinants replacing a row by q.
  // Evaluate the unshifted products of original float words so that small differences survive.
  var sum: VoxelSum;
  for (var replaced = 0u; replaced < 4u; replaced++) {
    let a = select(triangle.first, point, replaced == 1u);
    let b = select(triangle.second, point, replaced == 2u);
    let c = select(triangle.third, point, replaced == 3u);
    for (var axis = 0u; axis < 3u; axis++) {
      let next = (axis + 1u) % 3u;
      let last = (axis + 2u) % 3u;
      addVoxelProduct(&sum, vec3f(a[axis], b[next], c[last]), replaced != 0u);
      addVoxelProduct(&sum, vec3f(a[axis], b[last], c[next]), replaced == 0u);
    }
  }
  return voxelSumSign(&sum);
}

fn hasTinyCoordinate(point: vec2f) -> bool {
  let magnitude = bitcast<vec2u>(point) & vec2u(0x7fffffffu);
  // Differences of inputs at or above 2^-30 have normal f32 products.
  return (magnitude.x != 0u && magnitude.x < 0x30800000u) ||
    (magnitude.y != 0u && magnitude.y < 0x30800000u);
}

fn orientVoxelProjection(first: vec2f, second: vec2f, point: vec2f) -> i32 {
  if (!hasTinyCoordinate(first) && !hasTinyCoordinate(second) && !hasTinyCoordinate(point)) {
    let side = orientSign(first, second, point);
    if (side != 2) { return side; }
  }
  // Lift a 2D determinant onto z=0 with a unit-height probe below the plane.
  return orientVoxelPlane(Triangle(vec3f(first, 0.0), vec3f(second, 0.0), vec3f(point, 0.0)),
    vec3f(0.0, 0.0, -1.0));
}

fn getVoxelProjection(point: vec3f, axis: u32) -> vec2f {
  return vec2f(point[(axis + 1u) % 3u], point[(axis + 2u) % 3u]);
}
fn getTriangleNormalSigns(triangle: Triangle) -> vec3i {
  var result = vec3i(0);
  for (var axis = 0u; axis < 3u; axis++) {
    result[axis] = orientVoxelProjection(getVoxelProjection(triangle.first, axis),
      getVoxelProjection(triangle.second, axis), getVoxelProjection(triangle.third, axis));
  }
  return result;
}
`,ve=`
fn loadMeshVertex(vertex: u32) -> vec3f {
  let start = trianglesOffset + vertex * 3u;
  return vec3f(triangles[start], triangles[start + 1u], triangles[start + 2u]);
}
fn loadMeshTriangle(row: u32) -> Triangle {
  return Triangle(loadMeshVertex(row * 3u), loadMeshVertex(row * 3u + 1u),
    loadMeshVertex(row * 3u + 2u));
}
`,H=`
fn isUnitGrid(origin: vec3f, size: f32) -> bool {
  return size == 1.0 && all((bitcast<vec3u>(origin) & vec3u(0x7fffffffu)) == vec3u(0u));
}

fn getSurfaceNormalSigns(triangle: Triangle, unitGrid: bool) -> vec3i {
  if (unitGrid) { return getTriangleNormalSigns(triangle); }
  var result = vec3i(0);
  for (var axis = 0u; axis < 3u; axis++) {
    result[axis] = orientVoxelGridProjection(getVoxelProjection(triangle.first, axis),
      getVoxelProjection(triangle.second, axis), getVoxelProjection(triangle.third, axis),
      0.0, vec2f(0.0));
  }
  return result;
}

// Closed cell range. An extremum on a grid plane includes the cells on both sides.
fn getSurfaceAxisBounds(vertices: vec3f, origin: f32, size: f32, dimension: u32) -> vec2i {
  let minimum = minimumVoxelCoordinate(vertices.x, minimumVoxelCoordinate(vertices.y, vertices.z));
  let maximum = maximumVoxelCoordinate(vertices.x, maximumVoxelCoordinate(vertices.y, vertices.z));
  if (compareVoxelCoordinates(maximum, origin) < 0) { return vec2i(0, -1); }
  if (size == 1.0 && compareVoxelCoordinates(origin, 0.0) == 0) {
    let first = max(i32(ceil(minimum)) - 1, 0);
    let last = min(i32(floor(maximum)), i32(dimension) - 1);
    return vec2i(first, last);
  }
  if (compareVoxelPlane(minimum, origin, size, f32(dimension)) > 0) {
    return vec2i(0, -1);
  }
  let first = getVoxelThreshold(minimum, origin, size, dimension, 0.0, false);
  let end = getVoxelThreshold(maximum, origin, size, dimension, 0.0, true);
  return vec2i(max(i32(first) - 1, 0), i32(end) - 1);
}
`,ye=`
fn orientSurfacePlane(triangle: Triangle, origin: vec3f, size: f32, offset: vec3f, unitGrid: bool) -> i32 {
  if (unitGrid) { return orientVoxelPlane(triangle, offset); }
  // Bound the error from rounding the scene-space query by its displacement times the normal.
  if (all(abs(triangle.first) < vec3f(1.0e10)) && all(abs(triangle.second) < vec3f(1.0e10)) &&
      all(abs(triangle.third) < vec3f(1.0e10)) && all(abs(origin) < vec3f(1.0e10)) && size < 1.0e10) {
    let displacement = size * offset;
    let point = origin + displacement;
    let first = triangle.first - point;
    let second = triangle.second - point;
    let third = triangle.third - point;
    let positive = second.yzx * third.zxy;
    let negative = second.zxy * third.yzx;
    let determinant = dot(first, positive - negative);
    let permanent = dot(abs(first), abs(positive) + abs(negative));
    let pointError = 0.000001 * (abs(origin) + abs(displacement));
    let firstEdge = abs(triangle.second - triangle.first);
    let secondEdge = abs(triangle.third - triangle.first);
    let normalBound = firstEdge.yzx * secondEdge.zxy + firstEdge.zxy * secondEdge.yzx;
    if (abs(determinant) > max(1.0e-8, 0.000002 * permanent + dot(pointError, normalBound))) {
      return select(-1, 1, determinant > 0.0);
    }
  }

  // Subtract the three determinants with one row replaced by the query from det(a,b,c).
  // Rotate the rows cyclically and split the query coordinate into origin and size * integer offset.
  var sum: VoxelSum;
  let first = triangle.first;
  let second = triangle.second;
  let third = triangle.third;
  for (var axis = 0u; axis < 3u; axis++) {
    let next = (axis + 1u) % 3u;
    let last = (axis + 2u) % 3u;
    addVoxelProduct(&sum, vec3f(first[axis], second[next], third[last]), false);
    addVoxelProduct(&sum, vec3f(first[axis], second[last], third[next]), true);
    for (var row = 0u; row < 3u; row++) {
      let left = select(select(second, third, row == 1u), first, row == 2u);
      let right = select(select(third, first, row == 1u), second, row == 2u);
      addVoxelProduct(&sum, vec3f(origin[axis], left[next], right[last]), true);
      addVoxelProduct(&sum, vec3f(origin[axis], left[last], right[next]), false);
      addScaledVoxelProduct(&sum, vec3f(size, left[next], right[last]), u32(offset[axis]), true);
      addScaledVoxelProduct(&sum, vec3f(size, left[last], right[next]), u32(offset[axis]), false);
    }
  }
  return voxelSumSign(&sum);
}

fn orientSurfaceProjection(first: vec2f, second: vec2f, origin: vec2f, size: f32,
    offset: vec2f, unitGrid: bool) -> i32 {
  if (unitGrid) { return orientVoxelProjection(first, second, offset); }
  return orientVoxelGridProjection(first, second, origin, size, offset);
}

// The coordinate axes were checked by the closed AABB candidate range. Test the face normal
// and the triangle edge normals in each coordinate projection, the remaining SAT axes.
fn triangleOverlapsVoxel(triangle: Triangle, normalSigns: vec3i, cell: vec3u, origin: vec3f, size: f32) -> bool {
  let unitGrid = isUnitGrid(origin, size);
  let low = vec3f(cell);
  let high = low + vec3f(1.0);
  let nearCorner = select(high, low, normalSigns >= vec3i(0));
  let farCorner = select(low, high, normalSigns >= vec3i(0));
  if (orientSurfacePlane(triangle, origin, size, nearCorner, unitGrid) < 0 ||
      orientSurfacePlane(triangle, origin, size, farCorner, unitGrid) > 0) {
    return false;
  }

  var vertices = array<vec3f, 3>(triangle.first, triangle.second, triangle.third);
  for (var axis = 0u; axis < 3u; axis++) {
    let faceSign = normalSigns[axis];
    let projectedOrigin = getVoxelProjection(origin, axis);
    let lower = getVoxelProjection(low, axis);
    let upper = getVoxelProjection(high, axis);
    for (var edge = 0u; edge < 3u; edge++) {
      let first = getVoxelProjection(vertices[edge], axis);
      let second = getVoxelProjection(vertices[(edge + 1u) % 3u], axis);
      let falls = compareVoxelCoordinates(second.y, first.y) < 0;
      let risesRight = compareVoxelCoordinates(second.x, first.x) > 0;
      let positiveCorner = vec2f(
        select(lower.x, upper.x, falls),
        select(lower.y, upper.y, risesRight)
      );
      let negativeCorner = vec2f(
        select(upper.x, lower.x, falls),
        select(upper.y, lower.y, risesRight)
      );
      // Only the outward half-space can separate a projected triangle and rectangle.
      // A projection with zero signed area is a segment, so test both sides of its line.
      if (faceSign >= 0 &&
          orientSurfaceProjection(first, second, projectedOrigin, size, positiveCorner, unitGrid) < 0) {
        return false;
      }
      if (faceSign <= 0 &&
          orientSurfaceProjection(first, second, projectedOrigin, size, negativeCorner, unitGrid) > 0) {
        return false;
      }
    }
  }
  return true;
}
`,be=`
fn acceptsProjectedEdge(side: i32, first: vec2f, second: vec2f) -> bool {
  return side > 0 || (side == 0 &&
    (second.y > first.y || (second.y == first.y && second.x < first.x)));
}

// Number of voxel centers in this column strictly below the triangle, or zero on a miss.
fn getCrossedLayerCount(triangle: Triangle, projectedSign: i32, point: vec2f) -> u32 {
  if (projectedSign == 0) { return 0u; }
  let reversed = projectedSign < 0;
  var corners = array<vec2f, 3>(triangle.first.xy,
    select(triangle.second.xy, triangle.third.xy, reversed),
    select(triangle.third.xy, triangle.second.xy, reversed));
  for (var edge = 0u; edge < 3u; edge++) {
    let first = corners[edge];
    let second = corners[(edge + 1u) % 3u];
    if (!acceptsProjectedEdge(orientVoxelProjection(first, second, point), first, second)) {
      return 0u;
    }
  }

  // Compare centers with the plane before an interpolated Z can round onto a center.
  var low = 0u;
  var high = DEPTH;
  for (var iteration = 0u; iteration < 14u; iteration++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let center = vec3f(point, f32(middle) + 0.5);
    if (orientVoxelPlane(triangle, center) * projectedSign > 0) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}
`;function U(e){return e.indices?.length??e.positions.length/3}function xe(e,t,a,s,c,l){let u=c.density.length,d=U(s);if(d===0||s.mode===`surface`){let n=i(e,{id:`${t}-clear-occupancy`,operation:o,view:c.occupancy,type:`u32`,value:`0u`}),r=g(e,t,l,u,c);return d===0?[n,r]:[n,...W(e,t,a,s,l,c.occupancy),r]}let f=w(e,`${t}-parity-events`,`uint32`,u),p=w(e,`${t}-parity-prefix`,`uint32`,u);return[i(e,{id:`${t}-clear-parity-events`,operation:o,view:f,type:`u32`,value:`0u`}),...W(e,t,a,s,l,f),...new de({id:`${t}-scan-parity`,input:f,output:p,mode:`inclusive`}).getCommandNodes(e),r(e,{id:`${t}-publish-solid`,operation:o,variant:`publish-solid`,bindings:[n(`prefix`,p),n(`occupancy`,c.occupancy,`read_write`),n(`density`,c.density,`read_write`)],invocationCount:c.occupancy.length,declarations:b,constants:x(a),body:`let columns = WIDTH * HEIGHT;
  let cellCount = columns * DEPTH;
  var bits = 0u;
  for (var bit = 0u; bit < 32u; bit++) {
    let voxel = index * 32u + bit;
    if (voxel < cellCount) {
      let columnBase = (voxel % columns) * DEPTH;
      let reverseLayer = DEPTH - 1u - voxel / columns;
      let columnParity = prefix[prefixOffset + columnBase + reverseLayer];
      var earlierColumns = 0u;
      if (columnBase != 0u) { earlierColumns = prefix[prefixOffset + columnBase - 1u]; }
      let filled = (columnParity ^ earlierColumns) & 1u;
      density[densityOffset + voxel] = filled;
      bits |= filled << bit;
    }
  }
  occupancy[occupancyOffset + index] = bits;`})]}function W(e,t,i,s,c,l){let u=U(s),d=s.mode===`solid`,p=w(e,`${t}-triangle-boxes`,`uint32x3`,u*2),m=w(e,`${t}-triangles`,`float32x3`,u*3),g=w(e,`${t}-triangle-counts`,`uint32`,u),_=w(e,`${t}-triangle-offsets`,`uint32`,u+1),v=w(e,`${t}-candidate-total`,`uint32`,1),y=[n(`positions`,s.positions),...s.indices?[n(`indices`,s.indices)]:[],n(`parameters`,i.parameters)],C=x(i),T=_e(s.indices!==void 0,d),E=b.replace(/override (WIDTH|HEIGHT|DEPTH): u32;/g,(e,t)=>`const ${t}: u32 = ${C[t]}u;`);return[r(e,{id:`${t}-triangle-boxes`,operation:o,variant:d?`triangle-column-bounds`:`triangle-voxel-bounds`,bindings:[...y,n(`diagnostics`,c,`atomic`),n(`boxes`,p,`read_write`),n(`counts`,g,`read_write`),n(`triangles`,m,`read_write`)],invocationCount:u,declarations:`${b}
${T}
${V}
${d?``:H}`,constants:{...C,POSITION_COUNT:s.positions.length},body:`counts[countsOffset + index] = 0u;
  if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) != 0u) { return; }
  let rows = getTriangleRows(index);
  if (any(rows >= vec3u(POSITION_COUNT))) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  let firstVertex = loadMeshVertex(rows.x);
  let secondVertex = loadMeshVertex(rows.y);
  let thirdVertex = loadMeshVertex(rows.z);
  if (!firstVertex.valid || !secondVertex.valid || !thirdVertex.valid) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  let triangle = Triangle(firstVertex.coordinates, secondVertex.coordinates, thirdVertex.coordinates);
  let normalSigns = ${d?`getTriangleNormalSigns(triangle)`:`getSurfaceNormalSigns(triangle, isUnitGrid(getOrigin(), getVoxelSize()))`};
  if (all(normalSigns == vec3i(0))) {
    atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    return;
  }
  ${d?`if (normalSigns.z == 0) { return; }
  // Include the XY centers on the bounding box. Keep crossings at any Z.
  let minimum = min(triangle.first.xy, min(triangle.second.xy, triangle.third.xy));
  let maximum = max(triangle.first.xy, max(triangle.second.xy, triangle.third.xy));
  let first = vec2i(ceil(minimum - vec2f(0.5)));
  let last = vec2i(floor(maximum - vec2f(0.5)));
  let begin = vec3i(max(first, vec2i(0)), 0);
  let end = vec3i(min(last, vec2i(i32(WIDTH), i32(HEIGHT)) - vec2i(1)), 0);`:`let origin = getOrigin();
  let size = getVoxelSize();
  let x = getSurfaceAxisBounds(vec3f(triangle.first.x, triangle.second.x, triangle.third.x), origin.x, size, WIDTH);
  let y = getSurfaceAxisBounds(vec3f(triangle.first.y, triangle.second.y, triangle.third.y), origin.y, size, HEIGHT);
  let z = getSurfaceAxisBounds(vec3f(triangle.first.z, triangle.second.z, triangle.third.z), origin.z, size, DEPTH);
  let begin = vec3i(x.x, y.x, z.x);
  let end = vec3i(x.y, y.y, z.y);`}
  if (any(begin > end)) { return; }
  let span = vec3u(end - begin + vec3i(1));
  let firstWord = boxesOffset + index * 6u;
  boxes[firstWord] = u32(begin.x);
  boxes[firstWord + 1u] = u32(begin.y);
  boxes[firstWord + 2u] = u32(begin.z);
  boxes[firstWord + 3u] = span.x;
  boxes[firstWord + 4u] = span.y;
  let normalCodes = vec3u(normalSigns + vec3i(1));
  boxes[firstWord + 5u] = normalCodes.x | (normalCodes.y << 2u) | (normalCodes.z << 4u);
  storeMeshVertex(index * 3u, triangle.first);
  storeMeshVertex(index * 3u + 1u, triangle.second);
  storeMeshVertex(index * 3u + 2u, triangle.third);
  counts[countsOffset + index] = span.x * span.y * span.z;`}),...pe(e,{id:`${t}-candidate-scan`,operation:o,counts:g,offsets:_,total:v,rowCount:u}),r(e,{id:`${t}-close-offsets`,operation:o,variant:`close-candidate-offsets`,bindings:[n(`offsets`,_,`read_write`),n(`total`,v),n(`diagnostics`,c,`read_write`)],invocationCount:1,declarations:`override TRIANGLE_COUNT: u32;
override CANDIDATE_CAPACITY: u32;`,constants:{TRIANGLE_COUNT:u,CANDIDATE_CAPACITY:s.candidateCapacity},body:`let count = total[totalOffset];
  let overflow = count > CANDIDATE_CAPACITY;
  diagnostics[diagnosticsOffset + 1u] = select(0u, 1u, overflow);
  // The CSR visitor clamps every row end to this terminal word, so overflow visits no items.
  offsets[offsetsOffset + TRIANGLE_COUNT] = select(count, 0u, overflow);`}),fe(e,{id:`${t}-visit-candidates`,operation:o,variant:d?`triangle-ray-parity`:`triangle-box-sat`,offsets:_,itemCapacity:s.candidateCapacity,bindings:[n(`triangles`,m),n(`boxes`,p),...d?[]:[n(`parameters`,i.parameters)],n(d?`events`:`occupancy`,l,`atomic`)],declarations:`${E}
${d?S:`${h}\n${a}\n${H}`}
${V}
${ve}
${d?be:`${ye}\n${f}`}
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  let firstWord = boxesOffset + row * 6u;
  let begin = vec3u(boxes[firstWord], boxes[firstWord + 1u], boxes[firstWord + 2u]);
  let spanX = boxes[firstWord + 3u];
  let spanY = boxes[firstWord + 4u];
  let localItem = item - loadBalancedOffsets[loadBalancedOffsetsOffset + row];
  let localItemRow = localItem / spanX;
  let cell = begin + vec3u(localItem % spanX, localItemRow % spanY, localItemRow / spanY);
  let signsWord = boxes[firstWord + 5u];
  let normalSigns = vec3i(vec3u(signsWord, signsWord >> 2u, signsWord >> 4u) & vec3u(3u)) - vec3i(1);
  let triangle = loadMeshTriangle(row);
  ${d?`let crossedLayers = getCrossedLayerCount(triangle, normalSigns.z, vec2f(cell.xy) + vec2f(0.5));
  if (crossedLayers != 0u) {
    // Column-major, descending Z: toggle before the highest center strictly below the crossing.
    let eventIndex = (cell.x + WIDTH * cell.y) * DEPTH + DEPTH - crossedLayers;
    atomicXor(&events[eventsOffset + eventIndex], 1u);
  }`:`if (triangleOverlapsVoxel(triangle, normalSigns, cell, getOrigin(), getVoxelSize())) { markOccupied(getVolumeIndex(cell)); }`}
}`})]}function G(e,t,c,l,u,d){let f=u.density.length,p=s(e,t,f,u);if(l.positions.length===0)return[i(e,{id:`${t}-clear-density`,operation:o,view:u.density,type:`u32`,value:`0u`}),p];let m=w(e,`${t}-normalized`,`float32x3`,l.positions.length);return[r(e,{id:`${t}-normalize`,operation:o,variant:`normalize-points`,bindings:[n(`positions`,l.positions),n(`parameters`,c.parameters),n(`diagnostics`,d,`atomic`),n(`normalized`,m,`read_write`)],invocationCount:l.positions.length,declarations:`${h}
${b}
${a}`,constants:x(c),body:`var position = vec3f(-1.0);
  if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) == 0u) {
    let start = positionsOffset + index * 3u;
    let coordinate = vec3f(positions[start], positions[start + 1u], positions[start + 2u]);
    if (isFinitePosition(coordinate)) {
      let origin = getOrigin();
      let size = getVoxelSize();
      // Integer bin coordinates let the published point counter use its exact unit grid.
      position = vec3f(
        f32(getPointVoxelAxis(coordinate.x, origin.x, size, WIDTH)),
        f32(getPointVoxelAxis(coordinate.y, origin.y, size, HEIGHT)),
        f32(getPointVoxelAxis(coordinate.z, origin.z, size, DEPTH))
      );
    } else {
      atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    }
  }
  let destination = normalizedOffset + index * 3u;
  normalized[destination] = position.x;
  normalized[destination + 1u] = position.y;
  normalized[destination + 2u] = position.z;`}),...new j({id:`${t}-count-points`,positions:m,origin:[0,0,0],voxelSize:1,gridSize:c.dimensions,counts:u.density,representatives:w(e,`${t}-point-representatives`,`uint32`,f),output:w(e,`${t}-representative-positions`,`float32x3`,f)}).getCommandNodes(e),p]}var K=[`invalidCount`,`candidateOverflow`,`complete`],Se=class{id;spatialContext;cellCount;estimatedCommandNodeCount;grid;input;output;views;constructor(e){let n=T(e,[`id`,`spatialContext`,`grid`,`input`,`output`]),r=n.id??`volume-voxelization`;this.id=r,this.spatialContext=C(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`none`,`native`]}),t(r,n.grid!=null,`grid must be given`);let i=T(n.grid,[`dimensions`,`parameters`]),a=i.dimensions;t(r,a?.length===3,`grid.dimensions must have exactly 3 axes`);let o=Object.freeze([a[0],a[1],a[2]]);for(let[e,t]of o.entries())A(r,`grid.dimensions[${e}]`,t,1,c,`GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS`);this.cellCount=o[0]*o[1]*o[2];let s=Math.ceil(this.cellCount/32);O(r,`grid volume bytes (occupancy and density)`,4*(this.cellCount+s),d,`GPU_VOLUME_VOXELIZATION_MAXIMUM_VOLUME_BYTES`),q(r,`grid.parameters`,i.parameters,`float32`,4),this.grid=Object.freeze({dimensions:o,parameters:i.parameters}),t(r,n.output!=null,`output must be given`);let l=T(n.output,[`occupancy`,`density`,`status`]);t(r,l.status!=null,`output.status must be given`);let u=E(r,l.status,K);q(r,`output.occupancy`,l.occupancy,`uint32`,s),q(r,`output.density`,l.density,`uint32`,this.cellCount);for(let e of K)q(r,`output.status.${e}`,u[e],`uint32`,1);this.output=Object.freeze({...l,status:u}),this.input=Ce(r,n.input);let f=this.input,p={"grid.parameters":i.parameters,"input.positions":f.positions,...f.kind===`mesh`?{"input.indices":f.indices}:{},...f.kind===`extruded-polygons`?{"input.featureOffsets":f.featureOffsets,"input.polygonOffsets":f.polygonOffsets,"input.ringOffsets":f.ringOffsets,"input.heightRanges":f.heightRanges}:{}},m={"output.occupancy":l.occupancy,"output.density":l.density,"output.status.invalidCount":u.invalidCount,"output.status.candidateOverflow":u.candidateOverflow,"output.status.complete":u.complete};re(r,m,p),ie(r,m),f.kind===`points`&&k(r,{"output.occupancy":l.occupancy},{"output.density":l.density}),oe(r,[],Object.values(m),[{inputs:[],outputs:Object.values(u)},f.kind===`points`?{inputs:[l.density],outputs:[l.occupancy]}:{inputs:[],outputs:[l.occupancy,l.density]}]),this.views={...p,...m},this.estimatedCommandNodeCount=f.kind===`extruded-polygons`?10+f.heightRanges.length*525:f.kind===`mesh`?44:7,ne(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,grid:n,input:r,output:i,cellCount:a}=this,o=r.kind===`extruded-polygons`?{normalizedFootprints:r.positions.length*8,footprintOffsetPlanes:Math.max(r.featureOffsets.length,r.polygonOffsets.length,r.ringOffsets.length)*4,footprintZones:n.dimensions[0]*n.dimensions[1]*4,footprintBoundary:n.dimensions[0]*n.dimensions[1]*4,footprintCrossings:r.crossingCapacity*4}:r.kind===`mesh`?{triangleBoxes:U(r)*24,triangleVertices:U(r)*36,triangleOffsets:(U(r)+1)*4,parityPlane:r.mode===`solid`?a*4:0}:r.positions.length===0?{}:{normalizedPoints:r.positions.length*12,representativePositions:a*12};D(t,e,Object.values(this.views)),ae(e,t,Object.values(this.views).filter(e=>e&&e.length>0),{...o,diagnostics:16});let{diagnostics:s,reset:c}=y(e,t,n);return[c,...r.kind===`extruded-polygons`?R(e,t,n,r,i,s):r.kind===`mesh`?xe(e,t,n,r,i,s):G(e,t,n,r,i,s),p(e,t,s,i.status)]}};function q(e,t,n,r,i){te(n,[r],`${e} ${t}`,e),i!==void 0&&ee(e,t,n,i)}function Ce(n,r){t(n,r!=null,`input must be given`);let{kind:i}=T(r,[`kind`]);if(e(n,`input.kind`,i,[`extruded-polygons`,`mesh`,`points`]),i===`extruded-polygons`){let e=T(r,[`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`heightRanges`,`crossingCapacity`]);q(n,`input.positions`,e.positions,`float32x2`),q(n,`input.heightRanges`,e.heightRanges,`float32x2`),A(n,`input.positions.length`,e.positions.length,3,m,`GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS`),A(n,`input.heightRanges.length`,e.heightRanges.length,1,32,`GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES`),q(n,`input.featureOffsets`,e.featureOffsets,`uint32`,e.heightRanges.length+1);for(let t of[`polygonOffsets`,`ringOffsets`])q(n,`input.${t}`,e[t],`uint32`),A(n,`input.${t}.length`,e[t].length,2,m+1,`GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS + 1`);return A(n,`input.crossingCapacity`,e.crossingCapacity,2,_,`GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS`),Object.freeze({kind:i,...e})}let{positions:a}=T(r,[`positions`]);if(q(n,`input.positions`,a,`float32x3`),O(n,`input.positions.length`,a.length,m,`GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS`),i===`points`)return Object.freeze({kind:i,positions:a});let o=T(r,[`mode`,`indices`,`candidateCapacity`]);return e(n,`input.mode`,o.mode,[`surface`,`solid`]),o.indices===void 0?t(n,a.length%3==0,`input.positions must contain a multiple of 3 rows when input.indices is omitted`):(q(n,`input.indices`,o.indices,`uint32x3`),O(n,`input.indices.length`,o.indices.length,m,`GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS`),t(n,o.indices.length===0||a.length>0,`input.positions must contain at least 1 row when input.indices is nonempty`)),A(n,`input.candidateCapacity`,o.candidateCapacity,0,l,`GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES`),Object.freeze({kind:i,positions:a,...o})}var J=[20,20,16],[Y,X,Z]=J,Q=Y*X,$=Q*Z,we=M({parameters:P,caption:`Color shows occupied layer counts. Adjust voxel size and the second footprint’s top height.`,createInputs:()=>({positions:Float32Array.from([[1,1,5,1,5,5,1,5],[2,2,4,2,4,4,2,4],[.45,.55,2.8,.55,2.8,1.8,.45,1.8]].flat())}),build(e,{positions:t}){let n=e.allocate(`placement`,`float32`,4),i=e.allocate(`heights`,`float32x2`,2),a=e.allocate(`occupancy`,`uint32`,Math.ceil($/32));e.graph.add(new Se({grid:{dimensions:J,parameters:n.view},input:{kind:`extruded-polygons`,positions:e.upload(`positions`,`float32x2`,t).view,featureOffsets:e.upload(`features`,`uint32`,Uint32Array.of(0,1,2)).view,polygonOffsets:e.upload(`polygons`,`uint32`,Uint32Array.of(0,2,3)).view,ringOffsets:e.upload(`rings`,`uint32`,Uint32Array.of(0,4,8,12)).view,heightRanges:i.view,crossingCapacity:128},output:{occupancy:a.view,density:e.allocate(`density`,`uint32`,$).view,status:{invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,candidateOverflow:e.allocate(`candidate-overflow`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}}));let o=e.allocate(`occupied-layers`,`float32`,Q);return e.graph.add({getCommandNodes:e=>[r(e,{id:`display-occupied-layers`,operation:`VolumeVoxelizationDisplay`,invocationCount:Q,bindings:[{name:`occupancy`,view:a.view,type:`u32`,access:`read`},{name:`occupiedLayers`,view:o.view,type:`f32`,access:`read_write`}],body:`
// Display rows start at the top. The volume keeps its original Cartesian order.
let column = index % ${Y}u + ${Y}u * (${X-1}u - index / ${Y}u);
var layerCount = 0u;
for (var layer = 0u; layer < ${Z}u; layer++) {
  let voxel = column + ${Q}u * layer;
  layerCount += (occupancy[occupancyOffset + (voxel >> 5u)] >> (voxel & 31u)) & 1u;
}
occupiedLayers[occupiedLayersOffset + index] = f32(layerCount);`})]}),{outputs:{occupiedLayers:o},update(e){n.write(u({origin:[0,0,0],voxelSize:e.voxelSize})),i.write(Float32Array.of(.5,2.5,.75,e[`input.heightRanges`]))}}},interaction:N(P,{kind:`pad`,hint:`adjust voxel fill`,x:`voxelSize`,y:`input.heightRanges`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`voxelSize ${e.voxelSize.toFixed(2)} m · top ${e[`input.heightRanges`].toFixed(2)} m`})}),draw:({outputs:e})=>[{layer:`raster`,values:e.occupiedLayers,columns:Y,rows:X,range:[0,Z]}]});export{we as default};