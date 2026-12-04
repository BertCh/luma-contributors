import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./cell-construction-snapshot-BWI0c0_F.js";import{r as n}from"./spatial-context-DmS4L1rK.js";import{t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as i}from"./dggs-DHUGOOTR.js";import{t as a}from"./cell-row-kernel-DUFYjd_n.js";import{a as o,i as s,n as c,o as l,r as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{O as d,_ as f,j as p,u as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as _}from"./s2-hilbert-tables-D0rMRerU.js";import{l as v}from"./wgsl-common-BKrfDSni.js";var y=b();function b(e={unitType:`vec3f`,coordinateToPlane:`dggs_h3_ijk_to_hex2d`,source:x()}){return`
${v}
const CELL_INDEX_H3_BOUNDARY_MAX_VERTICES: u32 = 10u;
const CELL_INDEX_H3_BOUNDARY_FACE_EDGE: u32 = 1u;

struct CellIndexH3Boundary {
  count : u32,
  points : array<vec2f, 10>,
  units : array<${e.unitType}, 10>,
  // Offset of each original topological vertex, excluding inserted face-distortion vertices.
  vertexOffsets : array<u32, 6>,
};

// True when a substrate coordinate lies exactly on an icosahedron face edge.
fn cellIndexH3BoundaryIsOnFaceEdge(coord: vec3i, faceDimension: i32) -> bool {
  return coord.x + coord.y + coord.z == faceDimension;
}

${e.source}

fn cellIndexH3BoundaryPush(boundary: ptr<function, CellIndexH3Boundary>, unitVector: ${e.unitType}) {
  if ((*boundary).count < CELL_INDEX_H3_BOUNDARY_MAX_VERTICES) {
    (*boundary).points[(*boundary).count] = cellIndexH3BoundaryUnitVectorToLngLat(unitVector);
    (*boundary).units[(*boundary).count] = unitVector;
    (*boundary).count += 1u;
  }
}

// H3 _faceIjkToCellBoundary / _faceIjkPentToCellBoundary for the whole loop. \`center\` is the
// overage-adjusted face/IJK of the cell (dggs_h3_get_center_face_ijk).
fn cellIndexH3BoundaryFromFaceIJK(
  center: DggsH3FaceIJK,
  resolution: u32,
  isPentagon: bool
) -> CellIndexH3Boundary {
  var boundary: CellIndexH3Boundary;
  let isClassIII = dggs_h3_is_resolution_class_iii(resolution);
  let vertexTotal = select(6u, 5u, isPentagon);

  // _faceIjkToVerts: vertices on the aperture 33r (7r for Class III) substrate grid.
  var adjustedResolution = resolution;
  var centerCoord = dggs_h3_down_ap3r(dggs_h3_down_ap3(center.coord));
  if (isClassIII) {
    centerCoord = dggs_h3_down_ap7r(centerCoord);
    adjustedResolution += 1u;
  }
  var vertexCoords: array<vec3i, 6>;
  for (var vertex = 0u; vertex < vertexTotal; vertex++) {
    vertexCoords[vertex] = dggs_h3_ijk_normalize(
      centerCoord + dggs_h3_get_vertex_offset(resolution, vertex)
    );
  }

  var lastFace = 0xffffffffu;
  let faceDimension = 3 * dggs_h3_get_max_dim_by_cii_resolution(adjustedResolution);
  var lastOverage = 0u;
  var lastCoord = vec3i(0);
  // One extra iteration tests the last edge for a distortion vertex.
  for (var vert = 0u; vert <= vertexTotal; vert++) {
    let vertex = vert % vertexTotal;
    let adjusted = dggs_h3_adjust_substrate_vertex(
      DggsH3FaceIJK(center.face, vertexCoords[vertex], 1u), faceDimension, isPentagon
    );
    let current = adjusted.faceIJK;

    if (isClassIII && vert > 0u) {
      if (isPentagon) {
        // All Class III pentagon edges cross an icosahedron edge: re-express the current vertex on
        // the previous vertex's face and intersect with the edge between the two faces.
        let currentToLast = dggs_h3_get_shared_edge(current.face, lastFace);
        let lastToCurrent = dggs_h3_get_shared_edge(lastFace, current.face);
        if (currentToLast != 0u && lastToCurrent != 0u) {
          let transformed = dggs_h3_substrate_cross_face(current, currentToLast, faceDimension);
          let point = cellIndexH3BoundaryIntersectFaceEdge(
            ${e.coordinateToPlane}(lastCoord),
            ${e.coordinateToPlane}(transformed.coord),
            adjustedResolution,
            lastToCurrent
          );
          cellIndexH3BoundaryPush(
            &boundary,
            cellIndexH3BoundaryHex2dToUnitVector(point, lastFace, adjustedResolution)
          );
        }
      } else if (current.face != lastFace && lastOverage != CELL_INDEX_H3_BOUNDARY_FACE_EDGE) {
        // The crossed edge borders whichever of the two faces is not the center face.
        let neighborFace = select(lastFace, current.face, lastFace == center.face);
        let quadrant = dggs_h3_get_shared_edge(center.face, neighborFace);
        let lastVertex = (vertex + 5u) % 6u;
        // An intersection exactly at a hexagon vertex needs no extra vertex.
        let isAtVertex =
          cellIndexH3BoundaryIsOnFaceEdge(vertexCoords[vertex], faceDimension) ||
          cellIndexH3BoundaryIsOnFaceEdge(vertexCoords[lastVertex], faceDimension);
        if (quadrant != 0u && !isAtVertex) {
          let point = cellIndexH3BoundaryIntersectFaceEdge(
            ${e.coordinateToPlane}(vertexCoords[lastVertex]),
            ${e.coordinateToPlane}(vertexCoords[vertex]),
            adjustedResolution,
            quadrant
          );
          cellIndexH3BoundaryPush(
            &boundary,
            cellIndexH3BoundaryHex2dToUnitVector(point, center.face, adjustedResolution)
          );
        }
      }
    }

    if (vert < vertexTotal) {
      boundary.vertexOffsets[vertex] = boundary.count;
      cellIndexH3BoundaryPush(
        &boundary,
        cellIndexH3BoundaryHex2dToUnitVector(
          ${e.coordinateToPlane}(current.coord),
          current.face,
          adjustedResolution
        )
      );
    }
    lastFace = current.face;
    lastOverage = adjusted.overage;
    lastCoord = current.coord;
  }
  return boundary;
}

// All boundary vertices of an H3 cell; \`count\` is 0 for invalid cells.
fn cellIndexH3GetBoundary(cell: vec2u) -> CellIndexH3Boundary {
  var boundary: CellIndexH3Boundary;
  if (!dggs_h3_is_valid_cell_id(cell)) {
    return boundary;
  }
  let center = dggs_h3_get_center_face_ijk(cell);
  if (center.valid == 0u) {
    return boundary;
  }
  let isPentagon = dggs_h3_is_base_cell_pentagon(dggs_h3_get_base_cell(cell)) &&
    dggs_h3_get_leading_non_zero_digit(cell) == 0u;
  return cellIndexH3BoundaryFromFaceIJK(center, dggs_h3_get_resolution(cell), isPentagon);
}

fn cellIndexH3GetBoundaryVertexCount(cell: vec2u) -> u32 {
  return cellIndexH3GetBoundary(cell).count;
}

fn cellIndexH3GetBoundaryVertex(cell: vec2u, vertexIndex: u32) -> vec2f {
  let boundary = cellIndexH3GetBoundary(cell);
  if (vertexIndex >= boundary.count) {
    return vec2f(0.0);
  }
  return boundary.points[vertexIndex];
}
`}function x(){return`
// Intersection of the segment p0-p1 with the line through edge0-edge1 (H3 _v2dIntersect).
fn cellIndexH3BoundaryIntersect(p0: vec2f, p1: vec2f, edge0: vec2f, edge1: vec2f) -> vec2f {
  let s1 = p1 - p0;
  let s2 = edge1 - edge0;
  let t = (s2.x * (p0.y - edge0.y) - s2.y * (p0.x - edge0.x)) / (-s2.x * s1.y + s1.x * s2.y);
  return p0 + t * s1;
}

// Intersection of the hex2d segment p0-p1 with the face edge in \`quadrant\` of an icosahedron face
// at the given adjusted (Class II) resolution.
fn cellIndexH3BoundaryIntersectFaceEdge(
  p0: vec2f,
  p1: vec2f,
  adjustedResolution: u32,
  quadrant: u32
) -> vec2f {
  let maximumDimension = f32(dggs_h3_get_max_dim_by_cii_resolution(adjustedResolution));
  let v0 = vec2f(3.0 * maximumDimension, 0.0);
  let v1 = vec2f(-1.5 * maximumDimension, 3.0 * DGGS_H3_SQRT3_2 * maximumDimension);
  let v2 = vec2f(-1.5 * maximumDimension, -3.0 * DGGS_H3_SQRT3_2 * maximumDimension);
  if (quadrant == 1u) {
    return cellIndexH3BoundaryIntersect(p0, p1, v0, v1);
  }
  if (quadrant == 3u) {
    return cellIndexH3BoundaryIntersect(p0, p1, v1, v2);
  }
  return cellIndexH3BoundaryIntersect(p0, p1, v2, v0);
}

// Substrate hex2d point on \`face\` to a unit vector (H3 _hex2dToGeo with substrate = 1). Projects
// through the face's unit-vector basis instead of dggs_h3_hex2d_to_lnglat, whose sin/cos/atan2
// azimuth-distance chain loses about 1e-4 degrees in f32.
fn cellIndexH3BoundaryHex2dToUnitVector(point: vec2f, face: u32, adjustedResolution: u32) -> vec3f {
  var scale = DGGS_H3_RES0_U_GNOMONIC * DGGS_H3_ONETHIRD;
  for (var level = 0u; level < adjustedResolution; level++) {
    scale *= DGGS_H3_RSQRT7;
  }
  // \`adjustedResolution\` is always Class II here, so no extra aperture-7 factor applies.
  return normalize(
    dggs_h3_get_face_unit_vector_basis(face, 0u) +
    scale * (
      point.x * dggs_h3_get_face_unit_vector_basis(face, 1u) +
      point.y * dggs_h3_get_face_unit_vector_basis(face, 2u)
    )
  );
}

// atan2(y, -0.0) returns -sign(y) * pi / 2 on the test GPU (FX-17), so the longitude uses
// guardedAtan2; the second atan2 below has a nonnegative length as its x.
fn cellIndexH3BoundaryUnitVectorToLngLat(unitVector: vec3f) -> vec2f {
  return vec2f(
    guardedAtan2(unitVector.y, unitVector.x) * DGGS_RADIANS_TO_DEGREES,
    atan2(unitVector.z, length(unitVector.xy)) * DGGS_RADIANS_TO_DEGREES
  );
}

`}var S=`GPUCellGeometry`,C={quadbin:4,h3:6,quadkey:4,geohash:4,s2:4,a5:5},w=16,T=4294967295,E=256,D=class{id;props;maximumVertexCount;edgeModel;outputSpatialContext;estimatedCommandNodeCount;chunkPlan;boundaryChunks;constructor(r){let i=t(r,[`id`,`family`,`cells`,`wordOrder`,`maximumVertexCount`,[`output`,[`centers`,`boundaries`,`vertexCounts`,`validity`]]]);this.id=i.id??`cell-geometry`,this.props=i;let a=this.id;e(a,Object.prototype.hasOwnProperty.call(C,i.family),`family must be one of ${Object.keys(C).join(`, `)}`),this.edgeModel=i.family===`h3`||i.family===`s2`||i.family===`a5`?`great-circle`:`linear`,this.outputSpatialContext={...n,edgeModel:this.edgeModel},e(a,i.wordOrder===void 0||[`little-endian`,`high-low`].includes(i.wordOrder),`wordOrder must be 'little-endian' or 'high-low'`);let o=C[i.family];this.maximumVertexCount=i.maximumVertexCount??(i.family===`h3`?10:o),f(a,`maximumVertexCount`,this.maximumVertexCount,o,w);let{output:c}=i;e(a,!c.vertexCounts||!!c.boundaries,`output.vertexCounts needs output.boundaries`),e(a,!!(c.centers||c.boundaries),`output needs centers or boundaries`),this.chunkPlan=u(a,{cells:i.cells,centers:c.centers,vertexCounts:c.vertexCounts,validity:c.validity}),f(a,`cells row count`,this.chunkPlan.totalLength);for(let e of this.chunkPlan.chunks){p(e.views.cells,[`uint32x2`],`${a} cells chunk ${e.chunkIndex}`);for(let[t,n]of[[`centers`,`float32x2`],[`vertexCounts`,`uint32`],[`validity`,`uint32`]]){let r=e.views[t];r&&p(r,[n],`${a} output.${t} chunk ${e.chunkIndex}`)}d(a,`cells chunk ${e.chunkIndex} components`,e.length*2,T)}if(this.boundaryChunks=c.boundaries?m(c.boundaries):[],c.boundaries){e(a,c.boundaries.length===this.chunkPlan.totalLength*this.maximumVertexCount,`output.boundaries length must equal cells rows * maximumVertexCount`),e(a,this.boundaryChunks.length===this.chunkPlan.chunks.length,`output.boundaries must match cells chunk topology`);for(let t of this.chunkPlan.chunks){let n=this.boundaryChunks[t.chunkIndex];p(n,[`float32x2`],`${a} output.boundaries chunk ${t.chunkIndex}`),e(a,n.length===t.length*this.maximumVertexCount,`output.boundaries chunk ${t.chunkIndex} length must equal cells chunk rows * maximumVertexCount (${t.length*this.maximumVertexCount})`),d(a,`output.boundaries chunk ${t.chunkIndex} components`,n.length*2,T)}}s(a,c),this.estimatedCommandNodeCount=1+this.chunkPlan.nonemptyChunkCount,h(a,this.estimatedCommandNodeCount),g(a,[c.centers,c.boundaries,c.vertexCounts,c.validity],[i.cells])}getCommandNodes(e){let{id:t,props:n,maximumVertexCount:s}=this,{family:u,output:f}=n;d(t,`storage bindings`,2+Object.values(f).filter(Boolean).length,e.device.limits.maxStorageBuffersPerShaderStage),l(e,t,this.chunkPlan),o(e,t,{boundaries:f.boundaries});for(let n of this.chunkPlan.chunks)r(t,Math.max(n.length,1),E,e.device.limits.maxComputeWorkgroupsPerDimension);let{slots:p,nodes:m}=c(e,{id:`${t}-chunks`,plan:this.chunkPlan}),h=this.chunkPlan.chunks.filter(e=>e.length>0).map(r=>{let o=r.views,c=[{name:`chunkParameters`,view:p[r.chunkIndex],type:`u32`,access:`read`},{name:`cells`,view:o.cells,type:`u32`,access:`read`}];f.centers&&c.push({name:`centersOut`,view:o.centers,type:`f32`,access:`read_write`}),f.boundaries&&c.push({name:`boundariesOut`,view:this.boundaryChunks[r.chunkIndex],type:`f32`,access:`read_write`}),f.vertexCounts&&c.push({name:`vertexCountsOut`,view:o.vertexCounts,type:`u32`,access:`read_write`}),f.validity&&c.push({name:`validityOut`,view:o.validity,type:`u32`,access:`read_write`});let l=u===`a5`?`let cell = dggs_a5_deserialize(key);
  let isValid = !dggs_u64_is_zero(key) && cell.valid != 0u;`:`let isValid = geometryIsValid(key);${u===`geohash`&&(f.centers||f.boundaries)?`
  var bounds: vec4f; if (isValid) { bounds = dggs_geohash_get_bounds(key); }`:``}`,d=u===`geohash`?`bounds`:`key`,m=u===`a5`?`key, cell`:u===`geohash`?`bounds`:`key`,h=f.centers?`let center = select(vec2f(getNotANumber(index)), geometryGetCenter(${d}), isValid);
  centersOut[centersOutOffset + 2u * index] = center.x;
  centersOut[centersOutOffset + 2u * index + 1u] = center.y;`:``,g=f.boundaries?`var points: array<vec2f, 16>;
  var vertexCount = 0u;
  if (isValid) {
    vertexCount = geometryFillBoundary(${m}, &points);
  }
  vertexCount = min(vertexCount, MAXIMUM_VERTEX_COUNT);
  for (var vertex = 0u; vertex < MAXIMUM_VERTEX_COUNT; vertex++) {
    let point = points[vertex];
    let slot = (index * MAXIMUM_VERTEX_COUNT + vertex) * 2u;
    boundariesOut[boundariesOutOffset + slot] = point.x;
    boundariesOut[boundariesOutOffset + slot + 1u] = point.y;
  }
  ${f.vertexCounts?`vertexCountsOut[vertexCountsOutOffset + index] = vertexCount;`:``}`:``,v={cells:2,centersOut:2,boundariesOut:s*2,vertexCountsOut:1,validityOut:1};return a(e,{id:`${t}-geometry-${r.chunkIndex}`,kernelId:`${S}-${u}-geometry`,operation:S,variant:u,length:r.length,parameters:p[r.chunkIndex],bindings:c.filter(e=>e.name!==`chunkParameters`).map(e=>({...e,components:v[e.name]})),declarations:`const MAXIMUM_VERTEX_COUNT: u32 = ${s}u;
fn getNotANumber(runtimeZero: u32) -> f32 {
  return bitcast<f32>(0x7fc00000u | (runtimeZero & 0u));
}
${i.source}
${_}
${O}
${F[u]}
${u===`h3`||u===`geohash`||u===`a5`?``:P}
`,body:`  let words = vec2u(cells[cellsOffset + 2u * index], cells[cellsOffset + 2u * index + 1u]);
  let key = ${n.wordOrder===`high-low`?`words`:`words.yx`};
  ${l}
  ${f.validity?`validityOut[validityOutOffset + index] = select(0u, 1u, isValid);`:``}
  ${h}
  ${g}`})});return[...m,...h]}},O=`
fn geometryGetTileBounds(tile: vec3u) -> vec4f {
  let tileScale = f32(1u << tile.z);
  let west = f32(tile.x) / tileScale * 360.0 - 180.0;
  let east = f32(tile.x + 1u) / tileScale * 360.0 - 180.0;
  let north = dggs_web_mercator_tile_y_to_latitude(f32(tile.y), tileScale);
  let south = dggs_web_mercator_tile_y_to_latitude(f32(tile.y + 1u), tileScale);
  return vec4f(west, south, east, north);
}

fn geometryGetTileCenter(tile: vec3u) -> vec2f {
  let tileScale = f32(1u << tile.z);
  return vec2f(
    (f32(tile.x) + 0.5) / tileScale * 360.0 - 180.0,
    dggs_web_mercator_tile_y_to_latitude(f32(tile.y) + 0.5, tileScale)
  );
}

/** Even bits of a 32-bit value packed into 16 bits (inverse of the Morton spread). */
fn geometryCompactEvenBits(value: u32) -> u32 {
  var x = value & 0x55555555u;
  x = (x | (x >> 1u)) & 0x33333333u;
  x = (x | (x >> 2u)) & 0x0f0f0f0fu;
  x = (x | (x >> 4u)) & 0x00ff00ffu;
  x = (x | (x >> 8u)) & 0x0000ffffu;
  return x;
}
`,k=`
fn geometryGetQuadbinTile(key: vec2u) -> vec3u {
  let resolution = (key.x >> 20u) & 0x1fu;
  let morton = cellGetCompactKey(key, 52u - 2u * resolution, 2u * resolution);
  let x = geometryCompactEvenBits(morton.y) | (geometryCompactEvenBits(morton.x) << 16u);
  let y = geometryCompactEvenBits(morton.y >> 1u) | (geometryCompactEvenBits(morton.x >> 1u) << 16u);
  return vec3u(x, y, resolution);
}
fn geometryIsValid(key: vec2u) -> bool { return cellIsValidQuadbin(key); }
fn geometryGetCenter(key: vec2u) -> vec2f { return geometryGetTileCenter(geometryGetQuadbinTile(key)); }
fn geometryGetVertexCount(key: vec2u) -> u32 { return 4u; }
fn geometryGetVertex(key: vec2u, vertex: u32) -> vec2f {
  return dggs_bounds_get_boundary_point(geometryGetTileBounds(geometryGetQuadbinTile(key)), vertex);
}
`,A=`
fn geometryIsValid(key: vec2u) -> bool {
  let length = key.x >> 26u;
  // Digits fill the low 2 * length bits; every bit between them and the length field is zero.
  let unused = cellMaskLow(58u) & ~cellMaskLow(2u * length);
  return length >= 1u && length <= DGGS_QUADKEY_MAX_LENGTH && all((key & unused) == vec2u(0u));
}
fn geometryGetCenter(key: vec2u) -> vec2f { return geometryGetTileCenter(dggs_quadkey_get_tile(key)); }
fn geometryGetVertexCount(key: vec2u) -> u32 { return 4u; }
fn geometryGetVertex(key: vec2u, vertex: u32) -> vec2f {
  return dggs_quadkey_get_boundary_point(key, vertex);
}
`,j=`
fn geometryIsValid(key: vec2u) -> bool {
  let length = key.x >> 28u;
  let unused = cellMaskLow(60u) & ~cellMaskLow(5u * length);
  return length >= 1u && length <= DGGS_GEOHASH_MAX_LENGTH && all((key & unused) == vec2u(0u));
}
fn geometryGetCenter(bounds: vec4f) -> vec2f {
  return vec2f(0.5 * (bounds.x + bounds.z), 0.5 * (bounds.y + bounds.w));
}
fn geometryFillBoundary(bounds: vec4f, points: ptr<function, array<vec2f, 16>>) -> u32 {
  for (var vertex = 0u; vertex < 4u; vertex++) {
    (*points)[vertex] = dggs_bounds_get_boundary_point(bounds, vertex);
  }
  return 4u;
}
`,M=`
// dggs_s2_xyz_to_lnglat calls atan2 with a zero argument at the S2 face centers: atan2(0, 0) at the
// poles (faces 2 and 5) is undefined in WGSL, and on Metal atan2(1, 0) returned -pi/2 for the face
// 1 center (x = -u = -0). Exact zeros are therefore handled without atan2. Upstream
// dggs_s2_xyz_to_lnglat (a plain atan2) is not used: it changes the values on the axes.
fn geometryS2XyzToLngLat(xyz: vec3f) -> vec2f {
  let horizontal = length(xyz.xy);
  var longitude = 0.0;
  if (xyz.x == 0.0) {
    longitude = select(0.0, select(-90.0, 90.0, xyz.y > 0.0), xyz.y != 0.0);
  } else if (xyz.y == 0.0) {
    longitude = select(0.0, 180.0, xyz.x < 0.0);
  } else {
    longitude = atan2(xyz.y, xyz.x) * DGGS_RADIANS_TO_DEGREES;
  }
  return vec2f(longitude, atan2(xyz.z, horizontal) * DGGS_RADIANS_TO_DEGREES);
}
fn geometryS2GetPoint(key: vec2u, offset: vec2f) -> vec2f {
  let st = dggs_s2_ij_to_st(dggs_s2_get_ij(key), dggs_s2_get_level(key), offset);
  return geometryS2XyzToLngLat(dggs_s2_face_uv_to_xyz(dggs_s2_get_face(key), dggs_s2_st_to_uv(st)));
}
fn geometryIsValid(key: vec2u) -> bool { return dggs_s2_is_valid_cell_id(key); }
fn geometryGetCenter(key: vec2u) -> vec2f { return geometryS2GetPoint(key, vec2f(0.5)); }
fn geometryGetVertexCount(key: vec2u) -> u32 { return 4u; }
fn geometryGetVertex(key: vec2u, vertex: u32) -> vec2f {
  return geometryS2GetPoint(key, dggs_s2_get_boundary_offset(vertex));
}
`,N=`
${y}
fn geometryIsValid(key: vec2u) -> bool { return dggs_h3_is_valid_cell_id(key); }
fn geometryGetCenter(key: vec2u) -> vec2f { return dggs_h3_get_center_lnglat(key); }
fn geometryFillBoundary(key: vec2u, points: ptr<function, array<vec2f, 16>>) -> u32 {
  let boundary = cellIndexH3GetBoundary(key);
  for (var vertex = 0u; vertex < boundary.count; vertex++) {
    (*points)[vertex] = boundary.points[vertex];
  }
  return boundary.count;
}
`,P=`
fn geometryFillBoundary(key: vec2u, points: ptr<function, array<vec2f, 16>>) -> u32 {
  let count = min(geometryGetVertexCount(key), 16u);
  for (var vertex = 0u; vertex < count; vertex++) {
    (*points)[vertex] = geometryGetVertex(key, vertex);
  }
  return count;
}
`,F={quadbin:k,quadkey:A,geohash:j,s2:M,h3:N,a5:`
fn geometryGetCenter(key: vec2u) -> vec2f { return dggs_a5_get_center_lnglat(key); }
fn geometryFillBoundary(key: vec2u, cell: DggsA5Cell, points: ptr<function, array<vec2f, 16>>) -> u32 {
  let count = min(dggs_a5_get_shape_vertex_count(cell), 16u);
  for (var vertex = 0u; vertex < count; vertex++) {
    (*points)[vertex] = dggs_a5_project_boundary_vertex(key, cell, vertex);
  }
  return count;
}
`};export{b as i,M as n,y as r,D as t};