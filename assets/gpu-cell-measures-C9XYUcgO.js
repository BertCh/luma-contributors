import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./gpu-point-to-cell-C0ltrvVT.js";import{t as r}from"./cell-construction-snapshot-BWI0c0_F.js";import{t as i}from"./dggs-DHUGOOTR.js";import{C as a,S as o,u as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as c,t as l}from"./cell-row-kernel-DUFYjd_n.js";import{O as u,_ as d,j as f,u as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as g,u as _}from"./spatial-context-DmS4L1rK.js";import{r as v}from"./s2-hilbert-tables-D0rMRerU.js";import{i as y,r as b}from"./gpu-cell-geometry-JGsTKtPP.js";import{t as x}from"./s2-cell-measures-wgsl-XtzhZtXJ.js";import{n as S,r as C,t as w}from"./s2-cell-measures-fp64-wgsl-Dbvvbsr-.js";import{a as T,i as E,n as D,o as O,r as k}from"./graph-chunk-dispatch-DLy3DHz3.js";var A=`

fn sphericalExcessTriangle(center: vec3f, first: vec3f, second: vec3f) -> f32 {
  let determinant = dot(center, cross(first, second));
  return 2.0 * atan2(determinant, 1.0 + dot(first, second) + dot(second, center) + dot(center, first));
}

const CELL_MEASURES_MAX_EDGES: u32 = 10u;

struct CellMeasures {
  count : u32,
  area : f32,
  perimeter : f32,
  edges : array<f32, 10>,
  isExact : u32,
};

// Hexagon center and per-vertex substrate offsets, or valid = 0 when the hexagon is not on one face.
struct CellMeasuresHexagon {
  valid : u32,
  scale : f32,
  center : vec2f,
  offsets : array<vec3i, 6>,
};

fn cellMeasuresGetHexagon(cell: vec2u, resolution: u32) -> CellMeasuresHexagon {
  var hexagon: CellMeasuresHexagon;
  hexagon.valid = 0u;
  let center = dggs_h3_get_center_face_ijk(cell);
  if (center.valid == 0u) {
    return hexagon;
  }
  var adjustedResolution = resolution;
  var centerCoord = dggs_h3_down_ap3r(dggs_h3_down_ap3(center.coord));
  if (dggs_h3_is_resolution_class_iii(resolution)) {
    centerCoord = dggs_h3_down_ap7r(centerCoord);
    adjustedResolution += 1u;
  }
  let maximumDimension = 3 * dggs_h3_get_max_dim_by_cii_resolution(adjustedResolution);
  for (var vertex = 0u; vertex < 6u; vertex++) {
    let offset = dggs_h3_get_vertex_offset(resolution, vertex);
    let coord = dggs_h3_ijk_normalize(centerCoord + offset);
    if (coord.x + coord.y + coord.z > maximumDimension) {
      return hexagon;
    }
    hexagon.offsets[vertex] = offset;
  }
  var scale = DGGS_H3_RES0_U_GNOMONIC * DGGS_H3_ONETHIRD;
  for (var level = 0u; level < adjustedResolution; level++) {
    scale *= DGGS_H3_RSQRT7;
  }
  hexagon.scale = scale;
  hexagon.center = scale * dggs_h3_ijk_to_hex2d(centerCoord);
  hexagon.valid = 1u;
  return hexagon;
}

// Length of the vector from the sphere center to a point of the gnomonic plane at distance 1.
fn cellMeasuresGetPlaneNorm(point: vec2f) -> f32 {
  return sqrt(1.0 + dot(point, point));
}

fn cellMeasuresGetExactHexagon(hexagon: CellMeasuresHexagon) -> CellMeasures {
  var measures: CellMeasures;
  measures.count = 6u;
  measures.isExact = 1u;
  let scale = hexagon.scale;
  let centerNorm = cellMeasuresGetPlaneNorm(hexagon.center);
  var points: array<vec2f, 6>;
  for (var vertex = 0u; vertex < 6u; vertex++) {
    points[vertex] = hexagon.center + scale * dggs_h3_ijk_to_hex2d(hexagon.offsets[vertex]);
  }
  var area = 0.0;
  var perimeter = 0.0;
  for (var vertex = 0u; vertex < 6u; vertex++) {
    let next = (vertex + 1u) % 6u;
    let offsetA = hexagon.offsets[vertex];
    let offsetB = hexagon.offsets[next];
    let pointA = points[vertex];
    let pointB = points[next];
    let latticeA = vec2f(f32(offsetA.x - offsetA.z), f32(offsetA.y - offsetA.z));
    let latticeB = vec2f(f32(offsetB.x - offsetB.z), f32(offsetB.y - offsetB.z));
    // Twice the planar area of the triangle (center, A, B): an exact lattice cross product.
    let determinant = abs(scale * scale * DGGS_H3_SQRT3_2 * (latticeA.x * latticeB.y - latticeA.y * latticeB.x));
    let normA = cellMeasuresGetPlaneNorm(pointA);
    let normB = cellMeasuresGetPlaneNorm(pointB);
    let dotAB = 1.0 + dot(pointA, pointB);
    let dotBC = 1.0 + dot(pointB, hexagon.center);
    let dotCA = 1.0 + dot(hexagon.center, pointA);
    let denominator = normA * normB * centerNorm + dotAB * centerNorm + dotBC * normA + dotCA * normB;
    area += 2.0 * atan2(determinant, denominator);

    // Great-circle arc A-B: |wA x wB| = sqrt(|d|^2 + (qA x d)^2) with d = qB - qA exact.
    let latticeDelta = latticeB - latticeA;
    let delta = scale * vec2f(latticeDelta.x - 0.5 * latticeDelta.y, latticeDelta.y * DGGS_H3_SQRT3_2);
    let crossProduct = pointA.x * delta.y - pointA.y * delta.x;
    let edge = atan2(sqrt(dot(delta, delta) + crossProduct * crossProduct), dotAB);
    measures.edges[vertex] = edge;
    perimeter += edge;
  }
  measures.area = area;
  measures.perimeter = perimeter;
  return measures;
}

// Unsigned spherical excess of the triangle (center, first, second) of unit vectors. The
// determinant dot(center, cross(first, second)) is taken as dot(center, cross(first - center,
// second - center)), which is the same number: the differences of nearby unit vectors are exact
// in f32, so the triple product no longer cancels three products of order 1 down to the triangle
// area. What remains is the rounding of the unit vectors themselves, about 6e-8 over the edge
// length in radians.
fn cellMeasuresGetTriangleExcess(center: vec3f, first: vec3f, second: vec3f) -> f32 {
  let determinant = abs(dot(center, cross(first - center, second - center)));
  return 2.0 * atan2(determinant, 1.0 + dot(first, second) + dot(second, center) + dot(center, first));
}

fn cellMeasuresGetBoundaryMeasures(cell: vec2u) -> CellMeasures {
  var measures: CellMeasures;
  measures.isExact = 0u;
  let boundary = cellIndexH3GetBoundary(cell);
  measures.count = boundary.count;
  if (boundary.count < 3u) {
    return measures;
  }
  let center = dggs_h3_get_center_unit_vector(cell);
  var area = 0.0;
  var perimeter = 0.0;
  for (var vertex = 0u; vertex < boundary.count; vertex++) {
    let a = boundary.units[vertex];
    let b = boundary.units[(vertex + 1u) % boundary.count];
    area += cellMeasuresGetTriangleExcess(center, a, b);
    let edge = atan2(length(cross(a, b)), dot(a, b));
    measures.edges[vertex] = edge;
    perimeter += edge;
  }
  measures.area = area;
  measures.perimeter = perimeter;
  return measures;
}

fn cellMeasuresIsPentagon(cell: vec2u) -> bool {
  return dggs_h3_is_valid_cell_id(cell) &&
    dggs_h3_is_base_cell_pentagon(dggs_h3_get_base_cell(cell)) &&
    dggs_h3_get_leading_non_zero_digit(cell) == 0u;
}

fn cellMeasuresGetH3(cell: vec2u) -> CellMeasures {
  var measures: CellMeasures;
  if (!dggs_h3_is_valid_cell_id(cell)) {
    return measures;
  }
  if (!cellMeasuresIsPentagon(cell)) {
    let hexagon = cellMeasuresGetHexagon(cell, dggs_h3_get_resolution(cell));
    if (hexagon.valid != 0u) {
      return cellMeasuresGetExactHexagon(hexagon);
    }
  }
  return cellMeasuresGetBoundaryMeasures(cell);
}
`,j=`
struct QuadbinCellMeasures {
  area: f32,
  perimeter: f32,
  edges: vec4f,
};

fn cellMeasuresGetQuadbin(cell: vec2u) -> QuadbinCellMeasures {
  let resolution = (cell.x >> 20u) & 31u;
  let morton = cellGetCompactKey(cell, 52u - 2u * resolution, 2u * resolution);
  var row = 0u;
  for (var bit = 0u; bit < resolution; bit++) {
    let digit = cellShiftRight(morton, 2u * bit + 1u).y & 1u;
    row = row | (digit << bit);
  }
  let step = 6.283185307179586 / f32(1u << resolution);
  let north = 3.141592653589793 - f32(row) * step;
  let south = north - step;
  let middle = north - 0.5 * step;
  // Half-angle and hyperbolic difference identities retain sub-ulp tile widths at zoom 26.
  // Builtin sinh loses its small argument to exp(x)-exp(-x) on some devices; use its series.
  var halfSine = 0.5 * step;
  var sine = step;
  if (step < 0.01) {
    halfSine *= 1.0 + step * step / 24.0;
    sine *= 1.0 + step * step / 6.0;
  } else {
    halfSine = sinh(0.5 * step);
    sine = sinh(step);
  }
  let northCosine = cosh(north);
  let southCosine = cosh(south);
  let meridian = 2.0 * atan2(halfSine, cosh(middle));
  let edges = vec4f(step / northCosine, meridian, step / southCosine, meridian);
  return QuadbinCellMeasures(step * sine / (northCosine * southCosine), edges.x + edges.y + edges.z + edges.w, edges);
}
`,M=`
const CELL_MEASURES_H3_FACE_BASES = array<vec2f, 180>(${t().flat().map(C).join(`,
`)});
const CELL_MEASURES_H3_SUBSTRATE_SCALES = array<vec2f, 9>(${Array.from({length:9},(e,t)=>C(.381966011250105/(3*7**t))).join(`,
`)});
const CELL_MEASURES_SQRT3_2 = ${C(Math.sqrt(3)/2)};

fn cellMeasuresH3CoordinateToPlane64(coordinates: vec3i) -> CellMeasuresPlane64 {
  let first = cellMeasuresInteger64(coordinates.x - coordinates.z);
  let second = cellMeasuresInteger64(coordinates.y - coordinates.z);
  return CellMeasuresPlane64(sub_fp64(first, mul_fp64(vec2f(0.5, 0.0), second)), mul_fp64(second, CELL_MEASURES_SQRT3_2));
}
fn cellIndexH3BoundaryIntersect(first: CellMeasuresPlane64, second: CellMeasuresPlane64, edgeFirst: CellMeasuresPlane64, edgeSecond: CellMeasuresPlane64) -> CellMeasuresPlane64 {
  let horizontal = sub_fp64(second.x, first.x);
  let vertical = sub_fp64(second.y, first.y);
  let edgeHorizontal = sub_fp64(edgeSecond.x, edgeFirst.x);
  let edgeVertical = sub_fp64(edgeSecond.y, edgeFirst.y);
  let numerator = sub_fp64(mul_fp64(edgeHorizontal, sub_fp64(first.y, edgeFirst.y)), mul_fp64(edgeVertical, sub_fp64(first.x, edgeFirst.x)));
  let denominator = sub_fp64(mul_fp64(horizontal, edgeVertical), mul_fp64(edgeHorizontal, vertical));
  let fraction = div_fp64(numerator, denominator);
  return CellMeasuresPlane64(sum_fp64(first.x, mul_fp64(fraction, horizontal)), sum_fp64(first.y, mul_fp64(fraction, vertical)));
}
fn cellIndexH3BoundaryIntersectFaceEdge(first: CellMeasuresPlane64, second: CellMeasuresPlane64, adjustedResolution: u32, quadrant: u32) -> CellMeasuresPlane64 {
  let dimension = cellMeasuresInteger64(dggs_h3_get_max_dim_by_cii_resolution(adjustedResolution));
  let horizontal = mul_fp64(vec2f(3.0, 0.0), dimension);
  let vertical = mul_fp64(horizontal, CELL_MEASURES_SQRT3_2);
  let firstCorner = CellMeasuresPlane64(horizontal, vec2f(0.0));
  let secondCorner = CellMeasuresPlane64(mul_fp64(vec2f(-0.5, 0.0), horizontal), vertical);
  let thirdCorner = CellMeasuresPlane64(secondCorner.x, -vertical);
  if (quadrant == 1u) { return cellIndexH3BoundaryIntersect(first, second, firstCorner, secondCorner); }
  if (quadrant == 3u) { return cellIndexH3BoundaryIntersect(first, second, secondCorner, thirdCorner); }
  return cellIndexH3BoundaryIntersect(first, second, thirdCorner, firstCorner);
}
fn cellMeasuresH3FaceBasis64(face: u32, basis: u32) -> CellMeasuresVector64 {
  let offset = face * 9u + basis * 3u;
  return CellMeasuresVector64(CELL_MEASURES_H3_FACE_BASES[offset], CELL_MEASURES_H3_FACE_BASES[offset + 1u], CELL_MEASURES_H3_FACE_BASES[offset + 2u]);
}
fn cellIndexH3BoundaryHex2dToUnitVector(point: CellMeasuresPlane64, face: u32, adjustedResolution: u32) -> CellMeasuresVector64 {
  let scale = CELL_MEASURES_H3_SUBSTRATE_SCALES[adjustedResolution / 2u];
  let horizontal = cellMeasuresVectorScale64(cellMeasuresH3FaceBasis64(face, 1u), mul_fp64(point.x, scale));
  let vertical = cellMeasuresVectorScale64(cellMeasuresH3FaceBasis64(face, 2u), mul_fp64(point.y, scale));
  return cellMeasuresVectorNormalize64(cellMeasuresVectorAdd64(cellMeasuresH3FaceBasis64(face, 0u), cellMeasuresVectorAdd64(horizontal, vertical)));
}
// Coordinates are optional products of the shared boundary walk; measures retain both words.
fn cellIndexH3BoundaryUnitVectorToLngLat(value: CellMeasuresVector64) -> vec2f {
  let unitVector = cellMeasuresVectorHigh64(value);
  return vec2f(guardedAtan2(unitVector.y, unitVector.x), atan2(unitVector.z, length(unitVector.xy))) * DGGS_RADIANS_TO_DEGREES;
}
`,N=`
${y({unitType:`CellMeasuresVector64`,coordinateToPlane:`cellMeasuresH3CoordinateToPlane64`,source:M})}

struct CellMeasures {
  count: u32,
  area: f32,
  perimeter: f32,
  edges: array<f32, 10>,
};
fn cellMeasuresIsPentagon(cell: vec2u) -> bool {
  return dggs_h3_is_valid_cell_id(cell) && dggs_h3_is_base_cell_pentagon(dggs_h3_get_base_cell(cell)) && dggs_h3_get_leading_non_zero_digit(cell) == 0u;
}
fn cellMeasuresGetH3(cell: vec2u) -> CellMeasures {
  var measures: CellMeasures;
  let boundary = cellIndexH3GetBoundary(cell);
  measures.count = boundary.count;
  if (boundary.count < 3u) { return measures; }
  let anchor = boundary.units[0];
  for (var vertex = 0u; vertex < boundary.count; vertex++) {
    let first = boundary.units[vertex];
    let second = boundary.units[(vertex + 1u) % boundary.count];
    let difference = cellMeasuresVectorSubtract64(second, first);
    let crossProduct = cellMeasuresVectorCross64(first, difference);
    let edge = atan2(cellMeasuresVectorLength64(crossProduct).x, cellMeasuresVectorDot64(first, second).x);
    measures.edges[vertex] = edge;
    measures.perimeter += edge;
    // A fan anchored on an actual boundary vertex needs no separately projected center.
    // Face-distortion vertices can make the boundary concave: retain signed triangles so
    // pieces outside the polygon cancel rather than adding their area twice.
    if (vertex > 0u && vertex + 1u < boundary.count) {
      let firstOffset = cellMeasuresVectorSubtract64(first, anchor);
      let secondOffset = cellMeasuresVectorSubtract64(second, anchor);
      let determinant = cellMeasuresVectorDot64(anchor, cellMeasuresVectorCross64(firstOffset, secondOffset));
      let denominator = sum_fp64(vec2f(1.0, 0.0), sum_fp64(cellMeasuresVectorDot64(anchor, first), sum_fp64(cellMeasuresVectorDot64(first, second), cellMeasuresVectorDot64(second, anchor))));
      measures.area += 2.0 * atan2(determinant.x, denominator.x);
    }
  }
  measures.area = abs(measures.area);
  return measures;
}
`,P=`
struct QuadbinCellMeasures { area: f32, perimeter: f32, edges: vec4f };
const CELL_MEASURES_PI = ${C(Math.PI)};
const CELL_MEASURES_TWO_PI = ${C(2*Math.PI)};

fn cellMeasuresCosh64(value: vec2f) -> vec2f {
  return mul_fp64(vec2f(0.5, 0.0), sum_fp64(exp_fp64(value), exp_fp64(-value)));
}
fn cellMeasuresSinh64(value: vec2f) -> vec2f {
  // Retain tiny zoom-26 widths without differencing exponentials close to one.
  if (value.x < 0.01) {
    let square = mul_fp64(value, value);
    let correction = sum_fp64(${C(1/6)}, mul_fp64(square, ${C(1/120)}));
    return mul_fp64(value, sum_fp64(vec2f(1.0, 0.0), mul_fp64(square, correction)));
  }
  return mul_fp64(vec2f(0.5, 0.0), sub_fp64(exp_fp64(value), exp_fp64(-value)));
}
fn cellMeasuresGetQuadbin(cell: vec2u) -> QuadbinCellMeasures {
  let resolution = (cell.x >> 20u) & 31u;
  let morton = cellGetCompactKey(cell, 52u - 2u * resolution, 2u * resolution);
  var row = 0u;
  for (var bit = 0u; bit < resolution; bit++) {
    row = row | ((cellShiftRight(morton, 2u * bit + 1u).y & 1u) << bit);
  }
  let step = mul_fp64(CELL_MEASURES_TWO_PI, vec2f(1.0 / f32(1u << resolution), 0.0));
  let north = sub_fp64(CELL_MEASURES_PI, mul_fp64(cellMeasuresInteger64(i32(row)), step));
  let south = sub_fp64(north, step);
  let halfStep = mul_fp64(vec2f(0.5, 0.0), step);
  let middle = sub_fp64(north, halfStep);
  let northCosine = cellMeasuresCosh64(north);
  let southCosine = cellMeasuresCosh64(south);
  let meridian = 2.0 * atan2(cellMeasuresSinh64(halfStep).x, cellMeasuresCosh64(middle).x);
  let edges = vec4f(div_fp64(step, northCosine).x, meridian, div_fp64(step, southCosine).x, meridian);
  let area = div_fp64(mul_fp64(step, cellMeasuresSinh64(step)), mul_fp64(northCosine, southCosine));
  return QuadbinCellMeasures(area.x, edges.x + edges.y + edges.z + edges.w, edges);
}
`,F=`GPUCellMeasures`,I=4294967295,L=class{id;props;maximumEdgeCount;units;measures;estimatedCommandNodeCount;chunkPlan;edgeLengthChunks;precision;constructor(t){let i=r(t,[`id`,`family`,`cells`,`wordOrder`,`maximumEdgeCount`,`units`,`precision`,[`output`,[`areas`,`perimeters`,`edgeLengths`,`edgeCounts`,`pentagons`]]]);this.id=i.id??`cell-measures`,this.props=i;let a=this.id;e(a,[`h3`,`s2`,`quadbin`].includes(i.family),`family must be 'h3', 's2' or 'quadbin'`),e(a,i.wordOrder===void 0||[`little-endian`,`high-low`].includes(i.wordOrder),`wordOrder must be 'little-endian' or 'high-low'`),this.precision=n(a,i.precision),this.units=i.units??`meters`,e(a,[`meters`,`kilometers`].includes(this.units),`units must be 'meters' or 'kilometers'`),this.measures={lengthModel:i.family===`quadbin`?`sphere-parallel-meridian`:`great-circle`,areaModel:i.family===`quadbin`?`sphere-rectangle`:`sphere-polygon`,lengthUnits:this.units,areaUnits:_(this.units)};let o=i.family===`h3`?6:4;this.maximumEdgeCount=i.maximumEdgeCount??o,d(a,`maximumEdgeCount`,this.maximumEdgeCount,o,10);let{output:s}=i,c=[[`output.areas`,s.areas],[`output.perimeters`,s.perimeters],[`output.edgeLengths`,s.edgeLengths],[`output.edgeCounts`,s.edgeCounts],[`output.pentagons`,s.pentagons]];e(a,c.some(([,e])=>e),`output needs at least one output`),this.chunkPlan=k(a,{cells:i.cells,areas:s.areas,perimeters:s.perimeters,edgeCounts:s.edgeCounts,pentagons:s.pentagons}),d(a,`cells row count`,this.chunkPlan.totalLength);for(let e of this.chunkPlan.chunks){f(e.views.cells,[`uint32x2`],`${a} cells chunk ${e.chunkIndex}`),u(a,`cells chunk ${e.chunkIndex} components`,e.length*2,I);for(let[t,n]of[[`areas`,`float32`],[`perimeters`,`float32`],[`edgeCounts`,`uint32`],[`pentagons`,`uint32`]]){let r=e.views[t];r&&f(r,[n],`${a} output.${t} chunk ${e.chunkIndex}`)}}if(this.edgeLengthChunks=s.edgeLengths?p(s.edgeLengths):[],s.edgeLengths){e(a,s.edgeLengths.length===this.chunkPlan.totalLength*this.maximumEdgeCount,`output.edgeLengths length must equal cells rows * maximumEdgeCount`),e(a,this.edgeLengthChunks.length===this.chunkPlan.chunks.length,`output.edgeLengths must match cells chunk topology`);for(let t of this.chunkPlan.chunks){let n=this.edgeLengthChunks[t.chunkIndex];f(n,[`float32`],`${a} output.edgeLengths chunk ${t.chunkIndex}`),e(a,n.length===t.length*this.maximumEdgeCount,`output.edgeLengths chunk ${t.chunkIndex} length must equal cells chunk rows * maximumEdgeCount (${t.length*this.maximumEdgeCount})`),u(a,`output.edgeLengths chunk ${t.chunkIndex} components`,n.length,I)}}E(a,s),this.estimatedCommandNodeCount=1+this.chunkPlan.nonemptyChunkCount,m(a,this.estimatedCommandNodeCount),h(a,c.map(([,e])=>e),[i.cells])}getCommandNodes(e){let{id:t,props:n,maximumEdgeCount:r}=this,{output:d}=n;u(t,`storage bindings`,2+Object.values(d).filter(Boolean).length,e.device.limits.maxStorageBuffersPerShaderStage),O(e,t,this.chunkPlan),T(e,t,{edgeLengths:d.edgeLengths});let f=c(e,t,this.chunkPlan.chunks),p=!!(d.areas||d.perimeters||d.edgeLengths),m=p||!!d.edgeCounts,h=n.family===`h3`||p,_=`let words = vec2u(cells[cellsOffset + 2u * index], cells[cellsOffset + 2u * index + 1u]);
  let key = ${n.wordOrder===`high-low`?`words`:`words.yx`};
  ${d.pentagons?`pentagonsOut[pentagonsOutOffset + index] = select(0u, 1u, cellMeasuresIsPentagon(key));`:``}
  ${m?`let measures = cellMeasuresGetH3(key);
  ${d.areas?`areasOut[areasOutOffset + index] = measures.area * EARTH_RADIUS * EARTH_RADIUS;`:``}
  ${d.perimeters?`perimetersOut[perimetersOutOffset + index] = measures.perimeter * EARTH_RADIUS;`:``}
  ${d.edgeCounts?`edgeCountsOut[edgeCountsOutOffset + index] = measures.count;`:``}
  ${d.edgeLengths?`for (var edge = 0u; edge < MAXIMUM_EDGE_COUNT; edge++) {
    edgeLengthsOut[edgeLengthsOutOffset + index * MAXIMUM_EDGE_COUNT + edge] =
      select(0.0, measures.edges[edge] * EARTH_RADIUS, edge < measures.count);
  }`:``}`:``}`,y=`let words = vec2u(cells[cellsOffset + 2u * index], cells[cellsOffset + 2u * index + 1u]);
  let key = ${n.wordOrder===`high-low`?`words`:`words.yx`};
  let valid = ${n.family===`s2`?`dggs_s2_is_valid_cell_id(key)`:`cellIsValidQuadbin(key)`};
  ${d.pentagons?`pentagonsOut[pentagonsOutOffset + index] = 0u;`:``}
  ${d.edgeCounts?`edgeCountsOut[edgeCountsOutOffset + index] = select(0u, 4u, valid);`:``}
  ${p?`var measures: ${n.family===`s2`?`S2CellMeasures`:`QuadbinCellMeasures`};
  if (valid) { measures = ${n.family===`s2`?`cellMeasuresGetS2`:`cellMeasuresGetQuadbin`}(key); }
  ${d.areas?`areasOut[areasOutOffset + index] = measures.area * EARTH_RADIUS * EARTH_RADIUS;`:``}
  ${d.perimeters?`perimetersOut[perimetersOutOffset + index] = measures.perimeter * EARTH_RADIUS;`:``}
  ${d.edgeLengths?`for (var edge = 0u; edge < MAXIMUM_EDGE_COUNT; edge++) {
    var edgeLength = 0.0;
    if (edge < 4u) { edgeLength = measures.edges[edge] * EARTH_RADIUS; }
    edgeLengthsOut[edgeLengthsOutOffset + index * MAXIMUM_EDGE_COUNT + edge] = edgeLength;
  }`:``}`:``}`,C=g({coordinateSpace:`longitude-latitude`,metric:`great-circle`,units:this.units}),E=this.precision===`double-single`,k=E?`${S}\n${n.family===`h3`?N:n.family===`s2`?w:P}`:n.family===`h3`?`${b}\n${A}`:n.family===`s2`?x:j,{slots:M,nodes:I}=D(e,{id:`${t}-chunks`,plan:this.chunkPlan}),L=`${n.family}${E?`-fp64`:``}`,R={fp64Module:E&&h?n.family===`quadbin`?o:a:void 0},z=`const MAXIMUM_EDGE_COUNT: u32 = ${r}u;
const EARTH_RADIUS: f32 = ${s(C)};
${n.family===`quadbin`?v:i.source}
${h?k:``}`,B=this.chunkPlan.chunks.filter(e=>e.length>0).map(i=>{let a=i.views,o=[{name:`cells`,view:a.cells,type:`u32`,access:`read`,components:2}],s=(e,t,n,r=1)=>{t&&o.push({name:e,view:t,type:n,access:`read_write`,components:r})};return s(`areasOut`,a.areas,`f32`),s(`perimetersOut`,a.perimeters,`f32`),s(`edgeLengthsOut`,this.edgeLengthChunks[i.chunkIndex],`f32`,r),s(`edgeCountsOut`,a.edgeCounts,`u32`),s(`pentagonsOut`,a.pentagons,`u32`),l(e,{id:`${t}-measures-${i.chunkIndex}`,kernelId:`${F}-${L}`,operation:F,variant:L,length:i.length,layout:f[i.chunkIndex],parameters:M[i.chunkIndex],bindings:o,preparedSource:R,declarations:z,body:n.family===`h3`?_:y})});return[...I,...B]}};export{L as t};