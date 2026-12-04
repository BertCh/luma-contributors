import{d as e,n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{t as i}from"./dggs-DHUGOOTR.js";import{S as a,s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as s,i as c,r as l}from"./cell-dispatch-validation--MeYF3T2.js";import{D as u,N as d,_ as f,j as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./a5-key-layout-DHCooQSf.js";import{b as v,f as y,i as b,r as x}from"./spatial-context-DmS4L1rK.js";import{r as S}from"./analysis-validation-error-CvcPbFHS.js";import{n as C}from"./define-run-CmSjKmXo.js";import{Qg as w}from"./entry-preview-BpX85BBF.js";import{o as T}from"./kernels-dkC2Ti97.js";var E=`
const A5_MISSING_KEY = vec2u(0xffffffffu);

fn a5HeaderKey(header: u32) -> vec2u {
  return vec2u(header << 26u, 0u) | dggs_u64_shift_left(vec2u(0u, 1u), A5_MARKER_BIT);
}

// The official A5 digit walk cuts each oriented parent triangle along the three lattice
// line families i, j and i+j. Four times a triangle's interior probe is always integral.
fn a5ProbeDigit(relative: vec2i, flips: vec2i, halfEdge: i32) -> u32 {
  let diagonal = (relative.x + relative.y) * flips.x;
  let first = relative.x * flips.y;
  let second = relative.y * flips.x;
  let leading = select(diagonal, second, flips.x != flips.y);
  let trailing = select(second, diagonal, flips.x != flips.y);
  if (leading < halfEdge) { return 0u; }
  if (first > halfEdge) { return 3u; }
  return select(1u, 2u, trailing > halfEdge);
}

fn a5ProbeKey(probe: vec2i, cellHeader: vec2u, orientation: u32) -> vec2u {
  let flipAxes = dggs_a5_is_flip_ij_orientation(orientation);
  let invertSecond = dggs_a5_is_invert_j_orientation(orientation);
  let reversed = dggs_a5_is_reverse_orientation(orientation);
  var point = select(probe, probe.yx, flipAxes);
  if (invertSecond) {
    point.y = i32(4u << A5_CURVE_LEVELS) - point.x - point.y;
  }
  var digits: array<u32, 28>;
  var pivot = vec2i(0);
  var flips = vec2i(1);
  for (var remaining = A5_CURVE_LEVELS; remaining > 0u; remaining -= 1u) {
    let digitIndex = remaining - 1u;
    let halfEdge = i32(4u << digitIndex);
    let digit = a5ProbeDigit(point - pivot, flips, halfEdge);
    digits[digitIndex] = digit;
    let latticeStep = dggs_a5_kj_to_ij(dggs_a5_quaternary_to_kj(digit, flips));
    pivot += latticeStep * halfEdge;
    flips *= dggs_a5_quaternary_to_flips(digit);
  }

  // Inverse permutations of the published dggs A5 decoder, applied from the leaf up.
  let inverse = array<u32, 8>(0u, 1u, 7u, 2u, 3u, 4u, 5u, 6u);
  let inverseSwapped = array<u32, 8>(0u, 1u, 2u, 4u, 5u, 6u, 7u, 3u);
  for (var digitIndex = 0u; digitIndex < A5_CURVE_LEVELS; digitIndex += 1u) {
    let parent = digits[digitIndex];
    flips *= dggs_a5_quaternary_to_flips(parent);
    if (digitIndex == 0u) { continue; }
    let useMiddlePair = invertSecond != (flips.x != flips.y);
    let firstParent = select(0u, 1u, useMiddlePair);
    if (parent < firstParent || parent > firstParent + 1u) { continue; }
    let source = 4u * (parent - firstParent) + digits[digitIndex - 1u];
    let destination = select(inverse[source], inverseSwapped[source], flipAxes);
    digits[digitIndex - 1u] = destination % 4u;
    digits[digitIndex] = firstParent + destination / 4u;
  }

  var key = cellHeader;
  for (var digitIndex = 0u; digitIndex < A5_CURVE_LEVELS; digitIndex += 1u) {
    let digit = select(digits[digitIndex], 3u - digits[digitIndex], reversed);
    key |= dggs_u64_shift_left(vec2u(0u, digit), A5_MARKER_BIT + 1u + 2u * digitIndex);
  }
  return key;
}

struct A5SplitLatticePoint {
  whole: vec2i,
  fraction: vec2f,
};

fn a5SplitLatticePoint(point: A5LatticePoint) -> A5SplitLatticePoint {
  // Subtract with integer-backed split arithmetic before collapsing to f32. Native
  // reassociation can otherwise round away several lattice units in the low words.
  let high = vec2f(point.first.x, point.second.x);
  let highWhole = floor(high);
  let firstResidual = sub_fp64(point.first, vec2f(highWhole.x, 0.0));
  let secondResidual = sub_fp64(point.second, vec2f(highWhole.y, 0.0));
  let residual = vec2f(firstResidual.x + firstResidual.y, secondResidual.x + secondResidual.y);
  let lowWhole = floor(residual);
  return A5SplitLatticePoint(vec2i(highWhole) + vec2i(lowWhole), residual - lowWhole);
}

fn a5InsidePentagon(key: vec2u, point: A5SplitLatticePoint) -> bool {
  let cell = dggs_a5_deserialize(key);
  let anchor = dggs_a5_make_anchor(key, cell, dggs_a5_segment_to_anchor_info(cell));
  let difference = point.whole - anchor.offset;
  if (any(abs(difference) > vec2i(3))) { return false; }
  let coordinates = vec2f(difference) + point.fraction;
  var planar = vec2f((coordinates.x + coordinates.y) * A5_EDGE.x,
    (coordinates.x - coordinates.y) * A5_CORNER_HEIGHT.x);
  // Invert the decoded anchor's rigid transform on the query, then use the
  // published canonical polygon. This avoids subtracting world-scale f32 vertices.
  let mixedFlips = anchor.flips.x != anchor.flips.y;
  if (mixedFlips) {
    planar += f32(anchor.flips.y) * vec2f(A5_EDGE.x, -A5_CORNER_HEIGHT.x);
  }
  if (anchor.flips.y == -1) { planar = -planar; }
  let reflected = select(anchor.q > 1u, anchor.q == 0u || anchor.q == 3u, mixedFlips);
  if (reflected) { planar.y = -planar.y; }
  let scale = f32(1u << A5_CURVE_LEVELS);
  let margin = A5_PROJECTION_MARGIN * scale + 0.00001;
  var first = dggs_a5_get_base_pentagon_vertex(4u);
  for (var vertex = 0u; vertex < 5u; vertex += 1u) {
    let second = dggs_a5_get_base_pentagon_vertex(vertex);
    let edge = second - first;
    let delta = planar - first;
    // The dggs boundary loop is clockwise in planar coordinates.
    let crossDistance = delta.x * edge.y - delta.y * edge.x;
    if (!(crossDistance > margin * length(edge))) { return false; }
    first = second;
  }
  return true;
}

fn a5ProbeTriangle(
  square: vec2i, upper: bool, point: A5SplitLatticePoint, header: vec2u, orientation: u32
) -> vec2u {
  let scale = i32(1u << A5_CURVE_LEVELS);
  if (any(square < vec2i(0)) || square.x + square.y + select(0, 1, upper) >= scale) {
    return A5_MISSING_KEY;
  }
  let probe = 4 * square + vec2i(select(1, 3, upper));
  let key = a5ProbeKey(probe, header, orientation);
  return select(A5_MISSING_KEY, key, a5InsidePentagon(key, point));
}

fn a5FindPentagon(lattice: A5LatticePoint, header: vec2u, orientation: u32) -> vec2u {
  let point = a5SplitLatticePoint(lattice);
  let upper = point.fraction.x + point.fraction.y >= 1.0;
  let first = a5ProbeTriangle(point.whole, upper, point, header, orientation);
  if (any(first != A5_MISSING_KEY)) { return first; }

  // The triangular estimate can miss a pentagon that protrudes beyond its triangle.
  // Try the two probe points of each surrounding lattice square, at most 49 more tests.
  // The unscaled pentagon spans less than two units on either lattice axis.
  for (var row = -2; row <= 2; row += 1) {
    for (var column = -2; column <= 2; column += 1) {
      for (var triangleIndex = 0u; triangleIndex < 2u; triangleIndex += 1u) {
        if (row == 0 && column == 0 && ((triangleIndex == 1u) == upper)) { continue; }
        let square = point.whole + vec2i(column, row);
        let key = a5ProbeTriangle(square, triangleIndex == 1u, point, header, orientation);
        if (any(key != A5_MISSING_KEY)) { return key; }
      }
    }
  }
  return A5_MISSING_KEY;
}

fn a5Lookup(coordinates: vec2f) -> vec2u {
  if (abs(coordinates.y) == 90.0) {
    if (A5_RESOLUTION != 0u) { return A5_MISSING_KEY; }
    return a5HeaderKey(select(0u, 9u, coordinates.y < 0.0));
  }
  let point = a5NearestFacePoint(a5UnitPoint(coordinates));
  if (!point.resolved) { return A5_MISSING_KEY; }
  if (A5_RESOLUTION == 0u) { return a5HeaderKey(point.face); }

  let first = dggs_a5_get_origin_first_quintant(point.face);
  let step = dggs_a5_get_origin_step(point.face);
  let relative = u32((step * (i32(point.quintant) - i32(first)) + 5) % 5);
  let header = a5HeaderKey(5u * point.face + relative);
  if (A5_RESOLUTION == 1u) { return header; }

  let orientation = dggs_a5_get_origin_orientation(point.face, relative);
  return a5FindPentagon(a5ProjectToLattice(point.tangent), header, orientation);
}
`,D=2*Math.PI/5,O=D/2,k=(Math.sqrt(5)-1)/2,A=k*Math.tan(O),j=Math.hypot(k,1),M=[-.0022392098386786394,21308606513250217e-22,-2.559257686421274e-9,33701965267802837e-28,-4667545312611249e-30,667492870384816e-32];function N(e){let t=Math.fround(e);return`vec2f(${t}, ${Math.fround(e-t)})`}function P(e,t){return`const ${e} = array<vec2f, ${t.length}>(${t.map(N).join(`, `)});`}function F(){let e=Math.sqrt(.2),t=[0,0,1,3,2,4,6,7,5,0,9,8];return[1,e,-e,-e,e,e,e,-e,-e,-1,-e,e].flatMap((e,n)=>{let r=t[n]*O,i=Math.cos(r),a=Math.sin(r),o=Math.sqrt(1-e*e),s=[1-(1-e)*i*i,-(1-e)*a*i,-o*i],c=[-(1-e)*a*i,1-(1-e)*a*a,-o*a],l=Math.abs(e)===1?0:O,u=Math.cos(l),d=Math.sin(l);return[o*i,o*a,e,...s.map((e,t)=>e*u+c[t]*d),...c.map((e,t)=>e*u-s[t]*d)]})}var I=[P(`A5_FACE_FRAMES`,F()),P(`A5_QUINTANT_COSINES`,Array.from({length:5},(e,t)=>Math.cos(t*D))),P(`A5_QUINTANT_SINES`,Array.from({length:5},(e,t)=>Math.sin(t*D))),P(`A5_AUTHALIC_COEFFICIENTS`,M),P(`A5_AREA_COEFFICIENTS`,[1,-1/3,1/5,-1/7,1/9,-1/11]),`const A5_EDGE = ${N(k)};`,`const A5_CORNER_HEIGHT = ${N(A)};`,`const A5_MIDPOINT_X = ${N(k/j)};`,`const A5_MIDPOINT_ONE_PLUS_Z = ${N(1+1/j)};`,`const A5_HALF_TRIANGLE_INV_HALF_AREA = ${N(60/Math.PI)};`].join(`
`);function L(e,t){let n=v(e,t??x,b),{datum:r}=n;return S(e,r===void 0||y(r)===`EPSG:4326`,`spatialContext.datum must identify WGS84 (EPSG:4326) when supplied`),n}function R(e){let{markerBit:t}=_(e);return`
const A5_RESOLUTION = ${e}u;
const A5_CURVE_LEVELS = ${Math.max(0,e-1)}u;
const A5_MARKER_BIT = ${t}u;
${I}`}var z=`
struct A5Cartesian {
  longitudeX: vec2f,
  longitudeY: vec2f,
  vertical: vec2f,
};

struct A5FacePoint {
  face: u32,
  quintant: u32,
  tangent: A5Cartesian,
  resolved: bool,
};

// Bound face selection using f32 normals and dot products. Their components are rounded
// from the same binary64 constants used by the split projection.
const A5_FACE_SCORE_MARGIN = 0.000002;
// Guard split-precision projection and spherical sector tests in unscaled coordinates.
// The projection uses well-conditioned square roots and a bounded small-angle area series.
const A5_PROJECTION_MARGIN = 0.00000000002;

fn a5UnitPoint(coordinates: vec2f) -> A5Cartesian {
  let geodetic = radians_fp64(vec2f(coordinates.y, 0.0));
  let latitudeSeries = fp64_sincos(mul_fp64(geodetic, vec2f(2.0, 0.0)));
  let twiceCosine = mul_fp64(latitudeSeries.cosine, vec2f(2.0, 0.0));
  var previous = vec2f(0.0);
  var current = vec2f(0.0);
  // Clenshaw's recurrence for the six sin(2n * latitude) terms.
  for (var coefficient = 5; coefficient >= 0; coefficient -= 1) {
    let next = sum_fp64(A5_AUTHALIC_COEFFICIENTS[coefficient],
      sub_fp64(mul_fp64(twiceCosine, current), previous));
    previous = current;
    current = next;
  }
  let latitude = fp64_sincos(sum_fp64(geodetic, mul_fp64(latitudeSeries.sine, current)));
  let shiftedLongitude = sum_fp64(vec2f(coordinates.x, 0.0), vec2f(93.0, 0.0));
  let longitude = fp64_sincos(radians_fp64(shiftedLongitude));
  return A5Cartesian(
    mul_fp64(latitude.cosine, longitude.cosine),
    mul_fp64(latitude.cosine, longitude.sine),
    latitude.sine
  );
}

fn a5FrameDot(sphere: A5Cartesian, offset: u32) -> vec2f {
  return sum_fp64(
    sum_fp64(mul_fp64(sphere.longitudeX, A5_FACE_FRAMES[offset]),
      mul_fp64(sphere.longitudeY, A5_FACE_FRAMES[offset + 1u])),
    mul_fp64(sphere.vertical, A5_FACE_FRAMES[offset + 2u]));
}

fn a5NearestFacePoint(sphere: A5Cartesian) -> A5FacePoint {
  let direction = vec3f(sphere.longitudeX.x, sphere.longitudeY.x, sphere.vertical.x);
  var face = 0u;
  var best = -2.0;
  var second = -2.0;
  for (var candidate = 0u; candidate < 12u; candidate += 1u) {
    let offset = 9u * candidate;
    let normal = vec3f(A5_FACE_FRAMES[offset].x, A5_FACE_FRAMES[offset + 1u].x,
      A5_FACE_FRAMES[offset + 2u].x);
    let score = dot(direction, normal);
    if (score > best) {
      second = best;
      best = score;
      face = candidate;
    } else {
      second = max(second, score);
    }
  }
  var result: A5FacePoint;
  result.face = face;
  result.resolved = best - second > A5_FACE_SCORE_MARGIN;
  if (!result.resolved || A5_RESOLUTION == 0u) { return result; }

  let longitudeX = a5FrameDot(sphere, 9u * face + 3u);
  let longitudeY = a5FrameDot(sphere, 9u * face + 6u);
  var quintantScore = -2.0;
  var secondQuintantScore = -2.0;
  for (var candidate = 0u; candidate < 5u; candidate += 1u) {
    let axis = vec2f(A5_QUINTANT_COSINES[candidate].x, A5_QUINTANT_SINES[candidate].x);
    let score = dot(vec2f(longitudeX.x, longitudeY.x), axis);
    if (score > quintantScore) {
      secondQuintantScore = quintantScore;
      quintantScore = score;
      result.quintant = candidate;
    } else {
      secondQuintantScore = max(secondQuintantScore, score);
    }
  }

  let cosine = A5_QUINTANT_COSINES[result.quintant];
  let sine = A5_QUINTANT_SINES[result.quintant];
  let rotatedX = sum_fp64(mul_fp64(longitudeX, cosine), mul_fp64(longitudeY, sine));
  let rotatedY = sub_fp64(mul_fp64(longitudeY, cosine), mul_fp64(longitudeX, sine));
  let vertical = a5FrameDot(sphere, 9u * face);
  // Candidate selection uses f32, then this narrower split-precision half-plane test
  // checks the actual chosen sector. The coarse gap rejects tied scores and the origin.
  let edge = sub_fp64(mul_fp64(rotatedX, A5_CORNER_HEIGHT),
    mul_fp64(select(rotatedY, -rotatedY, rotatedY.x < 0.0), A5_EDGE));
  result.resolved = quintantScore > A5_PROJECTION_MARGIN &&
    quintantScore > secondQuintantScore && edge.x > A5_PROJECTION_MARGIN;
  result.tangent = A5Cartesian(rotatedX, rotatedY, vertical);
  return result;
}

// A is the face normal and B is the edge midpoint, with B.y = 0. The
// half-solid-angle tangent for triangle ABQ is det(A,B,Q)/(1+A·B+B·Q+Q·A).
fn a5SignedAreaRatio(edgeY: vec2f, edgeLength: vec2f) -> vec2f {
  let numerator = mul_fp64(A5_MIDPOINT_X, edgeY);
  let denominator = sum_fp64(
    mul_fp64(A5_MIDPOINT_ONE_PLUS_Z, sum_fp64(edgeLength, vec2f(1.0, 0.0))),
    mul_fp64(A5_MIDPOINT_X, A5_EDGE));
  let areaTangent = div_fp64(numerator, denominator);
  let square = mul_fp64(areaTangent, areaTangent);
  var polynomial = A5_AREA_COEFFICIENTS[5];
  for (var coefficient = 4; coefficient >= 0; coefficient -= 1) {
    polynomial = sum_fp64(A5_AREA_COEFFICIENTS[coefficient], mul_fp64(square, polynomial));
  }
  return mul_fp64(mul_fp64(areaTangent, polynomial), A5_HALF_TRIANGLE_INV_HALF_AREA);
}

struct A5LatticePoint {
  first: vec2f,
  second: vec2f,
};

fn a5ProjectToLattice(tangent: A5Cartesian) -> A5LatticePoint {
  // The ray from the face center meets the face edge at gnomonic x = A5_EDGE.
  // Its y follows from the azimuth; the normalized spherical edge point is Q.
  let edgeY = mul_fp64(A5_EDGE, div_fp64(tangent.longitudeY, tangent.longitudeX));
  let edgeRadiusSquared = sum_fp64(mul_fp64(A5_EDGE, A5_EDGE), mul_fp64(edgeY, edgeY));
  let edgeLength = sqrt_fp64(sum_fp64(vec2f(1.0, 0.0), edgeRadiusSquared));
  let radialSquared = sum_fp64(mul_fp64(tangent.longitudeX, tangent.longitudeX),
    mul_fp64(tangent.longitudeY, tangent.longitudeY));
  // h = sin(colatitude(P)/2) / sin(colatitude(Q)/2). Compute with squared
  // transverse lengths to avoid 1 - cos(colatitude) cancellation near the center.
  let height = sqrt_fp64(div_fp64(
    mul_fp64(mul_fp64(radialSquared, edgeLength), sum_fp64(edgeLength, vec2f(1.0, 0.0))),
    mul_fp64(edgeRadiusSquared, sum_fp64(tangent.vertical, vec2f(1.0, 0.0)))));
  let transverse = mul_fp64(height, a5SignedAreaRatio(edgeY, edgeLength));
  // x / edge = h and y / cornerHeight = transverse. The inverse lattice basis
  // is their half-sum and half-difference, scaled by 2^curveLevels.
  let scale = vec2f(f32(1u << A5_CURVE_LEVELS) * 0.5, 0.0);
  return A5LatticePoint(
    mul_fp64(sum_fp64(height, transverse), scale),
    mul_fp64(sub_fp64(height, transverse), scale));
}
`,B=`a5-point-to-cell`,V=1048576,H=[`invalidCount`,`unresolvedCount`,`complete`],U=class{id;estimatedCommandNodeCount;props;constructor(e){let r=t(e,[`id`,`positions`,`mask`,`resolution`,`spatialContext`,`output`]),{id:i=B,positions:a,mask:o,resolution:l,spatialContext:u}=r;S(i,typeof r.output==`object`&&r.output!==null,`output must contain caller-owned views`);let g=t(r.output,[`cells`,`validity`,`flags`,`status`]);S(i,typeof g.status==`object`&&g.status!==null,`output.status must contain invalidCount, unresolvedCount and complete scalar views`);let _=n(i,g.status,H),v=Object.freeze({...g,status:_});L(i,u);let y={id:i,contributor:`GPUA5PointToCell`};f(i,`resolution`,l,0,29),p(a,[`float32x2`],y,`positions`),f(i,`positions.length`,a.length,0,V),o!==void 0&&(p(o,[`uint32`],y,`mask`),d(i,`mask`,o,a.length)),p(v.cells,[`uint32x2`],y,`output.cells`),d(i,`output.cells`,v.cells,a.length);let b={"output.cells":v.cells,"output.validity":v.validity,"output.flags":v.flags};for(let e of[`validity`,`flags`])p(v[e],[`uint32`],y,`output.${e}`),d(i,`output.${e}`,v[e],a.length);let x={"output.status.invalidCount":_.invalidCount,"output.status.unresolvedCount":_.unresolvedCount,"output.status.complete":_.complete};for(let e of H)p(_[e],[`uint32`],y,`output.status.${e}`),d(i,`output.status.${e}`,_[e],1);let C={...b,...x};c(i,C,[a.length===0?x:b]),h(i,C,{positions:a,mask:o}),a.length!==0&&s(i,{"output.status.unresolvedCount":_.unresolvedCount},{"output.status.complete":_.complete}),this.id=i,this.props=Object.freeze({positions:a,mask:o,resolution:l,output:v}),this.estimatedCommandNodeCount=a.length===0?1:10,m(i,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:s}=this,{positions:c,mask:d,resolution:p,output:m}=s,{cells:h,validity:_,flags:v,status:y}=m,b=c.length,x={"output.status.invalidCount":y.invalidCount,"output.status.unresolvedCount":y.unresolvedCount,"output.status.complete":y.complete},S={positions:c,mask:d,"output.cells":h,"output.validity":_,"output.flags":v,...x};u(n,t,Object.values(S)),f(n,`storage bindings`,b===0?3:6+Number(d!==void 0),0,t.device.limits.maxStorageBuffersPerShaderStage),l(t,n,b===0?x:S,b===0?[]:[[`row-count scratch planes`,4*b]]);let C={name:`complete`,view:y.complete,type:`u32`,access:`read_write`};if(b===0)return[o(t,{id:`${n}-empty`,operation:B,variant:`empty-status`,invocationCount:1,bindings:[{name:`invalidCount`,view:y.invalidCount,type:`u32`,access:`read_write`},{name:`unresolvedCount`,view:y.unresolvedCount,type:`u32`,access:`read_write`},C],body:`invalidCount[invalidCountOffset] = 0u;
  unresolvedCount[unresolvedCountOffset] = 0u;
  complete[completeOffset] = 1u;`})];let w=e(t,`${n}-invalid-rows`,`uint32`,b),T=e(t,`${n}-unresolved-rows`,`uint32`,b);return[o(t,{id:`${n}-lookup`,operation:B,variant:`a5-0.8`,invocationCount:b,workgroupSize:64,modules:[i,a],declarations:[R(p),g,z,E].join(`
`),bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},...d?[{name:`rowMask`,view:d,type:`u32`,access:`read`}]:[],{name:`cells`,view:h,type:`u32`,access:`read_write`},{name:`validity`,view:_,type:`u32`,access:`read_write`},{name:`flags`,view:v,type:`u32`,access:`read_write`},{name:`invalidRows`,view:w,type:`u32`,access:`read_write`},{name:`unresolvedRows`,view:T,type:`u32`,access:`read_write`}],body:`
  var key = A5_MISSING_KEY;
  var rowFlag = 0u;
  if (${d?`rowMask[rowMaskOffset + index] == 0u`:`false`}) {
    rowFlag = 1u;
  } else {
    let start = positionsOffset + index * 2u;
    let coordinates = vec2f(positions[start], positions[start + 1u]);
    if (!isFiniteBits(coordinates.x) || !isFiniteBits(coordinates.y) ||
        abs(coordinates.x) > 180.0 || abs(coordinates.y) > 90.0) {
      rowFlag = 2u;
    } else {
      key = a5Lookup(coordinates);
      rowFlag = select(0u, 4u, all(key == A5_MISSING_KEY));
    }
  }
  let destination = cellsOffset + index * 2u;
  cells[destination] = key.y;
  cells[destination + 1u] = key.x;
  validity[validityOffset + index] = select(0u, 1u, rowFlag == 0u);
  flags[flagsOffset + index] = rowFlag;
  invalidRows[invalidRowsOffset + index] = select(0u, 1u, rowFlag == 2u);
  unresolvedRows[unresolvedRowsOffset + index] = select(0u, 1u, rowFlag == 4u);`}),...new r({id:`${n}-invalid-count`,input:w,output:y.invalidCount,operation:`sum`}).getCommandNodes(t),...new r({id:`${n}-unresolved-count`,input:T,output:y.unresolvedCount,operation:`sum`}).getCommandNodes(t),o(t,{id:`${n}-complete`,operation:B,variant:`complete`,invocationCount:1,bindings:[{name:`unresolvedCount`,view:y.unresolvedCount,type:`u32`,access:`read`},C],body:`
  let allResolved = unresolvedCount[unresolvedCountOffset] == 0u;
  complete[completeOffset] = select(0u, 1u, allResolved);`})]}},W=[-127,48,-59,69],G=[-93,58.397146],K=8,q=Math.cos((W[1]+W[3])*Math.PI/360),J=C({parameters:w,geographicWindow:W,caption:`Synthetic samples across an A5 face seam. Orange marks unresolved rows.`,createInputs:({random:e})=>{let[t,n,r,i]=W,a=new Float32Array(1082);for(let o=0;o<18;o++)for(let s=0;s<30;s++){let c=2*(o*30+s);a[c]=t+(s+.25+.5*e())/30*(r-t),a[c+1]=n+(o+.25+.5*e())/18*(i-n)}return a.set(G,a.length-2),{positions:a,center:[...G]}},build(e,t,n){let r=t.positions.length/2,i=new Uint32Array(r),a=e.upload(`positions`,`float32x2`,t.positions),o=e.allocate(`mask`,`uint32`,r),s=e.allocate(`cells`,`uint32x2`,r),c=e.allocate(`validity`,`uint32`,r),l=e.allocate(`flags`,`uint32`,r),u=e.allocate(`invalid-count`,`uint32`,1),d=e.allocate(`unresolved-count`,`uint32`,1),f=e.allocate(`complete`,`uint32`,1);e.graph.add(new U({positions:a.view,mask:o.view,resolution:n.resolution,output:{cells:s.view,validity:c.view,flags:l.view,status:{invalidCount:u.view,unresolvedCount:d.view,complete:f.view}}}));let p=e.allocate(`cell-colors`,`uint32`,r),m=e.allocate(`resolved-positions`,`float32x2`,r),h=e.allocate(`unresolved-positions`,`float32x2`,r);return T(e,{id:`draw-a5-lookup`,invocationCount:r,bindings:[{name:`positions`,buffer:a,access:`read`},{name:`cells`,buffer:s,access:`read`},{name:`flags`,buffer:l,access:`read`},{name:`colors`,buffer:p,access:`read_write`},{name:`resolved`,buffer:m,access:`read_write`},{name:`unresolved`,buffer:h,access:`read_write`}],body:`let packedOffset = index * 2u;
  let longitude = positions[positionsOffset + packedOffset];
  let latitude = positions[positionsOffset + packedOffset + 1u];
  let rowFlag = flags[flagsOffset + index];
  let highWord = cells[cellsOffset + packedOffset + 1u];
  let lowWord = cells[cellsOffset + packedOffset];
  // Mix the encoded digits into palette indices. The original key stays in cells.
  let mixedWord = (highWord ^ lowWord) * 0x9e3779b9u;
  colors[colorsOffset + index] = (mixedWord ^ (mixedWord >> 16u)) >> 28u;
  resolved[resolvedOffset + packedOffset] = select(1.0e6, longitude, rowFlag == 0u);
  resolved[resolvedOffset + packedOffset + 1u] = select(1.0e6, latitude, rowFlag == 0u);
  unresolved[unresolvedOffset + packedOffset] = select(1.0e6, longitude, rowFlag == 4u);
  unresolved[unresolvedOffset + packedOffset + 1u] = select(1.0e6, latitude, rowFlag == 4u);`}),{outputs:{positions:a,colors:p,resolved:m,unresolved:h,unresolvedCount:d},update(e){let[n,a]=t.center;for(let o=0;o<r;o++){let r=(t.positions[2*o]-n)*q,s=t.positions[2*o+1]-a;i[o]=Number(e.mask===0||r*r+s*s<=K**2)}o.write(i)}}},rebuildOn:[`resolution`],interaction:{kind:`window`,hint:`move selection`,rest:({toUnit:e})=>e(G),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=t.center[0]!==e.x||t.center[1]!==e.y;t.center=[e.x,e.y];let o=r.mask===1,s=i(n.unresolvedCount)?.[0];return{rerun:o&&a,glyphs:o?[{shape:`ring`,at:t.center,radius:K}]:[],readout:s===void 0?`Looking up cells…`:`${s} unresolved`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.positions,radius:1.25},{layer:`dots`,positions:e.resolved,values:e.colors,radius:2.75},{layer:`dots`,positions:e.unresolved,color:[1,.45,.13,1],radius:4}]});export{J as default};