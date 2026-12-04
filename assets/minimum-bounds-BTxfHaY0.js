import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./empty-geometry-nodes-CZ7VnqYu.js";import{t as n}from"./geometry-output-destinations-D4w2Li4k.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{n as o,t as s}from"./partition-provenance-DvIAbKph.js";import{b as c}from"./spatial-context-DmS4L1rK.js";import{s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as u,j as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as p,t as m}from"./philox-random-CF1QEW4n.js";import{n as h}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as g}from"./triangle-circumcircle-wgsl-D3_EHAxH.js";import{n as _,t as v}from"./gpu-group-convex-hull-DGK4IYs5.js";import{a as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as b}from"./gpu-group-geometry-BiitfQgz.js";import{j as x}from"./pointer-overlay-BrluZLp7.js";import{n as S}from"./define-run-CmSjKmXo.js";import{n as C,s as w,v as T,y as E}from"./polygon-set-DMrGwuDH.js";import{l as D,r as O,t as k}from"./pointer-support-0C5G28pV.js";import{d as A,r as j}from"./shape-segments-C12eHnty.js";import{Wd as M}from"./entry-preview-BpX85BBF.js";var N=`GPUMinimumBounds`,P=2**24-1,F=2048,I=[`id`,`spatialContext`,`positions`,`labels`,`labelsComplete`,`groupCount`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`maximumHullVertices`,`output`],L=[`rectangleCorners`,`rectangleSizes`,`circles`,`longestLines`,`diameters`,`sourceBounds`,`labelsComplete`,`precisionLimited`,`hullSizes`,`status`],R=[`overflow`,`groupOverflow`];function z(e){let t=a(e,I),n=a(t.output,L);return Object.freeze({...t,...t.spatialContext?{spatialContext:r(t.spatialContext)}:{},output:Object.freeze({...n,...n.status?{status:a(n.status,R)}:{}})})}function B(e){return!e.labels}var V=class{id;partitionProvenance;props;spatialContext;groupCount;maximumHullVertices;constructor(t){let r=z(t);this.id=r.id??`minimum-bounds`,this.props=r,this.partitionProvenance=s(this.id,r.labelsComplete,r.output.labelsComplete),this.spatialContext=c(this.id,r.spatialContext);let{id:i}=this,{output:a}=r;d(r.positions,[`float32x2`],`${i} positions`);let o=r.positions.length;if(o>P)throw Error(`${i} supports fewer than 2^24 rows`);if(B(r)){for(let e of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])if(d(r[e],[`uint32`],`${i} ${e}`),r[e].length<1)throw Error(`${i} ${e} must contain a terminal row`);this.groupCount=r.featureOffsets.length-1}else{if(d(r.labels,[`uint32`],`${i} labels`),r.labels.length!==o)throw Error(`${i} labels length must equal positions length`);u(i,`groupCount`,r.groupCount??0,0,P),this.groupCount=r.groupCount}this.maximumHullVertices=r.maximumHullVertices??F,u(i,`maximumHullVertices`,this.maximumHullVertices,3);let l=this.groupCount,p=[[`labelsComplete`,a.labelsComplete,[`uint32`],1],[`rectangleCorners`,a.rectangleCorners,[`float32x2`],l*4],[`rectangleSizes`,a.rectangleSizes,[`float32x4`],l],[`circles`,a.circles,[`float32x3`],l],[`longestLines`,a.longestLines,[`float32x4`],l],[`diameters`,a.diameters,[`float32`],l],[`precisionLimited`,a.precisionLimited,[`uint32`],l],[`sourceBounds`,a.sourceBounds,[`float32x4`],l],[`hullSizes`,a.hullSizes,[`uint32`],l],[`status.overflow`,a.status.overflow,[`uint32`],1],[`status.groupOverflow`,a.status.groupOverflow,[`uint32`],1]];for(let[t,n,r,a]of p)n&&(d(n,r,`${i} output.${t}`),e(i,n.length>=a,`output.${t} must hold at least ${a} rows`));if(!a.rectangleCorners&&!a.rectangleSizes&&!a.circles&&!a.longestLines&&!a.diameters&&!a.sourceBounds)throw Error(`${i} needs at least one shape output`);for(let e of[`labelsComplete`,`precisionLimited`])n(i,e,a[e],Object.fromEntries(p.filter(([t])=>t!==e).map(([e,t])=>[e,t])));for(let[t,n]of Object.entries(a.status))if(n)for(let[r,a]of p){if(!a||r===`status.${t}`)continue;let o=n.buffer===a.buffer&&n.byteOffset<a.byteOffset+a.length*a.rowByteLength&&a.byteOffset<n.byteOffset+n.length*n.rowByteLength;e(i,!o,`output.status.${t} must not overlap output.${r}`)}f(i,p.map(([,e])=>e),[r.positions,`ringOffsets`in r?r.ringOffsets:void 0,`polygonOffsets`in r?r.polygonOffsets:void 0,`featureOffsets`in r?r.featureOffsets:void 0,r.labels,r.labelsComplete])}getCommandNodes(e){let{props:n,id:r,groupCount:a}=this,{output:s,positions:c}=n,{status:u,...d}=s,f=`ringOffsets`in n?n:void 0;if(y(e,r,{positions:c,labels:n.labels,ringOffsets:n.labels?void 0:f?.ringOffsets,polygonOffsets:n.labels?void 0:f?.polygonOffsets,featureOffsets:n.labels?void 0:f?.featureOffsets,...d,...Object.fromEntries(Object.entries(u).map(([e,t])=>[`status.${e}`,t]))}),c.length===0)return[...o(e,r,n.labelsComplete,s.labelsComplete),...t(e,r,N,Object.fromEntries([...Object.entries(d).filter(([e])=>e!==`labelsComplete`).map(([e,t])=>[e,{view:t,value:[`hullSizes`,`precisionLimited`].includes(e)?0:NaN}]),...Object.entries(u).map(([e,t])=>[e,{view:t,value:0}])]))];_(e.device,r,c.length,a);let x=c.length,S=(t,n)=>i(e,`${r}-${t}`,`uint32`,n),C=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),w=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read_write`}),T=(t,n,i,a,o=``)=>l(e,{id:`${r}-${t}`,operation:N,variant:t,bindings:i,invocationCount:n,declarations:o,body:a}),E=o(e,r,n.labelsComplete,s.labelsComplete),D=n.labels;if(!D){let{ringOffsets:t,polygonOffsets:a,featureOffsets:o}=n;D=i(e,`${r}-labels`,`uint32`,x);let s=(e,t,n,r)=>`if (${n} >= ${e}[${e}Offset] && ${n} < ${e}[${e}Offset + ${t}u]) {
    var ${r}Low = 0u;
    var ${r}High = ${t-1}u;
    while (${r}Low < ${r}High) {
      let middle = (${r}Low + ${r}High + 1u) >> 1u;
      if (${e}[${e}Offset + middle] <= ${n}) {
        ${r}Low = middle;
      } else {
        ${r}High = middle - 1u;
      }
    }
    ${r} = ${r}Low;`;E.push(T(`labels`,x,[C(`ringOffsets`,t,`u32`),C(`polygonOffsets`,a,`u32`),C(`featureOffsets`,o,`u32`),w(`labels`,D,`u32`)],`var ring = 0xffffffffu;
  var polygon = 0xffffffffu;
  var feature = 0xffffffffu;
  ${s(`ringOffsets`,t.length-1,`index`,`ring`)}
    ${s(`polygonOffsets`,a.length-1,`ring`,`polygon`)}
      ${s(`featureOffsets`,o.length-1,`polygon`,`feature`)}
      }
    }
  }
  labels[labelsOffset + index] = feature;`))}let O=S(`hull-indices`,x),k=i(e,`${r}-hull-positions`,`float32x2`,x),A=S(`hull-offsets`,a+1),j=S(`hull-counts`,a);E.push(...new v({id:`${r}-hull`,positions:c,labels:D,groupCount:a,maximumVerticesPerGroup:this.maximumHullVertices,vertexCapacity:x,labelsComplete:n.labelsComplete,output:{vertexIndices:O,vertexPositions:k,offsets:A,counts:j,sizes:s.hullSizes,precisionLimited:s.precisionLimited,status:{overflow:s.status.overflow,groupOverflow:s.status.groupOverflow}}}).getCommandNodes(e));let M=()=>[C(`offsets`,A,`u32`),C(`counts`,j,`u32`),C(`hull`,k,`f32`)],P=`let count = counts[countsOffset + index];
  let begin = offsets[offsetsOffset + index];
  let nan = bitcast<f32>(0x7fc00000u | (index & 0u));
  var anchor = vec2<f32>(0.0, 0.0);
  if (count > 0u) {
    anchor = vec2<f32>(hull[hullOffset + begin * 2u], hull[hullOffset + begin * 2u + 1u]);
  }`,F=`const CALIPER_MINIMUM: u32 = 17u;
fn loadPoint(slot: u32, anchor: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(hull[hullOffset + slot * 2u], hull[hullOffset + slot * 2u + 1u]) - anchor;
}
// Rotating-caliper step: the hull is strictly convex, so a linear function along it rises to one
// maximum and falls again. Starting on the rising side, walk forward while one of the next two
// vertices is higher (two, to ride over float noise at the plateau of a perpendicular edge).
fn advanceMaximum(start: u32, begin: u32, count: u32, anchor: vec2<f32>, axis: vec2<f32>) -> u32 {
  var slot = start;
  var value = dot(loadPoint(begin + slot, anchor), axis);
  for (var step = 0u; step < count; step++) {
    var moved = false;
    for (var lookahead = 1u; lookahead <= 2u; lookahead++) {
      let candidate = (slot + lookahead) % count;
      let candidateValue = dot(loadPoint(begin + candidate, anchor), axis);
      if (candidateValue > value) {
        slot = candidate;
        value = candidateValue;
        moved = true;
        break;
      }
    }
    if (!moved) { break; }
  }
  return slot;
}
fn findMaximum(begin: u32, count: u32, anchor: vec2<f32>, axis: vec2<f32>) -> u32 {
  var best = 0u;
  var bestValue = dot(loadPoint(begin, anchor), axis);
  for (var slot = 1u; slot < count; slot++) {
    let value = dot(loadPoint(begin + slot, anchor), axis);
    if (value > bestValue) {
      best = slot;
      bestValue = value;
    }
  }
  return best;
}`;if(s.rectangleCorners||s.rectangleSizes){let e=M();s.rectangleCorners&&e.push(w(`corners`,s.rectangleCorners)),s.rectangleSizes&&e.push(w(`sizes`,s.rectangleSizes)),E.push(T(`rectangle`,a,e,`${P}
  var bestArea = 0.0;
  var bestEdge = 0xffffffffu;
  var bestDirection = vec2<f32>(1.0, 0.0);
  var bestRange = vec4<f32>(0.0);
  var rightSlot = 0u;
  var topSlot = 0u;
  var leftSlot = 0u;
  for (var edge = 0u; edge < count; edge++) {
    let from0 = loadPoint(begin + edge, anchor);
    let to0 = loadPoint(begin + (edge + 1u) % count, anchor);
    let delta = to0 - from0;
    let edgeLength = sqrt(dot(delta, delta));
    var direction = vec2<f32>(1.0, 0.0);
    if (edgeLength > 0.0) {
      direction = delta / edgeLength;
    }
    let normal = vec2<f32>(-direction.y, direction.x);
    var range = vec4<f32>(3.0e38, 3.0e38, -3.0e38, -3.0e38);
    if (count < CALIPER_MINIMUM) {
      for (var vertex = 0u; vertex < count; vertex++) {
        let point = loadPoint(begin + vertex, anchor);
        let along = dot(point, direction);
        let across = dot(point, normal);
        range = vec4<f32>(min(range.x, along), min(range.y, across), max(range.z, along), max(range.w, across));
      }
    } else {
      // Calipers: the edge's own side is the minimum across; the other three extremes turn
      // counter-clockwise with the edge, so each pointer only moves forward.
      if (edge == 0u) {
        rightSlot = findMaximum(begin, count, anchor, direction);
        topSlot = findMaximum(begin, count, anchor, normal);
        leftSlot = findMaximum(begin, count, anchor, -direction);
      } else {
        rightSlot = advanceMaximum(rightSlot, begin, count, anchor, direction);
        topSlot = advanceMaximum(topSlot, begin, count, anchor, normal);
        leftSlot = advanceMaximum(leftSlot, begin, count, anchor, -direction);
      }
      range = vec4<f32>(
        dot(loadPoint(begin + leftSlot, anchor), direction),
        min(dot(from0, normal), dot(to0, normal)),
        dot(loadPoint(begin + rightSlot, anchor), direction),
        dot(loadPoint(begin + topSlot, anchor), normal)
      );
    }
    let area = (range.z - range.x) * (range.w - range.y);
    if (bestEdge == 0xffffffffu || area < bestArea * (1.0 - 1.0e-6)) {
      bestArea = area;
      bestEdge = edge;
      bestDirection = direction;
      bestRange = range;
    }
  }
  let normal = vec2<f32>(-bestDirection.y, bestDirection.x);
  let width = bestRange.z - bestRange.x;
  let height = bestRange.w - bestRange.y;
  var angle = 0.0;
  if (bestDirection.x == 0.0) {
    angle = select(-1.5707964, 1.5707964, bestDirection.y > 0.0);
  } else {
    angle = atan2(bestDirection.y, bestDirection.x);
  }
  ${s.rectangleCorners?`for (var corner = 0u; corner < 4u; corner++) {
    let alongValue = select(bestRange.x, bestRange.z, corner == 1u || corner == 2u);
    let acrossValue = select(bestRange.y, bestRange.w, corner >= 2u);
    let point = anchor + bestDirection * alongValue + normal * acrossValue;
    corners[cornersOffset + (index * 4u + corner) * 2u] = select(nan, point.x, count > 0u);
    corners[cornersOffset + (index * 4u + corner) * 2u + 1u] = select(nan, point.y, count > 0u);
  }`:``}
  ${s.rectangleSizes?`let isValid = count > 0u;
  sizes[sizesOffset + index * 4u] = select(nan, width, isValid);
  sizes[sizesOffset + index * 4u + 1u] = select(nan, height, isValid);
  sizes[sizesOffset + index * 4u + 2u] = select(nan, angle, isValid);
  sizes[sizesOffset + index * 4u + 3u] = select(nan, width * height, isValid);`:``}`,F))}if(s.circles){let e=S(`circle-order`,x);E.push(T(`circle`,a,[...M(),w(`order`,e,`u32`),w(`circles`,s.circles)],`${P}
  if (count == 0u) {
    circles[circlesOffset + index * 3u] = nan;
    circles[circlesOffset + index * 3u + 1u] = nan;
    circles[circlesOffset + index * 3u + 2u] = nan;
    return;
  }
  // All containment, diameter and covering-radius squares use this shared group frame.
  // A representable source radius can have a square below f32's minimum or above its maximum.
  // Scaled edge descriptors also avoid overflowing source-minus-anchor for opposite extrema.
  var circleExponent = -1000i;
  for (var slot = 0u; slot < count; slot++) {
    let point = vec2f(hull[hullOffset + (begin + slot) * 2u], hull[hullOffset + (begin + slot) * 2u + 1u]);
    let edge = getScaledTriangleEdge(anchor, point);
    if (any(edge.direction != vec2f(0.0))) {
      circleExponent = max(circleExponent, edge.exponent);
    }
    order[orderOffset + begin + slot] = slot;
  }
  if (circleExponent == -1000i) { circleExponent = 0i; }
  // Deterministic Fisher-Yates shuffle: one Philox block per (group, slot). The circle does not
  // depend on the order in exact arithmetic; the shuffle only bounds the expected running time.
  for (var slot = count - 1u; slot > 0u; slot--) {
    let pick = philox4x32(vec4<u32>(index, slot, 0u, 0u), vec2<u32>(0u, CIRCLE_SHUFFLE_PURPOSE)).x % (slot + 1u);
    let held = order[orderOffset + begin + slot];
    order[orderOffset + begin + slot] = order[orderOffset + begin + pick];
    order[orderOffset + begin + pick] = held;
  }
  var center = loadCirclePoint(begin + order[orderOffset + begin], anchor, circleExponent);
  var radiusSquared = 0.0;
  for (var i = 1u; i < count; i++) {
    let pointI = loadCirclePoint(begin + order[orderOffset + begin + i], anchor, circleExponent);
    if (isOutside(pointI, center, radiusSquared)) {
      center = pointI;
      radiusSquared = 0.0;
      for (var j = 0u; j < i; j++) {
        let pointJ = loadCirclePoint(begin + order[orderOffset + begin + j], anchor, circleExponent);
        if (isOutside(pointJ, center, radiusSquared)) {
          center = 0.5 * (pointI + pointJ);
          radiusSquared = dot(pointI - center, pointI - center);
          for (var k = 0u; k < j; k++) {
            let pointK = loadCirclePoint(begin + order[orderOffset + begin + k], anchor, circleExponent);
            if (isOutside(pointK, center, radiusSquared)) {
              center = getCircumcenter(pointI, pointJ, pointK);
              radiusSquared = max(
                dot(pointI - center, pointI - center),
                max(dot(pointJ - center, pointJ - center), dot(pointK - center, pointK - center))
              );
            }
          }
        }
      }
    }
  }
  // Recompute the radius from the hull so the circle covers every vertex.
  var coverSquared = 0.0;
  for (var slot = 0u; slot < count; slot++) {
    let delta = loadCirclePoint(begin + slot, anchor, circleExponent) - center;
    coverSquared = max(coverSquared, dot(delta, delta));
  }
  circles[circlesOffset + index * 3u] = sumTriangleCoordinate(anchor.x, center.x, circleExponent, 0.0, 0i);
  circles[circlesOffset + index * 3u + 1u] = sumTriangleCoordinate(anchor.y, center.y, circleExponent, 0.0, 0i);
  circles[circlesOffset + index * 3u + 2u] = scaleTriangleComponent(sqrt(coverSquared), circleExponent);`,`${F}
${p}
${h}
${g}
const CIRCLE_SHUFFLE_PURPOSE: u32 = ${m.minimumBoundsCircleShuffle.id}u;
fn loadCirclePoint(slot: u32, anchor: vec2f, exponent: i32) -> vec2f {
  let point = vec2f(hull[hullOffset + slot * 2u], hull[hullOffset + slot * 2u + 1u]);
  let edge = getScaledTriangleEdge(anchor, point);
  let alignedExponent = edge.exponent - exponent;
  // Tiny aligned terms may round to zero in the shared frame; do not pass an invalid ldexp power.
  return vec2f(getTriangleAlignedTerm(edge.direction.x, alignedExponent), getTriangleAlignedTerm(edge.direction.y, alignedExponent));
}
fn isOutside(point: vec2<f32>, center: vec2<f32>, radiusSquared: f32) -> bool {
  let delta = point - center;
  return dot(delta, delta) > radiusSquared * (1.0 + 4.0e-6);
}
fn getDiametralCenter(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec2<f32> {
  let ab = dot(a - b, a - b);
  let ac = dot(a - c, a - c);
  let bc = dot(b - c, b - c);
  if (ab >= ac && ab >= bc) {
    return 0.5 * (a + b);
  }
  if (ac >= bc) {
    return 0.5 * (a + c);
  }
  return 0.5 * (b + c);
}
// The near-collinear test and the circumcentre use power-of-two scaled edges (the shared
// circumcircle of the hull and Voronoi kernels), so neither overflows above extent 2^32 nor
// underflows below 2^-42.
fn getCircumcenter(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec2<f32> {
  let ab = getScaledTriangleEdge(a, b).direction;
  let ac = getScaledTriangleEdge(a, c).direction;
  let determinant = 2.0 * (ab.x * ac.y - ab.y * ac.x);
  let lengths = sqrt(dot(ab, ab) * dot(ac, ac));
  if (abs(determinant) <= 2.0e-7 * lengths) {
    return getDiametralCenter(a, b, c);
  }
  let circle = getTriangleCircumcircle(a, b, c);
  if (circle.orientation == 0 || circle.orientation == 2) {
    return getDiametralCenter(a, b, c);
  }
  return circle.center;
}`))}if(s.longestLines||s.diameters){let e=M();s.longestLines&&e.push(w(`lines`,s.longestLines)),s.diameters&&e.push(w(`diameters`,s.diameters)),E.push(T(`longest-line`,a,e,`${P}
  bestSquared = -1.0;
  bestFrom = 0u;
  bestTo = 0u;
  if (count < CALIPER_MINIMUM) {
    for (var i = 0u; i < count; i++) {
      for (var j = i; j < count; j++) {
        considerPair(begin, anchor, i, j);
      }
    }
  } else {
    // Rotating calipers: a farthest pair has parallel supporting lines, so it is found among the
    // vertices opposite each edge. Pairs are compared exactly as the full scan does.
    var opposite = 0u;
    for (var edge = 0u; edge < count; edge++) {
      let next = (edge + 1u) % count;
      let edgeStart = loadPoint(begin + edge, anchor);
      let edgeVector = loadPoint(begin + next, anchor) - edgeStart;
      let normal = vec2<f32>(-edgeVector.y, edgeVector.x);
      if (edge == 0u) {
        opposite = findMaximum(begin, count, anchor, normal);
      } else {
        opposite = advanceMaximum(opposite, begin, count, anchor, normal);
      }
      for (var offset = count - 1u; offset <= count + 1u; offset++) {
        let candidate = (opposite + offset) % count;
        considerPair(begin, anchor, edge, candidate);
        considerPair(begin, anchor, next, candidate);
      }
    }
  }
  let isValid = count > 0u;
  ${s.longestLines?`let startPoint = loadPoint(begin + bestFrom, anchor) + anchor;
  let endPoint = loadPoint(begin + bestTo, anchor) + anchor;
  lines[linesOffset + index * 4u] = select(nan, startPoint.x, isValid);
  lines[linesOffset + index * 4u + 1u] = select(nan, startPoint.y, isValid);
  lines[linesOffset + index * 4u + 2u] = select(nan, endPoint.x, isValid);
  lines[linesOffset + index * 4u + 3u] = select(nan, endPoint.y, isValid);`:``}
  ${s.diameters?`diameters[diametersOffset + index] = select(nan, sqrt(max(bestSquared, 0.0)), isValid);`:``}`,`${F}
var<private> bestSquared: f32;
var<private> bestFrom: u32;
var<private> bestTo: u32;
// Keeps the farthest pair; equal distances go to the lowest (first, second) pair in hull order.
fn considerPair(begin: u32, anchor: vec2<f32>, one: u32, other: u32) {
  let first = min(one, other);
  let second = max(one, other);
  let delta = loadPoint(begin + second, anchor) - loadPoint(begin + first, anchor);
  let distanceSquared = dot(delta, delta);
  if (distanceSquared > bestSquared ||
      (distanceSquared == bestSquared && (first < bestFrom || (first == bestFrom && second < bestTo)))) {
    bestSquared = distanceSquared;
    bestFrom = first;
    bestTo = second;
  }
}`))}return s.sourceBounds&&E.push(...new b({id:`${r}-source-bounds`,positions:c,labels:D,groupCount:a,parameters:i(e,`${r}-unused-distribution-parameters`,`float32`,8),output:{bounds:s.sourceBounds}}).getCommandNodes(e)),E}},H={irregularity:.3,vertexCount:10,fill:.8,rows:2,columns:3},U=S({parameters:M,caption:`Rotated rectangle, bounding circle and longest line of each polygon.`,createInputs:({seed:e,world:t})=>{let n=w(x(e),t,{...H,stretch:.7});return{seed:e,world:t,set:n,...O(n,1)}},build(e,t,n){let r=T(e,t.set),i=t.set.count,a=e.allocate(`rectangle-corners`,`float32x2`,i*4),o=e.allocate(`circles`,`float32x3`,i),s=e.allocate(`longest-lines`,`float32x4`,i),c=e.allocate(`overflow`,`uint32`,1);return e.graph.add(new V({positions:r.positions.view,featureOffsets:r.featureOffsets.view,polygonOffsets:r.polygonOffsets.view,ringOffsets:r.ringOffsets.view,maximumHullVertices:n.maximumHullVertices,output:{rectangleCorners:a.view,circles:o.view,longestLines:s.view,status:{overflow:c.view}}})),{outputs:{...r,circles:o,longestLines:s,rectangleSegments:A(e,`rectangle`,a),circleSegments:j(e,`circle`,o)},update:e=>{let n=w(x(t.seed),t.world,{...H,stretch:e.stretch});C(n,t.drag),t.set=n,E(r,n)}}},interaction:{kind:`drag`,hint:`pull a vertex outward`,rest:({inputs:e,toUnit:t})=>t(D(e)),resolve(e,{inputs:t,outputs:n,peek:r}){let i=k(t,e,0,.35),a=t.drag?.feature??0,o=r(n.circles),s=r(n.longestLines),c=s?Math.hypot(s[a*4+2]-s[a*4],s[a*4+3]-s[a*4+1]):void 0;return{rerun:!0,glyphs:i.glyphs,readout:`circle r ${o?o[a*3+2].toFixed(3):`...`} · longest ${c===void 0?`...`:c.toFixed(3)}`}}},rebuildOn:[`maximumHullVertices`],draw:({inputs:e,outputs:t,theme:n})=>[{layer:`lines`,context:!0,segments:t.outline,count:e.set.outlineCount},{layer:`lines`,segments:t.rectangleSegments,color:[1,.6,.2,1]},{layer:`lines`,segments:t.circleSegments,color:[.4,.75,1,1]},{layer:`lines`,segments:t.longestLines,color:[...n.ink,1],radius:1.8}]});export{U as default};