import{a as e}from"./spatial-frame-DJCrTFVk.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./empty-geometry-nodes-CZ7VnqYu.js";import{b as r}from"./spatial-context-DmS4L1rK.js";import{d as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,F as o,_ as s,j as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./gpu-geometry-measures-G2U2kksa.js";import{s as f,t as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as m,m as h,p as g}from"./wgsl-common-BKrfDSni.js";import{n as _}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as v}from"./compensated-sum-wgsl-BN0GHFR_.js";import{t as y}from"./scaled-quotient-wgsl-UDyhQag6.js";import{n as b,t as x}from"./polygon-ring-ranges-wgsl-CHUTFPQq.js";import{n as S,t as ee}from"./gpu-group-convex-hull-DGK4IYs5.js";import{a as C,i as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as T}from"./gpu-scan-DYqXBYCv.js";import{n as E}from"./sorted-segment-sums-CXGMYNg_.js";import{d as te,j as D,o as ne,s as re}from"./pointer-overlay-BrluZLp7.js";import{n as ie}from"./define-run-CmSjKmXo.js";import{s as O,v as k,y as A}from"./polygon-set-DMrGwuDH.js";import{s as j}from"./shape-segments-C12eHnty.js";import{jd as M}from"./entry-preview-BpX85BBF.js";function ae(n,r,i){let a=!!(i.polsbyPopper||i.schwartzberg||i.sliver),o=a||!!i.convexity||!!i.areas,s=a||!!i.perimeters,c=r.frame,l=c?.crs?e(c.crs.trim().toUpperCase()):void 0,u=[c?.unit,l].find(e=>e?.degreesPerUnit!==void 0);t(n,!o&&!s||r.coordinateSpace!==`planar`||u===void 0,`frame units ${u?.name} are angular; project positions to a planar linear frame before measuring length or area`)}var N=`
// A normalized f32 fraction has magnitude below one; its largest finite exponent is 128.
const SHAPE_MOMENT_MAXIMUM_EXPONENT: i32 = 128;
fn restoreShapeMoment(value: f32, power: i32) -> f32 {
  if (value == 0.0) { return value; }
  let parts = frexp(value);
  let exponent = parts.exp + power;
  if (exponent > SHAPE_MOMENT_MAXIMUM_EXPONENT) {
    return bitcast<f32>(0x7f800000u | (bitcast<u32>(value) & 0x80000000u));
  }
  return ldexp(parts.fract, exponent);
}
fn getShapeMomentTerms(previous: vec2<f32>, current: vec2<f32>) -> vec3<f32> {
  let magnitude = max(max(abs(previous.x), abs(previous.y)), max(abs(current.x), abs(current.y)));
  if (magnitude == 0.0) { return vec3<f32>(0.0); }
  let exponent = frexp(magnitude).exp;
  let first = vec2<f32>(ldexp(previous.x, -exponent), ldexp(previous.y, -exponent));
  let second = vec2<f32>(ldexp(current.x, -exponent), ldexp(current.y, -exponent));
  let cross = first.x * second.y - second.x * first.y;
  let xx = (cross / 12.0) * (first.x * first.x + first.x * second.x + second.x * second.x);
  let yy = (cross / 12.0) * (first.y * first.y + first.y * second.y + second.y * second.y);
  let xy = (cross / 24.0) * (first.x * second.y + 2.0 * first.x * first.y + 2.0 * second.x * second.y + second.x * first.y);
  return vec3<f32>(restoreShapeMoment(xx, 4 * exponent),
    restoreShapeMoment(yy, 4 * exponent), restoreShapeMoment(xy, 4 * exponent));
}
`;function P(e){return[{name:`positions`,view:e.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:e.ringOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:e.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:e.polygonOffsets,type:`u32`,access:`read`}]}function F(e){return`
const ROW_COUNT: u32 = ${e}u;
fn getNan(seed: u32) -> f32 {
  // A runtime operand keeps the compiler from folding a constant NaN.
  return bitcast<f32>(0x7fc00000u | (seed & 0u));
}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}
`}function I(e){return`${F(e.positions.length)}${L(e)}`}function L(e){return`
const RING_COUNT: u32 = ${e.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${e.polygonOffsets.length-1}u;

// Feature -> polygons -> rings: a feature owns the rings of its polygons.
${x}

// Ring role by position: ring 'ring' is a shell when it starts a polygon (binary search of
// polygonOffsets). A ring outside the polygonOffsets range keeps the first-ring rule.
${b}

fn getRingRowStart(ring: u32) -> u32 {
  return min(ringOffsets[ringOffsetsOffset + ring], ROW_COUNT);
}

fn getRingRowEnd(ring: u32) -> u32 {
  return min(ringOffsets[ringOffsetsOffset + ring + 1u], ROW_COUNT);
}
`}function oe(e,t){return f(e,{id:t.id,operation:t.operation,variant:`moments`,bindings:[...P(t),{name:`centroids`,view:t.centroids,type:`f32`,access:`read`},{name:`moments`,view:t.moments,type:`f32`,access:`read_write`}],invocationCount:t.featureCount,declarations:`${I(t)}
${h}
${N}

${v}
// accumulator = (sum, compensation). The compensation is the rounding error of each addition,
// read off the integer significands: the float Neumaier term ((sum - total) + value) is
// algebraically zero and the test GPU's shader compiler folds it away.
fn addNeumaier(accumulator: ptr<function, vec2<f32>>, value: f32) {
  addCompensated(accumulator, value);
}`,body:`let ringStart = getRingStart(index);
  let ringEnd = max(getRingEnd(index), ringStart);
  let centroid = vec2<f32>(centroids[centroidsOffset + 2u * index], centroids[centroidsOffset + 2u * index + 1u]);
  var totalXX = vec2<f32>(0.0);
  var totalYY = vec2<f32>(0.0);
  var totalXY = vec2<f32>(0.0);
  var totalTwiceArea = 0.0;
  var firstArea = 0.0;
  if (!isNanBits(centroid.x) && !isNanBits(centroid.y)) {
    for (var ring = ringStart; ring < ringEnd; ring++) {
      let rowStart = getRingRowStart(ring);
      let rowEnd = getRingRowEnd(ring);
      var twiceArea = vec2<f32>(0.0);
      var ringXX = vec2<f32>(0.0);
      var ringYY = vec2<f32>(0.0);
      var ringXY = vec2<f32>(0.0);
      if (rowEnd > rowStart + 2u) {
        var previous = getPosition(rowEnd - 1u) - centroid;
        for (var row = rowStart; row < rowEnd; row++) {
          let current = getPosition(row) - centroid;
          let cross = previous.x * current.y - current.x * previous.y;
          let terms = getShapeMomentTerms(previous, current);
          addNeumaier(&twiceArea, cross);
          addNeumaier(&ringXX, terms.x);
          addNeumaier(&ringYY, terms.y);
          addNeumaier(&ringXY, terms.z);
          previous = current;
        }
      }
      let ringTwiceArea = twiceArea.x + twiceArea.y;
      if (ring == ringStart) {
        firstArea = 0.5 * ringTwiceArea;
      }
      let factor = select(-1.0, 1.0, isShellRing(ring, ring == ringStart)) * sign(ringTwiceArea);
      totalTwiceArea += factor * ringTwiceArea;
      addNeumaier(&totalXX, factor * (ringXX.x + ringXX.y));
      addNeumaier(&totalYY, factor * (ringYY.x + ringYY.y));
      addNeumaier(&totalXY, factor * (ringXY.x + ringXY.y));
    }
  }
  // Shell rings count positive and holes negative whatever their winding, so the total is
  // non-negative; the flip only guards a zero-area feature.
  let orientationSign = select(1.0, -1.0, totalTwiceArea < 0.0);
  moments[momentsOffset + 4u * index] = orientationSign * (totalXX.x + totalXX.y);
  moments[momentsOffset + 4u * index + 1u] = orientationSign * (totalYY.x + totalYY.y);
  moments[momentsOffset + 4u * index + 2u] = orientationSign * (totalXY.x + totalXY.y);
  moments[momentsOffset + 4u * index + 3u] = firstArea;`})}function R(e,t){return f(e,{id:t.id,operation:t.operation,variant:`convexity`,bindings:[...P(t),{name:`areas`,view:t.areas,type:`f32`,access:`read`},{name:`convexities`,view:t.convexities,type:`f32`,access:`read_write`},...t.unorderedWindows?[{name:`unorderedWindows`,view:t.unorderedWindows,type:`u32`,access:`read`}]:[]],invocationCount:t.featureCount,declarations:`${I(t)}
${_}`,body:`${t.unorderedWindows?`if (unorderedWindows[unorderedWindowsOffset] == 0u) { return; }
  `:``}let ringStart = getRingStart(index);
  let ringEnd = max(getRingEnd(index), ringStart);
  let rowStart = getRingRowStart(ringStart);
  let rowEnd = max(getRingRowStart(ringEnd), rowStart);
  let area = areas[areasOffset + index];
  var hullArea = 0.0;
  if (rowEnd - rowStart >= 3u && area > 0.0) {
    let origin = getPosition(rowStart);
    // Lowest point, leftmost among ties, lowest row among identical points.
    var startPoint = vec2<f32>(0.0);
    var startRaw = origin;
    for (var row = rowStart; row < rowEnd; row++) {
      let raw = getPosition(row);
      let p = raw - origin;
      if (row == rowStart || p.y < startPoint.y || (p.y == startPoint.y && p.x < startPoint.x)) {
        startPoint = p;
        startRaw = raw;
      }
    }
    var current = startPoint;
    var currentRaw = startRaw;
    var twiceArea = 0.0;
    for (var step = 0u; step < rowEnd - rowStart; step++) {
      var best = current;
      var bestRaw = currentRaw;
      var hasBest = false;
      for (var row = rowStart; row < rowEnd; row++) {
        let qRaw = getPosition(row);
        let q = qRaw - origin;
        if (q.x == current.x && q.y == current.y) {
          continue;
        }
        if (!hasBest) {
          best = q;
          bestRaw = qRaw;
          hasBest = true;
          continue;
        }
        let toBest = best - current;
        let toQ = q - current;
        let turn = orientSign(currentRaw, bestRaw, qRaw);
        // q lies clockwise of best (all others must be left of the hull edge), or farther on a tie.
        if (turn < 0 || (turn == 0 && dot(toQ, toQ) > dot(toBest, toBest))) {
          best = q;
          bestRaw = qRaw;
        }
      }
      if (!hasBest) {
        break;
      }
      twiceArea += current.x * best.y - best.x * current.y;
      current = best;
      currentRaw = bestRaw;
      if (current.x == startPoint.x && current.y == startPoint.y) {
        break;
      }
    }
    hullArea = 0.5 * twiceArea;
  }
  convexities[convexitiesOffset + index] = select(getNan(index), min(area / hullArea, 1.0), hullArea > 0.0);`})}function z(e,t){let n=[{name:`areas`,view:t.areas,type:`f32`,access:`read`},{name:`perimeters`,view:t.perimeters,type:`f32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`}];return t.polsbyPopper&&n.push({name:`polsbyPopper`,view:t.polsbyPopper,type:`f32`,access:`read_write`}),t.schwartzberg&&n.push({name:`schwartzberg`,view:t.schwartzberg,type:`f32`,access:`read_write`}),t.sliver&&n.push({name:`sliver`,view:t.sliver,type:`u32`,access:`read_write`}),f(e,{id:t.id,operation:t.operation,variant:`compactness`,bindings:n,invocationCount:t.featureCount,declarations:`${y}
${g}
fn getNan(seed: u32) -> f32 {
  // A runtime operand keeps the compiler from folding a constant NaN.
  return bitcast<f32>(0x7fc00000u | (seed & 0u));
}`,body:`let area = areas[areasOffset + index];
  let perimeter = perimeters[perimetersOffset + index];
  let isValid = area > 0.0 && perimeter > 0.0 && isFiniteValue(area) && isFiniteValue(perimeter);
  // Split exponents before division: parentheses alone cannot prevent fast-math reassociation
  // into area / (perimeter * perimeter), whose denominator can overflow for finite inputs.
  var ratio = getNan(index);
  if (isValid) { ratio = getScaledQuotient(area, perimeter, perimeter, 0) * (4.0 * 3.14159265358979); }
  ${t.polsbyPopper?`polsbyPopper[polsbyPopperOffset + index] = select(getNan(index), ratio, isValid);`:``}
  ${t.schwartzberg?`schwartzberg[schwartzbergOffset + index] = select(getNan(index), sqrt(ratio), isValid);`:``}
  ${t.sliver?`sliver[sliverOffset + index] = select(0u, 1u, perimeter > 0.0 && (area <= 0.0 || ratio < parameters[parametersOffset]));`:``}`})}function B(e,t){let n=[{name:`moments`,view:t.moments,type:`f32`,access:`read`}];return t.elongation&&n.push({name:`elongation`,view:t.elongation,type:`f32`,access:`read_write`}),t.orientation&&n.push({name:`orientation`,view:t.orientation,type:`f32`,access:`read_write`}),t.clockwise&&n.push({name:`clockwise`,view:t.clockwise,type:`u32`,access:`read_write`}),f(e,{id:t.id,operation:t.operation,variant:`orientation`,bindings:n,invocationCount:t.featureCount,declarations:`${m}
fn getNan(seed: u32) -> f32 {
  // A runtime operand keeps the compiler from folding a constant NaN.
  return bitcast<f32>(0x7fc00000u | (seed & 0u));
}`,body:`let momentXX = moments[momentsOffset + 4u * index];
  let momentYY = moments[momentsOffset + 4u * index + 1u];
  let momentXY = moments[momentsOffset + 4u * index + 2u];
  let firstArea = moments[momentsOffset + 4u * index + 3u];
  // Eigenvalue ratios and angle are invariant under positive scaling. Normalize before squaring
  // so finite moments of large polygons cannot overflow, and tiny polygons do not underflow.
  let magnitude = max(max(abs(momentXX), abs(momentYY)), abs(momentXY));
  // Division by magnitude can lower to multiplication by a subnormal reciprocal, flushed to
  // zero near the f32 maximum. ldexp changes the exponent without forming that reciprocal.
  let exponent = frexp(magnitude).exp;
  let xx = ldexp(momentXX, -exponent);
  let yy = ldexp(momentYY, -exponent);
  let xy = ldexp(momentXY, -exponent);
  let mean = 0.5 * (xx + yy);
  let radius = sqrt(0.25 * (xx - yy) * (xx - yy) + xy * xy);
  let major = mean + radius;
  let minor = max(mean - radius, 0.0);
  let isValid = major > 0.0;
  ${t.elongation?`elongation[elongationOffset + index] = select(getNan(index), 1.0 - sqrt(minor / major), isValid);`:``}
  ${t.orientation?`orientation[orientationOffset + index] = select(getNan(index), select(0.0, 0.5 * guardedAtan2(2.0 * xy, xx - yy), (xy != 0.0) || (xx != yy)), isValid);`:``}
  ${t.clockwise?`clockwise[clockwiseOffset + index] = select(0u, 1u, firstArea < 0.0);`:``}`})}var V=2**24-1;function H(e,t){return e<V&&t<V}function U(e,t,n,r){S(e,t,n,r)}function W(e,t){let{id:n,operation:r,featureCount:a}=t,o=t.positions.length;U(e.device,n,o,a);let s=i(e,`${n}-labels`,`uint32`,o),c=i(e,`${n}-hull-indices`,`uint32`,o),l=i(e,`${n}-hull-offsets`,`uint32`,a+1),u=i(e,`${n}-hull-counts`,`uint32`,a),d=i(e,`${n}-hull-overflow`,`uint32`,1),m=i(e,`${n}-unordered-windows`,`uint32`,1),h=P(t).filter(e=>e.name!==`positions`),g=`const ROW_COUNT: u32 = ${o}u;
const FEATURE_COUNT: u32 = ${a}u;
${L(t)}
fn getFeatureRowStart(feature: u32) -> u32 { return getRingRowStart(getRingStart(feature)); }
fn getFeatureRowEnd(feature: u32) -> u32 {
  let firstRing = getRingStart(feature);
  let lastRing = max(firstRing, getRingEnd(feature));
  return max(getRingRowStart(firstRing), getRingRowStart(lastRing));
}`;return[p(e,{id:`${n}-reset-window-order`,operation:r,view:m,type:`u32`,value:`0u`}),f(e,{id:`${n}-check-window-order`,operation:r,variant:`convexity-window-order`,bindings:[...h,{name:`unorderedWindows`,view:m,type:`atomic<u32>`,access:`read_write`}],invocationCount:a,declarations:g,body:`if (index > 0u && getFeatureRowStart(index) < getFeatureRowEnd(index - 1u)) {
    atomicStore(&unorderedWindows[unorderedWindowsOffset], 1u);
  }`}),f(e,{id:`${n}-labels`,operation:r,variant:`convexity-labels`,bindings:[...h,{name:`unorderedWindows`,view:m,type:`u32`,access:`read`},{name:`labels`,view:s,type:`u32`,access:`read_write`}],invocationCount:o,declarations:g,body:`if (unorderedWindows[unorderedWindowsOffset] != 0u) {
    labels[labelsOffset + index] = FEATURE_COUNT;
    return;
  }
  // Last feature whose first row is at or before this row (skips empty features).
  var low = 0u;
  var high = FEATURE_COUNT - 1u;
  while (low < high) {
    let middle = (low + high + 1u) >> 1u;
    if (getFeatureRowStart(middle) <= index) {
      low = middle;
    } else {
      high = middle - 1u;
    }
  }
  let owned = getFeatureRowStart(low) <= index && index < getFeatureRowEnd(low);
  labels[labelsOffset + index] = select(FEATURE_COUNT, low, owned);`}),...new ee({id:`${n}-hull`,positions:t.positions,labels:s,groupCount:a,maximumVerticesPerGroup:Math.max(3,o),vertexCapacity:o,output:{vertexIndices:c,offsets:l,counts:u,status:{overflow:d}}}).getCommandNodes(e),f(e,{id:`${n}-hull-area`,operation:r,variant:`convexity-area`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`areas`,view:t.areas,type:`f32`,access:`read`},{name:`hullIndices`,view:c,type:`u32`,access:`read`},{name:`hullOffsets`,view:l,type:`u32`,access:`read`},{name:`hullCounts`,view:u,type:`u32`,access:`read`},{name:`convexities`,view:t.convexities,type:`f32`,access:`read_write`},{name:`unorderedWindows`,view:m,type:`u32`,access:`read`}],invocationCount:a,declarations:F(o),body:`if (unorderedWindows[unorderedWindowsOffset] != 0u) {
    return;
  }
  let area = areas[areasOffset + index];
  let hullStart = hullOffsets[hullOffsetsOffset + index];
  let hullCount = hullCounts[hullCountsOffset + index];
  var hullArea = 0.0;
  if (area > 0.0 && hullCount >= 3u) {
    // Shoelace over the counter-clockwise hull, relative to its first vertex for f32 accuracy.
    let origin = getPosition(hullIndices[hullIndicesOffset + hullStart]);
    var previous = getPosition(hullIndices[hullIndicesOffset + hullStart + hullCount - 1u]) - origin;
    var twiceArea = 0.0;
    for (var vertex = 0u; vertex < hullCount; vertex++) {
      let current = getPosition(hullIndices[hullIndicesOffset + hullStart + vertex]) - origin;
      twiceArea += previous.x * current.y - current.x * previous.y;
      previous = current;
    }
    hullArea = 0.5 * twiceArea;
  }
  convexities[convexitiesOffset + index] = select(getNan(index), min(area / hullArea, 1.0), hullArea > 0.0);`}),R(e,{...t,id:`${n}-unordered-hull`,unorderedWindows:m})]}var G=4294967295;function K(e,t){return Math.floor(e/256)+t}function se(e,t,n){let r=K(t,n);return r<=G&&Math.max(r*4,n*8,(n+1)*4)<=e.limits.maxStorageBufferBindingSize}function q(e,t,n,r){let i=K(n,r);s(t,`moment tile capacity`,i,0,G);for(let[n,o]of[[`moment tiles`,Math.max(i,1)*4],[`moment ring centroids`,Math.max(r,1)*8],[`moment ring offsets`,(r+1)*4]])a(e,t,n,o,`reduce ring count or use momentMethod: 'serial'`)}function ce(e,t){let{id:n,operation:r,featureCount:a}=t,o=t.ringOffsets.length-1,s=K(t.positions.length,o);q(e.device,n,t.positions.length,o);let c=(t,r)=>i(e,`${n}-${t}`,`uint32`,Math.max(r,1)),l=(t,r)=>i(e,`${n}-${t}`,`float32`,Math.max(r,1)),u=c(`feature-rings`,a+1),d=c(`tile-counts`,o+1),p=c(`tile-offsets`,o+1),m=c(`ring-roles`,o),g=i(e,`${n}-ring-centroids`,`float32x2`,Math.max(o,1)),_=[`area`,`xx`,`yy`,`xy`].map(e=>l(`tile-${e}`,s)),y=[`area`,`xx`,`yy`,`xy`].map(e=>l(`ring-${e}`,o)),b=l(`weighted-area`,o),x=[`area`,`xx`,`yy`,`xy`].map(e=>l(`feature-${e}`,a)),S=[f(e,{id:`${n}-feature-rings`,operation:r,variant:`moment-feature-rings`,invocationCount:a+1,bindings:[...P(t),{name:`featureRings`,view:u,type:`u32`,access:`read_write`}],declarations:I(t),body:`featureRings[featureRingsOffset + index] = getRingStart(index);`}),f(e,{id:`${n}-ring-plan`,operation:r,variant:`moment-ring-plan`,invocationCount:o+1,bindings:[...P(t),{name:`centroids`,view:t.centroids,type:`f32`,access:`read`},{name:`ringCentroids`,view:g,type:`f32`,access:`read_write`},{name:`ringRoles`,view:m,type:`u32`,access:`read_write`},{name:`tileCounts`,view:d,type:`u32`,access:`read_write`}],declarations:`${I(t)}\n${h}`,body:`tileCounts[tileCountsOffset + index] = 0u;
if (index == RING_COUNT) { return; }
let rowStart = getRingRowStart(index); let rowEnd = max(getRingRowEnd(index), rowStart);
let rows = select(0u, rowEnd - rowStart, rowEnd - rowStart >= 3u);
tileCounts[tileCountsOffset + index] = rows / 256u + u32(rows % 256u != 0u);
var low = 0u; var high = ${a}u;
while (low < high) { let middle = low + (high - low + 1u) / 2u; if (getRingStart(middle) <= index) { low = middle; } else { high = middle - 1u; } }
var centroid = vec2<f32>(getNan(index)); var role = 0u;
if (low < ${a}u && index >= getRingStart(low)) { centroid = vec2<f32>(centroids[centroidsOffset + 2u * low], centroids[centroidsOffset + 2u * low + 1u]); role = u32(isShellRing(index, index == getRingStart(low))); }
ringCentroids[ringCentroidsOffset + 2u * index] = centroid.x; ringCentroids[ringCentroidsOffset + 2u * index + 1u] = centroid.y; ringRoles[ringRolesOffset + index] = role;`}),...new T({id:`${n}-tile-scan`,input:d,output:p,mode:`exclusive`}).getCommandNodes(e),f(e,{id:`${n}-tiles`,operation:r,variant:`moment-tiles`,invocationCount:s,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`tileOffsets`,view:p,type:`u32`,access:`read`},{name:`ringCentroids`,view:g,type:`f32`,access:`read`},..._.map((e,t)=>({name:`tileComponent${t}`,view:e,type:`f32`,access:`read_write`}))],declarations:`${v}\n${h}\n${N}
fn addMoment(accumulator: vec2<f32>, value: f32) -> vec2<f32> { return addCompensatedValue(accumulator, value); }
fn position(row: u32) -> vec2<f32> { return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]); }`,body:`var area = vec2<f32>(0.0); var xx = vec2<f32>(0.0); var yy = vec2<f32>(0.0); var xy = vec2<f32>(0.0);
let ringCount = arrayLength(&tileOffsets) - tileOffsetsOffset - 1u;
var low = 0u; var high = ringCount;
while (low < high) { let middle = low + (high - low + 1u) / 2u; if (tileOffsets[tileOffsetsOffset + middle] <= index) { low = middle; } else { high = middle - 1u; } }
if (low < ringCount) {
  let rowCount = (arrayLength(&positions) - positionsOffset) / 2u;
  let ringStart = min(ringOffsets[ringOffsetsOffset + low], rowCount); let ringEnd = max(min(ringOffsets[ringOffsetsOffset + low + 1u], rowCount), ringStart);
  let start = ringStart + (index - tileOffsets[tileOffsetsOffset + low]) * 256u;
  let end = min(start + 256u, ringEnd);
  let centroid = vec2<f32>(ringCentroids[ringCentroidsOffset + 2u * low], ringCentroids[ringCentroidsOffset + 2u * low + 1u]);
  if (start < end && !isNanBits(centroid.x) && !isNanBits(centroid.y)) {
    var previous = position(select(start - 1u, ringEnd - 1u, start == ringStart)) - centroid;
    for (var row = start; row < end; row++) {
      let current = position(row) - centroid; let cross = previous.x * current.y - current.x * previous.y;
      let terms = getShapeMomentTerms(previous, current);
      area = addMoment(area, cross);
      xx = addMoment(xx, terms.x);
      yy = addMoment(yy, terms.y);
      xy = addMoment(xy, terms.z);
      previous = current;
    }
  }
}
tileComponent0[tileComponent0Offset + index] = area.x + area.y; tileComponent1[tileComponent1Offset + index] = xx.x + xx.y; tileComponent2[tileComponent2Offset + index] = yy.x + yy.y; tileComponent3[tileComponent3Offset + index] = xy.x + xy.y;`})];for(let t=0;t<4;t++)S.push(E(e,{id:`${n}-ring-reduce-${t}`,operation:r,segmentCount:o,input:_[t],segmentOffsets:p,output:y[t]}));S.push(f(e,{id:`${n}-ring-roles`,operation:r,variant:`moment-ring-roles`,invocationCount:o,bindings:[{name:`areas`,view:y[0],type:`f32`,access:`read`},{name:`roles`,view:m,type:`u32`,access:`read`},{name:`weightedArea`,view:b,type:`f32`,access:`read_write`},...y.slice(1).map((e,t)=>({name:`component${t}`,view:e,type:`f32`,access:`read_write`}))],body:`let area = areas[areasOffset + index]; let factor = select(-1.0, 1.0, roles[rolesOffset + index] != 0u) * sign(area);
weightedArea[weightedAreaOffset + index] = factor * area;
component0[component0Offset + index] *= factor; component1[component1Offset + index] *= factor; component2[component2Offset + index] *= factor;`}));for(let t=0;t<4;t++)S.push(E(e,{id:`${n}-feature-reduce-${t}`,operation:r,segmentCount:a,input:t===0?b:y[t],segmentOffsets:u,output:x[t]}));return S.push(f(e,{id:`${n}-publish`,operation:r,variant:`moment-publish`,invocationCount:a,bindings:[...x.map((e,t)=>({name:`featureComponent${t}`,view:e,type:`f32`,access:`read`})),{name:`featureRings`,view:u,type:`u32`,access:`read`},{name:`ringAreas`,view:y[0],type:`f32`,access:`read`},{name:`moments`,view:t.moments,type:`f32`,access:`read_write`}],body:`let factor = select(1.0, -1.0, featureComponent0[featureComponent0Offset + index] < 0.0); let base = momentsOffset + 4u * index;
moments[base] = factor * featureComponent1[featureComponent1Offset + index]; moments[base + 1u] = factor * featureComponent2[featureComponent2Offset + index]; moments[base + 2u] = factor * featureComponent3[featureComponent3Offset + index];
let first = featureRings[featureRingsOffset + index]; var firstArea = 0.0; if (first < featureRings[featureRingsOffset + index + 1u]) { firstArea = 0.5 * ringAreas[ringAreasOffset + first]; } moments[base + 3u] = firstArea;`})),S}function le(e,n){let r=Object.entries(n).filter(e=>!!e[1]);for(let n=0;n<r.length;n++){let[i,a]=r[n];if(a.length===0)continue;let s=a.buffer.defaultBuffer?o(a.buffer.defaultBuffer):a.buffer;for(let c=n+1;c<r.length;c++){let[n,l]=r[c];if(l.length===0)continue;let u=l.buffer.defaultBuffer?o(l.buffer.defaultBuffer):l.buffer;t(e,s!==u||a.byteOffset+a.length*a.rowByteLength<=l.byteOffset||l.byteOffset+l.length*l.rowByteLength<=a.byteOffset,`${i} and ${n} logical byte ranges must not overlap`)}}}var J=`GPUShapeDescriptors`;function ue(e={},n=new Float32Array(4)){if(n.length<4)throw Error(`Shape descriptors target must hold 4 elements`);let r=e.sliverThreshold??.05;return u(`shape-descriptors`,`sliverThreshold`,r,0),t(`shape-descriptors`,r>=0,`sliverThreshold must be non-negative`),n.set([r,0,0,0]),n}var Y=class{id;props;spatialContext;featureCount;useMonotoneChainConvexity;constructor(e){this.id=e.id??`shape-descriptors`,this.props=e,this.spatialContext=r(this.id,e.spatialContext),ae(this.id,this.spatialContext,e.output);let{id:n}=this;c(e.positions,[`float32x2`],`${n} positions`);for(let t of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])if(c(e[t],[`uint32`],`${n} ${t}`),e[t].length<1)throw Error(`${n} ${t} must contain a terminal row`);this.featureCount=e.featureOffsets.length-1,t(n,[`auto`,`serial`,`tiled`].includes(e.momentMethod??`auto`),`momentMethod must be 'auto', 'serial' or 'tiled'`);let i=e.convexityMethod??`auto`;if(![`auto`,`gift-wrapping`,`monotone-chain`].includes(i))throw Error(`${n} convexityMethod must be 'auto', 'gift-wrapping' or 'monotone-chain'`);let a=H(e.positions.length,this.featureCount);if(i===`monotone-chain`&&!a)throw Error(`${n} monotone-chain convexity supports fewer than 2^24 rows and features`);e.maximumVerticesPerFeature!==void 0&&s(n,`maximumVerticesPerFeature`,e.maximumVerticesPerFeature,1,4294967295);let o=e.maximumVerticesPerFeature!==void 0&&e.maximumVerticesPerFeature>=1024;if(this.useMonotoneChainConvexity=a&&(i===`monotone-chain`||i===`auto`&&(o||e.positions.length>=256*this.featureCount)),c(e.parameters,[`float32`],`${n} parameters`),e.parameters.length<4)throw Error(`${n} parameters must hold 4 float32 values`);let u=Object.entries(e.output).filter(([,e])=>e);if(u.length===0)throw Error(`${n} requires at least one output column`);for(let[e,t]of u)if(c(t,e===`clockwise`||e===`sliver`?[`uint32`]:[`float32`],`${n} output.${e}`),t.length!==this.featureCount)throw Error(`${n} output.${e} must hold ${this.featureCount} rows`);le(n,e.output),w(n,{areas:e.output.areas,perimeters:e.output.perimeters}),(e.output.polsbyPopper||e.output.schwartzberg||e.output.sliver)&&w(n,{areas:e.output.areas,perimeters:e.output.perimeters,polsbyPopper:e.output.polsbyPopper,schwartzberg:e.output.schwartzberg,sliver:e.output.sliver}),w(n,{elongation:e.output.elongation,orientation:e.output.orientation,clockwise:e.output.clockwise}),e.output.convexity&&w(n,{areas:e.output.areas,convexity:e.output.convexity}),l(n,u.map(([,e])=>e),[e.positions,e.ringOffsets,e.featureOffsets,e.polygonOffsets,e.parameters])}getCommandNodes(e){let{props:t,id:r,featureCount:o}=this,{output:s}=t;if(C(e,r,{positions:t.positions,ringOffsets:t.ringOffsets,featureOffsets:t.featureOffsets,polygonOffsets:t.polygonOffsets,parameters:t.parameters,...Object.fromEntries(Object.entries(s).map(([e,t])=>[`output.${e}`,t]))}),t.positions.length===0)return n(e,r,J,Object.fromEntries(Object.entries(s).map(([e,t])=>[e,{view:t,value:[`areas`,`perimeters`,`clockwise`,`sliver`].includes(e)?0:NaN}])));a(e.device,r,`geometry measure feature scratch`,o*16*4,`reduce the feature count`),s.convexity&&this.useMonotoneChainConvexity&&U(e.device,r,t.positions.length,o);let c=!!(s.elongation||s.orientation||s.clockwise),l=t.ringOffsets.length-1,u=c&&((t.momentMethod??`auto`)===`tiled`||(t.momentMethod??`auto`)===`auto`&&t.positions.length>=4096&&se(e.device,t.positions.length,l));u&&q(e.device,r,t.positions.length,l);let f=!!(s.polsbyPopper||s.schwartzberg||s.sliver),p=f||!!s.convexity||!!s.areas,m=f||!!s.perimeters,h=s.areas??(p?i(e,`${r}-areas`,`float32`,o):void 0),g=s.perimeters??(m?i(e,`${r}-perimeters`,`float32`,o):void 0),_=c?i(e,`${r}-centroids`,`float32x2`,o):void 0,v=[];(h||g||_)&&v.push(...new d({spatialContext:this.spatialContext,id:`${r}-measures`,positions:t.positions,geometryType:`polygons`,ringOffsets:t.ringOffsets,featureOffsets:t.featureOffsets,polygonOffsets:t.polygonOffsets,output:{lengths:g,areas:h,centroids:_}}).getCommandNodes(e));let y={operation:J,positions:t.positions,ringOffsets:t.ringOffsets,featureOffsets:t.featureOffsets,polygonOffsets:t.polygonOffsets,featureCount:o};if(c&&_){let t=i(e,`${r}-moments`,`float32x4`,o);v.push(...u?ce(e,{...y,id:`${r}-moments`,centroids:_,moments:t}):[oe(e,{...y,id:`${r}-moments`,centroids:_,moments:t})],B(e,{id:`${r}-orientation`,operation:J,featureCount:o,moments:t,elongation:s.elongation,orientation:s.orientation,clockwise:s.clockwise}))}return f&&h&&g&&v.push(z(e,{id:`${r}-compactness`,operation:J,featureCount:o,areas:h,perimeters:g,parameters:t.parameters,polsbyPopper:s.polsbyPopper,schwartzberg:s.schwartzberg,sliver:s.sliver})),s.convexity&&h&&(this.useMonotoneChainConvexity?v.push(...W(e,{...y,id:`${r}-convexity`,areas:h,convexities:s.convexity})):v.push(R(e,{...y,id:`${r}-convexity`,areas:h,convexities:s.convexity}))),v}},X={irregularity:.12,vertexCount:16,rows:2,columns:5,originY:.2},Z=re(M,`sliverThreshold`),Q=.09,$=(e,t)=>t*(.08+.84*(ne(e,Z.min,Z.max)-Z.min)/(Z.max-Z.min)),de=(e,t)=>Z.min+(e/t-.08)/.84*(Z.max-Z.min),fe=ie({parameters:M,caption:`Slivers flagged by compactness; the strip ranks every polygon against the threshold.`,createInputs:({seed:e,world:t})=>({seed:e,world:{width:t.width,height:.8},width:t.width,set:O(D(e),{width:t.width,height:.8},{...X,stretch:.8})}),build(e,t){let n=k(e,t.set),r=e.allocate(`parameters`,`float32`,4),i=e.allocate(`polsby-popper`,`float32`,t.set.count),a=e.allocate(`sliver`,`uint32`,t.set.count);e.graph.add(new Y({positions:n.positions.view,featureOffsets:n.featureOffsets.view,polygonOffsets:n.polygonOffsets.view,ringOffsets:n.ringOffsets.view,parameters:r.view,output:{polsbyPopper:i.view,sliver:a.view}}));let o=e.allocate(`ticks`,`float32x2`,t.set.count);j(e,{id:`compactness-ticks`,invocationCount:t.set.count,bindings:[{name:`scores`,buffer:i,access:`read`},{name:`ticks`,buffer:o,access:`read_write`}],body:`let score = clamp(scores[scoresOffset + index], ${Z.min}, ${Z.max});
  ticks[ticksOffset + index * 2u] = ${t.width} * (0.08 + 0.84 * (score - ${Z.min}) / ${Z.max-Z.min});
  ticks[ticksOffset + index * 2u + 1u] = ${Q};`});let s=e.upload(`baseline`,`float32x4`,Float32Array.of(t.width*.08,Q,t.width*.92,Q));return{outputs:{...n,polsbyPopper:i,sliver:a,ticks:o,baseline:s},update:e=>{r.write(ue({sliverThreshold:e.sliverThreshold})),A(n,O(D(t.seed),t.world,{...X,stretch:e.stretch}))}}},interaction:{kind:`level`,hint:`slide the threshold`,rest:({inputs:e,toUnit:t})=>t([$(Z.default,e.width),.5]),resolve(e,{inputs:t,outputs:n,peek:r}){let i=te(Z,de(e.x,t.width)),a=r(n.sliver),o=0;if(a)for(let e of a)o+=e;let s=$(i,t.width);return{values:{sliverThreshold:i},glyphs:[{shape:`line`,from:[s,.039999999999999994],to:[s,.14]}],readout:`sliverThreshold ${i.toFixed(2)} · ${a?o:`...`} slivers`}}},draw:({inputs:e,outputs:t})=>[{layer:`polygons`,positions:t.fillVertices,indices:t.fillIndices,owners:t.fillOwners,values:t.sliver,categories:[[.45,.55,.72],[1,.55,.25]],triangleCount:e.set.fillTriangleCount},{layer:`lines`,context:!0,segments:t.outline,count:e.set.outlineCount},{layer:`lines`,context:!0,segments:t.baseline,radius:1},{layer:`dots`,positions:t.ticks,values:t.sliver,categories:[[.45,.55,.72],[1,.55,.25]],radius:5}]});export{fe as default};