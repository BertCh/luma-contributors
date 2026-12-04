import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,S as n,T as r,_ as i,b as a,g as o,i as s,n as c,o as l,p as u,r as d,s as f,t as p,v as m,w as h,x as g,y as _}from"./density-scratch-Bu1OVb2w.js";import{t as v}from"./raster-band-CkYV6eRc.js";import{t as y}from"./kernel-shape-name-CzYojROk.js";import{d as b}from"./construction-snapshot-DoJVhTks.js";import{t as x}from"./gpu-grid-coordinate-DwQPYH7E.js";import{D as S,E as C,O as w,_ as T,g as E,j as D,r as O,s as k,u as A,v as j,w as M,x as N}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as P,s as F,t as ee,u as I}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as L,s as R}from"./spatial-context-DmS4L1rK.js";import{n as z}from"./study-window-BV5H7ru0.js";import{a as B,n as te,o as ne}from"./study-window-wgsl-b-lhXA3-.js";import{c as V,i as H,r as U,s as W}from"./fixed-point-accumulator-UHrsJ1AF.js";import{t as G}from"./rounded-difference-wgsl-DgXXQtNj.js";import{a as re}from"./raster-grid-metadata-DO6MhI3g.js";import{r as ie}from"./spatial-interpolation-parameters-Bxa57BCx.js";import{t as ae}from"./grid-neighbor-scan-DEOcrzJA.js";import{t as K}from"./grid-cell-row-order-DEK5hPiD.js";import{n as oe}from"./point-neighbor-grid-index-VRPoS6gn.js";import{m as se,p as ce,r as q}from"./wgsl-common-BKrfDSni.js";import{t as J}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as le}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as ue}from"./exact-geometry-wgsl-CRlROAfp.js";import{t as de}from"./density-normal-interval-wgsl-CBqqoHq3.js";function fe(e,t,n){let r=Math.fround(e),i=Math.abs(Math.fround(t[0])),a=Math.abs(Math.fround(t[1])),o=[r,i,a,Math.fround(i*a)].every(e=>Number.isFinite(e)&&e>0)&&Number.isFinite(Math.fround(r/i))&&Number.isFinite(Math.fround(r/a)),s=Math.min(i,a),c=Math.fround(5*r);return{valid:o,useBinned:o&&c>Math.fround(32*s)&&c<=Math.fround(Math.fround(2*n)*s)}}var pe=`
fn isDensityFrameValid(bandwidth: f32, cellSize: vec2f) -> bool {
  let area = abs(cellSize.x * cellSize.y);
  let sigma = vec2f(bandwidth) / abs(cellSize);
  return isFiniteValue(bandwidth) && bandwidth > 0.0 && all(abs(cellSize) > vec2f(0.0)) &&
    isFiniteValue(cellSize.x) && isFiniteValue(cellSize.y) && isFiniteValue(area) && area > 0.0 &&
    isFiniteValue(sigma.x) && isFiniteValue(sigma.y);
}
fn useDensityBinnedRoute(bandwidth: f32, cellSize: vec2f, margin: u32) -> bool {
  let minimumCell = min(abs(cellSize.x), abs(cellSize.y));
  let support = fma(5.0, bandwidth, 0.0);
  return isDensityFrameValid(bandwidth, cellSize) && support > fma(32.0, minimumCell, 0.0) &&
    support <= fma(2.0 * f32(margin), minimumCell, 0.0);
}
`,Y=`
${ce}
${se}// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${q}
`;function me(e){return`const DOMAIN_MIN: vec2f = vec2f(${I(e[0])}, ${I(e[1])});
const DOMAIN_MAX: vec2f = vec2f(${I(e[2])}, ${I(e[3])});`}function he(){return`let clampedMin = max(queryMin, DOMAIN_MIN);
    let clampedMax = min(queryMax, DOMAIN_MAX);
    // Widen by one index cell per side to absorb f32 rounding in the binning pass; the exact
    // distance test rejects the extra candidates.
    var columnLow = getCoordinate(clampedMin.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH);
    var rowLow = getCoordinate(clampedMin.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT);
    columnLow = columnLow - min(columnLow, 1u);
    rowLow = rowLow - min(rowLow, 1u);
    let columnHigh = min(getCoordinate(clampedMax.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH) + 1u, INDEX_WIDTH - 1u);
    let rowHigh = min(getCoordinate(clampedMax.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT) + 1u, INDEX_HEIGHT - 1u);`}function ge(e){return`let queryMin = center - vec2f(radius);
    let queryMax = center + vec2f(radius);
    if (all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX)) {
      ${he()}
      ${ae(e)}
    }`}var _e=`
fn isInsideDensityRectangle(position: vec2f, minimum: vec2f, maximum: vec2f) -> bool {
  return all(position >= minimum) && all(position <= maximum);
}
`,ve=[.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,.755404408355003,.8656312023878318,.9445750230732326,.9894009349916499],ye=[.1894506104550685,.1826034150449236,.1691565193950025,.1495959888165767,.1246289712555339,.09515851168249279,.06225352393864789,.027152459411754096];function be(e){return`
fn getCapTransition(coordinate: f32, start: f32, end: f32) -> f32 {
  let magnitude = min(1.0, abs(coordinate));
  return clamp(magnitude / sqrt(1.0 + sqrt((1.0 - magnitude) * (1.0 + magnitude))), start, end);
}
fn getClippedCapChord(time: f32, acrossLow: f32, acrossHigh: f32) -> f32 {
  let remaining = time * time * (2.0 - time * time);
  let edge = sqrt(remaining);
  let bottom = max(-edge, acrossLow);
  let top = min(edge, acrossHigh);
  if (!(top > bottom)) { return 0.0; }
  let width = top - bottom;
  let midpoint = bottom + 0.5 * width;
  let squared = midpoint * midpoint;
  let complement = (edge - abs(midpoint)) * (edge + abs(midpoint));
  let integral = ${e===1?`width * (complement - width * width / 12.0)`:`width * (complement * complement + (6.0 * squared - 2.0 * remaining) * width * width / 12.0 + width * width * width * width / 80.0)`};
  return 2.0 * time * max(0.0, integral);
}
fn getClippedCapMass(low: f32, high: f32, acrossLow: f32, acrossHigh: f32) -> f32 {
  let start = sqrt(max(0.0, 1.0 - min(1.0, high)));
  let end = sqrt(max(0.0, 1.0 - low));
  let first = getCapTransition(acrossLow, start, end);
  let second = getCapTransition(acrossHigh, start, end);
  let cuts = array<f32, 4>(start, min(first, second), max(first, second), end);
  let nodes = array<f32, 8>(${ve.join(`, `)});
  let weights = array<f32, 8>(${ye.join(`, `)});
  var total = 0.0;
  for (var piece = 0u; piece < 3u; piece++) {
    let halfWidth = (cuts[piece + 1u] - cuts[piece]) * 0.5;
    let midpoint = cuts[piece] + halfWidth;
    for (var index = 0u; index < 8u; index++) {
      let offset = halfWidth * nodes[index];
      total += halfWidth * weights[index] * (getClippedCapChord(midpoint - offset, acrossLow, acrossHigh) + getClippedCapChord(midpoint + offset, acrossLow, acrossHigh));
    }
  }
  return ${(e+1)/Math.PI} * total;
}
`}function xe(e){return e=y(`getGPUKernelDensityCanonicalBandwidthScale`,e,[`gaussian`,`quartic`,`epanechnikov`]),e===`epanechnikov`?192**(1/6):e===`quartic`?(2304/5)**(1/6):1}var Se=.32,Ce=2.5,we=`
fn isBandwidthBelowThreeCells(bandwidth: f32, cell: f32) -> bool {
  let bandwidthBits = bitcast<u32>(bandwidth);
  let cellBits = bitcast<u32>(cell);
  let bandwidthExponent = (bandwidthBits >> 23u) & 255u;
  let cellExponent = (cellBits >> 23u) & 255u;
  let bandwidthPower = max(1u, bandwidthExponent);
  let cellPower = max(1u, cellExponent);
  if (bandwidthPower < cellPower) { return true; }
  let shift = bandwidthPower - cellPower;
  if (shift > 2u) { return false; }
  let bandwidthMantissa = (bandwidthBits & 0x7fffffu) | select(0u, 0x800000u, bandwidthExponent > 0u);
  let cellMantissa = (cellBits & 0x7fffffu) | select(0u, 0x800000u, cellExponent > 0u);
  return (bandwidthMantissa << shift) < 3u * cellMantissa;
}
`;function Te(e){if(e===`gaussian`){let e=I(1/(2*Math.PI));return`
fn getKernelValue(distanceSquared: f32, bandwidth: f32) -> f32 {
  let bandwidthSquared = bandwidth * bandwidth;
  let t = distanceSquared / bandwidthSquared;
  if (!(t < ${I(25)})) { return 0.0; }
  return ${e} * exp(-0.5 * t) / bandwidthSquared;
}`}let t=e===`epanechnikov`?1:2;return`
fn getKernelValue(distanceSquared: f32, bandwidth: f32) -> f32 {
  let bandwidthSquared = bandwidth * bandwidth;
  let t = distanceSquared / bandwidthSquared;
  if (!(t < 1.0)) { return 0.0; }
  let complement = 1.0 - t;
  return ${I((t+1)/Math.PI)} * ${t===1?`complement`:`complement * complement`} / bandwidthSquared;
}`}function Ee(e){if(e===`gaussian`)return`
${de}
fn getWindowMass(point: vec2f, windowMin: vec2f, windowMax: vec2f, bandwidth: f32) -> f32 {
  let low = (windowMin - point) / bandwidth;
  let high = (windowMax - point) / bandwidth;
  let width = (windowMax - windowMin) / bandwidth;
  return getDensityNormalIntervalMassWithWidth(low.x, high.x, width.x) * getDensityNormalIntervalMassWithWidth(low.y, high.y, width.y);
}`;let t=e===`epanechnikov`?1:2,n=I((t+1)/Math.PI),r=t===1?`height * (bulkEnd - bulkEnd3 / 3.0) - height3 * bulkEnd / 3.0`:`height * (bulkEnd - 2.0 * bulkEnd3 / 3.0 + bulkEnd5 / 5.0) - (2.0 * height3 / 3.0) * (bulkEnd - bulkEnd3 / 3.0) + height5 * bulkEnd / 5.0`,i=I(t===1?2/3:8/15);return`
${be(t)}
fn getCapMass(x: f32) -> f32 {
  let remaining = max(0.0, 1.0 - x);
  let exponent = ${t}.5;
  var coefficient = 1.0;
  var series = 1.0 / (exponent + 1.0);
  for (var order = 1u; order <= 12u; order++) {
    coefficient *= (f32(order - 1u) - exponent) * remaining / (2.0 * f32(order));
    series += coefficient / (exponent + f32(order) + 1.0);
  }
  return ${I((t===1?8/(3*Math.PI):16/(5*Math.PI))*2**(t+.5))} * pow(remaining, exponent + 1.0) * series;
}
fn getChordIntegral(x: f32) -> f32 {
  let clamped = clamp(x, 0.0, 1.0);
  let s = sqrt(max(1.0 - clamped * clamped, 0.0));
  let first = 0.5 * (clamped * s + asin(clamped));
  let third = clamped * s * s * s / 4.0 + 0.75 * first;
  ${t===1?`return third;`:`return clamped * s * s * s * s * s / 6.0 + (5.0 / 6.0) * third;`}
}
fn getQuadrantMass(a: f32, b: f32) -> f32 {
  let width = min(a, 1.0);
  let height = min(b, 1.0);
  if (!(width > 0.0) || !(height > 0.0)) { return 0.0; }
  let kink = sqrt(max(1.0 - height * height, 0.0));
  let bulkEnd = min(width, kink);
  let bulkEnd3 = bulkEnd * bulkEnd * bulkEnd;
  let bulkEnd5 = bulkEnd3 * bulkEnd * bulkEnd;
  let height3 = height * height * height;
  let height5 = height3 * height * height;
  var total = ${r};
  if (width > kink) {
    total += ${i} * (getChordIntegral(width) - getChordIntegral(kink));
  }
  return ${n} * total;
}
fn getSignedQuadrantMass(a: f32, b: f32) -> f32 {
  return sign(a) * sign(b) * getQuadrantMass(abs(a), abs(b));
}
fn getWindowMass(point: vec2f, windowMin: vec2f, windowMax: vec2f, bandwidth: f32) -> f32 {
  let low = (windowMin - point) / bandwidth;
  let high = (windowMax - point) / bandwidth;
  for (var axis = 0u; axis < 2u; axis++) {
    let across = 1u - axis;
    let capLow = select(select(0.0, -high[axis], high[axis] <= -0.75), low[axis], low[axis] >= 0.75);
    let capHigh = select(-low[axis], high[axis], low[axis] >= 0.75);
    if (capLow >= 0.75) {
      let chord = sqrt(max(0.0, (1.0 - capLow) * (1.0 + capLow)));
      if (low[across] <= -chord && high[across] >= chord) {
        return getCapMass(capLow) - getCapMass(min(1.0, capHigh));
      }
      return getClippedCapMass(capLow, capHigh, low[across], high[across]);
    }
  }
  return getSignedQuadrantMass(high.x, high.y) - getSignedQuadrantMass(low.x, high.y) -
    getSignedQuadrantMass(high.x, low.y) + getSignedQuadrantMass(low.x, low.y);
}`}function De(e,t,n=!1){return`var result = total;
  if (!valid) {
    result = getNaN();
  }
  ${e===`none`?``:`if (valid) {
    if (!(${n?`isInsideStudyWindow(center)`:`all(cellOffset >= windowMin) && all(cellOffset <= windowMax)`})) {
      result = getNaN();
    }${e===`uniform`?` else {
      let mass = ${n?`getStudyWindowKernelMass(center, bandwidth)`:`getWindowMass(cellOffset, windowMin, windowMax, bandwidth)`};
      result = select(getNaN(), total / mass, mass > 1e-6);
    }`:``}
  }`}
  ${t===`probability`?`if (valid) {
    let totalWeight = weightSum[weightSumOffset];
    result = select(getNaN(), result / totalWeight, totalWeight > 0.0);
  }`:``}
  valuesOut[valuesOutOffset + index] = result;`}function Oe(e,t){return`${le}${ue}${B(ne(e,t))}`}var X=`GPUKernelDensity`,ke=32,Ae=1e6,je=12,Me=2,Ne=7,Z={gather:0,bin:1,decode:2,blurX:3,blurY:4,finish:5},Q=64,Pe=32,Fe=11184810;function Ie(e,t){let n=Math.max(e,t);for(;n>0;){let r=Le(e,t,n);if(r.paddedWidth*r.paddedHeight<=Fe)break;n=Math.floor(n/2)}return n}function Le(e,t,n){let r=n+1;return{paddedWidth:e+2*r,paddedHeight:t+2*r,margin:r}}function Re(e,t){let{id:n,width:r,height:a,edgeCorrection:o,normalization:s,studyWindow:c}=t,l=t.positions.length,d=r*a,{paddedWidth:f,paddedHeight:p,margin:m}=Le(r,a,t.padding),h=f*p,g=t.autoGate?P(e,{id:`${n}-method-gate`,operation:X,shapes:[[d,Q],[l,Q],[h,Q],[p,Pe],[f,Pe],[d,Q]]}):void 0,_=e=>g?g.getGate(e):{},v=b(e,`${n}-blur-plan-words`,`float32`,je),y=b(e,`${n}-bin-scale-word`,`uint32`,1),S=b(e,`${n}-bin-words`,`uint32`,h*3),C=b(e,`${n}-bin-density`,`float32`,h),w=b(e,`${n}-bin-scratch`,`float32`,h),T=e=>({name:e,view:t.parameters,type:`f32`,access:`read`}),E=`const WIDTH: u32 = ${r}u;
const HEIGHT: u32 = ${a}u;
const PADDED_WIDTH: u32 = ${f}u;
const PADDED_HEIGHT: u32 = ${p}u;
const MARGIN: u32 = ${m}u;`,D=[F(e,{id:`${n}-blur-plan`,operation:X,variant:`blur-plan-${t.autoGate?`auto`:`binned`}`,bindings:[T(`params`),...t.bandwidthBindings,{name:`plan`,view:v,type:`f32`,access:`read_write`},...g?[g.binding]:[],...t.insufficientPadding?[{name:`insufficientPadding`,view:t.insufficientPadding,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:`${E}
${Y}${x}
const EXPONENTIAL_SHARE: f32 = ${I(Se)};
const BOX_PASS_COUNT: f32 = ${I(3)};
const MINIMUM_REFRESH_INTERVAL: f32 = ${I(ke)};
const SUPPORT_FACTOR: f32 = ${I(5)};
const AUTO_SUPPORT_CELLS: f32 = ${I(32)};
const MARGIN_BANDWIDTHS: f32 = ${I(Ce)};
// Axis block: [box radius, box edge weight, box normalisation, refresh interval, exponential pole].
// Boxes are 2R + 1 cells plus fractional end taps of weight 'edge', so the variance of a pass
// is matched exactly: v = (R (R + 1) (2R + 1) / 3 + 2 edge (R + 1)^2) / (2R + 1 + 2 edge).
fn writeAxisPlan(base: u32, sigma: f32, lineLength: f32) {
  let varianceTotal = sigma * sigma;
  let varianceExponential = EXPONENTIAL_SHARE * varianceTotal;
  let varianceBox = (varianceTotal - varianceExponential) / BOX_PASS_COUNT;
  let radius = floor((sqrt(1.0 + 12.0 * varianceBox) - 1.0) * 0.5);
  let edge = clamp(
    (2.0 * radius + 1.0) * (varianceBox - radius * (radius + 1.0) / 3.0) /
      (2.0 * ((radius + 1.0) * (radius + 1.0) - varianceBox)),
    0.0,
    1.0
  );
  plan[planOffset + base] = radius;
  plan[planOffset + base + 1u] = edge;
  plan[planOffset + base + 2u] = 1.0 / (2.0 * radius + 1.0 + 2.0 * edge);
  plan[planOffset + base + 3u] = max(MINIMUM_REFRESH_INTERVAL, min(2.0 * radius + 3.0, lineLength));
  // Two-sided geometric with variance 2a / (1 - a)^2: the stable root of v a^2 - (2v + 2) a + v.
  plan[planOffset + base + 4u] = varianceExponential / ((varianceExponential + 1.0) + sqrt(2.0 * varianceExponential + 1.0));
}`,body:`let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let bandwidth = ${t.bandwidthExpression};
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let cellArea = abs(cellSize.x * cellSize.y);
  let sigmaCells = abs(vec2f(bandwidth) / cellSize);
  let valid = isFiniteValue(bandwidth) && bandwidth > 0.0 && isFiniteValue(cellSize.x) &&
    isFiniteValue(cellSize.y) && all(gridEnd != gridStart) && isFiniteValue(cellArea) &&
    cellArea > 0.0 && isFiniteValue(sigmaCells.x) && isFiniteValue(sigmaCells.y);
  let sigma = select(vec2f(0.0), min(sigmaCells, vec2f(${I(Ae)})), valid);
  plan[planOffset] = select(0.0, 1.0, valid);
  plan[planOffset + 1u] = select(0.0, 1.0 / cellArea, valid);
  writeAxisPlan(${Me}u, sigma.x, f32(PADDED_WIDTH));
  writeAxisPlan(${Ne}u, sigma.y, f32(PADDED_HEIGHT));
  // The cascade drops mass that leaves the array, so it needs a margin of a few bandwidths.
  let sufficient = f32(MARGIN) >= MARGIN_BANDWIDTHS * max(sigma.x, sigma.y);${t.insufficientPadding?`
  insufficientPadding[insufficientPaddingOffset] = ${t.autoGate?`0u`:`select(0u, 1u, valid && !sufficient)`};`:``}${g?`
  // The exact gather visits (support / cell)^2 cells per point; the blur costs the same at any
  // bandwidth, so it wins once the support radius exceeds the threshold, provided the margin
  // suffices (otherwise the exact path stays correct).
  let useBinned = valid && sufficient && SUPPORT_FACTOR * max(sigma.x, sigma.y) > AUTO_SUPPORT_CELLS;
  ${g.armWGSL}
  if (useBinned) {
    dispatch[dispatchOffset + ${3*Z.gather}u] = 0u;
  } else {
    ${[Z.bin,Z.decode,Z.blurX,Z.blurY,Z.finish].map(e=>`dispatch[dispatchOffset + ${3*e}u] = 0u;`).join(`
    `)}
  }`:``}`})];if(t.bandwidthBelowThreeCells&&D.push(F(e,{id:`${n}-bandwidth-resolution`,operation:X,variant:`bandwidth-resolution`,invocationCount:1,bindings:[T(`params`),...t.bandwidthBindings,{name:`resolution`,view:t.bandwidthBelowThreeCells,type:`u32`,access:`read_write`}],declarations:`${E}\n${Y}${x}\n${we}`,body:`let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let bandwidth = ${t.bandwidthExpression};
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let cellArea = abs(cellSize.x * cellSize.y);
  let sigmaCells = abs(vec2f(bandwidth) / cellSize);
  let valid = isFiniteValue(bandwidth) && bandwidth > 0.0 && isFiniteValue(cellSize.x) &&
    isFiniteValue(cellSize.y) && all(gridEnd != gridStart) && isFiniteValue(cellArea) &&
    cellArea > 0.0 && isFiniteValue(sigmaCells.x) && isFiniteValue(sigmaCells.y);
  let sigma = min(sigmaCells, vec2f(${I(Ae)}));
  let useBinned = valid ${t.autoGate?`&& f32(MARGIN) >= ${I(Ce)} * max(sigma.x, sigma.y) && ${I(5)} * max(sigma.x, sigma.y) > ${I(32)}`:``};
  resolution[resolutionOffset] = select(0u, 1u, useBinned && (isBandwidthBelowThreeCells(bandwidth, abs(cellSize.x)) || isBandwidthBelowThreeCells(bandwidth, abs(cellSize.y))));`})),g){let r=[[d,Q],[l,Q],[h,Q],[p,Pe],[f,Pe],[d,Q]],i=r.map(([t,n])=>J(X,Math.max(1,t),n,e.device.limits.maxComputeWorkgroupsPerDimension));D.push(F(e,{id:`${n}-auto-route`,operation:X,variant:`auto-route`,invocationCount:r.length,bindings:[T(`params`),...t.bandwidthBindings,g.binding,...t.bandwidthBelowThreeCells?[{name:`resolution`,view:t.bandwidthBelowThreeCells,type:`u32`,access:`read_write`}]:[]],declarations:`${E}\n${Y}${pe}${we}`,body:`let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let bandwidth = ${t.bandwidthExpression};
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let useBinned = useDensityBinnedRoute(bandwidth, cellSize, MARGIN);
  let shapes = array<vec3u, 6>(${i.map(e=>`vec3u(${e.x}u, ${e.y}u, ${e.z}u)`).join(`, `)});
  let isRouteEnabled = select(useBinned, !useBinned, index == 0u);
  dispatch[dispatchOffset + 3u * index] = select(0u, shapes[index].x, isRouteEnabled);
  dispatch[dispatchOffset + 3u * index + 1u] = shapes[index].y;
  dispatch[dispatchOffset + 3u * index + 2u] = shapes[index].z;
  ${t.bandwidthBelowThreeCells?`if (index == 0u) { resolution[resolutionOffset] = select(0u, 1u, useBinned && (isBandwidthBelowThreeCells(bandwidth, abs(cellSize.x)) || isBandwidthBelowThreeCells(bandwidth, abs(cellSize.y)))); }`:``}`}))}let O=A(t.positions),k=A(t.pointWeights),j=k.length===O.length,M=0,N=[...u(e,{id:`${n}-bin-scale`,operation:X,values:t.pointWeights,scale:y}),H(e,{id:`${n}-bin-clear`,operation:X,words:S}),...O.flatMap((t,r)=>{let a=M;return M+=t.length,t.length===0?[]:[i(e,{id:`${n}-bin${O.length===1?``:`-${r}`}`,operation:X,variant:`bin`,bindings:[...c?[te(c)]:[],{name:`positions`,view:t,type:`f32`,access:`read`},{name:`pointWeights`,view:k[j?r:0],type:`f32`,access:`read`},T(`params`),{name:`binScale`,view:y,type:`u32`,access:`read`},{name:`words`,view:S,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.length,workgroupSize:Q,..._(Z.bin),runtimeConstants:{ROW_START:j?0:a},declarations:`override FIXED_POINT_HEADROOM_BITS: u32;
${E}
${U}
${W(`words`)}${c?Oe(c):``}`,constants:{FIXED_POINT_HEADROOM_BITS:V(l)},body:`let weight = pointWeights[pointWeightsOffset + ROW_START + index];
  if (!(weight > 0.0)) {
    return;
  }
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  ${c?`if (!isInsideStudyWindow(position)) { return; }
  `:``}let coordinate = (position - gridStart) / cellSize + vec2f(f32(MARGIN) - 0.5);
  if (!(coordinate.x >= 0.0 && coordinate.y >= 0.0 &&
      coordinate.x < f32(PADDED_WIDTH - 1u) && coordinate.y < f32(PADDED_HEIGHT - 1u))) {
    return;
  }
  let base = floor(coordinate);
  let fraction = coordinate - base;
  let cell = u32(base.y) * PADDED_WIDTH + u32(base.x);
  let unitExponent = getFixedPointUnitExponent(binScale[binScaleOffset], FIXED_POINT_HEADROOM_BITS);
  addFixedPointToWords(cell, quantizeFixedPoint(weight * (1.0 - fraction.x) * (1.0 - fraction.y), unitExponent));
  addFixedPointToWords(cell + 1u, quantizeFixedPoint(weight * fraction.x * (1.0 - fraction.y), unitExponent));
  addFixedPointToWords(cell + PADDED_WIDTH, quantizeFixedPoint(weight * (1.0 - fraction.x) * fraction.y, unitExponent));
  addFixedPointToWords(cell + PADDED_WIDTH + 1u, quantizeFixedPoint(weight * fraction.x * fraction.y, unitExponent));`})]}),F(e,{id:`${n}-bin-decode`,operation:X,variant:`bin-decode`,bindings:[{name:`words`,view:S,type:`u32`,access:`read`},{name:`binScale`,view:y,type:`u32`,access:`read`},{name:`density`,view:C,type:`f32`,access:`read_write`}],invocationCount:h,workgroupSize:Q,..._(Z.decode),declarations:`override FIXED_POINT_HEADROOM_BITS: u32;
${U}`,constants:{FIXED_POINT_HEADROOM_BITS:V(l)},body:`let base = wordsOffset + index * 3u;
  let unitExponent = getFixedPointUnitExponent(binScale[binScaleOffset], FIXED_POINT_HEADROOM_BITS);
  density[densityOffset + index] = getFixedPointFloat(
    vec3<u32>(words[base], words[base + 1u], words[base + 2u]),
    unitExponent
  );`})];for(let t of[`x`,`y`]){let r=t===`x`,i=r?p:f,a={LINE_LENGTH:r?f:p,LINE_STEP:r?1:f,LINE_STRIDE:r?f:1,PLAN_BASE:r?Me:Ne},o=[[`box`,C,w],[`box`,w,C],[`box`,C,w],[`exponential`,w,C]];for(let[s,[c,l,u]]of o.entries())N.push(F(e,{id:`${n}-blur-${t}-${c}-${s}`,operation:X,variant:`blur-${c}`,bindings:[{name:`source`,view:l,type:`f32`,access:`read`},{name:`destination`,view:u,type:`f32`,access:`read_write`},{name:`plan`,view:v,type:`f32`,access:`read`}],invocationCount:i,workgroupSize:Pe,..._(r?Z.blurX:Z.blurY),declarations:`override LINE_LENGTH: u32;
override LINE_STEP: u32;
override LINE_STRIDE: u32;
override PLAN_BASE: u32;
${c===`box`?ze:``}`,constants:a,body:c===`box`?Be:Ve}))}let ee=[...c?[te(c)]:[],{name:`smoothed`,view:C,type:`f32`,access:`read`},T(`params`),{name:`plan`,view:v,type:`f32`,access:`read`},...t.bandwidthBindings,...s===`probability`&&t.weightSum?[{name:`weightSum`,view:t.weightSum,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:t.values,type:`f32`,access:`read_write`}];return N.push(F(e,{id:`${n}-finish`,operation:X,variant:`finish-${o}-${s}`,bindings:ee,invocationCount:d,workgroupSize:Q,..._(Z.finish),declarations:`${E}
${Y}${x}
${c?Oe(c,o===`uniform`?`gaussian`:void 0):o===`none`?``:Ee(`gaussian`)}`,body:`let column = index % WIDTH;
  let rasterRow = index / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let bandwidth = ${t.bandwidthExpression};
  let windowMin = vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]) - gridStart;
  let windowMax = vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]) - gridStart;
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let cellOffset = (vec2f(f32(column), f32(rasterRow)) + vec2f(0.5)) * cellSize;
  let center = gridStart + cellOffset;
  let valid = plan[planOffset] > 0.5 && isFiniteValue(center.x) && isFiniteValue(center.y);
  var total = 0.0;
  if (valid) {
    let paddedIndex = (rasterRow + MARGIN) * PADDED_WIDTH + column + MARGIN;
    total = smoothed[smoothedOffset + paddedIndex] * plan[planOffset + 1u];
  }
  ${De(o,s,!!c)}`})),{planNodes:D,bodyNodes:N,exactGate:g?g.getGate(Z.gather):void 0}}var ze=`
fn readTap(base: u32, position: i32) -> f32 {
  if (position < 0 || position >= i32(LINE_LENGTH)) { return 0.0; }
  return source[sourceOffset + base + u32(position) * LINE_STEP];
}`,Be=`let base = index * LINE_STRIDE;
  let radius = i32(plan[planOffset + PLAN_BASE]);
  let edge = plan[planOffset + PLAN_BASE + 1u];
  let normalization = plan[planOffset + PLAN_BASE + 2u];
  let interval = i32(plan[planOffset + PLAN_BASE + 3u]);
  let lineLength = i32(LINE_LENGTH);
  var window = 0.0;
  for (var position = 0; position < lineLength; position++) {
    if (position % interval == 0) {
      var sum = 0.0;
      let last = min(position + radius, lineLength - 1);
      for (var tap = max(position - radius, 0); tap <= last; tap++) {
        sum += readTap(base, tap);
      }
      window = sum + edge * (readTap(base, position - radius - 1) + readTap(base, position + radius + 1));
    } else {
      window += (1.0 - edge) * (readTap(base, position + radius) - readTap(base, position - radius - 1)) +
        edge * (readTap(base, position + radius + 1) - readTap(base, position - radius - 2));
    }
    destination[destinationOffset + base + u32(position) * LINE_STEP] = max(window, 0.0) * normalization;
  }`,Ve=`let base = index * LINE_STRIDE;
  let pole = plan[planOffset + PLAN_BASE + 4u];
  var state = 0.0;
  for (var position = 0u; position < LINE_LENGTH; position++) {
    let slot = destinationOffset + base + position * LINE_STEP;
    state = (1.0 - pole) * source[sourceOffset + base + position * LINE_STEP] + pole * state;
    destination[slot] = state;
  }
  var next = state / (1.0 + pole);
  destination[destinationOffset + base + (LINE_LENGTH - 1u) * LINE_STEP] = next;
  for (var position = LINE_LENGTH - 1u; position > 0u; position--) {
    let slot = destinationOffset + base + (position - 1u) * LINE_STEP;
    next = (1.0 - pole) * destination[slot] + pole * next;
    destination[slot] = next;
  }`,He=`GPUKernelDensity`;function Ue(t,n,r){e(t,n===void 0||[`scott`,`silverman`].includes(n),`bandwidthRule must be scott or silverman`),e(t,!r||!!n,`output.bandwidth needs bandwidthRule`),r&&(D(r,[`float32`],`${t} output.bandwidth`),e(t,r.length===1,`output.bandwidth must contain exactly one float32 row`))}function We(e,t){let{id:n,props:r,kernel:a,bandwidthState:o,populationCount:u,studyWindow:f,edgeCorrection:m}=t,h=r.bandwidthPopulation===`included`,g=h&&!f&&m!==`none`,_=h?`${me(r.indexBounds)}${ce}${g?_e:``}${f?Oe(f):``}`:ce,v=t.forceChunkScratch||l(e,r.positions.length),y=[`weight`,`weight-square`,`x`,`y`].map(t=>d(e,`${n}-bandwidth-term-${t}`,r.positions,`float32`,!v)),[x,S,C,w]=y,T=y.map(e=>A(e)),[E,D,O,k,j,M]=[`weight`,`weight-square`,`x`,`y`,`spread-x`,`spread-y`].map(t=>b(e,`${n}-bandwidth-sum-${t}`,`float32`,1)),N=r.weights?b(e,`${n}-bandwidth-sum-cross-weight`,`float32`,1):void 0,P=b(e,`${n}-bandwidth-moment-controls`,`float32`,3),ee=t=>e.createDataView(P.buffer,{format:`float32`,byteOffset:P.byteOffset+t*4,length:1}),I=ee(2),L=u?d(e,`${n}-bandwidth-population-rows`,r.positions,`uint32`,!v):void 0,R=L?A(L):void 0,z=b(e,`${n}-bandwidth-means`,`float32`,2),B=ee(0),ne=ee(1),V=A(r.positions),H=r.weights?A(r.weights):void 0,U=(e,t=!0)=>[{name:`positions`,view:V[e],type:`f32`,access:`read`},...H?[{name:`inputWeights`,view:H[e],type:`f32`,access:`read`}]:[],...g?[{name:`params`,view:r.parameters,type:`f32`,access:`read`}]:[],...h&&f?[te(f)]:[],...t?[{name:`momentControls`,view:P,type:`f32`,access:`read`}]:[]],W=0,G=`let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
let rawWeight = ${r.weights?`inputWeights[inputWeightsOffset + index]`:`1.0`};
let included = isFiniteValue(position.x) && isFiniteValue(position.y) &&
  isFiniteValue(rawWeight) && rawWeight >= 0.0
  ${h?`&& all(position >= DOMAIN_MIN) && all(position <= DOMAIN_MAX)`:``}
  ${h&&f?`&& isInsideStudyWindow(position)`:g?`&& isInsideDensityRectangle(position, vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]), vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]))`:``};`,re=`let origin = vec2f(momentControls[momentControlsOffset], momentControls[momentControlsOffset + 1u]);
${G}
let weight = select(0.0, ldexp(rawWeight, -frexp(momentControls[momentControlsOffset + 2u]).exp), included);
let relative = select(vec2f(0.0), position - origin, included);`,ie=`${r.weights?`weighted`:`unweighted`}-${r.bandwidthPopulation??`all-finite`}`,ae=0,K=[...V.flatMap((t,r)=>{let a=ae;return ae+=t.length,t.length===0?[]:[i(e,{id:`${n}-bandwidth-origin-terms${V.length===1?``:`-${r}`}`,operation:He,variant:`bandwidth-origin-${ie}`,bindings:[...U(r,!1),{name:`termWeight`,view:T[0][v?r:0],type:`f32`,access:`read_write`},...R?[{name:`populationRows`,view:R[v?r:0],type:`u32`,access:`read_write`}]:[],{name:`termX`,view:T[2][v?r:0],type:`f32`,access:`read_write`},{name:`termY`,view:T[3][v?r:0],type:`f32`,access:`read_write`}],invocationCount:t.length,runtimeConstants:{ROW_START:v?0:a},declarations:_,body:`${G}
  termWeight[termWeightOffset + ROW_START + index] = select(0.0, rawWeight, included);
  ${L?`populationRows[populationRowsOffset + ROW_START + index] = select(0u, 1u, included);`:``}
  termX[termXOffset + ROW_START + index] = select(3.402823466e38, position.x, included && rawWeight > 0.0);
  termY[termYOffset + ROW_START + index] = select(3.402823466e38, position.y, included && rawWeight > 0.0);`})]}),...p(e,`${n}-bandwidth-maximum-weight`,x,I,`max`),...L&&u?c(e,`${n}-bandwidth-population-count`,L,u):[],...p(e,`${n}-bandwidth-origin-min-x`,C,B,`min`),...p(e,`${n}-bandwidth-origin-min-y`,w,ne,`min`),...V.flatMap((t,r)=>{let a=W;return W+=t.length,t.length===0?[]:[i(e,{id:`${n}-bandwidth-terms${V.length===1?``:`-${r}`}`,operation:He,variant:`bandwidth-terms-${ie}`,bindings:[...U(r),{name:`termWeight`,view:T[0][v?r:0],type:`f32`,access:`read_write`},{name:`termWeightSquare`,view:T[1][v?r:0],type:`f32`,access:`read_write`},{name:`termX`,view:T[2][v?r:0],type:`f32`,access:`read_write`},{name:`termY`,view:T[3][v?r:0],type:`f32`,access:`read_write`}],invocationCount:t.length,runtimeConstants:{ROW_START:v?0:a},declarations:_,body:`${re}
termWeight[termWeightOffset + ROW_START + index] = weight;
termWeightSquare[termWeightSquareOffset + ROW_START + index] = weight * weight;
termX[termXOffset + ROW_START + index] = weight * relative.x;
termY[termYOffset + ROW_START + index] = weight * relative.y;`})]})];for(let[t,r,i]of[[`weight`,x,E],[`weight-square`,S,D],[`x`,C,O],[`y`,w,k]])K.push(...s(e,`${n}-bandwidth-sum-${t}`,r,i));if(N){let t=0;for(let[r,a]of V.entries()){let o=t;if(t+=a.length,a.length===0)continue;let s=v?r:0;K.push(i(e,{id:`${n}-bandwidth-cross-weight-${r}`,operation:He,variant:`bandwidth-cross-weight`,invocationCount:a.length,runtimeConstants:{ROW_START:v?0:o},bindings:[{name:`weights`,view:T[0][s],type:`f32`,access:`read`},{name:`crossTerms`,view:T[1][s],type:`f32`,access:`read_write`},{name:`sumWeight`,view:E,type:`f32`,access:`read`},{name:`maximumWeight`,view:I,type:`f32`,access:`read`}],body:`let row = ROW_START + index;
let rawMaximum = maximumWeight[maximumWeightOffset];
let largest = ldexp(rawMaximum, -frexp(rawMaximum).exp);
let weight = weights[weightsOffset + row];
let total = sumWeight[sumWeightOffset];
crossTerms[crossTermsOffset + row] = select(0.0, weight * ((total - weight) + largest), weight < largest);`}))}K.push(...s(e,`${n}-bandwidth-cross-total`,S,N))}W=0,K.push(F(e,{id:`${n}-bandwidth-means`,operation:He,variant:`bandwidth-means`,bindings:[{name:`sumWeight`,view:E,type:`f32`,access:`read`},{name:`sumX`,view:O,type:`f32`,access:`read`},{name:`sumY`,view:k,type:`f32`,access:`read`},{name:`means`,view:z,type:`f32`,access:`read_write`}],invocationCount:1,body:`let total = sumWeight[sumWeightOffset];
let valid = total > 0.0;
means[meansOffset] = select(0.0, sumX[sumXOffset] / total, valid);
means[meansOffset + 1u] = select(0.0, sumY[sumYOffset] / total, valid);`}),...V.flatMap((t,r)=>{let a=W;return W+=t.length,t.length===0?[]:[i(e,{id:`${n}-bandwidth-spread${V.length===1?``:`-${r}`}`,operation:He,variant:`bandwidth-spread-${ie}`,bindings:[...U(r),{name:`means`,view:z,type:`f32`,access:`read`},{name:`termX`,view:T[2][v?r:0],type:`f32`,access:`read_write`},{name:`termY`,view:T[3][v?r:0],type:`f32`,access:`read_write`}],invocationCount:t.length,runtimeConstants:{ROW_START:v?0:a},declarations:_,body:`${re}
let centered = relative - vec2f(means[meansOffset], means[meansOffset + 1u]);
termX[termXOffset + ROW_START + index] = select(0.0, weight * centered.x * centered.x, included);
termY[termYOffset + ROW_START + index] = select(0.0, weight * centered.y * centered.y, included);`})]}));for(let[t,r,i]of[[`spread-x`,C,j],[`spread-y`,w,M]])K.push(...s(e,`${n}-bandwidth-sum-${t}`,r,i));return K.push(F(e,{id:`${n}-bandwidth-rule`,operation:He,variant:`bandwidth-rule-${a}`,bindings:[{name:`sumWeight`,view:E,type:`f32`,access:`read`},{name:`sumWeightSquare`,view:D,type:`f32`,access:`read`},{name:`sumSpreadX`,view:j,type:`f32`,access:`read`},{name:`sumSpreadY`,view:M,type:`f32`,access:`read`},...N?[{name:`sumCrossWeight`,view:N,type:`f32`,access:`read`}]:[],{name:`bandwidthState`,view:o,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${ce}${q}`,body:`let total = sumWeight[sumWeightOffset];
let totalSquare = sumWeightSquare[sumWeightSquareOffset];
var effective = total * total / totalSquare;
let correction = 1.0 - totalSquare / (total * total);
var denominator = total * correction;
var usableCorrection = effective > 1.0 && correction > 0.0;
${N?`// A correction below 2^-10 has lost at least ten leading bits to cancellation.
if (correction < 0.0009765625) {
  let crossWeight = sumCrossWeight[sumCrossWeightOffset];
  effective = 1.0 + crossWeight / totalSquare;
  denominator = crossWeight / total;
  usableCorrection = crossWeight > 0.0;
}`:``}
let variance = 0.5 * (sumSpreadX[sumSpreadXOffset] + sumSpreadY[sumSpreadYOffset]) / denominator;
let bandwidth = ${xe(a)} * pow(effective, -1.0 / 6.0) * sqrt(variance);
let valid = total > 0.0 && totalSquare > 0.0 && usableCorrection &&
  isFiniteValue(bandwidth) && bandwidth > 0.0;
bandwidthState[bandwidthStateOffset] = select(getNaN(), bandwidth, valid);`})),K}var Ge=Object.freeze({...R,measure:`area`}),Ke=23;function qe(e,t,n){return Ke+(e?4+Number(t)+(n?3:0):0)}var $=`GPUKernelDensity`,Je=4294967295,Ye=4294967295,Xe=2**64,Ze=`
fn roundDensityEndpointOut(value: f32, upward: bool) -> f32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) { return value; }
  // Use a normal endpoint around zero so flushing subnormals cannot tighten the query.
  if (magnitude < 0x00800000u) {
    return bitcast<f32>(select(0x80800000u, 0x00800000u, upward));
  }
  return bitcast<f32>(select(bits - 1u, bits + 1u, upward == ((bits >> 31u) == 0u)));
}

fn getDensityQueryEdge(origin: vec2f, localEdge: vec2f, upward: bool) -> vec2f {
  let expanded = vec2f(
    roundDensityEndpointOut(localEdge.x, upward),
    roundDensityEndpointOut(localEdge.y, upward)
  );
  let absoluteEdge = origin + expanded;
  return vec2f(
    roundDensityEndpointOut(absoluteEdge.x, upward),
    roundDensityEndpointOut(absoluteEdge.y, upward)
  );
}`,Qe=512,$e=128;function et(e,t,n,r,i,a,o){if(e===`binned`)return Qe+(qe(r,i,o||a)+Number(a))*n;if(e===`exact`&&t)return Qe+$e*n}function tt(t,n,r=new Float32Array(9)){let i=`getGPUKernelDensityParameterValues`;e(i,r.length>=9,`target must hold 9 elements; received ${r.length}`);let a=Math.fround(t.bandwidth);e(i,Number.isFinite(a)&&a>0,`bandwidth must be positive and finite in float32; received ${t.bandwidth} encoded as ${a}`);let o=ie(i,n,!1),s=o.map(Math.fround);for(let[t,r,a,c]of[[`x`,0,2,n.width],[`y`,1,3,n.height]]){let n=s[r],l=s[a],u=Math.fround(l-n),d=Math.fround(u/c);e(i,Number.isFinite(n)&&Number.isFinite(l)&&Number.isFinite(u)&&Number.isFinite(d)&&d!==0&&Math.sign(u)===Math.sign(o[a]-o[r]),`grid ${t} corners ${o[r]}, ${o[a]} encoded as ${n}, ${l} must retain an oriented finite nonzero float32 step; subtract a common origin from positions, grid, index bounds and window before float32 conversion`)}let[c,l,u,d]=s,f=t.window??[Math.min(c,u),Math.min(l,d),Math.max(c,u),Math.max(l,d)],p;if(f!==`study-window`){p=Array.from(f,Math.fround),e(i,p.length===4,`window must contain four endpoints; received ${Array.from(f)}`);for(let[t,n,r]of[[`x`,0,2],[`y`,1,3]])e(i,Number.isFinite(p[n])&&Number.isFinite(p[r])&&p[n]<p[r],`window ${t} endpoints ${f[n]}, ${f[r]} encoded as ${p[n]}, ${p[r]} must be finite and strictly ordered; subtract a common origin from positions, grid, index bounds and window before float32 conversion`)}return r.set(s,0),r[4]=a,p?r.set(p,5):r.fill(NaN,5,9),r}var nt=[`bandwidthRule`,`bandwidthPopulation`,`binnedPadding`,`edgeCorrection`,`grid`,`id`,`indexBounds`,`indexGridSize`,`kernel`,`mask`,`method`,`normalization`,`output`,`parameters`,`positions`,`spatialContext`,`studyWindow`,`weights`],rt=[`values`,`weightSum`,`bandwidth`,`bandwidthPopulationCount`,`status`],it=[`invalidCount`,`insufficientPadding`,`bandwidthBelowThreeCells`],at=class{static limits=Object.freeze([{name:`point-count`,kind:`hard-limit`,quantity:`pointCount`,unit:`rows`,appliesWhen:`all routes`,minimum:1,maximum:Je,scope:`domain`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`auto-support`,kind:`auto-crossover`,quantity:`5 * bandwidth / minimum cell width`,unit:`elements`,appliesWhen:`Gaussian auto route with sufficient padding`,maximum:32,scope:`output`,alternative:`binned`,accuracyImplications:`Binned Gaussian approximation; see getGPUKernelDensityBinnedErrorBound.`,source:`modules/analysis/src/gpu-spatial-analysis/point-density/kernel-density-binned.ts`},{name:`binned-cells`,kind:`hard-limit`,quantity:`padded grid cells`,unit:`elements`,appliesWhen:`binned or Gaussian auto`,maximum:Fe,scope:`binding`,alternative:`exact`,accuracyImplications:`Exact gathers truncate Gaussian support at five bandwidths.`,source:`modules/analysis/src/gpu-spatial-analysis/point-density/kernel-density-binned.ts`}]);static getExecutionPlan(t,n){let i=`GPUKernelDensity.getExecutionPlan`;for(let[e,n]of[[`pointCount`,t.pointCount],[`gridSize[0]`,t.gridSize[0]],[`gridSize[1]`,t.gridSize[1]],[`indexGridSize[0]`,t.indexGridSize[0]],[`indexGridSize[1]`,t.indexGridSize[1]]])T(i,e,n,1,2**53-1);t.binnedPadding!==void 0&&T(i,`binnedPadding`,t.binnedPadding,0,2**53-1);let a=y(`GPUKernelDensity.getExecutionPlan`,t.kernel??`gaussian`,[`gaussian`,`quartic`,`epanechnikov`]),s=t.method??`exact`;e(`GPUKernelDensity.getExecutionPlan`,[`exact`,`binned`,`auto`].includes(s),`method received ${s}; expected exact, binned, or auto`);let c=s===`auto`&&a!==`gaussian`?`exact`:s,[l,u]=t.gridSize,{paddedWidth:d,paddedHeight:f,margin:p}=Le(l,u,t.binnedPadding??Ie(l,u)),m=Math.min(n.maxBufferSize,n.maxStorageBufferBindingSize),g=c,_=fe(t.bandwidth??1,t.cellSize??[1,1],p);c===`auto`&&t.bandwidth!==void 0&&t.cellSize&&(g=_.useBinned?`binned`:`exact`);let v=t.positionChunkLengths??[t.pointCount],b=t.weightChunkLengths??[],x=t.maskChunkLengths??[],S=t.positionChunkLengths!==void 0,C=S||t.weightChunkLengths!==void 0||t.maskChunkLengths!==void 0,w=a===`gaussian`?5:1,E=g===`exact`&&t.bandwidth!==void 0&&Math.fround(w*Math.fround(t.bandwidth))>=Xe,D=et(c,S,c===`binned`?v.length:v.filter(e=>e>0).length,t.bandwidthRule,!!t.bandwidthPopulationCount,t.maskChunkLengths!==void 0,t.weightChunkLengths!==void 0),A=t.indexGridSize[0]*t.indexGridSize[1],j=[this.limits[0],{...this.limits[2],maximum:c===`exact`?2**53-1:Fe},{name:`grid-scratch`,kind:`allocation`,quantity:`grid scratch`,unit:`bytes`,appliesWhen:`all routes`,maximum:m,byteExpression:`width * height * 4`,scope:`binding`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`binned-scratch`,kind:`allocation`,quantity:`fixed-point grid scratch`,unit:`bytes`,appliesWhen:`binned and auto declarations`,maximum:m,byteExpression:`paddedCells * 12`,scope:`binding`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`index-cells`,kind:`hard-limit`,quantity:`index cells`,unit:`elements`,appliesWhen:`all routes`,maximum:k({limits:n}),scope:`binding`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`command-budget`,kind:`hard-limit`,quantity:`estimated command count`,unit:`commands`,appliesWhen:`binned and chunked exact declarations`,maximum:O,scope:`domain`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},...v.map((e,t)=>({name:`positions-${t}`,kind:`allocation`,quantity:`position chunk`,unit:`bytes`,appliesWhen:`all routes`,maximum:m,byteExpression:`chunkRows * 8`,scope:`chunk`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`})),...b.map((e,t)=>({name:`weights-${t}`,kind:`allocation`,quantity:`weight chunk`,unit:`bytes`,appliesWhen:`weighted routes`,maximum:m,byteExpression:`chunkRows * 4`,scope:`chunk`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`})),...x.map((e,t)=>({name:`mask-${t}`,kind:`allocation`,quantity:`mask chunk`,unit:`bytes`,appliesWhen:`mask supplied`,maximum:m,byteExpression:`chunkRows * 4`,scope:`chunk`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`})),{name:`packed-auto`,kind:`hard-limit`,quantity:`vector inputs supplied`,unit:`elements`,appliesWhen:`Gaussian auto declaration`,maximum:0,scope:`domain`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`chunk-row-counts`,kind:`hard-limit`,quantity:`invalid chunk row counts`,unit:`elements`,appliesWhen:`all routes`,maximum:0,scope:`domain`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`weight-topology`,kind:`hard-limit`,quantity:`weight topology mismatch`,unit:`elements`,appliesWhen:`weights supplied`,maximum:0,scope:`domain`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`mask-topology`,kind:`hard-limit`,quantity:`mask topology mismatch`,unit:`elements`,appliesWhen:`mask supplied`,maximum:0,scope:`domain`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`index-chunk-rows`,kind:`hard-limit`,quantity:`largest index chunk row count`,unit:`rows`,appliesWhen:`chunked exact declaration`,maximum:o,scope:`chunk`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`chunk-index-scratch`,kind:`allocation`,quantity:`index offset scratch`,unit:`bytes`,appliesWhen:`chunked exact declaration`,maximum:m,byteExpression:`(indexCells + 1) * 4`,scope:`binding`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`frame-validity`,kind:`hard-limit`,quantity:`invalid encoded frame`,unit:`elements`,appliesWhen:`frame controls supplied`,maximum:0,scope:`output`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`},{name:`gaussian-binning`,kind:`hard-limit`,quantity:`unsupported kernel`,unit:`elements`,appliesWhen:`forced binned`,maximum:0,scope:`domain`,accuracyImplications:``,source:`modules/analysis/src/gpu-spatial-analysis/point-density/gpu-kernel-density.ts`}];return r(g,j,[t.pointCount,c===`exact`?0:d*f,l*u*4,c===`exact`?0:d*f*12,A,D??0,...v.map(e=>e*8),...b.map(e=>e*4),...x.map(e=>e*4),Number(c===`auto`&&C),h(t.pointCount,v)&&(t.weightChunkLengths===void 0||h(t.pointCount,b))&&(t.maskChunkLengths===void 0||h(t.pointCount,x))?0:1,Number(t.weightChunkLengths!==void 0&&(!S||b.length!==v.length||b.some((e,t)=>e!==v[t]))),Number(t.maskChunkLengths!==void 0&&(!S||x.length!==v.length||x.some((e,t)=>e!==v[t]))),c===`exact`&&S?v.reduce((e,t)=>Math.max(e,t),0):0,c===`exact`&&S?(A+1)*4:0,E||t.bandwidth!==void 0&&t.cellSize&&!_.valid?1:0,+(s===`binned`&&a!==`gaussian`)],[g===`binned`?`Approximate Gaussian convolution; error bound requires bandwidth at least three cells and 2.5 bandwidths of padding.`:g===`auto`?`Frame-dependent exact or approximate Gaussian route.`:`Exact support gather; Gaussian truncation loses less than 4e-6 mass.`])}outputBand;id;props;spatialContext;studyWindow;kernel;edgeCorrection;normalization;method;binnedPadding;estimatedCommandNodeCount;usesChunkedExact;cellCount;constructor(r){let i=t(r,nt,rt,it);this.id=i.id??`kernel-density`,this.props=i;let{id:a}=this;this.spatialContext=L(a,i.spatialContext,Ge),this.studyWindow=z(a,i.studyWindow,this.spatialContext),this.kernel=y(a,i.kernel??`gaussian`,[`gaussian`,`quartic`,`epanechnikov`]),this.edgeCorrection=i.edgeCorrection??`uniform`,e(a,this.studyWindow===`rectangle`||this.edgeCorrection!==`none`,`studyWindow is ignored without edge correction; set edgeCorrection to 'uniform' or 'diggle'`),this.normalization=i.normalization??`intensity`,this.binnedPadding=i.binnedPadding??Ie(i.grid.width,i.grid.height);let s=i.method??`exact`;e(a,[`gaussian`,`quartic`,`epanechnikov`].includes(this.kernel),`kernel must be gaussian, quartic (alias bisquare), or epanechnikov`),e(a,[`none`,`uniform`,`diggle`].includes(this.edgeCorrection),`edgeCorrection must be none, uniform, or diggle`),e(a,[`intensity`,`probability`].includes(this.normalization),`normalization must be intensity or probability`),e(a,[`exact`,`binned`,`auto`].includes(s),`method must be exact, binned, or auto`),e(a,s!==`binned`||this.kernel===`gaussian`,`method binned needs the gaussian kernel`),e(a,!(!Number.isSafeInteger(this.binnedPadding)||this.binnedPadding<0),`binnedPadding must be a nonnegative integer`),this.method=s===`auto`&&this.kernel!==`gaussian`?`exact`:s,this.usesChunkedExact=this.method===`exact`&&E(i.positions),w(a,`positions.length`,i.positions.length,Je);let c=A(i.positions);if(this.estimatedCommandNodeCount=et(this.method,this.usesChunkedExact,this.method===`binned`?c.length:c.filter(e=>e.length>0).length,i.bandwidthRule,!!i.output.bandwidthPopulationCount,!!i.mask,!!i.weights),this.estimatedCommandNodeCount!==void 0&&j(a,this.estimatedCommandNodeCount),Ue(a,i.bandwidthRule,i.output.bandwidth),e(a,[`all-finite`,`included`].includes(i.bandwidthPopulation??`all-finite`),`bandwidthPopulation received ${i.bandwidthPopulation}; expected all-finite or included`),i.output.bandwidthPopulationCount&&(e(a,!!i.bandwidthRule,`output.bandwidthPopulationCount needs bandwidthRule`),D(i.output.bandwidthPopulationCount,[`uint32`],`${a} output.bandwidthPopulationCount`),e(a,i.output.bandwidthPopulationCount.length===1,`output.bandwidthPopulationCount must contain exactly one uint32 row; received ${i.output.bandwidthPopulationCount.length}`)),this.cellCount=re(a,i.grid),e(a,i.grid.affine[1]===0&&i.grid.affine[3]===0,`needs an axis-aligned grid`),this.method!==`exact`){let{paddedWidth:t,paddedHeight:n}=Le(i.grid.width,i.grid.height,this.binnedPadding);e(a,!(t*n>Fe),`binned grid cell count ${t*n} must be <= ${Fe}`)}for(let[e,t]of[[`indexGridSize[0]`,i.indexGridSize[0]],[`indexGridSize[1]`,i.indexGridSize[1]]])T(a,e,t,1,Ye);for(let[e,t]of i.indexBounds.entries())N(a,`indexBounds[${e}]`,t);let[l,u,d,f]=i.indexBounds;e(a,!(i.indexBounds.length!==4||!i.indexBounds.every(Number.isFinite)||l>d||u>f),`indexBounds must be finite and ordered`);for(let[e,t]of c.entries())D(t,[`float32x2`],`${a} positions`),this.usesChunkedExact&&w(a,`positions chunk ${e} rows`,t.length,o);if(this.method===`auto`&&(D(i.positions,[`float32x2`],`${a} positions`),i.weights&&D(i.weights,[`float32`],`${a} weights`)),e(a,!(i.positions.length<1),`needs at least one point`),i.weights){for(let e of A(i.weights))D(e,[`float32`],`${a} weights`);e(a,i.weights.length===i.positions.length,`weights length must equal positions length`),C(a,`weights`,i.positions,i.weights)}if(i.mask){for(let e of A(i.mask))D(e,[`uint32`],`${a} mask`);C(a,`mask`,i.positions,i.mask)}D(i.parameters,[`float32`],`${a} parameters`),e(a,!(i.parameters.length<9),`parameters must hold 9 float32 values`),D(i.output.values,[`float32`],`${a} output.values`),e(a,!(i.output.values.length<this.cellCount),`output.values must hold grid.width * grid.height rows`),this.outputBand=v(i.output.values,i.grid,{id:`${a}-output`}),i.output.weightSum&&(D(i.output.weightSum,[`float32`],`${a} output.weightSum`),e(a,i.output.weightSum.length===1,`output.weightSum must contain exactly one float32 row`)),i.output.status?.invalidCount&&(D(i.output.status.invalidCount,[`uint32`],`${a} output.status.invalidCount`),e(a,i.output.status.invalidCount.length===1,`output.status.invalidCount must contain exactly one uint32 row`)),i.output.status?.insufficientPadding&&(e(a,this.method!==`exact`,`output.status.insufficientPadding needs method binned or auto`),D(i.output.status.insufficientPadding,[`uint32`],`${a} output.status.insufficientPadding`),e(a,i.output.status.insufficientPadding.length===1,`output.status.insufficientPadding must contain exactly one uint32 row`)),i.output.status?.bandwidthBelowThreeCells&&(e(a,this.method!==`exact`||i.method===`auto`,`output.status.bandwidthBelowThreeCells needs method binned or auto`),D(i.output.status.bandwidthBelowThreeCells,[`uint32`],`${a} output.status.bandwidthBelowThreeCells`),e(a,i.output.status.bandwidthBelowThreeCells.length===1,`output.status.bandwidthBelowThreeCells must contain exactly one uint32 row`)),n(a,{"output.values":i.output.values,"output.weightSum":i.output.weightSum,"output.status.invalidCount":i.output.status?.invalidCount,"output.status.insufficientPadding":i.output.status?.insufficientPadding,"output.status.bandwidthBelowThreeCells":i.output.status?.bandwidthBelowThreeCells,"output.bandwidthPopulationCount":i.output.bandwidthPopulationCount,"output.bandwidth":i.output.bandwidth}),M(a,[i.output.values,i.output.weightSum,i.output.status?.invalidCount,i.output.status?.insufficientPadding,i.output.status?.bandwidthBelowThreeCells,i.output.bandwidth,i.output.bandwidthPopulationCount],[i.positions,i.weights,i.mask,i.parameters])}getIndexNodes(e,t,n){let{props:r}=this,i=n.length,{indexGridSize:a,indexBounds:o}=r,s=oe(e,{id:t,indexId:`${t}-index`,positions:n,gridSize:a,bounds:o,rowCount:i}),{cellOffsets:c,sortedRows:l,gridCount:u}=s,d=[...s.nodes],f=K(e,{id:`${t}-cell-row-order`,operation:$,cellOffsets:c,objectIds:l,indexCount:u,rowCount:i});return d.push(...f.nodes),{nodes:d,cellOffsets:c,sortedIds:f.sortedRows}}getCommandNodes(e){let{id:t,props:n,kernel:r,edgeCorrection:o,normalization:u,method:p}=this,{output:h,grid:v,indexBounds:y}=n,C=h,E=n.indexGridSize[0]*n.indexGridSize[1];if(this.usesChunkedExact||w(t,`indexGridSize cells`,E,k(e.device)),g(e,t,[[`positions`,n.positions],[`weights`,n.weights],[`mask`,n.mask],[`parameters`,n.parameters],[`output.values`,C.values],[`output.weightSum`,C.weightSum],[`output.bandwidth`,C.bandwidth],[`output.bandwidthPopulationCount`,C.bandwidthPopulationCount],[`output.status.invalidCount`,C.status?.invalidCount],[`output.status.insufficientPadding`,C.status?.insufficientPadding],[`output.status.bandwidthBelowThreeCells`,C.status?.bandwidthBelowThreeCells]],{skipEmptyChunks:!0}),this.usesChunkedExact){w(t,`indexGridSize cells`,E,k(e.device));let r=A(n.positions).reduce((e,t)=>Math.max(e,t.length),0);_(e,t,r,E)}else p!==`binned`&&a(e,t,[[`index offset scratch`,(n.indexGridSize[0]*n.indexGridSize[1]+1)*4]]);if(f(e,t,n.positions,4),a(e,t,[[`grid scratch`,this.cellCount*4]]),T(t,`grid scratch byteLength`,this.cellCount*4,0,e.device.limits.maxBufferSize),p!==`exact`){a(e,t,[[`binned blur plan scratch`,48]]);let{paddedWidth:n,paddedHeight:r}=Le(v.width,v.height,this.binnedPadding);a(e,t,[[`binned fixed-point grid scratch`,n*r*4*3]]),T(t,`binned fixed-point grid scratch byteLength`,n*r*4*3,0,e.device.limits.maxBufferSize)}let D=this.studyWindow===`rectangle`?void 0:this.studyWindow.getViews(e);D&&(g(e,t,[[`studyWindow.edges`,D.edges],[`studyWindow.summary`,D.summary],[`studyWindow.slabs.params`,D.slabs.params],[`studyWindow.slabs.slabOffsets`,D.slabs.slabOffsets],[`studyWindow.slabs.slabEntries`,D.slabs.slabEntries],[`studyWindow.sampleCells`,D.sampleCells],[`studyWindow.sampleCellCount`,D.sampleCellCount],[`studyWindow.packed`,D.packed]]),S(t,e,[D.edges,D.summary,D.slabs.params,D.slabs.slabOffsets,D.slabs.slabEntries,D.sampleCells,D.sampleCellCount,D.packed]));let O=A(n.positions),{width:j,height:M}=v;S(t,e,[n.positions,n.weights,n.mask,n.parameters,C.values,C.weightSum,C.status?.invalidCount,C.status?.insufficientPadding,C.status?.bandwidthBelowThreeCells,C.bandwidth,C.bandwidthPopulationCount]);let N=m(e,t,$,{values:C.values,weightSum:C.weightSum,bandwidth:C.bandwidth,bandwidthPopulationCount:C.bandwidthPopulationCount,invalidCount:C.status?.invalidCount,insufficientPadding:C.status?.insufficientPadding,bandwidthBelowThreeCells:C.status?.bandwidthBelowThreeCells},{values:this.cellCount});C={...h,...N.views,status:h.status?{invalidCount:N.views.invalidCount,insufficientPadding:N.views.insufficientPadding,bandwidthBelowThreeCells:N.views.bandwidthBelowThreeCells}:void 0};let P=[];p===`exact`&&n.method===`auto`&&C.status?.bandwidthBelowThreeCells&&P.push(F(e,{id:`${t}-bandwidth-resolution`,operation:$,variant:`bandwidth-resolution-exact`,invocationCount:1,bindings:[{name:`resolution`,view:C.status.bandwidthBelowThreeCells,type:`u32`,access:`read_write`}],body:`resolution[resolutionOffset] = 0u;`}));let I=p!==`binned`&&!this.usesChunkedExact?this.getIndexNodes(e,t,O[0]):void 0;I&&P.push(...I.nodes);let L=n.mask?this.getMaskedWeights(e,n.mask,P):n.weights,R=n.bandwidthRule?C.bandwidth??b(e,`${t}-bandwidth-state`,`float32`,1):void 0;R&&P.push(...We(e,{id:t,props:{...n,weights:L},kernel:r,bandwidthState:R,populationCount:C.bandwidthPopulationCount,studyWindow:D,edgeCorrection:o,forceChunkScratch:this.usesChunkedExact}));let z=R?[{name:`bandwidthState`,view:R,type:`f32`,access:`read`}]:[],B=R?`bandwidthState[bandwidthStateOffset]`:`params[paramsOffset + 4u]`,ne=o===`diggle`&&(u===`probability`||!!C.weightSum),V=u===`probability`||!!C.weightSum,H=this.usesChunkedExact||l(e,n.positions.length),U=d(e,`${t}-point-weights`,n.positions,`float32`,!H),W=ne?d(e,`${t}-raw-weights`,n.positions,`float32`,!H):U,G=C.status?.invalidCount?d(e,`${t}-excluded`,n.positions,`uint32`,!H):void 0,re=A(U),ie=A(W),ae=G?A(G):void 0,K=me(y),oe=o!==`none`,se=L?A(L):void 0,ce=0;for(let[a,s]of O.entries()){let c=ce;if(ce+=s.length,s.length===0)continue;let l=[...D?[te(D)]:[],{name:`positions`,view:s,type:`f32`,access:`read`},...se?[{name:`inputWeights`,view:se[a],type:`f32`,access:`read`}]:[],{name:`params`,view:n.parameters,type:`f32`,access:`read`},...z,{name:`pointWeights`,view:re[H?a:0],type:`f32`,access:`read_write`},...ne?[{name:`rawWeights`,view:ie[H?a:0],type:`f32`,access:`read_write`}]:[],...G?[{name:`excluded`,view:ae[H?a:0],type:`u32`,access:`read_write`}]:[]];P.push(i(e,{id:`${t}-point-weights${O.length===1?``:`-${a}`}`,operation:$,variant:`point-weights-${o}`,bindings:l,invocationCount:s.length,runtimeConstants:{ROW_START:H?0:c},declarations:`${K}
${Y}${_e}${x}
${D?Oe(D,o===`diggle`?r:void 0):o===`diggle`?Ee(r):``}`,body:`let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let bandwidth = ${B};
  let windowMin = vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]) - gridStart;
  let windowMax = vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]) - gridStart;
  let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let weight = ${se?`inputWeights[inputWeightsOffset + index]`:`1.0`};
  var included = isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(position >= DOMAIN_MIN) && all(position <= DOMAIN_MAX) &&
    isFiniteValue(weight) && weight >= 0.0;
  let relative = position - gridStart;
  ${D?`included = included && isInsideStudyWindow(position);`:oe?`included = included && isInsideDensityRectangle(position, vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]), vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]));`:``}
  var corrected = select(0.0, weight, included);
  ${W===U?``:`rawWeights[rawWeightsOffset + ROW_START + index] = corrected;`}
  ${o===`diggle`?`if (included) {
    let mass = ${D?`getStudyWindowKernelMass(position, bandwidth)`:`getWindowMass(relative, windowMin, windowMax, bandwidth)`};
    corrected = select(0.0, weight / mass, mass > 1e-6);
  }`:``}
  pointWeights[pointWeightsOffset + ROW_START + index] = corrected;
  ${G?`excluded[excludedOffset + ROW_START + index] = select(1u, 0u, included);`:``}`}))}let q=V?C.weightSum??b(e,`${t}-weight-sum-scratch`,`float32`,1):void 0;if(q&&P.push(...s(e,`${t}-weight-sum`,W,q)),G&&C.status?.invalidCount&&P.push(...c(e,`${t}-invalid-count`,G,C.status.invalidCount)),this.usesChunkedExact){let n=b(e,`${t}-chunk-totals`,`float32`,this.cellCount),r=ee(e,{id:`${t}-chunk-totals-clear`,operation:$,view:n,type:`f32`,value:`0.0`});P.push(r);let i=r.id;for(let[r,a]of O.entries()){if(a.length===0)continue;let o=`${t}-exact-chunk-${r}`,s=this.getIndexNodes(e,o,a);P.push(...s.nodes.map(e=>({...e,dependsOn:[...e.dependsOn??[],i]})));let c=this.getGatherNode(e,{chunkId:o,positions:a,exactIndex:s,values:n,pointWeights:re[r],bandwidthBindings:z,bandwidthExpression:B});P.push(c),i=c.id}P.push(this.getChunkFinishNode(e,{accumulated:n,values:C.values,bandwidthBindings:z,bandwidthExpression:B,weightSum:q,studyWindow:D}))}let J=p===`exact`?void 0:Re(e,{id:t,positions:n.positions,parameters:n.parameters,pointWeights:U,studyWindow:D,bandwidthBindings:z,bandwidthExpression:B,weightSum:q,values:C.values,width:j,height:M,padding:this.binnedPadding,insufficientPadding:C.status?.insufficientPadding,bandwidthBelowThreeCells:C.status?.bandwidthBelowThreeCells,edgeCorrection:o,normalization:u,autoGate:p===`auto`});if(J&&P.push(...J.planNodes),I){let i=D?b(e,`${t}-gathered`,`float32`,this.cellCount):void 0;P.push(this.getGatherNode(e,{positions:O[0],exactIndex:I,gathered:i,values:C.values,pointWeights:re[0],bandwidthBindings:z,bandwidthExpression:B,weightSum:q,gate:J?.exactGate})),D&&i&&P.push(F(e,{id:`${t}-polygon-finish`,operation:$,variant:`polygon-finish-${r}-${o}-${u}`,bindings:[{name:`gathered`,view:i,type:`f32`,access:`read`},{name:`params`,view:n.parameters,type:`f32`,access:`read`},...z,te(D),...u===`probability`&&q?[{name:`weightSum`,view:q,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:C.values,type:`f32`,access:`read_write`}],invocationCount:this.cellCount,workgroupSize:64,...J?.exactGate,declarations:`${Y}${_e}${x}${Oe(D,o===`uniform`?r:void 0)}`,body:`let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let cellSize = (gridEnd - gridStart) / vec2f(${j}.0, ${M}.0);
  let center = gridStart + (vec2f(f32(index % ${j}u), f32(index / ${j}u)) + vec2f(0.5)) * cellSize;
  let bandwidth = ${B};
  let total = gathered[gatheredOffset + index];
  let valid = isFiniteValue(total) && isStudyWindowUsable();
  ${De(o,u,!0)}`}))}return J&&P.push(...J.bodyNodes),P.push(...N.publishNodes),P}getMaskedWeights(e,t,n){let{id:r,props:a}=this,o=d(e,`${r}-masked-weights`,t,`float32`),s=A(o),c=a.weights?A(a.weights):void 0;for(let[a,o]of A(t).entries())o.length!==0&&n.push(i(e,{id:`${r}-mask-weights-${a}`,operation:$,variant:`mask-weights`,invocationCount:o.length,bindings:[{name:`rowMask`,view:o,type:`u32`,access:`read`},...c?[{name:`inputWeights`,view:c[a],type:`u32`,access:`read`}]:[],{name:`maskedWeights`,view:s[a],type:`u32`,access:`read_write`}],body:`let weightBits = ${c?`inputWeights[inputWeightsOffset + index]`:`0x3f800000u`};
  maskedWeights[maskedWeightsOffset + index] = select(0x7fc00000u, weightBits, rowMask[rowMaskOffset + index] != 0u);`}));return o}getGatherNode(e,t){let{id:n,props:r,cellCount:a,kernel:o}=this,s=t.gathered||t.chunkId?`none`:this.edgeCorrection,c=t.gathered||t.chunkId?`intensity`:this.normalization,{grid:l,indexGridSize:u,indexBounds:d}=r,{width:f,height:p}=l,{pointWeights:m,bandwidthBindings:h,bandwidthExpression:g,weightSum:_,gate:v}=t,{cellOffsets:y,sortedIds:b}=t.exactIndex,S=me(d),C=[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`pointWeights`,view:m,type:`f32`,access:`read`},{name:`params`,view:r.parameters,type:`f32`,access:`read`},...h,{name:`cellOffsets`,view:y,type:`u32`,access:`read`},{name:`sortedIds`,view:b,type:`u32`,access:`read`},...c===`probability`&&_?[{name:`weightSum`,view:_,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:t.gathered??t.values,type:`f32`,access:`read_write`}],w=o===`gaussian`?5:1,T={id:`${t.chunkId??n}-gather`,operation:$,variant:t.chunkId?`chunk-gather-${o}`:`gather-${o}-${s}-${c}`,bindings:C,invocationCount:a,workgroupSize:64,...v,declarations:`const WIDTH: u32 = ${f}u;
const HEIGHT: u32 = ${p}u;
const INDEX_WIDTH: u32 = ${u[0]}u;
const INDEX_HEIGHT: u32 = ${u[1]}u;
const SUPPORT_FACTOR: f32 = ${I(w)};
const MAXIMUM_SUPPORT_RADIUS: f32 = ${I(Xe)};
${S}
${Y}${_e}${x}
${Ze}
${G}
${Te(o)}
${s===`none`?``:Ee(o)}`,body:`let column = index % WIDTH;
  let rasterRow = index / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let bandwidth = ${g};
  let windowMin = vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]) - gridStart;
  let windowMax = vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]) - gridStart;
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let cellOffset = (vec2f(f32(column), f32(rasterRow)) + vec2f(0.5)) * cellSize;
  let center = gridStart + cellOffset;
  let radius = SUPPORT_FACTOR * bandwidth;
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) &&
    isFiniteValue(bandwidth) && bandwidth > 0.0 && radius < MAXIMUM_SUPPORT_RADIUS &&
    all(gridEnd != gridStart);
  var total = 0.0;
  if (valid) {
    // The index's first exclusive offset is zero. The storage load prevents reassociation.
    let runtimeZero = cellOffsets[cellOffsetsOffset];
    let supportSquared = radius * radius;
    let expandedRadius = roundDensityEndpointOut(radius, true);
    let queryMin = getDensityQueryEdge(gridStart, cellOffset - vec2f(expandedRadius), false);
    let queryMax = getDensityQueryEdge(gridStart, cellOffset + vec2f(expandedRadius), true);
    if (all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX)) {
      ${he()}
      ${ae(`let pointWeight = pointWeights[pointWeightsOffset + sample];
        if (!(pointWeight > 0.0)) {
          continue;
        }
        let position = vec2f(positions[positionsOffset + 2u * sample], positions[positionsOffset + 2u * sample + 1u]);
        // Keep the local difference before subtracting the cell offset.
        let localPosition = vec2f(
          getRoundedDifference(position.x, gridStart.x, runtimeZero),
          getRoundedDifference(position.y, gridStart.y, runtimeZero)
        );
        let delta = localPosition - cellOffset;
        let distanceSquared = dot(delta, delta);
        if (!(distanceSquared < supportSquared)) {
          continue;
        }
        total += pointWeight * getKernelValue(distanceSquared, bandwidth);`)}
    }
  }
  ${t.chunkId?`valuesOut[valuesOutOffset + index] += total;`:De(s,c)}`};return t.chunkId?i(e,T):F(e,T)}getChunkFinishNode(e,t){let{id:n,props:r,kernel:i,edgeCorrection:a,normalization:o}=this,{width:s,height:c}=r.grid,{studyWindow:l,weightSum:u,bandwidthBindings:d,bandwidthExpression:f}=t,p=i===`gaussian`?5:1;return F(e,{id:`${n}-chunk-finish`,operation:$,variant:`chunk-finish-${i}-${a}-${o}`,invocationCount:this.cellCount,workgroupSize:64,bindings:[{name:`accumulated`,view:t.accumulated,type:`f32`,access:`read`},{name:`params`,view:r.parameters,type:`f32`,access:`read`},...d,...l?[te(l)]:[],...o===`probability`&&u?[{name:`weightSum`,view:u,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:t.values,type:`f32`,access:`read_write`}],declarations:`${Y}${_e}${x}
${l?Oe(l,a===`uniform`?i:void 0):a===`uniform`?Ee(i):``}`,body:`let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let bandwidth = ${f};
  let windowMin = vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]) - gridStart;
  let windowMax = vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]) - gridStart;
  let cellSize = (gridEnd - gridStart) / vec2f(${s}.0, ${c}.0);
  let cellOffset = (vec2f(f32(index % ${s}u), f32(index / ${s}u)) + vec2f(0.5)) * cellSize;
  let center = gridStart + cellOffset;
  let radius = ${I(p)} * bandwidth;
  let total = accumulated[accumulatedOffset + index];
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) &&
    isFiniteValue(bandwidth) && bandwidth > 0.0 &&
    radius < ${I(Xe)} &&
    all(gridEnd != gridStart)${l?` && isFiniteValue(total) && isStudyWindowUsable()`:``};
  ${De(a,o,!!l)}`})}};export{Te as a,me as c,tt as i,he as l,at as n,Ee as o,Je as r,Y as s,Ze as t,ge as u};