import{o as e,s as t,t as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as i,n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-reduction-3lRYdrui.js";import{t as c}from"./gpu-sort-DJW-ayr2.js";import{p as l}from"./raster-band-utils-CSuUYOxG.js";import{C as u,N as d,O as f,T as p,_ as m,v as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as _}from"./raster-grid-004g_EJ0.js";import{n as v}from"./sorted-segment-sums-CXGMYNg_.js";import{r as y}from"./terrain-flow-tracing-Cf_CPa6a.js";import{a as b,c as x,l as S,n as C,o as w,r as T,t as E,u as D}from"./terrain-processing-utils-CjmoxC_q.js";import{n as O}from"./dense-solve-wgsl-TACaV1qx.js";import{t as k}from"./binary-search-wgsl-KqEjkes6.js";import{a as A,t as j}from"./wgsl-common-BKrfDSni.js";import{t as M}from"./crs-identifier-Dtoa_xyB.js";import{f as N,r as P}from"./normalize-DwNgFnKZ.js";import{a as F,n as ee}from"./raster-grid-metadata-DO6MhI3g.js";import{n as te,r as I}from"./analysis-validation-error-CvcPbFHS.js";import{n as ne}from"./define-run-CmSjKmXo.js";import{c as L}from"./pointer-overlay-BrluZLp7.js";import{c as R,o as z,r as re}from"./text-fVlFSh6m.js";import{Ft as B}from"./entry-preview-BpX85BBF.js";import{f as V,o as ie}from"./terrain-Dz9o1NHX.js";var H=`
const COLUMN_SHIFT: u32 = 0u;
const ROW_SHIFT: u32 = 1u;
const INTERCEPT: u32 = 2u;
const COLUMN_TILT: u32 = 3u;
const ROW_TILT: u32 = 4u;
const USABLE: u32 = 5u;
const ITERATIONS: u32 = 6u;
const CONVERGED: u32 = 7u;
const BEST_SCORE: u32 = 8u;
const WORST_SCORE: u32 = 9u;
const SETTING: u32 = 10u;
const MAP_00: u32 = 11u;
const MAP_01: u32 = 12u;
const MAP_10: u32 = 13u;
const MAP_11: u32 = 14u;

fn getStateFloat(word: u32) -> f32 { return bitcast<f32>(state[stateOffset + word]); }
fn mapAffine(vector: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    dot(vec2<f32>(getStateFloat(MAP_00), getStateFloat(MAP_01)), vector),
    dot(vec2<f32>(getStateFloat(MAP_10), getStateFloat(MAP_11)), vector)
  );
}
fn getPullShift() -> vec2<f32> {
  return vec2<f32>(getStateFloat(COLUMN_SHIFT), getStateFloat(ROW_SHIFT));
}
`,U=`
override GRID_WIDTH: u32;
fn getCellCoordinates(cell: u32) -> vec2<u32> {
  return vec2<u32>(cell % GRID_WIDTH, cell / GRID_WIDTH);
}
`,W=`
${U}
override GRID_HEIGHT: u32;
fn getRasterCenter() -> vec2<f32> {
  return 0.5 * vec2<f32>(f32(GRID_WIDTH - 1u), f32(GRID_HEIGHT - 1u));
}
`,G=`
fn hasNuthKaabConverged(iterationCount: u32, stepLength: f32, tolerance: f32) -> bool {
  return iterationCount >= 3u && stepLength < tolerance;
}
`,K=`
// Split shift from cell coordinates before converting to integers. A small subpixel
// fraction survives at the far edge of a large raster. Zero-weight taps need no data.
fn sampleMoving(cell: u32, pullShift: vec2<f32>) -> f32 {
  let wholeShift = floor(pullShift);
  let fraction = pullShift - wholeShift;
  let low = vec2<i32>(getCellCoordinates(cell)) + vec2<i32>(wholeShift);
  let high = low + vec2<i32>(i32(fraction.x > 0.0), i32(fraction.y > 0.0));
  if (any(low < vec2<i32>(0)) || any(high >= vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) {
    return getNaN();
  }
  let lowIndex = u32(low.y) * GRID_WIDTH + u32(low.x);
  let highIndex = u32(high.y) * GRID_WIDTH + u32(high.x);
  let upperLeft = moving[movingOffset + lowIndex];
  let upperRight = moving[movingOffset + u32(low.y) * GRID_WIDTH + u32(high.x)];
  let lowerLeft = moving[movingOffset + u32(high.y) * GRID_WIDTH + u32(low.x)];
  let lowerRight = moving[movingOffset + highIndex];
  if (!isFiniteValue(upperLeft) || !isFiniteValue(upperRight) ||
      !isFiniteValue(lowerLeft) || !isFiniteValue(lowerRight)) {
    return getNaN();
  }
  if (all(fraction == vec2<f32>(0.0))) { return upperLeft; }
  return mix(mix(upperLeft, upperRight, fraction.x), mix(lowerLeft, lowerRight, fraction.x), fraction.y);
}
`,ae=`
// np.gradient convention on the reference DEM: central differences in the interior and
// first-order one-sided differences at the outer edge. A missing stencil value excludes the cell.
fn getReferenceGradient(cell: u32) -> vec2<f32> {
  let position = getCellCoordinates(cell);
  let left = u32(position.x > 0u);
  let right = u32(position.x + 1u < GRID_WIDTH);
  let above = u32(position.y > 0u);
  let below = u32(position.y + 1u < GRID_HEIGHT);
  let west = reference[referenceOffset + cell - left];
  let east = reference[referenceOffset + cell + right];
  let north = reference[referenceOffset + cell - above * GRID_WIDTH];
  let south = reference[referenceOffset + cell + below * GRID_WIDTH];
  if (!isFiniteValue(west) || !isFiniteValue(east) || !isFiniteValue(north) || !isFiniteValue(south)) {
    return vec2<f32>(getNaN());
  }
  return vec2<f32>((east - west) / f32(left + right), (south - north) / f32(above + below));
}
`,q=`
override CELL_COUNT: u32;
fn storeMoments(cell: u32, predictors: vec2<f32>, value: f32) {
  let base = momentsOffset + cell;
  let valid = all(vec2<bool>(isFiniteValue(predictors.x), isFiniteValue(predictors.y))) &&
              isFiniteValue(value);
  let first = select(0.0, predictors.x, valid);
  let second = select(0.0, predictors.y, valid);
  let response = select(0.0, value, valid);
  moments[base] = f32(valid);
  moments[base + CELL_COUNT] = first;
  moments[base + 2u * CELL_COUNT] = second;
  moments[base + 3u * CELL_COUNT] = first * first;
  moments[base + 4u * CELL_COUNT] = first * second;
  moments[base + 5u * CELL_COUNT] = second * second;
  moments[base + 6u * CELL_COUNT] = response;
  moments[base + 7u * CELL_COUNT] = first * response;
  moments[base + 8u * CELL_COUNT] = second * response;
}
`,J=`
${O(3)}
fn solveFit() -> vec3<f32> {
  let count = totals[totalsOffset];
  if (count < 3.0) { return vec3<f32>(getNaN()); }
  var matrix = array<f32, 9>(
    1.0, 0.0, 0.0,
    totals[totalsOffset + 1u] / count, totals[totalsOffset + 3u] / count, 0.0,
    totals[totalsOffset + 2u] / count, totals[totalsOffset + 4u] / count, totals[totalsOffset + 5u] / count
  );
  var response = array<f32, 3>(
    totals[totalsOffset + 6u] / count, totals[totalsOffset + 7u] / count, totals[totalsOffset + 8u] / count
  );
  var factorization = factorDenseCholesky_3(&matrix, 3u, true, 1e-6);
  if (factorization.status != 0u) { return vec3<f32>(getNaN()); }
  if (!solveDenseCholesky_3(&matrix, &factorization, &response)) { return vec3<f32>(getNaN()); }
  return vec3<f32>(response[0], response[1], response[2]);
}
`,oe=`
fn getMedianMidpoint(lower: f32, upper: f32) -> f32 {
  // Compare words so that opposite signed zeros still use the original averaging rule.
  if (bitcast<u32>(lower) == bitcast<u32>(upper)) { return lower; }
  let sameSign = (lower > 0.0 && upper > 0.0) || (lower < 0.0 && upper < 0.0);
  let largerWord = bitcast<u32>(max(abs(lower), abs(upper)));
  // Overflow can only occur if the larger finite magnitude is at least 2^127. In
  // that binade each word is 2^104 apart. Rounding reaches infinity at half a step
  // below 2^128, so measure the gap to that point without adding the endpoints.
  if (sameSign && largerWord >= 0x7f000000u && largerWord < 0x7f800000u) {
    let gap = (f32(0x7f800000u - largerWord) - 0.5) * 0x1p104;
    if (min(abs(lower), abs(upper)) >= gap) {
      // Metal reassociated half-scaled addition into the overflowing sum.
      return lower + (upper - lower) * 0.5;
    }
  }
  return (lower + upper) * 0.5;
}
`,Y={minimum:.03125,maximum:4,defaultValue:.5},se={minimum:Math.fround(1e-6),maximum:1,defaultValue:.001},X=65536,Z=[`validity`,`converged`,`iterationCount`,`iterationLimitReached`,`complete`,`approximation`];function ce(e){if(!e)return!1;let t=M(e);if([`EPSG:4326`,`OGC:CRS84`,`OGC:CRS84h`,`OGC:CRS83`,`OGC:CRS27`].includes(t))return!0;try{let{kind:t}=P(e);return t===`geographic`||t===`geocentric`}catch(e){if(!(e instanceof N))throw e;return!1}}function le(e,t){if(!t)return;let{authority:n,wellKnownText:r,projectionJson:i}=t,a=i?.type,o=i?.coordinate_system,s=o&&typeof o==`object`&&`subtype`in o&&o.subtype===`ellipsoidal`,c=i?.id,l=c&&typeof c==`object`&&`authority`in c&&typeof c.authority==`string`&&`code`in c&&(typeof c.code==`string`||typeof c.code==`number`)?`${c.authority}:${c.code}`:void 0;I(e,!ce(n)&&!ce(l)&&a!==`GeographicCRS`&&a!==`DerivedGeographicCRS`&&a!==`GeodeticCRS`&&!s&&!/^\s*(?:GEOGCS|GEOGCRS|GEODCRS|GEOGRAPHICCRS|GEODETICCRS|GEOCCS)\s*[[(]/i.test(r??``)&&!ce(r),`grid.coordinateReferenceSystem with nuth-kaab must use a projected planar grid`)}var Q=`GPUTerrainDEMCoregistration`,$=256,ue=3,de=5,fe=de**2,pe=`
override CELL_COUNT: u32;
${k(`sortedKeys`)}
${j}
${oe}
fn getRankedMedian(count: u32) -> f32 {
  if (count == 0u) { return getNaN(); }
  let lower = decodeOrderedKey(sortedKeys[sortedKeysOffset + (count - 1u) / 2u]);
  let upper = decodeOrderedKey(sortedKeys[sortedKeysOffset + count / 2u]);
  return getMedianMidpoint(lower, upper);
}
`;function me(e){let t=Math.ceil(Math.log2(e)),n=2**t;return n<=$?[[n,n]]:[...Array.from({length:1+t*(t+1)/2},()=>[n,$]),[e,$]]}function he(e){let t=[];do t.push([e,$]),e=Math.ceil(e/$);while(e>1);return t.push([1]),t}function ge(e,t){let n=me(e).length,r=he(e).length*9;switch(t.model){case`horizontal`:return 1032+fe*(4+2*n);case`nuth-kaab`:return 1030+(t.maximumIterations??10)*(4+n+r);case`tilt`:return 1033+r+ue*he(e).length}}function _e(e,t){let[n,r,,i,a]=e.affine;if(!t)return[n,r,i,a];let o=n*a-r*i;return[a/o,-i/o,-r/o,n/o]}function ve(e){return e.type===`compute`&&!e.condition}function ye(e,t,n,r){if(!n)e.push(...t);else for(let[i,a]of t.entries()){let{condition:t,extraResources:o}=n.getGate(r+i);e.push({...a,condition:t,resources:[...a.resources??[],...o]})}}function be(e,t,n,r,a){let o=i(e,`${t}-keys`,`uint32`,n),s=i(e,`${t}-rows`,`uint32`,n),l=i(e,`${t}-sorted-keys`,`uint32`,n),u=i(e,`${t}-sorted-rows`,`uint32`,n);return{keys:o,rows:s,sortedKeys:l,median:i(e,`${t}-median`,`float32`,1),addSort:i=>{let d=new c({id:i,keys:o,values:s,outputKeys:l,outputValues:u,algorithm:`bitonic`}).getCommandNodes(e);I(t,d.length===me(n).length&&d.every(ve),`registration sort must match the packed bitonic dispatch schedule`),ye(r,d,a,2)}}}function xe(e,t,n,r,a,o=0){let c=i(e,`${t}-moments`,`float32`,n*9),l=i(e,`${t}-totals`,`float32`,9);return{moments:c,totals:l,addReductions:(i,u=l)=>{for(let l=0;l<u.length;l++){let d=new s({id:`${i}-${l}`,input:e.createDataView(c.buffer,{format:`float32`,length:n,byteOffset:l*n*4}),output:e.createDataView(u.buffer,{format:`float32`,length:1,byteOffset:l*4}),operation:`sum`}).getCommandNodes(e);I(t,d.length===he(n).length&&d.every(ve),`registration reduction must match the packed 256-row hierarchy and finalizer`),ye(r,d,a,o)}}}}function Se(e){let{graph:t,id:n,nodes:r,addKernel:a,grid:o,reference:s,moving:c,stableMask:l,state:u,readSetting:d}=e,f=s.length,p=i(t,`${n}-common-support`,`uint32`,f),m=i(t,`${n}-residuals`,`float32`,f),h=be(t,n,f,r),g=`
fn getSearchShift(candidate: u32) -> vec2<f32> {
  let offset = vec2<i32>(i32(candidate % ${de}u), i32(candidate / ${de}u)) -
    vec2<i32>(2);
  return vec2<f32>(offset) * ${d};
}
`,_=E+W+H+K+g,v={GRID_WIDTH:o.width,GRID_HEIGHT:o.height};a({id:`${n}-common-support`,invocationCount:f,constants:v,declarations:_,bindings:[x(`reference`,s),x(`moving`,c),x(`stable`,l),x(`state`,u),x(`support`,p,`read_write`)],body:`
let base = reference[referenceOffset + index];
var usable = state[stateOffset + USABLE] != 0u && stable[stableOffset + index] != 0u && isFiniteValue(base);
if (usable) {
  for (var candidate = 0u; candidate < ${fe}u; candidate++) {
    if (!isFiniteValue(sampleMoving(index, getSearchShift(candidate)) - base)) {
      usable = false;
      break;
    }
  }
}
support[supportOffset + index] = u32(usable);
`});for(let e=0;e<fe;e++){let t=`${n}-candidate-${e}`;a({id:`${t}-residual-rank`,invocationCount:f,constants:{...v,CANDIDATE:e},declarations:_+A+`override CANDIDATE: u32;`,bindings:[x(`reference`,s),x(`moving`,c),x(`state`,u),x(`support`,p),x(`keys`,h.keys,`read_write`),x(`rows`,h.rows,`read_write`),x(`residuals`,m,`read_write`)],body:`
var residual = getNaN();
if (support[supportOffset + index] != 0u) {
  residual = sampleMoving(index, getSearchShift(CANDIDATE)) - reference[referenceOffset + index];
}
residuals[residualsOffset + index] = residual;
keys[keysOffset + index] = select(0xffffffffu, getOrderedKey(residual), isFiniteValue(residual));
rows[rowsOffset + index] = index;
`}),h.addSort(`${t}-residual-sort`),Ce(a,`${t}-median`,f,h.sortedKeys,h.median),a({id:`${t}-deviation-rank`,invocationCount:f,declarations:E+A,bindings:[x(`median`,h.median),x(`residuals`,m),x(`keys`,h.keys,`read_write`),x(`rows`,h.rows,`read_write`)],body:`
let residual = residuals[residualsOffset + index];
let deviation = abs(residual - median[medianOffset]);
let deviationKey = getOrderedKey(select(infinity(), deviation, isFiniteValue(deviation)));
keys[keysOffset + index] = select(0xffffffffu, deviationKey, isFiniteValue(residual));
rows[rowsOffset + index] = index;
`}),h.addSort(`${t}-deviation-sort`),a({id:`${t}-compare`,invocationCount:1,constants:{CELL_COUNT:f,CANDIDATE:e},declarations:E+H+pe+g+`override CANDIDATE: u32;`,bindings:[x(`sortedKeys`,h.sortedKeys),x(`state`,u,`read_write`)],body:`
let count = lowerBoundSortedKeys(0u, CELL_COUNT, 0xffffffffu);
if (count < 3u) { return; }
// NMAD's positive scale is constant for all candidates, so compare the raw MAD.
let score = getRankedMedian(count);
if (!isFiniteValue(score)) { return; }
let previous = getStateFloat(BEST_SCORE);
let shift = getSearchShift(CANDIDATE);
state[stateOffset + WORST_SCORE] = bitcast<u32>(max(getStateFloat(WORST_SCORE), score));
if (score < previous) {
  state[stateOffset + BEST_SCORE] = bitcast<u32>(score);
  state[stateOffset + COLUMN_SHIFT] = bitcast<u32>(shift.x);
  state[stateOffset + ROW_SHIFT] = bitcast<u32>(shift.y);
  state[stateOffset + CONVERGED] = 1u;
} else if (score == previous) {
  state[stateOffset + CONVERGED] = 0u;
}
`})}a({id:`${n}-finish-search`,invocationCount:1,declarations:E+H,bindings:[x(`state`,u,`read_write`)],body:`
let distinct = state[stateOffset + CONVERGED] != 0u;
let usable = distinct && isFiniteValue(getStateFloat(BEST_SCORE)) &&
  getStateFloat(BEST_SCORE) < getStateFloat(WORST_SCORE);
state[stateOffset + USABLE] = u32(usable);
state[stateOffset + CONVERGED] = u32(usable);
`})}function Ce(e,t,n,r,i,a){e({id:t,invocationCount:1,constants:{CELL_COUNT:n},declarations:E+pe,bindings:[x(`sortedKeys`,r),x(`median`,i,`read_write`)],body:`median[medianOffset] = getRankedMedian(lowerBoundSortedKeys(0u, CELL_COUNT, 0xffffffffu));`,...a?.getGate(1)})}function we(e,t,n){let{graph:r,id:a,nodes:o,addKernel:s,grid:c,reference:l,moving:u,stableMask:d,state:f,readSetting:p}=e,m=l.length,h=be(r,a,m,o,n),{moments:g,totals:_,addReductions:v}=xe(r,a,m,o,n,2+me(m).length),y=i(r,`${a}-residuals`,`float32`,m),b={GRID_WIDTH:c.width,GRID_HEIGHT:c.height},S=E+W+ae;for(let e=0;e<t;e++){let t=`${a}-iteration-${e}`;s({id:`${t}-rank`,invocationCount:m,constants:b,bindings:[x(`reference`,l),x(`moving`,u),x(`stable`,d),x(`state`,f),x(`keys`,h.keys,`read_write`),x(`rows`,h.rows,`read_write`),x(`residuals`,y,`read_write`)],declarations:S+H+K+A,body:`
var residual = getNaN();
if (stable[stableOffset + index] != 0u) {
  let slopeTangent = length(getReferenceGradient(index));
  if (isFiniteValue(slopeTangent) && slopeTangent > 1e-8) {
    residual = sampleMoving(index, getPullShift()) - reference[referenceOffset + index];
  }
}
residuals[residualsOffset + index] = residual;
keys[keysOffset + index] = select(0xffffffffu, getOrderedKey(residual), isFiniteValue(residual));
rows[rowsOffset + index] = index;
`,...n.getGate(0)}),h.addSort(`${t}-sort`),Ce(s,`${t}-median`,m,h.sortedKeys,h.median,n),s({id:`${t}-moments`,invocationCount:m,constants:{...b,CELL_COUNT:m},bindings:[x(`reference`,l),x(`median`,h.median),x(`residuals`,y),x(`moments`,g,`read_write`)],declarations:S+q,body:`
let residual = residuals[residualsOffset + index];
if (!isFiniteValue(residual)) {
  storeMoments(index, vec2<f32>(0.0), getNaN());
  return;
}
let gradient = getReferenceGradient(index);
let slopeTangent = length(gradient);
// The two component directions are the pixel-coordinate cosine/sine basis,
// up to orientation. The coefficient of a unit gradient measures pull-offset error.
storeMoments(index, gradient / slopeTangent, (residual - median[medianOffset]) / slopeTangent);
`,...n.getGate(0)}),v(`${t}-reduce`),s({id:`${t}-update`,invocationCount:1,constants:b,bindings:[x(`totals`,_),x(`median`,h.median),x(`state`,f,`read_write`),n.binding],declarations:E+H+W+J+G,body:`
if (state[stateOffset + USABLE] == 0u || state[stateOffset + CONVERGED] != 0u) { return; }
state[stateOffset + ITERATIONS] += 1u;
let fit = solveFit();
let correction = -fit.yz;
let shift = getPullShift() + correction;
if (!isFiniteValue(fit.x) || !isFiniteValue(shift.x) || !isFiniteValue(shift.y) ||
    any(abs(shift) >= vec2<f32>(f32(GRID_WIDTH), f32(GRID_HEIGHT)))) {
  state[stateOffset + USABLE] = 0u;
  ${n.disarmWGSL}
  return;
}
state[stateOffset + COLUMN_SHIFT] = bitcast<u32>(shift.x);
state[stateOffset + ROW_SHIFT] = bitcast<u32>(shift.y);
state[stateOffset + INTERCEPT] = bitcast<u32>(median[medianOffset]);
if (hasNuthKaabConverged(state[stateOffset + ITERATIONS], length(correction), ${p})) {
  state[stateOffset + CONVERGED] = 1u;
  ${n.disarmWGSL}
}
`})}}function Te(e){let{graph:t,id:n,nodes:r,addKernel:a,grid:o,reference:s,moving:c,stableMask:l,state:u}=e,d=s.length,{moments:f,totals:p,addReductions:m}=xe(t,n,d,r),h=i(t,`${n}-center-totals`,`float32`,ue),g={GRID_WIDTH:o.width,CELL_COUNT:d},_=E+U+`
fn getStableResidual(cell: u32) -> f32 {
  if (stable[stableOffset + cell] == 0u) { return getNaN(); }
  return moving[movingOffset + cell] - reference[referenceOffset + cell];
}
`,v=`
fn getStableCenter() -> vec2<f32> {
  let count = max(centerTotals[centerTotalsOffset], 1.0);
  return vec2<f32>(centerTotals[centerTotalsOffset + 1u], centerTotals[centerTotalsOffset + 2u]) / count;
}
`,y=[x(`reference`,s),x(`moving`,c),x(`stable`,l),x(`moments`,f,`read_write`)];a({id:`${n}-center-moments`,invocationCount:d,constants:g,bindings:y,declarations:_+`override CELL_COUNT: u32;`,body:`
let valid = isFiniteValue(getStableResidual(index));
let coordinates = vec2<f32>(getCellCoordinates(index));
moments[momentsOffset + index] = f32(valid);
moments[momentsOffset + CELL_COUNT + index] = select(0.0, coordinates.x, valid);
moments[momentsOffset + 2u * CELL_COUNT + index] = select(0.0, coordinates.y, valid);
`}),m(`${n}-reduce-center`,h),a({id:`${n}-moments`,invocationCount:d,constants:g,bindings:[...y,x(`centerTotals`,h)],declarations:_+v+q,body:`
let coordinates = vec2<f32>(getCellCoordinates(index)) - getStableCenter();
storeMoments(index, coordinates, getStableResidual(index));
`}),m(`${n}-reduce`),a({id:`${n}-solve-plane`,invocationCount:1,constants:{GRID_WIDTH:o.width,GRID_HEIGHT:o.height},bindings:[x(`totals`,p),x(`centerTotals`,h),x(`state`,u,`read_write`)],declarations:E+H+W+J+v,body:`
let plane = solveFit();
let slopes = mapAffine(plane.yz);
let intercept = plane.x + dot(getRasterCenter() - getStableCenter(), plane.yz);
let usable = isFiniteValue(intercept) && isFiniteValue(slopes.x) && isFiniteValue(slopes.y);
state[stateOffset + USABLE] = u32(usable);
state[stateOffset + CONVERGED] = u32(usable);
state[stateOffset + INTERCEPT] = bitcast<u32>(intercept);
state[stateOffset + COLUMN_TILT] = bitcast<u32>(plane.y);
state[stateOffset + ROW_TILT] = bitcast<u32>(plane.z);
`})}function Ee(n,a,o,s,c,l,u,d){let f=l.length,p=e=>{o.push(t(n,{...e,operation:Q}))},m=i(n,`${a}-state`,`uint32`,15),h=i(n,`${a}-aligned-residuals`,`float32`,f),g=c.model===`tilt`,_=c.model===`horizontal`,v=_?Y:se,y=c.model===`nuth-kaab`?c.maximumIterations??10:0,b=y>0?e(n,{id:`${a}-dispatch`,operation:Q,shapes:[[f],[1],...me(f),...he(f)]}):void 0,[S,C,w,T]=_e(s,g);p({id:`${a}-initialize`,invocationCount:1,constants:{MAP_FIRST_FIRST:Math.fround(S),MAP_FIRST_SECOND:Math.fround(C),MAP_SECOND_FIRST:Math.fround(w),MAP_SECOND_SECOND:Math.fround(T)},bindings:[x(`state`,m,`read_write`),...c.parameters?[x(`parameters`,c.parameters)]:[],...b?[b.binding]:[]],declarations:E+H+`
override MAP_FIRST_FIRST: f32;
override MAP_FIRST_SECOND: f32;
override MAP_SECOND_FIRST: f32;
override MAP_SECOND_SECOND: f32;
`,body:`
let setting = ${c.parameters?`parameters[parametersOffset]`:r(v.defaultValue)};
let usable = ${g?`true`:`isFiniteValue(setting) && setting >= ${r(v.minimum)} &&
      setting <= ${r(v.maximum)}`};
state[stateOffset + COLUMN_SHIFT] = 0u;
state[stateOffset + ROW_SHIFT] = 0u;
state[stateOffset + INTERCEPT] = 0u;
state[stateOffset + COLUMN_TILT] = 0u;
state[stateOffset + ROW_TILT] = 0u;
state[stateOffset + USABLE] = u32(usable);
state[stateOffset + ITERATIONS] = 0u;
state[stateOffset + CONVERGED] = 0u;
state[stateOffset + BEST_SCORE] = bitcast<u32>(infinity());
state[stateOffset + WORST_SCORE] = bitcast<u32>(-infinity());
state[stateOffset + SETTING] = bitcast<u32>(setting);
state[stateOffset + MAP_00] = bitcast<u32>(MAP_FIRST_FIRST);
state[stateOffset + MAP_01] = bitcast<u32>(MAP_FIRST_SECOND);
state[stateOffset + MAP_10] = bitcast<u32>(MAP_SECOND_FIRST);
state[stateOffset + MAP_11] = bitcast<u32>(MAP_SECOND_SECOND);
${b?`if (usable) { ${b.armWGSL} } else { ${b.disarmWGSL} }`:``}
`});let D={graph:n,id:a,nodes:o,addKernel:p,grid:s,reference:l,moving:u,stableMask:d,state:m,readSetting:`getStateFloat(SETTING)`};return _&&Se(D),b&&we(D,y,b),g&&Te(D),p({id:`${a}-apply-model`,invocationCount:f,constants:{GRID_WIDTH:s.width,GRID_HEIGHT:s.height},bindings:[x(`state`,m),x(`reference`,l),x(`moving`,u),x(`residuals`,h,`read_write`)],declarations:E+W+H+(g?``:K),body:`
var residual = getNaN();
if (state[stateOffset + USABLE] != 0u) {
  ${g?`
  let coordinates = vec2<f32>(getCellCoordinates(index)) - getRasterCenter();
  let plane = getStateFloat(INTERCEPT) + dot(coordinates,
    vec2<f32>(getStateFloat(COLUMN_TILT), getStateFloat(ROW_TILT)));
  residual = (moving[movingOffset + index] - reference[referenceOffset + index]) - plane;`:`residual = sampleMoving(index, getPullShift()) - reference[referenceOffset + index];`}
}
residuals[residualsOffset + index] = residual;
`}),{residuals:h,state:m,iterationMedian:y>0?n.createDataView(m.buffer,{format:`float32`,length:1,byteOffset:m.byteOffset+8}):void 0}}function De(e,n,r,a,o,s,c,l,u,d,f,p){let m=a.model===`tilt`,h=a.model===`horizontal`,g=i(e,`${n}-disposition`,`uint32`,2);r.push(t(e,{id:`${n}-transform`,operation:Q,invocationCount:1,declarations:E+H,bindings:[x(`state`,o),x(`fit`,s),x(`volume`,c),x(`validCount`,l),x(`transform`,u,`read_write`),x(`disposition`,g,`read_write`)],body:`
let hasDifferences = state[stateOffset + USABLE] != 0u && validCount[validCountOffset] > 0u;
let horizontal = ${m?`vec2<f32>(0.0)`:`-mapAffine(getPullShift())`};
let vertical = ${m||f?`-getStateFloat(INTERCEPT)`:`-fit[fitOffset]`};
let slopes = ${m?`-mapAffine(vec2<f32>(getStateFloat(COLUMN_TILT), getStateFloat(ROW_TILT)))`:`vec2<f32>(0.0)`};
let usable = hasDifferences && isFiniteValue(horizontal.x) && isFiniteValue(horizontal.y) && isFiniteValue(vertical);
let complete = usable && isFiniteValue(volume[volumeOffset]) && isFiniteValue(volume[volumeOffset + 1u]) &&
  isFiniteValue(volume[volumeOffset + 2u]) && state[stateOffset + CONVERGED] != 0u;
disposition[dispositionOffset] = u32(usable);
disposition[dispositionOffset + 1u] = u32(complete);
transform[transformOffset] = select(getNaN(), horizontal.x, usable);
transform[transformOffset + 1u] = select(getNaN(), horizontal.y, usable);
transform[transformOffset + 2u] = select(getNaN(), vertical, usable);
transform[transformOffset + 3u] = select(getNaN(), slopes.x, usable);
transform[transformOffset + 4u] = select(getNaN(), slopes.y, usable);
`}));let _={validity:`disposition[dispositionOffset]`,converged:`u32(usable && finished)`,iterationCount:`state[stateOffset + ITERATIONS]`,iterationLimitReached:`u32(usable && !finished && ${a.model===`nuth-kaab`})`,complete:`disposition[dispositionOffset + 1u]`,approximation:`u32(usable && ${h||p})`},v=Object.entries(_).flatMap(([e,t])=>{let n=d?.[e];return n?[{name:e,view:n,expression:t}]:[]});v.length!==0&&r.push(t(e,{id:`${n}-status`,operation:Q,invocationCount:1,declarations:H,bindings:[x(`state`,o),x(`disposition`,g),...v.map(({name:e,view:t})=>x(e,t,`read_write`))],body:`
let usable = disposition[dispositionOffset] != 0u;
let finished = state[stateOffset + CONVERGED] != 0u;
${v.map(({name:e,expression:t})=>`${e}[${e}Offset] = ${t};`).join(`
`)}
`}))}function Oe(e,t,n,r){u(e.device,t,r===`horizontal`?`registration sort plane`:`registration moment planes`,n*(r===`horizontal`?1:9)*4,`reduce grid size`)}var ke=92672,Ae=class{id;props;estimatedCommandNodeCount;constructor(e){let t=a(e,[`id`,`grid`,`cellSizeMode`,`reference`,`moving`,`validity`,`stableMask`,`differenceVariance`,`correlationLength`,`registration`,`output`]);this.id=t.id??`terrain-dem-coregistration`;let n=t.registration;I(this.id,n===void 0||typeof n==`object`&&!!n,`registration must be an options object or omitted`);let r=t.output&&a(t.output,[`fit`,`differences`,`validity`,`volume`,`transform`,`status`]),i=r?.status;I(this.id,i===void 0||typeof i==`object`&&!!i,`output.status must be a registration status object or omitted`);let s=Object.freeze({...t,grid:ee(t.grid),...n?{registration:a(n,[`model`,`parameters`,`maximumIterations`])}:{},output:i?Object.freeze({...r,status:o(this.id,i,Z)}):r});p(this.id,s,{reference:{required:!0,viewType:`data`,formats:[`float32`]},moving:{required:!0,viewType:`data`,formats:[`float32`]},validity:{required:!1,viewType:`data`,formats:[`uint32`]},stableMask:{required:!0,viewType:`data`,formats:[`uint32`]},differenceVariance:{required:!0,viewType:`data`,formats:[`float32`]},"output.fit":{required:!0,viewType:`data`,formats:[`float32`]},"output.differences":{required:!0,viewType:`data`,formats:[`float32`]},"output.validity":{required:!0,viewType:`data`,formats:[`uint32`]},"output.volume":{required:!0,viewType:`data`,formats:[`float32`]}});let c=F(this.id,s.grid);_(this.id,s.cellSizeMode),l(this.id,s.grid,s.cellSizeMode),d(this.id,`reference`,s.reference,c),d(this.id,`moving`,s.moving,c),d(this.id,`stableMask`,s.stableMask,c),d(this.id,`differenceVariance`,s.differenceVariance,c),d(this.id,`output.validity`,s.output.validity,c),D(this.id,s.validity,c),d(this.id,`output.fit`,s.output.fit,4),d(this.id,`output.differences`,s.output.differences,c*2),d(this.id,`output.volume`,s.output.volume,3),g(this.id,`correlationLength`,s.correlationLength??0,0),(s.correlationLength??0)>0&&f(this.id,`grid cell count with correlationLength > 0`,c,ke);let[u,v,,y,b]=s.grid.affine,x=Math.abs(u*b-v*y);I(this.id,x>0,`grid affine must have a nonzero determinant`);let C=s.registration,{fit:w,differences:E,validity:O,volume:k,transform:A,status:j}=s.output,M=Object.values(j??{}).filter(e=>e!=null);if(C){te(this.id,`registration.model`,C.model,[`horizontal`,`nuth-kaab`,`tilt`]),m(this.id,`grid.width with registration`,s.grid.width,2),m(this.id,`grid.height with registration`,s.grid.height,2),f(this.id,`grid cell count with registration`,c,X),I(this.id,C.model===`nuth-kaab`||C.maximumIterations===void 0,`registration.maximumIterations is supported only for nuth-kaab`),I(this.id,C.model!==`tilt`||C.parameters===void 0,`registration.parameters is supported only for horizontal or nuth-kaab`),I(this.id,C.model!==`nuth-kaab`||s.cellSizeMode!==`geographic`,`cellSizeMode with nuth-kaab must use a projected planar grid`),C.model===`nuth-kaab`&&le(this.id,s.grid.coordinateReferenceSystem),m(this.id,`registration.maximumIterations`,C.maximumIterations??10,0,32),p(this.id,s,{"output.transform":{required:!0,viewType:`data`,formats:[`float32`]},"registration.parameters":{required:!1,viewType:`data`,formats:[`float32`]},...Object.fromEntries(Z.map(e=>[`output.status.${e}`,{required:!1,viewType:`data`,formats:[`uint32`]}]))}),d(this.id,`output.transform`,A,5),C.parameters&&d(this.id,`registration.parameters`,C.parameters,1),j&&S(this.id,j);let e=_e(s.grid,C.model===`tilt`);if(I(this.id,e.every(e=>Number.isFinite(Math.fround(e)))&&Math.fround(e[0])*Math.fround(e[3])!==Math.fround(e[1])*Math.fround(e[2]),`grid.affine registration coefficients must be finite, nonsingular float32 values`),C.model!==`tilt`){let t=2*Y.maximum;I(this.id,[0,2].every(n=>Number.isFinite(Math.fround(Math.abs(Math.fround(e[n]))*Math.max(t,s.grid.width)+Math.abs(Math.fround(e[n+1]))*Math.max(t,s.grid.height)))),`grid.affine must map registration offsets to finite float32 coordinates`)}I(this.id,Math.fround(x)>0&&Number.isFinite(Math.fround(x)),`grid.affine cell area with registration must be positive and finite in float32`),this.estimatedCommandNodeCount=ge(c,C),h(this.id,this.estimatedCommandNodeCount)}else I(this.id,A===void 0,`output.transform requires registration`),I(this.id,j===void 0,`output.status requires registration`);T(this.id,[s.reference,s.moving,s.stableMask,s.differenceVariance,...s.validity?[s.validity]:[],...C?.parameters?[C.parameters]:[]],[w,E,O,k,...A?[A]:[],...M],[{reads:[...s.validity?[]:[s.reference,s.moving],s.stableMask],writes:[s.output.fit]},{reads:[...s.validity?[]:[s.reference,s.moving],s.stableMask,s.differenceVariance,s.output.fit],writes:[s.output.differences,s.output.validity]},{reads:[s.output.fit],writes:[s.output.volume]},...A?[{reads:[w,k],writes:[A]}]:[],...M.length?[{writes:M}]:[]]),this.props=s}getCommandNodes(e){let{id:a,props:o}=this,l=o.reference.length,{registration:d}=o,f=d?.model===`tilt`,{fit:p,differences:m,validity:h,volume:g,transform:_,status:S}=o.output;C(a,e,[o.reference,o.moving,o.stableMask,o.differenceVariance,...o.validity?[o.validity]:[],...d?.parameters?[d.parameters]:[],p,m,h,g,..._?[_]:[],...Object.values(S??{}).filter(e=>e!=null)]);let T=o.correlationLength??0,D=T===0?1:Math.ceil(l/256);u(e.device,a,`covariance partial plane`,l*D*4,`reduce grid size or use independent errors (correlationLength = 0)`),d&&Oe(e,a,l,d.model);let O=`GPUTerrainDEMCoregistration`,k=b(e,{id:`${a}-reference`,operation:O,values:o.reference,validity:o.validity}),A=b(e,{id:`${a}-moving`,operation:O,values:o.moving,validity:o.validity}),j=[...k.nodes,...A.nodes],M=d&&Ee(e,`${a}-registration`,j,o.grid,d,k.values,A.values,o.stableMask),N=M?.iterationMedian,P=M&&T>0?i(e,`${a}-covariance-overflow`,`uint32`,1):void 0;P&&j.push(n(e,{id:`${a}-clear-covariance-overflow`,operation:O,view:P,type:`u32`,value:`0u`}));let F=(o.cellSizeMode??`uniform`)===`uniform`,ee=i(e,`${a}-keys`,`uint32`,l),te=i(e,`${a}-cells`,`uint32`,l),I=i(e,`${a}-sorted-keys`,`uint32`,l),ne=i(e,`${a}-sorted-cells`,`uint32`,l),L=i(e,`${a}-usable`,`uint32`,l),R=i(e,`${a}-stable-covariance`,`float32`,l),z=i(e,`${a}-measurement-covariance`,`float32`,l),re=D===1?R:i(e,`${a}-stable-covariance-partials`,`float32`,l*D),B=D===1?z:i(e,`${a}-measurement-covariance-partials`,`float32`,l*D),V=D===1?void 0:i(e,`${a}-covariance-offsets`,`uint32`,l+1),ie=i(e,`${a}-usable-count`,`uint32`,1),H=i(e,`${a}-stable-total`,`float32`,1),U=i(e,`${a}-change-values`,`float32`,l),W=i(e,`${a}-area-values`,`float32`,l),G=i(e,`${a}-valid-count`,`uint32`,1),K=i(e,`${a}-change-total`,`float32`,1),ae=i(e,`${a}-area-total`,`float32`,1),q=i(e,`${a}-measurement-total`,`float32`,1),J=i(e,`${a}-standard-deviations`,`float32`,l),Y=[...M?[x(`alignedResiduals`,M.residuals)]:[x(`reference`,k.values),x(`moving`,A.values)],x(`stable`,o.stableMask)],se=`${y(o.grid.width,o.grid.height)}
${E}
${w(o.grid,o.cellSizeMode)}`,X=`${se}
fn residual(cell: u32) -> f32 { return ${M?`alignedResiduals[alignedResidualsOffset + cell]`:`moving[movingOffset + cell] - reference[referenceOffset + cell]`}; }
fn usable(cell: u32) -> bool { return stable[stableOffset + cell] != 0u && isFiniteValue(residual(cell)); }
fn correlation(first: u32, second: u32) -> f32 {
 ${T===0?`return select(0.0, 1.0, first == second);`:`return exp(-getGroundEdgeLength(first, second) / ${r(T)});`}
}`;j.push(t(e,{id:`${a}-standard-deviations`,operation:O,invocationCount:l,bindings:[x(`variance`,o.differenceVariance),x(`deviations`,J,`read_write`)],body:`deviations[deviationsOffset + index] = sqrt(variance[varianceOffset + index]);`}),t(e,{id:`${a}-usable`,operation:O,invocationCount:l,declarations:X,bindings:[...Y,x(`usableFlags`,L,`read_write`)],body:`usableFlags[usableFlagsOffset + index] = u32(usable(index));`}),t(e,{id:`${a}-covariance-tiles`,operation:O,invocationCount:l*D,declarations:X,bindings:[...Y,x(`variance`,o.differenceVariance),x(`deviations`,J),x(`stableRows`,re,`read_write`),x(`measurementRows`,B,`read_write`)],body:`let first = index / ${D}u;
var stableCovariance = 0.0; var measurementCovariance = 0.0;
let firstVariance = variance[varianceOffset + first];
let valid = isFiniteValue(residual(first)) && isFiniteValue(firstVariance) && firstVariance >= 0.0;
${T===0?`stableCovariance = f32(usable(first));
measurementCovariance = select(0.0, firstVariance, valid);`:`let begin = (index % ${D}u) * 256u;
for (var local = 0u; local < 256u; local++) {
 let second = begin + local; if (second >= ${l}u) { break; }
 let secondVariance = variance[varianceOffset + second];
 let weight = correlation(first, second);
 if (usable(first) && usable(second)) { stableCovariance += weight; }
 if (valid && isFiniteValue(residual(second)) && isFiniteValue(secondVariance) && secondVariance >= 0.0) { measurementCovariance += deviations[deviationsOffset + first] * deviations[deviationsOffset + second] * weight; }
}`}
stableRows[stableRowsOffset + index] = stableCovariance;
measurementRows[measurementRowsOffset + index] = measurementCovariance;`}),...V?[t(e,{id:`${a}-covariance-offsets`,operation:O,invocationCount:l+1,bindings:[x(`offsets`,V,`read_write`)],body:`offsets[offsetsOffset + index] = index * ${D}u;`}),v(e,{id:`${a}-stable-covariance-rows`,operation:O,segmentCount:l,input:re,segmentOffsets:V,output:R}),v(e,{id:`${a}-measurement-covariance-rows`,operation:O,segmentCount:l,input:B,segmentOffsets:V,output:z})]:[],...new s({id:`${a}-usable-sum`,input:L,output:ie,operation:`sum`}).getCommandNodes(e),...new s({id:`${a}-stable-sum`,input:R,output:H,operation:`sum`}).getCommandNodes(e));for(let n of[!1,!0])j.push(t(e,{id:`${a}-${n?`deviation`:`bias`}-rank`,operation:O,invocationCount:l,declarations:X,bindings:[...Y,...n?[x(`fit`,o.output.fit)]:[],x(`keys`,ee,`read_write`),x(`cells`,te,`read_write`)],body:`let value = ${n?`abs(residual(index) - fit[fitOffset])`:`residual(index)`};
let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
keys[keysOffset + index] = select(0xffffffffu, select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u), usable(index));
cells[cellsOffset + index] = index;`}),...new c({id:`${a}-${n?`deviation`:`bias`}-sort`,keys:ee,values:te,outputKeys:I,outputValues:ne}).getCommandNodes(e),t(e,{id:`${a}-${n?`deviation`:`bias`}-median`,operation:O,invocationCount:1,declarations:`${X}\n${oe}`,bindings:[...Y,x(`order`,ne),x(`usableCount`,ie),x(`stableTotal`,H),x(`fit`,o.output.fit,`read_write`)],body:`let sampleCount = usableCount[usableCountOffset]; let covariance = stableTotal[stableTotalOffset];
let samples = f32(sampleCount);
var median = getNaN();
if (sampleCount > 0u) {
 let lower = residual(order[orderOffset + (sampleCount - 1u) / 2u]);
 let upper = residual(order[orderOffset + sampleCount / 2u]);
 median = ${n?`getMedianMidpoint(abs(lower - fit[fitOffset]), abs(upper - fit[fitOffset]))`:`getMedianMidpoint(lower, upper)`};
}
${n?`let deviation = median * 1.4826022;
fit[fitOffset + 1u] = deviation;
fit[fitOffset + 3u] = ${f?`getNaN()`:`select(getNaN(), 1.2533141 * deviation * sqrt(covariance) / max(samples, 1.0), samples >= 2.0)`};`:`fit[fitOffset] = median; fit[fitOffset + 1u] = getNaN(); fit[fitOffset + 2u] = samples; fit[fitOffset + 3u] = getNaN();`}`}));j.push(t(e,{id:`${a}-apply`,operation:O,invocationCount:l,declarations:X,bindings:[...Y,x(`variance`,o.differenceVariance),x(`fit`,o.output.fit),...N?[x(`iterationMedian`,N)]:[],x(`differences`,o.output.differences,`read_write`),x(`validity`,o.output.validity,`read_write`)],body:`let difference = residual(index)${f?``:N?` - iterationMedian[iterationMedianOffset]`:` - fit[fitOffset]`};
let cellVariance = variance[varianceOffset + index];
let biasError = ${f?`0.0`:`fit[fitOffset + 3u]`};
let valid = isFiniteValue(difference) && isFiniteValue(cellVariance) && cellVariance >= 0.0 && isFiniteValue(biasError);
validity[validityOffset + index] = u32(valid);
differences[differencesOffset + index * 2u] = select(getNaN(), difference, valid);
differences[differencesOffset + index * 2u + 1u] = select(getNaN(), sqrt(max(cellVariance, 0.0) + biasError * biasError), valid);`}),...P?[t(e,{id:`${a}-check-covariance-overflow`,operation:O,invocationCount:l,declarations:E,bindings:[x(`measurementRows`,z),x(`validity`,o.output.validity),{name:`covarianceOverflow`,view:P,type:`atomic<u32>`,access:`read_write`}],body:`if (validity[validityOffset + index] != 0u &&
    !isFiniteValue(measurementRows[measurementRowsOffset + index])) {
  atomicOr(&covarianceOverflow[covarianceOverflowOffset], 1u);
}`})]:[],t(e,{id:`${a}-volume-planes`,operation:O,invocationCount:l,declarations:se,bindings:[x(`differences`,o.output.differences),x(`validity`,o.output.validity),x(`changeValues`,U,`read_write`),x(`areaValues`,W,`read_write`)],body:`let valid = validity[validityOffset + index] != 0u;
let cellArea = ${F?`1.0`:`getGroundCellArea(index)`};
changeValues[changeValuesOffset + index] = select(0.0, differences[differencesOffset + index * 2u] * cellArea, valid);
areaValues[areaValuesOffset + index] = select(0.0, cellArea, valid);`}),...new s({id:`${a}-change-sum`,input:U,output:K,operation:`sum`}).getCommandNodes(e),...new s({id:`${a}-valid-sum`,input:o.output.validity,output:G,operation:`sum`}).getCommandNodes(e),...new s({id:`${a}-measurement-sum`,input:z,mask:o.output.validity,output:q,operation:`sum`}).getCommandNodes(e)),F||j.push(...new s({id:`${a}-area-sum`,input:W,output:ae,operation:`sum`}).getCommandNodes(e));let Z=r(Math.abs(o.grid.affine[0]*o.grid.affine[4]-o.grid.affine[1]*o.grid.affine[3]));return j.push(t(e,{id:`${a}-volume`,operation:O,invocationCount:1,declarations:E,bindings:[x(`fit`,o.output.fit),x(`validCount`,G),x(`changeTotal`,K),...F?[]:[x(`areaTotal`,ae)],x(`measurementTotal`,q),...P?[x(`covarianceOverflow`,P)]:[],x(`volume`,o.output.volume,`read_write`)],body:`let samples = validCount[validCountOffset];
let biasError = ${f?`0.0`:`fit[fitOffset + 3u]`};
let covariance = measurementTotal[measurementTotalOffset];
${F?`let validArea = f32(samples) * ${Z}; let change = changeTotal[changeTotalOffset] * ${Z};
let deviation = sqrt(covariance + f32(samples) * f32(samples) * biasError * biasError) * ${Z};`:`let validArea = areaTotal[areaTotalOffset]; let meanArea = validArea / f32(max(samples, 1u)); let change = changeTotal[changeTotalOffset];
let deviation = sqrt(covariance * meanArea * meanArea + validArea * validArea * biasError * biasError);`}
volume[volumeOffset] = select(getNaN(), change, samples > 0u);
volume[volumeOffset + 1u] = select(getNaN(), deviation, samples > 0u${M?` && isFiniteValue(covariance) && isFiniteValue(deviation)`:``}${P?` && covarianceOverflow[covarianceOverflowOffset] == 0u`:``});
volume[volumeOffset + 2u] = validArea;`})),d&&M&&_&&De(e,`${a}-registration`,j,d,M.state,p,g,G,_,S,!!N,!F),j}},je=.002,Me=ne({parameters:B,caption:`Corrected difference between two epochs: the constant bias is removed, the simulated elevation change stays.`,createInputs:async e=>{let t=await ie(e,36),n=new Uint32Array(t.cellCount),r=new Float32Array(t.cellCount),i=new Float32Array(t.cellCount);for(let a=0;a<t.cellCount;a++){let o=(a%t.columns+.5)/t.columns,s=(Math.floor(a/t.columns)+.5)/t.rows,c=Math.hypot((o-.5)*(t.columns/t.rows),s-.45),l=Math.exp(-((c/.22)**2));r[a]=-l,n[a]=+(l>.1),i[a]=(e.random()-.5)*2*je}return{...t,stableMask:n.map(e=>1-e),glacierChange:r,noise:i,trueBias:B[0].default}},build(e,n){let r=e.upload(`reference`,`float32`,n.elevation),i=e.allocate(`moving`,`float32`,n.cellCount),a=e.upload(`stable-mask`,`uint32`,n.stableMask),o=e.upload(`difference-variance`,`float32`,new Float32Array(n.cellCount).fill(je**2)),s=e.allocate(`fit`,`float32`,4),c=e.allocate(`shift`,`float32`,2),l=e.allocate(`differences`,`float32`,n.cellCount*2),u=e.allocate(`corrected`,`float32`,n.cellCount),d=e.allocate(`raw-difference`,`float32`,n.cellCount);return e.graph.add(new Ae({grid:n.grid,reference:r.view,moving:i.view,stableMask:a.view,differenceVariance:o.view,output:{fit:s.view,differences:l.view,validity:e.allocate(`validity`,`uint32`,n.cellCount).view,volume:e.allocate(`volume`,`float32`,3).view}})),e.graph.add({getCommandNodes:e=>[t(e,{id:`fitted-shift`,operation:`fit-shift`,bindings:[{name:`fitSource`,view:s.view,type:`f32`,access:`read`},{name:`shiftTarget`,view:c.view,type:`f32`,access:`read_write`}],invocationCount:1,body:`shiftTarget[shiftTargetOffset] = fitSource[fitSourceOffset];`}),t(e,{id:`corrected-difference`,operation:`corrected-difference`,bindings:[{name:`interleaved`,view:l.view,type:`f32`,access:`read`},{name:`difference`,view:u.view,type:`f32`,access:`read_write`}],invocationCount:n.cellCount,body:`difference[differenceOffset + index] = interleaved[interleavedOffset + index * 2u];`})]}),{outputs:{reference:r,corrected:u,raw:d,shift:c},update:e=>{let t=new Float32Array(n.cellCount),r=new Float32Array(n.cellCount);for(let i=0;i<n.cellCount;i++)r[i]=e.bias+e.thinning*n.glacierChange[i]+n.noise[i],t[i]=n.elevation[i]+r[i];i.write(t),n.trueBias=e.bias,c.write(Float32Array.of(0,e.bias)),d.write(r)}}},interaction:{kind:`swipe`,hint:`swipe raw | corrected`,rest:[.5,.5],resolve(e,{outputs:t,inputs:n,peek:r}){let i=r(t.shift),a=r(t.raw),o=r(t.corrected),s=e=>{if(!e)return`...`;let t=[];for(let r=0;r<e.length;r++)n.stableMask[r]===1&&t.push(e[r]);return t.sort((e,t)=>e-t),L(t[Math.floor(t.length/2)],3)};return{curtain:e.x,glyphs:[{shape:`curtain`,x:e.x}],readout:`stable ground median: raw ${s(a)} | corrected ${s(o)} · fitted shift ${i?L(i[0],3):`...`} · true bias ${L(n.trueBias,3)}`}}},draw:({inputs:e,outputs:t,interaction:n,world:r,theme:i})=>{let a=[.8,.04,.97,.24],o=z(r,a);return[V(e,t.reference),{layer:`raster`,clip:{side:`left`,x:n.curtain??0},values:t.raw,columns:e.columns,rows:e.rows,ramp:`diverging`,range:[-.1,.1],alpha:.85},{layer:`raster`,clip:{side:`right`,x:n.curtain??0},values:t.corrected,columns:e.columns,rows:e.rows,ramp:`diverging`,range:[-.1,.1],alpha:.85},{layer:`chart`,kind:`bars`,values:t.shift,range:[-.12,.12],rectangle:a,ramp:`diverging`},{layer:`text`,...R(re({title:`epoch 2 - epoch 1`,corner:`bottom-left`,entries:[{label:`lower`,swatch:i.diverging[0]},{label:`no change`,swatch:i.diverging[2]},{label:`higher`,swatch:i.diverging[5]}]}),{labels:[{text:`raw: bias + simulated change`,at:[0,0],space:`canvas`,anchor:`top-left`,offset:[6,-6],role:`title`,priority:5},{text:`corrected: simulated change only`,at:[1,0],space:`canvas`,anchor:`top-right`,offset:[-6,-6],role:`title`,priority:5},{text:`simulated change (unstable)`,at:[.5*r.width+.2,.55],anchor:`left`,role:`label`,priority:4},{text:`fit`,at:[o[0]+.25*(o[2]-o[0]),o[3]],anchor:`bottom`,role:`tick`,offset:[0,3]},{text:`bias`,at:[o[0]+.75*(o[2]-o[0]),o[3]],anchor:`bottom`,role:`tick`,offset:[0,3]}]})}]}});export{Me as default};