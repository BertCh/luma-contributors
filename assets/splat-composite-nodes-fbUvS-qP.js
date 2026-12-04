import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,F as r,N as i,_ as a,j as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as l,v as u,x as d,y as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as p}from"./compensated-sum-wgsl-BN0GHFR_.js";import{n as ee}from"./construction-snapshot-DoJVhTks.js";import{a as m,s as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as te}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{r as ne}from"./wgsl-common-BKrfDSni.js";import{i as re}from"./splat-scene-BBLMb_cA.js";import{c as ie,i as ae,n as oe}from"./splat-frame-port-TZgT9z1c.js";import{a as g,c as _,s as se}from"./splat-limits-CvlJG0xx.js";var v=[`float32`,`uint32`,`float32x2`,`float32x3`,`float32x4`],y=[...v,`unorm8x4`],ce=[`cameraKind`,`width`,`height`,`tileSize`,`rowCount`,`cameraParameters`,`records`,`tileOffsets`,`sceneRows`,`status`],b=new Set([`candidateOverflow`,`frameOverflow`,`framePrecisionCullCount`,`precisionCullCount`,`sceneRows`,`parameters`,`queryPositions`,`records`,`tileOffsets`]),x=p.replaceAll(`getAdditionRoundingError`,`getSplatAdditionRoundingError`).replaceAll(`addCompensated`,`addSplatCompensated`).replaceAll(`getCompensated`,`getSplatCompensated`),S=.01,C=Math.sqrt(_),w=`
${te.replaceAll(`getMultiplicationRoundingError`,`getSplatMultiplicationRoundingError`)}
const SPLAT_CAPPED_ALPHA = vec2f(${Math.fround(g)}, ${g-Math.fround(g)});
const SPLAT_CAPPED_COMPLEMENT = vec2f(${Math.fround(S)}, ${S-Math.fround(S)});
const SPLAT_FLOOR_FACTOR = vec2f(${Math.fround(C)}, ${C-Math.fround(C)});
// The first CSR offset is zero. Since it comes from storage, the compiler cannot fuse
// the rounded value into a later operation whose residual depends on that rounding.
fn getSplatRounded(value: f32, roundingMask: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ roundingMask);
}

fn getSplatSumOfProducts(first: vec2f, second: vec2f, roundingMask: u32) -> f32 {
  let firstProduct = getSplatRounded(first.x * first.y, roundingMask);
  let secondProduct = getSplatRounded(second.x * second.y, roundingMask);
  let sum = firstProduct + secondProduct;
  // Keep the product residuals in integer arithmetic so contraction cannot discard them.
  let correction = getSplatMultiplicationRoundingError(first.x, first.y, firstProduct)
    + getSplatMultiplicationRoundingError(second.x, second.y, secondProduct);
  return sum + correction;
}

fn getSplatTransparencyRoundingError(first: f32, second: f32, sum: f32) -> f32 {
  // Below this magnitude the general helper cannot scale a residual with ldexp.
  // If the rounded sum kept the first operand, the untouched second operand is the residual.
  if (abs(second) < 0x1p-103f && bitcast<u32>(sum) == bitcast<u32>(first)) {
    return second;
  }
  return getSplatAdditionRoundingError(first, second, sum);
}

fn getSplatComplement(alpha: f32, capped: bool, roundingMask: u32) -> vec2f {
  if (capped) {
    return SPLAT_CAPPED_COMPLEMENT;
  }
  let high = getSplatRounded(1.0 - alpha, roundingMask);
  return vec2f(high, getSplatTransparencyRoundingError(1.0, -alpha, high));
}

fn multiplySplatTransparency(first: vec2f, second: vec2f, roundingMask: u32) -> vec2f {
  let product = getSplatRounded(first.x * second.x, roundingMask);
  let correction = (getSplatMultiplicationRoundingError(first.x, second.x, product)
    + first.x * second.y) + first.y * second.x;
  let high = getSplatRounded(product + correction, roundingMask);
  return vec2f(high, getSplatTransparencyRoundingError(product, correction, high));
}

fn isSplatBelowFloor(transparency: vec2f, transparencyFloor: vec2f) -> bool {
  return transparency.x < transparencyFloor.x ||
    (transparency.x == transparencyFloor.x && transparency.y < transparencyFloor.y);
}
`,T=`
fn splatReachesOpacity(transparency: vec2f, threshold: f32, roundingMask: u32) -> bool {
  if (!isSplatFinite(threshold) || threshold >= 1.0) { return false; }
  let complement = getSplatComplement(threshold, threshold == SPLAT_CAPPED_ALPHA.x, roundingMask);
  return !isSplatBelowFloor(complement, transparency);
}

fn isSplatWeightGreater(left: vec2f, right: vec2f) -> bool {
  return isSplatBelowFloor(right, left);
}
`,E=`
fn getSplatConicQuadratic(conic: vec3f, position: vec2f, mean: vec2f, roundingMask: u32) -> f32 {
  let displacement = vec2f(
    getSplatRounded(position.x - mean.x, roundingMask),
    getSplatRounded(position.y - mean.y, roundingMask));
  let firstTerm = conic.x * displacement.x * displacement.x;
  let lastTerm = conic.z * displacement.y * displacement.y;
  let crossTerm = conic.y * displacement.x * displacement.y;
  let expanded = firstTerm + lastTerm + 2.0 * crossTerm;
  // The expanded expression is well conditioned away from the narrow principal direction.
  if (isSplatFinite(expanded) && expanded > 0.0625 * max(firstTerm, lastTerm)) {
    return expanded;
  }
  let displacementCorrection = vec2f(
    getSplatAdditionRoundingError(position.x, -mean.x, displacement.x),
    getSplatAdditionRoundingError(position.y, -mean.y, displacement.y));

  let crossMagnitude = abs(conic.y);
  if (crossMagnitude <= min(conic.x, conic.z)) {
    // Split the diagonally dominant form into three nonnegative squares. Along a diagonal,
    // differences A - abs(B) and C - abs(B) preserve the small principal coefficient.
    let signedSecond = select(-displacement.y, displacement.y, conic.y >= 0.0);
    let diagonalHigh = getSplatRounded(displacement.x + signedSecond, roundingMask);
    let diagonalCorrection = getSplatAdditionRoundingError(displacement.x, signedSecond, diagonalHigh)
      + (displacementCorrection.x + select(-displacementCorrection.y, displacementCorrection.y, conic.y >= 0.0));
    let diagonal = diagonalHigh + diagonalCorrection;
    return (conic.x - crossMagnitude) * displacement.x * displacement.x
      + (conic.z - crossMagnitude) * displacement.y * displacement.y
      + crossMagnitude * diagonal * diagonal;
  }

  // Pivoted completion of the square: Q = pivot * (along + B/pivot * across)^2
  // + (smaller - B^2/pivot) * across^2. Normalize by a power of two before taking
  // the product differences to keep the determinant products within the float32 range.
  let swapAxes = conic.z > conic.x;
  let pivot = select(conic.x, conic.z, swapAxes);
  let smaller = select(conic.z, conic.x, swapAxes);
  if (!(pivot > 0.0) || !isSplatFinite(pivot)) { return expanded; }
  let pivotParts = frexp(pivot);
  let scaledPivot = pivotParts.fract;
  let scaledCross = ldexp(conic.y, -pivotParts.exp);
  let along = select(displacement.x, displacement.y, swapAxes);
  let across = select(displacement.y, displacement.x, swapAxes);
  let alongCorrection = select(displacementCorrection.x, displacementCorrection.y, swapAxes);
  let acrossCorrection = select(displacementCorrection.y, displacementCorrection.x, swapAxes);
  let numerator = getSplatSumOfProducts(vec2f(scaledPivot, along), vec2f(scaledCross, across), roundingMask)
    + getSplatSumOfProducts(vec2f(scaledPivot, alongCorrection), vec2f(scaledCross, acrossCorrection), roundingMask);
  let offset = numerator / scaledPivot;
  let residual = max(0.0, getSplatSumOfProducts(vec2f(scaledPivot, smaller), vec2f(-scaledCross, conic.y), roundingMask))
    / scaledPivot;
  return pivot * offset * offset + residual * across * across;
}
`,D=[re,x,w,E].flatMap(e=>Array.from(e.matchAll(/^fn\s+(\w+)\s*\(/gm),e=>e[1])),le=Array.from(T.matchAll(/^fn\s+(\w+)\s*\(/gm),e=>e[1]);function O(e,t,n){c(e,t,n,0,1)}function k(t){let{id:n,operation:c=t.id,candidateOverflow:l,parameters:u}=t,d=t.frame;e(n,d!=null,`frame must be given`);let f=ee(d,ce),p={...f,status:ae(n,f.status)},{frame:m,layout:h}=ie(n,p),{tileColumns:te,tileCount:g}=h,_=t.maximumTileSplats??4096;a(n,`maximumTileSplats`,_,1,se,`GPU_SPLAT_MAXIMUM_TILE_SPLATS`);let v=t.minimumAlpha??.00392156862745098,y=t.minimumAlphaIndex??0,b=u?void 0:t.initialParameterValues;u?(o(u,[`float32`],`${n} parameters`),a(n,`minimumAlphaIndex`,y,0,u.length-1)):b?(a(n,`minimumAlphaIndex`,y,0,b.length-1),O(n,`minimumAlpha`,b[y])):O(n,`minimumAlpha`,v);let S=t.dispatch??{kind:`image`};e(n,S.kind===`image`||S.kind===`positions`,`dispatch.kind must be 'image' or 'positions'`);let C=S.kind===`positions`?S.positions:void 0,D=t.walk??(m.cameraKind===`slice`?`unordered`:`ordered`);e(n,D===`ordered`||D===`unordered`,`walk must be 'ordered' or 'unordered'`);let k=t.includePreciseCompositing===!0,A=t.includeFirstOmittedDepth===!0;e(n,!A||D===`ordered`,`includeFirstOmittedDepth requires walk 'ordered'`),S.kind===`positions`&&(o(S.positions,[`float32x2`],`${n} dispatch.positions`),a(n,`dispatch.positions rows`,S.positions.length,0));let j=C?C.length:m.width*m.height,P=Object.entries(t.inputs??{}),F=Object.entries(t.outputs??{}),de=Object.entries(t.additionalOutputs??{}),I=[...F,...de],L=Object.entries(t.atomicOutputs??{});ue(n,P,I,L,k?le:[]),o(l,[`uint32`],`${n} output.status.candidateOverflow`),i(n,`output.status.candidateOverflow`,l,1);let R=t.precisionStatus?.precisionCullCount;R!==void 0&&(o(R,[`uint32`],`${n} output.status.precisionCullCount`),i(n,`output.status.precisionCullCount`,R,1));let z={...Object.fromEntries(I.map(([e,t])=>[`output.${e}`,t])),...Object.fromEntries(L.map(([e,t])=>[`output.${e}`,t])),"output.status.candidateOverflow":l,...R===void 0?{}:{"output.status.precisionCullCount":R}},B={...Object.fromEntries(P),"dispatch.positions":C,parameters:u,"frame.records":m.records,"frame.tileOffsets":m.tileOffsets,"frame.sceneRows":m.sceneRows,"frame.cameraParameters":m.cameraParameters,...Object.fromEntries(Object.entries(m.status).map(([e,t])=>[`frame.status.${e}`,t]))};s(n,z,B);let V=new Map;for(let[t,i]of Object.entries(z)){let a=i.buffer.defaultBuffer?r(i.buffer.defaultBuffer):i.buffer,o=V.get(a);e(n,o===void 0,`${t} must use a different buffer from ${o}`),V.set(a,t)}let H=M(`candidateOverflow`,l,`read_write`),U={...H,type:`atomic<u32>`},W=m.rowCount>0&&m.sceneRows.length>0,G=b??(!u&&W?Float32Array.of(v):void 0),K=W&&m.sceneRows.length>_,fe=M(`tileOffsets`,m.tileOffsets,`read`),q=`
let firstPair = min(readTileOffsets(tile), ${m.sceneRows.length}u);
let endPair = clamp(readTileOffsets(tile + 1u), firstPair, ${m.sceneRows.length}u);`,J=`let tile = index;
${q}
if (endPair - firstPair > ${_}u) {
  atomicOr(&candidateOverflow[candidateOverflowOffset], 1u);
}`,pe=K&&(!C||j===0)?{id:`${n}-tile-overflow`,bindings:[fe,U],invocationCount:g,declarations:N(`tileOffsets`,m.tileOffsets),body:J}:void 0,Y=[...P];W&&Y.push([`records`,m.records],[`tileOffsets`,m.tileOffsets],[`sceneRows`,m.sceneRows]),u&&Y.push([`parameters`,u]);let X=G?Y.length:void 0;C&&Y.push([`queryPositions`,C]);let me=Y.map(([e,t])=>N(e,t));X!==void 0&&me.splice(X,0,N(`parameters`,{format:`float32`,rowByteLength:4}));let he=[...Y.map(([e,t])=>M(e,t,`read`)),...F.map(([e,t])=>M(e,t,`read_write`)),...L.map(([e,t])=>({name:e,view:t,type:`atomic<u32>`,access:`read_write`}))];C&&K&&he.push(U);let ge=`readParameters(${u||b?y:0}u)`,Z=k?`visitWeight`:`weightWords`,_e=C?`readQueryPositions(index)`:`vec2f(f32(index % ${m.width}u), f32(index / ${m.width}u)) + vec2f(0.5)`,ve=C?`!isSplatFinite(position.x) || !isSplatFinite(position.y)
  || any(position < vec2f(0.0)) || any(position >= vec2f(${m.width}.0, ${m.height}.0))`:`false`,ye=W?`
if (!outside) {
  let tile = (u32(position.y) / ${m.tileSize}u) * ${te}u + u32(position.x) / ${m.tileSize}u;
  ${q}
  let listedCount = endPair - firstPair;
  truncated = listedCount > ${_}u;
  let walkCount = min(listedCount, ${_}u);${A?`
  var nextSplatPair = firstPair;`:``}
  let minimumAlpha = ${ge};
  ${D===`ordered`?`// Form the floor with the same two-word product. Two capped rows land exactly on it.
  let transparencyFloor = multiplySplatTransparency(SPLAT_FLOOR_FACTOR, SPLAT_FLOOR_FACTOR, roundingMask);`:``}
  var stop = false;
  ${k?`var candidate = 0u;
  for (;`:`for (var candidate = 0u;`} candidate < walkCount; candidate++) {
    let row = readSceneRows(firstPair + candidate);${A?`
    nextSplatPair = firstPair + candidate + 1u;`:``}
    if (row >= ${m.rowCount}u) { continue; }
    let recordOffset = row * 8u;
    if (!(readRecords(recordOffset + 7u) > 0.0)) { continue; }
    let mean = vec2f(
      readRecords(recordOffset + 0u),
      readRecords(recordOffset + 1u));
    let conic = vec3f(
      readRecords(recordOffset + 3u),
      readRecords(recordOffset + 4u),
      readRecords(recordOffset + 5u));
    let quadratic = getSplatConicQuadratic(conic, position, mean, roundingMask);
    if (!isSplatFinite(quadratic)) { continue; }
    let amplitude = readRecords(recordOffset + 6u);
    let rawAlpha = amplitude * exp(-0.5 * max(quadratic, 0.0));
    let alpha = min(SPLAT_CAPPED_ALPHA.x, rawAlpha);
    if (!(alpha >= minimumAlpha)) { continue; }
    let depth = readRecords(recordOffset + 2u);
    let transmittance = ${D===`ordered`?`remainingTransparency.x`:`1.0`};
    let capped = rawAlpha >= SPLAT_CAPPED_ALPHA.x;
    let alphaWords = select(vec2f(alpha, 0.0), SPLAT_CAPPED_ALPHA, capped);
    let ${Z} = ${D===`ordered`?`multiplySplatTransparency(remainingTransparency, alphaWords, roundingMask)`:`alphaWords`};
    let weight = getSplatRounded(${Z}.x + ${Z}.y, roundingMask);
    ${k?`let complement = getSplatComplement(alpha, capped, roundingMask);
    let transparencyAfterVisit = multiplySplatTransparency(remainingTransparency, complement, roundingMask);`:``}
    ${t.visit??``}
    contributionCount++;
    ${k?`remainingTransparency = transparencyAfterVisit;`:`let complement = getSplatComplement(alpha, capped, roundingMask);
    remainingTransparency = multiplySplatTransparency(remainingTransparency, complement, roundingMask);`}
    if (stop${D===`ordered`?` || isSplatBelowFloor(remainingTransparency, transparencyFloor)`:``}) { break; }
  }${k?`
  walkWouldContinue = candidate == walkCount;`:``}${A?`
  if (truncated) {
    let omittedRow = readSceneRows(nextSplatPair);
    if (omittedRow < ${m.rowCount}u) {
      firstOmittedDepth = readRecords(omittedRow * 8u + 2u);
    }
  }`:``}
}`:``,Q=j>0?{id:`${n}-composite`,bindings:he,invocationCount:C&&K?Math.max(j,g):j,declarations:[re,x,w,...k?[T]:[],W?E:``,...A?[ne.replace(`getNaN`,`getSplatOmittedDepthNaN`)]:[],...me,...F.map(([e,t])=>N(e,t,!0)),t.declarations].join(`
`),body:`
${C&&K?`if (index < ${g}u) {
  ${J}
}
if (index >= ${j}u) { return; }`:``}
let position = ${_e};
let outside = ${ve};
let roundingMask = ${W?`readTileOffsets(0u)`:`0u`};
var remainingTransparency = vec2f(1.0, 0.0);
var contributionCount = 0u;
var truncated = false;${A?`
var firstOmittedDepth = getSplatOmittedDepthNaN();`:``}
${k?`var walkWouldContinue = !outside;
`:``}${t.initialize??``}
${ye}
let transmittance = remainingTransparency.x;
let opacityHigh = getSplatRounded(1.0 - transmittance, roundingMask);
let opacity = opacityHigh + (getSplatAdditionRoundingError(1.0, -transmittance, opacityHigh) - remainingTransparency.y);${k?`
let hasPositiveWeight = isSplatBelowFloor(remainingTransparency, vec2f(1.0, 0.0));`:``}
${t.finish}`}:void 0,$=t.precisionStatus?R??oe(n,l):void 0,be=m.status.precisionCullCount,xe=`framePrecisionCullCount[framePrecisionCullCountOffset]`,Se=[`frameOverflow[frameOverflowOffset] != 0u`];$||Se.push(`${xe} != 0u`);let Ce={id:`${n}-reset-overflow`,bindings:[M(`frameOverflow`,m.status.overflow,`read`),M(`framePrecisionCullCount`,be,`read`),H,...$?[M(`precisionCullCount`,$,`read_write`)]:[]],invocationCount:1,body:[`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, ${Se.join(` || `)});`,$?`precisionCullCount[precisionCullCountOffset] = ${xe};`:``].join(`
`)};return{id:n,operation:c,invocationCount:j,precisionCullCount:$,views:[...Object.values(B),...Object.values(z)],reset:Ce,imageOverflow:pe,walk:Q,initialParameterWords:G?Array.from(new Uint32Array(G.buffer,G.byteOffset,G.length)):void 0,initialParameterBindingIndex:X,estimatedCommandNodeCount:1+Number(!!pe)+Number(!!Q)+Number(!!(Q&&G))}}function A(e,t,n){return j(e,t,n).nodes}function j(e,r,i){let{initialParameterBindingIndex:a,initialParameterWords:o,imageOverflow:s}=r,{reset:c}=r,{walk:u}=r;n(r.id,e,r.views),m(e,r.id,Object.fromEntries([c,s,u].flatMap(e=>e?.bindings.map(({name:e,view:t})=>[e,t])??[])));let f,p=[];if(u&&o&&a!==void 0){t(e.device,r.id,`initialParameterValues`,o.length*Float32Array.BYTES_PER_ELEMENT,`reduce the initial parameter count`);let n=new Float32Array(Uint32Array.from(o).buffer),s=`${r.id}-settings`,c=d(s,t=>h(e,t,n),i);f=c.parameters,p=c.nodes;let l=[...u.bindings];l.splice(a,0,M(`parameters`,f,`read`)),u={...u,bindings:l}}let ee=[c,s,u].flatMap(t=>t?[l(e,{...t,operation:r.operation})]:[]);return{nodes:[...p,...ee],initialParameters:f}}function ue(t,n,r,i,a){let s=new Set(b);for(let[a]of[...n,...r,...i])f(t,`composite binding`,a),e(t,/^[a-z]/.test(a)&&!s.has(a),`composite binding ${a} must start with a lowercase letter and be unique and unreserved`),s.add(a);u(t,[...s].map(e=>({name:e})),[],[`splatAccessorRow`,`splatAccessorValue`,`splatAccessorAddress`,...D,...a,...[`sceneRows`,`parameters`,`queryPositions`,`records`,`tileOffsets`].map(e=>`read${P(e)}`),...[...n,...r].map(([e])=>`read${P(e)}`),...r.map(([e])=>`write${P(e)}`)]);for(let[e,r]of n)o(r,y,`${t} input.${e}`);for(let[e,n]of r)o(n,v,`${t} output.${e}`);for(let[e,n]of i)o(n,[`uint32`],`${t} output.${e}`)}function M(e,t,n){return{name:e,view:t,type:t.format===`uint32`||t.format===`unorm8x4`?`u32`:`f32`,access:n}}function N(e,t,n=!1){let r=P(e);if(t.format===`unorm8x4`)return`fn read${r}(splatAccessorRow: u32) -> vec4f { return unpack4x8unorm(${e}[${e}Offset + splatAccessorRow]); }`;let i=t.rowByteLength/4,a=i>1?`vec${i}f`:t.format===`uint32`?`u32`:`f32`,o=Array.from({length:i},(t,n)=>`${e}[splatAccessorAddress + ${n}u]`),s=`let splatAccessorAddress = ${e}Offset + splatAccessorRow * ${i}u;`,c=i>1?`${a}(${o.join(`, `)})`:o[0],l=o.map((e,t)=>`${e} = ${i>1?`splatAccessorValue[${t}u]`:`splatAccessorValue`};`).join(` `);return`fn read${r}(splatAccessorRow: u32) -> ${a} { ${s} return ${c}; }
${n?`fn write${r}(splatAccessorRow: u32, splatAccessorValue: ${a}) { ${s} ${l} }`:``}`}function P(e){return e[0].toUpperCase()+e.slice(1)}export{O as i,A as n,k as r,j as t};