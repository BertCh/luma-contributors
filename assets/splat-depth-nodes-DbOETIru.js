import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as t}from"./wgsl-common-BKrfDSni.js";import{l as n}from"./splat-camera-BetDbJH-.js";var r=`GPUSplatDepth`,i=`0x7fc00000u`;function a(e,t){let{rayMaximum:n,range:r,perspective:a,hasCandidates:c}=t,l=t=>e.some(e=>e.name===t),u=l(`expected`),d=l(`median`),f=l(`firstSurface`),p=l(`maximumWeight`);return{initialize:[n||r?o(a,n,r):``,u?`
var depthWeightSum = vec2f(0.0);
var halfResidualSum = vec2f(0.0);
var depthOrigin = 0.0;
var minimumSampleDepth = 0.0;
var maximumSampleDepth = 0.0;
var hasDepthOrigin = false;
var hasNonfiniteSample = false;`:``,d?`var medianDepth = 0.0; var hasMedian = false;`:``,f?`var firstSurfaceDepth = 0.0; var hasFirstSurface = false;`:``,f&&c?`let firstSurfaceOpacity = readParameters(2u);`:``,p?`var maximumWeightDepth = 0.0; var largestWeight = vec2f(0.0);`:``].join(`
`),declarations:`
fn getDepthWord(value: f32, valid: bool) -> u32 {
  return select(${i}, bitcast<u32>(value), valid && isSplatFinite(value));
}
${n||r?`
fn readDepthCamera(word: u32) -> f32 {
  return ${t.cameraParameterOffset===void 0?`readCamera(word)`:`readParameters(word + ${t.cameraParameterOffset}u)`};
}
`:``}
${n?s:``}
`,visit:`
if (isSplatWeightGreater(visitWeight, vec2f(0.0))${r?` && rayUsable && isSplatFinite(rangeFactor)`:``}) {
  ${n?`var sampleDepth = getRayMaximumDepth(row, depth, rayOffset, pixelOriginOffset, rayDirection, rayUsable);`:`var sampleDepth = depth;`}
  ${r?`sampleDepth *= rangeFactor;`:``}
  ${u?`
    // Keep the existing rounded-weight accumulation for the mean; crossings and winners use both words.
    addSplatCompensated(&depthWeightSum, weight);
    hasNonfiniteSample = hasNonfiniteSample || !isSplatFinite(sampleDepth);
    if (!hasDepthOrigin) {
      depthOrigin = sampleDepth;
      minimumSampleDepth = sampleDepth;
      maximumSampleDepth = sampleDepth;
      hasDepthOrigin = true;
    }
    minimumSampleDepth = min(minimumSampleDepth, sampleDepth);
    maximumSampleDepth = max(maximumSampleDepth, sampleDepth);
    // Half-scale the difference to keep opposite-signed finite depths in range.
    let halfResidual = sampleDepth * 0.5 - depthOrigin * 0.5;
    addSplatCompensated(&halfResidualSum, weight * halfResidual);`:``}
  ${d?`if (!hasMedian && splatReachesOpacity(transparencyAfterVisit, 0.5, roundingMask)) { medianDepth = sampleDepth; hasMedian = true; }`:``}
  ${f?`if (!hasFirstSurface && splatReachesOpacity(transparencyAfterVisit, firstSurfaceOpacity, roundingMask)) { firstSurfaceDepth = sampleDepth; hasFirstSurface = true; }`:``}
  ${p?`if (isSplatWeightGreater(visitWeight, largestWeight)) { maximumWeightDepth = sampleDepth; largestWeight = visitWeight; }`:``}
}`,finish:`
let meetsDepthOpacity = ${c?`hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask)`:`false`};
${u&&c?`
let weightSum = getSplatCompensated(depthWeightSum);
let hasExpected: bool = hasDepthOrigin && !hasNonfiniteSample && weightSum >= 0x1p-126f;
var expectedDepth = 0.0;
if (meetsDepthOpacity && hasExpected) {
  let halfDepth = depthOrigin * 0.5 + getSplatCompensated(halfResidualSum) / weightSum;
  expectedDepth = clamp(halfDepth, minimumSampleDepth * 0.5, maximumSampleDepth * 0.5) * 2.0;
  expectedDepth = clamp(expectedDepth, minimumSampleDepth, maximumSampleDepth);
}
`:u?`let hasExpected = false; let expectedDepth = 0.0;`:``}
${e.map(({name:t},n)=>{let r={expected:`hasExpected`,median:`hasMedian`,firstSurface:`hasFirstSurface`,maximumWeight:`isSplatWeightGreater(largestWeight, vec2f(0.0))`}[t];return`writeDepthSamples(index * ${e.length}u + ${n}u, getDepthWord(${t}Depth, meetsDepthOpacity && ${r}));`}).join(`
`)}
`}}function o(e,t,r){return`
let pixelsPerUnit = vec2f(readDepthCamera(${n.scaleX}u), readDepthCamera(${n.scaleY}u));
let principalPoint = vec2f(readDepthCamera(${n.principalPointX}u), readDepthCamera(${n.principalPointY}u));
var rayUsable: bool = all(pixelsPerUnit >= vec2f(0x1p-126f))
  && isSplatFinite(pixelsPerUnit.x) && isSplatFinite(pixelsPerUnit.y);
var pixelRay = vec2f(0.0);
if (rayUsable) {
  pixelRay = (position - principalPoint) / pixelsPerUnit;
  rayUsable = isSplatFinite(pixelRay.x) && isSplatFinite(pixelRay.y);
}
${r?`
var rangeFactor = 0.0;
if (rayUsable) { rangeFactor = length(vec3f(pixelRay, 1.0)); }
`:``}
${t?`
let cameraToScene = transpose(mat3x3f(
  vec3f(readDepthCamera(0u), readDepthCamera(1u), readDepthCamera(2u)),
  vec3f(readDepthCamera(4u), readDepthCamera(5u), readDepthCamera(6u)),
  vec3f(readDepthCamera(8u), readDepthCamera(9u), readDepthCamera(10u))
));
let translation = vec3f(readDepthCamera(12u), readDepthCamera(13u), readDepthCamera(14u));
let rayOffset = cameraToScene * translation;
let pixelOriginOffset = ${e?`vec3f(0.0)`:`cameraToScene * vec3f(pixelRay, 0.0)`};
let rayDirection = cameraToScene * ${e?`vec3f(pixelRay, 1.0)`:`vec3f(0.0, 0.0, 1.0)`};
`:``}
`}var s=`
${t.replace(`getNaN`,`getSplatUnresolvedRayDepth`)}
fn getRayMaximumDepth(
  row: u32, fallbackDepth: f32, rayOffset: vec3f, pixelOriginOffset: vec3f,
  rayDirection: vec3f, rayUsable: bool
) -> f32 {
  if (!rayUsable) { return fallbackDepth; }
  let sceneToLocal = transpose(getSplatRotationMatrix(readRotations(row)));
  let localDirection = sceneToLocal * rayDirection;
  let participates = localDirection != vec3f(0.0);
  // An orthogonal axis contributes zero, even when its reciprocal variance is too large.
  let scales = select(vec3f(1.0), readScales(row), participates);
  if (!all(scales >= vec3f(0x1p-126f)) ||
      !isSplatFinite(scales.x) || !isSplatFinite(scales.y) || !isSplatFinite(scales.z)) {
    return fallbackDepth;
  }
  let localRay = localDirection / scales;
  let denominator = dot(localRay, localRay);
  if (!(denominator >= 0x1p-126f) || !isSplatFinite(denominator)) { return fallbackDepth; }
  let cameraRelativeCenter = readPositions(row) + rayOffset;
  if (!isSplatFinite(cameraRelativeCenter.x) || !isSplatFinite(cameraRelativeCenter.y)
      || !isSplatFinite(cameraRelativeCenter.z)) { return fallbackDepth; }
  let localDisplacement = sceneToLocal * (cameraRelativeCenter - pixelOriginOffset);
  let localOffset = select(vec3f(0.0), localDisplacement, participates) / scales;
  let numerator = dot(localRay, localOffset);
  if (!isSplatFinite(numerator)) { return fallbackDepth; }
  let maximum = numerator / denominator;
  if (!isSplatFinite(maximum)) { return fallbackDepth; }
  return maximum;
}
`;function c(t,n,i,a,o){return e(t,{id:`${n}-pack-parameters`,operation:r,invocationCount:o.length,bindings:[{name:`settings`,view:i,type:`f32`,access:`read`},{name:`camera`,view:a,type:`f32`,access:`read`},{name:`packed`,view:o,type:`f32`,access:`read_write`}],body:`
if (index < ${i.length}u) {
  packed[packedOffset + index] = settings[settingsOffset + index];
} else {
  packed[packedOffset + index] = camera[cameraOffset + index - ${i.length}u];
}`})}function l(t,n,a,o,s){let c=(c,l)=>{let u=[{name:`depthSamples`,view:o,type:`u32`,access:`read`}],d=c.map(({name:e,raster:t},n)=>{let r=`${e}Depth`,a=`${e}Validity`;return u.push({name:r,view:t.depth,type:`f32`,access:`read_write`},{name:a,view:t.validity,type:`u32`,access:`read_write`}),`
let ${e}Word = depthSamples[depthSamplesOffset + index * ${s.length}u + ${l+n}u];
let ${e}Valid = ${e}Word != ${i};
${r}[${r}Offset + index] = bitcast<f32>(select(0u, ${e}Word, ${e}Valid));
${a}[${a}Offset + index] = select(0u, 1u, ${e}Valid);`});return e(t,{id:`${n}-publish-depth-${l}`,operation:r,bindings:u,invocationCount:a,body:d.join(`
`)})},l=[c(s.slice(0,3),0)];return s.length>3&&l.push(c(s.slice(3),3)),l}function u(t,n,i,a){return e(t,{id:`${n}-invalid-count`,operation:r,invocationCount:1,bindings:[{name:`frameInvalidCount`,view:i,type:`u32`,access:`read`},{name:`invalidCount`,view:a,type:`u32`,access:`read_write`}],body:`invalidCount[invalidCountOffset] = frameInvalidCount[frameInvalidCountOffset];`})}export{l as i,u as n,c as r,a as t};