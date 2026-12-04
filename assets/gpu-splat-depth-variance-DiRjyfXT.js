import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{C as i,D as a,N as o,_ as s,j as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./gpu-reduction-3lRYdrui.js";import{a as f,s as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as m,s as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as g,n as _,r as v,t as y}from"./splat-composite-nodes-fbUvS-qP.js";import{r as b,t as x}from"./splat-depth-nodes-DbOETIru.js";import"./splat-limits-CvlJG0xx.js";import{i as S}from"./splat-frame-port-TZgT9z1c.js";import{n as C,r as w,t as T}from"./splat-scene-BBLMb_cA.js";var E=`GPUSplatDepthVariance`,D=64,O=7,k=`
fn getVarianceOpacity(transparency: vec2f, roundingMask: u32) -> vec2f {
  let complement = getSplatComplement(transparency.x, false, roundingMask);
  let correction = getSplatRounded(complement.y - transparency.y, roundingMask);
  let high = getSplatRounded(complement.x + correction, roundingMask);
  return vec2f(high, getSplatTransparencyRoundingError(complement.x, correction, high));
}
`,A=`
let layerGap = readParameters(2u);
let layerMinimumWeight = readParameters(3u);
var firstDepth = 0.0;
var meanOffset = 0.0;
var secondMoment = 0.0;
var totalWeight = 0.0;
var minimumSampleDepth = 0.0;
var maximumSampleDepth = 0.0;
var numericalFailure = false;
var layerCountValue = 0u;
var previousLayerDepth = 0.0;
var currentLayerWeight = 0.0;
var firstLayerWeight = 0.0;
var largestLayerWeight = 0.0;
var secondLargestLayerWeight = 0.0;
`,j=`
if (!isSplatFinite(sampleDepth)) {
  numericalFailure = numericalFailure || isSplatWeightGreater(visitWeight, vec2f(0.0));
} else {
  // A normal positive weight makes every online mean divisor finite and at least 2^-126.
  if (weight >= 0x1p-126f) {
    if (totalWeight == 0.0) {
      firstDepth = sampleDepth;
      totalWeight = weight;
      minimumSampleDepth = sampleDepth;
      maximumSampleDepth = sampleDepth;
    } else {
      minimumSampleDepth = min(minimumSampleDepth, sampleDepth);
      maximumSampleDepth = max(maximumSampleDepth, sampleDepth);
      let combinedWeight = totalWeight + weight;
      let weightFraction = weight / combinedWeight;
      let difference = (sampleDepth - firstDepth) - meanOffset;
      // The weighted parallel-variance formula for merging a single new sample.
      secondMoment += ((totalWeight * weightFraction) * difference) * difference;
      meanOffset += weightFraction * difference;
      totalWeight = combinedWeight;
    }
  }
  // A weight can be eligible for a layer even when it cannot change the moments.
  if (isSplatFinite(layerMinimumWeight) &&
      !isSplatWeightGreater(vec2f(layerMinimumWeight, 0.0), visitWeight)) {
    if (layerCountValue == 0u || abs(sampleDepth - previousLayerDepth) > layerGap) {
      if (layerCountValue == 1u) { firstLayerWeight = currentLayerWeight; }
      secondLargestLayerWeight = max(secondLargestLayerWeight, min(largestLayerWeight, currentLayerWeight));
      largestLayerWeight = max(largestLayerWeight, currentLayerWeight);
      layerCountValue++;
      currentLayerWeight = 0.0;
    }
    currentLayerWeight += weight;
    previousLayerDepth = sampleDepth;
  }
}
`;function M(t,r,o){let{id:c,frame:l,scene:u,depthKind:g,output:S,pixelCount:C,maximumTileSplats:w,initialValues:T}=r,{status:M,variance:N,standardDeviation:P,interval:F,layerCount:I,ambiguity:L,validity:R}=S,z=l.rowCount>0&&l.sceneRows.length>0,B=z&&u!==void 0,V=z&&g===`range`,H=B||V,U=N??P,W=1+Number(U!==void 0),G=W+(F?2:0),ee=C*Uint32Array.BYTES_PER_ELEMENT*(B?G:1);a(c,t,r.suppliedViews),f(t,c,{"frame.records":z?l.records:void 0,"frame.tileOffsets":z?l.tileOffsets:void 0,"frame.sceneRows":z?l.sceneRows:void 0,"frame.status.overflow":l.status.overflow,"frame.status.precisionCullCount":l.status.precisionCullCount,"frame.cameraParameters":H?l.cameraParameters:void 0,"scene.positions":B?u.positions:void 0,"scene.scales":B?u.scales:void 0,"scene.rotations":B?u.rotations:void 0,"output.variance":N,"output.standardDeviation":P,"output.interval":F,"output.layerCount":I,"output.ambiguity":L,"output.validity":R,"output.status.ambiguousCount":M.ambiguousCount,"output.status.candidateOverflow":M.candidateOverflow,parameters:r.parameters}),i(t.device,c,`per-pixel scratch`,ee,`reduce frame.width or frame.height`),s(c,`per-pixel scratch byteLength`,ee,0,t.device.limits.maxBufferSize,`device.limits.maxBufferSize`);let K=[],q=r.parameters;if(H){let r=q??T;e(c,r!==void 0,`depth sampling requires packed settings`);let i=p(t,`${c}-settings`,r);K.push(...i.nodes);let a=n(t,`${c}-packed-parameters`,`float32`,32);K.push(b(t,c,i.parameters,l.cameraParameters,a)),q=a}let J=n(t,`${c}-pixel-state`,`uint32`,C*(B?G:1)),te=n(t,`${c}-counted-pixels`,`uint32`,C),Y=F&&!B?n(t,`${c}-transparency-high`,`float32`,C):void 0,X=F&&!B?n(t,`${c}-transparency-low`,`float32`,C):void 0,Z=B?`index * ${G}u`:`index`,ne=N?`pixelVariance`:`pixelStandardDeviation`,Q=x([],{rayMaximum:B,range:V,perspective:l.cameraKind===`perspective`,hasCandidates:z,cameraParameterOffset:H?8:void 0}),re=`
var sampleDepth = ${B?`getRayMaximumDepth(row, getSplatUnresolvedRayDepth(), rayOffset, pixelOriginOffset, rayDirection, rayUsable)`:`depth`};
${V?`sampleDepth *= rangeFactor;`:``}
`,$={frame:l,operation:E,maximumTileSplats:w,candidateOverflow:M.candidateOverflow,includePreciseCompositing:!0,...B?{inputs:{positions:u.positions,scales:u.scales,rotations:u.rotations}}:{}},ie=v({...$,id:c,parameters:q,initialParameterValues:H?void 0:T,outputs:{pixelState:J,...!B&&U?{primaryStatistic:U}:{},...Y&&X?{transparencyHigh:Y,transparencyLow:X}:{}},declarations:Q.declarations,initialize:z?Q.initialize+A:``,visit:re+j,finish:z?`
let meetsOpacity = hasPositiveWeight &&
  splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask);
var flags = select(${o.LOW_OPACITY}u, 0u, meetsOpacity);
${V?`numericalFailure = numericalFailure || (hasPositiveWeight && (!rayUsable || !isSplatFinite(rangeFactor)));`:``}
var pixelVariance = 0.0;
var pixelStandardDeviation = 0.0;
if (totalWeight >= 0x1p-126f && isSplatFinite(totalWeight)) {
  pixelVariance = secondMoment / totalWeight;
  let meanDepth = firstDepth + meanOffset;
  if (isSplatFinite(pixelVariance) && pixelVariance >= 0.0 && isSplatFinite(meanDepth)) {
    pixelStandardDeviation = sqrt(pixelVariance);
    let relativeLimit = readParameters(7u) * abs(meanDepth);
    if (pixelStandardDeviation > readParameters(6u) || pixelStandardDeviation > relativeLimit) {
      flags |= ${o.HIGH_DISPERSION}u;
    }
  } else {
    numericalFailure = true;
  }
  if (layerCountValue >= 2u) {
    if (firstLayerWeight < readParameters(4u) * totalWeight) {
      flags |= ${o.FLOATER}u;
    }
    let lesserOfTwoLargest = max(
      secondLargestLayerWeight, min(largestLayerWeight, currentLayerWeight));
    if (lesserOfTwoLargest > readParameters(5u) * totalWeight) {
      flags |= ${o.MULTIPLE_SURFACES}u;
    }
  }
}
${F?`numericalFailure = numericalFailure || !isSplatFinite(maximumSampleDepth - minimumSampleDepth);`:``}
let valid = meetsOpacity && !numericalFailure;
if (valid) { flags |= ${D}u; }
if (numericalFailure) { flags |= ${o.NUMERICAL_FAILURE}u; }
if (truncated && walkWouldContinue) { flags |= ${o.TRUNCATED}u; }
writePixelState(${Z}, flags | (select(0u, layerCountValue, valid) << ${O}u));
${U?B?`writePixelState(${Z} + 1u, bitcast<u32>(select(0.0, ${ne}, valid)));`:`writePrimaryStatistic(index, select(0.0, ${ne}, valid));`:``}
${F?`
let finalTransparency = select(vec2f(1.0, 0.0), remainingTransparency, valid);
${B?`
writePixelState(${Z} + ${W}u, bitcast<u32>(finalTransparency.x));
writePixelState(${Z} + ${W+1}u, bitcast<u32>(finalTransparency.y));`:`
writeTransparencyHigh(index, finalTransparency.x);
writeTransparencyLow(index, finalTransparency.y);`}`:``}
`:`
writePixelState(index, ${o.LOW_OPACITY}u);
${U?`writePrimaryStatistic(index, 0.0);`:``}
${F?`writeTransparencyHigh(index, 1.0); writeTransparencyLow(index, 0.0);`:``}
`}),ae=y(t,ie);if(K.push(...ae.nodes),F){let e=v({...$,id:`${c}-interval`,parameters:q??ae.initialParameters,inputs:{...$.inputs,...Y&&X?{transparencyHigh:Y,transparencyLow:X}:{}},outputs:B?{pixelState:J}:{interval:F},declarations:Q.declarations+k,initialize:`
${Q.initialize}
let finalTransparency = ${B?`vec2f(bitcast<f32>(readPixelState(${Z} + ${W}u)),
                  bitcast<f32>(readPixelState(${Z} + ${W+1}u)))`:`vec2f(readTransparencyHigh(index), readTransparencyLow(index))`};
let finalOpacity = getVarianceOpacity(finalTransparency, roundingMask);
let lowerTarget = multiplySplatTransparency(finalOpacity, vec2f(4.0, 0.0), roundingMask);
let upperTarget = multiplySplatTransparency(finalOpacity, vec2f(21.0, 0.0), roundingMask);
var foundLower = false;
var lowerDepth = 0.0;
var intervalValue = 0.0;
`,visit:`
if (!isSplatWeightGreater(finalOpacity, vec2f(0.0))) { break; }
if (isSplatWeightGreater(visitWeight, vec2f(0.0))) {
  // Compare 25 times the prefix against 4 or 21 times the final opacity.
  // Integer factors preserve the exact 16/100 and 84/100 quantile fractions.
  let prefix = getVarianceOpacity(transparencyAfterVisit, roundingMask);
  let scaledPrefix = multiplySplatTransparency(prefix, vec2f(25.0, 0.0), roundingMask);
  ${re}
  if (!foundLower && !isSplatWeightGreater(lowerTarget, scaledPrefix)) {
    lowerDepth = sampleDepth;
    foundLower = true;
  }
  if (!isSplatWeightGreater(upperTarget, scaledPrefix)) {
    intervalValue = sampleDepth - lowerDepth;
    stop = true;
  }
}
`,finish:B?`writePixelState(${Z} + ${W}u, bitcast<u32>(intervalValue));`:`writeInterval(index, intervalValue);`});K.push(..._(t,e))}let oe=N&&P,se=o.FLOATER|o.MULTIPLE_SURFACES|o.HIGH_DISPERSION|o.TRUNCATED|o.NUMERICAL_FAILURE;return K.push(h(t,{id:`${c}-publish`,operation:E,invocationCount:C,bindings:[m(`pixelState`,J),m(`countedPixels`,te,`read_write`),m(`validity`,R,`read_write`),...L?[m(`ambiguity`,L,`read_write`)]:[],...I?[m(`layerCount`,I,`read_write`)]:[],...B&&F?[m(`interval`,F,`read_write`)]:[],...B&&N?[m(`variance`,N,`read_write`)]:[],...B&&P?[m(`standardDeviation`,P,`read_write`)]:[],...!B&&oe?[m(`variance`,N),m(`standardDeviation`,P,`read_write`)]:[]],body:`
let state = pixelState[pixelStateOffset + ${Z}];
validity[validityOffset + index] = select(0u, 1u, (state & ${D}u) != 0u);
countedPixels[countedPixelsOffset + index] = select(0u, 1u, (state & ${se}u) != 0u);
${L?`ambiguity[ambiguityOffset + index] = state & ${o.LOW_OPACITY|se}u;`:``}
${I?`layerCount[layerCountOffset + index] = state >> ${O}u;`:``}
${B&&F?`interval[intervalOffset + index] = bitcast<f32>(pixelState[pixelStateOffset + ${Z} + ${W}u]);`:``}
${B&&U?`
let primaryValue = bitcast<f32>(pixelState[pixelStateOffset + ${Z} + 1u]);
${N?`variance[varianceOffset + index] = primaryValue;`:``}
${P?`standardDeviation[standardDeviationOffset + index] = ${N?`sqrt(primaryValue)`:`primaryValue`};`:``}
`:``}
${!B&&oe?`standardDeviation[standardDeviationOffset + index] = sqrt(variance[varianceOffset + index]);`:``}
`}),...new d({id:`${c}-ambiguity-count`,operation:`sum`,input:te,output:M.ambiguousCount}).getCommandNodes(t)),K}var N=`gpu-splat-depth-variance`,P=[`cameraKind`,`width`,`height`,`tileSize`,`rowCount`,`cameraParameters`,`records`,`tileOffsets`,`sceneRows`,`status`],F=[`ambiguousCount`,`candidateOverflow`],I=[[`variance`,`float32`],[`standardDeviation`,`float32`],[`interval`,`float32`],[`layerCount`,`uint32`],[`ambiguity`,`uint32`],[`validity`,`uint32`]],L=Object.freeze({LOW_OPACITY:1,FLOATER:2,MULTIPLE_SURFACES:4,HIGH_DISPERSION:8,TRUNCATED:16,NUMERICAL_FAILURE:32});function R(e={}){return z(N,e)}function z(e,t){let n=[[`minimumAlpha`,t.minimumAlpha??.00392156862745098,!0],[`minimumOpacity`,t.minimumOpacity??.00392156862745098,!0],[`layerGap`,t.layerGap??.25,!1],[`layerMinimumWeight`,t.layerMinimumWeight??1/255,!0],[`floaterMaximumWeight`,t.floaterMaximumWeight??.1,!0],[`surfaceMinimumWeight`,t.surfaceMinimumWeight??.2,!0],[`maximumStandardDeviation`,t.maximumStandardDeviation??2,!1],[`maximumRelativeStandardDeviation`,t.maximumRelativeStandardDeviation??.5,!1]];for(let[t,r,i]of n)i?g(e,t,r):u(e,t,r,0);return new Float32Array(n.map(([,e])=>e))}var B=class{id;estimatedCommandNodeCount;spatialContext;port;nodeProps;constructor(n){let i=n.id??N;this.id=i,e(i,n.frame!=null,`frame must be given`);let a=r(n.frame,P);e(i,a.cameraKind!==`slice`,`frame.cameraKind must be perspective or orthographic`);let s=Object.freeze({...a,cameraKind:a.cameraKind,status:S(i,a.status)}),{splatDepth:u=`center`,depthKind:d=`z`}=n;e(i,u===`center`||u===`ray-maximum`,`splatDepth must be 'center' or 'ray-maximum'`),e(i,d===`z`||d===`range`,`depthKind must be 'z' or 'range'`),e(i,d!==`range`||s.cameraKind===`perspective`,`depthKind 'range' requires a perspective frame`);let f=n.scene;e(i,u===`ray-maximum`?f!=null:f===void 0,`scene must be supplied exactly when splatDepth is 'ray-maximum'`);let p=f===void 0?void 0:T(f);p&&e(i,C(i,p)===s.rowCount,`scene must have ${s.rowCount} rows to match frame.rowCount`),this.spatialContext=t(i,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),e(i,n.output!=null,`output must be given`);let m=r(n.output,[`variance`,`standardDeviation`,`interval`,`layerCount`,`ambiguity`,`validity`,`status`]);w(i,m.status,F);let h=r(m.status,F);for(let t of F)e(i,h[t]!=null,`output.status.${t} must be given`),c(h[t],[`uint32`],`${i} output.status.${t}`),o(i,`output.status.${t}`,h[t],1);let g=Object.freeze({...m,status:h});e(i,g.validity!=null,`output.validity must be given`),e(i,!!(g.variance||g.standardDeviation||g.interval||g.layerCount||g.ambiguity),`output must include at least one of variance, standardDeviation, interval, layerCount or ambiguity`);let{parameters:_,maximumTileSplats:y}=n,b=s.rowCount>0&&s.sceneRows.length>0,x=_===void 0?z(i,n):void 0,E=b?x:void 0;_&&(c(_,[`float32`],`${i} parameters`),o(i,`parameters`,_,8));let D={ambiguousCount:h.ambiguousCount};for(let[e,t]of I){let n=g[e];n!==void 0&&(c(n,[t],`${i} output.${e}`),D[e]=n)}let O=v({id:i,frame:s,parameters:_,initialParameterValues:E,inputs:p&&{positions:p.positions,scales:p.scales,rotations:p.rotations,opacities:p.opacities,...p.colors?{colors:p.colors}:{},...p.semanticIds?{semanticIds:p.semanticIds}:{},...p.mask?{mask:p.mask}:{}},maximumTileSplats:y,additionalOutputs:D,candidateOverflow:h.candidateOverflow,finish:``}),k=O.invocationCount;for(let[e]of I){let t=g[e];t&&o(i,`output.${e}`,t,k)}let A=Object.freeze({...g,variance:g.variance??null,splatDepth:u,depthKind:d,cameraKind:s.cameraKind,cameraParameters:s.cameraParameters,width:s.width,height:s.height});this.port=A,this.nodeProps={id:i,frame:s,scene:p,depthKind:d,parameters:b?_:void 0,initialValues:E,maximumTileSplats:y,output:g,pixelCount:k,suppliedViews:O.views};let j=1+Math.max(1,Math.ceil(Math.log2(k)/8));this.estimatedCommandNodeCount=O.estimatedCommandNodeCount+(g.interval?O.estimatedCommandNodeCount-Number(E!==void 0):0)+Number(b&&(p!==void 0||d===`range`))+1+j,l(i,this.estimatedCommandNodeCount)}getCommandNodes(e){return M(e,this.nodeProps,L)}};export{L as n,R as r,B as t};