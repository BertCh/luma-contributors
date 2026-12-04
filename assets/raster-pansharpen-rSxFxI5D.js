import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,s as r,u as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as a,N as o,_ as s,i as c,j as l,v as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{n as g,o as _,r as v}from"./raster-algebra-input-BHpCKD9G.js";import{S as y,b,c as x,d as S,f as C,r as w}from"./raster-band-utils-CSuUYOxG.js";import{a as T,n as E}from"./raster-grid-metadata-DO6MhI3g.js";import{r as ee}from"./raster-storage-preflight-7PdhsIKy.js";import{t as D}from"./raster-kernel-utils-DFXVd3el.js";import{t as O}from"./compensated-sum-wgsl-BN0GHFR_.js";import{t as k}from"./embedding-centering-CKs_eMLA.js";import{t as A}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{l as j}from"./wgsl-common-BKrfDSni.js";import{t as M}from"./raster-band-CkYV6eRc.js";import{t as N}from"./gpu-raster-grid-Czdi1kaA.js";import{r as P}from"./reflectance-CNxkstWn.js";import{n as F}from"./define-run-CmSjKmXo.js";import{Jc as te}from"./entry-preview-BpX85BBF.js";import{o as ne,s as re}from"./gestures-1xRYRQUE.js";var I=`GPURasterPansharpen`;function L(e){return Math.ceil(e/64)}function ie(e){let t=1;for(let n=L(e);n>1;n=L(n))t++;return t}function R(e,t,i,a){let o=[],s=i,c;for(let i=0;;i++){let l=L(s),u=(l===1?a.result:void 0)??f(e,`${t}-${a.stage}-moments-${i}`,`uint32`,l*a.wordCount),d=c?`decodeMoments(previousWordsOffset + index * ${a.wordCount}u)`:`readPixel(index)`,p=z(a.stage,c?`previousWords`:void 0,`nextWords`);if(o.push(r(e,{id:`${t}-${a.stage}-reduce-${i}`,operation:I,variant:`${a.stage}-${c?`merge`:`sample`}`,invocationCount:s,workgroupSize:64,guardIndex:!1,bindings:[...c?[n(`previousWords`,c),...a.mergeBindings??[]]:a.sampleBindings,n(`nextWords`,u,`read_write`)],declarations:`${a.declarations}
${c?``:a.sampleDeclarations}
${p}
var<workgroup> momentRows: array<Moments, 64>;`,body:`var moments: Moments;
if (index < ${s}u) { moments = ${d}; }
momentRows[localInvocationIndex] = moments;
workgroupBarrier();
for (var stride = 32u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    momentRows[localInvocationIndex] = mergeMoments(
      momentRows[localInvocationIndex], momentRows[localInvocationIndex + stride]
    );
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u && workgroupIndex < ${l}u) {
  encodeMoments(nextWordsOffset + workgroupIndex * ${a.wordCount}u, momentRows[0]);
}`})),l===1)return{nodes:o,result:u};s=l,c=u}}var ae={"gram-schmidt":[[`count`,`u32`],[`bandAnchor`,`vec4f`],[`bandMeanOffset`,`vec4f`],[`bandCovariance`,`vec4f`],[`hasIntensityContrast`,`u32`],[`panAnchor`,`f32`],[`panMeanOffset`,`f32`],[`intensitySquares`,`f32`],[`panSquares`,`f32`]],metrics:[[`count`,`u32`],[`angleCount`,`u32`],[`angleSum`,`f32`],[`referenceMeanFallback`,`vec4f`],[`referenceSum`,`vec4f`],[`referenceSumCorrection`,`vec4f`],[`errorScale`,`vec4f`],[`scaledSquaredError`,`vec4f`]],quality:[[`uiqiWindowCount`,`u32`],[`q4BlockCount`,`u32`],[`q4Sum`,`f32`],[`uiqiSum`,`vec4f`]]};function z(e,t,n,r=`Moments`){let i=[`x`,`y`,`z`,`w`],a=ae[e],o=[],s=[],c=0;for(let[e,r]of a){let a=(r===`vec4f`?i:[``]).map(i=>{let a=`position + ${c++}u`,o=`${t}[${a}]`,l=i?`value.${e}.${i}`:`value.${e}`,u=r===`u32`?l:`bitcast<u32>(${l})`;return s.push(`  ${n}[${a}] = ${u};`),r===`u32`?o:`bitcast<f32>(${o})`});o.push(r===`vec4f`?`vec4f(${a.join(`, `)})`:a[0])}return`
struct ${r} { ${a.map(([e,t])=>`${e}: ${t},`).join(` `)} }
${t?`fn decode${r}(position: u32) -> ${r} { return ${r}(\n  ${o.join(`,
  `)}\n); }`:``}
${n?`fn encode${r}(position: u32, value: ${r}) {\n${s.join(`
`)}\n}`:``}
`}function oe(e){return e.format!==`float32`&&e.offset!==void 0&&e.offset!==0}function se(e,t,a,o){let s=[],{format:l,storage:u}=a,d=a.validity&&e.createDataView(a.validity.buffer,{format:`uint32`,byteOffset:a.validity.byteOffset,length:o}),p,m=a.noDataValue;if(u.kind===`buffer`)p=e.createDataView(u.values.buffer,{format:l,byteOffset:u.values.byteOffset,length:o});else{p=f(e,`${t}-native-values`,l,o);let n=f(e,`${t}-native-validity`,`uint32`,o),r=new y({id:`${t}-native-gather`,input:{...a,validity:d},output:p,outputValidity:n,applyCalibration:!1});s.push(...c(e,()=>r.addToGraph(e))),d=n,m=void 0}let h=a.scale??1,g=a.offset??0,_=h===0?0:Math.max(l===`uint32`?0:-2147483648,Math.min(l===`uint32`?4294967295:2147483647,Math.round(-g/h))),v=Math.trunc(_/65536)*65536,b=v*h+g+(_-v)*h,x=e=>l===`uint32`?`${e}u`:`bitcast<i32>(${e>>>0}u)`,S=f(e,`${t}-calibrated`,`float32`,o);return s.push(r(e,{id:`${t}-recenter-integer`,operation:I,variant:`recenter-integer`,invocationCount:o,bindings:[n(`nativeValues`,p),...d?[n(`nativeValidity`,d)]:[],n(`calibrated`,S,`read_write`)],declarations:D,body:`
let rawValue = nativeValues[nativeValuesOffset + index];
if (${d?`nativeValidity[nativeValidityOffset + index] == 0u`:`false`}
    ${m===void 0?``:`|| rawValue == ${x(m)}`}) {
  calibrated[calibratedOffset + index] = missing();
  return;
}
let rawBits = bitcast<u32>(rawValue);
let anchorBits = ${_>>>0}u;
// The ordered native comparison gives the sign. A wrapping uint32 subtraction gives the
// exact magnitude even when subtracting signed values across the integer sign boundary.
let difference = select(-f32(anchorBits - rawBits), f32(rawBits - anchorBits),
  rawValue >= ${x(_)});
let calibratedValue = difference * ${i(h)} + ${i(b)};
calibrated[calibratedOffset + index] = select(missing(), calibratedValue, finite(calibratedValue));
`})),{values:S,nodes:s}}var B=`
${D}
fn finiteSpectrum(spectrum: vec4f) -> bool {
  return finite(spectrum.x) && finite(spectrum.y) && finite(spectrum.z) && finite(spectrum.w);
}
`,ce=`
${k}
fn spectrumAnchorDifference(value: vec4f, anchor: vec4f) -> vec4f {
  return vec4f(
    getEmbeddingAnchorDifference(value.x, anchor.x),
    getEmbeddingAnchorDifference(value.y, anchor.y),
    getEmbeddingAnchorDifference(value.z, anchor.z),
    getEmbeddingAnchorDifference(value.w, anchor.w)
  );
}
`;function V(e,t=`index`){let n=`${e}Offset + ${t} * 4u`;return`vec4f(${[`0u`,`1u`,`2u`,`3u`].map(t=>`${e}[${n} + ${t}]`).join(`, `)})`}function le(e,t,i,a){let o=f(e,`${t}-spectra`,`float32x4`,i);return{spectra:o,node:r(e,{id:`${t}-pack`,operation:I,variant:`pack-spectra`,invocationCount:i,bindings:[...a.map((e,t)=>n(`band${t}`,e)),n(`spectra`,o,`read_write`)],body:Array.from({length:4},(e,t)=>`spectra[spectraOffset + index * 4u + ${t}u] = ${t<a.length?`band${t}[band${t}Offset + index]`:`0.0`};`).join(`
`)})}}function ue(e){return`
fn readWeights() -> vec4f {
  let weights = vec4f(${Array.from({length:4},(t,n)=>n<e?`parameters[parametersOffset + ${n}u]`:`0.0`).join(`, `)});
  let weightSum = dot(weights, vec4f(1.0));
  if (!finiteSpectrum(weights) || any(weights < vec4f(0.0)) || !finite(weightSum) || weightSum <= 0.0) {
    return vec4f(missing());
  }
  return weights;
}

fn weightedIntensity(spectrum: vec4f, weights: vec4f) -> f32 {
  return dot(spectrum, weights) / dot(weights, vec4f(1.0));
}
`}function de(e,t,r,i,a,o,s){let c=n(`parameters`,s);return R(e,t,r,{stage:`gram-schmidt`,wordCount:18,sampleBindings:[n(`spectra`,a),n(`pan`,o),c],mergeBindings:[c],declarations:`
${B}
${ce}
${ue(i)}
fn mergeMoments(first: Moments, second: Moments) -> Moments {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let count = first.count + second.count;
  let fraction = f32(second.count) / f32(count);
  let weight = f32(first.count) * fraction;
  let bandDifference = spectrumAnchorDifference(second.bandAnchor, first.bandAnchor) +
    (second.bandMeanOffset - first.bandMeanOffset);
  // Center each band before mixing. Absolute intensities can round to the same value.
  let intensityDifference = weightedIntensity(bandDifference, readWeights());
  let hasIntensityContrast = first.hasIntensityContrast | second.hasIntensityContrast |
    select(0u, 1u, intensityDifference != 0.0);
  let panDifference = getEmbeddingAnchorDifference(second.panAnchor, first.panAnchor) +
    (second.panMeanOffset - first.panMeanOffset);
  return Moments(count, first.bandAnchor, first.bandMeanOffset + bandDifference * fraction,
    first.bandCovariance + second.bandCovariance + (bandDifference * intensityDifference) * weight,
    hasIntensityContrast, first.panAnchor,
    first.panMeanOffset + panDifference * fraction,
    first.intensitySquares + second.intensitySquares + intensityDifference * intensityDifference * weight,
    first.panSquares + second.panSquares + panDifference * panDifference * weight);
}
`,sampleDeclarations:`
fn readPixel(index: u32) -> Moments {
  var moments: Moments;
  let spectrum = ${V(`spectra`)};
  let panValue = pan[panOffset + index];
  if (!finiteSpectrum(spectrum) || !finite(panValue)) { return moments; }
  let weights = readWeights();
  if (!finiteSpectrum(weights)) { return moments; }
  if (!finite(weightedIntensity(spectrum, weights))) { return moments; }
  moments.count = 1u;
  moments.bandAnchor = spectrum;
  moments.panAnchor = panValue;
  return moments;
}
`})}function fe(e,t,i,a,o,s){let c=(o-1)/2,l=f(e,`${t}-high-pass-pan`,`float32`,i*a);return{node:r(e,{id:`${t}-box-filter`,operation:I,variant:`box-residual`,invocationCount:i*a,bindings:[n(`pan`,s),n(`residual`,l,`read_write`)],declarations:D+O,body:`
let center = pan[panOffset + index];
if (!finite(center)) { residual[residualOffset + index] = missing(); return; }
let column = i32(index % ${i}u);
let row = i32(index / ${i}u);
var count = 0u;
var differenceSum = vec2f(0.0);
// Both loops are bounded by boxFilterSize (at most 17 cells per axis).
for (var neighborRow = max(row - ${c}i, 0); neighborRow <= min(row + ${c}i, ${a-1}i); neighborRow++) {
  for (var neighborColumn = max(column - ${c}i, 0); neighborColumn <= min(column + ${c}i, ${i-1}i); neighborColumn++) {
    let neighbor = pan[panOffset + u32(neighborRow) * ${i}u + u32(neighborColumn)];
    if (finite(neighbor)) {
      let difference = center - neighbor;
      // Retain terms lost in both the subtraction and the sum of the differences.
      differenceSum = addCompensatedValue(differenceSum, difference);
      differenceSum.y += getAdditionRoundingError(center, -neighbor, difference);
      count++;
    }
  }
}
residual[residualOffset + index] = getCompensated(differenceSum) / f32(count);
`}),residual:l}}function pe(e,t){let{id:i,method:a,cellCount:o,bandCount:s,spectra:c,pan:l,parameters:u,gramSchmidtMoments:d,highPassPan:f,fused:p,validity:m}=t,h={brovey:`
  // Four rounded products and their sum can leave a spurious residual at cancellation.
  let cancellationBound = 4.76837158203125e-7 * dot(abs(spectrum), weights);
  if (abs(weightedNumerator) <= cancellationBound || intensity == 0.0) { return spectrum; }
  let ratio = panValue / intensity;
  if (!finite(ratio)) { return vec4f(missing()); }
  return spectrum * ratio;`,"fast-ihs":`
  let detail = panValue - intensity;
  if (detail == 0.0) { return spectrum; }
  let detailTerms = vec2f(detail, getAdditionRoundingError(panValue, -intensity, detail));
  return vec4f(
    getCompensated(addCompensatedValue(detailTerms, spectrum.x)),
    getCompensated(addCompensatedValue(detailTerms, spectrum.y)),
    getCompensated(addCompensatedValue(detailTerms, spectrum.z)),
    getCompensated(addCompensatedValue(detailTerms, spectrum.w))
  );`,"gram-schmidt":`
  let moments = decodeMoments(momentWordsOffset);
  if (
    moments.count == 0u || !finite(moments.panMeanOffset) ||
    !finite(moments.intensitySquares) || !finite(moments.panSquares) ||
    !finiteSpectrum(moments.bandCovariance)
  ) { return vec4f(missing()); }
  if (moments.panSquares == 0.0) { return spectrum; }
  // Backends can flush subnormal centered squares to zero. Keep genuine zero contrast distinct.
  if (moments.hasIntensityContrast != 0u && moments.intensitySquares < 0x1p-126) {
    return vec4f(missing());
  }
  if (moments.intensitySquares == 0.0) { return spectrum; }
  let centeredPan = getEmbeddingAnchorDifference(panValue, moments.panAnchor) - moments.panMeanOffset;
  let centeredBands = spectrumAnchorDifference(spectrum, moments.bandAnchor) - moments.bandMeanOffset;
  let centeredIntensity = weightedIntensity(centeredBands, weights);
  let detail = (centeredPan / sqrt(moments.panSquares)) * sqrt(moments.intensitySquares) - centeredIntensity;
  return spectrum + (moments.bandCovariance / moments.intensitySquares) * detail;`,hpf:`
  let gain = parameters[parametersOffset + 4u];
  let residual = highPass[highPassOffset + index];
  if (!finite(gain) || gain < 0.0 || !finite(residual)) { return vec4f(missing()); }
  return spectrum + vec4f(gain * residual);`}[a],g=a===`hpf`?``:`
  let weights = readWeights();
  if (!finiteSpectrum(weights)) { return vec4f(missing()); }
  let weightedNumerator = dot(spectrum, weights);
  let intensity = weightedNumerator / dot(weights, vec4f(1.0));
  if (!finite(intensity)) { return vec4f(missing()); }`;return r(e,{id:`${i}-fuse`,operation:I,variant:a,invocationCount:o,bindings:[n(`spectra`,c),n(`pan`,l),n(`parameters`,u),...d?[n(`momentWords`,d)]:[],...f?[n(`highPass`,f)]:[],n(`fused`,p,`read_write`),n(`validity`,m,`read_write`)],declarations:`
${B}
${a===`hpf`?``:ue(s)}
${d?ce+z(`gram-schmidt`,`momentWords`):``}
${a===`fast-ihs`?O:``}
fn fusePixel(index: u32) -> vec4f {
  let spectrum = ${V(`spectra`)};
  let panValue = pan[panOffset + index];
  if (!finiteSpectrum(spectrum) || !finite(panValue)) { return vec4f(missing()); }
${g}
${h}
}
`,body:`
let spectrum = fusePixel(index);
let valid = ${Array.from({length:s},(e,t)=>`finite(spectrum[${t}])`).join(` && `)};
validity[validityOffset + index] = select(0u, 1u, valid);
${Array.from({length:4},(e,t)=>`fused[fusedOffset + index * 4u + ${t}u] = ${t<s?`select(missing(), spectrum[${t}], valid)`:`0.0`};`).join(`
`)}`})}function me(e,t,i,a,o){return o.map((o,s)=>r(e,{id:`${t}-publish-band-${s}`,operation:I,variant:`publish-band`,invocationCount:i,bindings:[n(`fused`,a),n(`outputBand`,o,`read_write`)],body:`outputBand[outputBandOffset + index] = fused[fusedOffset + index * 4u + ${s}u];`}))}var H=8,U=32;function W(e,t){return(e-Math.min(e,H)+1)*(t-Math.min(t,H)+1)}var G=`
fn maximumAbsoluteComponent(values: vec4f) -> f32 {
  let magnitudes = abs(values);
  return max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
}
`;function he(e,t,r,i,a,o,s,c,l){let u=Math.min(r,H),d=Math.min(i,H),f=r-u+1,p=W(r,i),m=Math.ceil(r/U),h=m*Math.ceil(i/U);return R(e,t,p,{stage:`quality`,wordCount:7,result:l,sampleBindings:[n(`fusedSpectra`,o),n(`referenceSpectra`,c),n(`validity`,s)],declarations:`
fn mergeMoments(first: Moments, second: Moments) -> Moments {
  return Moments(first.uiqiWindowCount + second.uiqiWindowCount,
    first.q4BlockCount + second.q4BlockCount, first.q4Sum + second.q4Sum,
    first.uiqiSum + second.uiqiSum);
}
`,sampleDeclarations:`
${B}
${G}
${A}

struct WindowMoments {
  count: u32,
  fusedMean: vec4f,
  referenceMean: vec4f,
  fusedSquares: vec4f,
  referenceSquares: vec4f,
  bandCovariance: vec4f,
  quaternionCovariance: vec4f
}

struct WindowSpectrumSum { value: vec4f, correction: vec4f }

fn addWindowSpectrum(accumulator: WindowSpectrumSum, spectrum: vec4f) -> WindowSpectrumSum {
  let total = accumulator.value + spectrum;
  let correction = vec4f(
${[`x`,`y`,`z`,`w`].map(e=>`    getAdditionRoundingError(accumulator.value.${e}, spectrum.${e}, total.${e})`).join(`,
`)}
  );
  return WindowSpectrumSum(total, accumulator.correction + correction);
}

fn multiplyByConjugate(first: vec4f, second: vec4f) -> vec4f {
  return vec4f(dot(first, second),
    second.x * first.yzw - first.x * second.yzw - cross(first.yzw, second.yzw));
}

fn calculateWindowMoments(origin: vec2u, size: vec2u, joint: bool) -> WindowMoments {
  var scale = vec4f(0.0);
  // A UIQI window is at most 8 x 8 and a Q4 block at most 32 x 32.
  for (var row = 0u; row < size.y; row++) {
    for (var column = 0u; column < size.x; column++) {
      let cell = (origin.y + row) * ${r}u + origin.x + column;
      if (validity[validityOffset + cell] == 0u) { continue; }
      let reference = ${V(`referenceSpectra`,`cell`)};
      if (!finiteSpectrum(reference)) { continue; }
      let fused = ${V(`fusedSpectra`,`cell`)};
      scale = max(scale, max(abs(fused), abs(reference)));
    }
  }
  if (joint) { scale = vec4f(maximumAbsoluteComponent(scale)); }
  // A power-of-two scale preserves adjacent normal samples that arbitrary division can collapse.
  let scalePower = clamp(frexp(scale).exp, vec4i(-126), vec4i(126));
  var moments: WindowMoments;
  var fusedAnchor = vec4f(0.0);
  var referenceAnchor = vec4f(0.0);
  var fusedSum: WindowSpectrumSum;
  var referenceSum: WindowSpectrumSum;
  for (var row = 0u; row < size.y; row++) {
    for (var column = 0u; column < size.x; column++) {
      let cell = (origin.y + row) * ${r}u + origin.x + column;
      if (validity[validityOffset + cell] == 0u) { continue; }
      let reference = ${V(`referenceSpectra`,`cell`)};
      if (!finiteSpectrum(reference)) { continue; }
      let fused = ${V(`fusedSpectra`,`cell`)};
      let fusedValue = ldexp(fused, -scalePower);
      let referenceValue = ldexp(reference, -scalePower);
      fusedSum = addWindowSpectrum(fusedSum, fusedValue);
      referenceSum = addWindowSpectrum(referenceSum, referenceValue);
      if (moments.count == 0u) {
        fusedAnchor = fusedValue;
        referenceAnchor = referenceValue;
      }
      let fusedDifference = (fusedValue - fusedAnchor) - moments.fusedMean;
      let referenceDifference = (referenceValue - referenceAnchor) - moments.referenceMean;
      moments.count++;
      let inverseCount = 1.0 / f32(moments.count);
      let weight = f32(moments.count - 1u) * inverseCount;
      moments.fusedMean += fusedDifference * inverseCount;
      moments.referenceMean += referenceDifference * inverseCount;
      moments.fusedSquares += (fusedDifference * fusedDifference) * weight;
      moments.referenceSquares += (referenceDifference * referenceDifference) * weight;
      if (joint) {
        moments.quaternionCovariance += multiplyByConjugate(fusedDifference, referenceDifference) * weight;
      } else {
        moments.bandCovariance += (fusedDifference * referenceDifference) * weight;
      }
    }
  }
  // Use direct corrected sums for luminance. Adding the anchor back to a rounded mean offset
  // can erase the entire mean of a window with strong positive/negative cancellation.
  if (moments.count > 0u) {
    moments.fusedMean = (fusedSum.value + fusedSum.correction) / f32(moments.count);
    moments.referenceMean = (referenceSum.value + referenceSum.correction) / f32(moments.count);
  }
  return moments;
}

fn qualityRatio(numeratorHalf: vec4f, denominator: vec4f) -> vec4f {
  let usable = denominator != vec4f(0.0);
  let divisor = select(vec4f(1.0), denominator, usable);
  return select(vec4f(1.0), 2.0 * (numeratorHalf / divisor), usable);
}

fn perBandQuality(moments: WindowMoments) -> vec4f {
  let scale = max(abs(moments.fusedMean), abs(moments.referenceMean));
  let divisor = select(vec4f(1.0), scale, scale > vec4f(0.0));
  let fusedMean = moments.fusedMean / divisor;
  let referenceMean = moments.referenceMean / divisor;
  let luminance = qualityRatio(fusedMean * referenceMean, fusedMean * fusedMean + referenceMean * referenceMean);
  let contrast = qualityRatio(moments.bandCovariance, moments.fusedSquares + moments.referenceSquares);
  return clamp(luminance * contrast, vec4f(-1.0), vec4f(1.0));
}

fn quaternionQuality(moments: WindowMoments) -> f32 {
  let meanScale = max(maximumAbsoluteComponent(moments.fusedMean), maximumAbsoluteComponent(moments.referenceMean));
  var luminance = 1.0;
  if (meanScale > 0.0) {
    let fusedMagnitude = length(moments.fusedMean / meanScale);
    let referenceMagnitude = length(moments.referenceMean / meanScale);
    let meanEnergy = fusedMagnitude * fusedMagnitude + referenceMagnitude * referenceMagnitude;
    luminance = 2.0 * (fusedMagnitude * referenceMagnitude / meanEnergy);
  }
  let varianceSum = dot(moments.fusedSquares + moments.referenceSquares, vec4f(1.0));
  if (varianceSum == 0.0) { return luminance; }
  // Scale the norm so its squares do not underflow when the centered moments are small.
  let covariance = moments.quaternionCovariance / varianceSum;
  return clamp(2.0 * luminance * length(covariance), 0.0, 1.0);
}

fn readPixel(index: u32) -> Moments {
  var result: Moments;
  let windowOrigin = vec2u(index % ${f}u, index / ${f}u);
  let windowMoments = calculateWindowMoments(windowOrigin, vec2u(${u}u, ${d}u), false);
  if (windowMoments.count > 0u) {
    result.uiqiWindowCount = 1u;
    result.uiqiSum = perBandQuality(windowMoments);
  }
${a?`
  if (index < ${h}u) {
    let blockOrigin = vec2u(index % ${m}u, index / ${m}u) * ${U}u;
    let blockSize = min(vec2u(${U}u), vec2u(${r}u, ${i}u) - blockOrigin);
    let blockMoments = calculateWindowMoments(blockOrigin, blockSize, true);
    if (blockMoments.count > 0u) {
      result.q4BlockCount = 1u;
      result.q4Sum = quaternionQuality(blockMoments);
    }
  }`:``}
  return result;
}
`}).nodes}function ge(e,t,i,a,o,s,c,l,u,d){let p=f(e,`${t}-metric-state`,`uint32`,30),m=e.createDataView(p.buffer,{format:`uint32`,length:23}),h=e.createDataView(p.buffer,{format:`uint32`,byteOffset:23*Uint32Array.BYTES_PER_ELEMENT,length:7}),{nodes:g}=R(e,t,i*a,{stage:`metrics`,wordCount:23,result:m,sampleBindings:[n(`fusedSpectra`,s),n(`referenceSpectra`,l),n(`validity`,c)],declarations:`
${A}
fn mergeMoments(first: Moments, second: Moments) -> Moments {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let count = first.count + second.count;
  let firstFraction = f32(first.count) / f32(count);
  let secondFraction = f32(second.count) / f32(count);
  let referenceSum = first.referenceSum + second.referenceSum;
  // Carry terms rounded away before cancellation in a later tile or tree level.
  let correction = vec4f(
${[`x`,`y`,`z`,`w`].map(e=>`    getAdditionRoundingError(first.referenceSum.${e}, second.referenceSum.${e}, referenceSum.${e})`).join(`,
`)}
  );
  // Merge norms on their common scale, keeping squares of tiny normal errors representable.
  let scale = max(first.errorScale, second.errorScale);
  let divisor = select(vec4f(1.0), scale, scale > vec4f(0.0));
  let firstScale = first.errorScale / divisor;
  let secondScale = second.errorScale / divisor;
  return Moments(count, first.angleCount + second.angleCount, first.angleSum + second.angleSum,
    first.referenceMeanFallback * firstFraction + second.referenceMeanFallback * secondFraction,
    referenceSum, first.referenceSumCorrection + second.referenceSumCorrection + correction,
    scale, first.scaledSquaredError * (firstScale * firstScale) +
      second.scaledSquaredError * (secondScale * secondScale));
}
`,sampleDeclarations:`
${B}
${j}
${G}
fn readPixel(index: u32) -> Moments {
  var moments: Moments;
  if (validity[validityOffset + index] == 0u) { return moments; }
  let fused = ${V(`fusedSpectra`)};
  let reference = ${V(`referenceSpectra`)};
  if (!finiteSpectrum(reference)) { return moments; }
  moments.count = 1u;
  moments.referenceMeanFallback = reference;
  moments.referenceSum = reference;
  moments.errorScale = abs(fused - reference);
  moments.scaledSquaredError = select(vec4f(0.0), vec4f(1.0), moments.errorScale > vec4f(0.0));
  let fusedScale = maximumAbsoluteComponent(fused);
  let referenceScale = maximumAbsoluteComponent(reference);
  if (fusedScale > 0.0 && referenceScale > 0.0) {
    let fusedUnit = normalize(fused / fusedScale);
    let referenceUnit = normalize(reference / referenceScale);
    moments.angleSum = abs(guardedAtan2(length(fusedUnit - referenceUnit),
      length(fusedUnit + referenceUnit))) * 114.59155902616465;
    moments.angleCount = 1u;
  }
  return moments;
}
`});g.push(...he(e,t,i,a,!!d.q4,s,c,l,h));let _=[`rmse`,`uiqi`,`meanUiqi`,`meanSpectralAngle`,`ergas`,`q4`],v=Array.from({length:o},(e,t)=>`
let band${t} = computeBandError(moments, ${t}u);
rmse[rmseOffset + ${t}u] = band${t}.error;
uiqi[uiqiOffset + ${t}u] = qualities[${t}u];
relativeErrors[${t}u] = band${t}.relativeError;
qualitySum += qualities[${t}u];`).join(`
`);return g.push(r(e,{id:`${t}-publish-metrics`,operation:I,variant:`publish-metrics`,invocationCount:1,bindings:[n(`momentWords`,p),n(`parameters`,u),..._.flatMap(e=>{let t=d[e];return t?[n(e,t,`read_write`)]:[]})],declarations:`
${B}
${G}
${z(`metrics`,`momentWords`)}
${z(`quality`,`momentWords`,void 0,`QualityMoments`)}
struct BandError { error: f32, relativeError: f32 }
fn computeBandError(moments: Moments, band: u32) -> BandError {
  var result = BandError(missing(), missing());
  if (moments.count == 0u) { return result; }
  if (finite(moments.errorScale[band]) && finite(moments.scaledSquaredError[band])) {
    result.error = moments.errorScale[band] *
      sqrt(moments.scaledSquaredError[band] / f32(moments.count));
  }
  let referenceSum = moments.referenceSum[band] + moments.referenceSumCorrection[band];
  // The weighted mean still represents same-sign data whose unnormalized sum overflows.
  var referenceMean = moments.referenceMeanFallback[band];
  if (finite(referenceSum)) { referenceMean = referenceSum / f32(moments.count); }
  if (result.error == 0.0 && referenceMean == 0.0) {
    result.relativeError = 0.0;
  } else if (finite(result.error) && finite(referenceMean) && abs(referenceMean) > 0.0) {
    result.relativeError = result.error / abs(referenceMean);
  }
  return result;
}
`,body:`
let moments = decodeMoments(momentWordsOffset);
let quality = decodeQualityMoments(momentWordsOffset + 23u);
var qualities = vec4f(missing());
if (quality.uiqiWindowCount > 0u) { qualities = quality.uiqiSum / f32(quality.uiqiWindowCount); }
var relativeErrors = vec4f(0.0);
var qualitySum = 0.0;
${v}
meanUiqi[meanUiqiOffset] = qualitySum / ${o}.0;
var angle = missing();
if (moments.angleCount > 0u) { angle = clamp(moments.angleSum / f32(moments.angleCount), 0.0, 180.0); }
meanSpectralAngle[meanSpectralAngleOffset] = angle;
let resolutionRatio = parameters[parametersOffset + 5u];
var ergasValue = missing();
if (finiteSpectrum(relativeErrors) && finite(resolutionRatio) && resolutionRatio > 0.0 && resolutionRatio <= 1.0) {
  let errorScale = maximumAbsoluteComponent(relativeErrors);
  ergasValue = 0.0;
  if (errorScale > 0.0) {
    ergasValue = (100.0 * resolutionRatio * length(relativeErrors / errorScale) / sqrt(${o}.0)) * errorScale;
    if (!finite(ergasValue)) { ergasValue = missing(); }
  }
}
ergas[ergasOffset] = ergasValue;
${d.q4?`
var jointQuality = missing();
if (quality.q4BlockCount > 0u) { jointQuality = quality.q4Sum / f32(quality.q4BlockCount); }
q4[q4Offset] = jointQuality;`:``}
`}),r(e,{id:`${t}-publish-metric-status`,operation:I,variant:`publish-metric-status`,invocationCount:1,bindings:[n(`momentWords`,p),n(`validCount`,d.status.validCount,`read_write`),n(`spectralAngleValidCount`,d.status.spectralAngleValidCount,`read_write`)],body:`
validCount[validCountOffset] = momentWords[momentWordsOffset];
spectralAngleValidCount[spectralAngleValidCountOffset] = momentWords[momentWordsOffset + 1u];
`})),g}var _e=`raster-pansharpen`;function ve(t,n,r){s(t,`${n}.length`,r.length,2,4),e(t,r.every(e=>typeof e==`string`&&e.length>0)&&new Set(r).size===r.length,`${n} must contain unique, nonempty band IDs`)}function ye(t,n={},r=new Float32Array(6)){let i=_e;ve(i,`bandIds`,t),e(i,r instanceof Float32Array&&r.length>=6,`destination must hold at least 6 float32 values`);let{bandWeights:a,injectionGain:o=1,resolutionRatio:s=1}=n;d(i,`injectionGain`,o,0),d(i,`resolutionRatio`,s,0,1),e(i,Math.fround(s)>0&&s<=1,`resolutionRatio must be in (0, 1] with a positive float32 representation`),a!==void 0&&e(i,a!==null&&Object.keys(a).length===t.length&&t.every(e=>Object.hasOwn(a,e)),`bandWeights must contain exactly one weight for each band ID`);let c=t.map(t=>{let n=a===void 0?1:a[t];return d(i,`bandWeights.${t}`,n,0),e(i,n>=0,`bandWeights.${t} must be nonnegative`),n}),l=Math.max(...c);e(i,l>0,`bandWeights must contain a positive weight`);let u=2**(Math.floor(Math.log2(l))+3);return r.fill(0,0,4),c.forEach((e,t)=>{r[t]=e/u}),r[4]=o,r[5]=s,r}var be=2**24,xe=17,Se=16,Ce=8,K=256,we=K*3*4,Te=6144,Ee=4096,De=class{id;estimatedCommandNodeCount;props;cellCount;boxFilterSize;outputViews;constructor(t){let n=p(t,[`id`,`grid`,`panchromatic`,`multispectral`,`reference`,`method`,`boxFilterSize`,`parameters`,`output`]),r=n.id??`raster-pansharpen`;this.id=r,e(r,Array.isArray(n.multispectral),`multispectral must be an ordered band array`),e(r,n.reference===void 0||Array.isArray(n.reference),`reference must be an ordered band array when supplied`),e(r,n.output!==void 0&&n.output!==null,`output must supply bands, validity and status`),e(r,n.grid!=null,`grid must supply raster metadata`);let i=p(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(r,Array.isArray(i.affine),`grid.affine must contain six finite coefficients`),e(r,i.levelZeroOrigin===void 0||Array.isArray(i.levelZeroOrigin),`grid.levelZeroOrigin must contain two finite coordinates`);let a=E(i),o=x(n.panchromatic),c=n.multispectral.map(e=>x(e)),l=n.reference?.map(e=>x(e)),d=p(n.output,[`bands`,`validity`,`status`,`metrics`]);e(r,Array.isArray(d.bands),`output.bands must be an ordered array of views`),e(r,d.status!=null,`output.status must supply validCount`);let f=d.metrics&&p(d.metrics,[`rmse`,`uiqi`,`meanUiqi`,`meanSpectralAngle`,`ergas`,`q4`,`status`]);e(r,!f||f.status!=null,`output.metrics.status must supply validCount and spectralAngleValidCount`);let h=f&&{...f,status:m(r,f.status,[`validCount`,`spectralAngleValidCount`],`output.metrics.status`)},g={...d,bands:[...d.bands],status:m(r,d.status,[`validCount`]),metrics:h};this.props={...n,grid:a,panchromatic:o,multispectral:c,reference:l,output:g};let{method:v,parameters:y}=n,S=T(r,a);this.cellCount=S,s(r,`grid cells`,S,1,be);let[ee,D,,O,k]=a.affine,A=ee*k-D*O;e(r,Number.isFinite(A)&&A!==0,`grid.affine must be invertible (finite nonzero determinant)`),a.level!==void 0&&s(r,`grid.level`,a.level,0,2**53-1),e(r,a.levelZeroOrigin===void 0||a.levelZeroOrigin.length===2&&a.levelZeroOrigin.every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates`),e(r,a.pixelInterpretation===`area`||a.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),e(r,[`brovey`,`fast-ihs`,`gram-schmidt`,`hpf`].includes(v),`method must be brovey, fast-ihs, gram-schmidt or hpf`),this.boxFilterSize=n.boxFilterSize??3,e(r,v===`hpf`||n.boxFilterSize===void 0,`boxFilterSize is only supported for method hpf`),s(r,`boxFilterSize`,this.boxFilterSize,1,xe),e(r,this.boxFilterSize%2==1,`boxFilterSize must be odd`),ve(r,`multispectral`,c.map(e=>e.id));let j=c.length;e(r,!!l==!!h,`reference and output.metrics must be supplied together`),l&&e(r,l.length===j&&l.every((e,t)=>e.id===c[t].id),`reference must have the same band IDs in the same order as multispectral`),e(r,g.bands.length===j,`output.bands must have one view per multispectral band`),e(r,!h?.q4||j===4,`output.metrics.q4 requires exactly four multispectral bands`),q(r,`parameters`,y,`float32`,6);let M=[[`panchromatic`,o],...c.map((e,t)=>[`multispectral[${t}]`,e]),...(l??[]).map((e,t)=>[`reference[${t}]`,e])];for(let[e,t]of M)_(r,e,t,a,S),b(`${r} ${e}`,t,a);let N=[];for(let[e,t]of g.bands.entries())N.push(q(r,`output.bands[${e}]`,t,`float32`,S));if(N.push(q(r,`output.validity`,g.validity,`uint32`,S),q(r,`output.status.validCount`,g.status.validCount,`uint32`,1)),h){for(let e of[`rmse`,`uiqi`,`meanUiqi`,`meanSpectralAngle`,`ergas`,`q4`]){if(e===`q4`&&h.q4===void 0)continue;let t=e===`rmse`||e===`uiqi`?j:1;N.push(q(r,`output.metrics.${e}`,h[e],`float32`,t))}for(let e of[`validCount`,`spectralAngleValidCount`])N.push(q(r,`output.metrics.status.${e}`,h.status[e],`uint32`,1))}this.outputViews=N,C(r,N,[y,...M.flatMap(([,e])=>w(e))]);let P=ie(S);this.estimatedCommandNodeCount=M.length*2+2+j+P+1+(v===`gram-schmidt`?P:Number(v===`hpf`))+(h?1+P+ie(W(a.width,a.height))+2:0),u(r,this.estimatedCommandNodeCount)}getCommandNodes(n){let{id:r,props:i,cellCount:o,boxFilterSize:c}=this,{grid:l,panchromatic:u,multispectral:d,reference:p,method:m,parameters:_,output:y}=i,b=[u,...d,...p??[]],x=L(o);a(r,n,[_,...this.outputViews]);for(let e of b)S(r,n,e,[]);let C=n.device.limits,w=d.length,T=y.metrics,E=Math.max(w+1,m===`brovey`||m===`fast-ihs`?5:6,T?T.q4?8:7:0);e(r,E<=C.maxStorageBuffersPerShaderStage,`selected route needs ${E} storage buffers per shader stage (maxStorageBuffersPerShaderStage ${C.maxStorageBuffersPerShaderStage})`),s(r,`reduction workgroup size`,K,1,Math.min(C.maxComputeWorkgroupSizeX,C.maxComputeInvocationsPerWorkgroup)),s(r,`workgroup storage bytes`,Math.max(we,m===`gram-schmidt`?Te:0,T?Ee:0),1,C.maxComputeWorkgroupStorageSize);let D=Math.max(Math.ceil(o/t(o)),Math.ceil(o/K),m===`gram-schmidt`||T?x:0);if(s(r,`dispatch workgroup count`,D,1,C.maxComputeWorkgroupsPerDimension**3),b.some(e=>!Oe(e,o)&&!(e.storage.kind===`buffer`&&oe(e)))){let e=Ce*C.maxComputeWorkgroupsPerDimension;s(r,`raster conversion workgroup height`,Ce,1,C.maxComputeWorkgroupSizeY),s(r,`grid.width for raster stencil dispatch`,l.width,1,e),s(r,`grid.height for raster stencil dispatch`,l.height,1,e)}b.some(e=>e.storage.kind===`texture`)&&s(r,`sampled textures per shader stage`,1,1,C.maxSampledTexturesPerShaderStage),ee(n,r,[_,...this.outputViews,...b.flatMap(e=>g(e,o))],{"canonical raster plane":o*4,"packed spectra":o*Se,...m===`gram-schmidt`?{"Gram–Schmidt tile moments":x*18*4}:{},...T?{"metrics tile moments":x*23*4,"quality window moments":L(W(l.width,l.height))*7*4,"combined metrics state":120}:{}});let O=[],k=(e,t)=>{if(Oe(t,o))return t.storage.values;let i=oe(t)?se(n,`${r}-${e}`,t,o):v(n,`${r}-${e}`,t,l);return O.push(...i.nodes),i.values},A=k(`pan`,u),{spectra:j,node:M}=le(n,`${r}-multispectral`,o,d.map((e,t)=>k(`band-${t}`,e)));O.push(M);let N,P;if(m===`gram-schmidt`){let e=de(n,r,o,w,j,A,_);O.push(...e.nodes),N=e.result}else if(m===`hpf`){let{node:e,residual:t}=fe(n,r,l.width,l.height,c,A);P=t,O.push(e)}let F=f(n,`${r}-fused-spectra`,`float32x4`,o);if(O.push(pe(n,{id:r,method:m,cellCount:o,bandCount:w,spectra:j,pan:A,parameters:_,gramSchmidtMoments:N,highPassPan:P,fused:F,validity:y.validity}),...me(n,r,o,F,y.bands),...new h({id:`${r}-valid-count`,input:y.validity,output:y.status.validCount,operation:`sum`}).getCommandNodes(n)),p&&y.metrics){let e=le(n,`${r}-reference`,o,p.map((e,t)=>k(`reference-${t}`,e)));O.push(e.node,...ge(n,r,l.width,l.height,w,F,y.validity,e.spectra,_,y.metrics))}return O}};function Oe(e,t){return e.storage.kind===`buffer`&&e.format===`float32`&&e.storage.values.length===t&&e.validity===void 0&&e.noDataValue===void 0&&e.scale===void 0&&e.offset===void 0}function q(t,n,r,i,a){return e(t,r!==void 0,`${n} must be a packed ${i} view`),l(r,[i],{id:t,contributor:_e},n),o(t,n,r,a),r}var J=64,Y=40,X=2560,Z=8,Q=[`red`,`green`,`blue`,`nir`],$=[`brovey`,`fast-ihs`,`gram-schmidt`,`hpf`],ke=F({parameters:te,rebuildOn:[`method`,`boxFilterSize`],caption:`Swipe from resampled Sentinel-2 RGB to fusion with simulated PAN detail.`,async createInputs(){let{red:e,green:t,blue:n,nearInfrared:r}=await P(J,Y),i=[e,t,n,r];return{panchromatic:e.map((e,i)=>(e+t[i]+n[i]+r[i])/Q.length),multispectral:i.map(e=>{let t=J/Z,n=new Float64Array(Y/Z*t),r=e=>Math.floor(e/512)*t+Math.floor(e%J/Z);return e.forEach((e,t)=>{n[r(t)]+=e}),e.map((e,t)=>n[r(t)]/Z**2)}),reference:i}},build(e,t,n){let i=N({width:J,height:Y}),a=(t,n)=>n.map((n,r)=>e.upload(`${t}-${Q[r]}`,`float32`,n)),o=a(`input`,t.multispectral),s=a(`reference`,t.reference),c=e.upload(`pan`,`float32`,t.panchromatic),l=Q.map(t=>e.allocate(`fused-${t}`,`float32`,X)),u=e.allocate(`validity`,`uint32`,X),d=e.allocate(`parameters`,`float32`,6),f=e.allocate(`mean-spectral-angle`,`float32`,1),p=e=>e.map(({view:e},t)=>M(e,i,{id:Q[t]})),m=$[n.method];e.graph.add(new De({grid:i,panchromatic:M(c.view,i,{id:`pan`}),multispectral:p(o),reference:p(s),method:m,...m===`hpf`?{boxFilterSize:n.boxFilterSize}:{},parameters:d.view,output:{bands:l.map(({view:e})=>e),validity:u.view,status:{validCount:e.allocate(`valid-count`,`uint32`,1).view},metrics:{rmse:e.allocate(`rmse`,`float32`,Q.length).view,uiqi:e.allocate(`uiqi`,`float32`,Q.length).view,meanUiqi:e.allocate(`mean-uiqi`,`float32`,1).view,meanSpectralAngle:f.view,ergas:e.allocate(`ergas`,`float32`,1).view,q4:e.allocate(`q4`,`float32`,1).view,status:{validCount:e.allocate(`paired-valid-count`,`uint32`,1).view,spectralAngleValidCount:e.allocate(`angle-valid-count`,`uint32`,1).view}}}}));let h=(t,n,i)=>{let a=e.allocate(t,`float32x4`,X);return e.graph.add({getCommandNodes:e=>[r(e,{id:t,operation:`PansharpenRgbDisplay`,invocationCount:X,bindings:[...[`red`,`green`,`blue`].map((e,t)=>({name:e,view:n[t].view,type:`f32`,access:`read`})),...i?[{name:`mask`,view:i.view,type:`u32`,access:`read`}]:[],{name:`colors`,view:a.view,type:`f32`,access:`read_write`}],body:`
let opacity = ${i?`select(0.0, 1.0, mask[maskOffset + index] != 0u)`:`1.0`};
var rgb = vec3f(0.0);
if (opacity > 0.0) {
  rgb = clamp(1.6 * vec3f(red[redOffset + index], green[greenOffset + index], blue[blueOffset + index]), vec3f(0.0), vec3f(1.0));
}
let base = colorsOffset + 4u * index;
colors[base] = rgb.r;
colors[base + 1u] = rgb.g;
colors[base + 2u] = rgb.b;
colors[base + 3u] = opacity;`})]}),a};return{outputs:{before:h(`input-rgb`,o),after:h(`fused-rgb`,l,u),meanSpectralAngle:f},update:({injectionGain:e})=>d.write(ye(Q,{injectionGain:e,resolutionRatio:1/Z}))}},interaction:{kind:`swipe`,hint:`swipe input and fusion`,rest:[.5,.5],resolve(e,{outputs:t,values:n,peek:r}){let i=r(t.meanSpectralAngle)?.[0],a=i!==void 0&&Number.isFinite(i)?` · mean SAM ${i.toFixed(1)}°`:``;return re(e,`RGB | ${$[n.method]}${a}`)}},draw:({outputs:e,interaction:t,world:n})=>{let r=ne(t,n),i={layer:`image`,columns:J,rows:Y};return[{...i,colors:e.before,context:!0,alpha:1,clip:{side:`left`,x:r}},{...i,colors:e.after,clip:{side:`right`,x:r}}]}});export{ke as default};