import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{C as r,D as i,I as a,N as o,_ as s,j as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as f}from"./splat-camera-BetDbJH-.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{c as m,i as h,o as g,r as _,s as v}from"./fixed-point-accumulator-UHrsJ1AF.js";import{d as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as x,r as S}from"./splat-scene-BBLMb_cA.js";import{o as C,t as w}from"./splat-frame-port-TZgT9z1c.js";import{n as T}from"./define-run-CmSjKmXo.js";import{M as E,N as D}from"./pointer-overlay-BrluZLp7.js";import{i as O,n as k,s as A,t as j}from"./display-DupAEhRQ.js";import{a as M,l as N,n as P,o as ee,r as F}from"./graph-k_NDdRny.js";import{i as te}from"./scene-B2czsKer.js";import{t as ne}from"./gpu-splat-depth-variance-DiRjyfXT.js";import{t as re}from"./gpu-splat-to-dsm-Ne36Icqh.js";import{ur as ie}from"./entry-preview-BpX85BBF.js";var I=6,L=7,R=`2.0`,z=`3.0`,B=`4.0`,V=64,H=7;function U(e){return Math.max(1,Math.ceil(e/H))}function W(e,t,n,r,i){let{surface:a,validity:o,perspective:s,variance:c,varianceValidity:l,opacity:u,opacityValidity:d}=r;return b(e,{id:`${t}-prepare-${n}`,operation:t,invocationCount:i.length,bindings:[y(`surface`,a),y(`epochValidity`,o),...c?[y(`variance`,c)]:[],...l?[y(`varianceValidity`,l)]:[],...u?[y(`opacity`,u)]:[],...d?[y(`opacityValidity`,d)]:[],y(`prepared`,i,`read_write`)],declarations:x,body:`
let base = preparedOffset + 3u * index;
prepared[base] = 0.0;
prepared[base + 1u] = 0.0;
prepared[base + 2u] = 0.0;
if (epochValidity[epochValidityOffset + index] == 0u) { return; }

let observation = surface[surfaceOffset + index];
let finiteSurface = isSplatFinite(observation);
${s?`if (finiteSurface && observation <= 0.0) { return; }`:``}
let hasVariance = ${l?`varianceValidity[varianceValidityOffset + index] != 0u`:`true`};
var dispersion = 0.0;
${c?`if (hasVariance) { dispersion = variance[varianceOffset + index]; }`:``}
var finite = finiteSurface && isSplatFinite(dispersion);
var inDomain = dispersion >= 0.0;
${u?`
if (${d?`opacityValidity[opacityValidityOffset + index] != 0u`:`true`}) {
  let coverage = opacity[opacityOffset + index];
  finite = finite && isSplatFinite(coverage);
  inDomain = inDomain && coverage >= 0.0 && coverage <= 1.0;
}
`:``}
if (!finite) {
  prepared[base + 2u] = ${R};
  return;
}
if (!inDomain) {
  prepared[base + 2u] = ${z};
  return;
}
prepared[base] = observation;
prepared[base + 1u] = dispersion;
prepared[base + 2u] = select(${B}, 1.0, hasVariance);`})}function ae(e,t,n,r,i,a){return b(e,{id:`${t}-validate-color-${n}`,operation:t,invocationCount:a.length,bindings:[y(`colors`,r),...i?[y(`colorValidity`,i)]:[],y(`prepared`,a,`read_write`)],declarations:x,body:`
let state = preparedOffset + 3u * index + 2u;
if (prepared[state] == 0.0${i?` || colorValidity[colorValidityOffset + index] == 0u`:``}) {
  return;
}
let color = colorsOffset + 4u * index;
if (!isSplatFinite(colors[color]) || !isSplatFinite(colors[color + 1u]) ||
    !isSplatFinite(colors[color + 2u]) || !isSplatFinite(colors[color + 3u])) {
  prepared[state] = ${R};
}`})}function oe(e,t,n,r,i,a){let{difference:o,levelOfDetection:s,significance:c,validity:l}=n.output;return b(e,{id:`${t}-compare`,operation:t,invocationCount:a.length,bindings:[y(`before`,r),y(`after`,i),y(`parameters`,n.parameters),y(`difference`,o,`read_write`),y(`levelOfDetection`,s,`read_write`),y(`significance`,c,`read_write`),y(`validity`,l,`read_write`),y(`classified`,a,`read_write`)],declarations:`
${x}
const MAXIMUM_SIGNIFICANCE: f32 = ${fe}.0;

fn isNonnegativeFinite(value: f32) -> bool {
  return isSplatFinite(value) && value >= 0.0;
}

fn scaleNonnegative(value: f32, exponent: i32) -> f32 {
  if (value == 0.0) { return 0.0; }
  let parts = frexp(value);
  return ldexp(parts.fract, parts.exp - exponent);
}

fn getDetectionLevel(beforeVariance: f32, afterVariance: f32, registrationError: f32,
    confidence: f32) -> f32 {
  let maximumVariance = max(beforeVariance, afterVariance);
  if (maximumVariance == 0.0 && registrationError == 0.0) { return 0.0; }

  // Scale the original variances by 2^(-2 * scaleExponent). Each retains its original
  // significand when comparable in size. Sum before taking the only square root.
  var scaleExponent = -149;
  if (maximumVariance > 0.0) {
    scaleExponent = (frexp(maximumVariance).exp + 1) >> 1u;
  }
  if (registrationError > 0.0) {
    scaleExponent = max(scaleExponent, frexp(registrationError).exp);
  }
  let scaledBeforeVariance = scaleNonnegative(beforeVariance, 2 * scaleExponent);
  let scaledAfterVariance = scaleNonnegative(afterVariance, 2 * scaleExponent);
  let scaledRegistration = scaleNonnegative(registrationError, scaleExponent);
  let combinedVariance = scaledBeforeVariance + scaledAfterVariance;
  let normalizedDeviation = sqrt(combinedVariance + scaledRegistration * scaledRegistration);
  let multiplier = frexp(confidence);
  let product = frexp(normalizedDeviation * multiplier.fract);
  let exponent = product.exp + scaleExponent + multiplier.exp;
  if (exponent > 128) { return -1.0; }
  return ldexp(product.fract, exponent);
}

fn getSignificance(change: f32, detectionLevel: f32, confidence: f32) -> f32 {
  if (change == 0.0) { return 0.0; }
  let direction = select(-1.0, 1.0, change > 0.0);
  if (detectionLevel == 0.0) { return direction * MAXIMUM_SIGNIFICANCE; }
  // Divide only normalized mantissas. A tiny level cannot underflow the divisor or overflow z.
  let numerator = frexp(abs(change));
  let multiplier = frexp(confidence);
  let divisor = frexp(detectionLevel);
  if (divisor.fract == 0.0) { return direction * MAXIMUM_SIGNIFICANCE; }
  let quotient = frexp(numerator.fract * multiplier.fract / divisor.fract);
  let exponent = numerator.exp + multiplier.exp - divisor.exp + quotient.exp;
  if (exponent > 20) { return direction * MAXIMUM_SIGNIFICANCE; }
  return direction * min(MAXIMUM_SIGNIFICANCE, ldexp(quotient.fract, exponent));
}
`,body:`
let beforeBase = beforeOffset + 3u * index;
let afterBase = afterOffset + 3u * index;
let beforeState = before[beforeBase + 2u];
let afterState = after[afterBase + 2u];
difference[differenceOffset + index] = 0.0;
levelOfDetection[levelOfDetectionOffset + index] = 0.0;
significance[significanceOffset + index] = 0.0;
validity[validityOffset + index] = 0u;
classified[classifiedOffset + index] = 5u;
if (beforeState == ${R} || afterState == ${R}) {
  classified[classifiedOffset + index] = ${I}u;
  return;
}
if ((beforeState == 0.0 && afterState == 0.0) ||
    beforeState == ${z} || afterState == ${z}) { return; }

let confidence = parameters[parametersOffset];
let registrationError = parameters[parametersOffset + 1u];
let detectionFloor = parameters[parametersOffset + 2u];
let colorThreshold = parameters[parametersOffset + 3u];
let cellArea = parameters[parametersOffset + 4u];
if (!isSplatFinite(confidence) ||
    confidence < 0x1p-126f || !isNonnegativeFinite(registrationError) ||
    !isNonnegativeFinite(detectionFloor) || !isNonnegativeFinite(colorThreshold) ||
    !isNonnegativeFinite(cellArea)) {
  return;
}
if (beforeState == 0.0) {
  classified[classifiedOffset + index] = 3u;
  return;
}
if (afterState == 0.0) {
  classified[classifiedOffset + index] = 4u;
  return;
}

let change = after[afterBase] - before[beforeBase];
if (!isSplatFinite(change)) { return; }
if (beforeState == ${B} || afterState == ${B}) {
  difference[differenceOffset + index] = change;
  classified[classifiedOffset + index] = ${L}u;
  return;
}
let computedLevel = getDetectionLevel(before[beforeBase + 1u], after[afterBase + 1u],
  registrationError, confidence);
if (!isSplatFinite(computedLevel) || computedLevel < 0.0) { return; }
let detectionLevel = max(detectionFloor, computedLevel);
var changeCode = 0u;
if (change > detectionLevel) { changeCode = 1u; }
if (change < -detectionLevel) { changeCode = 2u; }
classified[classifiedOffset + index] = changeCode;
difference[differenceOffset + index] = change;
levelOfDetection[levelOfDetectionOffset + index] = detectionLevel;
significance[significanceOffset + index] = getSignificance(change, detectionLevel, confidence);
validity[validityOffset + index] = 1u;`})}function se(e,t,n,r,i,a){let{colorDifference:o,colorChanged:s}=n.output,c=n.before.colorValidity,l=n.after.colorValidity;return b(e,{id:`${t}-color`,operation:t,invocationCount:a.length,bindings:[y(`before`,r),y(`after`,i),...c?[y(`beforeMask`,c)]:[],...l?[y(`afterMask`,l)]:[],y(`classified`,a),y(`parameters`,n.parameters),...o?[y(`colorDifference`,o,`read_write`)]:[],...s?[y(`colorChanged`,s,`read_write`)]:[]],declarations:`
${x}
const MAXIMUM_COLOR_DISTANCE: f32 = 0x1.fffffep127f;

fn getColorDistance(delta: vec3f) -> f32 {
  let absolute = abs(delta);
  let largest = max(max(absolute.x, absolute.y), absolute.z);
  if (largest == 0.0) { return 0.0; }
  if (!isSplatFinite(largest)) { return -1.0; }
  let scaleExponent = max(frexp(largest).exp, -126);
  let normalized = frexp(length(ldexp(absolute, vec3i(-scaleExponent))));
  let exponent = normalized.exp + scaleExponent;
  if (exponent > 128) { return -1.0; }
  return ldexp(normalized.fract, exponent);
}`,body:`
let code = classified[classifiedOffset + index];
var distance = 0.0;
var exceeds = false;
let hasSurfacePair = code <= 2u || code == ${L}u;
if (hasSurfacePair${c?` && beforeMask[beforeMaskOffset + index] != 0u`:``}${l?` && afterMask[afterMaskOffset + index] != 0u`:``}) {
  let beforeWord = beforeOffset + 4u * index;
  let afterWord = afterOffset + 4u * index;
  let beforeColor = vec3f(before[beforeWord], before[beforeWord + 1u], before[beforeWord + 2u]);
  let afterColor = vec3f(after[afterWord], after[afterWord + 1u], after[afterWord + 2u]);
  let measuredDistance = getColorDistance(afterColor - beforeColor);
  let finite = isSplatFinite(measuredDistance) && measuredDistance >= 0.0;
  distance = select(MAXIMUM_COLOR_DISTANCE, measuredDistance, finite);
  exceeds = !finite || distance > parameters[parametersOffset + 3u];
}
${o?`colorDifference[colorDifferenceOffset + index] = distance;`:``}
${s?`colorChanged[colorChangedOffset + index] =
  u32(code == 0u && exceeds);`:``}`})}function ce(e,t,n,r,i,a,o,s,c,l){let{changeClass:u,difference:d}=n.output,f=`${t}-${r}`,p=m(s.length);return[b(e,{id:`${f}-terms`,operation:t,invocationCount:s.length,bindings:[y(`changeClass`,u),y(`difference`,d),y(`parameters`,n.parameters),y(`terms`,s,`read_write`)],body:`
var volume = 0.0;
if (changeClass[changeClassOffset + index] == ${i}u) {
  volume = difference[differenceOffset + index] * parameters[parametersOffset + 4u];
}
terms[termsOffset + index] = volume;`}),...g(e,{id:`${f}-scale`,operation:t,values:s,scale:c}),h(e,{id:`${f}-clear`,operation:t,words:l}),b(e,{id:`${f}-accumulate`,operation:t,invocationCount:s.length,workgroupSize:V,guardIndex:!1,bindings:[y(`terms`,s),y(`scale`,c),y(`words`,l,`atomic`)],declarations:`
${_}
${v(`words`)}
var<workgroup> partials: array<vec4u, ${V}>;
`,body:`
let lane = localInvocationIndex;
var entry = vec4u(0u);
if (index < INVOCATION_COUNT) {
  let value = terms[termsOffset + index];
  if ((bitcast<u32>(value) & 0x7fffffffu) >= 0x7f800000u) {
    entry.w = 1u;
  } else {
    let unit = getFixedPointUnitExponent(scale[scaleOffset], ${p}u);
    entry = vec4u(quantizeFixedPoint(value, unit), 0u);
  }
}
partials[lane] = entry;
workgroupBarrier();
// Workgroup tree, then one integer atomic add per group to limit global contention.
for (var stride = ${V/2}u; stride > 0u; stride /= 2u) {
  if (lane < stride) {
    let left = partials[lane];
    let right = partials[lane + stride];
    partials[lane] = vec4u(addFixedPoint(left.xyz, right.xyz), left.w | right.w);
  }
  workgroupBarrier();
}
if (lane == 0u) {
  let total = partials[0];
  addFixedPointToWords(0u, total.xyz);
  if (total.w != 0u) { atomicOr(&words[wordsOffset + 3u], total.w); }
}`}),b(e,{id:`${f}-publish`,operation:t,invocationCount:1,bindings:[y(`scale`,c),y(`words`,l),y(`volume`,o,`read_write`)],declarations:_,body:`
let unit = getFixedPointUnitExponent(scale[scaleOffset], ${p}u);
var value = getFixedPointFloat(vec3u(words[wordsOffset], words[wordsOffset + 1u], words[wordsOffset + 2u]), unit);
if (words[wordsOffset + 3u] != 0u) {
  var infinityBits = ${a};
  value = bitcast<f32>(infinityBits);
}
volume[volumeOffset] = value;`})]}function le(e,n,r,i){let{output:a}=r,{status:o,changeClass:s}=a,c=t(e,`${n}-before`,`float32x3`,i),l=t(e,`${n}-after`,`float32x3`,i),u=t(e,`${n}-classified`,`uint32`,i),d=[[`changedCount`,o.changedCount,`code >= 1u && code <= 4u`],[`gainCount`,o.gainCount,`code == 1u`],[`lossCount`,o.lossCount,`code == 2u`],[`nonfinitePixelCount`,o.nonfinitePixelCount,`code == ${I}u`]].map(([r,a,o])=>({name:r,view:a,predicate:o,flags:t(e,`${n}-${r}-flags`,`uint32`,i)})),f=[W(e,n,`before`,r.before,c),W(e,n,`after`,r.after,l)];for(let[t,{colors:i,colorValidity:a},o]of[[`before`,r.before,c],[`after`,r.after,l]])i&&f.push(ae(e,n,t,i,a,o));f.push(oe(e,n,r,c,l,u),b(e,{id:`${n}-classes`,operation:n,invocationCount:i,bindings:[y(`classified`,u),y(`changeClass`,s,`read_write`),...d.map(({name:e,flags:t})=>y(e,t,`read_write`))],body:`
let code = classified[classifiedOffset + index];
changeClass[changeClassOffset + index] = min(code, 5u);
${d.map(({name:e,predicate:t})=>`${e}[${e}Offset + index] = u32(${t});`).join(`
`)}`}));for(let{name:t,view:r,flags:i}of d)f.push(...new p({id:`${n}-${t}`,input:i,output:r,operation:`sum`}).getCommandNodes(e));let m=o.candidateOverflow;if(m)for(let t=0;t<U(r.lossPorts.length);t++){let i=t*H,a=r.lossPorts.slice(i,i+H),o=a.map(({completeValue:e},t)=>`loss${t}[loss${t}Offset] != ${e}u`);t>0&&o.unshift(`candidateOverflow[candidateOverflowOffset] != 0u`),f.push(b(e,{id:`${n}-candidate-overflow-${t}`,operation:n,invocationCount:1,bindings:[...a.map(({view:e},t)=>y(`loss${t}`,e)),y(`candidateOverflow`,m,`read_write`)],body:`candidateOverflow[candidateOverflowOffset] = ${o.length?`u32(${o.join(` || `)})`:`0u`};`}))}if((a.colorDifference||a.colorChanged)&&r.before.colors&&r.after.colors&&f.push(se(e,n,r,r.before.colors,r.after.colors,u)),o.gainVolume||o.lossVolume){let a=t(e,`${n}-volume-terms`,`float32`,i),s=t(e,`${n}-volume-scale`,`uint32`,1),c=t(e,`${n}-volume-words`,`uint32`,4);for(let[t,i,l,u]of[[`gainVolume`,o.gainVolume,1,`0x7f800000u`],[`lossVolume`,o.lossVolume,2,`0xff800000u`]])i&&f.push(...ce(e,n,r,t,l,u,i,a,s,c))}return f}var G=`gpu-splat-change-detection`,ue=2**-126,de=4194304,fe=1e6;function K(e={}){let{confidenceMultiplier:t=1.96,registrationError:n=0,minimumLevelOfDetection:r=0,colorChangeThreshold:i=.05,cellArea:a=0}=e;for(let[e,o,s]of[[`confidenceMultiplier`,t,ue],[`registrationError`,n,0],[`minimumLevelOfDetection`,r,0],[`colorChangeThreshold`,i,0],[`cellArea`,a,0]])u(G,e,o,s);return new Float32Array([t,n,r,i,a])}var q=[`candidateOverflow`,`overflow`,`complete`,`precisionCullCount`],pe=[`difference`,`levelOfDetection`,`significance`,`changeClass`,`validity`,`colorDifference`,`colorChanged`],J=[`changedCount`,`gainCount`,`lossCount`,`nonfinitePixelCount`,`candidateOverflow`,`gainVolume`,`lossVolume`];function Y(e,t){return[[`${t}.surface`,e.surface,`float32`],[`${t}.validity`,e.validity,`uint32`],...e.variance===void 0?[]:[[`${t}.variance`,e.variance,`float32`]],...e.varianceValidity===void 0?[]:[[`${t}.varianceValidity`,e.varianceValidity,`uint32`]],...e.opacity===void 0?[]:[[`${t}.opacity`,e.opacity,`float32`]],...e.opacityValidity===void 0?[]:[[`${t}.opacityValidity`,e.opacityValidity,`uint32`]],...e.colors===void 0?[]:[[`${t}.colors`,e.colors,`float32x4`]],...e.colorValidity===void 0?[]:[[`${t}.colorValidity`,e.colorValidity,`uint32`]]]}function X(t,r,i,a){let s=i[r],l=`varianceRaster`in s,u=s.depthRaster,d=u&&n(u,[`width`,`height`,`cameraKind`,`cameraParameters`,`depthKind`,`splatDepth`,`statistic`,`depth`,`validity`,`status`]),f=s.varianceRaster,p=f&&n(f,[`width`,`height`,`cameraKind`,`cameraParameters`,`depthKind`,`splatDepth`,`variance`,`validity`,`status`]),m=p?.variance;e(t,p===void 0&&!l||m!=null,`${r}.varianceRaster.variance must be given when varianceRaster is supplied`);let h=d?.statistic,g=d?.status,_=p?.status,v=i.surfaceKind===`depth`?i[r]:void 0,y=d?.cameraKind??(v&&`cameraKind`in v?v.cameraKind:void 0),b=d?.depthKind??(v&&`depthKind`in v?v.depthKind:void 0),x=d?.splatDepth??(`splatDepth`in s?s.splatDepth:void 0),S=[],w=[];i.surfaceKind===`depth`?(e(t,b===`z`,`${r}.depthKind must be 'z' for change detection`),e(t,y===`perspective`||y===`orthographic`,`${r}.cameraKind must be 'perspective' or 'orthographic'`)):e(t,d===void 0,`${r}.depthRaster requires surfaceKind 'depth'`),(i.surfaceKind===`depth`||x!==void 0||p)&&e(t,x===`center`||x===`ray-maximum`,`${r}.splatDepth must be 'center' or 'ray-maximum'`);for(let[n,a]of[[`depthRaster`,d],[`varianceRaster`,p]]){if(!a)continue;e(t,a.width===i.width&&a.height===i.height,`${r}.${n} must match width and height`);let s=`${r}.${n}.cameraParameters`;c(a.cameraParameters,[`float32`],`${t} ${s}`),o(t,s,a.cameraParameters,24),S.push([s,a.cameraParameters])}p&&(e(t,s.variance===void 0&&s.varianceValidity===void 0&&s.varianceStatus===void 0,`${r}.varianceRaster supplies its own variance, varianceValidity and varianceStatus`),e(t,p.depthKind===`z`&&p.cameraKind===(y??`orthographic`)&&p.splatDepth===x,`${r}.varianceRaster must match the surface camera kind, z units and splatDepth`),e(t,p.validity!=null,`${r}.varianceRaster.validity must be given`),e(t,_!=null,`${r}.varianceRaster.status must be given`)),d&&(e(t,s.surface===void 0&&s.validity===void 0&&s.surfaceStatus===void 0,`${r}.depthRaster supplies its own surface, validity and surfaceStatus`),e(t,h===`first-surface`||h===`expected`||h===`median`||h===`maximum-weight`,`${r}.depthRaster.statistic must be expected, median, first-surface or maximum-weight`),e(t,g!=null,`${r}.depthRaster.status must be given`));let T=d?.depth??s.surface,E=d?.validity??s.validity;e(t,T!=null,`${r}.surface must be given`),e(t,E!=null,`${r}.validity must be given`);let D={surface:T,validity:E,perspective:y===`perspective`,variance:m??s.variance,varianceValidity:p?.validity??s.varianceValidity,opacity:s.opacity,opacityValidity:s.opacityValidity,colors:s.colors,colorValidity:s.colorValidity};for(let[n,i,a,o]of[[`variance`,`varianceValidity`,D.variance,D.varianceValidity],[`opacity`,`opacityValidity`,D.opacity,D.opacityValidity],[`colors`,`colorValidity`,D.colors,D.colorValidity]])e(t,o===void 0||a!==void 0,`${r}.${i} requires ${r}.${n}`);let O=[[`status`,s.status],[d?`depthRaster.status`:`surfaceStatus`,g??s.surfaceStatus],[p?`varianceRaster.status`:`varianceStatus`,_??s.varianceStatus],[`opacityStatus`,s.opacityStatus],[`colorStatus`,s.colorStatus]];for(let[e,n]of O){let i=`${r}.${e}`,o=a(i,n,q);e===`depthRaster.status`&&C(t,i,o);for(let[e,t]of Object.entries(o))t!==void 0&&!q.some(t=>t===e)&&S.push([`${i}.${e}`,t]);for(let e of q){let t=o[e];t!==void 0&&w.push({path:`${i}.${e}`,view:t,completeValue:+(e===`complete`)})}}return{input:Object.freeze(D),lossPorts:w,metadataViews:S,splatDepth:x,cameraKind:y,statistic:h}}function Z(e){return a(e)}var me=class{id;estimatedCommandNodeCount;props;pixelCount;bindingViews;metadataViews;constructor(t){let r=n(t,[`id`,`width`,`height`,`surfaceKind`,`before`,`after`,`parameters`,`output`]),i=r.id??G;this.id=i;let{width:a,height:u,surfaceKind:d,parameters:p}=r;f(i,a,u);let m=a*u;this.pixelCount=m,s(i,`width * height`,m,1,de,`GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS`),e(i,d===`elevation`||d===`depth`,`surfaceKind must be 'elevation' or 'depth'`),e(i,r.before!=null,`before must be given`),e(i,r.after!=null,`after must be given`),e(i,r.output!=null,`output must be given`);let h=r.output.status;S(i,h,J);let g=n(h,J),_=n(r.output,pe),v=Object.freeze({..._,status:g}),y=v.colorDifference!==void 0||v.colorChanged!==void 0,b=Number(g.gainVolume!==void 0)+Number(g.lossVolume!==void 0);e(i,b===0||d===`elevation`,`output.status.gainVolume and output.status.lossVolume require surfaceKind 'elevation'`);let x=w(i),C=X(i,`before`,r,x),T=X(i,`after`,r,x),E=C.input,D=T.input;e(i,!y||E.colors!==void 0&&D.colors!==void 0,`output.colorDifference and output.colorChanged require before.colors and after.colors`),e(i,C.cameraKind===T.cameraKind&&(C.splatDepth===void 0||T.splatDepth===void 0||C.splatDepth===T.splatDepth),`before and after must use the same camera kind and splatDepth`),e(i,C.statistic===void 0||T.statistic===void 0||C.statistic===T.statistic,`before.depthRaster.statistic and after.depthRaster.statistic must match when both are supplied`);let O=[...C.lossPorts,...T.lossPorts];e(i,O.length===0||g.candidateOverflow!==void 0,`output.status.candidateOverflow is required when before or after supplies loss evidence`);let k=[...Y(E,`before`).map(([e,t,n])=>[e,t,n,m]),...Y(D,`after`).map(([e,t,n])=>[e,t,n,m]),...O.map(({path:e,view:t})=>[e,t,`uint32`,1]),[`parameters`,p,`float32`,5]],A=[[`output.difference`,v.difference,`float32`,m],[`output.levelOfDetection`,v.levelOfDetection,`float32`,m],[`output.significance`,v.significance,`float32`,m],[`output.changeClass`,v.changeClass,`uint32`,m],[`output.validity`,v.validity,`uint32`,m],...v.colorDifference===void 0?[]:[[`output.colorDifference`,v.colorDifference,`float32`,m]],...v.colorChanged===void 0?[]:[[`output.colorChanged`,v.colorChanged,`uint32`,m]],[`output.status.changedCount`,g.changedCount,`uint32`,1],[`output.status.gainCount`,g.gainCount,`uint32`,1],[`output.status.lossCount`,g.lossCount,`uint32`,1],[`output.status.nonfinitePixelCount`,g.nonfinitePixelCount,`uint32`,1],...g.candidateOverflow===void 0?[]:[[`output.status.candidateOverflow`,g.candidateOverflow,`uint32`,1]],...g.gainVolume===void 0?[]:[[`output.status.gainVolume`,g.gainVolume,`float32`,1]],...g.lossVolume===void 0?[]:[[`output.status.lossVolume`,g.lossVolume,`float32`,1]]],j=[...k,...A];for(let[e,t,n,r]of j)c(t,[n],`${i} ${e}`),o(i,e,t,r);let M=[...C.metadataViews,...T.metadataViews],N=new Map([...k,...M].map(([e,t])=>[Z(t),e]));for(let[t,n]of A){let r=Z(n),a=N.get(r);e(i,a===void 0,`${t} and ${a} must use distinct buffers`),N.set(r,t)}this.bindingViews=Object.fromEntries(j.map(([e,t])=>[e,t])),this.metadataViews=M.map(([,e])=>e),this.props=Object.freeze({parameters:p,output:v,before:E,after:D,lossPorts:O});let P=1+Math.max(1,Math.ceil(Math.log2(m)/8));this.estimatedCommandNodeCount=4+4*P+Number(y)+Number(E.colors!==void 0)+Number(D.colors!==void 0)+(g.candidateOverflow?U(O.length):0)+6*b,l(i,this.estimatedCommandNodeCount)}getCommandNodes(e){return i(this.id,e,this.metadataViews),d(e,this.id,this.bindingViews),r(e.device,this.id,`epoch validation scratch`,this.pixelCount*12,`reduce width * height`),le(e,this.id,this.props,this.pixelCount)}};function he(e){let t=e.positions.slice();for(let n=0;n<e.count;n++){let e=t[n*3],r=t[n*3+1],i=Q(Math.hypot((e+153)/115,(r+42)/90)),a=Q(Math.hypot((e-132)/115,(r-191)/85));t[n*3+2]+=26*a-32*i}return{...e,positions:t}}function Q(e){let t=Math.max(0,Math.min(1,(1-e)/.6));return t*t*(3-2*t)}function $(e,t,n,r){let{scene:i}=N(e,n,t),a=r.width,o=r.height,s=a*o,c=P(e,{id:`${t}-frame`,scene:i,cameraKind:`orthographic`,width:a,height:o,pairsPerRow:4});c.writeCamera(M(n,r));let l=e.allocate(`${t}-elevations`,`float32`,s),u=e.allocate(`${t}-validity`,`uint32`,s),d=F(e,`${t}-dsm`,[`validCount`,`candidateOverflow`]),f=`ray-maximum`;e.graph.add(new re({id:`${t}-dsm`,frame:c.port,scene:i,splatDepth:f,output:{elevations:l.view,validity:u.view,status:d.views}}));let p=e.allocate(`${t}-variance`,`float32`,s),m=e.allocate(`${t}-variance-validity`,`uint32`,s),h=F(e,`${t}-variance`,[`ambiguousCount`,`candidateOverflow`]),g=new ne({id:`${t}-variance`,frame:c.port,scene:i,splatDepth:f,depthKind:`z`,output:{variance:p.view,validity:m.view,status:h.views}});return e.graph.add(g),{elevations:l,validity:u,epoch:{surface:l.view,validity:u.view,surfaceStatus:d.views,splatDepth:f,varianceRaster:g.port}}}function ge(e,t,n){let r=e.allocate(`change-display`,`float32`,t.length);return k(e,{id:`change-display-mask`,count:t.length,bindings:{difference:{buffer:t,type:`f32`,access:`read`},classes:{buffer:n,type:`u32`,access:`read`},display:{buffer:r,type:`f32`,access:`read_write`}},body:`let cellClass = classes[classesOffset + index];
var value = ${j};
if (cellClass == 1u || cellClass == 2u) {
  value = difference[differenceOffset + index];
}
display[displayOffset + index] = value;`}),r}var _e=96,ve=T({parameters:ie,caption:`Synthetic surveys. Beyond the local limit, blue marks the slump and red the embankment.`,createInputs:({aspect:e,world:t})=>{let n=te(e),r=ee(n,_e),i=new Float32Array(r.width*r.height*2);for(let e=0;e<r.height;e++)for(let n=0;n<r.width;n++)i.set(A(r,t,n,e),(e*r.width+n)*2);return{before:n,after:he(n),grid:r,cells:D(i),lastCell:-1}},build(e,{before:t,after:n,grid:r}){let{width:i,height:a}=r,o=i*a,s=$(e,`before`,t,r),c=$(e,`after`,n,r),l=e.upload(`change-settings`,`float32`,K()),u=e.allocate(`difference`,`float32`,o),d=e.allocate(`level-of-detection`,`float32`,o),f=e.allocate(`change-class`,`uint32`,o),p=F(e,`change`,[`changedCount`,`gainCount`,`lossCount`,`nonfinitePixelCount`,`candidateOverflow`]);return e.graph.add(new me({width:i,height:a,surfaceKind:`elevation`,before:s.epoch,after:c.epoch,parameters:l.view,output:{difference:u.view,levelOfDetection:d.view,significance:e.allocate(`significance`,`float32`,o).view,changeClass:f.view,validity:e.allocate(`validity`,`uint32`,o).view,status:p.views}})),{outputs:{elevation:O(e,`before-display`,s.elevations,s.validity),change:ge(e,u,f),difference:u,levelOfDetection:d,changeClass:f,candidateOverflow:p.buffers.candidateOverflow},update:({minimumLevelOfDetection:e,registrationError:t})=>l.write(K({minimumLevelOfDetection:e,registrationError:t}))}},interaction:{kind:`probe`,hint:`probe elevation change`,rest:[.58,.3],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let{grid:a,cells:o}=t,s=E(o,e.x,e.y,t.lastCell);t.lastCell=s;let c=A(a,r,s%a.width,Math.floor(s/a.width)),l=i(n.difference)?.[s],u=i(n.levelOfDetection)?.[s],d=i(n.changeClass)?.[s],f=i(n.candidateOverflow)?.[0],p=`comparison unavailable`;return f===void 0?p=`loss status unavailable`:d===3?p=`surface appeared`:d===4?p=`surface disappeared`:d===5?p=`no comparison`:d!==void 0&&d>=0&&d<=2&&l!==void 0&&u!==void 0&&(p=`${f?`Δ`:`difference `}${`${l>0?`+`:``}${l.toFixed(1)}`} m · limit ${u.toFixed(1)} m`),{glyphs:[{shape:`crosshair`,at:c}],readout:`${f?`(overflow) `:``}${p}`}}},draw:({inputs:{grid:e},outputs:t})=>[{layer:`raster`,values:t.elevation,columns:e.width,rows:e.height,context:!0,range:[-130,480],hillshade:.52,elevation:.05,smoothing:!0},{layer:`raster`,values:t.change,columns:e.width,rows:e.height,ramp:`diverging`,range:[-52,52]}]});export{ve as default};