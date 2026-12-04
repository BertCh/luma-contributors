import{R as e,rt as t}from"./dist-DkmyNt-b.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{t as r}from"./gpu-raster-DyQ7IG51.js";import{d as i,n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{a as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{N as c,O as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as m,s as h,t as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as _,i as v}from"./raster-band-utils-CSuUYOxG.js";import{r as y}from"./raster-storage-preflight-7PdhsIKy.js";import{t as b}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as x}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{t as S}from"./scaled-quotient-wgsl-UDyhQag6.js";import{a as C,n as w}from"./raster-grid-metadata-DO6MhI3g.js";import{l as T}from"./wgsl-common-BKrfDSni.js";import{a as E,r as D,t as O}from"./raster-kernel-utils-DFXVd3el.js";import{t as k}from"./representation-error-exact-wgsl-DsBlr1-6.js";import{t as A}from"./raster-band-CkYV6eRc.js";import{t as j}from"./gpu-raster-grid-Czdi1kaA.js";import{n as M}from"./define-run-CmSjKmXo.js";import{Rc as N}from"./entry-preview-BpX85BBF.js";import{t as P}from"./bands-B1XJ904f.js";import{i as F,r as I}from"./gestures-1xRYRQUE.js";var L=2**20,R=[`invalidCount`,`unresolvedCount`],z=`GPURasterSpectralClassification`;function B(e){return e.storage.kind!==`buffer`||e.format!==`float32`||e.noDataValue!==void 0||e.scale!==void 0||e.offset!==void 0}function V(e){return e*38*32}var H=`
const MEAN_DIGIT_COUNT = 38u;
const MEAN_PARTITION_COUNT = 32u;

fn getDigitBase(classIndex: u32, partitionIndex: u32) -> u32 {
  return meanDigitsOffset + (classIndex * MEAN_PARTITION_COUNT + partitionIndex) * MEAN_DIGIT_COUNT;
}
`,U=`
${H}

fn addSpectralMeanSample(classIndex: u32, partitionIndex: u32, value: f32) {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(1u, exponent) - 1u;
  let base = getDigitBase(classIndex, partitionIndex) + shift / 8u;
  let packed = significand << (shift % 8u);
  let sign = select(1i, -1i, (bits & 0x80000000u) != 0u);
  for (var digit = 0u; digit < 4u; digit++) {
    let contribution = i32((packed >> (8u * digit)) & 255u) * sign;
    if (contribution != 0i) { atomicAdd(&meanDigits[base + digit], contribution); }
  }
}
`,W=`
${H}
${k}

const FIRST_MEAN_BIT = EXACT_UNIT_OFFSET - 149u;
const MEAN_SIGN_BIT = FIRST_MEAN_BIT + MEAN_DIGIT_COUNT * 8u;

fn getSpectralMeanBits(classIndex: u32, count: u32) -> u32 {
  var exactSum: ExactErrorWords;
  var carry = 0i;
  for (var digit = 0u; digit < MEAN_DIGIT_COUNT; digit++) {
    var combined = carry;
    for (var partitionIndex = 0u; partitionIndex < MEAN_PARTITION_COUNT; partitionIndex++) {
      combined += meanDigits[getDigitBase(classIndex, partitionIndex) + digit];
    }
    let digitValue = bitcast<u32>(combined) & 255u;
    carry = (combined - i32(digitValue)) / 256i;
    let bitIndex = FIRST_MEAN_BIT + digit * 8u;
    let wordIndex = bitIndex / 32u;
    let wordShift = bitIndex % 32u;
    exactSum[wordIndex] |= digitValue << wordShift;
    if (wordShift > 24u) {
      exactSum[wordIndex + 1u] |= digitValue >> (32u - wordShift);
    }
  }
  if (carry < 0i) {
    exactSum[MEAN_SIGN_BIT / 32u] |= ~((1u << (MEAN_SIGN_BIT % 32u)) - 1u);
    for (var wordIndex = MEAN_SIGN_BIT / 32u + 1u; wordIndex < EXACT_WORD_COUNT; wordIndex++) {
      exactSum[wordIndex] = 0xffffffffu;
    }
  }
  return encodeExactMean(exactSum, count);
}
`,G=`
${x}

fn addSpectralSquare(sum: PlanarDistanceValue, value: PlanarDistanceValue) -> PlanarDistanceValue {
  return addPlanarDistanceValues(sum, multiplyPlanarDistanceValues(value, value));
}

fn getSpectralLength(squared: PlanarDistanceValue) -> f32 {
  if (squared.significand == 0.0) { return 0.0; }
  let oddExponent = squared.exponent & 1;
  let root = sqrt(ldexp(squared.significand, oddExponent));
  return convertPlanarDistanceValue(
    getPlanarDistanceValue(root, (squared.exponent - oddExponent) / 2));
}
`,K=`
fn getSquaredDistance(query: ptr<function, Spectrum>, meanIndex: u32) -> PlanarDistanceValue {
  var squared = PlanarDistanceValue(0.0, 0);
  // BAND_COUNT is capped at construction.
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let difference = getPlanarDistanceDifference((*query)[bandIndex], means[meanIndex + bandIndex]);
    squared = addSpectralSquare(squared, difference);
  }
  return squared;
}

fn isShorter(first: PlanarDistanceValue, second: PlanarDistanceValue) -> bool {
  if (second.significand == 0.0) { return false; }
  return first.significand == 0.0 || first.exponent < second.exponent ||
    (first.exponent == second.exponent && first.significand < second.significand);
}
`,q=`
${S}

fn normalizeSpectrum(spectrum: ptr<function, Spectrum>, peak: f32) {
  var squares = 0.0;
  // Scaling makes at least one component +/-1 and bounds the sum in [1, BAND_COUNT].
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let scaled = getScaledQuotient((*spectrum)[bandIndex], peak, 1.0, 0);
    (*spectrum)[bandIndex] = scaled;
    squares += scaled * scaled;
  }
  let norm = sqrt(squares);
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    (*spectrum)[bandIndex] /= norm;
  }
}
`,J=`
${q}
${T}
fn getAngle(query: ptr<function, Spectrum>, meanIndex: u32) -> f32 {
  if (!finite(means[meanIndex])) { return missing(); }
  var differenceSquares = PlanarDistanceValue(0.0, 0);
  var sumSquares = PlanarDistanceValue(0.0, 0);
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let queryValue = (*query)[bandIndex];
    let meanValue = means[meanIndex + bandIndex];
    differenceSquares = addSpectralSquare(
      differenceSquares, getPlanarDistanceValue(queryValue - meanValue, 0));
    sumSquares = addSpectralSquare(
      sumSquares, getPlanarDistanceValue(queryValue + meanValue, 0));
  }
  // Unit-vector chord lengths are 2*sin(angle/2) and 2*cos(angle/2).
  return 2.0 * guardedAtan2(getSpectralLength(differenceSquares), getSpectralLength(sumSquares));
}
`;function Y(e,t,n,r){let{bands:a,classCount:o,grid:s,method:c,output:l,zones:u}=n,d=z,f=c===`spectral-angle`,p=i(e,`${t}-spectra`,`float32`,r*a.length),m=i(e,`${t}-usable-zones`,`uint32`,r),_=i(e,`${t}-peak`,`float32`,r),y=i(e,`${t}-mean-digits`,`sint32`,V(o)),x=l.status?.unresolvedCount?i(e,`${t}-unresolved`,`uint32`,r):void 0,S=[];for(let[n,i]of a.entries()){let a=`${t}-band-${n}`,o=v(e,a,i,s,B(i)),c=o.band.validity;S.push(...o.nodes,h(e,{id:`${a}-pack`,operation:d,invocationCount:r,declarations:O,bindings:[E(`bandValues`,o.band.storage.values),...c?[E(`bandValidity`,c)]:[],E(`spectra`,p,!0)],body:`
  let value = bandValues[bandValuesOffset + index];
  let usable = finite(value)${c?` && bandValidity[bandValidityOffset + index] != 0u`:``};
  spectra[spectraOffset + ${n*r}u + index] = select(missing(), value, usable);`}))}let C=`
const BAND_COUNT = ${a.length}u;
const CELL_COUNT = ${r}u;
const CLASS_COUNT = ${o}u;
const NO_CLASS = 0xffffffffu;
alias Spectrum = array<f32, ${a.length}>;
`;S.push(h(e,{id:`${t}-eligible-spectra`,operation:d,invocationCount:r,declarations:`${O}${C}`,bindings:[E(`spectra`,p),E(`zones`,u),E(`usableZones`,m,!0),E(`pixelPeak`,_,!0)],body:`
  var peak = 0.0;
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let value = spectra[spectraOffset + bandIndex * CELL_COUNT + index];
    if (!finite(value)) {
      peak = -1.0;
      break;
    }
    peak = max(peak, abs(value));
  }
  pixelPeak[pixelPeakOffset + index] = peak;
  usableZones[usableZonesOffset + index] = select(NO_CLASS, zones[zonesOffset + index], peak >= 0.0);`}),...new b({id:`${t}-training-count`,keys:m,output:l.classCounts}).getCommandNodes(e));for(let n=0;n<a.length;n++){let i=`${t}-training-band-${n}`;S.push(g(e,{id:`${i}-clear-digits`,operation:d,view:y,type:`i32`,value:`0i`}),h(e,{id:`${i}-accumulate`,operation:d,invocationCount:r,declarations:`${C}${U}`,bindings:[E(`usableZones`,m),E(`spectra`,p),{name:`meanDigits`,view:y,type:`atomic<i32>`,access:`read_write`}],body:`
  let classIndex = usableZones[usableZonesOffset + index];
  if (classIndex < CLASS_COUNT) {
    let value = spectra[spectraOffset + ${n*r}u + index];
    addSpectralMeanSample(classIndex, workgroupIndex % MEAN_PARTITION_COUNT, value);
  }`}),h(e,{id:`${i}-publish`,operation:d,invocationCount:o,declarations:`${C}${W}`,bindings:[E(`classCounts`,l.classCounts),E(`meanDigits`,y),{name:`meanBits`,view:l.mean,type:`u32`,access:`read_write`}],body:`
  let count = classCounts[classCountsOffset + index];
  var bits = 0x7fc00000u;
  if (count != 0u) {
    bits = getSpectralMeanBits(index, count);
  }
  meanBits[meanBitsOffset + index * BAND_COUNT + ${n}u] = bits;`}))}let w=l.mean;if(f){let n=i(e,`${t}-class-directions`,`float32`,o*a.length);S.push(h(e,{id:`${t}-normalize-means`,operation:d,invocationCount:o,declarations:`${O}${C}${q}`,bindings:[E(`means`,l.mean),E(`classCounts`,l.classCounts),E(`directions`,n,!0)],body:`
  let base = index * BAND_COUNT;
  var centroid: Spectrum;
  var peak = 0.0;
  if (classCounts[classCountsOffset + index] != 0u) {
    for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
      let value = means[meansOffset + base + bandIndex];
      centroid[bandIndex] = value;
      peak = max(peak, abs(value));
    }
  }
  if (peak > 0.0) { normalizeSpectrum(&centroid, peak); }
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    directions[directionsOffset + base + bandIndex] = select(missing(), centroid[bandIndex], peak > 0.0);
  }`})),w=n}return S.push(h(e,{id:`${t}-classify-${c}`,operation:d,invocationCount:r,declarations:`
${O}
${C}
${G}
${f?J:K}`,bindings:[E(`spectra`,p),E(`pixelPeak`,_),E(`means`,w),E(`classCounts`,l.classCounts),E(`labels`,l.labels,!0),E(`distance`,l.distance,!0),E(`validity`,l.validity,!0),...x?[E(`unresolved`,x,!0)]:[]],body:`
  let peak = pixelPeak[pixelPeakOffset + index];
  var label = NO_CLASS;
  var bestDistance = missing();
  if (peak ${f?`> 0.0`:`>= 0.0`}) {
    var query: Spectrum;
    for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
      query[bandIndex] = spectra[spectraOffset + bandIndex * CELL_COUNT + index];
    }
    ${f?`normalizeSpectrum(&query, peak);`:`var bestSquared = PlanarDistanceValue(0.0, 0);`}
    // CLASS_COUNT is capped at construction. Strict improvement preserves the smallest class ID.
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
      if (classCounts[classCountsOffset + classIndex] == 0u) { continue; }
      let meanIndex = meansOffset + classIndex * BAND_COUNT;
      ${f?`
      let candidate = getAngle(&query, meanIndex);
      if (finite(candidate) && (label == NO_CLASS || candidate < bestDistance)) {
        bestDistance = candidate;
        label = classIndex;
      }`:`
      let candidate = getSquaredDistance(&query, meanIndex);
      if (label == NO_CLASS || isShorter(candidate, bestSquared)) {
        bestSquared = candidate;
        label = classIndex;
      }`}
    }
    ${f?``:`if (label != NO_CLASS) { bestDistance = getSpectralLength(bestSquared); }`}
  }
  labels[labelsOffset + index] = label;
  distance[distanceOffset + index] = bestDistance;
  validity[validityOffset + index] = u32(label != NO_CLASS);
  ${x?`unresolved[unresolvedOffset + index] = u32(peak >= 0.0 && label == NO_CLASS);`:``}`})),l.status?.invalidCount&&S.push(...D(e,{id:`${t}-invalid`,operation:d,values:_,count:r,condition:`value < 0.0`,output:l.status.invalidCount})),x&&l.status?.unresolvedCount&&S.push(...D(e,{id:`${t}-unresolved`,operation:d,values:x,count:r,condition:`value != 0u`,output:l.status.unresolvedCount})),S}var X=class{id;estimatedCommandNodeCount;props;cellCount;views;constructor(i){let s=a(i,[`id`,`grid`,`bands`,`zones`,`classCount`,`method`,`output`]),l=s.id??`raster-spectral-classification`,m=w(s.grid),h=C(l,m);u(l,`grid cell count`,h,1,L),u(l,`bands length`,s.bands.length,1,16),u(l,`classCount`,s.classCount,1,32),n(l,s.method===`minimum-distance`||s.method===`spectral-angle`,`method must be minimum-distance or spectral-angle`);let g=Object.freeze(s.bands.map(e=>Object.freeze(_(e)))),v=a(s.output,[`labels`,`distance`,`validity`,`mean`,`classCounts`,`status`]),y=Object.freeze({...v,status:v.status?o(l,v.status,R):void 0}),b=Object.freeze({...s,grid:m,bands:g,output:y});d(b.zones,[`uint32`],`${l} zones`),c(l,`zones`,b.zones,h);for(let[t,i]of g.entries()){let a=`bands[${t}]`;for(let e of[`scale`,`offset`,`noDataValue`]){let t=i[e];t===void 0||e===`noDataValue`&&i.format!==`float32`||n(l,e===`noDataValue`&&Number.isNaN(t)||Number.isFinite(Math.fround(t)),`${a}.${e} must fit in finite float32${e===`noDataValue`?` or be NaN`:``}`)}new r({id:`${l} ${a}`,metadata:m,bands:[i]}),n(l,i.storage.kind!==`texture`||!!(i.storage.view.texture.usage&e.SAMPLE),`${a}.storage.view.texture.usage must include Texture.SAMPLE`)}for(let[e,t,n,r]of[[`labels`,y.labels,`uint32`,h],[`distance`,y.distance,`float32`,h],[`validity`,y.validity,`uint32`,h],[`mean`,y.mean,`float32`,s.classCount*g.length],[`classCounts`,y.classCounts,`uint32`,s.classCount]])d(t,[n],`${l} output.${e}`),c(l,`output.${e}`,t,r);for(let e of R){let t=y.status?.[e];t&&(d(t,[`uint32`],`${l} output.status.${e}`),c(l,`output.status.${e}`,t,1))}let x=Object.fromEntries([[`zones`,b.zones],...g.flatMap((e,t)=>[[`bands[${t}].storage.values`,e.storage.kind===`buffer`?e.storage.values:void 0],[`bands[${t}].validity`,e.validity]])]),S=this.getOutputViews(y),T=Object.freeze({...x,...S});for(let[e,r]of Object.entries(T))r&&n(l,(r.buffer.usage&t.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`);p(l,S,x);let E={};for(let[e,t]of Object.entries(S))p(l,{[e]:t},E),E[e]=t;this.estimatedCommandNodeCount=4+5*g.length+Number(s.method===`spectral-angle`)+2*R.filter(e=>y.status?.[e]).length,f(l,this.estimatedCommandNodeCount),this.id=l,this.props=b,this.cellCount=h,this.views=T}getCommandNodes(e){let{id:t,props:r,cellCount:i}=this,{limits:a}=e.device;s(e,t,this.views);for(let[i,a]of r.bands.entries())n(t,a.storage.kind!==`texture`||a.storage.view.texture.graph===e,`bands[${i}].storage.view must belong to the target graph`);l(t,`classification storage buffers`,r.output.status?.unresolvedCount?8:7,a.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let o=a.maxComputeWorkgroupsPerDimension;if(r.bands.some(B)){for(let e of[`width`,`height`])l(t,`grid.${e} raster calibration workgroups`,Math.ceil(r.grid[e]/8),o,`maxComputeWorkgroupsPerDimension`);l(t,`raster calibration workgroup height`,8,a.maxComputeWorkgroupSizeY,`maxComputeWorkgroupSizeY`),r.bands.some(e=>e.storage.kind===`buffer`&&B(e))&&l(t,`raster calibration workgroup storage`,128*Uint32Array.BYTES_PER_ELEMENT,a.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`)}r.bands.some(e=>e.storage.kind===`texture`)&&l(t,`raster calibration sampled textures`,1,a.maxSampledTexturesPerShaderStage,`maxSampledTexturesPerShaderStage`);for(let e of[`maxComputeWorkgroupSizeX`,`maxComputeInvocationsPerWorkgroup`])l(t,`classCounts grouped reduction workgroup size`,256,a[e],e);l(t,`classCounts grouped reduction workgroup storage`,r.classCount*Uint32Array.BYTES_PER_ELEMENT,a.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`);let c=V(r.classCount),u=Math.max(i,c);return l(t,`classification linear dispatch workgroups`,Math.ceil(u/m(u)),o**3,`three-dimensional maxComputeWorkgroupsPerDimension`),y(e,t,[],{spectra:i*r.bands.length*Float32Array.BYTES_PER_ELEMENT,"one cell plane":i*Uint32Array.BYTES_PER_ELEMENT,"class mean digits":c*Int32Array.BYTES_PER_ELEMENT,"class directions":r.classCount*r.bands.length*Float32Array.BYTES_PER_ELEMENT}),Y(e,`${t}-internal`,r,i)}getOutputViews(e){return{"output.labels":e.labels,"output.distance":e.distance,"output.validity":e.validity,"output.mean":e.mean,"output.classCounts":e.classCounts,"output.status.invalidCount":e.status?.invalidCount,"output.status.unresolvedCount":e.status?.unresolvedCount}}},Z=4294967295,Q=M({parameters:N,rebuildOn:[`method`,`classCount`],buildCache:4,caption:`Synthetic spectra vary in brightness and direction. Probe a pixel for its GPU result.`,createInputs(){let e=1040,t=new Uint32Array(e).fill(Z),n=new Float32Array(e),r=new Float32Array(e),i=new Uint32Array(e).fill(1);for(let a=0;a<e;a++){let e=a%40,o=Math.floor(a/40),s=.4+8*e/39,c=Math.abs(o-14)<=2?0:(o-14)/26;n[a]=s,r[a]=s*c,o>=2&&o<5&&e>=3&&e<7?(t[a]=0,n[a]=1,r[a]=e%2==0?-1:1):o>=2&&o<5&&e>=33&&e<37?(t[a]=1,n[a]=8,r[a]=2):o>=19&&o<23&&e>=7&&e<12&&(t[a]=2,n[a]=0,r[a]=0),(e-30)**2+(o-18)**2<=9&&(i[a]=0)}return{columns:40,rows:26,cellCount:e,zones:t,firstBand:n,secondBand:r,bandValidity:i}},build(e,t,n){let{columns:r,rows:i,cellCount:a,zones:o,firstBand:s,secondBand:c,bandValidity:l}=t,{classCount:u,method:d}=n,f=j({width:r,height:i}),p=e.upload(`first-band`,`float32`,s),m=e.upload(`second-band`,`float32`,c),h=e.upload(`band-validity`,`uint32`,l),g=e.upload(`training-zones`,`uint32`,o),_=e.allocate(`labels`,`uint32`,a),v=e.allocate(`distance`,`float32`,a);return e.graph.add(new X({grid:f,bands:[A(p.view,f,{id:`first-band`}),A(m.view,f,{id:`second-band`,validity:h.view})],zones:g.view,classCount:u,method:d===0?`minimum-distance`:`spectral-angle`,output:{labels:_.view,distance:v.view,validity:e.allocate(`validity`,`uint32`,a).view,mean:e.allocate(`mean`,`float32`,u*2).view,classCounts:e.allocate(`class-counts`,`uint32`,u).view}})),{outputs:{first:p,labels:_,distance:v}}},interaction:{kind:`probe`,hint:`probe a spectrum`,rest:[.72,.52],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let{column:o,row:s,index:c}=I(t,i,e),l=[F(t,i,o,s)],u=a(n.labels)?.[c],d=a(n.distance)?.[c];if(!t.bandValidity[c])return{glyphs:l,readout:`Masked spectrum`};if(u===Z)return{glyphs:l,readout:`No eligible class`};if(u===void 0||d===void 0)return{glyphs:l,readout:`Classifying`};let f=r.method===0?`band units`:`rad`;return{glyphs:l,readout:`Class ${u} · ${d.toFixed(2)} ${f}`}}},draw:({inputs:e,outputs:t})=>[P(e,t.first,{context:!0,ramp:`grey`,range:[0,8.4]}),P(e,t.labels,{ramp:`categorical`,alpha:.88})]});export{Q as default};