import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{s as r,u as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{T as a,_ as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as s,o as c,s as l,t as u}from"./raster-kernel-utils-DFXVd3el.js";import{n as d}from"./raster-binding-validation-DX5ukTOn.js";var f=4096,p=1e-12,m=2**32,h=2**31-1;function g(e){let t=Math.floor(e),n=Math.round((e-t)*m);return n>=m&&(t+=1,n=0),{whole:t,fraction:n}}function _(t,n,r,i,a,o,s,c){let l=o/i,u=(a-r)/i,d=p*(1+Math.abs(u)),m;for(let e=1;e<=f;e++){let t=Math.round(l*e),n=Math.round(u*e)+0;if(!(t>=1&&Math.abs(n)+(s+1)*t<=h))continue;let r=t/e,i=n/e;if(r===l&&i===u)return{kind:`rational`,denominator:e,numerator:t,offsetUnits:n};!m&&Math.abs(r-l)<=p*l&&Math.abs(i-u)<=d&&(m={kind:`rational`,denominator:e,numerator:t,offsetUnits:n})}if(m&&!c)return m;let _=g(l),v=g(u);return e(t,!c||_.whole>0||_.fraction>0,`destination ${n} cell spacing must be resolvable in 2^-32 source-cell units`),e(t,Math.abs(v.whole)+(s+1)*(_.whole+1)<=h,`the destination ${n} extent, measured in source cells from the source origin, must stay below 2^31`),{kind:`fixed`,ratioWhole:_.whole,ratioFraction:_.fraction,offsetWhole:v.whole,offsetFraction:v.fraction,minimumOverlap:Math.max(1e-6*Math.min(1,l),s*2**-31)}}function v(e,t,n){return n.kind===`rational`?`let ${e}LowerUnits = ${n.offsetUnits} + i32(${t}) * ${n.numerator};
let ${e}UpperUnits = ${e}LowerUnits + ${n.numerator};
let ${e}LowerWhole = getFloorQuotient(${e}LowerUnits, ${n.denominator});
let ${e}UpperWhole = getFloorQuotient(${e}UpperUnits, ${n.denominator});
let ${e}LowerFraction = f32(${e}LowerUnits - ${e}LowerWhole * ${n.denominator}) / ${n.denominator}.0;
let ${e}UpperFraction = f32(${e}UpperUnits - ${e}UpperWhole * ${n.denominator}) / ${n.denominator}.0;
let ${e}MinimumOverlap = 0.0;`:`let ${e}Product = getUnsignedProduct(${t}, ${n.ratioFraction}u);
let ${e}LowerUnits = ${e}Product.y + ${n.offsetFraction}u;
let ${e}LowerCarry = select(0u, 1u, ${e}LowerUnits < ${e}Product.y);
let ${e}LowerWhole = ${n.offsetWhole} + i32(${t}) * ${n.ratioWhole} + i32(${e}Product.x + ${e}LowerCarry);
let ${e}UpperUnits = ${e}LowerUnits + ${n.ratioFraction}u;
let ${e}UpperCarry = select(0, 1, ${e}UpperUnits < ${e}LowerUnits);
let ${e}UpperWhole = ${e}LowerWhole + ${n.ratioWhole} + ${e}UpperCarry;
let ${e}LowerFraction = f32(${e}LowerUnits) * ${1/m};
let ${e}UpperFraction = f32(${e}UpperUnits) * ${1/m};
let ${e}MinimumOverlap = ${i(n.minimumOverlap)};`}var y=`
fn getFixedUnitCellOverlap(lowerWhole: i32, lowerUnits: u32, upperWhole: i32, upperUnits: u32) -> f32 {
  if (upperWhole < 0 || lowerWhole > 0) { return 0.0; }
  if (upperWhole == 0) {
    let first = select(0u, lowerUnits, lowerWhole == 0);
    return f32(upperUnits - min(upperUnits, first)) * ${1/m};
  }
  if (lowerWhole == 0 && lowerUnits != 0u) {
    // Unsigned subtraction gives 2^32 - lowerUnits, even when f32(lowerUnits) rounds to 2^32.
    return f32(0u - lowerUnits) * ${1/m};
  }
  return 1.0;
}`;function b(e,t,n,r){let i=`${e}LowerWhole - ${t}`,a=`${e}UpperWhole - ${t}`;return r&&n.kind===`fixed`?`getFixedUnitCellOverlap(${i}, ${e}LowerUnits, ${a}, ${e}UpperUnits)`:`getUnitCellOverlap(${i}, ${e}LowerFraction, ${a}, ${e}UpperFraction, ${e}MinimumOverlap)`}var x=`
// Floor of numerator / denominator for a positive denominator (WGSL division truncates).
fn getFloorQuotient(numerator: i32, denominator: i32) -> i32 {
  let quotient = numerator / denominator;
  return select(quotient, quotient - 1, numerator - quotient * denominator < 0);
}
// Exact 64-bit product of two u32 values as (high, low).
fn getUnsignedProduct(left: u32, right: u32) -> vec2<u32> {
  let leftLow = left & 0xffffu;
  let leftHigh = left >> 16u;
  let rightLow = right & 0xffffu;
  let rightHigh = right >> 16u;
  let lowLow = leftLow * rightLow;
  let lowHigh = leftLow * rightHigh;
  let highLow = leftHigh * rightLow;
  let highHigh = leftHigh * rightHigh;
  let middle = (lowLow >> 16u) + (lowHigh & 0xffffu) + (highLow & 0xffffu);
  let low = (lowLow & 0xffffu) | (middle << 16u);
  let high = highHigh + (lowHigh >> 16u) + (highLow >> 16u) + (middle >> 16u);
  return vec2<u32>(high, low);
}
// Length, in source cells, of the part of [lower, upper] inside the unit cell [0, 1]. Edges are
// given relative to the candidate cell as whole cells plus a fraction in [0, 1], so an edge that
// coincides with a cell boundary is exactly 0 or 1 and a cell that is only touched gets 0.
fn getUnitCellOverlap(lowerWhole: i32, lowerFraction: f32, upperWhole: i32, upperFraction: f32, minimumOverlap: f32) -> f32 {
  let lower = max(f32(lowerWhole) + lowerFraction, 0.0);
  let upper = min(f32(upperWhole) + upperFraction, 1.0);
  let overlap = upper - lower;
  return select(0.0, overlap, overlap > minimumOverlap);
}`;function S(e){if(!e||typeof e!=`object`)return e;let{width:t,height:r,origin:i,spacing:a}=n(e,[`width`,`height`,`origin`,`spacing`]);return Object.freeze({width:t,height:r,origin:Object.freeze([i?.[0],i?.[1]]),spacing:Object.freeze([a?.[0],a?.[1]])})}function C(e){let t=n(e,[`id`,`source`,`destination`,`values`,`mask`,`preparedWeights`,`weightMode`,`normalization`,`preserveSmallOverlaps`,`output`]),{preparedWeights:r,output:i}=t;return Object.freeze({...t,source:S(t.source),destination:S(t.destination),...r&&typeof r==`object`&&{preparedWeights:n(r,[`indices`,`areas`])},output:i&&typeof i==`object`?n(i,[`values`,`coveredArea`,`status`]):i})}var w=class{id;candidateWidth;candidateHeight;props;axisPlans;constructor(t){let n=C(t);this.props=n,this.id=n.id??`raster-conservative-remapping`,a(this.id,n,{values:{required:!0,viewType:`data`,formats:[`float32`]},mask:{required:!1,viewType:`data`,formats:[`uint32`]},"preparedWeights.indices":{required:!!n.preparedWeights,viewType:`data`,formats:[`uint32`]},"preparedWeights.areas":{required:!!n.preparedWeights,viewType:`data`,formats:[`float32`]},"output.values":{required:!0,viewType:`data`,formats:[`float32`]},"output.coveredArea":{required:!0,viewType:`data`,formats:[`float32`]},"output.status":{required:!0,viewType:`data`,formats:[`uint32`]}});for(let[t,r]of[[`source`,n.source],[`destination`,n.destination]])e(this.id,r&&typeof r==`object`,`${t} must be a rectilinear grid`),o(this.id,`${t}.width`,r.width),o(this.id,`${t}.height`,r.height),o(this.id,`${t} cell count`,r.width*r.height),e(this.id,r.origin.every(Number.isFinite)&&r.spacing.every(e=>Number.isFinite(Math.fround(e))&&Math.fround(e)>0),`${t}.origin must be finite and ${t}.spacing must be positive and finite in float32`);if(e(this.id,[`destination-area`,`covered-area`,`extensive`].includes(n.normalization),`normalization must be 'destination-area', 'covered-area' or 'extensive'`),e(this.id,[n.source,n.destination].every(e=>Number.isFinite(Math.fround(e.spacing[0]*e.spacing[1]))&&Math.fround(e.spacing[0]*e.spacing[1])>0),`cell areas (spacing[0] times spacing[1]) must be positive and finite in float32`),e(this.id,n.destination.origin.every((e,t)=>Number.isFinite(Math.fround(e-n.source.origin[t]))),`destination.origin minus source.origin must be finite in float32`),e(this.id,n.preserveSmallOverlaps===void 0||typeof n.preserveSmallOverlaps==`boolean`,`preserveSmallOverlaps must be a boolean`),this.axisPlans=[_(this.id,`x`,n.source.origin[0],n.source.spacing[0],n.destination.origin[0],n.destination.spacing[0],n.destination.width,n.preserveSmallOverlaps===!0),_(this.id,`y`,n.source.origin[1],n.source.spacing[1],n.destination.origin[1],n.destination.spacing[1],n.destination.height,n.preserveSmallOverlaps===!0)],this.candidateWidth=Math.ceil(n.destination.spacing[0]/n.source.spacing[0])+1,this.candidateHeight=Math.ceil(n.destination.spacing[1]/n.source.spacing[1])+1,e(this.id,this.candidateWidth*this.candidateHeight<=256,`a destination cell may overlap at most 256 source cells (candidate window ${this.candidateWidth} by ${this.candidateHeight}); use a finer destination or coarser source spacing ratio`),e(this.id,n.weightMode===void 0||[`prepare`,`reuse`].includes(n.weightMode),`weightMode must be 'prepare' or 'reuse'`),e(this.id,n.weightMode!==`reuse`||n.preparedWeights!==void 0,`weightMode 'reuse' requires preparedWeights`),n.preparedWeights){let t=n.destination.width*n.destination.height*this.candidateWidth*this.candidateHeight;e(this.id,n.preparedWeights.indices.format===`uint32`&&n.preparedWeights.areas.format===`float32`,`preparedWeights.indices must be uint32 and preparedWeights.areas float32`),e(this.id,n.preparedWeights.indices.length===t&&n.preparedWeights.areas.length===t,`preparedWeights must hold ${t} entries (destination cells times candidate stride)`)}let r=n.source.width*n.source.height,i=n.destination.width*n.destination.height;e(this.id,n.values.length>=r&&(!n.mask||n.mask.length>=r),`values and mask must hold at least one entry per source cell`),e(this.id,Object.values(n.output).every(e=>e.length>=i),`output views must hold at least one entry per destination cell`),o(this.id,`destination cells times candidate stride`,i*this.candidateWidth*this.candidateHeight);let s=[n.values,...n.mask?[n.mask]:[]],c=n.preparedWeights?Object.values(n.preparedWeights):[],u=Object.values(n.output),d=n.weightMode===`reuse`;l(this.id,[...s,...d?c:[]],[...u,...d?[]:c],[...!d&&c.length?[{inputs:[],outputs:c}]:[],{inputs:[...s,...c],outputs:u}])}getCommandNodes(e){let{props:n,id:a}=this,o=[n.values,...n.mask?[n.mask]:[]],l=n.preparedWeights?Object.values(n.preparedWeights):[];c(a,e,[...o,...n.weightMode===`reuse`?l:[]],[...Object.values(n.output),...n.weightMode===`reuse`?[]:l]);let f=n.source,p=n.destination,m=p.width*p.height,h=this.candidateWidth*this.candidateHeight;d(e,a,[],n.preparedWeights?{}:{"prepared indices and areas scratch":m*h*4});let g=n.preparedWeights?.indices??t(e,`${a}-indices`,`uint32`,m*h),_=n.preparedWeights?.areas??t(e,`${a}-weights`,`float32`,m*h),[S,C]=this.axisPlans,w=n.preserveSmallOverlaps===!0,T=n.weightMode===`reuse`?void 0:r(e,{id:`${a}-prepare`,operation:`GPURasterConservativeRemapping`,invocationCount:m,bindings:[s(`indices`,g,!0),s(`weights`,_,!0)],declarations:w?`${x}\n${y}`:x,body:`let destinationColumn = index % ${p.width}u;
let destinationRow = index / ${p.width}u;
${v(`x`,`destinationColumn`,S)}
${v(`y`,`destinationRow`,C)}
let first = vec2<i32>(xLowerWhole, yLowerWhole);
for (var candidate = 0u; candidate < ${h}u; candidate++) {
  let coordinate = first + vec2<i32>(i32(candidate % ${this.candidateWidth}u), i32(candidate / ${this.candidateWidth}u));
  let slot = index * ${h}u + candidate;
  indices[indicesOffset + slot] = 0xffffffffu; weights[weightsOffset + slot] = 0.0;
  if (any(coordinate < vec2<i32>(0)) || any(coordinate >= vec2<i32>(${f.width}, ${f.height}))) { continue; }
  let overlapX = ${b(`x`,`coordinate.x`,S,w)};
  let overlapY = ${b(`y`,`coordinate.y`,C,w)};
  if (!(overlapX > 0.0 && overlapY > 0.0)) { continue; }
  indices[indicesOffset + slot] = u32(coordinate.y) * ${f.width}u + u32(coordinate.x);
  weights[weightsOffset + slot] = (overlapX * overlapY) * ${i(f.spacing[0]*f.spacing[1])};
}`}),E=r(e,{id:`${a}-apply`,operation:`GPURasterConservativeRemapping`,invocationCount:m,bindings:[s(`values`,n.values),...n.mask?[s(`mask`,n.mask)]:[],s(`indices`,g),s(`weights`,_),s(`result`,n.output.values,!0),s(`coveredArea`,n.output.coveredArea,!0),s(`status`,n.output.status,!0)],declarations:u,body:`var numerator = 0.0; var support = 0.0;
for (var candidate = 0u; candidate < ${h}u; candidate++) {
  let slot = index * ${h}u + candidate; let sourceIndex = indices[indicesOffset + slot];
  if (sourceIndex == 0xffffffffu) { continue; }
  let value = values[valuesOffset + sourceIndex];
  if (!finite(value) ${n.mask?`|| mask[maskOffset + sourceIndex] == 0u`:``}) { continue; }
  let area = weights[weightsOffset + slot]; numerator += value * area; support += area;
}
coveredArea[coveredAreaOffset + index] = support;
var value = missing(); var code = 1u;
if (support > 0.0) {
  value = numerator / ${n.normalization===`covered-area`?`support`:i(n.normalization===`extensive`?f.spacing[0]*f.spacing[1]:p.spacing[0]*p.spacing[1])};
  code = select(2u, 0u, finite(value));
}
result[resultOffset + index] = value; status[statusOffset + index] = code;`});return T?[T,E]:[E]}};export{w as t};