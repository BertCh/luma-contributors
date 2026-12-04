import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,T as r,_ as i,j as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as o,n as s}from"./construction-snapshot-DoJVhTks.js";import{a as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as l,i as u,n as d,r as f,t as p}from"./raster-embedding-chunks-DfCQJA0E.js";import{c as m,n as h,t as g}from"./raster-embedding-common-D8pfdFa1.js";import{l as _}from"./wgsl-common-BKrfDSni.js";import{a as v,t as y}from"./raster-kernel-utils-DFXVd3el.js";import{n as b}from"./define-run-CmSjKmXo.js";import{M as x,N as S}from"./pointer-overlay-BrluZLp7.js";import{s as C}from"./embedding-lF-kgM64.js";import{Uo as w}from"./entry-preview-BpX85BBF.js";var T=`GPURasterEmbeddingTrajectory`;function E(e,{pixelCount:t,yearCount:n,dimensions:r,vectors:i,mask:a},o,s,c){return{id:`${e}-pack-year-${o}`,operation:T,variant:`pack-year`,pixelCount:t,invocationCount:t,tileBase:o,bindings:[{...v(`annualVectors`,s),type:`u32`},{...v(`vectors`,i,!0),type:`u32`},...c?[v(`annualMask`,c)]:[],...a?[v(`mask`,a,!0)]:[]],body:`
let yearIndex = embeddingDispatch.words[0u][2u];
let pixelYear = index * ${n}u + yearIndex;
for (var band = 0u; band < ${r}u; band++) {
  vectors[vectorsOffset + pixelYear * ${r}u + band] =
    annualVectors[annualVectorsOffset + index * ${r}u + band];
}
${a?`mask[maskOffset + pixelYear] = ${c?`annualMask[annualMaskOffset + index]`:`1u`};`:``}`}}function D(e,t){let{pixelCount:n,yearCount:r,dimensions:i,vectors:a,mask:o,parameters:s,output:c}=t,l=[{...v(`vectors`,a),type:`u32`},...o?[v(`mask`,o)]:[]],u=`
${y}
${_}
const YEAR_COUNT = ${r}u;
const DIMENSIONS = ${i}u;
const NO_STEP_YEAR_INDEX = 0xffffffffu;

struct UsableEmbedding {
  componentOffset: u32,
  scaleExponent: i32,
  scaledMaximum: f32,
  scaledNorm: f32,
}

// One partial for each power of two through the largest complete group of bands or steps.
alias ReductionPartials = array<f32, ${1+Math.floor(Math.log2(Math.max(i,r-1)))}>;

fn addTerm(partials: ptr<function, ReductionPartials>, index: u32, term: f32) {
  var merged = term;
  var previousCount = index;
  var level = 0u;
  while ((previousCount & 1u) != 0u) {
    merged = (*partials)[level] + merged;
    previousCount >>= 1u;
    level += 1u;
  }
  (*partials)[level] = merged;
}

fn sumTerms(partials: ptr<function, ReductionPartials>, count: u32) -> f32 {
  var total = 0.0;
  var blockCount = count;
  var level = 0u;
  while (blockCount != 0u) {
    if ((blockCount & 1u) != 0u) { total = (*partials)[level] + total; }
    blockCount >>= 1u;
    level += 1u;
  }
  return total;
}

// Decode the integer significand and apply the common scale before floating-point arithmetic
// on the original magnitude. The largest component of a usable vector scales into [1, 2).
fn getScaledComponent(encoding: u32, scaleExponent: i32) -> f32 {
  let magnitude = encoding & 0x7fffffffu;
  if (magnitude == 0u) { return 0.0; }
  let exponentField = magnitude >> 23u;
  let significand = (magnitude & 0x007fffffu) | select(0u, 0x00800000u, exponentField != 0u);
  let fraction = f32(significand) * 0x1p-23;
  let exponent = max(i32(exponentField), 1) - 127 - scaleExponent;
  let scaled = ldexp(fraction, exponent);
  return select(scaled, -scaled, (encoding & 0x80000000u) != 0u);
}

fn getRelativeComponent(encoding: u32, scaleExponent: i32, scaledMaximum: f32) -> f32 {
  let scaled = getScaledComponent(encoding, scaleExponent);
  // Keep dominant components exactly at +/-1 even on backends with approximate division.
  return select(scaled / scaledMaximum, sign(scaled), abs(scaled) == scaledMaximum);
}

fn getUsableEmbedding(pixelYear: u32) -> UsableEmbedding {
  let componentOffset = vectorsOffset + pixelYear * DIMENSIONS;
  ${o?`if (mask[maskOffset + pixelYear] == 0u) { return UsableEmbedding(componentOffset, 0, 0.0, 0.0); }`:``}
  var largestMagnitude = 0u;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let magnitude = vectors[componentOffset + band] & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) { return UsableEmbedding(componentOffset, 0, 0.0, 0.0); }
    largestMagnitude = max(largestMagnitude, magnitude);
  }
  if (largestMagnitude == 0u) { return UsableEmbedding(componentOffset, 0, 0.0, 0.0); }

  let exponentField = largestMagnitude >> 23u;
  let scaleExponent = select(
    i32(firstLeadingBit(largestMagnitude)) - 149, i32(exponentField) - 127, exponentField != 0u);
  let scaledMaximum = getScaledComponent(largestMagnitude, scaleExponent);
  var squaredBands: ReductionPartials;
  for (var band = 0u; band < DIMENSIONS; band++) {
    // Use ratios to the largest band so a common positive multiplier cancels before the norm.
    let relative = getRelativeComponent(vectors[componentOffset + band], scaleExponent, scaledMaximum);
    addTerm(&squaredBands, band, relative * relative);
  }
  return UsableEmbedding(componentOffset, scaleExponent, scaledMaximum, sqrt(sumTerms(&squaredBands, DIMENSIONS)));
}

fn getUnitComponent(embedding: UsableEmbedding, encoding: u32) -> f32 {
  let relative = getRelativeComponent(
    encoding, embedding.scaleExponent, embedding.scaledMaximum);
  return relative / embedding.scaledNorm;
}

fn getChordComponents(
  left: UsableEmbedding, right: UsableEmbedding, leftEncoding: u32, rightEncoding: u32
) -> vec2<f32> {
  let leftValue = getUnitComponent(left, leftEncoding);
  let rightValue = getUnitComponent(right, rightEncoding);
  return vec2<f32>(leftValue - rightValue, leftValue + rightValue);
}

// Scale each chord before squaring, then pairwise-reduce so small bands are retained.
fn getEmbeddingChords(left: UsableEmbedding, right: UsableEmbedding) -> vec2<f32> {
  var scales = vec2<f32>(0.0);
  var identical = true;
  var opposite = true;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let leftEncoding = vectors[left.componentOffset + band];
    let rightEncoding = vectors[right.componentOffset + band];
    let differentBits = leftEncoding ^ rightEncoding;
    let bothZero = ((leftEncoding | rightEncoding) & 0x7fffffffu) == 0u;
    identical = identical && (bothZero || differentBits == 0u);
    opposite = opposite && (bothZero || differentBits == 0x80000000u);
    scales = max(scales, abs(getChordComponents(left, right, leftEncoding, rightEncoding)));
  }
  // Independent normalizations can introduce a small residual in an exact zero-length chord.
  if (identical) { return vec2<f32>(0.0, 2.0); }
  if (opposite) { return vec2<f32>(2.0, 0.0); }

  let divisors = select(scales, vec2<f32>(1.0), scales == vec2<f32>(0.0));
  var differenceSquares: ReductionPartials;
  var sumSquares: ReductionPartials;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let relative = getChordComponents(
      left, right, vectors[left.componentOffset + band], vectors[right.componentOffset + band]
    ) / divisors;
    addTerm(&differenceSquares, band, relative.x * relative.x);
    addTerm(&sumSquares, band, relative.y * relative.y);
  }
  return scales * sqrt(vec2<f32>(
    sumTerms(&differenceSquares, DIMENSIONS), sumTerms(&sumSquares, DIMENSIONS)));
}

fn getEmbeddingAngle(chords: vec2<f32>) -> f32 {
  if (chords.x < chords.y * 0x1p-12) {
    // The difference chord agrees with the angle to float32 precision at this scale.
    return chords.x;
  }
  return 2.0 * guardedAtan2(chords.x, chords.y);
}
`;return[{id:`${e}-compare-base`,operation:T,variant:`compare-base`,pixelCount:n,invocationCount:n,bindings:[...l,v(`parameters`,s),v(`similarity`,c.similarity,!0),v(`similarityValidity`,c.similarityValidity,!0),v(`netAngle`,c.netAngle,!0)],declarations:`${u}
fn getEmbeddingCosine(left: UsableEmbedding, right: UsableEmbedding) -> f32 {
  var products: ReductionPartials;
  for (var band = 0u; band < DIMENSIONS; band++) {
    let leftValue = getUnitComponent(left, vectors[left.componentOffset + band]);
    let rightValue = getUnitComponent(right, vectors[right.componentOffset + band]);
    addTerm(&products, band, leftValue * rightValue);
  }
  return clamp(sumTerms(&products, DIMENSIONS), -1.0, 1.0);
}`,body:`
let firstPixelYear = index * YEAR_COUNT;
let baseYearIndex = parameters[parametersOffset];
var baseEmbedding = UsableEmbedding(0u, 0, 0.0, 0.0);
if (baseYearIndex < YEAR_COUNT) {
  baseEmbedding = getUsableEmbedding(firstPixelYear + baseYearIndex);
}
var net = missing();
for (var yearIndex = 0u; yearIndex < YEAR_COUNT; yearIndex++) {
  let pixelYear = firstPixelYear + yearIndex;
  var cosine = missing();
  var isValid = false;
  if (baseEmbedding.scaledNorm > 0.0) {
    if (yearIndex == baseYearIndex) {
      cosine = 1.0;
      isValid = true;
      if (yearIndex == YEAR_COUNT - 1u) { net = 0.0; }
    } else {
      let currentEmbedding = getUsableEmbedding(pixelYear);
      if (currentEmbedding.scaledNorm > 0.0) {
        cosine = getEmbeddingCosine(baseEmbedding, currentEmbedding);
        isValid = true;
        if (yearIndex == YEAR_COUNT - 1u) {
          net = getEmbeddingAngle(getEmbeddingChords(baseEmbedding, currentEmbedding));
        }
      }
    }
  }
  similarity[similarityOffset + pixelYear] = cosine;
  similarityValidity[similarityValidityOffset + pixelYear] = select(0u, 1u, isValid);
}
netAngle[netAngleOffset + index] = net;`},{id:`${e}-summarize-steps`,operation:T,variant:`summarize-steps`,pixelCount:n,invocationCount:n,bindings:[...l,v(`largestStepYearIndex`,c.largestStepYearIndex,!0),v(`largestStepAngle`,c.largestStepAngle,!0),v(`cumulativeAngle`,c.cumulativeAngle,!0),v(`validity`,c.validity,!0)],declarations:`${u}
// Within each half of the angular range, compare the tangent of half the distance to
// its endpoint (zero or pi). An exact half turn keeps its zero complementary chord.
fn isLargerStep(chords: vec2<f32>, largest: vec2<f32>) -> bool {
  let isObtuse = chords.x > chords.y;
  let wasObtuse = largest.x > largest.y;
  if (isObtuse != wasObtuse) { return isObtuse; }
  // Cross multiplication avoids halving a small normal chord in the comparison.
  if (isObtuse) { return chords.y * largest.x < largest.y * chords.x; }
  return chords.x * largest.y > largest.x * chords.y;
}`,body:`
let firstPixelYear = index * YEAR_COUNT;
var previousEmbedding = getUsableEmbedding(firstPixelYear);
var isValid = previousEmbedding.scaledNorm > 0.0;
var stepAngles: ReductionPartials;
var largestAngle = 0.0;
var largestChords = vec2<f32>(0.0, 1.0);
var largestYearIndex = NO_STEP_YEAR_INDEX;
for (var yearIndex = 1u; yearIndex < YEAR_COUNT && isValid; yearIndex++) {
  let currentEmbedding = getUsableEmbedding(firstPixelYear + yearIndex);
  isValid = currentEmbedding.scaledNorm > 0.0;
  if (isValid) {
    let chords = getEmbeddingChords(previousEmbedding, currentEmbedding);
    let stepAngle = getEmbeddingAngle(chords);
    addTerm(&stepAngles, yearIndex - 1u, stepAngle);
    if (largestYearIndex == NO_STEP_YEAR_INDEX || isLargerStep(chords, largestChords)) {
      largestAngle = stepAngle;
      largestChords = chords;
      largestYearIndex = yearIndex;
    }
    previousEmbedding = currentEmbedding;
  }
}
validity[validityOffset + index] = select(0u, 1u, isValid);
var cumulative = missing();
if (isValid) { cumulative = sumTerms(&stepAngles, YEAR_COUNT - 1u); }
cumulativeAngle[cumulativeAngleOffset + index] = cumulative;
largestStepAngle[largestStepAngleOffset + index] = select(missing(), largestAngle, isValid && YEAR_COUNT > 1u);
largestStepYearIndex[largestStepYearIndexOffset + index] = select(NO_STEP_YEAR_INDEX, largestYearIndex, isValid);`}]}function O(e,t){let n=`getGPURasterEmbeddingTrajectoryParameterValues`;return i(n,`yearCount`,t,1,64),i(n,`baseYearIndex`,e,0,t-1),Uint32Array.of(e)}var k=[`similarity`,`similarityValidity`,`netAngle`,`largestStepYearIndex`,`largestStepAngle`,`cumulativeAngle`,`validity`],A=2,j=class{id;estimatedCommandNodeCount;props;chunks;inputs;usesAnnualViews;hasMask;constructor(t){let n=s(t,[`id`,`pixelCount`,`yearCount`,`dimensions`,`vectors`,`mask`,`annual`,`parameters`,`output`]),{pixelCount:o,yearCount:c,dimensions:u,vectors:d,mask:p,annual:_,parameters:v}=n,y=n.id??`raster-embedding-trajectory`;this.id=y,e(y,n.output!==null&&typeof n.output==`object`,`output must be a map of caller-owned graph views`);let b=s(n.output,k);this.props={pixelCount:o,yearCount:c,dimensions:u,vectors:d,mask:p,parameters:v,output:b},m(y,o,u,g,!1),i(y,`yearCount`,c,1,64),this.usesAnnualViews=_!==void 0,this.usesAnnualViews&&(e(y,d===void 0&&p===void 0,`annual requires vectors and mask to be omitted`),e(y,Array.isArray(_)&&_.length===c,`annual must contain exactly yearCount entries`));let x=Array.from(_??[],(t,n)=>(e(y,typeof t==`object`&&!!t,`annual.${n} must be a map of graph views`),s(t,[`vectors`,`mask`])));this.hasMask=!!p||x.some(e=>!!e.mask);let S={};if(this.usesAnnualViews)for(let[e,t]of x.entries())S[`annual.${e}.vectors`]={view:t.vectors,format:`float32`,components:u},S[`annual.${e}.mask`]={view:t.mask,format:`uint32`,components:1};else S.vectors={view:d,format:`float32`,components:c*u},S.mask={view:p,format:`uint32`,components:c};let C={...S,"output.similarity":{view:b.similarity,format:`float32`,components:c},"output.similarityValidity":{view:b.similarityValidity,format:`uint32`,components:c},"output.netAngle":{view:b.netAngle,format:`float32`,components:1},"output.largestStepYearIndex":{view:b.largestStepYearIndex,format:`uint32`,components:1},"output.largestStepAngle":{view:b.largestStepAngle,format:`float32`,components:1},"output.cumulativeAngle":{view:b.cumulativeAngle,format:`float32`,components:1},"output.validity":{view:b.validity,format:`uint32`,components:1}};r(y,{...Object.fromEntries(Object.entries(C).map(([e,t])=>[e,t.view])),parameters:v},{...Object.fromEntries(Object.entries(C).map(([e,t])=>[e,{required:e!==`mask`&&!e.endsWith(`.mask`),viewType:`either`,formats:[t.format]}])),parameters:{required:!0,viewType:`data`,formats:[`uint32`]}}),a(v,[`uint32`],{id:y,contributor:`GPURasterEmbeddingTrajectory`},`parameters`),e(y,v.length===1,`parameters must hold exactly one uint32 base year index`),this.usesAnnualViews||e(y,d?.length===o*c*u,`vectors must hold pixelCount times yearCount times dimensions entries`);let w=A+x.length;if(this.chunks=f(y,o,C,this.usesAnnualViews?`annual.0.vectors`:`vectors`,w),this.usesAnnualViews)for(let[e,t]of this.chunks.entries())i(y,`annual chunk ${e} interleaved element count`,t.pixelCount*c*u,0,h);let T=Object.values(S).flatMap(e=>e.view?[e.view]:[]);this.inputs=[...T,v],l(y,this.inputs,Object.values(b),[{inputs:this.usesAnnualViews?[v]:this.inputs,outputs:[b.similarity,b.similarityValidity,b.netAngle]},{inputs:this.usesAnnualViews?[]:T,outputs:[b.largestStepYearIndex,b.largestStepAngle,b.cumulativeAngle,b.validity]}]),this.estimatedCommandNodeCount=1+w*this.chunks.filter(e=>e.pixelCount>0).length}getCommandNodes(e){let{yearCount:r,dimensions:a,parameters:s,output:l}=this.props;n(this.id,e,[...this.inputs,...Object.values(l)]);let f=this.chunks.flatMap((e,t)=>e.pixelCount===0?[]:Object.entries(e.views).map(([e,n])=>[`${e} dispatch chunk ${t}`,n]));c(e,this.id,Object.fromEntries(f));let m={parameters:s,output:{}};if(u(e,this.id,[s],[],this.estimatedCommandNodeCount-1,m,5+Number(this.hasMask),this.chunks),this.usesAnnualViews)for(let[n,o]of this.chunks.entries()){if(o.pixelCount===0)continue;let s=`annual chunk ${n} interleaved vectors`,c=o.pixelCount*r*a*Float32Array.BYTES_PER_ELEMENT;i(this.id,`${s} byteLength`,c,1,e.device.limits.maxBufferSize),t(e.device,this.id,s,c,`reduce the chunk pixel count`)}let h=this.chunks.flatMap((t,n)=>{if(t.pixelCount===0)return[];let i=`${this.id}-chunk-${n}`,s=d(this.props,t),c=t.pixelCount*r,l=this.usesAnnualViews?o(e,`${i}-annual-vectors`,`float32`,c*a):s.vectors,u=this.usesAnnualViews&&this.hasMask?o(e,`${i}-annual-mask`,`uint32`,c):s.mask,f={...s,vectors:l,mask:u};return[...this.usesAnnualViews?Array.from({length:r},(e,n)=>E(i,f,n,t.views[`annual.${n}.vectors`],t.views[`annual.${n}.mask`])):[],...D(i,f)]});return p(e,this.id,h)}},M=2,N=[0,.2,.7,1,.55,.12,0],P=b({parameters:w,rebuildOn:[`yearCount`],caption:`Synthetic annual embeddings. Color shows net angle. Probe a pixel for total turn and the end year of its biggest step.`,createInputs({aspect:e,world:t}){let n=Math.max(20,Math.min(68,Math.round(20*e))),r=n*20,i=new Float32Array(r),a=N.map(()=>new Float32Array(r)),o=new Uint8Array(r),s=new Float32Array(2*r);for(let e=0;e<r;e++){let r=(e%n+.5)/n,c=(Math.floor(e/n)+.5)/20;s[2*e]=r*t.width,s[2*e+1]=(1-c)*t.height;let l=Math.max(0,1-Math.hypot((r-.71)/.28,(c-.53)/.43)),u=Math.max(0,1-Math.hypot((r-.3)/.29,(c-.42)/.38)),d=Math.max(0,c-.58)*(.6+.4*Math.sin(14*r));i[e]=.35*Math.sin(19*r+5*c)+.23*Math.cos(23*c-3*r);let f=c<.43+.08*Math.sin(24*r)?2:4;o[e]=Number(Math.hypot(r-.46,c-.27)<.055);for(let[t,n]of N.entries())a[t][e]=i[e]+2.4*l*n+2.2*u*Number(t>=f)+d*t}return{rows:20,columns:n,pixelCount:r,initialAngle:i,annualAngles:a,missingYear:o,cellIndex:S(s),probePixel:-1}},build(e,{pixelCount:t,initialAngle:n,annualAngles:r,missingYear:i},{yearCount:a}){let o=t*a,s=new Float32Array(o*M),c=new Uint32Array(o).fill(1);for(let e=0;e<t;e++)for(let t=0;t<a;t++){let n=e*a+t,o=r[t][e];s[n*M]=Math.cos(o),s[n*M+1]=Math.sin(o),t===2&&i[e]&&(c[n]=0)}let l=e.allocate(`base-year`,`uint32`,1),u={initialAngle:e.upload(`initial-angle`,`float32`,n),netAngle:e.allocate(`net-angle`,`float32`,t),cumulativeAngle:e.allocate(`cumulative-angle`,`float32`,t),largestStepYearIndex:e.allocate(`largest-step-year`,`uint32`,t)};return e.graph.add(new j({pixelCount:t,yearCount:a,dimensions:M,vectors:e.upload(`vectors`,`float32`,s).view,mask:e.upload(`mask`,`uint32`,c).view,parameters:l.view,output:{similarity:e.allocate(`similarity`,`float32`,o).view,similarityValidity:e.allocate(`similarity-validity`,`uint32`,o).view,netAngle:u.netAngle.view,largestStepYearIndex:u.largestStepYearIndex.view,largestStepAngle:e.allocate(`largest-step-angle`,`float32`,t).view,cumulativeAngle:u.cumulativeAngle.view,validity:e.allocate(`validity`,`uint32`,t).view}})),{outputs:u,update:({baseYearIndex:e})=>l.write(O(e,a))}},interaction:{kind:`probe`,hint:`probe a pixel`,rest:[.71,.53],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=x(t.cellIndex,e.x,e.y,t.probePixel);t.probePixel=a;let o=i(n.netAngle)?.[a],s=i(n.cumulativeAngle)?.[a],c=i(n.largestStepYearIndex)?.[a],l=`Net ${Number.isFinite(o)?`${o?.toFixed(2)} rad`:`unavailable`}`,u=Number.isFinite(s)?`total ${s?.toFixed(2)} rad${c===void 0?``:` · step → ${c}`}`:`path unavailable`;return{glyphs:[C(t,r,a)],readout:`${l} · ${u}`}}},draw:({inputs:{columns:e,rows:t},outputs:n})=>[{layer:`raster`,values:n.initialAngle,columns:e,rows:t,context:!0,ramp:`grey`},{layer:`raster`,values:n.netAngle,columns:e,rows:t,ramp:`sequential`,range:[0,2.2]}]});export{P as default};