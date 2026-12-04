import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{l as n}from"./wgsl-common-BKrfDSni.js";import{C as r,j as i,x as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as o}from"./scaled-quotient-wgsl-UDyhQag6.js";import{a as s,t as c}from"./raster-kernel-utils-DFXVd3el.js";import{c as l,l as u,t as d}from"./raster-embedding-common-D8pfdFa1.js";import{a as f,i as p,n as m,r as h,t as g}from"./raster-embedding-chunks-DfCQJA0E.js";function _(t,n=new Float32Array(1)){return e(`getGPURasterEmbeddingChangeParameterValues`,n.length>=1,`target must hold at least 1 float32 elements; received `+n.length),a(`getGPURasterEmbeddingChangeParameterValues`,`similarityThreshold`,t.similarityThreshold,-1,1),n[0]=t.similarityThreshold,n}var v=class{props;id;chunks;estimatedCommandNodeCount;constructor(t){this.props=t,t={...t,output:{...t.output}},this.props=t;let n=t.id??`raster-embedding-change`;this.id=n;let{pixelCount:r,dimensions:a,output:o}=t;l(n,r,a,d,!1),u(n,`before`,t.before,r,a,t.beforeMask),u(n,`after`,t.after,r,a,t.afterMask),e(n,!!(o.similarity||o.angle||o.magnitude||o.changed),`output needs at least one view`),e(n,this.getOutputs().every(e=>e.length===r),`outputs must hold pixelCount entries`),e(n,!o.changed||t.parameters!==void 0&&t.parameters.length>=1,`output.changed needs parameters`),t.parameters&&i(t.parameters,[`float32`],`${n} parameters`),this.chunks=h(n,r,{before:{view:t.before,format:`float32`,components:a},after:{view:t.after,format:`float32`,components:a},beforeMask:{view:t.beforeMask,format:`uint32`,components:1},afterMask:{view:t.afterMask,format:`uint32`,components:1},"output.similarity":{view:t.output.similarity,format:`float32`,components:1},"output.angle":{view:t.output.angle,format:`float32`,components:1},"output.magnitude":{view:t.output.magnitude,format:`float32`,components:1},"output.changed":{view:t.output.changed,format:`uint32`,components:1}},`before`,o.changed?2:1),f(n,this.getInputs(),this.getOutputs(),[{inputs:[t.before,t.after,t.beforeMask,t.afterMask].filter(e=>e!==void 0),outputs:[o.similarity,o.angle,o.magnitude].filter(e=>e!==void 0)},...o.changed?[{inputs:[t.parameters],outputs:[o.similarity,o.changed].filter(e=>e!==void 0)}]:[]]),this.estimatedCommandNodeCount=1+this.chunks.filter(e=>e.pixelCount>0).length*(o.changed?2:1)}getInputs(){let{before:e,after:t,beforeMask:n,afterMask:r,parameters:i}=this.props;return[e,t,...n?[n]:[],...r?[r]:[],...i&&this.props.output.changed?[i]:[]]}getOutputs(){let{similarity:e,angle:t,magnitude:n,changed:r}=this.props.output;return[e,t,n,r].filter(e=>e!==void 0)}getCommandNodes(e){if(p(e,this.id,this.getInputs(),this.getOutputs(),this.estimatedCommandNodeCount-1,this.props,2+Number(!!this.props.beforeMask)+Number(!!this.props.afterMask)+Number(!!(this.props.output.similarity||this.props.output.changed))+Number(!!this.props.output.angle)+Number(!!this.props.output.magnitude),this.chunks),!this.props.output.similarity&&this.props.output.changed)for(let t of this.chunks)r(e.device,this.id,`similarity scratch`,Math.max(t.pixelCount,1)*4,`reduce the embedding chunk pixelCount`);let t=this.chunks.flatMap((t,n)=>t.pixelCount===0?[]:this.getChunkKernels(e,m(this.props,t),n));return g(e,this.id,t)}getChunkKernels(e,r,i){let a=`${this.id}-chunk-${i}`,{pixelCount:l,dimensions:u,output:d}=r,f=d.similarity??(d.changed?t(e,`${a}-similarity`,`float32`,l):void 0),p=[{id:a,operation:`GPURasterEmbeddingChange`,invocationCount:l,pixelCount:l,bindings:[s(`before`,r.before),s(`after`,r.after),...r.beforeMask?[s(`beforeMask`,r.beforeMask)]:[],...r.afterMask?[s(`afterMask`,r.afterMask)]:[],...f?[s(`similarity`,f,!0)]:[],...d.angle?[s(`angle`,d.angle,!0)]:[],...d.magnitude?[s(`magnitude`,d.magnitude,!0)]:[]],declarations:`${c}\n${n}\n${o}`,body:`var dotProduct = 0.0;
var beforeLength = 0.0;
var afterLength = 0.0;
var differenceLength = 0.0;
var largestBefore = 0.0;
var largestAfter = 0.0;
var largestDifference = 0.0;
var isValid = ${[r.beforeMask?`beforeMask[beforeMaskOffset + index] != 0u`:``,r.afterMask?`afterMask[afterMaskOffset + index] != 0u`:``].filter(Boolean).join(` && `)||`true`};
for (var band = 0u; band < ${u}u; band++) {
  let left = before[beforeOffset + index * ${u}u + band];
  let right = after[afterOffset + index * ${u}u + band];
  if (!finite(left) || !finite(right)) { isValid = false; }
  largestBefore = max(largestBefore, abs(left));
  largestAfter = max(largestAfter, abs(right));
  largestDifference = max(largestDifference, abs(right - left));
}
let beforeDivisor = select(1.0, largestBefore, largestBefore > 0.0);
let afterDivisor = select(1.0, largestAfter, largestAfter > 0.0);
let differenceDivisor = select(1.0, largestDifference, largestDifference > 0.0 && finite(largestDifference));
for (var band = 0u; band < ${u}u; band++) {
  let beforeValue = before[beforeOffset + index * ${u}u + band];
  let afterValue = after[afterOffset + index * ${u}u + band];
  let left = getScaledQuotient(beforeValue, beforeDivisor, 1.0, 0);
  let right = getScaledQuotient(afterValue, afterDivisor, 1.0, 0);
  dotProduct += left * right;
  beforeLength += left * left;
  afterLength += right * right;
  let difference = getScaledQuotient(afterValue - beforeValue, differenceDivisor, 1.0, 0);
  differenceLength += difference * difference;
}
let denominator = sqrt(beforeLength * afterLength);
let cosine = select(select(0.0, 1.0, beforeLength == 0.0 && afterLength == 0.0), clamp(dotProduct / denominator, -1.0, 1.0), denominator > 0.0);
${f?`similarity[similarityOffset + index] = select(missing(), cosine, isValid);`:``}
${d.angle?`// acos of a float32 cosine cannot resolve angles below about 5e-4 rad (the cosine is within one
// float32 step of 1). The angle is taken from the chord and the sum of the two unit vectors,
// 2 atan2(|u - v|, |u + v|), which keeps its relative accuracy at every angle.
var angleValue = acos(cosine);
if (beforeLength > 0.0 && afterLength > 0.0) {
  var chordSquared = 0.0;
  var sumSquared = 0.0;
  for (var band = 0u; band < ${u}u; band++) {
    let left = getScaledQuotient(before[beforeOffset + index * ${u}u + band], beforeDivisor, sqrt(beforeLength), 0);
    let right = getScaledQuotient(after[afterOffset + index * ${u}u + band], afterDivisor, sqrt(afterLength), 0);
    chordSquared += (left - right) * (left - right);
    sumSquared += (left + right) * (left + right);
  }
  angleValue = 2.0 * guardedAtan2(sqrt(chordSquared), sqrt(sumSquared));
}
angle[angleOffset + index] = select(missing(), angleValue, isValid);`:``}
${d.magnitude?`magnitude[magnitudeOffset + index] = select(missing(), sqrt(differenceLength) * largestDifference, isValid);`:``}`}];return d.changed&&f&&p.push({id:`${a}-threshold`,operation:`GPURasterEmbeddingChange`,variant:`threshold`,invocationCount:l,pixelCount:l,bindings:[s(`similarity`,f,!0),s(`parameters`,r.parameters),s(`changed`,d.changed,!0)],body:`changed[changedOffset + index] = select(0u, 1u, similarity[similarityOffset + index] < parameters[parametersOffset]);`}),p}};export{_ as n,v as t};