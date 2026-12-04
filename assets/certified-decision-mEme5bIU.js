import{C as e,D as t,N as n,_ as r,j as i,o as a,v as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{rt as l}from"./dist-DkmyNt-b.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{t as p}from"./gpu-compaction-By9Qv3eQ.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{t as h}from"./validate-writable-import-handles-G4nkyxoD.js";import{a as g,i as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./define-run-CmSjKmXo.js";import{a as x}from"./pointer-overlay-BrluZLp7.js";import{r as S}from"./text-fVlFSh6m.js";import{n as C}from"./convert-CetlEYhY.js";import{cg as w}from"./entry-preview-BpX85BBF.js";var T=`certified-decision`,E=a(8*Uint32Array.BYTES_PER_ELEMENT),D=Object.freeze({orientation:6,incircle:8,threshold:4}),O=2143289344;function k(e,t,n,i){c(e,typeof t==`string`&&Object.hasOwn(D,t),`kind must be orientation, incircle, or threshold`);let a=D[t],o=n/a;return r(e,`${i}.length / ${a} (${t} row count)`,o,0,E),o}function A(e,t){let n=ArrayBuffer.isView(t)?Object.prototype.toString.call(t):``,r=n===`[object Float32Array]`;if(c(T,r||e!==`threshold`&&n===`[object Float64Array]`,e===`threshold`?`values must be a Float32Array for threshold`:`values must be a Float32Array or Float64Array for geometry`),k(T,e,t.length,`values`),r)return new Uint32Array(t.buffer,t.byteOffset,t.length);let i=Float32Array.from(t),a=new Uint32Array(i.buffer);for(let e=0;e<i.length;e++)i[e]!==t[e]&&(a[e]=O);return a}var j=`
const CERTIFIED_DECISION_UNCERTAIN: i32 = 2i;

fn certifiedDecisionSign(estimate: f32, bound: f32) -> i32 {
  if (estimate > bound) { return 1i; }
  if (estimate < -bound) { return -1i; }
  return CERTIFIED_DECISION_UNCERTAIN;
}

// Work on integer bits before interpreting the number. WGSL can flush subnormals, and its
// finite-math assumption makes a floating-point NaN/Infinity check unsuitable here.
// This also rejects the packer's NaN word for inexact coordinate conversions.
fn certifiedDecisionMagnitudeInRange(bits: u32, minimum: u32, maximum: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= minimum && magnitude <= maximum);
}

fn certifiedDecisionPointInRange(words: vec2u) -> bool {
  let minimum = bitcast<u32>(0x1p-8f);
  let maximum = bitcast<u32>(0x1p20f);
  return certifiedDecisionMagnitudeInRange(words.x, minimum, maximum) &&
    certifiedDecisionMagnitudeInRange(words.y, minimum, maximum);
}

// x is the signed cross product; y is the sum of its absolute monomials.
fn certifiedDecisionCross(first: vec2f, second: vec2f) -> vec2f {
  let forward = first.x * second.y;
  let backward = first.y * second.x;
  return vec2f(forward - backward, abs(forward) + abs(backward));
}

fn certifiedDecisionLift(position: vec2f) -> f32 {
  return position.x * position.x + position.y * position.y;
}

// WGSL permits either adjacent rounding result, so use u = 2^-23. A monomial passes
// through at most 4 factors of (1 +/- u) in orientation and 11 in incircle, including
// coordinate subtraction and the final sum. The computed absolute sum can round down
// by the same depth. The 64u factor covers both, as well as the binary64 evaluation.
// Apply the floor before multiplication so the bound stays normal even if the
// permanent is zero or as small as 2^-124. See the GN-RIGI-11 design note.
fn certifiedDecisionDeterminantSign(determinant: f32, permanent: f32) -> i32 {
  let bound = max(permanent, 0x1p-106f) * 0x1p-17f;
  return certifiedDecisionSign(determinant, bound);
}

// Positive for a counterclockwise turn from first through second to third.
fn certifiedOrientationDecision(first: vec2u, second: vec2u, third: vec2u) -> i32 {
  if (!(certifiedDecisionPointInRange(first) && certifiedDecisionPointInRange(second) &&
        certifiedDecisionPointInRange(third))) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  let origin = bitcast<vec2f>(third);
  let crossTerms = certifiedDecisionCross(
    bitcast<vec2f>(first) - origin, bitcast<vec2f>(second) - origin);
  return certifiedDecisionDeterminantSign(crossTerms.x, crossTerms.y);
}

// Positive for a query inside a counterclockwise circle; reversing the order flips the sign.
fn certifiedIncircleDecision(first: vec2u, second: vec2u, third: vec2u, query: vec2u) -> i32 {
  if (!(certifiedDecisionPointInRange(first) && certifiedDecisionPointInRange(second) &&
        certifiedDecisionPointInRange(third) && certifiedDecisionPointInRange(query))) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  let origin = bitcast<vec2f>(query);
  let firstDelta = bitcast<vec2f>(first) - origin;
  let secondDelta = bitcast<vec2f>(second) - origin;
  let thirdDelta = bitcast<vec2f>(third) - origin;
  let firstTerm = certifiedDecisionLift(firstDelta) * certifiedDecisionCross(secondDelta, thirdDelta);
  let secondTerm = certifiedDecisionLift(secondDelta) * certifiedDecisionCross(thirdDelta, firstDelta);
  let thirdTerm = certifiedDecisionLift(thirdDelta) * certifiedDecisionCross(firstDelta, secondDelta);
  let terms = firstTerm + secondTerm + thirdTerm;
  return certifiedDecisionDeterminantSign(terms.x, terms.y);
}

// Words are (estimate, threshold, estimate absolute error, threshold absolute error).
// The error words must enclose the CPU operands relative to the encoded centers.
fn certifiedThresholdDecision(words: vec4u) -> i32 {
  let minimum = bitcast<u32>(0x1p-100f);
  let maximum = bitcast<u32>(0x1p100f);
  if (!(certifiedDecisionMagnitudeInRange(words.x, minimum, maximum) &&
        certifiedDecisionMagnitudeInRange(words.y, minimum, maximum) &&
        certifiedDecisionMagnitudeInRange(words.z, minimum, maximum) &&
        certifiedDecisionMagnitudeInRange(words.w, minimum, maximum))) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  // Accept either sign of zero. Reject all other negative radii before arithmetic.
  if (words.z > 0x80000000u || words.w > 0x80000000u) {
    return CERTIFIED_DECISION_UNCERTAIN;
  }
  let values = bitcast<vec4f>(words);
  let difference = values.x - values.y;
  // (1-u)^2 * (1+8u) > 1+u: cover downward rounding of the radius sum and its
  // inflation, plus upward rounding of the magnitude of the computed difference.
  let bound = (values.z + values.w) * (1.0f + 0x1p-20f);
  return certifiedDecisionSign(difference, bound);
}
`,M=`GPUCertifiedDecision`,N=[`unresolvedCount`,`complete`],P=[`count`,`requiredCount`,`overflow`];function F(e){return{"output.decisions":e.decisions,"output.uncertain.ids":e.uncertain.ids,"output.uncertain.status.count":e.uncertain.status.count,"output.uncertain.status.requiredCount":e.uncertain.status.requiredCount,"output.uncertain.status.overflow":e.uncertain.status.overflow,"output.status.unresolvedCount":e.status.unresolvedCount,"output.status.complete":e.status.complete}}function I(e,t){let n={"output.uncertain.status.count":e.uncertain.status.count,"output.uncertain.status.requiredCount":e.uncertain.status.requiredCount,"output.uncertain.status.overflow":e.uncertain.status.overflow},r={"output.status.unresolvedCount":e.status.unresolvedCount,"output.status.complete":e.status.complete};return t===0?[{...n,...r}]:[{"output.decisions":e.decisions},{...n,...e.uncertain.ids.length>0?{"output.uncertain.ids":e.uncertain.ids}:{}},r]}var L=class{id;props;rowCount;estimatedCommandNodeCount;boundViews;constructor(e){let t=d(e,[`id`,`kind`,`spatialContext`,`parameters`,`output`]),a=t.id??`certified-decision`,u={id:a,contributor:M},p=m(a,t.spatialContext);i(t.parameters,[`uint32`],u,`parameters`);let g=k(a,t.kind,t.parameters.length,`parameters`),v=g===0?1:11;o(a,v),c(u,typeof t.output==`object`&&t.output!==null,`output must provide decisions, uncertain and status`);let y=d(t.output,[`decisions`,`uncertain`,`status`]);c(u,typeof y.uncertain==`object`&&y.uncertain!==null,`output.uncertain must provide ids and status`);let b=d(y.uncertain,[`ids`,`status`]);c(u,typeof b.status==`object`&&b.status!==null,`output.uncertain.status must provide count, requiredCount and overflow`),c(u,typeof y.status==`object`&&y.status!==null,`output.status must provide unresolvedCount and complete`);let x=Object.freeze({decisions:y.decisions,uncertain:Object.freeze({ids:b.ids,status:f(u,b.status,P,`output.uncertain.status`)}),status:f(u,y.status,N)});i(x.decisions,[`sint32`],u,`output.decisions`),r(u,`output.decisions.length`,x.decisions.length,g,E),i(x.uncertain.ids,[`uint32`],u,`output.uncertain.ids`),r(u,`output.uncertain.ids.length`,x.uncertain.ids.length,0,E);for(let[e,t]of[[`output.uncertain.status.count`,x.uncertain.status.count],[`output.uncertain.status.requiredCount`,x.uncertain.status.requiredCount],[`output.uncertain.status.overflow`,x.uncertain.status.overflow],[`output.status.unresolvedCount`,x.status.unresolvedCount],[`output.status.complete`,x.status.complete]])i(t,[`uint32`],u,e),n(u,e,t,1);let S=F(x),C={parameters:t.parameters};s(a,S,C),_(a,S,{separateDispatches:!0}),h(a,S,C);let w=g>0?{...C}:{};for(let e of I(x,g))_(a,e,{strictAlignedBindings:!0}),Object.assign(w,e);for(let[e,t]of Object.entries(w))c(u,(t.buffer.usage&l.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`);this.id=a,this.props=Object.freeze({...t,spatialContext:p,output:x}),this.rowCount=g,this.estimatedCommandNodeCount=v,this.boundViews=Object.freeze(w)}getCommandNodes(n){let{id:r,props:i,rowCount:a}=this,{kind:o,output:s,parameters:c}=i;t(r,n,[c,...Object.values(F(s))]),g(n,r,this.boundViews);let l=[{name:`unresolvedCount`,view:s.status.unresolvedCount,type:`u32`,access:`read_write`},{name:`complete`,view:s.status.complete,type:`u32`,access:`read_write`}];if(a===0)return[y(n,{id:`${r}-empty`,operation:M,variant:`empty`,invocationCount:1,bindings:[{name:`count`,view:s.uncertain.status.count,type:`u32`,access:`read_write`},{name:`requiredCount`,view:s.uncertain.status.requiredCount,type:`u32`,access:`read_write`},{name:`overflow`,view:s.uncertain.status.overflow,type:`u32`,access:`read_write`},...l],body:`count[countOffset] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  overflow[overflowOffset] = 0u;
  unresolvedCount[unresolvedCountOffset] = 0u;
  complete[completeOffset] = 1u;`})];e(n.device,r,`uncertain compaction scratch`,a*Uint32Array.BYTES_PER_ELEMENT,`reduce parameters.length`);let d=u(n,`${r}-source-rows`,`uint32`,a),f=u(n,`${r}-uncertain-flags`,`uint32`,a),m=u(n,`${r}-compact-rows`,`uint32`,a),h=u(n,`${r}-selected-count`,`uint32`,1),_=`vec2u(parameters[base], parameters[base + 1u])`,b=`vec2u(parameters[base + 2u], parameters[base + 3u])`,x=`vec2u(parameters[base + 4u], parameters[base + 5u])`,S={threshold:`certifiedThresholdDecision(vec4u(${_}, ${b}))`,orientation:`certifiedOrientationDecision(${_}, ${b}, ${x})`,incircle:`certifiedIncircleDecision(${_}, ${b}, ${x},
    vec2u(parameters[base + 6u], parameters[base + 7u]))`};return[y(n,{id:`${r}-classify`,operation:M,variant:o,invocationCount:a,bindings:[{name:`parameters`,view:c,type:`u32`,access:`read`},{name:`decisions`,view:s.decisions,type:`i32`,access:`read_write`},{name:`sourceRows`,view:d,type:`u32`,access:`read_write`},{name:`uncertainFlags`,view:f,type:`u32`,access:`read_write`}],declarations:j,body:`let base = parametersOffset + ${D[o]}u * index;
  let decision = ${S[o]};
  decisions[decisionsOffset + index] = decision;
  sourceRows[sourceRowsOffset + index] = index;
  uncertainFlags[uncertainFlagsOffset + index] = select(0u, 1u, decision == CERTIFIED_DECISION_UNCERTAIN);`}),...new p({id:`${r}-compaction`,input:d,flags:f,output:m,count:h}).getCommandNodes(n),v(n,{id:`${r}-publish-uncertain`,operation:M,requiredCount:h,compactIds:m,output:s.uncertain}),y(n,{id:`${r}-publish-status`,operation:M,variant:`status`,invocationCount:1,bindings:[{name:`selectedCount`,view:h,type:`u32`,access:`read`},...l],body:`let total = selectedCount[selectedCountOffset];
  unresolvedCount[unresolvedCountOffset] = total;
  complete[completeOffset] = select(0u, 1u, total == 0u);`})]}},R=64,z=40,B=2560,V=1/64,H=b({parameters:w,caption:`Synthetic estimates. Rows with overlapping bounds are queued for CPU recheck.`,createInputs:()=>Float32Array.from({length:B},(e,t)=>{let n=(t%R+.5)/R,r=(Math.floor(t/R)+.5)/z;return .14+.72*n+.13*Math.sin(2*Math.PI*(r+.5*n))}),build(e,t){let n=new Float32Array(4*B);for(let e=0;e<B;e++)n[4*e]=t[e],n[4*e+3]=V;let r=A(`threshold`,n),i=e.allocate(`parameters`,`uint32`,r.length),a=e.upload(`estimates`,`float32`,t),o=e.allocate(`decisions`,`sint32`,B),s=e.allocate(`uncertain-ids`,`uint32`,B),c=e.allocate(`uncertain-count`,`uint32`,1),l=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new L({kind:`threshold`,parameters:i.view,output:{decisions:o.view,uncertain:{ids:s.view,status:{count:c.view,requiredCount:l(`required-count`),overflow:l(`overflow`)}},status:{unresolvedCount:l(`unresolved-count`),complete:l(`complete`)}}})),{outputs:{source:a,count:c,classes:C(e,`draw-decisions`,o)},update:({threshold:e,estimateError:t})=>{for(let r=0;r<B;r++)n[4*r+1]=e,n[4*r+2]=t;i.write(r)}}},interaction:x(w,{kind:`pad`,hint:`threshold and error`,x:`threshold`,y:`estimateError`,decorate:({threshold:e,estimateError:t},n,{outputs:r,peek:i})=>{let a=i(r.count)?.[0];return{glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:a===void 0?`threshold ${e.toFixed(2)} · error ${t.toFixed(2)}`:`CPU recheck ${a} / ${B} · threshold ${e.toFixed(2)}`}}}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.source,columns:R,rows:z,range:[0,1]},{layer:`raster`,values:e.classes,columns:R,rows:z,range:[0,2],ramp:`categorical`,alpha:.94},{layer:`text`,...S({entries:[{label:`Below`,swatch:0},{label:`Above`,swatch:1},{label:`CPU recheck`,swatch:2}]})}]});export{H as default};