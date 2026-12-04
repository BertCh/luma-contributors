import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./statistics-execution-plan-BM1u8G6R.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-sort-DJW-ayr2.js";import{o as c,s as l,u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as d}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as f,i as p,n as m,r as h,t as g}from"./sorted-segment-sums-CXGMYNg_.js";import{t as _}from"./spatial-output-validation-j0DABPkV.js";import{C as v,D as y,_ as b,j as x,v as S,w as C,x as w}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as T}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as E}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as D}from"./gpu-reduction-3lRYdrui.js";import{t as O}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{r as k,u as A}from"./wgsl-common-BKrfDSni.js";import{n as j}from"./define-run-CmSjKmXo.js";import{r as M,t as N}from"./commute-flows-CmHJas7f.js";import{M as P,N as F}from"./pointer-overlay-BrluZLp7.js";import{r as I}from"./weights-D9RRnpbk.js";import{c as L,n as R,o as z}from"./text-fVlFSh6m.js";import{_ as B}from"./point-field-B6LCH9wV.js";import{Sr as V}from"./entry-preview-BpX85BBF.js";var H=4096,U=[{name:`auto-dense-pair-crossover`,kind:`auto-crossover`,quantity:`pairCount`,unit:`rows`,appliesWhen:`method auto, constraint doubly, calibration grid`,maximum:H,scope:`domain`,alternative:`method: 'sparse' for doubly constrained grid fits`,accuracyImplications:`Both routes fit the same Poisson objective; sorted compensated reductions may differ at float32 tolerance boundaries (compare predictions with 5e-4 relative tolerance).`,source:`modules/analysis/src/gpu-spatial-analysis/spatial-interaction/gpu-spatial-interaction.ts`,planner:{package:`@luma-contributors/analysis/gpu-spatial-analysis`,exportName:`GPUSpatialInteraction`}}],W=`
alias ExactCovariate = array<u32, 10>;
fn negateExact(value: ExactCovariate) -> ExactCovariate {
  var result: ExactCovariate; var carry = 1u;
  for (var word=0u;word<10u;word++) {
    let next = ~value[word] + carry;
    carry = select(0u,1u,carry != 0u && next == 0u); result[word] = next;
  }
  return result;
}
fn addExact(first: ExactCovariate, second: ExactCovariate) -> ExactCovariate {
  var result: ExactCovariate; var carry=0u;
  for (var word=0u;word<10u;word++) {
    let partial = first[word] + second[word];
    let next = partial + carry;
    carry = select(0u,1u,partial < first[word] || next < partial);
    result[word] = next;
  }
  return result;
}
fn exactFromBits(bits: u32) -> ExactCovariate {
  var result: ExactCovariate;
  let magnitude = bits & 0x7fffffffu; let exponent=magnitude >> 23u;
  if (exponent == 255u) { return result; }
  let significand = (magnitude & 0x7fffffu) | select(0x800000u,0u,exponent == 0u);
  let shift = max(exponent,1u)-1u; let word=shift/32u; let remainder=shift%32u;
  result[word] = significand << remainder;
  if (remainder != 0u) { result[word+1u] = significand >> (32u-remainder); }
  if ((bits & 0x80000000u) != 0u) { return negateExact(result); }
  return result;
}
fn equalExact(first: ExactCovariate, second: ExactCovariate) -> bool {
  for (var word=0u;word<10u;word++) { if (first[word] != second[word]) { return false; } }
  return true;
}
fn canonicalBits(bits:u32) -> u32 { return select(bits,0u,(bits & 0x7fffffffu) == 0u); }
`,G=8*2**-23;function ee(e){return e.output.coefficientStatus?256+(e.constraint===`doubly`?2*(e.originCount+e.destinationCount):0):0}function te(e,t,n){let r=n.output.coefficientStatus;if(!r)return[];let i=n.flows.length,a=[],c=o(e,`${t}-coefficient-evidence`,`uint32`,2),u=(n,r)=>o(e,`${t}-identification-${n}`,`uint32`,r),p=(e,t,n=`u32`,r=`read`)=>({name:e,view:t,type:n,access:r}),m=(n,r,i,o,s=``)=>a.push(l(e,{id:`${t}-identification-${n}`,operation:`GPUSpatialInteraction`,variant:`identification-${n.replace(/-\d+$/,``)}`,invocationCount:r,bindings:i,body:o,declarations:s})),h=e=>n.pairState?`pairState[pairStateOffset + ${e}] == 1u`:`true`,g=n.pairState?[p(`pairState`,n.pairState)]:[];m(`init`,2,[p(`evidence`,c,`u32`,`read_write`)],`evidence[evidenceOffset + index] = 0u;`);let _=n.constraint===`doubly`,v=(_?[`origin`,`destination`]:[n.constraint===`destination`?`destination`:`origin`]).map(r=>{let o=r===`origin`?n.origins:n.destinations,c=r===`origin`?n.originCount:n.destinationCount,l=n.constraint===`unconstrained`?1:c,_=u(`${r}-keys`,i),v=u(`${r}-indices`,i),y=u(`${r}-sorted-keys`,i),b=u(`${r}-sorted-indices`,i),x=u(`${r}-offsets`,l+1);return m(`${r}-keys`,i,[p(`ids`,o),...g,p(`keys`,_,`u32`,`read_write`),p(`indices`,v,`u32`,`read_write`)],`
      keys[keysOffset + index] = select(${l}u,${n.constraint===`unconstrained`?`0u`:`ids[idsOffset + index]`},${h(`index`)} && ids[idsOffset + index] < ${c}u);
      indices[indicesOffset + index] = index;`),a.push(...new s({id:`${t}-identification-${r}-sort`,keys:_,values:v,outputKeys:y,outputValues:b,keyBits:f(l),algorithm:`radix`}).getCommandNodes(e)),a.push(...d(e,{id:`${t}-identification-${r}`,operation:`GPUSpatialInteraction`,groupCount:l,sortedGroupKeys:y,segmentOffsets:x})),{axis:r,ids:o,count:l,sortedIndices:b,offsets:x}});if(_){let e=n.originCount+n.destinationCount,t=u(`potentials-a`,e*11),r=u(`potentials-b`,e*11);m(`potentials-init`,e,[p(`records`,t,`u32`,`read_write`)],`let base=index*11u; records[recordsOffset + base] = index; for (var word=1u;word<11u;word++) {records[recordsOffset + base + word]=0u;}`);for(let i=0;i<e;i++){for(let e of v){let a=e.axis===`origin`,o=a?n.destinations:n.origins;m(`${e.axis}-propagate-${i}`,e.count,[p(`indices`,e.sortedIndices),p(`offsets`,e.offsets),p(`otherIds`,o),p(`covariateBits`,n.covariate),p(`records`,t),p(`result`,r,`u32`,`read_write`)],`
          let vertex=index + ${a?0:n.originCount}u; let base=vertex*11u;
          var label=records[recordsOffset + base]; var potential:ExactCovariate;
          for (var word=0u;word<10u;word++) {potential[word]=records[recordsOffset + base + 1u + word];}
          for (var slot=offsets[offsetsOffset + index];slot<offsets[offsetsOffset + index + 1u];slot++) {
            let pair=indices[indicesOffset + slot]; let other=otherIds[otherIdsOffset + pair];
            if (other >= ${a?n.destinationCount:n.originCount}u) {continue;}
            let otherBase=(other + ${a?n.originCount:0}u)*11u;
            let otherLabel=records[recordsOffset + otherBase];
            if (otherLabel < label) {
              var otherPotential:ExactCovariate;
              for (var word=0u;word<10u;word++) {otherPotential[word]=records[recordsOffset + otherBase + 1u + word];}
              potential=addExact(exactFromBits(covariateBits[covariateBitsOffset + pair]),negateExact(otherPotential)); label=otherLabel;
            }
          }
          result[resultOffset + base]=label;
          for (var word=0u;word<10u;word++) {result[resultOffset + base + 1u + word]=potential[word];}`,W)}[t,r]=[r,t]}m(`structural`,i,[p(`origins`,n.origins),p(`destinations`,n.destinations),p(`covariateBits`,n.covariate),...g,p(`records`,t),p(`evidence`,c,`atomic<u32>`,`read_write`)],`
      if (${h(`index`)}) {
        let origin=origins[originsOffset + index]; let destination=destinations[destinationsOffset + index];
        if (origin < ${n.originCount}u && destination < ${n.destinationCount}u) {
          var first:ExactCovariate;var second:ExactCovariate;
          for (var word=0u;word<10u;word++) {first[word]=records[recordsOffset + origin*11u+1u+word];second[word]=records[recordsOffset + (${n.originCount}u+destination)*11u+1u+word];}
          let bits=covariateBits[covariateBitsOffset + index];
          if ((bits & 0x7fffffffu) >= 0x7f800000u || !equalExact(addExact(first,second),exactFromBits(bits))) {atomicOr(&evidence[evidenceOffset],1u);}
        }
      }`,W)}else{let e=v[0];m(`structural`,i,[p(`ids`,e.ids),p(`indices`,e.sortedIndices),p(`offsets`,e.offsets),p(`covariateBits`,n.covariate),...g,p(`evidence`,c,`atomic<u32>`,`read_write`)],`
      if (${h(`index`)} && ids[idsOffset + index] < ${e.axis===`origin`?n.originCount:n.destinationCount}u) {
        let group=${n.constraint===`unconstrained`?`0u`:`ids[idsOffset + index]`};
        let first=indices[indicesOffset + offsets[offsetsOffset + group]];
        let bits=canonicalBits(covariateBits[covariateBitsOffset + index]);
        if (bits != canonicalBits(covariateBits[covariateBitsOffset + first]) || (bits & 0x7fffffffu) >= 0x7f800000u) {atomicOr(&evidence[evidenceOffset],1u);}
      }`,W)}return m(`profile`,n.coefficients.length,[p(`candidates`,n.output.candidates,`f32`),p(`evidence`,c,`atomic<u32>`,`read_write`)],`
    let valid=candidates[candidatesOffset + index*4u+3u] == 0.0;
    let first=candidates[candidatesOffset];let value=candidates[candidatesOffset + index*4u];
    var flags=select(4u,0u,valid);
    if (valid && abs(value-first) > ${G} * max(1.0,max(abs(first),abs(value)))) {flags |= 1u;}
    atomicOr(&evidence[evidenceOffset + 1u],flags);`),m(`publish`,1,[p(`evidence`,c),p(`status`,n.output.status),p(`output`,r,`u32`,`read_write`)],`
    let sampled=evidence[evidenceOffset + 1u];var code=0u;
    if (${new Set(n.coefficients.map(Math.fround)).size>1&&n.calibration!==`bounded`} && (sampled & 4u) == 0u) {code=select(2u,3u,(sampled & 1u) != 0u);}
    if (evidence[evidenceOffset] == 0u) {code=1u;}
    if (status[statusOffset] != 0u && status[statusOffset] != 4u) {code=0u;}
    output[outputOffset]=code;`),a}var ne=`
${E}
fn getBalancedPrediction(prediction: f32, total: f32, sum: f32) -> f32 {
  if (!(sum > 0.0) || !(prediction > 0.0) || !(total > 0.0)) { return 0.0; }
  if (prediction == sum) { return total; }
  let predictionParts = frexp(prediction);
  let totalParts = frexp(total);
  let sumParts = frexp(sum);
  // Each fraction is in [0.5, 1), so this intermediate stays in [0.25, 2).
  let productParts = frexp(getScaledQuotient(predictionParts.fract * totalParts.fract, sumParts.fract, 1.0, 0));
  let exponent = predictionParts.exp + totalParts.exp - sumParts.exp + productParts.exp;
  // ldexp requires an exponent <= 128. Only an unrepresentable final result overflows.
  if (exponent > 128) { var overflowBits = 0x7f800000u; return bitcast<f32>(overflowBits); }
  if (exponent < -149) { return 0.0; }
  return ldexp(productParts.fract, exponent);
}`,re=`
fn getPoissonHalfDeviance(flow: f32, prediction: f32) -> f32 {
  if (!(flow > 0.0)) { return prediction; }
  var relative = (prediction - flow) / flow;
  // Apple Metal divides as a * (1 / b): at flow >= 2^126 the reciprocal is subnormal and
  // flushes to zero. Divide by flow / 8 (an exact exponent decrement) and scale the numerator.
  let flowBits = bitcast<u32>(flow);
  if (flowBits >= 0x7e800000u) {
    let scaledFlow = bitcast<f32>(flowBits - (3u << 23u));
    relative = ((prediction - flow) * 0.125) / scaledFlow;
  }
  if (abs(relative) < 0.125) {
    // r-log(1+r) = r^2(1/2-r/3+r^2/4-...). At |r|<1/8,
    // the remainder from degree 13 is below 3e-11 relative to the leading term.
    var polynomial = 0.5;
    var power = 1.0;
    for (var degree = 3u; degree <= 12u; degree++) {
      power *= -relative;
      polynomial += power / f32(degree);
    }
    return flow * relative * relative * polynomial;
  }
  return flow * (log(flow) - log(prediction)) - flow + prediction;
}`;function ie(e,t,n){let r=n.flows.length,i=Math.max(n.originCount,n.destinationCount),a=[],p=(n,r,i=`float32`)=>o(e,`${t}-${n}`,i,r),g=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),_=(e,t,n=`read`)=>g(e,t,n,`u32`),v=p(`control`,4,`uint32`),y=p(`support`,r,`uint32`),b=p(`invalid`,r,`uint32`),x=p(`invalid-total`,1,`uint32`),S=p(`contributions`,r),C=p(`observed`,1),w=p(`working-predictions`,r),T=p(`exponents`,r),E=p(`invalid-exponents`,r,`uint32`),O=p(`invalid-exponent-total`,1,`uint32`),j=p(`minimum-exponent`,1),M=p(`maximum-exponent`,1),N=p(`sorted-contributions`,r),P=p(`errors`,i),F=p(`error`,1),I=p(`deviance`,1),L=p(`error-offsets`,2,`uint32`),R=p(`pair-offsets`,2,`uint32`),z=`const COEFFICIENTS = array<f32, ${n.coefficients.length}>(${n.coefficients.map(u).join(`, `)});`,B=n.pairState?`pairState[pairStateOffset + index]`:`1u`,V=n.pairState?[_(`pairState`,n.pairState)]:[],H=c(e,{id:`${t}-balance-dispatch`,operation:`GPUSpatialInteraction`,shapes:[[r],h(n.originCount),h(n.destinationCount),[i],h(1)]}),U=t=>{a.push(l(e,t))};U({id:`${t}-support`,operation:`GPUSpatialInteraction`,variant:`sparse-support`,invocationCount:r,bindings:[_(`origins`,n.origins),_(`destinations`,n.destinations),g(`flows`,n.flows),...V,_(`support`,y,`read_write`),_(`invalid`,b,`read_write`),g(`contributions`,S,`read_write`)],declarations:A,body:`let state = ${B}; let flow = flows[flowsOffset + index];
let bad = state != 2u && (state > 2u || origins[originsOffset + index] >= ${n.originCount}u ||
  destinations[destinationsOffset + index] >= ${n.destinationCount}u || !isFiniteBits(flow) || flow < 0.0 || (state == 0u && flow != 0.0));
let included = state == 1u && !bad;
support[supportOffset + index] = select(0u, 1u, included);
invalid[invalidOffset + index] = select(0u, 1u, bad);
contributions[contributionsOffset + index] = select(0.0, flow, included);`}),a.push(...new D({id:`${t}-invalid-reduce`,input:b,output:x,operation:`max`}).getCommandNodes(e)),a.push(...new D({id:`${t}-observed-reduce`,input:S,output:C,operation:`sum`}).getCommandNodes(e));let W=[[`origin`,n.originCount,n.origins,1],[`destination`,n.destinationCount,n.destinations,2]].map(([n,i,o,c])=>{let l=p(`${n}-keys`,r,`uint32`),u=p(`${n}-indices`,r,`uint32`),m=p(`${n}-sorted-keys`,r,`uint32`),h=p(`${n}-sorted-indices`,r,`uint32`),g=p(`${n}-offsets`,i+1,`uint32`),v=p(`${n}-totals`,i),b=p(`${n}-sums`,i);return U({id:`${t}-${n}-keys`,operation:`GPUSpatialInteraction`,variant:`sparse-group-keys`,invocationCount:r,bindings:[_(`ids`,o),_(`support`,y),_(`keys`,l,`read_write`),_(`indices`,u,`read_write`)],body:`keys[keysOffset + index] = select(${i}u, ids[idsOffset + index], support[supportOffset + index] != 0u);
indices[indicesOffset + index] = index;`}),a.push(...new s({id:`${t}-${n}-sort`,keys:l,values:u,outputKeys:m,outputValues:h,keyBits:f(i),algorithm:`radix`}).getCommandNodes(e)),a.push(...d(e,{id:`${t}-${n}`,operation:`GPUSpatialInteraction`,groupCount:i,sortedGroupKeys:m,segmentOffsets:g})),{name:n,count:i,ids:o,sortedIndices:h,offsets:g,totals:v,sums:b,gateIndex:c}}),G=(n,i,o,s,c)=>{U({id:`${t}-${s}-${n.name}-gather`,operation:`GPUSpatialInteraction`,variant:`sparse-gather`,invocationCount:r,...c?H.getGate(0):{},bindings:[g(`source`,i),_(`indices`,n.sortedIndices),g(`sorted`,N,`read_write`)],body:`sorted[sortedOffset + index] = source[sourceOffset + indices[indicesOffset + index]];`}),a.push(K(e,{id:`${t}-${s}-${n.name}-reduce`,operation:`GPUSpatialInteraction`,segmentCount:n.count,input:N,segmentOffsets:n.offsets,output:o,...c?H.getGate(n.gateIndex):{}}))};for(let e of W)G(e,S,e.totals,`observed`,!1);U({id:`${t}-initialize-output`,operation:`GPUSpatialInteraction`,variant:`sparse-initialize-output`,invocationCount:r,bindings:[g(`output`,n.output.predictions,`read_write`),g(`summary`,n.output.summary,`read_write`),_(`status`,n.output.status,`read_write`),_(`control`,v,`read_write`),_(`pairOffsets`,R,`read_write`),_(`errorOffsets`,L,`read_write`)],declarations:k,body:`output[outputOffset + index] = getNaN();
if (index == 0u) {
  for (var slot = 0u; slot < 4u; slot++) { summary[summaryOffset + slot] = getNaN(); control[controlOffset + slot] = 0u; }
  status[statusOffset] = 3u;
  pairOffsets[pairOffsetsOffset] = 0u; pairOffsets[pairOffsetsOffset + 1u] = ${r}u;
  errorOffsets[errorOffsetsOffset] = 0u; errorOffsets[errorOffsetsOffset + 1u] = ${i}u;
}`});for(let o=0;o<n.coefficients.length;o++){let s=`candidate-${o}`;U({id:`${t}-${s}-exponents`,operation:`GPUSpatialInteraction`,variant:`sparse-exponents`,invocationCount:r,bindings:[g(`covariate`,n.covariate),_(`support`,y),_(`control`,v),g(`exponents`,T,`read_write`),_(`invalid`,E,`read_write`)],declarations:`${z}\n${A}`,body:`var exponent = 0.0; var bad = false;
if (support[supportOffset + index] != 0u) { exponent = COEFFICIENTS[control[controlOffset]] * covariate[covariateOffset + index]; bad = !isFiniteBits(exponent); }
exponents[exponentsOffset + index] = select(exponent, 0.0, bad);
invalid[invalidOffset + index] = select(0u, 1u, bad);`});for(let[n,r,i,o,c]of[[`invalid-exponent`,E,O,`max`,void 0],[`minimum-exponent`,T,j,`min`,y],[`maximum-exponent`,T,M,`max`,y]])a.push(...new D({id:`${t}-${s}-${n}`,input:r,output:i,operation:o,mask:c}).getCommandNodes(e));U({id:`${t}-${s}-initialize`,operation:`GPUSpatialInteraction`,variant:`sparse-initialize-candidate`,invocationCount:1,bindings:[_(`invalid`,x),_(`invalidExponent`,O),g(`observed`,C),g(`minimumExponent`,j),g(`maximumExponent`,M),_(`control`,v,`read_write`),g(`error`,F,`read_write`),H.binding],declarations:`${A}\n${k}`,body:`var code = 0u;
if (invalid[invalidOffset] != 0u || invalidExponent[invalidExponentOffset] != 0u || !isFiniteBits(observed[observedOffset])) { code = 3u; }
else if (!(observed[observedOffset] > 0.0)) { code = 2u; }
else if (maximumExponent[maximumExponentOffset] - minimumExponent[minimumExponentOffset] > 80.0) { code = 4u; }
control[controlOffset + 1u] = code; control[controlOffset + 2u] = 0u; control[controlOffset + 3u] = 0u;
error[errorOffset] = select(getNaN(), 0.0, code == 0u);
${H.armWGSL}
if (code != 0u) { ${H.disarmWGSL} }`}),U({id:`${t}-${s}-predictions`,operation:`GPUSpatialInteraction`,variant:`sparse-initialize-predictions`,invocationCount:r,bindings:[g(`exponents`,T),g(`maximumExponent`,M),_(`control`,v),...V,g(`predictions`,w,`read_write`)],declarations:k,body:`var prediction = getNaN(); let state = ${B};
if (control[controlOffset + 1u] == 0u) {
  if (state == 0u) { prediction = 0.0; }
  if (state == 1u) { prediction = exp(exponents[exponentsOffset + index] - maximumExponent[maximumExponentOffset]); }
}
predictions[predictionsOffset + index] = prediction;`});for(let o=0;o<(n.maximumIterations??256);o++){let c=`${s}-round-${o}`;for(let e of W)G(e,w,e.sums,`${c}-balance`,!0),U({id:`${t}-${c}-${e.name}-scale`,operation:`GPUSpatialInteraction`,variant:`sparse-scale`,declarations:ne,invocationCount:r,...H.getGate(0),bindings:[_(`ids`,e.ids),_(`support`,y),g(`totals`,e.totals),g(`sums`,e.sums),g(`predictions`,w,`read_write`)],body:`if (support[supportOffset + index] != 0u) {
  let group = ids[idsOffset + index]; let total = totals[totalsOffset + group]; let sum = sums[sumsOffset + group];
  predictions[predictionsOffset + index] = getBalancedPrediction(predictions[predictionsOffset + index], total, sum);
}`});for(let e of W)G(e,w,e.sums,`${c}-fitted`,!0);U({id:`${t}-${c}-errors`,operation:`GPUSpatialInteraction`,variant:`sparse-marginal-errors`,invocationCount:i,...H.getGate(3),bindings:[g(`originTotals`,W[0].totals),g(`originSums`,W[0].sums),g(`destinationTotals`,W[1].totals),g(`destinationSums`,W[1].sums),g(`errors`,P,`read_write`)],declarations:A,body:`var error = 0.0;
if (index < ${n.originCount}u) {
  let total = originTotals[originTotalsOffset + index]; let sum = originSums[originSumsOffset + index];
  error = select(abs(sum - total) / max(1.0, total), bitcast<f32>(0x7f800000u | (index & 0u)), !isFiniteBits(sum));
}
if (index < ${n.destinationCount}u) {
  let total = destinationTotals[destinationTotalsOffset + index]; let sum = destinationSums[destinationSumsOffset + index];
  error = max(error, select(abs(sum - total) / max(1.0, total), bitcast<f32>(0x7f800000u | (index & 0u)), !isFiniteBits(sum)));
}
errors[errorsOffset + index] = error;`}),a.push(m(e,{id:`${t}-${c}-error-reduce`,operation:`GPUSpatialInteraction`,segmentCount:1,input:P,segmentOffsets:L,output:F,reduction:`max`,...H.getGate(4)})),U({id:`${t}-${c}-check`,operation:`GPUSpatialInteraction`,variant:`sparse-convergence`,invocationCount:1,bindings:[g(`error`,F),_(`control`,v,`read_write`),H.binding],body:`if (control[controlOffset + 1u] != 0u) { return; }
control[controlOffset + 2u]++;
if (error[errorOffset] <= ${u(n.tolerance??1e-5)}) {
  control[controlOffset + 1u] = 5u; ${H.disarmWGSL}
}`})}U({id:`${t}-${s}-deviance`,operation:`GPUSpatialInteraction`,variant:`sparse-deviance`,declarations:re,invocationCount:r,bindings:[_(`support`,y),g(`flows`,n.flows),g(`predictions`,w),g(`contributions`,S,`read_write`)],body:`var term = 0.0;
if (support[supportOffset + index] != 0u) {
  let flow = flows[flowsOffset + index]; let prediction = predictions[predictionsOffset + index];
  term = getPoissonHalfDeviance(flow, prediction);
}
contributions[contributionsOffset + index] = 2.0 * term;`}),a.push(K(e,{id:`${t}-${s}-deviance-reduce`,operation:`GPUSpatialInteraction`,segmentCount:1,input:S,segmentOffsets:R,output:I})),U({id:`${t}-${s}-select`,operation:`GPUSpatialInteraction`,variant:`sparse-select`,invocationCount:1,bindings:[_(`control`,v,`read_write`),g(`deviance`,I),g(`error`,F),g(`diagnostics`,n.output.candidates,`read_write`),g(`summary`,n.output.summary,`read_write`),_(`status`,n.output.status,`read_write`)],declarations:`${z}\n${k}\n${A}`,body:`let candidate = control[controlOffset]; let initialization = control[controlOffset + 1u];
var code = initialization;
if (initialization == 0u || initialization == 5u) { code = select(1u, 0u, initialization == 5u && isFiniteBits(deviance[devianceOffset])); }
let fitted = initialization == 0u || initialization == 5u;
let value = max(0.0, deviance[devianceOffset]);
diagnostics[diagnosticsOffset + 4u * candidate] = select(getNaN(), value, fitted);
diagnostics[diagnosticsOffset + 4u * candidate + 1u] = error[errorOffset];
diagnostics[diagnosticsOffset + 4u * candidate + 2u] = f32(control[controlOffset + 2u]);
diagnostics[diagnosticsOffset + 4u * candidate + 3u] = f32(code);
if (status[statusOffset] != 0u) {
  if (code == 3u) { status[statusOffset] = 2u; }
  else if (code == 2u && status[statusOffset] != 2u) { status[statusOffset] = 1u; }
}
if (code == 0u && (status[statusOffset] != 0u || value < summary[summaryOffset + 1u])) {
  control[controlOffset + 3u] = 1u; status[statusOffset] = 0u;
  summary[summaryOffset] = COEFFICIENTS[candidate]; summary[summaryOffset + 1u] = value;
  summary[summaryOffset + 2u] = error[errorOffset]; summary[summaryOffset + 3u] = f32(control[controlOffset + 2u]);
}`}),U({id:`${t}-${s}-publish`,operation:`GPUSpatialInteraction`,variant:`sparse-publish`,invocationCount:r,bindings:[_(`control`,v),g(`predictions`,w),g(`output`,n.output.predictions,`read_write`)],body:`if (control[controlOffset + 3u] != 0u) { output[outputOffset + index] = predictions[predictionsOffset + index]; }`}),U({id:`${t}-${s}-advance`,operation:`GPUSpatialInteraction`,variant:`sparse-advance`,invocationCount:1,bindings:[_(`control`,v,`read_write`)],body:`control[controlOffset]++;`})}if(n.output.originResiduals||n.output.destinationResiduals){U({id:`${t}-residual-contributions`,operation:`GPUSpatialInteraction`,variant:`sparse-residual-contributions`,invocationCount:r,bindings:[_(`support`,y),g(`flows`,n.flows),g(`predictions`,n.output.predictions),g(`contributions`,S,`read_write`)],body:`contributions[contributionsOffset + index] = select(0.0, flows[flowsOffset + index] - predictions[predictionsOffset + index], support[supportOffset + index] != 0u);`});for(let[e,r]of[n.output.originResiduals,n.output.destinationResiduals].entries())r&&(G(W[e],S,r,`residual`,!1),U({id:`${t}-${W[e].name}-residual-status`,operation:`GPUSpatialInteraction`,variant:`sparse-residual-status`,invocationCount:r.length,bindings:[_(`status`,n.output.status),g(`residuals`,r,`read_write`)],declarations:k,body:`if (status[statusOffset] != 0u) { residuals[residualsOffset + index] = getNaN(); }`}))}return a}var ae=16777215;function K(e,t){let[n,r]=h(t.segmentCount);return l(e,{id:t.id,operation:t.operation,variant:`sparse-compensated-sum`,invocationCount:n,workgroupSize:r,guardIndex:!1,condition:t.condition,extraResources:t.extraResources,bindings:[{name:`contributions`,view:t.input,type:`f32`,access:`read`},{name:`offsets`,view:t.segmentOffsets,type:`u32`,access:`read`},{name:`totals`,view:t.output,type:`f32`,access:`read_write`}],declarations:`${g}\n${O}`,body:`let firstSegment = index / 256u;
let segmentStride = INVOCATION_COUNT / 256u;
for (var segmentPass = 0u; segmentPass < ${Math.ceil(t.segmentCount/ae)}u; segmentPass++) {
  let segment = firstSegment + segmentPass * segmentStride;
  let included = index < INVOCATION_COUNT && segment < ${t.segmentCount}u;
  var partialSum = 0.0; var compensation = 0.0;
  if (included) {
    let begin = offsets[offsetsOffset + segment];
    let end = min(offsets[offsetsOffset + segment + 1u], ${t.input.length}u);
    for (var row = begin + localInvocationIndex; row < end; row += 256u) {
      let contribution = contributions[contributionsOffset + row];
      let next = partialSum + contribution;
      compensation += getAdditionRoundingError(partialSum, contribution, next);
      partialSum = next;
    }
  }
  partialSum += compensation;
  ${p()}
  if (included && localInvocationIndex == 0u) { totals[totalsOffset + segment] = partialSums[0]; }
  workgroupBarrier();
}`})}var q=2147483648,J=2147483647,oe=128,se=4096,ce=64,le=256,ue=13,de=64,fe=256,pe=16,Y=60,me=class{props;static get routes(){return U}static getExecutionPlan(e,t){return X(e,t)}id;method;estimatedCommandNodeCount;constructor(n){this.props=n,this.props=n={...n,coefficients:[...n.coefficients],output:{...n.output}},this.id=n.id??`spatial-interaction`;let r=n.flows.length;e(this.id,[`auto`,`dense`,`sparse`].includes(n.method??`auto`),`method must be auto, dense or sparse`);let i=X(n);if(this.method=i.route,e(this.id,this.method!==`sparse`||n.constraint===`doubly`&&n.calibration!==`bounded`,`method sparse requires constraint doubly and calibration grid`),_(this.id,n.output,[{read:this.method===`dense`?[n.output.candidates]:[],write:[n.output.predictions,n.output.summary,n.output.status]},...this.method===`dense`?[{read:[n.output.candidates],write:[n.output.summary,n.output.status]}]:[[n.output.summary,n.output.status,n.output.candidates]],[n.output.status,n.output.calibration],...n.output.coefficientStatus?[{read:[n.output.status],write:[n.output.coefficientStatus]}]:[],...n.output.originResiduals?[{read:[n.output.status,...this.method===`dense`?[n.output.predictions]:[]],write:[n.output.originResiduals]}]:[],...n.output.destinationResiduals?[{read:[n.output.status,...this.method===`dense`?[n.output.predictions]:[]],write:[n.output.destinationResiduals]}]:[]]),b(this.id,`maximumCalibrationIterations`,n.maximumCalibrationIterations??32,1,ce),n.output.calibration&&n.calibration!==`bounded`)throw Error(`${this.id}: calibration output requires bounded calibration`);if(![`grid`,`bounded`].includes(n.calibration??`grid`)||!(Number.isFinite(n.coefficientTolerance??1e-5)&&(n.coefficientTolerance??1e-5)>0)||n.calibration===`bounded`&&(n.coefficients.length!==2||!(n.coefficients[0]<n.coefficients[1])))throw Error(`${this.id}: invalid calibration settings`);if(b(this.id,`pairs`,r,1,this.method===`dense`?H:q),b(this.id,`originCount`,n.originCount,1,this.method===`dense`?128:J),b(this.id,`destinationCount`,n.destinationCount,1,this.method===`dense`?128:J),b(this.id,`coefficient candidates`,n.coefficients.length,1,oe),b(this.id,`maximumIterations`,n.maximumIterations??256,1,se),!n.coefficients.every(Number.isFinite)||![`unconstrained`,`origin`,`destination`,`doubly`].includes(n.constraint)||!Number.isFinite(n.tolerance??1e-5)||(n.tolerance??1e-5)<=0)throw Error(`${this.id}: invalid model settings`);for(let[e,t]of n.coefficients.entries())w(this.id,`coefficients[${e}]`,t);w(this.id,`tolerance`,n.tolerance??1e-5,Number.MIN_VALUE),w(this.id,`coefficientTolerance`,n.coefficientTolerance??1e-5,Number.MIN_VALUE),n.calibration===`bounded`&&w(this.id,`coefficient bracket width`,Math.fround(n.coefficients[1])-Math.fround(n.coefficients[0]),Number.MIN_VALUE),this.estimatedCommandNodeCount=ee(n)+(this.method===`sparse`?le+n.coefficients.length*(de+ue*(n.maximumIterations??256)):8+(n.calibration===`bounded`?2*(n.maximumCalibrationIterations??32):0)),S(this.id,this.estimatedCommandNodeCount),t(this.id,i);for(let[e,t,i]of[[n.origins,`uint32`,r],[n.destinations,`uint32`,r],[n.flows,`float32`,r],[n.covariate,`float32`,r],[n.pairState,`uint32`,r],[n.output.predictions,`float32`,r],[n.output.summary,`float32`,4],[n.output.status,`uint32`,1],[n.output.coefficientStatus,`uint32`,1],[n.output.candidates,`float32`,n.coefficients.length*4],[n.output.calibration,`float32`,4],[n.output.originResiduals,`float32`,n.originCount],[n.output.destinationResiduals,`float32`,n.destinationCount]])if(e&&(x(e,[t],this.id),e.length!==i))throw Error(`${this.id}: shape mismatch`);C(this.id,Object.values(n.output),[n.origins,n.destinations,n.flows,n.covariate,n.pairState])}getCommandNodes(e){t(this.id,X(this.props,e.device.limits));let{id:n,props:r}=this,i=r.flows.length;T(e,n,{origins:r.origins,destinations:r.destinations,flows:r.flows,covariate:r.covariate,pairState:r.pairState,...Object.fromEntries(Object.entries(r.output).map(([e,t])=>[`output.${e}`,t]))});for(let[t,a]of[[`pair scratch`,i*4],[`balancing dispatch`,this.method===`sparse`?Y:0],[`origin offsets`,this.method===`sparse`?(r.originCount+1)*4:0],[`destination offsets`,this.method===`sparse`?(r.destinationCount+1)*4:0],[`sort histogram`,this.method===`sparse`?Math.ceil(i/fe)*Math.min(pe,2**f(Math.max(r.originCount,r.destinationCount)))*4:0],[`candidate predictions`,this.method===`dense`?(i+Number(r.calibration===`bounded`))*r.coefficients.length*4:0]])v(e.device,n,t,a,`reduce pair or group counts`);if(this.method===`sparse`)return[...ie(e,n,r),...te(e,n,r)];let a=r.coefficients.length,s=r.calibration===`bounded`,c=s?o(e,`${n}-coefficient-values`,`float32`,2):void 0,d=s?o(e,`${n}-bracket`,`float32`,4):void 0,p=o(e,`${n}-candidate-predictions`,`float32`,i*a+(s?a:0)),m=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),h=[m(`origins`,r.origins,`read`,`u32`),m(`destinations`,r.destinations,`read`,`u32`),m(`flows`,r.flows),m(`covariate`,r.covariate),...r.pairState?[m(`pairState`,r.pairState,`read`,`u32`)]:[]],g=`${ne}
${re}
${k}\n${A}\nconst COEFFICIENTS = array<f32, ${a}>(${r.coefficients.map(u).join(`, `)});`;y(n,e,[r.origins,r.destinations,r.flows,r.covariate,r.pairState,...Object.values(r.output)]);let _=t=>l(e,{id:t,operation:`GPUSpatialInteraction`,variant:r.constraint,invocationCount:a,bindings:[...h,m(`predictions`,p,`read_write`),m(`diagnostics`,r.output.candidates,`read_write`),...c?[m(`coefficientValues`,c)]:[]],declarations:g,body:`var originTotals: array<f32, ${r.originCount}>; var destinationTotals: array<f32, ${r.destinationCount}>; var observed = 0.0; var largest = -3.402823e38; var smallest = 3.402823e38; var invalid = false;
for (var pair = 0u; pair < ${i}u; pair++) {
 let state = ${r.pairState?`pairState[pairStateOffset + pair]`:`1u`}; let flow = flows[flowsOffset + pair]; let origin = origins[originsOffset + pair]; let destination = destinations[destinationsOffset + pair];
 predictions[predictionsOffset + index * ${i}u + pair] = getNaN();
${s?`if (pair == 0u) { predictions[predictionsOffset + ${i*a}u + index] = 0.0; }`:``}
 if (state == 2u) { continue; } if (state > 2u || origin >= ${r.originCount}u || destination >= ${r.destinationCount}u || !isFiniteBits(flow) || flow < 0.0 || (state == 0u && flow != 0.0)) { invalid = true; continue; }
 if (state == 0u) { continue; } let exponent = ${c?`coefficientValues[coefficientValuesOffset + index]`:`COEFFICIENTS[index]`} * covariate[covariateOffset + pair]; if (!isFiniteBits(exponent)) { invalid = true; continue; }
 largest = max(largest, exponent); smallest = min(smallest, exponent); observed += flow; originTotals[origin] += flow; destinationTotals[destination] += flow;
}
invalid = invalid || !isFiniteBits(observed);
var code = select(0u, 2u, invalid); if (!(observed > 0.0)) { code = select(1u, 2u, invalid); }
if (code != 0u) { diagnostics[diagnosticsOffset + index * 4u] = getNaN(); diagnostics[diagnosticsOffset + index * 4u + 1u] = getNaN(); diagnostics[diagnosticsOffset + index * 4u + 2u] = 0.0; diagnostics[diagnosticsOffset + index * 4u + 3u] = f32(code + 1u); return; }
if (largest - smallest > 80.0) { diagnostics[diagnosticsOffset + index * 4u] = getNaN(); diagnostics[diagnosticsOffset + index * 4u + 1u] = getNaN(); diagnostics[diagnosticsOffset + index * 4u + 2u] = 0.0; diagnostics[diagnosticsOffset + index * 4u + 3u] = 4.0; return; }
// Each candidate invocation owns one disjoint storage slice; no pair-sized private array.
for (var pair = 0u; pair < ${i}u; pair++) { if (${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 0u) { predictions[predictionsOffset + index * ${i}u + pair] = 0.0; } }
var sum = 0.0;
for (var pair = 0u; pair < ${i}u; pair++) { if (${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 1u) { predictions[predictionsOffset + index * ${i}u + pair] = exp(${c?`coefficientValues[coefficientValuesOffset + index]`:`COEFFICIENTS[index]`} * covariate[covariateOffset + pair] - largest); sum += predictions[predictionsOffset + index * ${i}u + pair]; } }
${r.constraint===`unconstrained`?`for (var pair = 0u; pair < ${i}u; pair++) { predictions[predictionsOffset + index * ${i}u + pair] *= observed / sum; }`:``}
var error = 0.0; var iterations = 0u; var converged = ${r.constraint===`unconstrained`?`true`:`false`};
${r.constraint===`unconstrained`?``:`for (var iteration = 0u; iteration < ${r.maximumIterations??256}u; iteration++) {
${r.constraint===`destination`?``:`var sums: array<f32, ${r.originCount}>; for (var pair = 0u; pair < ${i}u; pair++) { if (${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 1u) { sums[origins[originsOffset + pair]] += predictions[predictionsOffset + index * ${i}u + pair]; } }
for (var pair = 0u; pair < ${i}u; pair++) { if (${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 1u) { let origin = origins[originsOffset + pair]; predictions[predictionsOffset + index * ${i}u + pair] = getBalancedPrediction(predictions[predictionsOffset + index * ${i}u + pair], originTotals[origin], sums[origin]); } }`}
${r.constraint===`origin`?``:`var destinationSums: array<f32, ${r.destinationCount}>; for (var pair = 0u; pair < ${i}u; pair++) { if (${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 1u) { destinationSums[destinations[destinationsOffset + pair]] += predictions[predictionsOffset + index * ${i}u + pair]; } }
for (var pair = 0u; pair < ${i}u; pair++) { if (${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 1u) { let destination = destinations[destinationsOffset + pair]; predictions[predictionsOffset + index * ${i}u + pair] = getBalancedPrediction(predictions[predictionsOffset + index * ${i}u + pair], destinationTotals[destination], destinationSums[destination]); } }`}
var fittedOrigins: array<f32, ${r.originCount}>; var fittedDestinations: array<f32, ${r.destinationCount}>;
for (var pair = 0u; pair < ${i}u; pair++) { if (${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 1u) { fittedOrigins[origins[originsOffset + pair]] += predictions[predictionsOffset + index * ${i}u + pair]; fittedDestinations[destinations[destinationsOffset + pair]] += predictions[predictionsOffset + index * ${i}u + pair]; } }
error = 0.0;
${r.constraint===`destination`?``:`for (var origin = 0u; origin < ${r.originCount}u; origin++) { error = max(error, abs(fittedOrigins[origin] - originTotals[origin]) / max(1.0, originTotals[origin])); }`}
${r.constraint===`origin`?``:`for (var destination = 0u; destination < ${r.destinationCount}u; destination++) { error = max(error, abs(fittedDestinations[destination] - destinationTotals[destination]) / max(1.0, destinationTotals[destination])); }`}
iterations++; if (error <= ${u(r.tolerance??1e-5)}) { converged = true; break; }
}`}
var deviance = 0.0; ${s?`var exact = true;`:``}
for (var pair = 0u; pair < ${i}u; pair++) { let state = ${r.pairState?`pairState[pairStateOffset + pair]`:`1u`};
if (state == 2u) { continue; }
if (state == 1u) { let flow = flows[flowsOffset + pair]; let prediction = predictions[predictionsOffset + index * ${i}u + pair]; if (!isFiniteBits(prediction) || prediction < 0.0 || (flow > 0.0 && !(prediction > 0.0))) { converged = false; }
${s?`exact = exact && prediction == flow;`:``}
deviance += 2.0 * getPoissonHalfDeviance(flow, prediction); }
}
diagnostics[diagnosticsOffset + index * 4u] = max(0.0, deviance);
diagnostics[diagnosticsOffset + index * 4u + 1u] = error;
diagnostics[diagnosticsOffset + index * 4u + 2u] = f32(iterations);
${s?`predictions[predictionsOffset + ${i*a}u + index] = select(0.0, 1.0, exact);`:``}
diagnostics[diagnosticsOffset + index * 4u + 3u] = select(1.0, 0.0, converged && isFiniteBits(deviance));`}),b=[];if(c&&d){b.push(l(e,{id:`${n}-initialize-calibration`,operation:`GPUSpatialInteraction`,variant:`initialize-bounded-profile`,invocationCount:1,bindings:[m(`coefficients`,c,`read_write`),m(`bracket`,d,`read_write`)],body:`let lower = ${u(r.coefficients[0])}; let upper = ${u(r.coefficients[1])}; bracket[bracketOffset] = lower; bracket[bracketOffset + 1u] = upper; bracket[bracketOffset + 2u] = 0.0; bracket[bracketOffset + 3u] = 0.0; coefficients[coefficientsOffset] = lower + 0.3819660112501051 * (upper - lower); coefficients[coefficientsOffset + 1u] = lower + 0.6180339887498949 * (upper - lower);`}));for(let t=0;t<(r.maximumCalibrationIterations??32);t++)b.push(_(`${n}-profile-${t}`)),b.push(l(e,{id:`${n}-refine-${t}`,operation:`GPUSpatialInteraction`,variant:`golden-section-profile`,invocationCount:1,declarations:`fn sampleUnresolvedInterval(sample: u32) -> f32 {
  let lower = ${u(r.coefficients[0])}; let upper = ${u(r.coefficients[1])};
  if (sample == 0u) { return lower; } if (sample == 1u) { return upper; }
  let sampleOrdinal = sample - 2u;
  let level = firstLeadingBit(sampleOrdinal + 1u) + 1u;
  let denominator = 1u << level;
  let ordinal = sampleOrdinal - ((1u << (level - 1u)) - 1u);
  return lower + (upper - lower) * (f32(2u * ordinal + 1u) / f32(denominator));
}`,bindings:[m(`coefficients`,c,`read_write`),m(`bracket`,d,`read_write`),m(`candidates`,r.output.candidates),m(`fitPredictions`,p)],body:`var lower = bracket[bracketOffset]; var upper = bracket[bracketOffset + 1u];
let firstValid = candidates[candidatesOffset + 3u] == 0.0; let secondValid = candidates[candidatesOffset + 7u] == 0.0;
if ((firstValid || secondValid) && upper - lower <= ${u(r.coefficientTolerance??1e-5)}) { return; }
let first = coefficients[coefficientsOffset]; let second = coefficients[coefficientsOffset + 1u];
if (!firstValid && !secondValid) {
  let firstCode = candidates[candidatesOffset + 3u]; let secondCode = candidates[candidatesOffset + 7u];
  if ((firstCode != 1.0 && firstCode != 4.0) || (secondCode != 1.0 && secondCode != 4.0)) { return; }
  bracket[bracketOffset + 2u] = 1.0;
}
if (bracket[bracketOffset + 2u] != 0.0) {
  var chosen = 2u;
  if (firstValid && (!secondValid || candidates[candidatesOffset] <= candidates[candidatesOffset + 4u])) { chosen = 0u; }
  else if (secondValid) { chosen = 1u; }
  if (chosen < 2u) {
    if (fitPredictions[fitPredictionsOffset + ${i*a}u + chosen] != 0.0) {
      let coefficient = coefficients[coefficientsOffset + chosen];
      bracket[bracketOffset] = coefficient; bracket[bracketOffset + 1u] = coefficient;
      coefficients[coefficientsOffset] = coefficient; coefficients[coefficientsOffset + 1u] = coefficient;
      return;
    }
  }
  var sample = u32(bracket[bracketOffset + 3u]);
  var nextFirst = 0.0;
  if (chosen < 2u) { nextFirst = coefficients[coefficientsOffset + chosen]; }
  else { nextFirst = sampleUnresolvedInterval(sample); sample++; }
  coefficients[coefficientsOffset] = nextFirst;
  coefficients[coefficientsOffset + 1u] = sampleUnresolvedInterval(sample); sample++;
  bracket[bracketOffset + 3u] = f32(sample);
  return;
}
var nextFirst = first; var nextSecond = second;
if (firstValid && (!secondValid || candidates[candidatesOffset] <= candidates[candidatesOffset + 4u])) { upper = second; nextFirst = lower + 0.3819660112501051 * (upper - lower); nextSecond = first; }
else { lower = first; nextFirst = second; nextSecond = lower + 0.6180339887498949 * (upper - lower); }
bracket[bracketOffset] = lower; bracket[bracketOffset + 1u] = upper; coefficients[coefficientsOffset] = nextFirst; coefficients[coefficientsOffset + 1u] = nextSecond;`}))}b.push(_(`${n}-fit`)),b.push(l(e,{id:`${n}-select`,operation:`GPUSpatialInteraction`,variant:`select-grid-optimum`,invocationCount:1,bindings:[m(`predictions`,p),m(`diagnostics`,r.output.candidates),m(`output`,r.output.predictions,`read_write`),m(`summary`,r.output.summary,`read_write`),m(`status`,r.output.status,`read_write`,`u32`),...c?[m(`coefficientValues`,c)]:[]],declarations:g,body:`var chosen = 0xffffffffu; var best = 3.402823e38; var code = 3u;
for (var candidate = 0u; candidate < ${a}u; candidate++) { let candidateCode = diagnostics[diagnosticsOffset + candidate * 4u + 3u]; let deviance = diagnostics[diagnosticsOffset + candidate * 4u]; if (candidateCode == 3.0) { code = 2u; } else if (candidateCode == 2.0 && code != 2u) { code = 1u; }
if (candidateCode == 0.0 && deviance < best) { best = deviance; chosen = candidate; } }
for (var pair = 0u; pair < ${i}u; pair++) { var value = getNaN(); if (chosen != 0xffffffffu) { value = predictions[predictionsOffset + chosen * ${i}u + pair]; } output[outputOffset + pair] = value; }
for (var slot = 0u; slot < 4u; slot++) { summary[summaryOffset + slot] = getNaN(); }
if (chosen != 0xffffffffu) { code = 0u; summary[summaryOffset] = ${c?`coefficientValues[coefficientValuesOffset + chosen]`:`COEFFICIENTS[chosen]`}; summary[summaryOffset + 1u] = best; summary[summaryOffset + 2u] = diagnostics[diagnosticsOffset + chosen * 4u + 1u]; summary[summaryOffset + 3u] = diagnostics[diagnosticsOffset + chosen * 4u + 2u]; }
status[statusOffset] = code;`})),d&&b.push(l(e,{id:`${n}-calibration-status`,operation:`GPUSpatialInteraction`,variant:`bounded-profile-status`,invocationCount:1,bindings:[m(`bracket`,d),m(`candidates`,r.output.candidates),m(`fitPredictions`,p),m(`coefficientValues`,c),m(`status`,r.output.status,`read_write`,`u32`),...r.output.calibration?[m(`calibration`,r.output.calibration,`read_write`)]:[]],body:`var lower = bracket[bracketOffset]; var upper = bracket[bracketOffset + 1u];
if (bracket[bracketOffset + 2u] != 0.0 && status[statusOffset] == 0u) {
  let firstValid = candidates[candidatesOffset + 3u] == 0.0; let secondValid = candidates[candidatesOffset + 7u] == 0.0;
  var chosen = 2u;
  if (firstValid && (!secondValid || !(candidates[candidatesOffset + 4u] < candidates[candidatesOffset]))) { chosen = 0u; }
  else if (secondValid) { chosen = 1u; }
  if (chosen < 2u && fitPredictions[fitPredictionsOffset + ${i*a}u + chosen] != 0.0) {
    lower = coefficientValues[coefficientValuesOffset + chosen]; upper = lower;
  }
}
let converged = status[statusOffset] == 0u && upper - lower <= ${u(r.coefficientTolerance??1e-5)};
if (!converged && status[statusOffset] == 0u) { status[statusOffset] = 4u; }
${r.output.calibration?`calibration[calibrationOffset] = lower; calibration[calibrationOffset + 1u] = upper; calibration[calibrationOffset + 2u] = upper - lower; calibration[calibrationOffset + 3u] = select(0.0, 1.0, converged);`:``}`}));for(let[t,a,o,s]of[[`origin`,r.output.originResiduals,r.originCount,r.origins],[`destination`,r.output.destinationResiduals,r.destinationCount,r.destinations]])a&&b.push(l(e,{id:`${n}-${t}-residuals`,operation:`GPUSpatialInteraction`,variant:`${t}-residuals`,invocationCount:o,bindings:[m(`ids`,s,`read`,`u32`),m(`flows`,r.flows),m(`predictions`,r.output.predictions),...r.pairState?[m(`pairState`,r.pairState,`read`,`u32`)]:[],m(`residuals`,a,`read_write`),m(`status`,r.output.status,`read`,`u32`)],declarations:k,body:`var residual = 0.0; for (var pair = 0u; pair < ${i}u; pair++) { if (ids[idsOffset + pair] == index && ${r.pairState?`pairState[pairStateOffset + pair]`:`1u`} == 1u) { residual += flows[flowsOffset + pair] - predictions[predictionsOffset + pair]; } }
residuals[residualsOffset + index] = select(getNaN(), residual, status[statusOffset] == 0u);`}));return b.push(...te(e,n,r)),b}};function X(t,o){let s=t.id??`spatial-interaction`;e(s,[`unconstrained`,`origin`,`destination`,`doubly`].includes(t.constraint),`constraint must be unconstrained, origin, destination or doubly; received ${t.constraint}`),e(s,[`grid`,`bounded`].includes(t.calibration??`grid`),`calibration must be grid or bounded; received ${t.calibration}`);let c=t.method??`auto`;e(t.id??`spatial-interaction`,[`auto`,`dense`,`sparse`].includes(c),`method must be auto, dense or sparse; received ${c}`);let l=t.flows.length,u=l>4096||t.originCount>128||t.destinationCount>128,d=t.constraint===`doubly`&&t.calibration!==`bounded`,p=c===`sparse`||c===`auto`&&u&&d?`sparse`:`dense`,m=U[0],h=[a(m,l),...[`originCount`,`destinationCount`].map(e=>a({...m,name:`auto-${e}-crossover`,quantity:e,unit:`elements`,maximum:128},t[e])),a({...m,name:`sparse-eligibility`,kind:`hard-limit`,quantity:`unsupported sparse constraint/calibration request`,unit:`elements`,maximum:0,appliesWhen:`method sparse`},Number(p===`sparse`&&!d)),a({...m,name:`route-pair-maximum`,kind:`hard-limit`,minimum:1,maximum:p===`dense`?H:q,appliesWhen:`method ${p}`},l),...[`originCount`,`destinationCount`].map(e=>a({...m,name:`route-${e}-maximum`,kind:`hard-limit`,quantity:e,unit:`elements`,minimum:1,maximum:p===`dense`?128:J,appliesWhen:`method ${p}`},t[e])),a({...m,name:`candidate-count`,kind:`hard-limit`,quantity:`coefficients.length`,unit:`elements`,minimum:1,maximum:oe,appliesWhen:`all routes`},t.coefficients.length),a({...m,name:`balancing-budget`,kind:`hard-limit`,quantity:`maximumIterations`,unit:`elements`,minimum:1,maximum:se,appliesWhen:`all routes`},t.maximumIterations??256)];h.push(a({...m,name:`calibration-budget`,quantity:`maximumCalibrationIterations`,kind:`hard-limit`,unit:`elements`,minimum:1,maximum:ce,appliesWhen:`all routes`},t.maximumCalibrationIterations??32)),h.push(i(m,`bounded coefficients require two increasing float32 endpoints`,t.calibration!==`bounded`||t.coefficients.length===2&&Math.fround(t.coefficients[0])<Math.fround(t.coefficients[1])&&Number.isFinite(Math.fround(Math.fround(t.coefficients[1])-Math.fround(t.coefficients[0]))))),h.push(i(m,`coefficientTolerance must be positive finite float32`,Number.isFinite(Math.fround(t.coefficientTolerance??1e-5))&&Math.fround(t.coefficientTolerance??1e-5)>0));for(let[e,n,r]of[[`origins`,t.origins,l],[`destinations`,t.destinations,l],[`covariate`,t.covariate,l],[`pairState`,t.pairState,l],[`output.predictions`,t.output.predictions,l],[`output.summary`,t.output.summary,4],[`output.status`,t.output.status,1],[`output.candidates`,t.output.candidates,t.coefficients.length*4],[`output.calibration`,t.output.calibration,4],[`output.originResiduals`,t.output.originResiduals,t.originCount],[`output.destinationResiduals`,t.output.destinationResiduals,t.destinationCount],[`output.coefficientStatus`,t.output.coefficientStatus,1]])n&&h.push(a({...m,name:`${e}.length`,quantity:`${e}.length`,kind:`hard-limit`,unit:`elements`,scope:`output`,minimum:r,maximum:r,appliesWhen:`view supplied`},n.length));h.push(i(m,`output.calibration requires bounded calibration`,!t.output.calibration||t.calibration===`bounded`));let g={"pair scratch":l*4};t.output.coefficientStatus&&t.constraint===`doubly`&&(g[`exact coefficient potentials: (origins + destinations) * 11 * 4`]=(t.originCount+t.destinationCount)*44),p===`dense`?g[`candidate predictions`]=(l+Number(t.calibration===`bounded`))*t.coefficients.length*4:(g[`balancing dispatch`]=Y,g[`origin offsets`]=(t.originCount+1)*4,g[`destination offsets`]=(t.destinationCount+1)*4,g[`sort histogram: ceil(pairs/256) * buckets * 4`]=Math.ceil(l/fe)*Math.min(pe,2**f(Math.max(t.originCount,t.destinationCount)))*4);for(let[e,r]of Object.entries({origins:t.origins,destinations:t.destinations,flows:t.flows,covariate:t.covariate,pairState:t.pairState,...t.output}))r&&(g[e]=n(r));let _=ee(t)+(p===`sparse`?le+t.coefficients.length*(de+ue*(t.maximumIterations??256)):8+(t.calibration===`bounded`?2*(t.maximumCalibrationIterations??32):0));return r(p,h,_,g,o,m)}var he=[`unconstrained`,`origin`,`destination`,`doubly`],ge=[-3,-2.5,-2,-1.5,-1,-.5,0],Z=24,_e=.4,Q=[.5,.1,.94,.92],$=[{upTo:.45,radius:.8,alpha:.35},{upTo:.7,radius:1.8,alpha:.5},{upTo:1.01,radius:3.4,alpha:.7}],ve=j({parameters:V,caption:`Chicago workplace commutes across selected tract pairs, observed against fitted flows on log(1 + jobs) axes.`,createInputs:({world:e})=>{let t=N.filter(([e,t])=>e<Z&&t<Z),n=Uint32Array.from(t,e=>e[0]),r=Uint32Array.from(t,e=>e[1]),i=M({width:e.width*_e,height:e.height}),a=Float32Array.from(t,([e,t])=>Math.log(Math.max(.1,Math.hypot(i[e*2]-i[t*2],i[e*2+1]-i[t*2+1])*10))),o=Float32Array.from(t,e=>e[2]),s=i.slice(0,48),c=o.map(e=>Math.log1p(e)),l=Math.min(...c)*.8,u=Math.max(...c)*1.08;return{origin:n,destination:r,logDistances:a,flows:o,tractPositions:s,index:F(s),focus:{row:-1},axis:[l,u],diagonal:Float32Array.of(Q[0]*e.width,Q[1]*e.height,Q[2]*e.width,Q[3]*e.height)}},build(e,t,n){let r=e.upload(`flows`,`float32`,t.flows),i=e.allocate(`predictions`,`float32`,r.length),a=e.allocate(`summary`,`float32`,4),o=e.allocate(`status`,`uint32`,1),s=e.allocate(`candidates`,`float32`,ge.length*4);return e.graph.add(new me({origins:e.upload(`origins`,`uint32`,t.origin).view,destinations:e.upload(`destinations`,`uint32`,t.destination).view,originCount:Z,destinationCount:Z,flows:r.view,covariate:e.upload(`covariate`,`float32`,t.logDistances).view,constraint:he[n.constraint],coefficients:ge.map(e=>e*n.decayScale),output:{predictions:i.view,summary:a.view,status:o.view,candidates:s.view}})),{outputs:{flows:I(e,`observed-flows`,r),predictions:I(e,`fitted-flows`,i),rawPredictions:i,pairs:e.allocate(`pairs`,`float32x2`,r.length),classes:$.map((t,n)=>e.allocate(`fitted-lines-${n}`,`float32x4`,r.length)),tracts:e.upload(`tracts`,`float32x2`,t.tractPositions),diagonal:e.upload(`diagonal`,`float32x4`,t.diagonal)}}},interaction:{kind:`probe`,hint:`hover a tract`,rest:[.2,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=P(t.index,e.x,e.y,t.focus.row);t.focus.row=a;let o=i(n.rawPredictions);if(!o)return{focus:[0,0,0,0]};let[s,c]=t.axis,l=e=>Math.min(1,Math.max(0,(Math.log1p(e)-s)/(c-s))),u=$.map(()=>new Float32Array(t.flows.length*4)),d=$.map(()=>0);for(let e=0;e<t.flows.length;e++){let n=t.origin[e],r=t.destination[e];if(n===r)continue;let i=l(o[e]),a=$.findIndex(e=>i<e.upTo);u[a].set([t.tractPositions[n*2],t.tractPositions[n*2+1],t.tractPositions[r*2],t.tractPositions[r*2+1]],d[a]++*4)}if($.forEach((e,t)=>n.classes[t].write(u[t])),a<0)return{focus:[0,...d]};let f=[],p=new Float32Array(t.flows.length*2),m=0,h=0,g=0,_=[t.tractPositions[a*2],t.tractPositions[a*2+1]];for(let e=0;e<t.flows.length;e++){if(t.origin[e]!==a)continue;let n=t.destination[e];f.push({shape:`line`,from:_,to:[t.tractPositions[n*2],t.tractPositions[n*2+1]]}),p[m*2]=(Q[0]+l(t.flows[e])*(Q[2]-Q[0]))*r.width,p[m*2+1]=(Q[1]+l(o[e])*(Q[3]-Q[1]))*r.height,m++,h+=t.flows[e],g+=o[e]}return n.pairs.write(p),f.push({shape:`crosshair`,at:_,size:12}),{focus:[m,...d],glyphs:f,readout:`tract ${a} · ${m} flows · observed ${Math.round(h)} · fitted ${Math.round(g)} jobs`}}},draw:({inputs:e,outputs:t,interaction:n,theme:r,world:i})=>{let[a,...o]=Array.isArray(n.focus)?n.focus:[0,0,0,0],s=z(i,Q),c=R({rectangle:s,x:{range:e.axis,ticks:[],title:`observed flow (log jobs)`},y:{range:e.axis,ticks:[],title:`fitted flow`}});return[...$.flatMap((e,n)=>o[n]>0?[{layer:`lines`,segments:t.classes[n],count:o[n],radius:e.radius,color:[...r.categories[0],e.alpha]}]:[]),{layer:`dots`,positions:t.tracts,color:[...r.ink,.8],radius:4},{layer:`lines`,context:!0,segments:t.diagonal,radius:1},{layer:`chart`,kind:`scatter`,values:t.predictions,xValues:t.flows,xRange:e.axis,range:e.axis,color:[.4,.68,1,.85],radius:5.5,rectangle:Q},...B(a,{layer:`dots`,positions:t.pairs,count:a,color:[...r.categories[1],1],radius:8}),{layer:`text`,...L(c,{labels:[{text:`fitted flows: wider line, larger flow`,at:[.02*i.width,.96*i.height],anchor:`top-left`,role:`label`}]})}]}});export{ve as default};