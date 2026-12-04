import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./spatial-analysis-packed-kernel-DJjak8tZ.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{i as a,t as o}from"./weights-construction-snapshot-BSTQgOz3.js";import{a as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as c,r as l,t as u}from"./catchment-accessibility-validation-FD69kLlW.js";import{p as d,r as f,u as p}from"./wgsl-common-BKrfDSni.js";import{t as m}from"./spatial-analysis-quotient-CbSG4rNM.js";import{D as h,j as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as _}from"./spatial-weights-PUAK1p6Y.js";import{l as v}from"./spatial-context-DmS4L1rK.js";var y=`
struct CatchmentValue {
  mantissa: f32,
  exponent: i32,
}

fn getCatchmentExponent(value: f32) -> i32 {
  return i32((bitcast<u32>(value) >> 23u) & 0xffu) - 127;
}

fn isNormalCatchmentFactor(exponent: i32) -> bool {
  return exponent >= -126 && exponent <= 127;
}

fn canFormCatchmentTerm(value: f32, weight: f32, squared: bool, divisor: f32) -> bool {
  let valueExponent = getCatchmentExponent(value);
  let weightExponent = getCatchmentExponent(weight);
  let divisorExponent = getCatchmentExponent(divisor);
  if (value == 0.0 || weight == 0.0) {
    return isFiniteBits(weight) && isNormalCatchmentFactor(divisorExponent);
  }
  if (!isNormalCatchmentFactor(valueExponent) || !isNormalCatchmentFactor(weightExponent) ||
      !isNormalCatchmentFactor(divisorExponent)) {
    return false;
  }
  let firstProductExponent = valueExponent + weightExponent;
  let squareExponent = 2 * weightExponent;
  let productExponent = firstProductExponent + select(0, weightExponent, squared);
  let quotientExponent = productExponent - divisorExponent;
  // Each factor's significand is in [1, 2). Leave headroom for multiplying them, for
  // either grouping of the three factors, and for dividing by the divisor's significand.
  return firstProductExponent >= -126 && firstProductExponent <= 125 &&
    (!squared || (squareExponent >= -126 && squareExponent <= 125)) &&
    productExponent >= -126 && productExponent <= 124 &&
    quotientExponent >= -125 && quotientExponent <= 124;
}

fn canAddCatchmentTerm(sum: f32, contribution: f32) -> bool {
  let exponent = getCatchmentExponent(contribution);
  // Two magnitudes strictly below 2^127 cannot overflow when added.
  return getCatchmentExponent(sum) < 127 &&
    (contribution == 0.0 || (exponent >= -126 && exponent < 127));
}

fn getCatchmentValue(value: f32, exponent: i32) -> CatchmentValue {
  if (value == 0.0 || !isFiniteBits(value)) { return CatchmentValue(value, 0); }
  let parts = frexp(value);
  return CatchmentValue(parts.fract, exponent + parts.exp);
}

fn addCatchmentValues(left: CatchmentValue, right: CatchmentValue) -> CatchmentValue {
  if (left.mantissa == 0.0) { return right; }
  if (right.mantissa == 0.0) { return left; }
  if (!isFiniteBits(left.mantissa) || !isFiniteBits(right.mantissa)) {
    return CatchmentValue(left.mantissa + right.mantissa, 0);
  }
  let exponent = max(left.exponent, right.exponent);
  let leftShift = left.exponent - exponent;
  let rightShift = right.exponent - exponent;
  // Beyond this gap the smaller term cannot affect the rounded mantissa.
  if (leftShift < -25) { return right; }
  if (rightShift < -25) { return left; }
  return getCatchmentValue(ldexp(left.mantissa, leftShift) + ldexp(right.mantissa, rightShift), exponent);
}

fn getCatchmentQuotient(numerator: CatchmentValue, denominator: CatchmentValue) -> f32 {
  if (!isFiniteBits(numerator.mantissa) || !isFiniteBits(denominator.mantissa)) {
    return numerator.mantissa / denominator.mantissa;
  }
  return getScaledQuotient(numerator.mantissa, denominator.mantissa, 1.0,
    numerator.exponent - denominator.exponent);
}
`,b=`
fn readCatchmentSelection(row: u32) -> CatchmentValue {
  return CatchmentValue(selection[selectionOffset + row],
    selectionExponents[selectionExponentsOffset + row]);
}
`,x=`
fn getCatchmentRatio(available: f32, captured: CatchmentValue) -> CatchmentValue {
  if (!(captured.mantissa > 0.0)) { return CatchmentValue(0.0, 0); }
  if (!isFiniteBits(available) || !isFiniteBits(captured.mantissa) || available == 0.0) {
    return CatchmentValue(available / captured.mantissa, 0);
  }
  let supplyParts = getCatchmentValue(available, 0);
  let demandParts = getCatchmentValue(captured.mantissa, captured.exponent);
  let ratio = getCatchmentValue(supplyParts.mantissa / demandParts.mantissa,
    supplyParts.exponent - demandParts.exponent);
  if (isNormalCatchmentFactor(ratio.exponent - 1)) {
    // Keep the legacy f32 score path for ratios that can be represented as normal values.
    return CatchmentValue(ldexp(ratio.mantissa, ratio.exponent), 0);
  }
  return ratio;
}

fn publishCatchmentRatio(ratio: CatchmentValue) -> f32 {
  if (ratio.exponent == 0) { return ratio.mantissa; }
  let sign = bitcast<u32>(ratio.mantissa) & 0x80000000u;
  if (ratio.exponent > 128) { return bitcast<f32>(sign | 0x7f800000u); }
  if (ratio.exponent < -149) { return bitcast<f32>(sign); }
  return ldexp(ratio.mantissa, ratio.exponent);
}
`,S=`GPUCatchmentAccessibility`,C=class{id;props;facilityCount;demandCount;constructor(t){let n=i(t,[`id`,`method`,`supply`,`demand`,`facilityWeights`,`demandWeights`,`costsComplete`,`output`]),r=o(),s=n.id??`catchment-accessibility`;if(t={...n,facilityWeights:a(n.facilityWeights,r),demandWeights:n.demandWeights?a(n.demandWeights,r):void 0,output:i(n.output,[`accessibility`,`ratios`,`reachableFacilities`,`demandValidity`])},this.id=s,this.props=t,t.method!==`2sfca`&&t.method!==`3sfca`)throw Error(`${s} method must be '2sfca' or '3sfca'`);if(this.facilityCount=_(s,t.facilityWeights,`facilityWeights`),this.demandCount=t.demandWeights?_(s,t.demandWeights,`demandWeights`):this.facilityCount,!t.demandWeights&&t.supply.length!==t.demand.length)throw Error(`${s} needs demandWeights unless supply and demand have equal length`);t.demandWeights?.spatialContext&&t.facilityWeights?.spatialContext&&v(s,t.demandWeights.spatialContext,t.facilityWeights.spatialContext);let{output:c}=t;for(let[e,n]of[[`supply`,t.supply],[`demand`,t.demand],[`output.accessibility`,c.accessibility],[`output.ratios`,c.ratios]])n&&g(n,[`float32`],`${s} ${e}`);if(c.reachableFacilities&&g(c.reachableFacilities,[`uint32`],`${s} output.reachableFacilities`),t.supply.length!==this.facilityCount)throw Error(`${s} supply length must equal the facilityWeights row count`);if(t.demand.length!==this.demandCount)throw Error(`${s} demand length must equal the demandWeights row count`);if(c.accessibility.length!==this.demandCount)throw Error(`${s} output.accessibility length must equal the demand count`);if(c.ratios&&c.ratios.length!==this.facilityCount)throw Error(`${s} output.ratios length must equal the facility count`);if(c.reachableFacilities&&c.reachableFacilities.length!==this.demandCount)throw Error(`${s} output.reachableFacilities length must equal the demand count`);t.costsComplete&&(g(t.costsComplete,[`uint32`],`${s} costsComplete`),e(s,t.costsComplete.length===1,`costsComplete must contain exactly one row`)),c.demandValidity&&(g(c.demandValidity,[`uint32`],`${s} output.demandValidity`),e(s,c.demandValidity.length===this.demandCount,`output.demandValidity must have one row per demand location`));let u=w(t),d={supply:t.supply,demand:t.demand,...Object.fromEntries(u.map((e,t)=>[`weights.${t}`,e]))},f={...c},p=t.demandWeights??t.facilityWeights,m={offsets:p.offsets,neighbors:p.neighbors,weights:p.weights};l(s,d,f,[{reads:{supply:t.supply},writes:{ratios:c.ratios}},{reads:m,writes:{accessibility:c.accessibility}},{reads:{offsets:p.offsets,neighbors:p.neighbors},writes:{reachableFacilities:c.reachableFacilities}},{reads:{demand:t.demand},writes:{demandValidity:c.demandValidity}}])}getCommandNodes(e){let{id:i,props:a,facilityCount:o,demandCount:l}=this,{supply:g,demand:_,facilityWeights:v}=a,{output:C}=a,{accessibility:T}=C,E=a.demandWeights??v;t(e,i,C),h(i,e,[g,_,T,C.ratios,C.reachableFacilities,C.demandValidity,...w(a)]),s(e,i,{supply:g,demand:_,...C,...Object.fromEntries(w(a).map((e,t)=>[`weights.${t}`,e]))}),c(e.device,i,`ratio values and exponents scratch`,o*4);let D=a.method===`3sfca`;D&&c(e.device,i,`selection scratch`,l*4);let O=r(e,`${i}-scaled-ratio-mantissas`,`float32`,o),k=r(e,`${i}-scaled-ratio-exponents`,`sint32`,o),A=D?r(e,`${i}-selection`,`float32`,l):void 0,j=D?r(e,`${i}-selection-exponents`,`sint32`,l):void 0,M=[];A&&j&&M.push(n(e,{id:`${i}-selection`,operation:S,variant:`selection`,bindings:[{name:`offsets`,view:E.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:E.neighbors,type:`u32`,access:`read`},{name:`weights`,view:E.weights,type:`f32`,access:`read`},{name:`selection`,view:A,type:`f32`,access:`read_write`},{name:`selectionExponents`,view:j,type:`i32`,access:`read_write`}],invocationCount:l,declarations:`const PARTNERS: u32 = ${o}u;
${p}
${d}
${m}
${y}`,body:`var total = 0.0;
  var scaled = false;
  var scaledTotal = CatchmentValue(0.0, 0);
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    if (neighbors[neighborsOffset + slot] >= PARTNERS) { continue; }
    let weight = weights[weightsOffset + slot];
    if (!scaled) {
      if (canAddCatchmentTerm(total, weight)) {
        total += weight;
        continue;
      }
      scaledTotal = getCatchmentValue(total, 0);
      scaled = true;
    }
    scaledTotal = addCatchmentValues(scaledTotal, getCatchmentValue(weight, 0));
  }
  selection[selectionOffset + index] = select(total, scaledTotal.mantissa, scaled);
  selectionExponents[selectionExponentsOffset + index] = scaledTotal.exponent;`}));let N=A&&j?[{name:`selection`,view:A,type:`f32`,access:`read`},{name:`selectionExponents`,view:j,type:`i32`,access:`read`}]:[];M.push(n(e,{id:`${i}-captured-demand`,operation:S,variant:`captured-demand`,bindings:[{name:`offsets`,view:v.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:v.neighbors,type:`u32`,access:`read`},{name:`weights`,view:v.weights,type:`f32`,access:`read`},{name:`demand`,view:_,type:`f32`,access:`read`},...N,{name:`ratios`,view:O,type:`f32`,access:`read_write`},{name:`ratioExponents`,view:k,type:`i32`,access:`read_write`}],invocationCount:o,declarations:`const PARTNERS: u32 = ${l}u;
${p}
${d}
${m}
${y}
${D?b:``}`,body:`var captured = 0.0;
  var scaled = false;
  var scaledCaptured = CatchmentValue(0.0, 0);
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let partner = neighbors[neighborsOffset + slot];
    if (partner >= PARTNERS) { continue; }
    let partnerDemand = demand[demandOffset + partner];
    if (!isFiniteBits(partnerDemand)) { continue; }
    let weight = weights[weightsOffset + slot];
    ${D?`let total = readCatchmentSelection(partner);
    if (!(total.mantissa > 0.0)) { continue; }`:``}
    if (!scaled) {
      if (${D?`total.exponent == 0 && `:``}canFormCatchmentTerm(
          partnerDemand, weight, ${D}, ${D?`total.mantissa`:`1.0`})) {
        let contribution = ${D?`getSpatialAnalysisQuotient(partnerDemand * weight * weight,total.mantissa)`:`partnerDemand * weight`};
        if (canAddCatchmentTerm(captured, contribution)) {
          captured += contribution;
          continue;
        }
      }
      scaledCaptured = getCatchmentValue(captured, 0);
      scaled = true;
    }
    let demandParts = getCatchmentValue(partnerDemand, 0);
    let weightParts = getCatchmentValue(weight, 0);
    ${D?`let totalParts = getCatchmentValue(total.mantissa, total.exponent);
    let contribution = getCatchmentValue(
      demandParts.mantissa * weightParts.mantissa * weightParts.mantissa / totalParts.mantissa,
      demandParts.exponent + 2 * weightParts.exponent - totalParts.exponent
    );`:`let contribution = getCatchmentValue(demandParts.mantissa * weightParts.mantissa,
      demandParts.exponent + weightParts.exponent);`}
    scaledCaptured = addCatchmentValues(scaledCaptured, contribution);
  }
  ratios[ratiosOffset + index] = select(captured, scaledCaptured.mantissa, scaled);
  ratioExponents[ratioExponentsOffset + index] = scaledCaptured.exponent;`}),n(e,{id:`${i}-ratios`,operation:S,variant:`ratios`,bindings:[{name:`supply`,view:g,type:`f32`,access:`read`},{name:`ratios`,view:O,type:`f32`,access:`read_write`},{name:`ratioExponents`,view:k,type:`i32`,access:`read_write`},...C.ratios?[{name:`ratiosOut`,view:C.ratios,type:`f32`,access:`read_write`}]:[]],invocationCount:o,declarations:`${p}
${d}
${m}
${y}
${x}`,body:`let denominator = CatchmentValue(ratios[ratiosOffset + index],
    ratioExponents[ratioExponentsOffset + index]);
  let ratio = getCatchmentRatio(supply[supplyOffset + index], denominator);
  ratios[ratiosOffset + index] = ratio.mantissa;
  ratioExponents[ratioExponentsOffset + index] = ratio.exponent;
  ${C.ratios?`ratiosOut[ratiosOutOffset + index] = publishCatchmentRatio(ratio);`:``}`}),n(e,{id:`${i}-scores`,operation:S,variant:`scores`,bindings:[{name:`offsets`,view:E.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:E.neighbors,type:`u32`,access:`read`},{name:`weights`,view:E.weights,type:`f32`,access:`read`},{name:`ratios`,view:O,type:`f32`,access:`read`},{name:`ratioExponents`,view:k,type:`i32`,access:`read`},...N,{name:`accessibility`,view:T,type:`f32`,access:`read_write`}],invocationCount:l,declarations:`const PARTNERS: u32 = ${o}u;
${p}
${d}
${m}
${y}
${D?b:``}`,body:`var score = 0.0;
  var scaledScore = CatchmentValue(0.0, 0);
  ${D?`let total = readCatchmentSelection(index);
  if (!(total.mantissa > 0.0)) {
    accessibility[accessibilityOffset + index] = 0.0;
    return;
  }
  var scaled = total.exponent != 0;`:`var scaled = false;`}
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let partner = neighbors[neighborsOffset + slot];
    if (partner >= PARTNERS) { continue; }
    let ratio = CatchmentValue(ratios[ratiosOffset + partner],
      ratioExponents[ratioExponentsOffset + partner]);
    // Non-finite supply is missing. A finite supply can have a ratio outside float32 range.
    if (!isFiniteBits(ratio.mantissa)) { continue; }
    let weight = weights[weightsOffset + slot];
    if (!scaled) {
      if (ratio.exponent == 0 && canFormCatchmentTerm(ratio.mantissa, weight, ${D}, 1.0)) {
        let contribution = ${D?`weight * weight`:`weight`} * ratio.mantissa;
        if (canAddCatchmentTerm(score, contribution)) {
          score += contribution;
          continue;
        }
      }
      scaledScore = getCatchmentValue(score, 0);
      scaled = true;
    }
    let ratioParts = getCatchmentValue(ratio.mantissa, ratio.exponent);
    let weightParts = getCatchmentValue(weight, 0);
    let contribution = getCatchmentValue(
      ${D?`weightParts.mantissa * weightParts.mantissa`:`weightParts.mantissa`} * ratioParts.mantissa,
      ${D?`2 * weightParts.exponent`:`weightParts.exponent`} + ratioParts.exponent
    );
    scaledScore = addCatchmentValues(scaledScore, contribution);
  }
  ${D?`if (scaled) {
    score = getCatchmentQuotient(scaledScore, total);
  } else {
    score = getSpatialAnalysisQuotient(score, total.mantissa);
  }`:`if (scaled) {
    score = getCatchmentQuotient(scaledScore, CatchmentValue(1.0, 0));
  }`}
  accessibility[accessibilityOffset + index] = score;`})),C.reachableFacilities&&M.push(n(e,{id:`${i}-reachable`,operation:S,variant:`reachable`,bindings:[{name:`offsets`,view:E.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:E.neighbors,type:`u32`,access:`read`},{name:`reachable`,view:C.reachableFacilities,type:`u32`,access:`read_write`}],invocationCount:l,declarations:`const PARTNERS: u32 = ${o}u;`,body:`var count = 0u;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    if (neighbors[neighborsOffset + slot] < PARTNERS) {
      count++;
    }
  }
  reachable[reachableOffset + index] = count;`})),C.demandValidity&&M.push(n(e,{id:`${i}-validity`,operation:S,variant:`validity`,bindings:[{name:`demand`,view:_,type:`f32`,access:`read`},{name:`validity`,view:C.demandValidity,type:`u32`,access:`read_write`}],invocationCount:l,declarations:p,body:`validity[validityOffset + index] = u32(isFiniteBits(demand[demandOffset + index]));`}));let P=u(i,E),F=u(i,v),I=a.costsComplete?[{flag:a.costsComplete,test:`== 0u`}]:[];for(let[t,r,a,o,s]of[[`accessibility`,C.accessibility,[...P,...F,...I],`f32`,`getNaN()`],[`ratios`,C.ratios,[...F,...D?P:[],...I],`f32`,`getNaN()`],[`reachableFacilities`,C.reachableFacilities,[...P,...I],`u32`,`0xffffffffu`]])r&&a.length!==0&&M.push(n(e,{id:`${i}-suppress-${t}`,operation:S,variant:`incomplete-input`,bindings:[...a.map(({flag:e},t)=>({name:`loss${t}`,view:e,type:`u32`,access:`read`})),{name:`result`,view:r,type:o,access:`read_write`}],invocationCount:r.length,declarations:o===`f32`?f:void 0,body:`if (${a.map(({test:e},t)=>`loss${t}[loss${t}Offset] ${e}`).join(` || `)}) {
  result[resultOffset + index] = ${s};
}`}));return M.flat()}};function w(e){let t=[];for(let n of[e.facilityWeights,e.demandWeights])n&&t.push(n.offsets,n.neighbors,n.weights,...u(e.id??`catchment-accessibility`,n).map(e=>e.flag));return e.costsComplete&&t.push(e.costsComplete),t}export{C as t};