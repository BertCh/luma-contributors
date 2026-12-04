import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,v as n,x as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as i,n as a,o,s}from"./fitting-utils-gmvZEPcI.js";import{o as c,s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as u}from"./wgsl-common-BKrfDSni.js";import{i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as f}from"./construction-snapshot-DoJVhTks.js";function p(t={}){let n=new Float32Array([t.learningRate??.001,t.beta1??.9,t.beta2??.999,t.epsilon??1e-8,t.tolerance??0,+!!t.skipZeroGradient]);for(let[e,t]of[`learningRate`,`beta1`,`beta2`,`epsilon`,`tolerance`].entries())r(`adam-step`,t,n[e]);return e(`adam-step`,n[0]>0,`learningRate must be positive in float32`),e(`adam-step`,n[1]>=0&&n[1]<1,`beta1 must be in [0, 1) in float32`),e(`adam-step`,n[2]>=0&&n[2]<1,`beta2 must be in [0, 1) in float32`),e(`adam-step`,n[3]>=1e-30,`epsilon must be at least 1e-30 in float32`),e(`adam-step`,n[4]>=0,`tolerance must be nonnegative`),n}function m(e){return`
fn getAdamBiasCorrection(beta: f32, iteration: u32) -> f32 {
  var remaining = iteration;
  var correction = 0.0;
  var blockCorrection = 1.0 - beta;
  for (var bit = 0u; bit < ${Math.ceil(Math.log2(e+1))}u; bit++) {
    if (remaining == 0u) { break; }
    if ((remaining & 1u) != 0u) {
      correction += (1.0 - correction) * blockCorrection;
    }
    remaining >>= 1u;
    blockCorrection *= 2.0 - blockCorrection;
  }
  return correction;
}
`}var h=`
${u}
// Squaring at most 2^63 stays below 2^126, with headroom for finite float32 products.
const ADAM_MAXIMUM_DIRECT_GRADIENT: f32 = 9223372036854775808.0;

struct AdamMagnitudeParts {
  significand: f32,
  exponent: i32
}

fn getAdamMagnitudeParts(value: f32) -> AdamMagnitudeParts {
  let magnitudeBits = bitcast<u32>(value) & 0x7fffffffu;
  let exponentBits = magnitudeBits >> 23u;
  let fractionBits = magnitudeBits & 0x7fffffu;
  if (exponentBits != 0u) {
    return AdamMagnitudeParts(bitcast<f32>(fractionBits | 0x3f800000u), i32(exponentBits) - 127);
  }
  if (fractionBits == 0u) { return AdamMagnitudeParts(0.0, 0); }
  let shift = countLeadingZeros(fractionBits) - 8u;
  let significandBits = ((fractionBits << shift) & 0x7fffffu) | 0x3f800000u;
  return AdamMagnitudeParts(bitcast<f32>(significandBits), -126 - i32(shift));
}

// Restore only the final scale, with one float32 rounding even at subnormal boundaries.
// Integer encoding keeps a normal result from depending on an underflowing intermediate.
fn getAdamScaledMagnitude(significand: f32, exponent: i32) -> f32 {
  let parts = getAdamMagnitudeParts(significand);
  if (parts.significand == 0.0) { return 0.0; }
  let combinedExponent = exponent + parts.exponent;
  let fractionBits = bitcast<u32>(parts.significand) & 0x7fffffu;
  if (combinedExponent > 127) {
    var infinityBits = 0x7f800000u;
    return bitcast<f32>(infinityBits);
  }
  if (combinedExponent >= -126) {
    return bitcast<f32>((u32(combinedExponent + 127) << 23u) | fractionBits);
  }
  if (combinedExponent < -150) { return 0.0; }
  let shift = u32(-126 - combinedExponent);
  let fullSignificand = fractionBits | 0x800000u;
  let retained = fullSignificand >> shift;
  let remainder = fullSignificand & ((1u << shift) - 1u);
  let halfway = 1u << (shift - 1u);
  let roundUp = remainder > halfway || (remainder == halfway && (retained & 1u) != 0u);
  return bitcast<f32>(retained + select(0u, 1u, roundUp));
}

fn getAdamSecondMomentContribution(gradient: f32, beta: f32) -> f32 {
  if (abs(gradient) <= ADAM_MAXIMUM_DIRECT_GRADIENT) {
    return (1.0 - beta) * gradient * gradient;
  }
  let gradientParts = getAdamMagnitudeParts(gradient);
  let scaledSquare = (1.0 - beta) * gradientParts.significand * gradientParts.significand;
  return getAdamScaledMagnitude(scaledSquare, 2 * gradientParts.exponent);
}

fn getAdamCorrectedSecondMomentRoot(second: f32, correction: f32) -> f32 {
  if (!isFiniteValue(second)) { return second; }
  let secondParts = getAdamMagnitudeParts(second);
  let correctionParts = getAdamMagnitudeParts(correction);
  let exponentDifference = secondParts.exponent - correctionParts.exponent;
  let halfExponent = exponentDifference >> 1;
  let oddExponent = exponentDifference - 2 * halfExponent;
  let normalizedRatio = (secondParts.significand / correctionParts.significand)
    * select(1.0, 2.0, oddExponent != 0);
  return getAdamScaledMagnitude(sqrt(normalizedRatio), halfExponent);
}

// Multiply/divide bounded significands before restoring the final update's exponent. This
// includes firstCorrection in the scale so no corrected first moment or rate*first is formed.
fn getAdamWeightDelta(learningRate: f32, first: f32, firstCorrection: f32, denominator: f32) -> f32 {
  if (first == 0.0) { return 0.0; }
  if (!isFiniteValue(first) || !isFiniteValue(denominator)) {
    return learningRate * (first / firstCorrection) / denominator;
  }
  let rateParts = getAdamMagnitudeParts(learningRate);
  let firstParts = getAdamMagnitudeParts(first);
  let correctionParts = getAdamMagnitudeParts(firstCorrection);
  let denominatorParts = getAdamMagnitudeParts(denominator);
  let significand = (rateParts.significand * firstParts.significand)
    / (correctionParts.significand * denominatorParts.significand);
  let exponent = rateParts.exponent + firstParts.exponent
    - correctionParts.exponent - denominatorParts.exponent;
  let magnitude = getAdamScaledMagnitude(significand, exponent);
  return bitcast<f32>(bitcast<u32>(magnitude) | (bitcast<u32>(first) & 0x80000000u));
}

fn isAdamLossPlateau(current: f32, previous: f32, tolerance: f32) -> bool {
  let previousMagnitude = abs(previous);
  // Subtracting a value smaller than one cannot overflow a finite current loss.
  if (previousMagnitude < 1.0) { return abs(current - previous) <= tolerance; }
  let previousParts = getAdamMagnitudeParts(previous);
  let oppositeSigns = ((bitcast<u32>(current) ^ bitcast<u32>(previous)) & 0x80000000u) != 0u;
  if (!oppositeSigns) {
    // Same-sign subtraction stays finite and preserves small changes between adjacent losses.
    let differenceParts = getAdamMagnitudeParts(current - previous);
    let relativeChange = getAdamScaledMagnitude(differenceParts.significand / previousParts.significand,
      differenceParts.exponent - previousParts.exponent);
    return relativeChange <= tolerance;
  }
  let currentParts = getAdamMagnitudeParts(current);
  let ratio = getAdamScaledMagnitude(currentParts.significand / previousParts.significand,
    currentParts.exponent - previousParts.exponent);
  // ratio <= abs(current), since abs(previous) >= 1. Adding one cannot overflow float32 here.
  // Integer normalization prevents a compiler from reassociating this into (current-previous).
  return ratio + 1.0 <= tolerance;
}
`,g=1e4,_=[`id`,`gradients`,`loss`,`parameters`,`maximumIterations`,`output`],v=[`weights`,`firstMoment`,`secondMoment`,`lossHistory`,`status`],y=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`],b=class{id;props;estimatedCommandNodeCount=2;constructor(e){let r=Object.freeze({...f(e,_),output:Object.freeze({...f(e.output,v),status:f(e.output.status,y)})});this.id=r.id??`adam-step`,this.props=r;let{id:i}=this,{output:c}=r,l=r.gradients.length;t(i,`parameterCount`,l,1,a),t(i,`maximumIterations`,r.maximumIterations,1,g),o(i,`gradients`,r.gradients,`float32`,l),o(i,`loss`,r.loss,`float32`,1),o(i,`parameters`,r.parameters,`float32`,6);for(let e of[`weights`,`firstMoment`,`secondMoment`])o(i,`output.${e}`,c[e],`float32`,l);o(i,`output.lossHistory`,c.lossHistory,`float32`,r.maximumIterations+1);for(let[e,t]of Object.entries(c.status))o(i,`output.status.${e}`,t,`uint32`,1);let u={weights:c.weights,firstMoment:c.firstMoment,secondMoment:c.secondMoment,lossHistory:c.lossHistory,...Object.fromEntries(Object.entries(c.status).map(([e,t])=>[`status.${e}`,t]))};d(i,u,{separateDispatches:!0});for(let[e,t]of[r.gradients,r.loss,r.parameters].entries())d(i,{...u,[`input ${e}`]:t},{separateDispatches:!0});s(i,[c.lossHistory,...Object.values(c.status)],[r.loss,r.parameters]),s(i,[c.weights,c.firstMoment,c.secondMoment],[r.gradients,r.parameters,c.status.iterationCount]),n(i,this.estimatedCommandNodeCount)}getWritableViews(){let{output:e}=this.props;return[e.weights,e.firstMoment,e.secondMoment,e.lossHistory,...Object.values(e.status)]}getCommandNodes(e){let{id:t,props:n}=this,{output:r,maximumIterations:a}=n,{status:o}=r;i(t,e,[n.gradients,n.loss,n.parameters,...this.getWritableViews()]);let s=c(e,{id:`${t}-gate`,operation:`GPUAdamStep`,shapes:[[n.gradients.length]]});return[l(e,{id:`${t}-control`,operation:`GPUAdamStep`,variant:`loss-budget-status`,invocationCount:1,bindings:[{name:`loss`,view:n.loss,type:`f32`,access:`read`},{name:`history`,view:r.lossHistory,type:`f32`,access:`read_write`},{name:`iterations`,view:o.iterationCount,type:`u32`,access:`read_write`},{name:`converged`,view:o.converged,type:`u32`,access:`read_write`},{name:`limited`,view:o.iterationLimitReached,type:`u32`,access:`read_write`},{name:`invalid`,view:o.invalidCount,type:`u32`,access:`read_write`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},s.binding],declarations:h,body:`${s.disarmWGSL}
  if (converged[convergedOffset] != 0u || invalid[invalidOffset] != 0u) { return; }
  let completed = iterations[iterationsOffset];
  let currentLoss = loss[lossOffset];
  var validParameters = isFiniteValue(currentLoss);
  ${Array.from({length:6},(e,t)=>`validParameters = validParameters && isFiniteValue(parameters[parametersOffset + ${t}u]);`).join(`
  `)}
  validParameters = validParameters && parameters[parametersOffset] > 0.0
    && parameters[parametersOffset + 1u] >= 0.0 && parameters[parametersOffset + 1u] < 1.0
    && parameters[parametersOffset + 2u] >= 0.0 && parameters[parametersOffset + 2u] < 1.0
    && parameters[parametersOffset + 3u] >= 1e-30 && parameters[parametersOffset + 4u] >= 0.0;
  let skipZeroGradientBits = bitcast<u32>(parameters[parametersOffset + 5u]);
  validParameters = validParameters && ((skipZeroGradientBits & 0x7fffffffu) == 0u
    || skipZeroGradientBits == 0x3f800000u);
  if (!validParameters || completed > ${a}u) {
    invalid[invalidOffset] = 1u;
    return;
  }
  history[historyOffset + completed] = currentLoss;
  if (completed > 0u && parameters[parametersOffset + 4u] > 0.0) {
    let previous = history[historyOffset + completed - 1u];
    if (isAdamLossPlateau(currentLoss, previous, parameters[parametersOffset + 4u])) {
      converged[convergedOffset] = 1u;
      limited[limitedOffset] = 0u;
      return;
    }
  }
  if (completed >= ${a}u) {
    limited[limitedOffset] = 1u;
    return;
  }
  iterations[iterationsOffset] = completed + 1u;
  limited[limitedOffset] = select(0u, 1u, completed + 1u == ${a}u);
  ${s.armWGSL}`}),l(e,{id:`${t}-update`,operation:`GPUAdamStep`,variant:`bias-corrected-adam`,invocationCount:n.gradients.length,...s.getGate(0),bindings:[{name:`gradients`,view:n.gradients,type:`f32`,access:`read`},{name:`weights`,view:r.weights,type:`f32`,access:`read_write`},{name:`firstMoment`,view:r.firstMoment,type:`f32`,access:`read_write`},{name:`secondMoment`,view:r.secondMoment,type:`f32`,access:`read_write`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},{name:`iterations`,view:o.iterationCount,type:`u32`,access:`read`}],declarations:m(g)+h,body:`let gradient = gradients[gradientsOffset + index];
  if (parameters[parametersOffset + 5u] != 0.0 && gradient == 0.0) { return; }
  let beta1 = parameters[parametersOffset + 1u];
  let beta2 = parameters[parametersOffset + 2u];
  let first = beta1 * firstMoment[firstMomentOffset + index] + (1.0 - beta1) * gradient;
  let second = beta2 * secondMoment[secondMomentOffset + index] + getAdamSecondMomentContribution(gradient, beta2);
  let iteration = iterations[iterationsOffset];
  let firstCorrection = getAdamBiasCorrection(beta1, iteration);
  let secondCorrection = getAdamBiasCorrection(beta2, iteration);
  // Normalize before the square root so reassociation cannot form an overflowing quotient.
  let denominator = getAdamCorrectedSecondMomentRoot(second, secondCorrection) + parameters[parametersOffset + 3u];
  firstMoment[firstMomentOffset + index] = first;
  secondMoment[secondMomentOffset + index] = second;
  weights[weightsOffset + index] -= getAdamWeightDelta(
    parameters[parametersOffset], first, firstCorrection, denominator);`})]}};export{p as i,g as n,h as r,b as t};