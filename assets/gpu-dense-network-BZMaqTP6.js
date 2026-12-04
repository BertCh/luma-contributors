import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{i as r,n as i,o as a,r as o,t as s}from"./fitting-utils-gmvZEPcI.js";import{t as c}from"./gpu-fitting-gradient-sums-oUjbBfEA.js";import{C as l,M as u,O as d,_ as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g,i as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as v,r as y,t as b}from"./philox-random-CF1QEW4n.js";import{t as x}from"./gpu-matmul-BAxBjl_e.js";import{t as S}from"./gpu-transpose-dANiRTAd.js";import{t as C}from"./compensated-sum-wgsl-BN0GHFR_.js";import{s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as T,r as E}from"./wgsl-common-BKrfDSni.js";var D=`dense-network`,O=1024,k={identity:0,relu:1,gelu:2,sine:3,tanh:4,sigmoid:5};function A(e,t){return j(D,e,t)}function j(t,n,r){f(t,`inputWidth`,n,1,O),e(t,Array.isArray(r),`layers must be an array with 1 to 32 layers`),f(t,`layers.length`,r.length,1,32);let a=0,o=n,s=Array.from(r,(n,r)=>{let i=n?.width,s=n?.activation??`identity`,c=n?.layerNorm;f(t,`layers[${r}].width`,i,1,O),e(t,Object.hasOwn(k,s),`layers[${r}].activation must be identity, relu, gelu, sine, tanh or sigmoid`),e(t,c===void 0||typeof c==`boolean`,`layers[${r}].layerNorm must be boolean when supplied`);let l=a,u=l+o*i,d=c?u+i:void 0,p=d===void 0?void 0:d+i;a=(p??u)+i;let m=Object.freeze({inputWidth:o,width:i,activation:s,weightOffset:l,biasOffset:u,scaleOffset:d,shiftOffset:p});return o=i,m});return d(t,`parameterCount`,a,i),Object.freeze({inputWidth:n,outputWidth:o,parameterCount:a,layers:Object.freeze(s)})}function M(e){return k[e]}var N=Math.fround(1e-6),P=1e6,F=Math.fround(1e-30);function I(e){return 2*e+1}function L(t,n={}){let r=t.layers.length;for(let t of[`sineFrequencies`,`layerNormEpsilons`]){let i=n[t];e(D,!i||i.length===r,`${t} must have ${r} entries`)}let i=new Float32Array(I(r));for(let t=0;t<r;t++){let r=Math.fround(n.sineFrequencies?.[t]??30),a=Math.fround(n.layerNormEpsilons?.[t]??1e-5);e(D,r>=N&&r<=1e6,`sineFrequencies[${t}] must be in [1e-6, 1e6] in float32`),R(`layerNormEpsilons[${t}]`,a),i[2*t]=r,i[2*t+1]=a}let a=Math.fround(n.huberDelta??1);return R(`huberDelta`,a),i[2*r]=a,i}function R(t,n){h(D,t,n),e(D,n>=F,`${t} must be at least 1e-30 in float32`)}function z(t,n,r={}){f(D,`seedLow`,n[0],0,4294967295),f(D,`seedHigh`,n[1],0,4294967295);let i=r.scheme??`auto`;e(D,i===`auto`||i===`glorot`||i===`he`||i===`siren`,`scheme must be auto, glorot, he or siren`);let a=L(t,{sineFrequencies:r.sineFrequencies}),o=new Float32Array(t.parameterCount);for(let[e,r]of t.layers.entries()){let{activation:t,inputWidth:s,width:c,weightOffset:l,biasOffset:u,scaleOffset:d,shiftOffset:f}=r,p=i===`auto`?t===`relu`?`he`:t===`sine`?`siren`:`glorot`:i,m=Math.sqrt(6/(s+c));p===`he`&&(m=Math.sqrt(6/s)),p===`siren`&&(m=e===0?1/s:Math.sqrt(6/s)/a[2*e]);for(let t=l;t<u;t+=4){let r=y([t,e,1,b.fittingMinibatchOrder.id],n);for(let e=0;e<Math.min(4,u-t);e++)o[t+e]=m*(2*v(r[e])-1)}d!==void 0&&o.fill(1,d,f)}return o}var B=`
${E}
${T}
const DENSE_NETWORK_IDENTITY: u32 = ${M(`identity`)}u;
const DENSE_NETWORK_RELU: u32 = ${M(`relu`)}u;
const DENSE_NETWORK_GELU: u32 = ${M(`gelu`)}u;
const DENSE_NETWORK_SINE: u32 = ${M(`sine`)}u;
const DENSE_NETWORK_TANH: u32 = ${M(`tanh`)}u;
const DENSE_NETWORK_SIGMOID: u32 = ${M(`sigmoid`)}u;

fn denseNetworkWeightIndex(weightOffset: u32, width: u32, inputChannel: u32, outputChannel: u32) -> u32 {
  return weightOffset + inputChannel * width + outputChannel;
}

fn denseNetworkStandardize(relativeValue: f32, relativeMean: f32, inverseStandardDeviation: f32) -> f32 {
  return (relativeValue - relativeMean) * inverseStandardDeviation;
}

// Used by the opposite-sign Huber tail. Cutting the normal exponent keeps the scale through
// reassociation. Small values cannot overflow when added and may use ordinary multiplication.
fn denseNetworkHalfMagnitude(magnitude: f32) -> f32 {
  let bits = bitcast<u32>(magnitude);
  if (bits >= 0x01000000u) { return bitcast<f32>(bits - 0x00800000u); }
  return 0.5 * magnitude;
}

fn denseNetworkLayerNormAffine(standardized: f32, scale: f32, shift: f32) -> f32 {
  return standardized * scale + shift;
}

fn denseNetworkGeluArgument(value: f32) -> f32 {
  return 1.5957691216 * value * (1.0 + 0.044715 * value * value);
}

// Keep the exponential in range when its scaled result can still be normal float32.
fn denseNetworkScaleExponential(multiplier: f32, exponent: f32) -> f32 {
  if (exponent >= -70.0) { return multiplier * exp(exponent); }
  if (multiplier == 0.0) { return 0.0; }
  return sign(multiplier) * exp(exponent + log(abs(multiplier)));
}

fn denseNetworkSinePhase(value: f32, sineFrequency: f32) -> f32 {
  if (!isFiniteValue(value) || !isFiniteValue(sineFrequency)) { return getNaN(); }
  let frequencyMagnitude = abs(sineFrequency);
  // Reject far-out phases before multiplying. Use a wider bound here so the exact
  // acceptance decision below still depends on the rounded float32 product.
  if (frequencyMagnitude > 1.0 && abs(value) > 256.0 / frequencyMagnitude) {
    return getNaN();
  }
  let phase = sineFrequency * value;
  if (!isFiniteValue(phase) || abs(phase) > 128.0) {
    return getNaN();
  }
  let magnitude = abs(phase);
  let innerPi = 3.141592502593994; // Largest float32 below pi.
  if (magnitude <= innerPi) { return phase; }
  // Above pi every representable phase is exact in units of 2^-24 radians. Even 128
  // radians fits in u32. Subtract round(2*pi*2^24) per turn before returning to float32.
  let phaseUnits = u32(magnitude * 16777216.0);
  let turnUnits = 105414357u;
  let halfTurnUnits = turnUnits / 2u;
  let remainderUnits = (phaseUnits + halfTurnUnits) % turnUnits;
  let reduced = f32(i32(remainderUnits) - i32(halfTurnUnits)) * (1.0 / 16777216.0);
  return sign(phase) * clamp(reduced, -innerPi, innerPi);
}

fn denseNetworkSigmoid(value: f32) -> f32 {
  let exponential = exp(-abs(value));
  return select(exponential, 1.0, value >= 0.0) / (1.0 + exponential);
}

fn denseNetworkActivate(value: f32, activation: u32, sineFrequency: f32) -> f32 {
  if (!isFiniteValue(value)) { return getNaN(); }
  switch activation {
    case DENSE_NETWORK_RELU: { return max(0.0, value); }
    case DENSE_NETWORK_GELU: {
      if (value > 16.0) { return value; }
      if (value < -16.0) { return 0.0; }
      let argument = denseNetworkGeluArgument(value);
      if (argument >= 0.0) { return value / (1.0 + exp(-argument)); }
      return denseNetworkScaleExponential(value / (1.0 + exp(argument)), argument);
    }
    case DENSE_NETWORK_SINE: {
      let angle = denseNetworkSinePhase(value, sineFrequency);
      if (!isFiniteValue(angle)) { return getNaN(); }
      return sin(angle);
    }
    case DENSE_NETWORK_TANH: { return tanh(value); }
    case DENSE_NETWORK_SIGMOID: { return denseNetworkSigmoid(value); }
    default: { return value; }
  }
}

fn denseNetworkActivationDerivative(value: f32, activation: u32, sineFrequency: f32) -> f32 {
  if (!isFiniteValue(value)) { return getNaN(); }
  switch activation {
    case DENSE_NETWORK_RELU: { return select(0.0, 1.0, value > 0.0); }
    case DENSE_NETWORK_GELU: {
      if (value > 16.0) { return 1.0; }
      if (value < -16.0) { return 0.0; }
      let argument = denseNetworkGeluArgument(value);
      let exponential = exp(-abs(argument));
      let reciprocal = 1.0 / (1.0 + exponential);
      let slope = 1.5957691216 * (1.0 + 0.134145 * value * value);
      let scaledSlope = value * slope * reciprocal;
      if (argument >= 0.0) { return reciprocal * (1.0 + scaledSlope * exponential); }
      return denseNetworkScaleExponential(reciprocal * (1.0 + scaledSlope), argument);
    }
    case DENSE_NETWORK_SINE: {
      let angle = denseNetworkSinePhase(value, sineFrequency);
      if (!isFiniteValue(angle)) { return getNaN(); }
      return sineFrequency * cos(angle);
    }
    case DENSE_NETWORK_TANH: {
      if (abs(value) > 128.0) { return 0.0; }
      let exponent = -2.0 * abs(value);
      let denominator = 1.0 + exp(exponent);
      return exp(exponent + 1.3862943611198906) / (denominator * denominator);
    }
    case DENSE_NETWORK_SIGMOID: {
      let exponential = exp(-abs(value));
      let denominator = 1.0 + exponential;
      return exponential / (denominator * denominator);
    }
    default: { return 1.0; }
  }
}

fn denseNetworkActivationAdjoint(value: f32, activation: u32, sineFrequency: f32, upstream: f32) -> f32 {
  if (activation == DENSE_NETWORK_SIGMOID && isFiniteValue(value) && isFiniteValue(upstream)) {
    let exponent = -abs(value);
    let denominator = 1.0 + exp(exponent);
    return denseNetworkScaleExponential(upstream / (denominator * denominator), exponent);
  }
  return upstream * denseNetworkActivationDerivative(value, activation, sineFrequency);
}
`,V=`
// Adjust the exponent directly so a power-of-two factor outside the normal range
// cannot flush or overflow before multiplication.
fn denseNetworkScalePower(value: f32, power: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = i32((bits >> 23u) & 255u);
  if (exponent == 255 || (bits & 0x7fffffffu) == 0u) { return value; }
  if (exponent == 0) { return ldexp(value, min(power, 128)); }
  let shifted = exponent + power;
  if (shifted >= 255) { return getNaN(); }
  let significand = bits & 0x807fffffu;
  if (shifted > 0) { return bitcast<f32>(significand | (u32(shifted) << 23u)); }
  if (shifted < -23) { return 0.0; }
  return ldexp(bitcast<f32>(significand | 0x00800000u), shifted - 1);
}`,H=`${V}
fn denseNetworkScaleAdjoint(adjoint: f32, inverseFactor: f32, scalePower: i32) -> f32 {
  if (!isFiniteValue(adjoint) || !isFiniteValue(inverseFactor)) { return getNaN(); }
  let parts = frexp(adjoint);
  return denseNetworkScalePower(parts.fract * inverseFactor, parts.exp - scalePower);
}

fn denseNetworkAttenuateAdjoint(adjoint: f32, epsilon: f32, inverseFactor: f32, scalePower: i32) -> f32 {
  if (!isFiniteValue(adjoint) || !isFiniteValue(inverseFactor) || !isFiniteValue(epsilon)) { return getNaN(); }
  if (adjoint == 0.0) { return 0.0; }
  let adjointParts = frexp(adjoint);
  let epsilonParts = frexp(epsilon);
  let fraction = adjointParts.fract * epsilonParts.fract * inverseFactor * inverseFactor * inverseFactor;
  // The affine derivative along the centered direction is adjoint * epsilon / deviation^3.
  return denseNetworkScalePower(fraction, adjointParts.exp + epsilonParts.exp - 3 * scalePower);
}`,U=`${V}
// A partial represents largestMagnitude^2 * scaledSquares without squaring the magnitude.
fn denseNetworkMergeSquares(first: vec2f, second: vec2f) -> vec2f {
  if (!isFiniteValue(first.x) || !isFiniteValue(second.x)) { return vec2f(getNaN(), 0.0); }
  let largest = max(first.x, second.x);
  if (largest == 0.0) { return vec2f(0.0); }
  let ratio = min(first.x, second.x) / largest;
  let largestSquares = select(second.y, first.y, first.x >= second.x);
  let smallerSquares = select(first.y, second.y, first.x >= second.x);
  return vec2f(largest, largestSquares + smallerSquares * ratio * ratio);
}

fn denseNetworkMeanSquares(partial: vec2f, count: f32) -> f32 {
  if (!isFiniteValue(partial.x) || partial.x == 0.0) { return partial.x; }
  let magnitude = frexp(partial.x);
  return denseNetworkScalePower(magnitude.fract * magnitude.fract * (partial.y / count), 2 * magnitude.exp);
}`;function W(e,t){return{name:e,view:t,type:`f32`,access:`read`}}function G(e,t){return{name:e,view:t,type:`f32`,access:`read_write`}}function K(e,n,r,i){let{rowCount:a,inputs:o,parameters:s,controls:l,output:u,backward:d}=r,f=[],p=(r,i)=>t(e,`${n}-${r}`,`float32`,i),m=(t,r,i,a,o,s=``)=>{f.push(w(e,{id:`${n}-${t}`,operation:`GPUDenseNetwork`,variant:r,invocationCount:i,bindings:a,declarations:B+s,body:o}))},h=u.status.complete,g={name:`complete`,view:h,type:`atomic<u32>`,access:`read_write`},_=i.layers.flatMap((e,t)=>[...e.activation===`sine`?[ee(2*t)]:[],...e.scaleOffset===void 0?[]:[q(2*t+1)]]);d?.loss===`huber`&&_.push(q(2*i.layers.length)),m(`initialize-complete`,`initialize-complete`,1,[g,..._.length?[W(`controls`,l)]:[]],`atomicStore(&complete[completeOffset], select(0u, 1u, ${_.join(` && `)||`true`}));`);let v=[],y=o;for(let[t,r]of i.layers.entries()){let o=`layer-${t}`,{inputWidth:c,width:h,biasOffset:_,scaleOffset:b,shiftOffset:S}=r,C=J(e,s,r.weightOffset,c*h),w=a*h,T=p(`${o}-products`,w),E=t===i.layers.length-1?u.predictions:p(`${o}-predictions`,w),D=d&&r.activation!==`identity`?p(`${o}-preactivation`,w):void 0,O=d&&b!==void 0?p(`${o}-centered`,w):void 0,k=b===void 0?void 0:p(`${o}-relative-values`,w),A=b===void 0?void 0:p(`${o}-normalization`,a*4),j=M(r.activation),N=r.activation===`sine`,P=N?`controls[controlsOffset + ${2*t}u]`:`1.0`;f.push(...new x({id:`${n}-${o}-product`,left:y,right:C,output:T,m:a,k:c,n:h}).getCommandNodes(e)),A&&k&&(m(`${o}-bias`,`layer-norm-bias`,w,[G(`products`,T),W(`model`,s)],`
  let channel = index % ${h}u;
  products[productsOffset + index] += model[modelOffset + ${_}u + channel];`),m(`${o}-relative-values`,`layer-norm-relative-values`,w,[W(`products`,T),G(`relativeValues`,k)],`
  let rowStart = (index / ${h}u) * ${h}u;
  relativeValues[relativeValuesOffset + index] = products[productsOffset + index] - products[productsOffset + rowStart];`),m(`${o}-normalization`,`layer-norm-statistics`,a,[W(`relativeValues`,k),W(`controls`,l),G(`normalization`,A)],`
  let rowStart = relativeValuesOffset + index * ${h}u;
  let epsilon = controls[controlsOffset + ${2*t+1}u];
  let epsilonRoot = sqrt(epsilon);
  var scale = epsilonRoot;
  for (var channel = 0u; channel < ${h}u; channel++) {
    scale = max(scale, abs(relativeValues[rowStart + channel]));
  }
  let scalePower = frexp(min(scale, 0x1.fffffep127f)).exp - 1;
  var relativeMean = 0.0;
  for (var channel = 0u; channel < ${h}u; channel++) {
    relativeMean += denseNetworkScalePower(relativeValues[rowStart + channel], -scalePower) / ${h}.0;
  }
  var squared = 0.0;
  for (var channel = 0u; channel < ${h}u; channel++) {
    let centered = denseNetworkScalePower(relativeValues[rowStart + channel], -scalePower) - relativeMean;
    squared += (centered / ${h}.0) * centered;
  }
  let variance = squared;
  let scaledEpsilonRoot = denseNetworkScalePower(epsilonRoot, -scalePower);
  let stabilized = variance + scaledEpsilonRoot * scaledEpsilonRoot;
  var inverseStandardDeviation = getNaN();
  if (isFiniteValue(stabilized) && stabilized > 0.0) {
    inverseStandardDeviation = inverseSqrt(stabilized);
  }
  let statistics = normalizationOffset + 4u * index;
  normalization[statistics] = relativeMean;
  normalization[statistics + 1u] = variance;
  normalization[statistics + 2u] = inverseStandardDeviation;
  normalization[statistics + 3u] = f32(scalePower);`,V)),m(`${o}-activation`,`layer-activation`,w,[W(`model`,s),...A&&k?[W(`relativeValues`,k),W(`normalization`,A)]:[W(`products`,T)],...N?[W(`controls`,l),g]:[],G(`predictions`,E),...D?[G(`preactivation`,D)]:[],...O?[G(`centeredValues`,O)]:[]],`
  let channel = index % ${h}u;
  ${A?`
  let statistics = normalizationOffset + 4u * (index / ${h}u);
  let scalePower = i32(normalization[statistics + 3u]);
  let centered = denseNetworkScalePower(relativeValues[relativeValuesOffset + index], -scalePower) - normalization[statistics];
  let normalized = centered * normalization[statistics + 2u];
  let value = denseNetworkLayerNormAffine(normalized, model[modelOffset + ${b}u + channel],
    model[modelOffset + ${S}u + channel]);
  ${O?`centeredValues[centeredValuesOffset + index] = centered;`:``}`:`let value = products[productsOffset + index] + model[modelOffset + ${_}u + channel];`}
  ${N?`
  let phase = denseNetworkSinePhase(value, ${P});
  var prediction = getNaN();
  if (isFiniteValue(phase)) {
    prediction = sin(phase);
  } else {
    atomicAnd(&complete[completeOffset], 0u);
  }
  predictions[predictionsOffset + index] = prediction;`:`predictions[predictionsOffset + index] = denseNetworkActivate(value, ${j}u, ${P});`}
  ${D?`preactivation[preactivationOffset + index] = value;`:``}`,A?V:``),d&&v.push({layer:r,weightView:C,previous:y,preactivation:D,centeredValues:O,normalization:A,activation:j,useSine:N,frequency:P}),y=E}let b;if(d){let t;if(d.targets){let{targets:r,loss:o}=d,{outputWidth:s}=i;t=p(`loss-derivatives`,a*s),b=p(`summed-loss`,1);let h=[W(`predictions`,u.predictions),W(`expectedValues`,r)];if(o===`huber`){let r=p(`row-loss`,a);m(`loss`,`huber-loss`,a,[...h,W(`controls`,l),G(`derivatives`,t),G(`rowLoss`,r)],`
  let first = index * ${s}u;
  let scale = 1.0 / ${a*s}.0;
  let delta = controls[controlsOffset + ${2*i.layers.length}u];
  var total = 0.0;
  for (var channel = 0u; channel < ${s}u; channel++) {
    let element = first + channel;
    let prediction = predictions[predictionsOffset + element];
    let expectedValue = expectedValues[expectedValuesOffset + element];
    if ((prediction > 0.0 && expectedValue < 0.0) || (prediction < 0.0 && expectedValue > 0.0)) {
      let larger = max(abs(prediction), abs(expectedValue));
      let smaller = min(abs(prediction), abs(expectedValue));
      if (larger > delta || smaller > delta - larger) {
        // Halve magnitudes through exponent bits so fast math cannot recreate the overflowing sum.
        let halfMagnitude = denseNetworkHalfMagnitude(larger) + denseNetworkHalfMagnitude(smaller);
        let scaledDelta = delta * scale;
        total += (2.0 * scaledDelta) * (halfMagnitude - 0.25 * delta);
        derivatives[derivativesOffset + element] = select(-scaledDelta, scaledDelta, prediction > 0.0);
        continue;
      }
    }
    let residual = prediction - expectedValue;
    let magnitude = abs(residual);
    let quadratic = min(magnitude, delta);
    total += (quadratic * scale) * (magnitude - 0.5 * quadratic);
    derivatives[derivativesOffset + element] = sign(residual) * quadratic * scale;
  }
  rowLoss[rowLossOffset + index] = total;`),f.push(...new c({id:`${n}-sum-loss`,rowCount:a,parameterCount:1,gradients:r,output:{sums:b}}).getCommandNodes(e))}else{let e=a*s;m(`loss`,`mean-squared-loss-derivatives`,e,[...h,G(`derivatives`,t)],`
  let residual = predictions[predictionsOffset + index] - expectedValues[expectedValuesOffset + index];
  derivatives[derivativesOffset + index] = residual * (2.0 / ${e}.0);`);let n=256*s,r=Math.ceil(a/256),i=r===1?b:p(`squared-loss-tiles`,r*2),o=t=>t?`destination[destinationOffset + index] = denseNetworkMeanSquares(total, ${e}.0);`:`let destinationIndex = destinationOffset + index * 2u;
  destination[destinationIndex] = total.x;
  destination[destinationIndex + 1u] = total.y;`;m(`squared-loss-tiles`,`squared-loss-row-tiles`,r,[...h,G(`destination`,i)],`
  let first = index * ${n}u;
  let end = min(first + ${n}u, ${e}u);
  var total = vec2f(0.0);
  for (var element = first; element < end; element++) {
    let residual = predictions[predictionsOffset + element] - expectedValues[expectedValuesOffset + element];
    total = denseNetworkMergeSquares(total, vec2f(abs(residual), 1.0));
  }
  ${o(r===1)}`,U);let c=0;for(;r>1;){let e=Math.ceil(r/2),t=e===1?b:p(`squared-loss-reduced-${c}`,e*2);m(`squared-loss-merge-${c++}`,`squared-loss-pairwise-merge`,e,[W(`source`,i),G(`destination`,t)],`
  let first = 2u * index;
  let sourceIndex = sourceOffset + first * 2u;
  var total = vec2f(source[sourceIndex], source[sourceIndex + 1u]);
  if (first + 1u < ${r}u) {
    let second = sourceIndex + 2u;
    total = denseNetworkMergeSquares(total, vec2f(source[second], source[second + 1u]));
  }
  ${o(e===1)}`,U),i=t,r=e}}}else t=d.outputGradients;for(let r=v.length-1;r>=0;r--){let{layer:i,weightView:o,previous:c,preactivation:u,centeredValues:h,normalization:g,activation:_,useSine:y,frequency:b}=v[r],w=`layer-${r}`,{inputWidth:T,width:E,scaleOffset:D}=i,O=a*E,k=t;u&&(k=p(`${w}-activation-gradient`,O),m(`${w}-activation-gradient`,`activation-gradient`,O,[W(`upstream`,t),W(`preactivation`,u),...y?[W(`controls`,l)]:[],G(`activationGradient`,k)],`
  activationGradient[activationGradientOffset + index] = denseNetworkActivationAdjoint(
    preactivation[preactivationOffset + index], ${_}u, ${b}, upstream[upstreamOffset + index]);`));let A=k;if(h&&g){let e=E===2?void 0:p(`${w}-normalization-gradient`,a*3);A=p(`${w}-affine-gradient`,O),e&&m(`${w}-normalization-gradient`,`layer-norm-gradient-statistics`,a,[W(`activationGradient`,k),W(`centeredValues`,h),W(`model`,s),W(`normalization`,g),G(`rowGradient`,e)],`
  let rowStart = index * ${E}u;
  let variance = normalization[normalizationOffset + 4u * index + 1u];
  let anchorGradient = activationGradient[activationGradientOffset + rowStart] *
    model[modelOffset + ${D}u];
  var inverseDeviation = 0.0;
  if (variance >= 0x1p-126f) { inverseDeviation = inverseSqrt(variance); }
  var meanGradient = 0.0;
  var projected = 0.0;
  for (var channel = 0u; channel < ${E}u; channel++) {
    let gradient = activationGradient[activationGradientOffset + rowStart + channel] *
      model[modelOffset + ${D}u + channel];
    let relativeGradient = gradient - anchorGradient;
    let unitCentered = centeredValues[centeredValuesOffset + rowStart + channel] * inverseDeviation;
    meanGradient += relativeGradient / ${E}.0;
    projected += (relativeGradient / ${E}.0) * unitCentered;
  }
  let statistics = rowGradientOffset + 3u * index;
  rowGradient[statistics] = meanGradient;
  rowGradient[statistics + 1u] = projected;
  rowGradient[statistics + 2u] = inverseDeviation;`),m(`${w}-affine-gradient`,`layer-norm-affine-gradient`,O,[W(`activationGradient`,k),W(`model`,s),W(`controls`,l),...e?[W(`centeredValues`,h),W(`rowGradient`,e)]:[],W(`normalization`,g),G(`affineGradient`,A)],`
  let row = index / ${E}u;
  let channel = index % ${E}u;
  let gradient = activationGradient[activationGradientOffset + index] *
    model[modelOffset + ${D}u + channel];
  let normalizationStatistics = normalizationOffset + 4u * row;
  let inverseFactor = normalization[normalizationStatistics + 2u];
  let scalePower = i32(normalization[normalizationStatistics + 3u]);
  let epsilon = controls[controlsOffset + ${2*r+1}u];
  ${e?`let anchorGradient = activationGradient[activationGradientOffset + row * ${E}u] *
    model[modelOffset + ${D}u];
  let relativeGradient = gradient - anchorGradient;
  let gradientStatistics = rowGradientOffset + 3u * row;
  let meanGradient = rowGradient[gradientStatistics];
  let unitCentered = centeredValues[centeredValuesOffset + index] * rowGradient[gradientStatistics + 2u];
  let parallel = unitCentered * rowGradient[gradientStatistics + 1u];
  let orthogonal = (relativeGradient - meanGradient) - parallel;
  let orthogonalGradient = denseNetworkScaleAdjoint(orthogonal, inverseFactor, scalePower);
  let stabilizedGradient = orthogonalGradient + denseNetworkAttenuateAdjoint(parallel, epsilon, inverseFactor, scalePower);`:`let peer = 1u - channel;
  let peerGradient = activationGradient[activationGradientOffset + row * 2u + peer] *
    model[modelOffset + ${D}u + peer];
  let centeredGradient = 0.5 * gradient - 0.5 * peerGradient;
  let stabilizedGradient = denseNetworkAttenuateAdjoint(centeredGradient, epsilon, inverseFactor, scalePower);`}
  affineGradient[affineGradientOffset + index] = stabilizedGradient;`,H)}let j=T*E,M=j+(h?3:1)*E,N=J(e,d.parameterGradients,i.weightOffset,M),P=Math.ceil(a/256),F=P===1?N:p(`${w}-partials`,P*M*2);m(`${w}-partials`,`parameter-gradient-row-tiles`,P*M,[W(`layerInputs`,c),W(`affineGradient`,A),...h&&g?[W(`activationGradient`,k),W(`centeredValues`,h),W(`normalization`,g)]:[],G(`partials`,F)],Y(i,a,j,M,P===1),C);let I=0;for(;P>1;){let e=Math.ceil(P/2),t=e===1?N:p(`${w}-reduced-${I}`,e*M*2);m(`${w}-gradient-merge-${I++}`,`parameter-gradient-pairwise-merge`,e*M,[W(`partials`,F),G(`merged`,t)],`
  let term = index % ${M}u;
  let first = 2u * (index / ${M}u);
  let sourceIndex = partialsOffset + (first * ${M}u + term) * 2u;
  var total = vec2f(partials[sourceIndex], partials[sourceIndex + 1u]);
  if (first + 1u < ${P}u) {
    let second = sourceIndex + ${M*2}u;
    total = addCompensatedValue(total, partials[second]);
    total.y += partials[second + 1u];
  }
  ${X(`merged`,e===1)}`,C),F=t,P=e}let L=p(`${w}-transposed-weights`,j);t=r===0?d.inputGradients:p(`${w}-input-gradient`,a*T),f.push(...new S({id:`${n}-${w}-transpose`,input:o,output:L,rows:T,columns:E}).getCommandNodes(e)),f.push(...new x({id:`${n}-${w}-input-gradient`,left:A,right:L,output:t,m:a,k:E,n:T}).getCommandNodes(e))}}let T=[[`batchInputs`,o],[`model`,s],[`predictions`,u.predictions]];d&&T.push([`upstream`,d.outputGradients??d.targets],[`parameterGradient`,d.parameterGradients],[`inputGradient`,d.inputGradients]),b&&T.push([`summedLoss`,b]);let E=0,D=T.map(([e,t])=>{let n=E;return E+=Math.ceil(t.length/256),`
  if (index < ${E}u) {
    let first = (index - ${n}u) * 256u;
    let end = min(first + 256u, ${t.length}u);
    for (var element = first; element < end; element++) {
      if (!isFiniteValue(${e}[${e}Offset + element])) {
        atomicAnd(&complete[completeOffset], 0u);
        break;
      }
    }
    return;
  }`});return m(`check-complete`,`check-finite-result`,E,[g,...T.map(([e,t])=>W(e,t))],D.join(`
`)),b&&d?.meanLoss&&m(`publish-loss`,`publish-certified-loss`,1,[{name:`complete`,view:h,type:`u32`,access:`read`},W(`summedLoss`,b),G(`meanLoss`,d.meanLoss)],`meanLoss[meanLossOffset] = select(getNaN(), summedLoss[summedLossOffset], complete[completeOffset] == 1u);`),f}function ee(e){let t=`controls[controlsOffset + ${e}u]`;return`(isFiniteValue(${t}) && ${t} >= ${N} &&
    ${t} <= ${P}.0)`}function q(e){let t=`controls[controlsOffset + ${e}u]`;return`(isFiniteValue(${t}) && ${t} >= ${F})`}function J(e,t,n,r){return e.createDataView(t.buffer,{format:`float32`,length:r,byteOffset:t.byteOffset+n*4})}function Y(e,t,n,r,i){let{inputWidth:a,width:o,scaleOffset:s}=e;return`
  let term = index % ${r}u;
  let channel = term % ${o}u;
  let firstRow = (index / ${r}u) * 256u;
  let end = min(firstRow + 256u, ${t}u);
  var total = vec2f(0.0);
  for (var row = firstRow; row < end; row++) {
    let element = row * ${o}u + channel;
    var contribution = 0.0;
    if (term < ${n}u) {
      let inputChannel = term / ${o}u;
      contribution = layerInputs[layerInputsOffset + row * ${a}u + inputChannel] *
        affineGradient[affineGradientOffset + element];
    } ${s===void 0?`else`:`else if (term < ${n+o}u)`} {
      contribution = affineGradient[affineGradientOffset + element];
    } ${s===void 0?``:`else if (term < ${n+2*o}u) {
      let inverseStandardDeviation = normalization[normalizationOffset + 4u * row + 2u];
      let normalized = centeredValues[centeredValuesOffset + element] * inverseStandardDeviation;
      contribution = activationGradient[activationGradientOffset + element] * normalized;
    } else {
      contribution = activationGradient[activationGradientOffset + element];
    }`}
    total = addCompensatedValue(total, contribution);
  }
  ${X(`partials`,i)}`}function X(e,t){return t?`${e}[${e}Offset + index] = getCompensated(total);`:`let destinationIndex = ${e}Offset + index * 2u;
  ${e}[destinationIndex] = total.x;
  ${e}[destinationIndex + 1u] = total.y;`}var Z=268435456,Q=class{id;layout;multiplyAccumulateCount;estimatedCommandNodeCount;props;scratchBindings;views;constructor(t){let i=n(t,[`id`,`rowCount`,`inputWidth`,`layers`,`inputs`,`parameters`,`controls`,`output`,`backward`]),c=i.id??`dense-network`;this.id=c;let{rowCount:l,inputs:h,parameters:g,controls:v}=i;e(c,!!i.output,`output must supply predictions and status`);let{predictions:y,status:b}=n(i.output,[`predictions`,`status`]);e(c,!!b&&typeof b==`object`,`output.status must supply a complete scalar`),u(c,b,[`complete`],e=>`output.status supports only complete; ${String(e)} has no writer`);let x=Object.freeze({predictions:y,status:n(b,[`complete`])}),S=ne(c,i.backward);this.props=Object.freeze({id:c,rowCount:l,inputs:h,parameters:g,controls:v,output:x,backward:S}),f(c,`rowCount`,l,1,o);let C=j(c,i.inputWidth,i.layers);this.layout=C;let w=0;for(let e of C.layers){let t=e.inputWidth*(S?3:1);e.scaleOffset!==void 0&&(t+=S?6:2),e.activation===`gelu`&&(t+=S?5:1),e.activation===`tanh`&&S&&t++,w+=e.width*t}S?.loss&&(w+=C.outputWidth*(S.loss===`huber`?3:1)),this.multiplyAccumulateCount=l*w,d(c,`multiplyAccumulateCount`,this.multiplyAccumulateCount,r);let T=l*C.inputWidth,E=l*C.outputWidth;a(c,`inputs`,h,`float32`,T),a(c,`parameters`,g,`float32`,C.parameterCount),a(c,`controls`,v,`float32`,I(C.layers.length)),a(c,`output.predictions`,y,`float32`,E),a(c,`output.status.complete`,x.status.complete,`uint32`,1);let D={inputs:h,parameters:g,controls:v},O={"output.predictions":y,"output.status.complete":x.status.complete};if(S){let e=S.outputGradients??S.targets;a(c,S.outputGradients?`backward.outputGradients`:`backward.targets`,e,`float32`,E),a(c,`backward.parameterGradients`,S.parameterGradients,`float32`,C.parameterCount),a(c,`backward.inputGradients`,S.inputGradients,`float32`,T),D[S.outputGradients?`backward.outputGradients`:`backward.targets`]=e,O[`backward.parameterGradients`]=S.parameterGradients,O[`backward.inputGradients`]=S.inputGradients,S.meanLoss&&(a(c,`backward.meanLoss`,S.meanLoss,`float32`,1),O[`backward.meanLoss`]=S.meanLoss)}_(c,O),m(c,O,D),m(c,[x.status.complete],Object.entries(O).filter(([e])=>e!==`output.status.complete`).map(([,e])=>e)),this.views={...D,...O};let k=Math.ceil(l/256),A=Math.ceil(Math.log2(k)),M=C.layers.filter(e=>e.scaleOffset!==void 0).length,N={"layer activations":l*Math.max(...C.layers.map(e=>e.width))};M&&(N[`LayerNorm row statistics`]=l*4),S&&(N[`transposed weights`]=Math.max(...C.layers.map(e=>e.inputWidth*e.width)),N[`gradient partials`]=k*2*Math.max(...C.layers.map(e=>(e.shiftOffset??e.biasOffset)+e.width-e.weightOffset)));for(let[e,t]of Object.entries(N))d(c,`${e} byteLength`,t*4,s);this.scratchBindings=N,d(c,`scratchByteLength`,te(C,l,k,!!S,S?.loss)*4,Z);let P=C.layers.filter(e=>e.activation!==`identity`).length,F=C.layers.filter(e=>e.scaleOffset!==void 0&&e.width!==2).length;this.estimatedCommandNodeCount=2+C.layers.length*2+3*M+(S?C.layers.length*(3+A)+P+M+F:0)+(S?.meanLoss?3+A:0),p(c,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,layout:n,props:r,scratchBindings:i,views:a}=this;g(e,t,a);for(let[n,r]of Object.entries(a))d(t,`${n} buffer byteLength`,r.buffer.byteLength,e.device.limits.maxBufferSize);for(let[n,r]of Object.entries(i))l(e.device,t,n,r*4,`reduce rowCount or layer width`),d(t,`${n} byteLength`,r*4,e.device.limits.maxBufferSize);let{limits:o}=e.device;f(t,`maxComputeWorkgroupSizeX`,o.maxComputeWorkgroupSizeX,256,4294967295),f(t,`maxComputeWorkgroupSizeY`,o.maxComputeWorkgroupSizeY,16,4294967295),f(t,`maxComputeInvocationsPerWorkgroup`,o.maxComputeInvocationsPerWorkgroup,256,4294967295),f(t,`maxComputeWorkgroupStorageSize`,o.maxComputeWorkgroupStorageSize,2048,4294967295);let s=n.layers.some(e=>e.scaleOffset!==void 0&&e.activation===`sine`),c=n.layers.some(e=>e.activation===`sine`),u=r.backward?r.backward.meanLoss||s?8:7:s?6:c?5:4;return f(t,`maxStorageBuffersPerShaderStage`,o.maxStorageBuffersPerShaderStage,u,4294967295),K(e,t,r,n)}};function te(e,t,n,r,i){let a=0;for(let[i,o]of e.layers.entries()){let s=t*o.width,c=o.scaleOffset!==void 0,l=o.inputWidth*o.width;a+=s,i<e.layers.length-1&&(a+=s),c&&(a+=s+t*4),r&&(o.activation!==`identity`&&(a+=2*s),c&&(a+=2*s,o.width!==2&&(a+=t*3)),a+=l,i>0&&(a+=t*o.inputWidth),a+=$(n,(l+(c?3:1)*o.width)*2))}return i&&(a+=t*e.outputWidth+1,i===`huber`&&(a+=t),a+=$(n,i===`mse`?2:1)),a}function $(e,t){let n=0;for(let r=e;r>1;r=Math.ceil(r/2))n+=r*t;return n}function ne(t,r){if(!r)return;let{outputGradients:i,targets:a,loss:o,meanLoss:s,parameterGradients:c,inputGradients:l}=n(r,[`outputGradients`,`targets`,`loss`,`meanLoss`,`parameterGradients`,`inputGradients`]);return i?(e(t,a===void 0&&o===void 0&&s===void 0,`backward.outputGradients cannot be combined with targets, loss or meanLoss`),Object.freeze({outputGradients:i,parameterGradients:c,inputGradients:l})):(e(t,!!(a&&s)&&(o===`mse`||o===`huber`),`backward requires outputGradients or targets, meanLoss and a loss of mse or huber`),Object.freeze({targets:a,loss:o,meanLoss:s,parameterGradients:c,inputGradients:l}))}export{L as a,j as c,I as i,P as n,A as o,N as r,z as s,Q as t};