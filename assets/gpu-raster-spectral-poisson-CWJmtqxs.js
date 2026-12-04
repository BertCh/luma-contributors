import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./gpu-fft2d-CUYMhBAd.js";import{d as o,n as s}from"./construction-snapshot-DoJVhTks.js";import{A as c,C as l,D as u,M as d,N as f,j as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{m as _}from"./raster-band-utils-CSuUYOxG.js";import{a as v,n as y}from"./raster-grid-metadata-DO6MhI3g.js";import{r as b}from"./raster-storage-preflight-7PdhsIKy.js";import{i as x,n as S,t as C}from"./spectral-poisson-parameters-BJ8Vky-9.js";import{s as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as E}from"./raster-kernel-utils-DFXVd3el.js";var D=`
struct SpectralValue { significand: f32, exponent: i32 }
const SIGN_MASK: u32 = 0x80000000u;
const FRACTION_MASK: u32 = 0x007fffffu;
const UNIT_WORD: u32 = 0x3f800000u;
const OVERFLOW_WORD: u32 = 0x7f800000u;
const MISSING_WORD: u32 = 0x7fc00000u;

fn exponentBits(word: u32) -> u32 {
  return (word >> 23u) & 255u;
}

fn meanCarry(value: i32) -> i32 {
  // Strip the nonnegative low digit before signed division, including for negative totals.
  return (value - i32(bitcast<u32>(value) & 255u)) / 256;
}

fn unpackSpectralValue(word: u32) -> SpectralValue {
  let exponent = exponentBits(word);
  let fraction = word & FRACTION_MASK;
  let sign = word & SIGN_MASK;
  if (exponent != 0u) {
    return SpectralValue(bitcast<f32>(sign | UNIT_WORD | fraction), i32(exponent) - 127);
  }
  if (fraction == 0u) {
    return SpectralValue(0.0, 0);
  }
  let highestBit = firstLeadingBit(fraction);
  let normalized = (fraction << (23u - highestBit)) & FRACTION_MASK;
  return SpectralValue(bitcast<f32>(sign | UNIT_WORD | normalized), i32(highestBit) - 149);
}

fn normalizeSpectralValue(significand: f32, exponent: i32) -> SpectralValue {
  var value = unpackSpectralValue(bitcast<u32>(significand));
  value.exponent += exponent;
  return value;
}

fn divideSpectralValues(numerator: SpectralValue, denominator: SpectralValue) -> SpectralValue {
  return normalizeSpectralValue(
    numerator.significand / denominator.significand, numerator.exponent - denominator.exponent
  );
}

fn addSpectralValues(left: SpectralValue, right: SpectralValue) -> SpectralValue {
  if (left.significand == 0.0) { return right; }
  if (right.significand == 0.0) { return left; }
  var larger = left;
  var smaller = right;
  if (right.exponent > left.exponent) {
    larger = right;
    smaller = left;
  }
  let difference = larger.exponent - smaller.exponent;
  // Beyond this separation the smaller addend is below half an ulp in either direction.
  if (difference > 25) { return larger; }
  let weight = bitcast<f32>(u32(127 - difference) << 23u);
  return normalizeSpectralValue(larger.significand + weight * smaller.significand, larger.exponent);
}

fn orderedSpectralWord(word: u32) -> u32 {
  return select(word ^ SIGN_MASK, ~word, (word & SIGN_MASK) != 0u);
}

fn spectralPackingOffset(minimumKey: u32, maximumKey: u32) -> SpectralValue {
  // For one-sign values within a factor of two, subtract the endpoint nearest zero exactly
  // (Sterbenz's lemma). Keeping the original values in wider ranges preserves small samples.
  if (minimumKey > maximumKey || ((minimumKey ^ maximumKey) & SIGN_MASK) != 0u) {
    return SpectralValue(0.0, 0);
  }
  let negative = (maximumKey & SIGN_MASK) == 0u;
  let minimumWord = select(minimumKey ^ SIGN_MASK, ~maximumKey, negative);
  if (maximumKey - minimumKey > (1u << 23u)) { return SpectralValue(0.0, 0); }
  // Return the negated endpoint for addition in extended-exponent arithmetic.
  return unpackSpectralValue(minimumWord ^ SIGN_MASK);
}

fn encodeSpectralValue(value: SpectralValue) -> u32 {
  if (value.significand == 0.0) { return 0u; }
  // Return an integer sentinel before constructing an out-of-range float.
  if (value.exponent > 127) { return OVERFLOW_WORD; }
  let word = bitcast<u32>(value.significand);
  let sign = word & SIGN_MASK;
  let fraction = word & FRACTION_MASK;
  if (value.exponent >= -126) {
    return sign | (u32(value.exponent + 127) << 23u) | fraction;
  }
  if (value.exponent < -150) { return sign; }
  // Round subnormal output words to nearest, ties to even, using integer operations.
  let significand = (1u << 23u) | fraction;
  let shift = u32(-126 - value.exponent);
  let truncated = significand >> shift;
  let rounded = (significand + (1u << (shift - 1u)) - 1u + (truncated & 1u)) >> shift;
  return sign | rounded;
}

fn roundMeanWindow(bitWindow: u32, hasStickyBits: bool, bitShift: u32) -> u32 {
  if (bitShift > 32u) { return 0u; }
  let half = 1u << (bitShift - 1u);
  let lower = bitWindow & (half | (half - 1u));
  // Two shifts also handle a 32-bit truncation without wrapping the WGSL shift count.
  let truncated = (bitWindow >> (bitShift - 1u)) >> 1u;
  return truncated + u32(lower > half || (lower == half && (hasStickyBits || (truncated & 1u) != 0u)));
}
`;function O(e){return`
var carry: i32 = 0i;
for (var digit = 0u; digit < 38u; digit++) {
  carry = meanCarry(bins[binsOffset + digit] + carry);
}
let negative = (bitcast<u32>(carry) & SIGN_MASK) != 0u;
let sign = select(1i, -1i, negative);
carry = 0i;
var window = 0u;
var sticky = false;
var highestWindow = 0u;
var highestSticky = false;
var highestDigit = 0u;
for (var digit = 0u; digit < 38u; digit++) {
  let digitAndCarry = sign * bins[binsOffset + digit] + carry;
  carry = meanCarry(digitAndCarry);
  let digitValue = bitcast<u32>(digitAndCarry) & 255u;
  sticky = sticky || (window & 255u) != 0u;
  window = (window >> 8u) | (digitValue << 24u);
  if (digitValue != 0u) {
    highestWindow = window;
    highestSticky = sticky;
    highestDigit = digit;
  }
}
mean[meanOffset] = 0u;
mean[meanOffset + 1u] = 0u;
mean[meanOffset + 2u] = 0u;
if (highestWindow != 0u) {
  let highestBit = firstLeadingBit(highestWindow);
  let shift = highestBit - 23u;
  let rounded = roundMeanWindow(highestWindow, highestSticky, shift);
  let exponent = i32(highestDigit) * 8 + i32(highestBit) - 24 - 149 - ${Math.log2(e)};
  let signWord = select(0u, SIGN_MASK, negative);
  let significandWord = signWord | UNIT_WORD | (rounded & FRACTION_MASK);
  let roundedExponent = exponent + i32(rounded == (1u << 24u));
  mean[meanOffset] = significandWord;
  mean[meanOffset + 1u] = bitcast<u32>(roundedExponent);
  if (exponent >= -126) {
    mean[meanOffset + 2u] = encodeSpectralValue(SpectralValue(bitcast<f32>(significandWord), roundedExponent));
  } else {
    // Include every discarded bit before rounding to the fixed subnormal precision of 2^-149.
    let diagnosticShift = shift + u32(-126 - exponent);
    mean[meanOffset + 2u] = signWord | roundMeanWindow(highestWindow, highestSticky, diagnosticShift);
  }
}
`}var k=`GPURasterSpectralPoisson`,A=42*Uint32Array.BYTES_PER_ELEMENT,j=6,M=8,N=2**22,P=`
fn zeroAlpha(alphaBits: u32) -> bool {
  return (alphaBits & 0x7fffffffu) == 0u;
}
fn validAlpha(alphaBits: u32) -> bool {
  return zeroAlpha(alphaBits) ||
    (alphaBits >= bitcast<u32>(${S}f) &&
     alphaBits <= bitcast<u32>(${C}f));
}
`,F=`
let alphaBits = parameters[parametersOffset];
let complete = statistics[statisticsOffset + 1u] == 0u &&
  rangeState[rangeStateOffset] == 0u && validAlpha(alphaBits);
`,I=`
let forcingMean = SpectralValue(
  bitcast<f32>(mean[meanOffset]), bitcast<i32>(mean[meanOffset + 1u])
);
`;function L(e,t){let n=t.removedMean||t.status?.complete||t.status?.invalidCount;return M+Number(e!==`dirichlet`)+Number(!!n)}function R(e,t){let{removedMean:n,status:r}=t,i=3+Number(!!(n&&e!==`dirichlet`))+Number(!!n)+Number(!!r?.complete)+Number(!!r?.invalidCount);return Math.max(j,i)}function z(e,t,n,r,i){let{grid:s,input:c,boundary:l,output:u}=n,{forcing:d,validity:f,parameters:p,values:m,outputValidity:h}=i,{width:g,height:_,columnCoefficient:v,rowCoefficient:y}=r,b=s.width*s.height,x=g*_,S=l!==`periodic`,C=l!==`dirichlet`,A=o(e,`${t}-calibrated`,`uint32`,b),j=o(e,`${t}-candidates`,`uint32`,b),M=o(e,`${t}-packed`,`float32x2`,x),N=o(e,`${t}-spectrum`,`float32x2`,x),L=o(e,`${t}-divided`,`float32x2`,x),R=o(e,`${t}-solution`,`float32x2`,x),z=o(e,`${t}-statistics`,`uint32`,C?4:2),H=o(e,`${t}-range-state`,`uint32`,2),U=C&&o(e,`${t}-mean-bins`,`sint32`,38),W=C&&o(e,`${t}-mean`,`uint32`,3),G=C?V(r,S):[],K=w(e,`${t}-laplacian-coefficients`,new Float32Array([v,y,...G])),q=(t,n)=>e.createDataView(t.buffer,{format:n,byteOffset:t.byteOffset,length:x*2}),J=q(N,`uint32`),Y=q(L,`float32`),X={...E(`rangeState`,H,!0),type:`atomic<u32>`},Z=(n,r)=>T(e,{id:`${t}-${n}`,operation:k,...r}),te=[...K.nodes,Z(`clear`,{invocationCount:U?38:2,bindings:[E(`statistics`,z,!0),E(`rangeState`,H,!0),...U?[E(`bins`,U,!0)]:[]],body:`
if (index < 2u) {
  statistics[statisticsOffset + index] = 0u;
  rangeState[rangeStateOffset + index] = 0u;
}
${U?`
if (index == 0u) {
  statistics[statisticsOffset + 2u] = 0xffffffffu;
  statistics[statisticsOffset + 3u] = 0u;
}
bins[binsOffset + index] = 0;
`:``}
`}),Z(`calibrate`,{invocationCount:b,workgroupSize:256,guardIndex:!1,bindings:[E(`forcing`,d),E(`calibrated`,A,!0),{...E(`statistics`,z,!0),type:`atomic<u32>`},...f?[E(`inputValidity`,f)]:[],...U?[{...E(`bins`,U,!0),type:`atomic<i32>`}]:[]],declarations:D+`
var<workgroup> groupExponent: atomic<u32>;
var<workgroup> groupInvalid: atomic<u32>;
${U?`
var<workgroup> groupBins: array<atomic<i32>, 38>;
var<workgroup> groupMinimumKey: atomic<u32>;
var<workgroup> groupMaximumKey: atomic<u32>;
`:``}
`,body:B(c,!!f,!!U)}),...W&&U?[Z(`mean`,{invocationCount:1,bindings:[E(`bins`,U),E(`mean`,W,!0)],declarations:D,body:O(b)})]:[],Z(`pack`,{invocationCount:x,bindings:[E(`calibrated`,A),E(`statistics`,z),E(`packed`,q(M,`float32`),!0),X],declarations:D,body:`
${S?`
let column = index % ${g}u;
let row = index / ${g}u;
let mirrorColumn = column >= ${s.width}u;
let mirrorRow = row >= ${s.height}u;
let sourceColumn = select(column, ${g-1}u - column, mirrorColumn);
let sourceRow = select(row, ${_-1}u - row, mirrorRow);
let sourceIndex = sourceRow * ${s.width}u + sourceColumn;
`:`let sourceIndex = index;`}
var sample = unpackSpectralValue(calibrated[calibratedOffset + sourceIndex]);
${C?`
let offset = spectralPackingOffset(statistics[statisticsOffset + 2u], statistics[statisticsOffset + 3u]);
sample = addSpectralValues(sample, offset);
`:``}
var value = 0.0;
if (sample.significand != 0.0) {
  let forcingExponent = i32(statistics[statisticsOffset]) - 127;
  sample.exponent += 48 - forcingExponent;
  if (sample.exponent < -126) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
  } else {
    value = bitcast<f32>(encodeSpectralValue(sample));
  }
}
${l===`dirichlet`?`value = select(value, -value, mirrorColumn != mirrorRow);`:``}
packed[packedOffset + 2u * index] = value;
packed[packedOffset + 2u * index + 1u] = 0.0;
`}),...new a({id:`${t}-forward`,input:M,output:N,width:g,height:_}).getCommandNodes(e),Z(`divide`,{invocationCount:x,workgroupSize:256,guardIndex:!1,bindings:[E(`spectrum`,J,!0),E(`divided`,Y,!0),E(`parameters`,p),E(`coefficients`,K.parameters),X],declarations:D+P+`var<workgroup> groupResponseExponent: atomic<u32>;`,body:ee(l,g,_)}),Z(`rescale`,{invocationCount:x*2,bindings:[E(`responseExponent`,J),E(`divided`,Y,!0),X],declarations:D,body:`
let exponent = bitcast<i32>(responseExponent[responseExponentOffset + index]);
let largest = i32(atomicLoad(&rangeState[rangeStateOffset + 1u])) - 512;
var value = divided[dividedOffset + index];
if (value != 0.0) {
  let scaled = exponent - largest + 48;
  if (scaled < -126) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
    value = 0.0;
  } else {
    value = bitcast<f32>(encodeSpectralValue(SpectralValue(value, scaled)));
  }
}
divided[dividedOffset + index] = value;
`}),...new a({id:`${t}-inverse`,input:L,output:R,direction:`inverse`,width:g,height:_}).getCommandNodes(e),Z(`reconstruct`,{invocationCount:b,bindings:[E(`solution`,q(R,`uint32`)),E(`candidates`,j,!0),E(`statistics`,z),E(`parameters`,p),X,...W?[E(`mean`,W)]:[]],declarations:D+P,body:`
let solutionIndex = ${S?`(index / ${s.width}u) * ${g}u + (index % ${s.width}u)`:`index`};
let solutionWord = solution[solutionOffset + 2u * solutionIndex];
var resultWord = 0u;
if (exponentBits(solutionWord) == 255u) {
  atomicOr(&rangeState[rangeStateOffset], 1u);
} else {
  let forcingExponent = i32(statistics[statisticsOffset]) - 127;
  let inverseExponent = i32(atomicLoad(&rangeState[rangeStateOffset + 1u])) - 512;
  var result = unpackSpectralValue(solutionWord);
  // Undo both power-of-two packings. GPUFFT2D inverse already divides by the transform size.
  result.exponent += forcingExponent + inverseExponent - 96;
  ${W?`
  let alphaBits = parameters[parametersOffset];
  if (!zeroAlpha(alphaBits) && validAlpha(alphaBits)) {
    ${I}
    let constant = divideSpectralValues(forcingMean, unpackSpectralValue(alphaBits));
    result = addSpectralValues(result, constant);
  }
  `:``}
  resultWord = encodeSpectralValue(result);
  if (resultWord == OVERFLOW_WORD) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
  }
}
candidates[candidatesOffset + index] = resultWord;
`}),Z(`publish`,{invocationCount:b,bindings:[E(`candidates`,j),E(`statistics`,z),E(`rangeState`,H),E(`parameters`,p),E(`values`,m,!0),E(`validity`,h,!0)],declarations:D+P,body:`
${F}
values[valuesOffset + index] = select(MISSING_WORD, candidates[candidatesOffset + index], complete);
validity[validityOffset + index] = u32(complete);
`})],{removedMean:Q,status:$}=u;if(Q||$?.invalidCount||$?.complete){let t=Q&&W;te.push(Z(`diagnostics`,{invocationCount:1,bindings:[E(`statistics`,z),E(`rangeState`,H),E(`parameters`,p),...t?[E(`mean`,t)]:[],...Q?[E(`removedMean`,e.createDataView(Q.buffer,{format:`uint32`,byteOffset:Q.byteOffset,length:1}),!0)]:[],...$?.invalidCount?[E(`reportedInvalidCount`,$.invalidCount,!0)]:[],...$?.complete?[E(`reportedComplete`,$.complete,!0)]:[]],declarations:D+P,body:`
${F}
${Q?`
let meanWord = ${t?`select(0u, mean[meanOffset + 2u], zeroAlpha(alphaBits))`:`0u`};
removedMean[removedMeanOffset] = select(MISSING_WORD, meanWord, complete);
`:``}
${$?.invalidCount?`reportedInvalidCount[reportedInvalidCountOffset] = statistics[statisticsOffset + 1u];`:``}
${$?.complete?`reportedComplete[reportedCompleteOffset] = u32(complete);`:``}
`}))}return te}function B(e,t,n){let r=new Float32Array(1),i=new Uint32Array(r.buffer),a=e=>(r[0]=e,i[0]),o=a(e.scale??1),s=a(e.offset??0),c=a(e.noDataValue??NaN),l=o!==a(1)||!!(s&2147483647),u=(c&2147483647)<2139095040;return`
if (localInvocationIndex == 0u) {
  atomicStore(&groupExponent, 0u);
  atomicStore(&groupInvalid, 0u);
  ${n?`atomicStore(&groupMinimumKey, 0xffffffffu); atomicStore(&groupMaximumKey, 0u);`:``}
}
${n?`
if (localInvocationIndex < 38u) {
  atomicStore(&groupBins[localInvocationIndex], 0);
}
`:``}
workgroupBarrier();
if (index < INVOCATION_COUNT) {
  let rawWord = forcing[forcingOffset + index];
  let magnitude = rawWord & 0x7fffffffu;
  let rawExponent = exponentBits(rawWord);
  var valid = rawExponent != 255u && (rawExponent != 0u || magnitude == 0u);
  ${t?`valid = valid && inputValidity[inputValidityOffset + index] != 0u;`:``}
  ${u?`valid = valid && ${c&2147483647?`rawWord != ${c}u`:`magnitude != 0u`};`:``}
  var calibratedWord = rawWord;
  ${l?`
  if (valid) {
    let sample = unpackSpectralValue(rawWord);
    let scale = unpackSpectralValue(${o}u);
    let offset = unpackSpectralValue(${s}u);
    let product = normalizeSpectralValue(sample.significand * scale.significand, sample.exponent + scale.exponent);
    let calibratedValue = addSpectralValues(product, offset);
    calibratedWord = encodeSpectralValue(calibratedValue);
    let calibratedExponent = exponentBits(calibratedWord);
    valid = calibratedExponent != 255u &&
      (calibratedExponent != 0u || calibratedValue.significand == 0.0);
  }
  `:``}
  calibrated[calibratedOffset + index] = select(0u, calibratedWord, valid);
  if (valid) {
    ${n?`
    let key = orderedSpectralWord(calibratedWord);
    atomicMin(&groupMinimumKey, key);
    atomicMax(&groupMaximumKey, key);
    `:``}
    let exponent = exponentBits(calibratedWord);
    if (exponent != 0u) {
      atomicMax(&groupExponent, exponent);
      ${n?`
      let shift = exponent - 1u;
      let firstDigit = shift >> 3u;
      let significand = ((1u << 23u) | (calibratedWord & FRACTION_MASK)) << (shift & 7u);
      let sign = select(1, -1, (calibratedWord & SIGN_MASK) != 0u);
      for (var digit = 0u; digit < 4u; digit++) {
        let contribution = (significand >> (8u * digit)) & 255u;
        if (contribution != 0u) {
          atomicAdd(&groupBins[firstDigit + digit], sign * i32(contribution));
        }
      }
      `:``}
    }
  } else {
    atomicAdd(&groupInvalid, 1u);
  }
}
workgroupBarrier();
if (localInvocationIndex == 0u) {
  let maximum = atomicLoad(&groupExponent);
  if (maximum != 0u) { atomicMax(&statistics[statisticsOffset], maximum); }
  let invalid = atomicLoad(&groupInvalid);
  if (invalid != 0u) { atomicAdd(&statistics[statisticsOffset + 1u], invalid); }
  ${n?`
  atomicMin(&statistics[statisticsOffset + 2u], atomicLoad(&groupMinimumKey));
  atomicMax(&statistics[statisticsOffset + 3u], atomicLoad(&groupMaximumKey));
  `:``}
}
${n?`
if (localInvocationIndex < 38u) {
  let contribution = atomicLoad(&groupBins[localInvocationIndex]);
  if (contribution != 0) { atomicAdd(&bins[binsOffset + localInvocationIndex], contribution); }
}
`:``}
`}function V(e,t){let{width:n,height:r,columnCoefficient:i,rowCoefficient:a}=e,o=1/0,s=0;for(let[e,c]of[[n,i],[r,a]]){let n=e/2-Number(t);n!==0&&(o=Math.min(o,c*Math.sin(Math.PI/e)**2),s+=c*Math.sin(Math.PI*n/e)**2)}return[s===0?0:o,s]}function ee(e,t,n){let r=e===`periodic`?`index != 0u`:e===`neumann`?`index != 0u && column != ${t/2}u && row != ${n/2}u`:`column != 0u && row != 0u`;return`
if (localInvocationIndex == 0u) { atomicStore(&groupResponseExponent, 0u); }
workgroupBarrier();
if (index < INVOCATION_COUNT) {
  let column = index % ${t}u;
  let row = index / ${t}u;
  let alphaBits = parameters[parametersOffset];
  ${e===`dirichlet`?``:`
  if (index == 0u && validAlpha(alphaBits)) {
    let alpha = bitcast<f32>(alphaBits);
    let minimumDivisor = coefficients[coefficientsOffset + 2u] + alpha;
    let maximumDivisor = coefficients[coefficientsOffset + 3u] + alpha;
    if (maximumDivisor * ${1/N} > minimumDivisor) {
      atomicOr(&rangeState[rangeStateOffset], 1u);
    }
  }
  `}
  let realWord = spectrum[spectrumOffset + 2u * index];
  let imaginaryWord = spectrum[spectrumOffset + 2u * index + 1u];
  var real = SpectralValue(0.0, 0);
  var imaginary = SpectralValue(0.0, 0);
  if (exponentBits(realWord) == 255u || exponentBits(imaginaryWord) == 255u) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
  } else if (validAlpha(alphaBits) && ${r}) {
    // Fold reflected bins identically. sin^2 avoids cancellation in the first modes.
    let columnFrequency = min(column, ${t}u - column);
    let rowFrequency = min(row, ${n}u - row);
    let columnSine = sin(3.14159265358979323846 * f32(columnFrequency) / ${t}.0);
    let rowSine = sin(3.14159265358979323846 * f32(rowFrequency) / ${n}.0);
    let eigenvalue = coefficients[coefficientsOffset] * (columnSine * columnSine) +
      coefficients[coefficientsOffset + 1u] * (rowSine * rowSine);
    let divisorWord = bitcast<u32>(eigenvalue + bitcast<f32>(alphaBits));
    let divisorExponent = exponentBits(divisorWord);
    if (divisorExponent == 0u || divisorExponent == 255u) {
      atomicOr(&rangeState[rangeStateOffset], 1u);
    } else {
      let denominator = unpackSpectralValue(divisorWord);
      real = divideSpectralValues(unpackSpectralValue(realWord), denominator);
      imaginary = divideSpectralValues(unpackSpectralValue(imaginaryWord), denominator);
      let bias = 512;
      atomicMax(&groupResponseExponent, max(
        select(0u, u32(real.exponent + bias), real.significand != 0.0),
        select(0u, u32(imaginary.exponent + bias), imaginary.significand != 0.0)
      ));
    }
  }
  spectrum[spectrumOffset + 2u * index] = bitcast<u32>(real.exponent);
  spectrum[spectrumOffset + 2u * index + 1u] = bitcast<u32>(imaginary.exponent);
  divided[dividedOffset + 2u * index] = real.significand;
  divided[dividedOffset + 2u * index + 1u] = imaginary.significand;
}
workgroupBarrier();
if (localInvocationIndex == 0u) {
  let maximum = atomicLoad(&groupResponseExponent);
  if (maximum != 0u) { atomicMax(&rangeState[rangeStateOffset + 1u], maximum); }
}
`}var H=r,U=r/2,W=C,G=[`invalidCount`,`complete`],K=class{id;estimatedCommandNodeCount;props;transform;constructor(n){let r=s(n,[`id`,`grid`,`cellSizeMode`,`input`,`boundary`,`parameters`,`output`]),a=r.id??`raster-spectral-poisson`;this.id=a,e(a,r.boundary===`periodic`||r.boundary===`neumann`||r.boundary===`dirichlet`,`boundary must be 'periodic', 'neumann' or 'dirichlet'`),e(a,(r.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be 'uniform' (constant planar affine spacing)`),e(a,r.grid!=null,`grid must supply raster metadata`);let o=s(r.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(a,Array.isArray(o.affine),`grid.affine must be six finite values`);let l=y(o);x(a,l.coordinateReferenceSystem);let u=r.boundary!==`periodic`,b=u?U:H,S=u?i/2:i;c(a,`grid.width`,l.width,S,b),c(a,`grid.height`,l.height,S,b);let C=v(a,l);_(a,l);let[w,T,,E,D]=l.affine,O=u?2:1,k=l.width*O,A=l.height*O;this.transform={width:k,height:A,columnCoefficient:J(a,`column`,Math.hypot(w,E),k),rowCoefficient:J(a,`row`,Math.hypot(T,D),A)},e(a,r.input!=null,`input must supply a float32 buffer band`);let j=s(r.input,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);e(a,j.storage!=null,`input.storage must supply a buffer`);let M=s(j.storage,[`kind`,`values`]),N={...j,storage:M};e(a,N.format===`float32`,`input.format must be 'float32'`),e(a,M.kind===`buffer`,`input.storage.kind must be 'buffer'`),e(a,!!N.id,`input.id must be a nonempty band identifier`),g(a,`input.scale`,N.scale??1),g(a,`input.offset`,N.offset??0),N.noDataValue!==void 0&&!Number.isNaN(N.noDataValue)&&g(a,`input.noDataValue`,N.noDataValue),e(a,r.output!=null,`output must supply values and validity views`);let P=s(r.output,[`values`,`validity`,`removedMean`,`status`]),F=P.status??{};d(a,F,G,()=>`output.status accepts only invalidCount and complete`);let I=s(F,G),R={...P,status:I},z={"input.storage.values":N.storage.values,"input.validity":N.validity,parameters:r.parameters},B={"output.values":R.values,"output.validity":R.validity,"output.removedMean":R.removedMean,"output.status.invalidCount":I.invalidCount,"output.status.complete":I.complete};Y(a,`input.storage.values`,N.storage.values,`float32`,C),N.validity&&Y(a,`input.validity`,N.validity,`uint32`,C),Y(a,`parameters`,r.parameters,`float32`,1),Y(a,`output.values`,R.values,`float32`,C),Y(a,`output.validity`,R.validity,`uint32`,C);for(let[e,t]of Object.entries({"output.status.invalidCount":I.invalidCount,"output.status.complete":I.complete}))t&&(p(t,[`uint32`],`${a} ${e}`,a),f(a,e,t,1));R.removedMean&&(p(R.removedMean,[`float32`],`${a} output.removedMean`,a),f(a,`output.removedMean`,R.removedMean,1)),h(a,B,z);let V=Object.entries(B);V.forEach(([e,t],n)=>h(a,{[e]:t},Object.fromEntries(V.slice(n+1)))),this.props={...r,grid:l,input:N,output:R},this.estimatedCommandNodeCount=L(r.boundary,R)+2*t(k,A).dispatchCountPerEncode,m(a,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:r,props:i,transform:a}=this,{width:o,height:s}=a,c=[i.input.storage.values,i.input.validity,i.parameters,i.output.values,i.output.validity,i.output.removedMean,i.output.status?.invalidCount,i.output.status?.complete];u(r,t,c);let{limits:d}=t.device;l(t.device,r,`grid complex scratch`,o*s*Float32Array.BYTES_PER_ELEMENT*2,`reduce grid.width or grid.height`);let f=n(t.device,{width:o,height:s});e(r,f.supported,`grid.width and grid.height must fit device FFT limits: ${f.reason}`);let p=R(i.boundary,i.output);e(r,p<=d.maxStorageBuffersPerShaderStage,`output diagnostics and solver need ${p} storage bindings (device maxStorageBuffersPerShaderStage ${d.maxStorageBuffersPerShaderStage})`);let m=i.boundary===`dirichlet`?2*Uint32Array.BYTES_PER_ELEMENT:A;e(r,m<=d.maxComputeWorkgroupStorageSize,`grid reduction needs ${m} workgroup bytes (device maxComputeWorkgroupStorageSize ${d.maxComputeWorkgroupStorageSize})`),e(r,d.maxComputeWorkgroupSizeX>=256&&d.maxComputeInvocationsPerWorkgroup>=256,`grid reduction requires 256 invocations in a 1D workgroup`);let h=Math.ceil(o*s*2/256);e(r,h<=d.maxComputeWorkgroupsPerDimension**3,`grid complex response requires ${h} workgroups (device maxComputeWorkgroupsPerDimension ${d.maxComputeWorkgroupsPerDimension})`);let g=i.grid.width*i.grid.height,_=q(t,i.input.storage.values,g),v=i.input.validity&&q(t,i.input.validity,g),y=q(t,i.parameters,1),x=q(t,i.output.values,g),S=q(t,i.output.validity,g);return b(t,r,[_,v,y,x,S,i.output.removedMean,i.output.status?.invalidCount,i.output.status?.complete],{"exact mean bins":i.boundary===`dirichlet`?0:38*Int32Array.BYTES_PER_ELEMENT}),z(t,r,i,a,{forcing:_,validity:v,parameters:y,values:x,outputValidity:S})}};function q(e,t,n){return e.createDataView(t.buffer,{format:`uint32`,byteOffset:t.byteOffset,length:n})}function J(e,t,n,r){let i=2*S/Math.sin(Math.PI/r)**2,a=Math.fround(4/n**2);return g(e,`grid.affine ${t} 4 / spacing squared`,a,i,W),a}function Y(t,n,r,i,a){p(r,[i],`${t} ${n}`,t),e(t,r.length>=a,`${n} must have at least ${a} rows`)}export{H as n,A as r,K as t};