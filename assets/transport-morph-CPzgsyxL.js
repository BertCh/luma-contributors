import{n as e,r as t,t as n}from"./gpu-sinkhorn-divergence-p3eIXeLp.js";import{r}from"./analysis-validation-error-CvcPbFHS.js";import{m as i}from"./raster-band-utils-CSuUYOxG.js";import{b as a,s as o}from"./spatial-context-DmS4L1rK.js";import{d as s,n as c,r as l}from"./construction-snapshot-DoJVhTks.js";import{C as u,N as d,O as f,_ as p,j as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as _,i as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as y}from"./gpu-compaction-By9Qv3eQ.js";import{t as b}from"./gpu-reduction-3lRYdrui.js";import{t as x}from"./gpu-uint64-scan--vn3YvRq.js";import{o as S}from"./sorted-segment-sums-CXGMYNg_.js";import{n as ee}from"./uint64-wgsl-j3I60ZlC.js";import{t as te}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{d as C,s as ne,t as re,u as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{h as ie,p as T,r as ae}from"./wgsl-common-BKrfDSni.js";import{t as E}from"./binary-search-wgsl-KqEjkes6.js";import{a as D}from"./raster-grid-metadata-DO6MhI3g.js";import{t as O}from"./raster-band-CkYV6eRc.js";import{t as k}from"./gpu-raster-grid-Czdi1kaA.js";import{n as A}from"./define-run-CmSjKmXo.js";import{a as oe}from"./pointer-overlay-BrluZLp7.js";import{e_ as se}from"./entry-preview-BpX85BBF.js";var j=`GPUTransportMorph`,M=65536,ce=1048576,le=0xe8d4a51000,N=0xde0b6b3a7640000;function ue(e,t){let n=D(e,t);i(e,t);let[a,o,s,c,l,u]=t.affine.map(Math.fround),d=Math.fround(Math.abs(a*l-o*c));r(e,d>=1e-30&&Number.isFinite(d),`grid.affine must encode finite cell area of at least 1e-30 in float32`);let f=Math.abs(s)+t.width*Math.abs(a)+t.height*Math.abs(o),p=Math.abs(u)+t.width*Math.abs(c)+t.height*Math.abs(l);return r(e,Math.max(f,p)<=N,`grid.affine coordinate magnitude must be at most ${N}`),r(e,t.pixelInterpretation===`area`||t.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),n}function de(e,t){let n=j,{time:i,grid:a,massTolerance:o=1e-5}=e;r(n,Number.isFinite(i)&&i>=0&&i<=1,`time must be in [0, 1]`),r(n,o>=0&&Number.isFinite(Math.fround(o)),`massTolerance must be non-negative and finite in float32`);let s=a?8:2,c=t??new Float32Array(s);return r(n,c.length>=s,`parameter destination must hold at least ${s} float32 values`),c.set([i,o],0),a&&c.set(a.affine,2),c}var fe=`${T}
fn isMorphPosition(position: vec2<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2<f32>(${w(N)}));
}
fn isMorphMass(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  let nonnegative = (bits & 0x80000000u) == 0u || (bits & 0x7fffffffu) == 0u;
  return isFiniteValue(value) && nonnegative &&
    value <= ${w(le)};
}`,pe=`
fn cellIndexPosition(cell: u32) -> vec2<f32> {
  return vec2<f32>(f32(cell % GRID_WIDTH), f32(cell / GRID_WIDTH));
}`,me=`${pe}
fn worldPosition(cell: u32) -> vec2<f32> {
  let pixel = cellIndexPosition(cell) + vec2<f32>(PIXEL_CENTER);
  let column = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
  let row = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 6u]);
  let origin = vec2<f32>(parameters[parametersOffset + 4u], parameters[parametersOffset + 7u]);
  return origin + column * pixel.x + row * pixel.y;
}
fn cellArea() -> f32 {
  return abs(parameters[parametersOffset + 2u] * parameters[parametersOffset + 6u] -
    parameters[parametersOffset + 3u] * parameters[parametersOffset + 5u]);
}`,he=`
fn getMorphPosition(first: vec2<f32>, second: vec2<f32>, time: f32) -> vec2<f32> {
  // Preserve exact endpoint coordinates and suppress any rounding from a subtract/add mix.
  if (time == 0.0) { return first; }
  if (time == 1.0) { return second; }
  return (1.0 - time) * first + time * second;
}`,ge=`
fn quantileSignificand(bits: u32) -> u32 {
  let biasedExponent = (bits >> 23u) & 255u;
  return (bits & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
}
fn quantileBitExponent(bits: u32) -> i32 {
  let biasedExponent = (bits >> 23u) & 255u;
  return max(i32(biasedExponent) - 127, -126) - 23;
}`,_e=`${ee}
${ge}
struct EncodedQuantileMass {
  units: vec2<u32>,
  exact: bool,
}
fn encodeQuantileMass(value: f32, quantumExponent: i32) -> EncodedQuantileMass {
  let bits = bitcast<u32>(value);
  let shift = quantileBitExponent(bits) - quantumExponent;
  let wide = vec2<u32>(0u, quantileSignificand(bits));
  if (shift >= 0) {
    return EncodedQuantileMass(shiftLeftUint64(wide, u32(shift)), true);
  }
  let droppedBits = u32(-shift);
  let units = shiftRightUint64(wide, droppedBits);
  return EncodedQuantileMass(units, all(shiftLeftUint64(units, droppedBits) == wide));
}`,ve=`${ee}
${E(`sourceEnds`,`u64`)}
${E(`targetEnds`,`u64`)}
fn sourceEnd(row: u32) -> vec2<u32> {
  return vec2<u32>(sourceEnds[sourceEndsOffset + 2u * row + 1u], sourceEnds[sourceEndsOffset + 2u * row]);
}
fn targetEnd(row: u32) -> vec2<u32> {
  return vec2<u32>(targetEnds[targetEndsOffset + 2u * row + 1u], targetEnds[targetEndsOffset + 2u * row]);
}
fn sourceStart(row: u32) -> vec2<u32> {
  if (row == 0u) { return vec2<u32>(0u); }
  return sourceEnd(row - 1u);
}
fn targetStart(row: u32) -> vec2<u32> {
  if (row == 0u) { return vec2<u32>(0u); }
  return targetEnd(row - 1u);
}
fn writeQuantilePair(slot: u32, sourceRow: u32, targetRow: u32, start: vec2<u32>) {
  let sourceFinish = sourceEnd(sourceRow);
  let targetFinish = targetEnd(targetRow);
  let finish = select(targetFinish, sourceFinish, isLessUint64(sourceFinish, targetFinish));
  if (isLessUint64(start, finish)) {
    let units = subtractUint64(finish, start);
    let exponent = quantum[quantumOffset];
    // The integer interval is positive. Reject it explicitly if publishing or using it in a
    // float32 reduction could flush it to zero. The largest shift is 23 at exponent -149.
    if (exponent < -126 && isLessUint64(units, vec2<u32>(0u, 1u << u32(-126 - exponent)))) {
      atomicAdd(&invalid[invalidOffset], 1u);
      return;
    }
    let normalExponent = max(exponent, -126);
    let mass = ldexp(ldexp(uint64ToFloat(units), exponent - normalExponent), normalExponent);
    pairMass[pairMassOffset + slot] = mass;
    sourceKeys[sourceKeysOffset + slot] = sourceRow;
    targetKeys[targetKeysOffset + slot] = targetRow;
  }
}
`,ye=`
  pairMass[pairMassOffset + index] = 0.0;
  sourceKeys[sourceKeysOffset + index] = 0xffffffffu;
  targetKeys[targetKeysOffset + index] = 0xffffffffu;
  if (quantileChecks[quantileChecksOffset] == 0u) { return; }
  if (index < SOURCE_COUNT) {
    let start = sourceStart(index);
    if (all(start == sourceEnd(index))) { return; }
    let targetRow = upperBoundTargetEnds(0u, TARGET_COUNT, start);
    if (targetRow < TARGET_COUNT) {
      writeQuantilePair(index, index, targetRow, start);
    }
  } else {
    // Target row zero starts at zero and is either empty or tied with the first source event.
    let targetRow = index - SOURCE_COUNT + 1u;
    let start = targetStart(targetRow);
    if (all(start == targetEnd(targetRow))) { return; }
    let sourceRow = upperBoundSourceEnds(0u, SOURCE_COUNT, start);
    if (sourceRow < SOURCE_COUNT && any(sourceStart(sourceRow) != start)) {
      writeQuantilePair(index, sourceRow, targetRow, start);
    }
  }`,be=`
  let pairIndex = index / 4u;
  let corner = index % 4u;
  let mass = pairMass[pairMassOffset + pairIndex];
  depositionKeys[depositionKeysOffset + index] = 0xffffffffu;
  depositionMass[depositionMassOffset + index] = 0.0;
  if (mass == 0.0) { return; }
  let first = cellIndexPosition(sourceKeys[sourceKeysOffset + pairIndex]);
  let second = cellIndexPosition(targetKeys[targetKeysOffset + pairIndex]);
  let last = vec2<f32>(f32(GRID_WIDTH - 1u), f32(GRID_HEIGHT - 1u));
  let position = clamp(getMorphPosition(first, second, parameters[parametersOffset]), vec2<f32>(0.0), last);
  let lower = floor(position);
  let fraction = position - lower;
  let usesUpper = vec2<bool>((corner & 1u) != 0u, (corner & 2u) != 0u);
  let pixel = min(vec2<u32>(lower) + select(vec2<u32>(0u), vec2<u32>(1u), usesUpper), vec2<u32>(last));
  let weight = select(vec2<f32>(1.0) - fraction, fraction, usesUpper);
  let contribution = mass * (weight.x * weight.y);
  if (contribution > 0.0) {
    depositionKeys[depositionKeysOffset + index] = pixel.y * GRID_WIDTH + pixel.x;
    depositionMass[depositionMassOffset + index] = contribution;
  }`,P=(e,t)=>C(e,t),F=(e,t)=>C(e,t,`read_write`);function I(t,n){let{id:r,sourceCount:i,targetCount:a,maximumPairCount:o,output:c}=n,{input:l,parameters:u}=n.props,d=l.kind===`sinkhorn-grid`?l:void 0,f=l.kind===`points`?l:void 0,p=f?.plan.kind===`quantile`,m=f?.plan.kind===`dense`,h=c.status,g=[],_=(e,n)=>s(t,`${r}-${e}`,`float32`,n),v=(e,n)=>s(t,`${r}-${e}`,`uint32`,n),E=(e,n)=>{g.push(ne(t,{...n,id:`${r}-${e}`,operation:j,variant:e}))},D=(e,n)=>{let i=_(e,1);return g.push(...new b({id:`${r}-${e}`,input:n,output:i,operation:`sum`}).getCommandNodes(t)),i},O=v(`invalid`,1),k=C(`invalid`,O,`atomic`),A=v(`frame-valid`,1);g.push(re(t,{id:`${r}-clear-invalid`,operation:j,view:O,type:`u32`,value:`0u`}));let oe=d?.grid.affine.map((e,t)=>`bitcast<u32>(parameters[parametersOffset + ${t+2}u]) == ${new Uint32Array(Float32Array.of(e).buffer)[0]}u`).join(` && `),se=d&&[Math.hypot(d.grid.affine[0],d.grid.affine[3]),Math.hypot(d.grid.affine[1],d.grid.affine[4])].map((e,t)=>`metricMatches(sinkhornParameters[sinkhornParametersOffset + ${t}u], ${new Uint32Array(Float32Array.of(e).buffer)[0]}u)`).join(` && `);E(`validate-frame`,{invocationCount:1,bindings:[P(`parameters`,u),F(`frameValid`,A),...d?[P(`epsilon`,d.epsilon),P(`sinkhornParameters`,d.sinkhornParameters)]:[]],declarations:`${T}${d?`
fn metricMatches(value: f32, expected: u32) -> bool {
  let bits = bitcast<u32>(value);
  // Positive float32 bit patterns are ordered. Allow four ULPs for packing rotated axes.
  return bits > 0u && bits < 0x7f800000u && max(bits, expected) - min(bits, expected) <= 4u;
}`:``}`,body:`let time = parameters[parametersOffset];
  let tolerance = parameters[parametersOffset + 1u];
  let valid = isFiniteValue(time) && time >= 0.0 && time <= 1.0 &&
    isFiniteValue(tolerance) && tolerance >= 0.0${d?` && isFiniteValue(epsilon[epsilonOffset]) && epsilon[epsilonOffset] > 0.0 &&
    ${se} && ${oe}`:``};
  frameValid[frameValidOffset] = u32(valid);`});let M=(e,t)=>{let n=_(`${e}-mass`,t.mass.length),r=m?v(`${e}-accepted`,t.mass.length):void 0;return E(`prepare-${e}-points`,{invocationCount:t.mass.length,bindings:[P(`inputPositions`,t.positions),P(`inputMass`,t.mass),F(`preparedMass`,n),k,...r?[F(`accepted`,r)]:[]],declarations:fe,body:`let coordinates = vec2<f32>(inputPositions[inputPositionsOffset + 2u * index],
    inputPositions[inputPositionsOffset + 2u * index + 1u]);
  let mass = inputMass[inputMassOffset + index];
  var valid = isMorphPosition(coordinates) && isMorphMass(mass);
  ${p?`let massBits = bitcast<u32>(mass) & 0x7fffffffu;
  valid = valid && coordinates.y == 0.0 && (massBits == 0u || massBits >= 0x00800000u);
  if (index > 0u) {
    let previous = inputPositions[inputPositionsOffset + 2u * (index - 1u)];
    if (isFiniteValue(previous) && previous > coordinates.x) { valid = false; }
  }`:``}
  if (!valid) { atomicAdd(&invalid[invalidOffset], 1u); }
  ${r?`accepted[acceptedOffset + index] = u32(valid);`:``}
  preparedMass[preparedMassOffset + index] = select(0.0, mass, valid);`}),{mass:n,accepted:r}},ce=(t,n,r)=>{let i=_(`${t}-mass`,r),a=_(`${t}-logarithms`,r),o=n.noDataValue===void 0?void 0:Math.fround(n.noDataValue),s=o===1/0?` || bitcast<u32>(logarithm) == 0x7f800000u`:o!==void 0&&Number.isFinite(o)?` || logarithm == ${w(o)}`:``;return E(`prepare-${t}-grid`,{invocationCount:r,bindings:[P(`inputLogarithms`,n.storage.values),...n.validity?[P(`inputValidity`,n.validity)]:[],F(`preparedMass`,i),F(`preparedLogarithms`,a),k],declarations:`${T}
${ie}
const MASKED_LOG: f32 = ${w(e)};`,body:`let logarithm = inputLogarithms[inputLogarithmsOffset + index];
  let unusable = isNanValue(logarithm) || logarithm <= MASKED_LOG / 2.0${s}${n.validity?` || inputValidity[inputValidityOffset + index] == 0u`:``};
  preparedMass[preparedMassOffset + index] = 0.0;
  preparedLogarithms[preparedLogarithmsOffset + index] = MASKED_LOG;
  if (unusable) { return; }
  if (!isFiniteValue(logarithm) || logarithm > 0.0) {
    atomicAdd(&invalid[invalidOffset], 1u);
    return;
  }
  preparedMass[preparedMassOffset + index] = exp(logarithm);
  preparedLogarithms[preparedLogarithmsOffset + index] = logarithm;`}),{mass:i,logarithms:a}},le=d&&ce(`source`,d.source,i),N=d&&ce(`target`,d.target,a),ue=f&&M(`source`,f.source),de=f&&M(`target`,f.target),I=ue?.mass??le.mass,L=de?.mass??N.mass,R=v(`source-keys`,o),z=v(`target-keys`,o),B=_(`pair-mass`,o),V=`const TARGET_COUNT: u32 = ${a}u;`,H=d?`const GRID_WIDTH: u32 = ${d.grid.width}u;`:``,U=d?`${H}
const GRID_HEIGHT: u32 = ${d.grid.height}u;
const PIXEL_CENTER: f32 = ${d.grid.pixelInterpretation===`area`?`0.5`:`0.0`};
${me}`:``,W=p?v(`quantile-checks`,2):void 0;if(W){let e=[I,L].map((e,n)=>{let i=_(`maximum-mass-${n}`,1);return g.push(...new b({id:`${r}-maximum-mass-${n}`,input:e,output:i,operation:`max`}).getCommandNodes(t)),i}),n=[I,L].map((e,n)=>{let i=s(t,`${r}-mass-bit-exponents-${n}`,`sint32`,e.length);E(`quantile-mass-bits-${n}`,{invocationCount:e.length,bindings:[P(`massValues`,e),F(`required`,i)],declarations:ge,body:`let bits = bitcast<u32>(massValues[massValuesOffset + index]);
  let significand = quantileSignificand(bits);
  required[requiredOffset + index] = select(149, quantileBitExponent(bits) +
    i32(countTrailingZeros(significand)), significand != 0u);`});let a=s(t,`${r}-minimum-mass-bit-${n}`,`sint32`,1);return g.push(...new b({id:`${r}-minimum-mass-bit-${n}`,input:i,output:a,operation:`min`}).getCommandNodes(t)),a}),c=s(t,`${r}-quantum-exponent`,`sint32`,1);E(`quantile-quantum`,{invocationCount:1,bindings:[P(`sourceMaximum`,e[0]),P(`targetMaximum`,e[1]),P(`sourceMinimumBit`,n[0]),P(`targetMinimumBit`,n[1]),F(`quantum`,c)],body:`let maximum = max(sourceMaximum[sourceMaximumOffset], targetMaximum[targetMaximumOffset]);
  let biasedExponent = (bitcast<u32>(maximum) >> 23u) & 255u;
  let required = min(sourceMinimumBit[sourceMinimumBitOffset], targetMinimumBit[targetMinimumBitOffset]);
  // Preserve every occupied bit that fits per row. Check actual prefix sums for carry below
  // rather than reserving bits for the hypothetical case of every row carrying the maximum.
  quantum[quantumOffset] = max(required, max(i32(biasedExponent) - 127, -126) - 63);`});let l=v(`quantile-prefix-overflow`,1);g.push(re(t,{id:`${r}-clear-quantile-prefix-overflow`,operation:j,view:l,type:`u32`,value:`0u`}));let u=(e,n)=>{let i=n.length,a=v(`${e}-encoded-low`,i),o=v(`${e}-encoded-high`,i);E(`encode-${e}-quantiles`,{invocationCount:i,bindings:[P(`massValues`,n),P(`quantum`,c),F(`encodedLow`,a),F(`encodedHigh`,o),k],declarations:_e,body:`let value = massValues[massValuesOffset + index];
  let exponent = quantum[quantumOffset];
  let encoded = encodeQuantileMass(value, exponent);
  if (!encoded.exact) {
    atomicAdd(&invalid[invalidOffset], 1u);
  }
  encodedLow[encodedLowOffset + index] = encoded.units.y;
  encodedHigh[encodedHighOffset + index] = encoded.units.x;`});let s=v(`${e}-prefix-low`,i),u=v(`${e}-prefix-high`,i);g.push(...new x({id:`${r}-scan-${e}`,inputLow:a,inputHigh:o,outputLow:s,outputHigh:u}).getCommandNodes(t));let d=v(`${e}-ends`,2*i);return E(`pack-${e}-quantiles`,{invocationCount:i,bindings:[P(`prefixLow`,s),P(`prefixHigh`,u),P(`encodedLow`,a),P(`encodedHigh`,o),F(`ends`,d),C(`prefixOverflow`,l,`atomic`)],declarations:ee,body:`let prefix = vec2<u32>(prefixHigh[prefixHighOffset + index], prefixLow[prefixLowOffset + index]);
  let units = vec2<u32>(encodedHigh[encodedHighOffset + index], encodedLow[encodedLowOffset + index]);
  if (isLessUint64(prefix, units)) { atomicStore(&prefixOverflow[prefixOverflowOffset], 1u); }
  ends[endsOffset + 2u * index] = prefix.y;
  ends[endsOffset + 2u * index + 1u] = prefix.x;`}),d},d=u(`source`,I),f=u(`target`,L);E(`check-quantile-totals`,{invocationCount:1,bindings:[P(`sourceEnds`,d),P(`targetEnds`,f),P(`prefixOverflow`,l),P(`frameValid`,A),F(`quantileChecks`,W),k],body:`let overflowed = prefixOverflow[prefixOverflowOffset] != 0u;
  let sourceLast = sourceEndsOffset + ${2*(i-1)}u;
  let targetLast = targetEndsOffset + ${2*(a-1)}u;
  let sameTotal = sourceEnds[sourceLast] == targetEnds[targetLast] &&
    sourceEnds[sourceLast + 1u] == targetEnds[targetLast + 1u];
  quantileChecks[quantileChecksOffset] = u32(!overflowed && frameValid[frameValidOffset] != 0u);
  quantileChecks[quantileChecksOffset + 1u] = u32(!overflowed && sameTotal);
  if (overflowed) { atomicAdd(&invalid[invalidOffset], 1u); }`}),E(`quantile-events`,{invocationCount:o,bindings:[P(`sourceEnds`,d),P(`targetEnds`,f),P(`quantum`,c),P(`quantileChecks`,W),F(`sourceKeys`,R),F(`targetKeys`,z),F(`pairMass`,B),k],declarations:`${V}
const SOURCE_COUNT: u32 = ${i}u;
${ve}`,body:ye})}else if(f?.plan.kind===`dense`)E(`dense-coupling`,{invocationCount:o,bindings:[P(`planValues`,f.plan.values),P(`sourceAccepted`,ue.accepted),P(`targetAccepted`,de.accepted),P(`frameValid`,A),F(`sourceKeys`,R),F(`targetKeys`,z),F(`pairMass`,B),k],declarations:`${V}\n${fe}`,body:`let sourceRow = index / TARGET_COUNT;
  let targetRow = index % TARGET_COUNT;
  let mass = planValues[planValuesOffset + index];
  let validMass = isMorphMass(mass);
  if (!validMass) { atomicAdd(&invalid[invalidOffset], 1u); }
  let retained = frameValid[frameValidOffset] != 0u && validMass && mass > 0.0 &&
    sourceAccepted[sourceAcceptedOffset + sourceRow] != 0u &&
    targetAccepted[targetAcceptedOffset + targetRow] != 0u;
  sourceKeys[sourceKeysOffset + index] = select(0xffffffffu, sourceRow, retained);
  targetKeys[targetKeysOffset + index] = select(0xffffffffu, targetRow, retained);
  pairMass[pairMassOffset + index] = select(0.0, mass, retained);`});else if(d){let t=_(`reconstructed-coupling`,o);E(`sinkhorn-coupling`,{invocationCount:o,bindings:[P(`sourceLogarithms`,le.logarithms),P(`targetLogarithms`,N.logarithms),P(`sourcePotential`,d.sourcePotential),P(`targetPotential`,d.targetPotential),P(`epsilon`,d.epsilon),P(`sinkhornParameters`,d.sinkhornParameters),P(`frameValid`,A),F(`candidates`,t)],declarations:`${V}\n${H}
${pe}
${ae}
${T}
${te}
const RADIUS: u32 = ${d.transportRadius??0}u;
const MASKED_LIMIT: f32 = ${w(e/2)};`,body:`let sourceRow = index / TARGET_COUNT;
  let targetRow = index % TARGET_COUNT;
  candidates[candidatesOffset + index] = 0.0;
  if (frameValid[frameValidOffset] == 0u) { return; }
  let sourceLog = sourceLogarithms[sourceLogarithmsOffset + sourceRow];
  let targetLog = targetLogarithms[targetLogarithmsOffset + targetRow];
  let distanceInCells = cellIndexPosition(sourceRow) - cellIndexPosition(targetRow);
  if (sourceLog <= MASKED_LIMIT || targetLog <= MASKED_LIMIT ||
    any(abs(distanceInCells) > vec2<f32>(f32(RADIUS)))) { return; }
  let first = sourcePotential[sourcePotentialOffset + sourceRow];
  let second = targetPotential[targetPotentialOffset + targetRow];
  if (!isFiniteValue(first) || !isFiniteValue(second)) {
    candidates[candidatesOffset + index] = getNaN();
    return;
  }
  let regularization = epsilon[epsilonOffset];
  let cellSize = vec2<f32>(sinkhornParameters[sinkhornParametersOffset],
    sinkhornParameters[sinkhornParametersOffset + 1u]);
  let metricDelta = distanceInCells * cellSize;
  let axisCost = metricDelta * metricDelta;
  let cost = axisCost.x + axisCost.y;
  let potentialSum = first + second;
  let correction = getAdditionRoundingError(first, second, potentialSum) -
    getAdditionRoundingError(axisCost.x, axisCost.y, cost);
  let potentialResidual = (potentialSum - cost) + correction;
  let logWeight = potentialResidual / regularization + (sourceLog + targetLog);
  if (!isFiniteValue(logWeight) || logWeight > 0.6931472) {
    candidates[candidatesOffset + index] = getNaN();
    return;
  }
  candidates[candidatesOffset + index] = exp(logWeight);`}),E(`accept-sinkhorn-coupling`,{invocationCount:o,bindings:[P(`candidates`,t),F(`sourceKeys`,R),F(`targetKeys`,z),F(`pairMass`,B),k],declarations:`${V}\n${T}`,body:`let mass = candidates[candidatesOffset + index];
  let valid = isFiniteValue(mass) && mass >= 0.0 && mass <= 2.0;
  if (!valid) { atomicAdd(&invalid[invalidOffset], 1u); }
  let retained = valid && mass > 0.0;
  sourceKeys[sourceKeysOffset + index] = select(0xffffffffu, index / TARGET_COUNT, retained);
  targetKeys[targetKeysOffset + index] = select(0xffffffffu, index % TARGET_COUNT, retained);
  pairMass[pairMassOffset + index] = select(0.0, mass, retained);`})}let G=_(`first-moment`,o),K=_(`second-moment`,o),q=v(`atom-flags`,o),xe=v(`atom-indices`,o),J=_(`row-mass`,i),Se=_(`column-mass`,a);g.push(...S(t,{id:`${r}-source-marginal`,operation:j,segmentCount:i,segmentKeys:R,sumContributions:B,sums:J}),...S(t,{id:`${r}-target-marginal`,operation:j,segmentCount:a,segmentKeys:z,sumContributions:B,sums:Se}));let Ce=d?`worldPosition(targetRow)`:`vec2<f32>(targetPositions[targetPositionsOffset + 2u * targetRow],
      targetPositions[targetPositionsOffset + 2u * targetRow + 1u])`;E(`atom-moments`,{invocationCount:o,bindings:[P(`pairMass`,B),P(`targetKeys`,z),P(`sourceKeys`,R),P(`rowMass`,J),...d?[P(`parameters`,u)]:[P(`targetPositions`,f.target.positions)],F(`firstMoment`,G),F(`secondMoment`,K)],declarations:d?U:void 0,body:`let mass = pairMass[pairMassOffset + index];
  var moment = vec2<f32>(0.0);
  if (mass > 0.0) {
    let sourceRow = sourceKeys[sourceKeysOffset + index];
    let targetRow = targetKeys[targetKeysOffset + index];
    let total = rowMass[rowMassOffset + sourceRow];
    // Normalize before multiplication to keep small but positive rows from underflowing.
    if (total > 0.0) { moment = (mass / total) * ${Ce}; }
  }
  firstMoment[firstMomentOffset + index] = moment.x;
  secondMoment[secondMomentOffset + index] = moment.y;`});let we=_(`row-first-moment`,i),Te=_(`row-second-moment`,i);g.push(...S(t,{id:`${r}-barycentric-moments`,operation:j,segmentCount:i,segmentKeys:R,reductions:[{name:`first-moment`,contributions:G,output:we},{name:`second-moment`,contributions:K,output:Te}]})),E(`atom-selection`,{invocationCount:o,bindings:[P(`pairMass`,B),F(`flags`,q),F(`atomIndices`,xe)],body:`flags[flagsOffset + index] = u32(pairMass[pairMassOffset + index] > 0.0);
  atomIndices[atomIndicesOffset + index] = index;`});let Ee=v(`compact-atom-indices`,o),Y=v(`required`,1);g.push(...new y({id:`${r}-compact-atoms`,input:xe,flags:q,output:Ee,count:Y}).getCommandNodes(t));let X=c.mass.length;E(`publish-counts`,{invocationCount:1,bindings:[P(`required`,Y),F(`count`,h.count),F(`requiredCount`,h.requiredCount),F(`overflow`,h.overflow)],declarations:`override CAPACITY: u32;`,constants:{CAPACITY:X},body:`let total = required[requiredOffset];
  count[countOffset] = min(total, CAPACITY);
  requiredCount[requiredCountOffset] = total;
  overflow[overflowOffset] = u32(total > CAPACITY);`}),E(`publish-atom-rows`,{invocationCount:X,bindings:[P(`compacted`,Ee),P(`required`,Y),P(`sourceKeys`,R),P(`targetKeys`,z),F(`sourceRows`,c.sourceRows),F(`targetRows`,c.targetRows)],body:`if (index >= required[requiredOffset]) { return; }
  let slot = compacted[compactedOffset + index];
  sourceRows[sourceRowsOffset + index] = sourceKeys[sourceKeysOffset + slot];
  targetRows[targetRowsOffset + index] = targetKeys[targetKeysOffset + slot];`});let De=d?`worldPosition(sourceRow)`:`vec2<f32>(sourcePositions[sourcePositionsOffset + 2u * sourceRow],
    sourcePositions[sourcePositionsOffset + 2u * sourceRow + 1u])`;E(`publish-atom-mass`,{invocationCount:X,bindings:[P(`compacted`,Ee),P(`required`,Y),P(`pairMass`,B),F(`atomMass`,c.mass)],body:`if (index >= required[requiredOffset]) { return; }
  atomMass[atomMassOffset + index] = pairMass[pairMassOffset + compacted[compactedOffset + index]];`}),E(`publish-atom-positions`,{invocationCount:X,bindings:[P(`compacted`,Ee),P(`required`,Y),P(`sourceKeys`,R),P(`targetKeys`,z),P(`parameters`,u),...f?[P(`sourcePositions`,f.source.positions),P(`targetPositions`,f.target.positions)]:[],F(`positions`,c.positions)],declarations:`${he}\n${d?U:``}`,body:`if (index >= required[requiredOffset]) { return; }
  let slot = compacted[compactedOffset + index];
  let sourceRow = sourceKeys[sourceKeysOffset + slot];
  let targetRow = targetKeys[targetKeysOffset + slot];
  let position = getMorphPosition(${De}, ${Ce}, parameters[parametersOffset]);
  positions[positionsOffset + 2u * index] = position.x;
  positions[positionsOffset + 2u * index + 1u] = position.y;`}),E(`publish-barycentric-map`,{invocationCount:i,bindings:[P(`rowMass`,J),P(`rowFirstMoment`,we),P(`rowSecondMoment`,Te),P(`parameters`,u),...f?[P(`sourcePositions`,f.source.positions)]:[],F(`barycentric`,c.barycentricPositions),F(`projected`,c.projectedPositions),F(`validity`,c.validity)],declarations:`${ae}\n${he}\n${d?U:``}`,body:`let mass = rowMass[rowMassOffset + index];
  let sourceRow = index;
  var mean = vec2<f32>(getNaN());
  var position = mean;
  if (mass > 0.0) {
    mean = vec2<f32>(rowFirstMoment[rowFirstMomentOffset + index],
      rowSecondMoment[rowSecondMomentOffset + index]);
    position = getMorphPosition(${De}, mean, parameters[parametersOffset]);
  }
  barycentric[barycentricOffset + 2u * index] = mean.x;
  barycentric[barycentricOffset + 2u * index + 1u] = mean.y;
  projected[projectedOffset + 2u * index] = position.x;
  projected[projectedOffset + 2u * index + 1u] = position.y;
  validity[validityOffset + index] = u32(mass > 0.0);`});let Oe=(e,t,n,r)=>{let i=_(`${e}-error-by-row`,t.length),a=_(`${e}-bound-by-row`,t.length),o=r-1,s=(o+(p&&o>0?2:0))*2**-23;return E(`${e}-error-by-row`,{invocationCount:t.length,bindings:[P(`actual`,t),P(`expected`,n),F(`errors`,i),F(`bounds`,a)],body:`let mass = actual[actualOffset + index];
  let observed = abs(mass - expected[expectedOffset + index]);
  errors[errorsOffset + index] = observed;
  bounds[boundsOffset + index] = observed * 1.00000024 +
    mass * ${w(s)};`}),{observed:D(`${e}-error`,i),bound:D(`${e}-error-bound`,a),absoluteSlack:(r+4)*t.length*2**-124,toleranceScale:1-(t.length+4)*2**-22}},Z=Oe(`source`,J,I,a),Q=Oe(`target`,Se,L,i),ke=v(`marginal-certified`,1);E(`certify-marginals`,{invocationCount:1,bindings:[P(`parameters`,u),P(`sourceBound`,Z.bound),P(`targetBound`,Q.bound),F(`marginalCertified`,ke)],declarations:T,body:`let tolerance = parameters[parametersOffset + 1u];
  let first = sourceBound[sourceBoundOffset];
  let second = targetBound[targetBoundOffset];
  let firstLimit = tolerance * ${w(Z.toleranceScale)} -
    ${w(Z.absoluteSlack)};
  let secondLimit = tolerance * ${w(Q.toleranceScale)} -
    ${w(Q.absoluteSlack)};
  marginalCertified[marginalCertifiedOffset] = u32(isFiniteValue(first) && first <= firstLimit &&
    isFiniteValue(second) && second <= secondLimit);`});let Ae=D(`total-mass`,B),je=Ae;if(d){let e=v(`deposition-keys`,4*o),n=_(`deposition-mass`,4*o);E(`deposit-raster`,{invocationCount:4*o,bindings:[P(`pairMass`,B),P(`sourceKeys`,R),P(`targetKeys`,z),P(`parameters`,u),F(`depositionKeys`,e),F(`depositionMass`,n)],declarations:`${U}\n${he}`,body:be});let a=_(`deposited-cell-mass`,i);g.push(...S(t,{id:`${r}-collect-raster`,operation:j,segmentCount:i,segmentKeys:e,sumContributions:n,sums:a}));let s=_(`published-raster-cell-mass`,i);E(`publish-raster`,{invocationCount:i,bindings:[P(`cellMass`,a),P(`frameValid`,A),P(`parameters`,u),P(`totalMass`,Ae),F(`density`,c.raster.density),F(`validity`,c.raster.validity),F(`checkedMass`,s)],declarations:`${U}\n${ae}`,body:`let valid = frameValid[frameValidOffset] != 0u && totalMass[totalMassOffset] > 0.0;
  var value = getNaN();
  var integrated = 0.0;
  if (valid) {
    let area = cellArea();
    value = cellMass[cellMassOffset + index] / area;
    integrated = value * area;
  }
  density[densityOffset + index] = value;
  validity[validityOffset + index] = u32(valid);
  checkedMass[checkedMassOffset + index] = integrated;`}),je=D(`raster-integral`,s)}let Me=v(`mass-balanced`,1);E(`publish-mass-diagnostics`,{invocationCount:1,bindings:[P(`totalMass`,Ae),P(`sourceError`,Z.observed),P(`targetError`,Q.observed),P(`marginalCertified`,ke),P(`parameters`,u),...d?[P(`rasterMass`,je)]:[],F(`diagnostics`,c.massDiagnostics),F(`massBalanced`,Me)],declarations:T,body:`let transported = totalMass[totalMassOffset];
  let sourceResidual = sourceError[sourceErrorOffset];
  let targetResidual = targetError[targetErrorOffset];
  let rasterIntegral = ${d?`rasterMass[rasterMassOffset]`:`transported`};
  diagnostics[diagnosticsOffset] = transported;
  diagnostics[diagnosticsOffset + 1u] = sourceResidual;
  diagnostics[diagnosticsOffset + 2u] = targetResidual;
  diagnostics[diagnosticsOffset + 3u] = rasterIntegral;
  let tolerance = parameters[parametersOffset + 1u];
  let balanced = marginalCertified[marginalCertifiedOffset] != 0u &&
    isFiniteValue(transported) && transported > 0.0 &&
    isFiniteValue(sourceResidual) && sourceResidual <= tolerance &&
    isFiniteValue(targetResidual) && targetResidual <= tolerance${d?` &&
    isFiniteValue(rasterIntegral) && abs(rasterIntegral - transported) <= tolerance &&
    abs(transported - 1.0) <= tolerance`:``};
  massBalanced[massBalancedOffset] = u32(balanced);`});let Ne=f?.plan.kind===`dense`?f.plan.complete:d?.converged,$=d?.invalidCount,Pe=f?.plan.kind===`dense`?f.plan.approximation:void 0;return E(`publish-input-status`,{invocationCount:1,bindings:[P(`localInvalid`,O),F(`invalidCount`,h.invalidCount),F(`approximation`,h.approximation),...$?[P(`upstreamInvalid`,$)]:[],...Pe?[P(`upstreamApproximation`,Pe)]:[]],body:`let local = localInvalid[localInvalidOffset];
  invalidCount[invalidCountOffset] = local${$?` + min(0xffffffffu - local, upstreamInvalid[upstreamInvalidOffset])`:``};
  approximation[approximationOffset] = ${d?`1u`:Pe?`u32(upstreamApproximation[upstreamApproximationOffset] != 0u)`:`0u`};`}),E(`publish-completeness`,{invocationCount:1,bindings:[P(`massBalanced`,Me),P(`localInvalid`,O),P(`required`,Y),P(`frameValid`,A),F(`complete`,h.complete),...$?[P(`upstreamInvalid`,$)]:[],...Ne?[P(`upstreamComplete`,Ne)]:[],...W?[P(`quantileChecks`,W)]:[]],declarations:`override CAPACITY: u32;`,constants:{CAPACITY:X},body:`complete[completeOffset] = u32(massBalanced[massBalancedOffset] != 0u &&
    frameValid[frameValidOffset] != 0u && localInvalid[localInvalidOffset] == 0u &&
    required[requiredOffset] <= CAPACITY${$?` && upstreamInvalid[upstreamInvalidOffset] == 0u`:``}${Ne?` && upstreamComplete[upstreamCompleteOffset] == 1u`:``}${W?` && quantileChecks[quantileChecksOffset + 1u] == 1u`:``});`}),g}var L=[`count`,`requiredCount`,`overflow`,`complete`,`invalidCount`,`approximation`],R=512;function z(e,t,n){r(e,typeof n==`object`&&!!n,`${t} must be a float32 buffer band`);let i=c(n,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);return r(e,i.storage!=null&&typeof i.storage==`object`,`${t}.storage must provide a packed float32 view`),Object.freeze({...i,storage:c(i.storage,[`kind`,`values`])})}function B(e,t){r(e,typeof t==`object`&&!!t,`input.kind must be points or sinkhorn-grid`);let{kind:n}=t;if(n===`points`){let i=c(t,[`source`,`target`,`plan`]);r(e,i.source!=null&&typeof i.source==`object`,`input.source must supply positions and mass views`),r(e,i.target!=null&&typeof i.target==`object`,`input.target must supply positions and mass views`);let{plan:a}=i;r(e,typeof a==`object`&&!!a,`input.plan must supply a dense or quantile plan`);let{kind:o}=a;return r(e,o===`dense`||o===`quantile`,`input.plan.kind must be dense or quantile`),Object.freeze({kind:n,source:c(i.source,[`positions`,`mass`]),target:c(i.target,[`positions`,`mass`]),plan:Object.freeze(o===`dense`?{kind:o,...c(a,[`values`,`complete`,`approximation`])}:{kind:o})})}r(e,n===`sinkhorn-grid`,`input.kind must be points or sinkhorn-grid`);let i=c(t,[`grid`,`source`,`target`,`sourcePotential`,`targetPotential`,`epsilon`,`sinkhornParameters`,`transportRadius`,`converged`,`invalidCount`]);r(e,i.grid!=null&&typeof i.grid==`object`,`input.grid must supply dimensions and a six-value affine`);let a=c(i.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);r(e,Array.isArray(a.affine)&&a.affine.length===6,`input.grid.affine must hold six finite values`);let[o,s,l,u,d,f]=a.affine;return Object.freeze({kind:n,...i,grid:Object.freeze({...a,affine:Object.freeze([o,s,l,u,d,f]),...a.levelZeroOrigin&&{levelZeroOrigin:Object.freeze([...a.levelZeroOrigin])}}),transportRadius:i.transportRadius??Math.max(a.width,a.height)-1,source:z(e,`input.source`,i.source),target:z(e,`input.target`,i.target)})}function V(e){return{"output.positions":e.positions,"output.mass":e.mass,"output.sourceRows":e.sourceRows,"output.targetRows":e.targetRows,"output.barycentricPositions":e.barycentricPositions,"output.projectedPositions":e.projectedPositions,"output.validity":e.validity,"output.massDiagnostics":e.massDiagnostics,"output.raster.density":e.raster?.density,"output.raster.validity":e.raster?.validity,...Object.fromEntries(L.map(t=>[`output.status.${t}`,e.status[t]]))}}function H({input:e,parameters:t}){return e.kind===`points`?{parameters:t,"input.source.positions":e.source.positions,"input.source.mass":e.source.mass,"input.target.positions":e.target.positions,"input.target.mass":e.target.mass,"input.plan.values":e.plan.kind===`dense`?e.plan.values:void 0,"input.plan.complete":e.plan.kind===`dense`?e.plan.complete:void 0,"input.plan.approximation":e.plan.kind===`dense`?e.plan.approximation:void 0}:{parameters:t,"input.source.values":e.source.storage.values,"input.source.validity":e.source.validity,"input.target.values":e.target.storage.values,"input.target.validity":e.target.validity,"input.sourcePotential":e.sourcePotential,"input.targetPotential":e.targetPotential,"input.epsilon":e.epsilon,"input.sinkhornParameters":e.sinkhornParameters,"input.converged":e.converged,"input.invalidCount":e.invalidCount}}var U=class{id;props;output;spatialContext;sourceCount;targetCount;maximumPairCount;estimatedCommandNodeCount=R;constructor(e){let t=c(e,[`id`,`input`,`output`,`parameters`,`spatialContext`]),n=t.id??`GPUTransportMorph`;this.id=n;let i=B(n,t.input);r(n,t.output!=null&&typeof t.output==`object`,`output must be a caller-owned port map`);let s=c(t.output,[`positions`,`mass`,`sourceRows`,`targetRows`,`barycentricPositions`,`projectedPositions`,`validity`,`massDiagnostics`,`status`,`raster`]);r(n,s.status!=null&&typeof s.status==`object`,`output.status must supply all six status views`),r(n,s.raster===void 0||s.raster!==null&&typeof s.raster==`object`,`output.raster must provide density and validity views`);let u=l(n,s.status,L,`output.status`),_=Object.freeze({...s,status:u,raster:s.raster&&c(s.raster,[`density`,`validity`])});this.spatialContext=a(n,t.spatialContext,{...o,measure:i.kind===`sinkhorn-grid`?`area`:`distance`}),this.output=_,this.props=Object.freeze({...t,input:i,output:_,spatialContext:this.spatialContext});let y=(e,t,r,i)=>{m(t,[r],{id:n,contributor:j},e),d(n,e,t,i)};if(i.kind===`points`){let e={id:n,contributor:j};m(i.source.positions,[`float32x2`],e,`input.source.positions`),m(i.target.positions,[`float32x2`],e,`input.target.positions`),this.sourceCount=i.source.positions.length,this.targetCount=i.target.positions.length;for(let[e,t,r]of[[`source`,this.sourceCount,i.source],[`target`,this.targetCount,i.target]])p(n,`input.${e}.positions length`,t,1,M),y(`input.${e}.mass`,r.mass,`float32`,t);this.maximumPairCount=i.plan.kind===`quantile`?this.sourceCount+this.targetCount-1:this.sourceCount*this.targetCount,i.plan.kind===`dense`&&(f(n,`input.plan.values pair count`,this.maximumPairCount,ce),y(`input.plan.values`,i.plan.values,`float32`,this.maximumPairCount),i.plan.complete&&y(`input.plan.complete`,i.plan.complete,`uint32`,1),i.plan.approximation&&y(`input.plan.approximation`,i.plan.approximation,`uint32`,1))}else{let e=ue(n,i.grid);this.sourceCount=e,this.targetCount=e,this.maximumPairCount=e*e,f(n,`input.grid Cartesian pair count`,this.maximumPairCount,ce),i.transportRadius!==void 0&&p(n,`input.transportRadius`,i.transportRadius,0,M);for(let[t,a]of[[`source`,i.source],[`target`,i.target]])r(n,a.storage.kind===`buffer`&&a.format===`float32`,`input.${t} must be a float32 buffer band`),r(n,(a.scale??1)===1&&(a.offset??0)===0,`input.${t} log-mass band must have scale 1 and offset 0`),y(`input.${t}.values`,a.storage.values,`float32`,e),a.validity&&y(`input.${t}.validity`,a.validity,`uint32`,e);y(`input.sourcePotential`,i.sourcePotential,`float32`,e),y(`input.targetPotential`,i.targetPotential,`float32`,e),y(`input.epsilon`,i.epsilon,`float32`,1),m(i.sinkhornParameters,[`float32`],{id:n,contributor:j},`input.sinkhornParameters`),r(n,i.sinkhornParameters.length>=2,`input.sinkhornParameters must hold at least 2 float32 values for cell width and height`),i.converged&&y(`input.converged`,i.converged,`uint32`,1),i.invalidCount&&y(`input.invalidCount`,i.invalidCount,`uint32`,1)}m(t.parameters,[`float32`],{id:n,contributor:j},`parameters`);let b=i.kind===`sinkhorn-grid`?8:2;r(n,t.parameters.length>=b,`parameters must hold at least ${b} float32 values`);let x=_.mass?.length??0;p(n,`output.mass length`,x,1,this.maximumPairCount),y(`output.mass`,_.mass,`float32`,x),y(`output.positions`,_.positions,`float32x2`,x),y(`output.sourceRows`,_.sourceRows,`uint32`,x),y(`output.targetRows`,_.targetRows,`uint32`,x),y(`output.barycentricPositions`,_.barycentricPositions,`float32x2`,this.sourceCount),y(`output.projectedPositions`,_.projectedPositions,`float32x2`,this.sourceCount),y(`output.validity`,_.validity,`uint32`,this.sourceCount),y(`output.massDiagnostics`,_.massDiagnostics,`float32x4`,1);for(let e of L)y(`output.status.${e}`,_.status[e],`uint32`,1);i.kind===`sinkhorn-grid`?(r(n,_.raster!==void 0,`output.raster is required for sinkhorn-grid`),y(`output.raster.density`,_.raster.density,`float32`,this.sourceCount),y(`output.raster.validity`,_.raster.validity,`uint32`,this.sourceCount)):r(n,!_.raster,`output.raster requires sinkhorn-grid input`),g(n,V(_),H(this.props)),v(n,V(_),{strictAlignedBindings:!0}),h(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,maximumPairCount:r}=this;_(e,t,{...H(n),...V(this.output)});let i=n.input.kind===`sinkhorn-grid`?4*r:Math.max(r,2*this.sourceCount,2*this.targetCount,4);return u(e.device,t,`pair scratch`,i*4,`reduce the support size`),f(t,`pair scratch byteLength`,i*4,e.device.limits.maxBufferSize),I(e,this)}},W=12,G=8,K=96,q=k({width:W,height:G,origin:[0,G]}),xe=oe(se,{kind:`time`,hint:`scrub transport time`,x:`time`}),J=A({parameters:se,caption:`Synthetic unit mass moves from the left pair of cells to the right. Higher epsilon sends more mass along the diagonals.`,createInputs:({world:e})=>{let t=new Float32Array(K),n=new Float32Array(K),r=[];for(let i of[1,6]){t[i*W+2]=.5,n[i*W+9]=.5;for(let t of[2,9])r.push((t+.5)/W*e.width,1-(i+.5)/G)}return{source:t,destination:n,landmarks:Float32Array.from(r)}},build(e,r){let i=e.allocate(`solver-parameters`,`float32`,6),a=e.allocate(`morph-parameters`,`float32`,8),o={sourceLogMass:e.allocate(`source-log-mass`,`float32`,K).view,targetLogMass:e.allocate(`target-log-mass`,`float32`,K).view,sourcePotential:e.allocate(`source-potential`,`float32`,K).view,targetPotential:e.allocate(`target-potential`,`float32`,K).view,epsilon:e.allocate(`live-epsilon`,`float32`,1).view},s=e.allocate(`converged`,`uint32`,1).view,c=e.allocate(`solver-invalid-count`,`uint32`,1).view,l=new n({grid:q,source:e.upload(`source-mass`,`float32`,r.source).view,target:e.upload(`target-mass`,`float32`,r.destination).view,parameters:i.view,maximumIterations:12,output:{divergence:e.allocate(`divergence`,`float32`,1).view,status:{converged:s,invalidCount:c},crossPlan:o}});e.graph.add(l);let u=e.allocate(`density`,`float32`,K),d=e.allocate(`mass-diagnostics`,`float32x4`,1),f=e.allocate(`complete`,`uint32`,1);return e.graph.add(new U({input:{kind:`sinkhorn-grid`,grid:q,source:O(o.sourceLogMass,q),target:O(o.targetLogMass,q),sourcePotential:o.sourcePotential,targetPotential:o.targetPotential,epsilon:o.epsilon,sinkhornParameters:i.view,transportRadius:l.transportRadius,converged:s,invalidCount:c},parameters:a.view,output:{positions:e.allocate(`atom-positions`,`float32x2`,4).view,mass:e.allocate(`atom-mass`,`float32`,4).view,sourceRows:e.allocate(`source-rows`,`uint32`,4).view,targetRows:e.allocate(`target-rows`,`uint32`,4).view,barycentricPositions:e.allocate(`barycentric-positions`,`float32x2`,K).view,projectedPositions:e.allocate(`projected-positions`,`float32x2`,K).view,validity:e.allocate(`point-validity`,`uint32`,K).view,massDiagnostics:d.view,raster:{density:u.view,validity:e.allocate(`raster-validity`,`uint32`,K).view},status:{count:e.allocate(`count`,`uint32`,1).view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view,complete:f.view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{density:u,massDiagnostics:d,complete:f,landmarks:e.upload(`landmarks`,`float32x2`,r.landmarks)},update(e){i.write(t({cellWidth:1,cellHeight:1,epsilon:e.epsilon})),a.write(de({time:e.time,massTolerance:.001,grid:q}))}}},interaction:{...xe,resolve(e,t){let n=xe.resolve(e,t),r=n.values?.time??t.values.time,i=t.peek(t.outputs.massDiagnostics)?.[3],a=t.peek(t.outputs.complete)?.[0];return{...n,glyphs:[{shape:`dot`,at:[r*t.world.width,.17]}],readout:`time ${r.toFixed(2)} · mass ${i?.toFixed(3)??`…`}${a===0?` (estimate)`:``}`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.landmarks,radius:4},{layer:`raster`,values:e.density,columns:W,rows:G,range:[0,.5],smoothing:!0,fade:!0}]});export{J as default};