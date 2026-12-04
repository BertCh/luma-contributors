import{I as e,N as t,_ as n,j as r,x as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as a}from"./dist-DkmyNt-b.js";import{t as o}from"./gpu-raster-DyQ7IG51.js";import{n as s}from"./construction-snapshot-DoJVhTks.js";import{a as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as l,s as u,u as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as f}from"./raster-grid-metadata-DO6MhI3g.js";import{t as p}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as m}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{n as h}from"./uint64-wgsl-j3I60ZlC.js";import{p as g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./raster-band-CkYV6eRc.js";import{t as v}from"./gpu-raster-grid-Czdi1kaA.js";import{r as y,s as b}from"./analysis-validation-error-CvcPbFHS.js";import{n as x}from"./define-run-CmSjKmXo.js";import{a as S}from"./pointer-overlay-BrluZLp7.js";import{Ut as C}from"./entry-preview-BpX85BBF.js";var w=`raster-inundation-record`,T=4294967295,E=4294967294,D=2**-126,O=[`maximumDepth`,`durationSeconds`,`peakSpeed`,`peakMomentumFlux`,`peakHazardRating`,`durationRemainder`],k=[`firstArrivalStep`,`durationSteps`],A=268435455,j=Object.freeze({depth:1,duration:2,peakSpeed:4,peakMomentumFlux:8,peakHazardRating:16}),M={stepIndex:0,timeStepSeconds:1,wetDepthThreshold:2,durationDepthThreshold:3,debrisFactor:4};function N({stepIndex:e,timeStepSeconds:t,wetDepthThreshold:r=0,durationDepthThreshold:a=r,debrisFactor:o=0},s=w){n(s,`stepIndex`,e,0,E),i(s,`timeStepSeconds`,t,D),i(s,`wetDepthThreshold`,r,0),i(s,`durationDepthThreshold`,a,0),i(s,`debrisFactor`,o,0,1);let c=new Uint32Array(5),l=new Float32Array(c.buffer);return c[M.stepIndex]=e,l[M.timeStepSeconds]=t,l[M.wetDepthThreshold]=r,l[M.durationDepthThreshold]=a,l[M.debrisFactor]=o,c}var P=`${T}u`,F=d(D);function I(e){let t=O.findIndex(t=>t===e);return t>=0?`statisticsOffset + ${t}u * INVOCATION_COUNT + index`:`stepsOffset + ${k.findIndex(t=>t===e)}u * INVOCATION_COUNT + index`}var L=`
${g}
${p}
${m}
${h}
const MAXIMUM_DURATION_STEPS: u32 = 0xffffffffu;
const MAXIMUM_FINITE: f32 = 0x1.fffffep127f;
// Calibration operates at one eighth of the output scale. Raising the exponent by three
// restores a normal result exactly after the scaled bits pass the float32 range check.
const CALIBRATION_EXPONENT_SHIFT: u32 = 25165824u; // Three units in the exponent field.
const MAXIMUM_SCALED_CALIBRATION_BITS: u32 = 2113929215u; // 0x7dffffff, the bits of MAXIMUM_FINITE / 8.

// For large same-sign operands, subtract the larger from MAXIMUM_FINITE.
// The difference is exact because the two operands are within a factor of two.
fn canAddInundationValues(first: f32, second: f32) -> bool {
  if ((first < 0.0) != (second < 0.0)) { return true; }
  let larger = max(abs(first), abs(second));
  if (larger <= 0.5 * MAXIMUM_FINITE) { return true; }
  return min(abs(first), abs(second)) <= MAXIMUM_FINITE - larger;
}

fn getInundationAdditionError(first: f32, second: f32, sum: f32) -> f32 {
  // At small absolute scales, keep normal intervals inside the shared helper's range.
  // When one operand was rounded away, it is already the correction.
  if (min(abs(first), abs(second)) < 0x1p-103f) {
    if (sum == first) { return second; }
    if (sum == second) { return first; }
    if (max(abs(first), abs(second)) < 0x1p-76f) {
      let scale = 0x1p24f;
      return getAdditionRoundingError(first * scale, second * scale, sum * scale) * 0x1p-24f;
    }
  }
  return getAdditionRoundingError(first, second, sum);
}

fn getInundationSignificand(fraction: f32) -> u32 {
  return (bitcast<u32>(fraction) & 0x7fffffu) | 0x800000u;
}

fn canMultiplyInundationSignificands(first: f32, second: f32, third: f32, exponent: i32) -> bool {
  // The fractions are in [0.5, 1). Only these two exponents straddle the finite limit.
  if (exponent <= 128) { return true; }
  if (exponent > 130) { return false; }
  let pair = multiplyUint32Wide(getInundationSignificand(first), getInundationSignificand(second));
  let thirdSignificand = getInundationSignificand(third);
  let lower = multiplyUint32Wide(pair.y, thirdSignificand);
  let upper = addUint64(multiplyUint32Wide(pair.x, thirdSignificand), vec2<u32>(0u, lower.x));
  // The exact product is a 72-bit integer scaled by 2^(exponent - 72).
  // MAXIMUM_FINITE is 0xffffff * 2^104, so its low word in those units is zero.
  let limit = shiftLeftUint64(vec2<u32>(0u, 0xffffffu), u32(144 - exponent));
  return isLessUint64(upper, limit) || (all(upper == limit) && lower.y == 0u);
}

// Returns -1 when the product would overflow. Work in normalized significands on the
// extreme path so that neither squaring speed first nor forming a partial product can overflow.
fn getInundationProduct(first: f32, second: f32, third: f32) -> f32 {
  if (first == 0.0 || second == 0.0 || third == 0.0) { return 0.0; }
  if (max(max(first, second), third) <= 0x1p40f &&
      min(min(first, second), third) >= 0x1p-40f) {
    return first * second * third;
  }
  let firstParts = frexp(first);
  let secondParts = frexp(second);
  let thirdParts = frexp(third);
  let exponentSum = firstParts.exp + secondParts.exp + thirdParts.exp;
  if (!canMultiplyInundationSignificands(firstParts.fract, secondParts.fract, thirdParts.fract, exponentSum)) {
    return -1.0;
  }
  let product = frexp(firstParts.fract * secondParts.fract * thirdParts.fract);
  let exponent = exponentSum + product.exp;
  // A rounded intermediate may put the approximation over the limit after the exact test passed.
  if (exponent > 128) { return MAXIMUM_FINITE; }
  if (exponent < -149) { return 0.0; }
  // Splitting the positive shift keeps the power-of-two factor finite even at exponent 128.
  let firstShift = min(exponent, 126);
  return ldexp(ldexp(product.fract, firstShift), exponent - firstShift);
}

// A positive product at these exponents, its limit, and the integer part of the
// offset all fit in u64 when expressed in units of the exact product's last place.
fn canCalibrateLargePositiveProduct(raw: f32, scale: f32, offset: f32, exponent: i32) -> bool {
  let product = multiplyUint32Wide(getInundationSignificand(raw), getInundationSignificand(scale));
  let limit = shiftLeftUint64(vec2<u32>(0u, 0xffffffu), u32(152 - exponent));
  let offsetBits = bitcast<u32>(offset);
  let offsetMagnitude = offsetBits & 0x7fffffffu;
  if (offsetMagnitude == 0u) { return isLessOrEqualUint64(product, limit); }

  // Normal offset units are significand * 2^(biasedExponent - 150 - (exponent - 48)).
  // A subnormal offset is always fractional at these product exponents.
  let offsetShift = i32(offsetMagnitude >> 23u) - 102 - exponent;
  let offsetSignificand = getInundationSignificand(offset);
  var offsetWhole = vec2<u32>(0u, 0u);
  var offsetHasFraction = false;
  if (offsetShift >= 0) {
    offsetWhole = shiftLeftUint64(vec2<u32>(0u, offsetSignificand), u32(offsetShift));
  } else {
    let shift = min(24u, u32(-offsetShift));
    offsetWhole.y = offsetSignificand >> shift;
    offsetHasFraction = (offsetWhole.y << shift) != offsetSignificand;
  }
  if ((offsetBits & 0x80000000u) != 0u) {
    return isLessOrEqualUint64(product, addUint64(limit, offsetWhole));
  }
  let available = subtractUint64(limit, offsetWhole);
  return isLessUint64(product, available) || (all(product == available) && !offsetHasFraction);
}

fn calibrateInundationValue(raw: f32, scale: f32, offset: f32) -> f32 {
  if (raw == 0.0 || scale == 0.0) { return offset; }
  let rawParts = frexp(raw);
  let scaleParts = frexp(scale);
  let exponent = rawParts.exp + scaleParts.exp;
  let negativeProduct = (raw < 0.0) != (scale < 0.0);
  if (exponent < 127 && abs(offset) <= 0.5 * MAXIMUM_FINITE) {
    let magnitude = getInundationProduct(abs(raw), abs(scale), 1.0);
    return select(magnitude, -magnitude, negativeProduct) + offset;
  }
  // Even the smallest product at the next exponent exceeds twice the finite limit.
  if (exponent > 130) { return -1.0; }
  if (!negativeProduct && exponent >= 127 && !canCalibrateLargePositiveProduct(raw, scale, offset, exponent)) {
    return -1.0;
  }
  if (exponent < 100) {
    // With this large an offset, the product is below half an ulp of the offset.
    return select(offset, -1.0, offset == MAXIMUM_FINITE && !negativeProduct);
  }

  // Carry the multiplication error and add the offset at one eighth of their original
  // scale, so a finite final value can survive cancellation of an oversized product.
  let fraction = rawParts.fract * scaleParts.fract;
  let product = ldexp(fraction, exponent - 3);
  let productError = ldexp(getMultiplicationRoundingError(rawParts.fract, scaleParts.fract, fraction), exponent - 3);
  let scaledOffset = offset * 0.125;
  let sum = product + scaledOffset;
  let additionError = getInundationAdditionError(product, scaledOffset, sum);
  let correction = productError + additionError;
  let limit = bitcast<f32>(MAXIMUM_SCALED_CALIBRATION_BITS);
  if (!negativeProduct && exponent < 127 && sum >= 0.5 * limit) {
    let headroom = limit - sum;
    // An offset small enough to disappear during scaling can still exceed an exact limit.
    let lostPositiveOffset = offset > 0.0 && scaledOffset == 0.0 && sum == limit;
    if (correction > headroom || (correction == headroom &&
        (getInundationAdditionError(productError, additionError, correction) > 0.0 || lostPositiveOffset))) {
      return -1.0;
    }
  }
  let calibrated = sum + correction;
  let calibratedBits = bitcast<u32>(calibrated);
  if ((calibratedBits & 0x7fffffffu) == 0u) { return 0.0; }
  // Check the rounded result in integer space before restoring the exponent. This rejects
  // negative results and prevents a compiler from folding the final scale into an overflowing
  // floating-point expression. Only a subnormal scaled result needs native multiplication.
  if (calibratedBits > MAXIMUM_SCALED_CALIBRATION_BITS) { return -1.0; }
  if (calibratedBits < 0x800000u) { return calibrated * 8.0; }
  return bitcast<f32>(calibratedBits + CALIBRATION_EXPONENT_SHIFT);
}

// Return the rounded total and its remainder, or a negative total if it exceeds the limit.
fn addInundationDuration(previous: f32, interval: f32, remainder: f32) -> vec2<f32> {
  var sum = MAXIMUM_FINITE;
  var carry: f32;
  if (canAddInundationValues(previous, interval)) {
    sum = previous + interval;
    carry = remainder + getInundationAdditionError(previous, interval, sum);
  } else {
    // Use the finite limit as the base when the uncorrected sum exceeds it. A negative
    // remainder can still bring the true total within range.
    let headroom = MAXIMUM_FINITE - max(previous, interval);
    let smaller = min(previous, interval);
    let excess = smaller - headroom;
    carry = (remainder + excess) + getInundationAdditionError(smaller, -headroom, excess);
  }
  if (!canAddInundationValues(sum, carry)) { return vec2<f32>(-1.0, 0.0); }
  let next = sum + carry;
  return vec2<f32>(next, getInundationAdditionError(sum, carry, next));
}
`;function R(e,t){let n=`${e}Validity`,r=t.validity?` || ${n}[${n}Offset + cell] == 0u`:``,i=t.noDataValue!==void 0&&Number.isFinite(t.noDataValue)?` || raw == ${d(t.noDataValue)}`:``,a=Math.fround(t.scale??1),o=Math.fround(t.offset??0);return`
fn read_${e}(cell: u32) -> f32 {
  let raw = ${e}Values[${e}ValuesOffset + cell];
  if (!isFiniteValue(raw)${r}${i}) { return -1.0; }
  ${a===1&&o===0?`return raw;`:`
  let scale = ${d(a)};
  let offset = ${d(o)};
  return calibrateInundationValue(raw, scale, offset);`}
}
`}function z(e,t){return L+R(`depth`,e)+R(`velocityMagnitude`,t)}function B(){let e=M,t=j;return`
  let validityIndex = validityOffset + index;
  validity[validityIndex] = 0u;
  let stepIndex = parameters[parametersOffset + ${e.stepIndex}u];
  let timeStepSeconds = bitcast<f32>(parameters[parametersOffset + ${e.timeStepSeconds}u]);
  let wetDepthThreshold = bitcast<f32>(parameters[parametersOffset + ${e.wetDepthThreshold}u]);
  let durationDepthThreshold = bitcast<f32>(parameters[parametersOffset + ${e.durationDepthThreshold}u]);
  let debrisFactor = bitcast<f32>(parameters[parametersOffset + ${e.debrisFactor}u]);
  if (stepIndex == ${P} ||
      !isFiniteValue(timeStepSeconds) || timeStepSeconds < ${F} ||
      !isFiniteValue(wetDepthThreshold) || wetDepthThreshold < 0.0 ||
      !isFiniteValue(durationDepthThreshold) || durationDepthThreshold < 0.0 ||
      !isFiniteValue(debrisFactor) || debrisFactor < 0.0 || debrisFactor > 1.0) { return; }

  let depth = read_depth(index);
  if (depth < 0.0) { return; }
  let maximumDepthIndex = ${I(`maximumDepth`)};
  let firstArrivalStepIndex = ${I(`firstArrivalStep`)};
  statistics[maximumDepthIndex] = max(statistics[maximumDepthIndex], depth);
  if (depth > wetDepthThreshold && steps[firstArrivalStepIndex] == ${P}) {
    steps[firstArrivalStepIndex] = stepIndex;
  }
  var accepted = ${t.depth}u;
  if (depth <= durationDepthThreshold) {
    accepted |= ${t.duration}u;
  } else {
    let durationStepsIndex = ${I(`durationSteps`)};
    let durationSecondsIndex = ${I(`durationSeconds`)};
    let durationRemainderIndex = ${I(`durationRemainder`)};
    let count = steps[durationStepsIndex];
    if (count < MAXIMUM_DURATION_STEPS) {
      let next = addInundationDuration(
        statistics[durationSecondsIndex], timeStepSeconds, statistics[durationRemainderIndex]
      );
      if (next.x >= 0.0) {
        steps[durationStepsIndex] = count + 1u;
        statistics[durationSecondsIndex] = next.x;
        statistics[durationRemainderIndex] = next.y;
        accepted |= ${t.duration}u;
      }
    }
  }

  let velocityMagnitude = read_velocityMagnitude(index);
  if (velocityMagnitude >= 0.0) {
    let speed = select(0.0, velocityMagnitude, depth > 0.0);
    let peakSpeedIndex = ${I(`peakSpeed`)};
    statistics[peakSpeedIndex] = max(statistics[peakSpeedIndex], speed);
    accepted |= ${t.peakSpeed}u;

    let momentumFlux = getInundationProduct(depth, speed, speed);
    if (momentumFlux >= 0.0) {
      let peakMomentumFluxIndex = ${I(`peakMomentumFlux`)};
      statistics[peakMomentumFluxIndex] = max(statistics[peakMomentumFluxIndex], momentumFlux);
      accepted |= ${t.peakMomentumFlux}u;
    }

    // Expand depth * (speed + 0.5) so adding 0.5 to an extreme speed is unnecessary.
    let movingHazard = getInundationProduct(depth, speed, 1.0);
    let staticHazard = depth * 0.5;
    let debris = select(0.0, debrisFactor, depth > 0.0);
    if (movingHazard >= 0.0 && canAddInundationValues(movingHazard, staticHazard)) {
      let hazard = movingHazard + staticHazard;
      if (canAddInundationValues(hazard, debris)) {
        let peakHazardRatingIndex = ${I(`peakHazardRating`)};
        statistics[peakHazardRatingIndex] = max(statistics[peakHazardRatingIndex], hazard + debris);
        accepted |= ${t.peakHazardRating}u;
      }
    }
  }
  validity[validityIndex] = accepted;
  `}var ee=`
  ${O.map(e=>`statistics[${I(e)}] = 0.0;`).join(`
  `)}
  steps[${I(`firstArrivalStep`)}] = ${P};
  steps[${I(`durationSteps`)}] = 0u;
  validity[validityOffset + index] = 0u;
`,te=`GPURasterInundationRecord`,V=[`statistics`,`steps`,`validity`],H=class{id;estimatedCommandNodeCount=1;cellCount;output;stepBindings;stepDeclarations;constructor(t){let r=s(t,[`id`,`grid`,`depth`,`velocityMagnitude`,`parameters`,`output`]),i=r.id??`raster-inundation-record`;this.id=i,y(i,r.grid!=null&&Array.isArray(r.grid.affine),`grid must provide raster metadata with six affine coefficients`);let a=f(r.grid),c=A;n(i,`grid.width`,a.width,1,c),n(i,`grid.height`,a.height,1,c);let u=a.width*a.height;n(i,`grid cell count`,u,1,c),this.cellCount=u;let d=q(i,`depth`,r.depth,u),p=q(i,`velocityMagnitude`,r.velocityMagnitude,u),m=d.storage.values.buffer.graph;new o({id:`${i} grid`,metadata:a,bands:[{...d,id:`depth`},{...p,id:`velocityMagnitude`}]});let{parameters:h}=r;K(i,`parameters`,h,`uint32`,5),y(i,h.buffer.graph===m,`parameters must belong to the same graph as depth`);let g=U(i,r.output),_=new Map([[e(d.storage.values),`depth.storage.values`],[e(p.storage.values),`velocityMagnitude.storage.values`],[e(h),`parameters`]]);d.validity&&_.set(e(d.validity),`depth.validity`),p.validity&&_.set(e(p.validity),`velocityMagnitude.validity`),this.output=g,this.stepBindings=[l(`parameters`,h),l(`depthValues`,d.storage.values),l(`velocityMagnitudeValues`,p.storage.values),...d.validity?[l(`depthValidity`,d.validity)]:[],...p.validity?[l(`velocityMagnitudeValidity`,p.validity)]:[],...W(i,g,u,_,m)],this.stepDeclarations=z(d,p)}getOutputViews(e){let{cellCount:t,output:n}=this,r=(n,r)=>e.createDataView(n.buffer,{format:n.format,length:t,byteOffset:n.byteOffset+r*t*Uint32Array.BYTES_PER_ELEMENT}),i=e=>r(n.statistics,O.indexOf(e)),a=e=>r(n.steps,k.indexOf(e));return{maximumDepth:i(`maximumDepth`),durationSeconds:i(`durationSeconds`),peakSpeed:i(`peakSpeed`),peakMomentumFlux:i(`peakMomentumFlux`),peakHazardRating:i(`peakHazardRating`),firstArrivalStep:a(`firstArrivalStep`),durationSteps:a(`durationSteps`),validity:n.validity}}getCommandNodes(e){return G(e,this.id,this.cellCount,this.stepBindings,`step`,B(),this.stepDeclarations)}static getResetCommandNodes(e,t,i=w){let a=U(i,t);r(a.validity,[`uint32`],`${i} output.validity`,i);let o=a.validity.length;return n(i,`output.validity.length`,o,1,A),G(e,i,o,W(i,a,o,new Map),`reset`,ee)}};function U(e,t){return y(e,typeof t==`object`&&!!t,`output must provide statistics, steps and validity`),s(t,V)}function W(t,n,r,i,a){return[[`statistics`,`float32`,O.length],[`steps`,`uint32`,k.length],[`validity`,`uint32`,1]].map(([o,s,c])=>{let u=n[o],d=`output.${o}`;K(t,d,u,s,r*c),a&&y(t,u.buffer.graph===a,`${d} must belong to the same graph as depth`),y(t,!u.buffer.transient,`${d} must use a persistent (non-transient) graph buffer`);let f=e(u),p=i.get(f);return y(t,p===void 0,`${d} must use a distinct physical buffer; conflicts with ${p}`),i.set(f,d),l(o,u,`read_write`)})}function G(e,t,r,i,a,o,s){return n(t,`storage binding count`,i.length,1,e.device.limits.maxStorageBuffersPerShaderStage),c(e,t,Object.fromEntries(i.map(({name:e,view:t})=>[e,t]))),[u(e,{id:`${t}-${a}`,operation:te,invocationCount:r,bindings:i,declarations:s,body:o})]}function K(e,n,i,o,s){r(i,[o],`${e} ${n}`,e),t(e,n,i,s),y(e,(i.buffer.usage&a.STORAGE)!==0,`${n} buffer usage must include Buffer.STORAGE`)}function q(e,t,n,r){y(e,typeof n==`object`&&!!n,`${t} must provide a raster band`);let a=s(n,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);y(e,typeof a.id==`string`&&a.id.length>0,`${t}.id must be nonempty`),y(e,a.format===`float32`,`${t}.format must be float32`),y(e,a.storage?.kind===`buffer`,`${t}.storage must be a buffer`);let o=s(a.storage,[`values`]);return K(e,`${t}.storage.values`,o.values,`float32`,r),a.validity!==void 0&&K(e,`${t}.validity`,a.validity,`uint32`,r),a.scale!==void 0&&i(e,`${t}.scale`,a.scale),a.offset!==void 0&&i(e,`${t}.offset`,a.offset),{...a,storage:{kind:`buffer`,...o}}}var J=48,Y=27,X=1296,Z=5,Q=9.81,$=Math.sqrt(Q*4),ne=x({parameters:C,caption:`Color shows seconds above the chosen depth. Grey shows the final sampled depth.`,createInputs(){return Float64Array.from({length:X},(e,t)=>{let n=(t%J+.5)/J,r=1-(Math.floor(t/J)+.5)/Y,i=.5+.19*Math.sin(2*Math.PI*n);return 4+34*n+74*Math.abs(r-i)**1.25})},build(e,t){let{graph:n}=e,r=v({width:J,height:Y}),i={statistics:e.allocate(`statistics`,`float32`,6*X).view,steps:e.allocate(`steps`,`uint32`,2*X).view,validity:e.allocate(`validity`,`uint32`,X).view};n.add(H.getResetCommandNodes(n,i));let a=Array.from({length:Z},(t,a)=>{let o=`flood-sample-${a}`,s=e.allocate(`${o}-depth`,`float32`,X),c=e.allocate(`${o}-speed`,`float32`,X),l=e.allocate(`${o}-settings`,`uint32`,5),u=new H({id:o,grid:r,depth:_(s.view,r),velocityMagnitude:_(c.view,r),parameters:l.view,output:i});return n.add(u),{depthBuffer:s,speedBuffer:c,settings:l,record:u}}),o=a[4],s=o.record.getOutputViews(n).durationSeconds,c=e.allocate(`duration-seconds`,`float32`,X);n.add(b({id:`draw-duration-plane`,resources:[{buffer:s,usage:`copy-source`},{buffer:c.view,usage:`copy-destination`}],compile:()=>({encode:({commandEncoder:e,getBuffer:t})=>{e.copyBufferToBuffer({sourceBuffer:t(s),sourceOffset:s.byteOffset,destinationBuffer:t(c.view),size:s.length*s.rowByteLength})}})}));let l=new Float32Array(X),u=new Float32Array(X),d;return{outputs:{depth:o.depthBuffer,duration:c},update({timeStepSeconds:e,durationDepthThreshold:n}){a.forEach(({depthBuffer:r,speedBuffer:i,settings:a},o)=>{let s=N({stepIndex:o,timeStepSeconds:e,durationDepthThreshold:n});if(e!==d){let n=(o+1)*e;for(let e=0;e<X;e++){let r=t[e]/n,i=r<2*$;l[e]=i?(2*$-r)**2/(9*Q):0,u[e]=i?2/3*($+r):0}r.write(l),i.write(u)}a.write(s)}),d=e}}},interaction:S(C,{kind:`pad`,hint:`interval and threshold`,x:`timeStepSeconds`,y:`durationDepthThreshold`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`${e.timeStepSeconds.toFixed(2)} s · threshold ${e.durationDepthThreshold.toFixed(2)} m`})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.depth,columns:J,rows:Y,ramp:`grey`,range:[0,1.8],smoothing:!0},{layer:`raster`,values:e.duration,columns:J,rows:Y,range:[0,Z*2.5],fade:!0,smoothing:!0}]});export{ne as default};