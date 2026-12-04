import{n as e}from"./construction-snapshot-DoJVhTks.js";import{a as t,i as n,n as r,t as i}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{_ as a,j as o,u as s,v as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{l,v as u}from"./raster-band-utils-CSuUYOxG.js";import{l as d,n as f}from"./wgsl-common-BKrfDSni.js";import{a as p,c as m,l as h,o as g}from"./raster-irregular-date-axis-Bqk9QQVS.js";function _(e,t=new Float32Array(5)){return l(`getGPUChangeDetectionParameterValues`,t,5),t[0]=e.beforeSlice,t[1]=e.afterSlice,t[2]=e.epsilon??1e-6,t[3]=e.alpha??.05,t[4]=e.splitSlice??1,t}var v=3e-7,y=`
fn quietNan() -> f32 {
  // A runtime value: WGSL rejects constant-expression NaN.
  var bits = 0x7fc00000u;
  return bitcast<f32>(bits);
}
fn isNanValue(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;
}
// A sample is missing when it is not finite (NaN or an infinity): the rule of every
// raster-time-series and remote-sensing contributor (contributor contract section 7).
fn isMissingSample(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u;
}
`,b=`
fn logGammaPositive(argument: f32) -> f32 {
  var x = argument;
  var shiftProduct = 1.0;
  for (var step = 0u; step < 8u; step++) {
    if (x < 8.0) {
      shiftProduct *= x;
      x += 1.0;
    }
  }
  let inverse = 1.0 / x;
  let inverseSquared = inverse * inverse;
  let series = inverse * (1.0 / 12.0 - inverseSquared * (1.0 / 360.0 - inverseSquared * (1.0 / 1260.0)));
  return (x - 0.5) * log(x) - x + 0.9189385332 + series - log(shiftProduct);
}

fn betaContinuedFraction(a: f32, b: f32, x: f32) -> f32 {
  let tiny = 1e-30;
  let qab = a + b;
  let qap = a + 1.0;
  let qam = a - 1.0;
  var c = 1.0;
  var d = 1.0 - qab * x / qap;
  if (abs(d) < tiny) { d = tiny; }
  d = 1.0 / d;
  var h = d;
  for (var m = 1u; m <= 64u; m++) {
    let mf = f32(m);
    let m2 = 2.0 * mf;
    var aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (abs(d) < tiny) { d = tiny; }
    c = 1.0 + aa / c;
    if (abs(c) < tiny) { c = tiny; }
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (abs(d) < tiny) { d = tiny; }
    c = 1.0 + aa / c;
    if (abs(c) < tiny) { c = tiny; }
    d = 1.0 / d;
    let delta = d * c;
    h *= delta;
    if (abs(delta - 1.0) < ${v}) {
      break;
    }
  }
  return h;
}

fn studentTTwoSidedP(t: f32, degreesOfFreedom: f32) -> f32 {
  let t2 = t * t;
  if (t2 == 0.0) {
    return 1.0;
  }
  if (t2 > 1e30) {
    return 0.0;
  }
  let a = 0.5 * degreesOfFreedom;
  let b = 0.5;
  let y = t2 / (degreesOfFreedom + t2);
  let x = degreesOfFreedom / (degreesOfFreedom + t2);
  let logX = -log(1.0 + t2 / degreesOfFreedom);
  let logFront = a * logX + b * log(y)
    - (logGammaPositive(a) + logGammaPositive(b) - logGammaPositive(a + b));
  var incomplete: f32;
  if (x < (a + 1.0) / (a + b + 2.0)) {
    incomplete = exp(logFront) * betaContinuedFraction(a, b, x) / a;
  } else {
    incomplete = 1.0 - exp(logFront) * betaContinuedFraction(b, a, y) / b;
  }
  return clamp(incomplete, 0.0, 1.0);
}
`,x=`GPUChangeDetection`,S=256,C=64,w=16;function T(e,t,n){if(n.length===0)throw Error(`${e} needs at least one output`)}var E=[`tStatistic`,`tDegreesOfFreedom`,`tPValue`,`senSlope`,`mannKendallS`,`mannKendallZ`,`mannKendallP`,`significance`],D=[`difference`,`logRatio`,`percentChange`,`tStatistic`,`tDegreesOfFreedom`,`tPValue`,`senSlope`,`mannKendallZ`,`mannKendallP`,`changeMagnitude`],O=class{id;props;chunkPlan;estimatedCommandNodeCount;bandCount;significanceSource;ticksPerYear;constructor(n){let i=e(n,[`id`,`slices`,`parameters`,`cellCount`,`sliceCount`,`bandCount`,`mask`,`observationMask`,`significanceSource`,`dateAxis`,`output`]),l=i.dateAxis&&e(i.dateAxis,[`acquisitionTimes`,`temporalContext`]),d=Object.freeze({...i,...l&&{dateAxis:Object.freeze({...l,temporalContext:l.temporalContext&&e(l.temporalContext,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`])})},output:e(i.output??{},[`difference`,`logRatio`,`percentChange`,`tStatistic`,`tDegreesOfFreedom`,`tPValue`,`senSlope`,`mannKendallS`,`mannKendallZ`,`mannKendallP`,`changeMagnitude`,`changeDirection`,`significance`])});this.id=d.id??`change-detection`;let f=this.id,{cellCount:p,sliceCount:h,output:g}=d,_=d.bandCount??1;if(this.bandCount=_,this.significanceSource=d.significanceSource??`t-test`,this.ticksPerYear=d.dateAxis?m(f,d.dateAxis,h):0,a(f,`cellCount`,p,1,2147483647),a(f,`bandCount`,_,1,2147483647),a(f,`sliceCount`,h,2,S),p*h*_>2147483647)throw Error(`${f} cellCount * sliceCount * bandCount must not exceed 2^31 - 1`);if(this.significanceSource!==`t-test`&&this.significanceSource!==`mann-kendall`)throw Error(`${f} significanceSource must be 't-test' or 'mann-kendall'`);let v=(e,t,n)=>{for(let r of s(e))o(r,t,n)};if(v(d.slices,[`float32`],`${f} slices`),d.slices.length<p*h*_)throw Error(`${f} slices must hold cellCount * sliceCount * bandCount rows`);if(d.mask&&(v(d.mask,[`uint32`],`${f} mask`),d.mask.length<p))throw Error(`${f} mask must hold cellCount rows`);if(d.observationMask&&(v(d.observationMask,[`uint32`],`${f} observationMask`),d.observationMask.length<p*h))throw Error(`${f} observationMask must hold cellCount * sliceCount rows`);u(f,d.parameters,5);let y=Object.entries(g).filter(([,e])=>e);T(f,d,y),this.props=d;for(let e of D)g[e]&&v(g[e],[`float32`],`${f} output.${e}`);g.mannKendallS&&v(g.mannKendallS,[`sint32`],`${f} output.mannKendallS`),g.significance&&v(g.significance,[`uint32`],`${f} output.significance`);for(let e of E)if(g[e]&&_!==1)throw Error(`${f} output.${e} requires bandCount 1`);if(g.senSlope&&h>C)throw Error(`${f} output.senSlope supports at most ${C} slices`);if((g.changeMagnitude||g.changeDirection)&&(_<2||_>w))throw Error(`${f} changeMagnitude and changeDirection need bandCount in [2, ${w}]`);g.changeDirection&&v(g.changeDirection,[_===2?`float32`:`uint32`],`${f} output.changeDirection`);for(let[e,t]of y){let n=e===`difference`||e===`logRatio`||e===`percentChange`?p*_:p;if(t.length<n)throw Error(`${f} output.${e} must hold ${n} rows`)}this.chunkPlan=r(f,p,{slices:{view:d.slices,entriesPerCell:h*_},mask:{view:d.mask,entriesPerCell:1},observationMask:{view:d.observationMask,entriesPerCell:h},...Object.fromEntries(y.map(([e,t])=>[e,{view:t,entriesPerCell:[`difference`,`logRatio`,`percentChange`].includes(e)?_:1}]))});let b=this.getDispatches(),x=b.length;this.estimatedCommandNodeCount=x*this.chunkPlan.estimatedCommandNodeCount,c(f,this.estimatedCommandNodeCount),t(f,this.getInputs(),Object.values(g).filter(e=>e!==void 0),this.chunkPlan,b)}getDispatches(){let{props:e}=this,{output:t}=e,n=e=>e.filter(e=>e!==void 0),r=n([e.slices,e.mask,e.observationMask]),i=[...r,e.parameters];return[{inputs:i,outputs:n([t.difference,t.logRatio,t.percentChange])},{inputs:i,outputs:n([t.changeMagnitude,t.changeDirection])},{inputs:i,outputs:n([t.tStatistic,t.tDegreesOfFreedom,t.tPValue,this.significanceSource===`t-test`?t.significance:void 0])},{inputs:n([...r,e.dateAxis?.acquisitionTimes]),outputs:n([t.senSlope])},{inputs:i,outputs:n([t.mannKendallS,t.mannKendallZ,t.mannKendallP,this.significanceSource===`mann-kendall`?t.significance:void 0])}].filter(e=>e.outputs.length>0)}getInputs(){return[...new Set(this.getDispatches().flatMap(e=>e.inputs))]}getCommandNodes(e){let{props:t,id:r,bandCount:a}=this,{output:o,cellCount:s,sliceCount:c}=t;n(r,e,this.getInputs(),Object.values(o).filter(e=>e!==void 0)),t.dateAxis&&o.senSlope&&h(r,e,t.dateAxis);let l=(e,t)=>({name:e,view:t,type:`f32`,access:`read`}),u=()=>[l(`slices`,t.slices),...t.mask?[{name:`cellMask`,view:t.mask,type:`u32`,access:`read`}]:[],...t.observationMask?[{name:`observationMask`,view:t.observationMask,type:`u32`,access:`read`}]:[]],m=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`}),_=`const SLICE_COUNT: u32 = ${c}u;
const BAND_COUNT: u32 = ${a}u;
${y}
// Per-observation mask (all bands of one cell and slice); true when no view is bound.
fn isObservationValid(cell: u32, slice: u32) -> bool {
  return ${t.observationMask?`observationMask[observationMaskOffset + cell * SLICE_COUNT + slice] != 0u`:`true`};
}
// The sample at (cell, slice, band) is missing: not finite, or its observation is invalid.
fn isMissingAt(cell: u32, slice: u32, value: f32) -> bool {
  return isMissingSample(value) || !isObservationValid(cell, slice);
}`,v=t.mask?`if (cellMask[cellMaskOffset + cell] == 0u) {
    return;
  }`:``,S=(e,t=`0u`)=>`(cell * SLICE_COUNT + ${e}) * BAND_COUNT + ${t}`,C=[];if(o.difference||o.logRatio||o.percentChange){let n=[...u(),l(`params`,t.parameters)],c=[],d=[];o.difference&&(n.push(m(`differenceOut`,o.difference,`f32`)),c.push(`differenceOut[differenceOutOffset + index] = quietNan();`),d.push(`differenceOut[differenceOutOffset + index] = after - before;`)),o.logRatio&&(n.push(m(`logRatioOut`,o.logRatio,`f32`)),c.push(`logRatioOut[logRatioOutOffset + index] = quietNan();`),d.push(`if (after > -epsilon && before > -epsilon) {
    logRatioOut[logRatioOutOffset + index] = log((after + epsilon) / (before + epsilon));
  }`)),o.percentChange&&(n.push(m(`percentChangeOut`,o.percentChange,`f32`)),c.push(`percentChangeOut[percentChangeOutOffset + index] = quietNan();`),d.push(`if (before != 0.0) {
    // Above 2^100 the subtraction or the product by 100 can overflow. Scale both operands by a
    // runtime power of two (exact, and not foldable by fast-math reassociation, which Metal applied
    // to constant scale factors), so the quotient equals the direct expression whenever that one is
    // finite.
    let magnitude = max(abs(after), abs(before));
    if (magnitude >= 0x1p100) {
      let exponent = frexp(magnitude).exp;
      let scaledAfter = ldexp(after, -exponent);
      let scaledBefore = ldexp(before, -exponent);
      percentChangeOut[percentChangeOutOffset + index] =
        100.0 * (scaledAfter - scaledBefore) / abs(scaledBefore);
    } else {
      percentChangeOut[percentChangeOutOffset + index] = 100.0 * (after - before) / abs(before);
    }
  }`)),C.push(...i(e,this.chunkPlan,{id:`${r}-two-slice`,operation:x,variant:`two-slice`,bindings:n,invocationCount:s*a,declarations:_,body:`let cell = index / BAND_COUNT;
  let band = index % BAND_COUNT;
  ${c.join(`
  `)}
  ${v}
  let beforeSlice = params[paramsOffset];
  let afterSlice = params[paramsOffset + 1u];
  let epsilon = params[paramsOffset + 2u];
  if (!(beforeSlice >= 0.0 && beforeSlice < f32(SLICE_COUNT) && afterSlice >= 0.0 && afterSlice < f32(SLICE_COUNT))) {
    return;
  }
  let before = slices[slicesOffset + ${S(`u32(beforeSlice)`,`band`)}];
  let after = slices[slicesOffset + ${S(`u32(afterSlice)`,`band`)}];
  if (isMissingAt(cell, u32(beforeSlice), before) || isMissingAt(cell, u32(afterSlice), after)) {
    return;
  }
  ${d.join(`
  `)}`}))}if(o.changeMagnitude||o.changeDirection){let n=[...u(),l(`params`,t.parameters)],c=[],f=[];if(o.changeMagnitude&&(n.push(m(`magnitudeOut`,o.changeMagnitude,`f32`)),c.push(`magnitudeOut[magnitudeOutOffset + cell] = quietNan();`),f.push(`// Up to 16 bands. These bounds keep the direct squared norm normal and finite.
  if (maximumDifference >= 0x1p-63 && maximumDifference <= 0x1p60) {
    var squaredNorm = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      squaredNorm += differences[band] * differences[band];
    }
    magnitudeOut[magnitudeOutOffset + cell] = sqrt(squaredNorm);
  } else {
    // Power-of-two scaling also works when the maximum is zero or a subnormal.
    let scale = select(0x1p-90, 0x1p90, maximumDifference < 1.0);
    var scaledSquares = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      let scaled = differences[band] * scale;
      scaledSquares += scaled * scaled;
    }
    magnitudeOut[magnitudeOutOffset + cell] = sqrt(scaledSquares) / scale;
  }`)),o.changeDirection){let e=a===2;n.push(m(`directionOut`,o.changeDirection,e?`f32`:`u32`)),c.push(`directionOut[directionOutOffset + cell] = ${e?`quietNan()`:`0xffffffffu`};`),f.push(e?`if (differences[0] != 0.0 || differences[1] != 0.0) {
    directionOut[directionOutOffset + cell] = guardedAtan2(differences[1], differences[0]);
  } else {
    directionOut[directionOutOffset + cell] = 0.0;
  }`:`directionOut[directionOutOffset + cell] = code;`)}C.push(...i(e,this.chunkPlan,{id:`${r}-multiband`,operation:x,variant:`multiband`,bindings:n,invocationCount:s,declarations:`${_}\n${d}`,body:`let cell = index;
  ${c.join(`
  `)}
  ${v}
  let beforeSlice = params[paramsOffset];
  let afterSlice = params[paramsOffset + 1u];
  if (!(beforeSlice >= 0.0 && beforeSlice < f32(SLICE_COUNT) && afterSlice >= 0.0 && afterSlice < f32(SLICE_COUNT))) {
    return;
  }
  var differences: array<f32, ${a}>;
  ${o.changeMagnitude?`var maximumDifference = 0.0;`:``}
  var code = 0u;
  for (var band = 0u; band < BAND_COUNT; band++) {
    let before = slices[slicesOffset + ${S(`u32(beforeSlice)`,`band`)}];
    let after = slices[slicesOffset + ${S(`u32(afterSlice)`,`band`)}];
    if (isMissingAt(cell, u32(beforeSlice), before) || isMissingAt(cell, u32(afterSlice), after)) {
      return;
    }
    let difference = after - before;
    differences[band] = difference;
    ${o.changeMagnitude?`maximumDifference = max(maximumDifference, abs(difference));`:``}
    if (difference > 0.0) {
      code |= 1u << band;
    } else if (difference < 0.0) {
      code |= 1u << (16u + band);
    }
  }
  ${f.join(`
  `)}`}))}let w=o.tStatistic||o.tDegreesOfFreedom||o.tPValue,T=o.significance&&this.significanceSource===`t-test`;if(w||T){let n=[...u(),l(`params`,t.parameters)],a=[],c=[];for(let[e,t,r]of[[`tStatisticOut`,o.tStatistic,`t`],[`tDegreesOut`,o.tDegreesOfFreedom,`degreesOfFreedom`],[`tPValueOut`,o.tPValue,`pValue`]])t&&(n.push(m(e,t,`f32`)),a.push(`${e}[${e}Offset + cell] = quietNan();`),c.push(`${e}[${e}Offset + cell] = ${r};`));T&&(n.push(m(`significanceOut`,o.significance,`u32`)),a.push(`significanceOut[significanceOutOffset + cell] = 0u;`),c.push(`if (pValue < alpha) {
    significanceOut[significanceOutOffset + cell] = select(2u, 1u, t > 0.0);
  }`)),C.push(...i(e,this.chunkPlan,{id:`${r}-t-test`,operation:x,variant:`t-test`,bindings:n,invocationCount:s,declarations:`${_}
${b}
const MINIMUM_UNSCALED_WELCH_SPREAD: f32 = 0x1p-53;
const MAXIMUM_UNSCALED_WELCH_SPREAD: f32 = 0x1p55;
fn needsWelchScaledSubtraction(value: f32, origin: f32) -> bool {
  return max(abs(value), abs(origin)) > 0x1p126 && (value < 0.0) != (origin < 0.0);
}
fn scaleWelchDifference(value: f32, origin: f32, power: i32) -> f32 {
  if (power == 0i) {
    return value - origin;
  }
  if (power < 0i && needsWelchScaledSubtraction(value, origin)) {
    return ldexp(value, power) - ldexp(origin, power);
  }
  return ldexp(value - origin, power);
}`,body:`let cell = index;
  ${a.join(`
  `)}
  ${v}
  let alpha = params[paramsOffset + 3u];
  let splitSlice = params[paramsOffset + 4u];
  if (!(splitSlice >= 1.0 && splitSlice <= f32(SLICE_COUNT - 1u))) {
    return;
  }
  let split = u32(splitSlice);
  var count1 = 0u;
  var count2 = 0u;
  var origin1 = 0.0;
  var origin2 = 0.0;
  var sum1 = 0.0;
  var sum2 = 0.0;
  var maximumDifference = 0.0;
  for (var slice = 0u; slice < SLICE_COUNT; slice++) {
    let value = slices[slicesOffset + ${S(`slice`)}];
    if (isMissingAt(cell, slice, value)) {
      continue;
    }
    let firstGroup = slice < split;
    if (firstGroup) {
      if (count1 == 0u) {
        origin1 = value;
      }
      count1++;
    } else {
      if (count2 == 0u) {
        origin2 = value;
      }
      count2++;
    }
    let origin = select(origin2, origin1, firstGroup);
    if (needsWelchScaledSubtraction(value, origin)) {
      // Opposite signs: the larger magnitude bounds the difference within a factor of two.
      maximumDifference = max(maximumDifference, max(abs(value), abs(origin)));
      continue;
    }
    let difference = value - origin;
    maximumDifference = max(maximumDifference, abs(difference));
    if (maximumDifference <= MAXIMUM_UNSCALED_WELCH_SPREAD) {
      if (firstGroup) { sum1 += difference; } else { sum2 += difference; }
    }
  }
  if (count1 < 2u || count2 < 2u) {
    return;
  }
  // The largest centered offset bounds the largest residual within a factor of two.
  // Keep its square in range through the sums and both count divisions (up to 256 slices).
  var differencePower = 0i;
  if (maximumDifference > MAXIMUM_UNSCALED_WELCH_SPREAD ||
      (maximumDifference > 0.0 && maximumDifference < MINIMUM_UNSCALED_WELCH_SPREAD)) {
    differencePower = min(-frexp(maximumDifference).exp, 126i);
    sum1 = 0.0;
    sum2 = 0.0;
    for (var slice = 0u; slice < SLICE_COUNT; slice++) {
      let value = slices[slicesOffset + ${S(`slice`)}];
      if (isMissingAt(cell, slice, value)) {
        continue;
      }
      if (slice < split) {
        sum1 += scaleWelchDifference(value, origin1, differencePower);
      } else {
        sum2 += scaleWelchDifference(value, origin2, differencePower);
      }
    }
  }
  // Center before accumulating: constant groups have exactly zero residuals even
  // when division by their non-power-of-two sample counts is rounded by the GPU.
  let mean1 = sum1 / f32(count1);
  let mean2 = sum2 / f32(count2);
  var squares1 = 0.0;
  var squares2 = 0.0;
  for (var slice = 0u; slice < SLICE_COUNT; slice++) {
    let value = slices[slicesOffset + ${S(`slice`)}];
    if (isMissingAt(cell, slice, value)) {
      continue;
    }
    if (slice < split) {
      let residual = scaleWelchDifference(value, origin1, differencePower) - mean1;
      squares1 += residual * residual;
    } else {
      let residual = scaleWelchDifference(value, origin2, differencePower) - mean2;
      squares2 += residual * residual;
    }
  }
  let errorSquared1 = squares1 / f32(count1 - 1u) / f32(count1);
  let errorSquared2 = squares2 / f32(count2 - 1u) / f32(count2);
  let maximumError = max(errorSquared1, errorSquared2);
  if (!(maximumError > 0.0) || isMissingSample(maximumError)) {
    return;
  }
  var firstContribution = errorSquared1;
  var secondContribution = errorSquared2;
  var standardError = 0.0;
  // Up to 256 slices. Outside these bounds the fourth powers or their divided terms
  // can leave the normal float32 range. Their common scale cancels from the ratio.
  if (maximumError < 0x1p-59 || maximumError > 0x1p62) {
    let scale = select(0x1p-64, 0x1p64, maximumError < 1.0);
    let scaledMaximum = maximumError * scale;
    firstContribution = (errorSquared1 * scale) / scaledMaximum;
    secondContribution = (errorSquared2 * scale) / scaledMaximum;
    standardError = sqrt(maximumError) * sqrt(firstContribution + secondContribution);
  } else {
    standardError = sqrt(errorSquared1 + errorSquared2);
  }
  let errorSquared = firstContribution + secondContribution;
  let denominator = firstContribution * firstContribution / f32(count1 - 1u)
    + secondContribution * secondContribution / f32(count2 - 1u);
  let t = (scaleWelchDifference(origin2, origin1, differencePower) + (mean2 - mean1)) / standardError;
  let degreesOfFreedom = errorSquared * errorSquared / denominator;
  let pValue = studentTTwoSidedP(t, degreesOfFreedom);
  ${c.join(`
  `)}`}))}if(o.senSlope){let n=c*(c-1)/2,a=Math.floor(n/2)+1;C.push(...i(e,this.chunkPlan,{id:`${r}-sen-slope`,operation:x,variant:`sen-slope`,workgroupSize:64,bindings:[...u(),...t.dateAxis?[p(t.dateAxis)]:[],m(`senOut`,o.senSlope,`f32`)],invocationCount:s,declarations:t.dateAxis?`${_}\n${g(this.ticksPerYear,c)}`:_,body:`let cell = index;
  senOut[senOutOffset + cell] = quietNan();
  ${v}
  var validCount = 0u;
  for (var slice = 0u; slice < SLICE_COUNT; slice++) {
    if (!isMissingAt(cell, slice, slices[slicesOffset + ${S(`slice`)}])) {
      validCount++;
    }
  }
  if (validCount < 2u) {
    return;
  }
  let pairCount = validCount * (validCount - 1u) / 2u;
  let heapSize = pairCount / 2u + 1u;
  var heap: array<f32, ${a}>;
  var size = 0u;
  for (var i = 0u; i < SLICE_COUNT; i++) {
    let valueI = slices[slicesOffset + ${S(`i`)}];
    if (isMissingAt(cell, i, valueI)) {
      continue;
    }
    for (var j = i + 1u; j < SLICE_COUNT; j++) {
      let valueJ = slices[slicesOffset + ${S(`j`)}];
      if (isMissingAt(cell, j, valueJ)) {
        continue;
      }
      let slope = (valueJ - valueI) / ${t.dateAxis?`rasterYearsBetween(j, i)`:`f32(j - i)`};
      if (size < heapSize) {
        var child = size;
        size++;
        heap[child] = slope;
        loop {
          if (child == 0u) { break; }
          let parent = (child - 1u) / 2u;
          if (heap[parent] >= heap[child]) { break; }
          let swapped = heap[parent];
          heap[parent] = heap[child];
          heap[child] = swapped;
          child = parent;
        }
      } else if (slope < heap[0]) {
        heap[0] = slope;
        var parent = 0u;
        loop {
          let left = 2u * parent + 1u;
          if (left >= size) { break; }
          var larger = left;
          if (left + 1u < size && heap[left + 1u] > heap[left]) { larger = left + 1u; }
          if (heap[parent] >= heap[larger]) { break; }
          let swapped = heap[parent];
          heap[parent] = heap[larger];
          heap[larger] = swapped;
          parent = larger;
        }
      }
    }
  }
  var median = heap[0];
  if (pairCount % 2u == 0u) {
    var secondLargest = heap[1];
    if (size > 2u) { secondLargest = max(secondLargest, heap[2]); }
    median = 0.5 * (heap[0] + secondLargest);
  }
  senOut[senOutOffset + cell] = median;`}))}let E=o.mannKendallS||o.mannKendallZ||o.mannKendallP,D=o.significance&&this.significanceSource===`mann-kendall`;if(E||D){let n=[...u()],a=[],c=[];D&&n.push(l(`params`,t.parameters)),o.mannKendallS&&(n.push(m(`sOut`,o.mannKendallS,`i32`)),a.push(`sOut[sOutOffset + cell] = 0;`),c.push(`sOut[sOutOffset + cell] = score;`)),o.mannKendallZ&&(n.push(m(`zOut`,o.mannKendallZ,`f32`)),a.push(`zOut[zOutOffset + cell] = quietNan();`),c.push(`zOut[zOutOffset + cell] = z;`)),o.mannKendallP&&(n.push(m(`pOut`,o.mannKendallP,`f32`)),a.push(`pOut[pOutOffset + cell] = quietNan();`),c.push(`pOut[pOutOffset + cell] = pValue;`)),D&&(n.push(m(`significanceOut`,o.significance,`u32`)),a.push(`significanceOut[significanceOutOffset + cell] = 0u;`),c.push(`if (pValue < params[paramsOffset + 3u] && score != 0) {
    significanceOut[significanceOutOffset + cell] = select(2u, 1u, score > 0);
  }`)),C.push(...i(e,this.chunkPlan,{id:`${r}-mann-kendall`,operation:x,variant:`mann-kendall`,workgroupSize:64,bindings:n,invocationCount:s,declarations:`${_}\n${f}`,body:`let cell = index;
  ${a.join(`
  `)}
  ${v}
  var validCount = 0u;
  var score = 0;
  var tieTerm = 0u;
  for (var i = 0u; i < SLICE_COUNT; i++) {
    let valueI = slices[slicesOffset + ${S(`i`)}];
    if (isMissingAt(cell, i, valueI)) {
      continue;
    }
    validCount++;
    var seenBefore = false;
    for (var k = 0u; k < i; k++) {
      // An earlier observation that is masked out does not start a tie group.
      if (isObservationValid(cell, k) && slices[slicesOffset + ${S(`k`)}] == valueI) {
        seenBefore = true;
      }
    }
    var tied = 1u;
    for (var j = i + 1u; j < SLICE_COUNT; j++) {
      let valueJ = slices[slicesOffset + ${S(`j`)}];
      if (isMissingAt(cell, j, valueJ)) {
        continue;
      }
      if (valueJ > valueI) {
        score += 1;
      } else if (valueJ < valueI) {
        score -= 1;
      } else {
        tied++;
      }
    }
    if (!seenBefore && tied > 1u) {
      tieTerm += tied * (tied - 1u) * (2u * tied + 5u);
    }
  }
  if (validCount < 2u) {
    return;
  }
  let varianceNumerator = validCount * (validCount - 1u) * (2u * validCount + 5u) - tieTerm;
  var z = 0.0;
  var pValue = 1.0;
  if (varianceNumerator > 0u) {
    let standardDeviation = sqrt(f32(varianceNumerator) / 18.0);
    let correctedScore = select(select(0, score + 1, score < 0), score - 1, score > 0);
    z = f32(correctedScore) / standardDeviation;
    pValue = erfcValue(abs(z) * 0.70710678118);
  }
  ${c.join(`
  `)}`}))}return C}};export{_ as n,O as t};