import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{C as n,O as r,_ as i,v as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as o,d as s,s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as l,r as u}from"./wgsl-common-BKrfDSni.js";import{t as d}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{a as f,i as p,r as m,t as h}from"./neural-kernel-D38m0asm.js";var g=`
${d}
fn relativeWeight(score: f32, maximum: f32) -> PlanarDistanceValue {
  if (score < 0.0 && maximum > 0.0 && (score <= -0x1p127f || maximum >= 0x1p127f)) {
    return PlanarDistanceValue(0.0, 0);
  }
  let difference = score - maximum;
  if (difference >= -70.0) { return getPlanarDistanceValue(exp(difference), 0); }
  // Even the largest float32 value times a uint32 mass cannot contribute here.
  if (difference <= -256.0) { return PlanarDistanceValue(0.0, 0); }
  let exponent = floor(difference * 1.4426950408889634);
  let significand = exp(fma(-exponent, 0.6931471805599453, difference));
  return getPlanarDistanceValue(significand, i32(exponent));
}

fn attentionWeightMass(weight: PlanarDistanceValue) -> f32 {
  return ldexp(weight.significand, weight.exponent);
}

fn normalizeAttentionValue(weighted: PlanarDistanceValue, mass: f32, magnitude: f32) -> f32 {
  let value = getPlanarDistanceValue(weighted.significand / mass, weighted.exponent);
  if (value.significand == 0.0 || value.exponent < -149) { return 0.0; }
  // Roundoff in the weights and sums can put the average above its largest input.
  // Clamp before converting to float32, where such an overshoot could overflow.
  let bound = frexp(magnitude);
  if (value.exponent > bound.exp ||
      (value.exponent == bound.exp && abs(value.significand) > bound.fract)) {
    return sign(value.significand) * magnitude;
  }
  let firstExponent = min(value.exponent, PLANAR_MAXIMUM_CONVERSION_EXPONENT);
  return ldexp(ldexp(value.significand, firstExponent), value.exponent - firstExponent);
}
`;function _(e,t,n,r){let i=Math.ceil(n/2),a=t+3,o=r?t:a,s=r?`word`:`word - 3u`;return{invocationCount:e*i*o,declarations:g,body:`
  let word = index % ${o}u;
  let summary = index / ${o}u;
  let leftTile = (summary % ${i}u) * 2u;
  let left = summariesOffset + ((summary / ${i}u) * ${n}u + leftTile) * ${a}u;
  let rightExists = leftTile + 1u < ${n}u;
  let right = left + ${a}u;
  let leftMass = summaries[left + 1u];
  var rightMass = 0.0;
  var maximum = summaries[left];
  var failed = summaries[left + 2u] != 0.0;
  if (rightExists) {
    rightMass = summaries[right + 1u];
    if (rightMass > 0.0 && (leftMass == 0.0 || summaries[right] > maximum)) {
      maximum = summaries[right];
    }
    failed = failed || summaries[right + 2u] != 0.0;
  }
  var leftRelative = PlanarDistanceValue(0.0, 0);
  var rightRelative = PlanarDistanceValue(0.0, 0);
  if (leftMass > 0.0) { leftRelative = relativeWeight(summaries[left], maximum); }
  if (rightMass > 0.0) { rightRelative = relativeWeight(summaries[right], maximum); }
  let leftWeight = leftMass * attentionWeightMass(leftRelative);
  let rightWeight = rightMass * attentionWeightMass(rightRelative);
  let mass = leftWeight + rightWeight;
  ${r?``:`if (word < 3u) {
    if (word == 0u) { destination[destinationOffset + index] = maximum; }
    if (word == 1u) { destination[destinationOffset + index] = mass; }
    if (word == 2u) { destination[destinationOffset + index] = select(0.0, 1.0, failed); }
    return;
  }`}
  let channel = ${s};
  var result = 0.0;
  if (failed) {
    result = getNaN();
  } else if (mass > 0.0) {
    var leftValue = 0.0;
    var rightValue = 0.0;
    if (leftRelative.significand > 0.0) {
      leftValue = summaries[left + 3u + channel];
      if (leftWeight == 0.0 && !isFiniteValue(leftValue)) { leftValue = 0.0; }
    }
    if (rightRelative.significand > 0.0) {
      rightValue = summaries[right + 3u + channel];
      if (rightWeight == 0.0 && !isFiniteValue(rightValue)) { rightValue = 0.0; }
    }
    if (isFiniteValue(leftValue) && isFiniteValue(rightValue)) {
      let magnitude = max(abs(leftValue), abs(rightValue));
      let leftContribution = multiplyPlanarDistanceValues(
        leftRelative, getPlanarDistanceValue(leftValue, 0));
      let rightContribution = multiplyPlanarDistanceValues(
        rightRelative, getPlanarDistanceValue(rightValue, 0));
      let weighted = addPlanarDistanceValues(
        multiplyPlanarDistanceValues(leftContribution, getPlanarDistanceValue(leftMass, 0)),
        multiplyPlanarDistanceValues(rightContribution, getPlanarDistanceValue(rightMass, 0)));
      result = normalizeAttentionValue(weighted, mass, magnitude);
    } else {
      result = getNaN();
    }
  }
  destination[destinationOffset + index] = result;
`}}var v=16,y=16,b=12;function x(e){return Math.ceil(e/y)*y}function S(e){return x(64*b)+x(8*e)+x(4*e)+x(16)}function C(e,t,n,r){for(let i=Math.min(n,v);i>=2;i--){let n=S(i)+x(i*e*4)+x(i*t*4);if(n<=r)return{keys:i,cached:!0,bytes:n}}let i=Math.min(n,v);return{keys:i,cached:!1,bytes:S(i)}}function w(t,i,o){e(t,i?.type===`webgpu`,`device must be a WebGPU device`);let{batchSize:s,headCount:c,queryCount:l,keyCount:u,queryWidth:d,valueWidth:p}=o,m=s*c*l,h=C(d,p,u,i.limits.maxComputeWorkgroupStorageSize),g=Math.ceil(u/h.keys),_=Math.ceil(Math.log2(g));a(t,3+_);let v=f(t,`attention tile dispatch invocation count`,m,g,64),y=g>1?f(t,`attention summary element count`,m,g,p+3):0;if(y>0){let e=y*Float32Array.BYTES_PER_ELEMENT;n(i,t,`attention summary scratch`,e,`reduce query rows, keys or valueWidth`),r(t,`attention summary scratch byteLength`,e,i.limits.maxBufferSize)}return{tile:h,tileCount:g,mergePasses:_,queryRows:m,leadingScratch:y,invocationCount:Math.max(v,_>1?m*Math.ceil(g/2)*(p+3):0)}}function T(e,t,n,r,i,a){let{tile:d,tileCount:f,queryRows:p,leadingScratch:m}=r,h=n.valueWidth+3,g=f>1?o(e,`${t}-summary-even`,`float32`,m):a,v=f>2?o(e,`${t}-summary-odd`,`float32`,p*Math.ceil(f/2)*h):void 0,y=[c(e,{...E(n,d,f,p),id:`${t}-compute`,operation:t,workgroupSize:64,bindings:[...i,s(`destination`,g,`read_write`)]})],b=g;for(let r=f,i=0;r>1;r=Math.ceil(r/2),i++){let o=r===2,d=o?a:b===g?v:g,f=_(p,n.valueWidth,r,o);y.push(c(e,{...f,id:`${t}-merge-${i}`,operation:t,variant:`fixed-order-summary-merge`,workgroupSize:64,declarations:u+l+f.declarations,bindings:[s(`summaries`,b),s(`destination`,d,`read_write`)]})),b=d}return y}function E(e,t,n,r){let{headCount:i,queryCount:a,keyCount:o,queryWidth:s,valueWidth:c,maskStrides:d,parameters:f,rotary:p}=e,{keys:m,cached:h}=t,_=64/2**Math.ceil(Math.log2(m)),v=r*n,[y,b,x,S]=d??[],C=n>1?c+3:c,w=p?`rotate_query(queryBase, channel, queryRow + queryPositionOffset)`:`query[queryOffset + queryBase + channel]`,T=p?`rotate_key(keyBase, channel, keyRow + keyPositionOffset)`:`key[keyOffset + keyBase + channel]`,E=h?`valueTile[slot * ${c}u + channel]`:`inputValues[inputValuesOffset + ((headBatch * ${o}u + keyStart + slot) * ${c}u) + channel]`;return{invocationCount:v*64,guardIndex:!1,variant:`${h?`cached`:`channel-tiled`}-softmax-${m}`,declarations:`
${l}
${u}
${g}
${p?.declarations??``}
const EXCLUDED_SCORE: u32 = 0xff800000u;
struct DotPartial { value: PlanarDistanceValue, invalid: u32 }
var<workgroup> partials: array<DotPartial, 64>;
var<workgroup> tileScores: array<vec2u, ${m}>;
var<workgroup> probabilities: array<f32, ${m}>;
var<workgroup> summary: vec4f;
${h?`var<workgroup> keyTile: array<f32, ${m*s}>;
var<workgroup> valueTile: array<f32, ${m*c}>;`:``}
`,body:`
  if (workgroupIndex >= ${v}u) { return; }
  let lane = localInvocationIndex;
  let outputRow = workgroupIndex / ${n}u;
  let headBatch = outputRow / ${a}u;
  let queryRow = outputRow % ${a}u;
  let keyStart = (workgroupIndex % ${n}u) * ${m}u;
  let tileLength = min(${m}u, ${o}u - keyStart);
  let defaultScale = inverseSqrt(f32(${s}u));
  ${f?`let scaleWord = parameters[parametersOffset];
  let scale = select(bitcast<f32>(scaleWord), defaultScale, scaleWord == 0u);`:`let scale = defaultScale;`}
  ${p?`let queryPositionOffset = ${f?`parameters[parametersOffset + 1u]`:`0u`};
  let keyPositionOffset = ${f?`parameters[parametersOffset + 2u]`:`0u`};
  let validPositions = queryPositionOffset <= ${p.positionCount-a}u &&
    keyPositionOffset <= ${p.positionCount-o}u;`:`let validPositions = true;`}
  let validParameters = validPositions && isFiniteValue(scale) && scale >= 0x1p-126f;
  let queryBase = outputRow * ${s}u;
  ${h?`for (var word = lane; word < tileLength * ${s}u; word += 64u) {
    let keyRow = keyStart + word / ${s}u;
    let channel = word % ${s}u;
    let keyBase = (headBatch * ${o}u + keyRow) * ${s}u;
    if (validPositions) { keyTile[word] = ${T}; }
  }
  for (var word = lane; word < tileLength * ${c}u; word += 64u) {
    let keyRow = keyStart + word / ${c}u;
    let channel = word % ${c}u;
    valueTile[word] = inputValues[inputValuesOffset + (headBatch * ${o}u + keyRow) * ${c}u + channel];
  }
  workgroupBarrier();`:``}

  let localKey = lane / ${_}u;
  let channelLane = lane % ${_}u;
  let keyRow = keyStart + localKey;
  var adjustment = 0.0;
  ${d?`if (localKey < tileLength) {
    let maskIndex = (headBatch / ${i}u) * ${y}u + (headBatch % ${i}u) * ${b}u +
      queryRow * ${x}u + keyRow * ${S}u;
    adjustment = mask[maskOffset + maskIndex];
  }`:``}
  let included = localKey < tileLength && bitcast<u32>(adjustment) != EXCLUDED_SCORE;
  var accumulator = PlanarDistanceValue(0.0, 0);
  var invalid = 0u;
  if (included && validParameters) {
    ${h?``:`let keyBase = (headBatch * ${o}u + keyRow) * ${s}u;`}
    for (var channel = channelLane; channel < ${s}u; channel += ${_}u) {
      let querySample = ${w};
      let keySample = ${h?`keyTile[localKey * ${s}u + channel]`:T};
      if (isFiniteValue(querySample) && isFiniteValue(keySample)) {
        let product = multiplyPlanarDistanceValues(getPlanarDistanceValue(querySample, 0), getPlanarDistanceValue(keySample, 0));
        accumulator = addPlanarDistanceValues(accumulator, product);
      } else {
        invalid = 1u;
      }
    }
  }
  partials[lane] = DotPartial(accumulator, invalid);
  workgroupBarrier();
  for (var distance = ${_/2>=1?_/2:0}u; distance > 0u; distance >>= 1u) {
    if (channelLane < distance) {
      let first = partials[lane];
      let second = partials[lane + distance];
      partials[lane] = DotPartial(addPlanarDistanceValues(first.value, second.value), first.invalid | second.invalid);
    }
    workgroupBarrier();
  }
  if (channelLane == 0u && localKey < tileLength) {
    var score = 0.0;
    var status = 0u;
    if (included && validParameters) {
      status = 2u;
      if (partials[lane].invalid == 0u && isFiniteValue(adjustment)) {
        let scaled = multiplyPlanarDistanceValues(partials[lane].value, getPlanarDistanceValue(scale, 0));
        // The finite mask term cancels when it is the same for every key in the row.
        let adjusted = ${S?`addPlanarDistanceValues(scaled, getPlanarDistanceValue(adjustment, 0))`:`scaled`};
        if (adjusted.exponent <= 128) {
          score = convertPlanarDistanceValue(adjusted);
          if (isFiniteValue(score)) { status = 1u; }
        }
      }
    }
    tileScores[localKey] = vec2u(bitcast<u32>(score), status);
  }
  workgroupBarrier();
  let destinationBase = destinationOffset + workgroupIndex * ${C}u;
  if (lane == 0u) {
    var maximum = 0.0;
    var found = false;
    var failed = !validParameters;
    for (var slot = 0u; slot < tileLength; slot++) {
      let score = tileScores[slot];
      if (score.y == 2u) { failed = true; }
      if (score.y == 1u) {
        let logit = bitcast<f32>(score.x);
        if (!found || logit > maximum) { maximum = logit; }
        found = true;
      }
    }
    for (var slot = 0u; slot < tileLength; slot++) {
      let score = tileScores[slot];
      var weight = PlanarDistanceValue(0.0, 0);
      if (score.y == 1u) { weight = relativeWeight(bitcast<f32>(score.x), maximum); }
      probabilities[slot] = attentionWeightMass(weight);
      tileScores[slot] = vec2u(bitcast<u32>(weight.significand), bitcast<u32>(weight.exponent));
    }
    // Small probability masses can join each other before encountering the maximum
    // weight of one. Keep the decomposed weights for the numerator.
    for (var stride = 1u; stride < tileLength; stride *= 2u) {
      for (var slot = 0u; slot + stride < tileLength; slot += stride * 2u) {
        probabilities[slot] += probabilities[slot + stride];
      }
    }
    let mass = probabilities[0];
    summary = vec4f(maximum, mass, select(0.0, 1.0, failed), 0.0);
    ${n>1?`destination[destinationBase] = maximum;
    destination[destinationBase + 1u] = mass;
    destination[destinationBase + 2u] = summary.z;`:``}
  }
  workgroupBarrier();
  for (var channel = lane; channel < ${c}u; channel += 64u) {
    var result = 0.0;
    if (summary.z != 0.0) {
      result = getNaN();
    } else if (summary.y > 0.0) {
      var magnitude = 0.0;
      var finiteValues = true;
      var weighted = PlanarDistanceValue(0.0, 0);
      for (var slot = 0u; slot < tileLength; slot++) {
        let bits = tileScores[slot];
        let weight = PlanarDistanceValue(bitcast<f32>(bits.x), bitcast<i32>(bits.y));
        if (weight.significand > 0.0) {
          let value = ${E};
          if (isFiniteValue(value)) {
            magnitude = max(magnitude, abs(value));
            let contribution = multiplyPlanarDistanceValues(weight, getPlanarDistanceValue(value, 0));
            weighted = addPlanarDistanceValues(weighted, contribution);
          } else if (attentionWeightMass(weight) > 0.0) {
            finiteValues = false;
          }
        }
      }
      if (finiteValues) {
        result = normalizeAttentionValue(weighted, summary.y, magnitude);
      } else {
        result = getNaN();
      }
    }
    destination[destinationBase + ${n>1?3:0}u + channel] = result;
  }
`}}function D(n,r,a,o){e(n,!!r,`rotary must supply cosine and sine tables`);let{rotaryWidth:s,positionCount:c,cosine:l,sine:u,pairing:d=`split-half`}=t(r,[`rotaryWidth`,`positionCount`,`cosine`,`sine`,`pairing`]);i(n,`rotary.rotaryWidth`,s,2,a),e(n,s%2==0,`rotary.rotaryWidth must be even`),i(n,`rotary.positionCount`,c,1,h),e(n,d===`split-half`||d===`interleaved`,`rotary.pairing must be split-half or interleaved`);for(let[t,r]of Object.entries(o))e(n,r<=c,`${t} sequence length must be at most rotary.positionCount (${c})`);let m=s/2,g=f(n,`rotary table element count`,c,m),_=[p(n,`rotary.cosine`,l,`float32`,g),p(n,`rotary.sine`,u,`float32`,g)],v=d===`interleaved`?`let first = channel % 2u == 0u;
       let partner = channel ^ 1u;
       let pair = channel / 2u;`:`let first = channel < ${m}u;
       let pair = channel % ${m}u;
       let partner = select(pair, pair + ${m}u, first);`;return{bindings:_,positionCount:c,declarations:Object.keys(o).map(e=>`
fn rotate_${e}(base: u32, channel: u32, position: u32) -> f32 {
  let value = ${e}[${e}Offset + base + channel];
  if (channel >= ${s}u) { return value; }
  ${v}
  let coefficient = position * ${m}u + pair;
  let partnerValue = ${e}[${e}Offset + base + partner];
  return value * cosine[cosineOffset + coefficient] +
    select(partnerValue, -partnerValue, first) * sine[sineOffset + coefficient];
}`).join(`
`)}}var O=class extends m{constructor(n){let{id:r=`neural-flash-attention`,device:a,output:o,batchSize:s,headCount:c,queryCount:l,keyCount:u,queryWidth:d,valueWidth:m,query:g,key:_,inputValues:v,mask:y,parameters:b,rotary:x}=t(n,[`id`,`device`,`output`,`batchSize`,`headCount`,`queryCount`,`keyCount`,`queryWidth`,`valueWidth`,`query`,`key`,`inputValues`,`mask`,`parameters`,`rotary`]),S={batchSize:s,headCount:c,queryCount:l,keyCount:u,queryWidth:d,valueWidth:m};for(let[e,t]of Object.entries(S))i(r,e,t,1,h);let C=[p(r,`query`,g,`float32`,f(r,`query element count`,s,c,l,d)),p(r,`key`,_,`float32`,f(r,`key element count`,s,c,u,d)),p(r,`inputValues`,v,`float32`,f(r,`inputValues element count`,s,c,u,m))],E=f(r,`output.values element count`,s,c,l,m),O;if(y!==void 0){e(r,!!y,`mask must supply a values view`);let n=[s,c,l,u],{values:i,shape:a=n}=t(y,[`values`,`shape`]);e(r,Array.isArray(a)&&a.length===4,`mask.shape must contain four dimensions`);let o=[...a];for(let[t,i]of n.entries()){let n=o[t];e(r,n===1||n===i,`mask.shape[${t}] must be 1 or ${i}`)}let d=f(r,`mask element count`,...o);C.push(p(r,`mask`,i,`float32`,d)),O=o.map((e,t)=>e===1?0:o.slice(t+1).reduce((e,t)=>e*t,1))}b!==void 0&&C.push(p(r,`parameters`,b,`uint32`,3));let k;if(x!==void 0){e(r,!!x,`rotary must supply a table`);let{table:n}=t(x,[`table`]),{declarations:i,positionCount:a,bindings:o}=D(r,n,d,{query:l,key:u});k={declarations:i,positionCount:a},C.push(...o)}let A={...S,maskStrides:O,parameters:b!==void 0,rotary:k},j=w(r,a,A);super(r,a,o,E,{bindings:C,workgroupSize:[64,1],workgroupStorageBytes:j.tile.bytes,invocationCount:j.invocationCount,computeNodeCount:1+j.mergePasses,createProducer:e=>({getCommandNodes:t=>T(t,r,A,j,C,e)})})}};export{D as n,w as r,O as t};