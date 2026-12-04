import{C as e,N as t,_ as n,j as r,v as i,w as a,x as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as s}from"./dist-DkmyNt-b.js";import{d as c,g as l,n as u}from"./construction-snapshot-DoJVhTks.js";import{i as d,r as f}from"./analysis-validation-error-CvcPbFHS.js";import{i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as m}from"./gpu-reduction-3lRYdrui.js";import{a as h,d as g,s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as v}from"./wgsl-common-BKrfDSni.js";import{t as y}from"./gpu-matmul-BAxBjl_e.js";import{t as b}from"./gpu-sort-DJW-ayr2.js";import{t as x}from"./gpu-scan-DYqXBYCv.js";import{n as S}from"./neural-kernel-D38m0asm.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{Es as T}from"./entry-preview-BpX85BBF.js";var E=`image-feature-match-lightglue`;function D(e={}){let t={detectionThreshold:e.detectionThreshold??.01,matchThreshold:e.matchThreshold??.1,depthConfidence:e.depthConfidence??.95,widthConfidence:e.widthConfidence??.99};for(let[e,n]of Object.entries(t))o(E,e,n,0,1);return Float32Array.of(...Object.values(t))}function O(e){let t=0,n=new Map;for(let r of e){let e=r.shape.reduce((e,t)=>e*t,1);n.set(r.name,{...r,offset:t,length:e}),t+=e}return{length:t,entries:n,get(e){let t=n.get(e);if(!t)throw Error(`${E}: unknown checkpoint tensor ${e}`);return t}}}function k(e,t,n,r,i=!0){let a={name:`${e}.w`,shape:[n,t,r,r]};return i?[a,{name:`${e}.b`,shape:[n]}]:[a]}var A=O([...k(`block1.conv1`,3,16,3),...k(`block1.conv2`,16,16,3),...[32,64,128].flatMap((e,t)=>{let n=`block${t+2}`,r=e/2;return[...k(`${n}.conv1`,r,e,3),...k(`${n}.conv2`,e,e,3),...k(`${n}.down`,r,e,1),...t===0?[]:[...k(`${n}.conv1.offset`,r,18,3),...k(`${n}.conv2.offset`,e,18,3)]]}),...[16,32,64,128].flatMap((e,t)=>[...k(`agg${t+1}`,e,32,1,!1),...k(`score.in${t+1}`,32,8,1,!1)]),...k(`score.c1`,8,4,3,!1),...k(`score.c2`,4,4,3,!1),...k(`score.c3`,4,1,3,!1),...k(`desc.offset1`,128,32,3),...k(`desc.offset2`,32,32,1),{name:`desc.sf.w`,shape:[128,128]},{name:`desc.agg.w`,shape:[2048,128]}]),j=256;function M(e,t,n,r){return[{name:`${e}.weight`,shape:[n,t],transpose:r},{name:`${e}.bias`,shape:[n]}]}function N(e){return[...M(`${e}.ffn.0`,j*2,j*2),{name:`${e}.ffn.1.weight`,shape:[j*2]},{name:`${e}.ffn.1.bias`,shape:[j*2]},...M(`${e}.ffn.3`,j*2,j)]}var ee=O([...M(`input_proj`,128,j,!0),{name:`posenc.Wr.weight`,shape:[32,2]}]),te=Array.from({length:9},(e,t)=>{let n=`transformers.${t}.self_attn`,r=`transformers.${t}.cross_attn`;return O([...M(`${n}.Wqkv`,j,j*3),...M(`${n}.out_proj`,j,j),...N(n),...M(`${r}.to_qk`,j,j),...M(`${r}.to_v`,j,j),...M(`${r}.to_out`,j,j),...N(r),...t+1===9?[]:M(`token_confidence.${t}.token.0`,j,1)])}),P=O(Array.from({length:9},(e,t)=>[...M(`log_assignment.${t}.final_proj`,j,j),...M(`log_assignment.${t}.matchability`,j,1)]).flat()),ne=P.length/9,F=`
fn smallExpm1(value: f32) -> f32 {
  return value * (1.0 + value * (0.5 + value *
    (0.1666666667 + value * (0.0416666667 + value * 0.0083333333))));
}`,I=F+`
fn selu(value: f32) -> f32 {
  if (value > 0.0) { return 1.0507009873554805 * value; }
  var exponentialMinusOne: f32;
  if (value >= -0.0625) {
    exponentialMinusOne = smallExpm1(value);
  } else {
    exponentialMinusOne = exp(value) - 1.0;
  }
  return 1.0507009873554805 * 1.6732632423543772 * exponentialMinusOne;
}`,re=`fn sigmoid(value: f32) -> f32 {
  let exponential = exp(-abs(value));
  return select(exponential, 1.0, value >= 0.0) / (1.0 + exponential);
}`;function L(e,t){let{width:n,height:r,channels:i}=t;return`
fn load_${e}(point: vec2i, channel: u32) -> f32 {
  if (any(point < vec2i(0)) || any(point >= vec2i(${n}, ${r}))) { return 0.0; }
  return ${e}[${e}Offset + (u32(point.y) * ${n}u + u32(point.x)) * ${i}u + channel];
}
fn sample_${e}(point: vec2f, channel: u32) -> f32 {
  let corner = vec2i(floor(point));
  let fraction = fract(point);
  return mix(
    mix(load_${e}(corner, channel), load_${e}(corner + vec2i(1, 0), channel), fraction.x),
    mix(load_${e}(corner + vec2i(0, 1), channel), load_${e}(corner + vec2i(1, 1), channel), fraction.x),
    fraction.y);
}`}function ie(e){return`
struct AlikedNormalizedComponent { value: f32, valid: bool }
var<workgroup> normMagnitudeBits: array<u32, ${e}>;
var<workgroup> normSquares: array<f32, ${e}>;
fn normalizeAliked(value: f32, lane: u32) -> AlikedNormalizedComponent {
  // Unsigned magnitude encodings order finite, infinite, and NaN components without a float sentinel.
  normMagnitudeBits[lane] = bitcast<u32>(value) & 0x7fffffffu;
  workgroupBarrier();
  for (var stride = ${e/2}u; stride != 0u; stride >>= 1u) {
    if (lane < stride) {
      normMagnitudeBits[lane] = max(normMagnitudeBits[lane], normMagnitudeBits[lane + stride]);
    }
    workgroupBarrier();
  }
  let magnitudeBits = normMagnitudeBits[0];
  let usable = magnitudeBits != 0u && magnitudeBits < 0x7f800000u;
  let scale = bitcast<f32>(select(0x3f800000u, magnitudeBits, usable));
  let finiteValue = select(0.0, value, usable);
  let scaled = finiteValue / scale;
  normSquares[lane] = scaled * scaled;
  workgroupBarrier();
  for (var stride = ${e/2}u; stride != 0u; stride >>= 1u) {
    if (lane < stride) { normSquares[lane] += normSquares[lane + stride]; }
    workgroupBarrier();
  }
  let denominator = sqrt(normSquares[0]);
  let valid = usable && scale > 1e-12 / max(denominator, 1.0);
  var component = 0.0;
  if (valid) {
    component = scaled / denominator;
  } else {
    component = finiteValue / 1e-12;
  }
  return AlikedNormalizedComponent(component, valid);
}`}function ae(e,t,n,r){return`(${e} * vec2f(${t.width-1}.0 / ${n-1}.0, ${t.height-1}.0 / ${r-1}.0))`}var oe=32,R=64;function z(e,t,n,r){let{graph:i,nodes:a,kernel:o,reduce:s,copy:c,gate:l,observe:u}=e,d=(n,r)=>e.floats(`${t}-${n}`,r),f=(n,r)=>e.words(`${t}-${n}`,r),p=n[t],{width:m,height:h,paddedWidth:g,paddedHeight:_,left:x,top:S}=p,C=m*h,{keypointCount:w,parameters:T}=n,E=n.weights.aliked,D=n.output[t],O=e=>`${t}-${e}`,k=(e,t,n,r)=>({width:t,height:n,channels:r,view:d(e,t*n*r)}),j=f(`invalid-pixels`,C),M=f(`invalid-count`,1),N=p.bands.flatMap((e,t)=>[W(`band${t}`,e.values),...e.validity?[W(`valid${t}`,e.validity)]:[]]),ee=p.bands.map((e,t)=>{let n=`band${t}[band${t}Offset + index]`;return`(isFiniteValue(${n}) && ${n} >= 0.0 && ${n} <= 1.0${e.validity?` && valid${t}[valid${t}Offset + index] != 0u`:``})`});o(O(`flag-invalid-pixels`),{invocationCount:C,bindings:[...N,W(`invalidOut`,j,`read_write`)],declarations:v,body:`invalidOut[invalidOutOffset + index] = select(1u, 0u, ${ee.join(` && `)});`}),s(O(`invalid-pixel-count`),j,M,`sum`);let te=k(`rgb`,g,_,3);o(O(`replicate-pad`),{invocationCount:g*_,bindings:[...p.bands.map((e,t)=>W(`band${t}`,e.values)),W(`invalidCount`,M),W(`result`,te.view,`read_write`)],body:`
  let x = u32(clamp(i32(index % ${g}u) - ${x}, 0, ${m-1}));
  let y = u32(clamp(i32(index / ${g}u) - ${S}, 0, ${h-1}));
  let pixel = y * ${m}u + x;
  let base = resultOffset + index * 3u;
  if (invalidCount[invalidCountOffset] != 0u) {
    result[base] = 0.0; result[base + 1u] = 0.0; result[base + 2u] = 0.0;
    return;
  }
  ${[0,1,2].map(e=>{let t=p.bands.length===1?0:e;return`result[base + ${e}u] = band${t}[band${t}Offset + pixel];`}).join(`
  `)}`});function P(e,t,n=``,r,i){let a=A.get(`${e}.w`),s=A.entries.get(`${e}.b`),[c,l,d]=a.shape,f=Math.floor(d/2),p=k(e,t.width,t.height,c),m=Math.max(t.width,t.height)/4,h=[L(`source`,t),I,re].join(`
`);return o(O(e),{invocationCount:p.view.length,bindings:[W(`source`,t.view),W(`weight`,E),...r?[W(`residual`,r.view)]:[],...i?[W(`offsets`,i.view)]:[],W(`result`,p.view,`read_write`)],declarations:h,body:`
  let pixel = index / ${c}u;
  let outputChannel = index % ${c}u;
  let point = vec2i(i32(pixel % ${t.width}u), i32(pixel / ${t.width}u));
  var value = ${s?`weight[weightOffset + ${s.offset}u + outputChannel]`:`0.0`};
  for (var position = 0u; position < ${d**2}u; position++) {
    let field = point + vec2i(i32(position % ${d}u) - ${f}, i32(position / ${d}u) - ${f});
    ${i?`
    let offsetBase = offsetsOffset + pixel * 18u + position * 2u;
    let offset = clamp(vec2f(offsets[offsetBase + 1u], offsets[offsetBase]),
      vec2f(-${m.toFixed(2)}), vec2f(${m.toFixed(2)}));
    let warped = vec2f(field) + offset;`:``}
    for (var channel = 0u; channel < ${l}u; channel++) {
      let coefficient = weight[weightOffset + ${a.offset}u + (outputChannel * ${l}u + channel) * ${d**2}u + position];
      value += coefficient * ${i?`sample_source(warped, channel)`:`load_source(field, channel)`};
    }
  }
  ${r?`value += residual[residualOffset + index];`:``}
  result[resultOffset + index] = ${n?`${n}(value)`:`value`};`}),i&&u(O(`${e}-deformed`),p.view),p}function ne(e,t,n){let{channels:r}=t,i=k(e,t.width/n,t.height/n,r);return o(O(e),{invocationCount:i.view.length,bindings:[W(`source`,t.view),W(`result`,i.view,`read_write`)],body:`
  let pixel = index / ${r}u;
  let channel = index % ${r}u;
  let base = ((pixel / ${i.width}u) * ${t.width}u + pixel % ${i.width}u) * ${n}u;
  var value = 0.0;
  for (var y = 0u; y < ${n}u; y++) {
    for (var x = 0u; x < ${n}u; x++) {
      value += source[sourceOffset + (base + y * ${t.width}u + x) * ${r}u + channel];
    }
  }
  result[resultOffset + index] = value / ${n**2}.0;`}),i}let F=[P(`block1.conv2`,P(`block1.conv1`,te,`selu`),`selu`)];for(let[e,t]of[2,4,4].entries()){let n=`block${e+2}`,r=ne(`${n}-average`,F[e],t),i=P(`${n}.down`,r);function a(t,n,r){return P(t,n,`selu`,r,e===0?void 0:P(`${t}.offset`,n))}F.push(a(`${n}.conv2`,a(`${n}.conv1`,r),i))}let z=F.map((e,t)=>{let n=P(`agg${t+1}`,e,`selu`);return u(O(`branch-${t}`),n.view),n}),se=z.map((e,t)=>P(`score.in${t+1}`,e)),ce=k(`score-sum`,g,_,8);o(O(`score-align-and-sum`),{invocationCount:ce.view.length,bindings:[...se.map((e,t)=>W(`branch${t}`,e.view)),W(`result`,ce.view,`read_write`)],declarations:[I,...se.map((e,t)=>L(`branch${t}`,e))].join(`
`),body:`
  let pixel = index / 8u;
  let point = vec2f(f32(pixel % ${g}u), f32(pixel / ${g}u));
  let channel = index % 8u;
  result[resultOffset + index] = selu(${se.map((e,t)=>`sample_branch${t}(${ae(`point`,e,g,_)}, channel)`).join(` + `)});`});let le=P(`score.c3`,P(`score.c2`,P(`score.c1`,ce,`selu`),`selu`),`sigmoid`),B=k(`score`,m,h,1);o(O(`crop-score`),{invocationCount:C,bindings:[W(`source`,le.view),W(`result`,B.view,`read_write`)],body:`result[resultOffset + index] = source[sourceOffset + (index / ${m}u + ${S}u) * ${g}u + index % ${m}u + ${x}u];`}),u(O(`score`),B.view);let ue=e=>`
  let center = vec2i(i32(index % ${m}u), i32(index / ${m}u));
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let point = center + vec2i(dx, dy);
      if (any(point < vec2i(0)) || any(point >= vec2i(${m}, ${h}))) { continue; }
      let neighbor = u32(point.y) * ${m}u + u32(point.x);
      ${e}
    }
  }`;function de(e,t,n,r){let i=f(e,C);return o(O(e),{invocationCount:C,bindings:[W(`values`,t),...n&&r?[W(`previous`,n),W(`suppression`,r)]:[],W(`flags`,i,`read_write`)],body:`
  let value = values[valuesOffset + index];
  var best = value;
  ${ue(`best = max(best, values[valuesOffset + neighbor]);`)}
  flags[flagsOffset + index] = ${n&&r?`previous[previousOffset + index] | select(0u, 1u, value == best && suppression[suppressionOffset + index] == 0u)`:`select(0u, 1u, value == best)`};`}),i}let V=de(`nms-initial`,B.view);for(let e=0;e<2;e++){let t=f(`nms-suppression-${e}`,C),n=d(`nms-remaining-${e}`,C);o(O(`nms-suppress-${e}`),{invocationCount:C,bindings:[W(`values`,B.view),W(`maxima`,V),W(`suppression`,t,`read_write`),W(`remaining`,n,`read_write`)],body:`
  var suppressed = 0u;
  ${ue(`suppressed |= maxima[maximaOffset + neighbor];`)}
  suppression[suppressionOffset + index] = suppressed;
  remaining[remainingOffset + index] = select(values[valuesOffset + index], 0.0, suppressed != 0u);`}),V=de(`nms-maxima-${e}`,n,V,t)}let H=f(`detector-keys`,C),U=f(`detector-rows`,C),fe=d(`detector-nms`,C),pe=f(`eligible-rows`,C);o(O(`score-border`),{invocationCount:C,bindings:[W(`score`,B.view),W(`maxima`,V),W(`invalidCount`,M),W(`parameterValid`,r),W(`eligible`,fe,`read_write`),W(`eligibleRows`,pe,`read_write`),W(`keys`,H,`read_write`),W(`rows`,U,`read_write`)],declarations:v,body:`
  let x = index % ${m}u;
  let y = index / ${m}u;
  let inside = x >= 2u && x < ${m-2}u && y >= 2u && y < ${h-2}u;
  let confidence = score[scoreOffset + index];
  let candidate = inside && invalidCount[invalidCountOffset] == 0u &&
    parameterValid[parameterValidOffset] != 0u && maxima[maximaOffset + index] != 0u &&
    isFiniteValue(confidence) && confidence > 0.0;
  let value = select(0.0, confidence, candidate);
  eligible[eligibleOffset + index] = value;
  eligibleRows[eligibleRowsOffset + index] = select(0u, 1u, candidate);
  keys[keysOffset + index] = bitcast<u32>(value);
  rows[rowsOffset + index] = index;`}),u(O(`nms`),fe);let me=f(`sorted-keys`,C),G=f(`sorted-rows`,C);a.push(...new b({id:`${n.id}-${O(`sort`)}`,keys:H,values:U,outputKeys:me,outputValues:G,direction:`descending`,algorithm:`bitonic`}).getCommandNodes(i));let K=d(`score-deviations`,C);o(O(`center-scores`),{invocationCount:C,bindings:[W(`score`,B.view),W(`deviations`,K,`read_write`)],body:`deviations[deviationsOffset + index] = score[scoreOffset + index] - score[scoreOffset];`});let he=d(`score-deviation-sum`,1);s(O(`score-sum-reduce`),K,he,`sum`);let q=f(`accepted`,C);o(O(`detect-threshold`),{invocationCount:C,bindings:[W(`sumIn`,he),W(`parameters`,T),W(`sorted`,me),W(`sortedRows`,G),W(`eligibleRows`,pe),W(`deviations`,K),W(`accepted`,q,`read_write`)],body:`
  let threshold = parameters[parametersOffset];
  let originalRow = sortedRows[sortedRowsOffset + index];
  let meanDeviation = sumIn[sumInOffset] / ${C}.0;
  let aboveCutoff = select(
    deviations[deviationsOffset + originalRow] > meanDeviation,
    bitcast<f32>(sorted[sortedOffset + index]) > threshold,
    bitcast<f32>(sorted[sortedOffset]) > threshold);
  accepted[acceptedOffset + index] = select(0u, 1u, eligibleRows[eligibleRowsOffset + originalRow] != 0u && aboveCutoff);`});let ge=f(`required`,1),J=f(`count`,1);s(O(`accepted-count`),q,ge,`sum`),o(O(`clamp-count`),{invocationCount:1,bindings:[W(`required`,ge),W(`count`,J,`read_write`)],body:`count[countOffset] = min(required[requiredOffset], ${w}u);`}),c(O(`output-required-count`),ge,D.status.requiredCount),c(O(`output-count`),J,D.status.count),c(O(`output-invalid-count`),M,D.status.invalidCount),o(O(`output-detection-overflow`),{invocationCount:1,bindings:[W(`required`,ge),W(`overflow`,D.status.overflow,`read_write`)],body:`overflow[overflowOffset] = select(0u, 1u, required[requiredOffset] > ${w}u);`});function _e(e,t,n){return l(O(e),J,0,w,n,t)}let Y=d(`coordinates`,w*2),X=d(`keypoint-scores`,w);o(O(`dkd-refine`),{..._e(`dkd-gate`,R,1),invocationCount:w,workgroupSize:R,bindings:[W(`sorted`,G),W(`count`,J),W(`score`,B.view),W(`coordinates`,Y,`read_write`),W(`scores`,X,`read_write`)],declarations:L(`score`,B),body:`
  if (index >= count[countOffset]) { return; }
  let pixel = sorted[sortedOffset + index];
  let center = vec2i(i32(pixel % ${m}u), i32(pixel / ${m}u));
  var best = 0.0;
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      best = max(best, load_score(center + vec2i(x, y), 0u));
    }
  }
  var sum = 0.0;
  var moment = vec2f(0.0);
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      let point = vec2i(x, y);
      let weight = exp((load_score(center + point, 0u) - best) / 0.1);
      moment += weight * vec2f(point);
      sum += weight;
    }
  }
  let refined = vec2f(center) + moment / sum;
  coordinates[coordinatesOffset + index * 2u] = refined.x;
  coordinates[coordinatesOffset + index * 2u + 1u] = refined.y;
  scores[scoresOffset + index] = sample_score(refined, 0u);`});let ve=z.map((e,t)=>W(`branch${t}`,e.view)),Z=z.map((e,t)=>L(`branch${t}`,e));function ye(e,t,n){let r=d(e,w*t*128),i=n?`
  let sample = group % 64u;
  let position = sample / 4u;
  let part = sample % 4u;
  let offset = offsetsOffset + row * 32u + position;
  let limit = ${(Math.max(m,h)/4).toFixed(2)};
  let displacement = clamp(vec2f(offsets[offset], offsets[offset + 16u]), vec2f(-limit), vec2f(limit));
  let corner = vec2i(floor(keypoint + displacement)) + vec2i(i32(part % 2u), i32(part / 2u));`:`
  let patchPosition = group % 9u;
  let base = clamp(vec2i(floor(keypoint)) - vec2i(1), vec2i(0), vec2i(${m-4}, ${h-4}));
  let corner = base + vec2i(i32(patchPosition % 3u), i32(patchPosition / 3u));`;return o(O(e),{..._e(`${e}-gate`,128,t*128),invocationCount:r.length,workgroupSize:128,guardIndex:!1,bindings:[...ve,W(`coordinates`,Y),W(`count`,J),...n?[W(`offsets`,n)]:[],W(`result`,r,`read_write`)],declarations:[...Z,ie(128)].join(`
`),body:`
  let group = index / 128u;
  let lane = index % 128u;
  let row = group / ${t}u;
  var value = 0.0;
  if (row < count[countOffset]) {
    let keypoint = vec2f(coordinates[coordinatesOffset + row * 2u], coordinates[coordinatesOffset + row * 2u + 1u]);
    ${i}
    if (all(corner >= vec2i(0)) && all(corner < vec2i(${m}, ${h}))) {
      let point = vec2f(corner + vec2i(${x}, ${S}));
      let channel = lane % ${oe}u;
      switch lane / ${oe}u {
        ${z.map((e,t)=>`case ${t}u: { value = sample_branch${t}(${ae(`point`,e,g,_)}, channel); }`).join(`
`)}
        default: {}
      }
    }
  }
  let normalized = normalizeAliked(value, lane);
  if (row < count[countOffset]) { result[resultOffset + index] = normalized.value; }`}),r}let be=ye(`sddh-patches`,9),xe=d(`sddh-patch-projection`,w*32),Se=d(`sddh-offsets`,w*32);for(let[e,t,n,r,i]of[[`desc.offset1`,be,xe,9,128],[`desc.offset2`,xe,Se,1,32]]){let a=A.get(`${e}.w`),s=A.get(`${e}.b`);o(O(e),{..._e(`${e}-gate`,R,32),invocationCount:n.length,workgroupSize:R,bindings:[W(`source`,t),W(`count`,J),W(`weights`,E),W(`result`,n,`read_write`)],declarations:I,body:`
  let row = index / 32u;
  if (row >= count[countOffset]) { return; }
  let outputChannel = index % 32u;
  var value = weights[weightsOffset + ${s.offset}u + outputChannel];
  for (var position = 0u; position < ${r}u; position++) {
    for (var channel = 0u; channel < ${i}u; channel++) {
      let weightIndex = (outputChannel * ${i}u + channel) * ${r}u + position;
      value += weights[weightsOffset + ${a.offset}u + weightIndex] *
        source[sourceOffset + (row * ${r}u + position) * ${i}u + channel];
    }
  }
  result[resultOffset + index] = ${r===9?`selu(value)`:`value`};`})}u(O(`offsets`),Se);let Ce=ye(`sddh-corners`,64,Se),Q=d(`sddh-samples`,w*16*128);o(O(`sddh-blend`),{..._e(`sddh-blend-gate`,R,2048),invocationCount:Q.length,workgroupSize:R,bindings:[W(`corners`,Ce),W(`offsets`,Se),W(`coordinates`,Y),W(`count`,J),W(`result`,Q,`read_write`)],body:`
  let sample = index / 128u;
  let row = sample / 16u;
  if (row >= count[countOffset]) { return; }
  let position = sample % 16u;
  let offset = offsetsOffset + row * 32u + position;
  let limit = ${(Math.max(m,h)/4).toFixed(2)};
  let displacement = clamp(vec2f(offsets[offset], offsets[offset + 16u]), vec2f(-limit), vec2f(limit));
  let coordinate = vec2f(coordinates[coordinatesOffset + row * 2u], coordinates[coordinatesOffset + row * 2u + 1u]);
  let fraction = fract(coordinate + displacement);
  let base = cornersOffset + sample * 512u + index % 128u;
  let upper = mix(corners[base], corners[base + 128u], fraction.x);
  let lower = mix(corners[base + 256u], corners[base + 384u], fraction.x);
  result[resultOffset + index] = mix(upper, lower, fraction.y);`});let we=d(`sddh-transformed-samples`,Q.length),Te=A.get(`desc.sf.w`);o(O(`sddh-transform`),{invocationCount:Q.length,bindings:[W(`samples`,Q),W(`weights`,E),W(`count`,J),W(`result`,we,`read_write`)],declarations:I,body:`
  let row = index / 2048u;
  if (row >= count[countOffset]) { result[resultOffset + index] = 0.0; return; }
  let base = (index / 128u) * 128u;
  let weightBase = weightsOffset + ${Te.offset}u + (index % 128u) * 128u;
  var value = 0.0;
  for (var channel = 0u; channel < 128u; channel++) {
    value += samples[samplesOffset + base + channel] * weights[weightBase + channel];
  }
  result[resultOffset + index] = selu(value);`});let $=A.get(`desc.agg.w`),Ee=i.createDataView(E.buffer,{format:`float32`,length:$.length,byteOffset:E.byteOffset+$.offset*4}),De=d(`raw-descriptors`,w*128);a.push(...new y({id:`${n.id}-${O(`sddh-aggregate`)}`,left:we,right:Ee,output:De,m:w,k:2048,n:128}).getCommandNodes(i));let Oe=d(`descriptors`,De.length),ke=f(`validity`,w);o(O(`normalize-descriptors`),{invocationCount:Oe.length,workgroupSize:128,guardIndex:!1,bindings:[W(`source`,De),W(`count`,J),W(`result`,Oe,`read_write`),W(`validity`,ke,`read_write`)],declarations:ie(128),body:`
  let row = index / 128u;
  let lane = index % 128u;
  let value = select(0.0, source[sourceOffset + min(index, INVOCATION_COUNT - 1u)], row < count[countOffset]);
  let normalized = normalizeAliked(value, lane);
  let valid = row < count[countOffset] && normalized.valid;
  if (index < INVOCATION_COUNT) {
    if (lane == 0u) { validity[validityOffset + row] = select(0u, 1u, valid); }
    result[resultOffset + index] = select(0.0, normalized.value, valid);
  }`});for(let[e,t,n]of[[`coordinates`,Y,D.coordinates],[`scores`,X,D.scores]]){let r=e===`coordinates`?2:1;o(O(`output-${e}`),{invocationCount:n.length,bindings:[W(`source`,t),W(`count`,J),W(`destination`,n,`read_write`)],body:`if (index / ${r}u < count[countOffset]) {
    destination[destinationOffset + index] = source[sourceOffset + index];
  }`})}return c(O(`output-validity`),ke,D.validity),c(O(`output-descriptors`),Oe,D.descriptors),{coordinates:Y,descriptors:Oe,validity:ke,invalidCount:M}}var se=`
const NEGATIVE_FLOOR: f32 = -3.402823e38;
var<workgroup> sharedFloat: array<f32, 64>;
fn groupMaximum(value: f32, lane: u32) -> f32 {
  sharedFloat[lane] = value;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sharedFloat[lane] = max(sharedFloat[lane], sharedFloat[lane + stride]); }
    workgroupBarrier();
  }
  let result = sharedFloat[0];
  workgroupBarrier();
  return result;
}
fn groupSum(value: f32, lane: u32) -> f32 {
  sharedFloat[lane] = value;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sharedFloat[lane] += sharedFloat[lane + stride]; }
    workgroupBarrier();
  }
  let result = sharedFloat[0];
  workgroupBarrier();
  return result;
}`,ce=`
const MISSING_ROW: u32 = 0xffffffffu;
var<workgroup> sharedBest: array<f32, 64>;
var<workgroup> sharedRow: array<u32, 64>;
var<workgroup> sharedIndex: array<u32, 64>;
fn better(score: f32, row: u32, best: f32, bestRow: u32) -> bool {
  return score > best || (score == best && row < bestRow);
}
fn groupArgmax(score: f32, row: u32, compactIndex: u32, lane: u32) -> u32 {
  sharedBest[lane] = score;
  sharedRow[lane] = row;
  sharedIndex[lane] = compactIndex;
  workgroupBarrier();
  for (var stride = 32u; stride != 0u; stride >>= 1u) {
    if (lane < stride) {
      let other = lane + stride;
      if (better(sharedBest[other], sharedRow[other], sharedBest[lane], sharedRow[lane])) {
        sharedBest[lane] = sharedBest[other];
        sharedRow[lane] = sharedRow[other];
        sharedIndex[lane] = sharedIndex[other];
      }
    }
    workgroupBarrier();
  }
  return sharedIndex[0];
}`,le=`
fn gelu(value: f32) -> f32 {
  let x = value * 0.7071067811865475;
  let t = 1.0 / (1.0 + 0.3275911 * abs(x));
  let residual = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return 0.5 * value * select(residual, 2.0 - residual, x >= 0.0);
}`,B=`
fn smallLogOnePlus(value: f32) -> f32 {
  return value * (1.0 + value * (-0.5 + value * (0.3333333333 +
    value * (-0.25 + value * (0.2 - value * 0.1666666667)))));
}`;function ue(e,t,n,r){let i=[...new Set(r)],a=c(e.graph,`${e.id}-${t}`,`uint32`,3*(i.length*2+1),s.STORAGE|s.INDIRECT),o=e.graph.device.limits.maxComputeWorkgroupsPerDimension,l=(t,n)=>{let r=i.indexOf(n);if(r<0)throw Error(`${e.id}: missing LightGlue dispatch shape ${n}`);return 1+t*i.length+r};function u(n){return{condition:{id:`${e.id}-${t}-${n}`,source:`gpu`,mode:`indirect`,buffer:a.buffer,byteOffset:a.byteOffset+n*3*4},extraResources:[{buffer:a,usage:`indirect`}]}}function d(e,t,r){return[`writeLightGlueDispatch_${e}(${e}Offset, select(0u, 1u, ${t} != 0u && ${r} != 0u), 1u, 1u);`,...[t,r].flatMap((t,r)=>i.map((a,s)=>{let c=Math.ceil(n*a/64),l=Math.min(c,o),u=Math.min(Math.ceil(c/l),o);return`writeLightGlueDispatch_${e}(${e}Offset + ${(1+r*i.length+s)*3}u, (${t} * ${a}u + 63u) / 64u, ${l}u, ${u}u);`}))].join(`
  `)}return{view:a,bind:e=>W(e,a,`read_write`),control:()=>u(0),forRows:(e,t)=>u(l(e,t)),write:d}}function de(e){return`
fn writeLightGlueDispatch_${e}(position: u32, groups: u32, width: u32, height: u32) {
  ${e}[position] = min(groups, width);
  ${e}[position + 1u] = clamp((groups + width - 1u) / width, 1u, height);
  let plane = width * height;
  ${e}[position + 2u] = max(1u, (groups + plane - 1u) / plane);
}`}var V=[0,1],H={activeFirst:0,activeSecond:1,runFirst:2,runSecond:3,originalCount:4,iterationCount:5,converged:6,iterationLimitReached:7,previousFirst:8,previousSecond:9,roundingZero:10},U=512,fe=(256**-.25).toPrecision(10),pe=Math.log2(8);function me(e,t,n,r=he(e,t.parameters)){let{graph:i,nodes:a,kernel:o,floats:s,words:c,copy:l,observe:u}=e,{keypointCount:d,attentionTiles:f,maximumIterations:p,parameters:m,weights:h}=t,g=c(`matcher-state`,Object.keys(H).length),_=V.map(e=>c(`active-rows-${e}`,d)),v=V.map(e=>c(`feature-prefix-${e}`,d)),b=V.map(e=>s(`embedding-${e}`,d*256)),C=f*64,w=Array.from({length:p},(t,n)=>ue(e,`round-dispatch-${n}`,d,[1,64,256,512,768,4*C])),T=ue(e,`width-dispatch`,d,[1]),E=ue(e,`assignment-dispatch`,d,[1,64,256,d,C]),D=[...w.slice(1),T];for(let e=0;e<D.length;e+=8){let t=D.slice(e,e+8);o(`reset-round-dispatches-${e}`,{invocationCount:Math.max(...t.map(e=>e.view.length)),bindings:t.map((e,t)=>e.bind(`bank${t}`)),body:t.map((e,t)=>`if (index < ${e.view.length}u) { bank${t}[bank${t}Offset + index] = 0u; }`).join(`
  `)})}for(let e of V){a.push(...new x({id:`${t.id}-validity-scan-${e}`,input:n[e].validity,output:v[e]}).getCommandNodes(i)),o(`initial-row-map-${e}`,{invocationCount:d,bindings:[W(`validity`,n[e].validity),W(`prefix`,v[e]),W(`rows`,_[e],`read_write`)],body:`if (validity[validityOffset + index] != 0u) {
    rows[rowsOffset + prefix[prefixOffset + index]] = index;
  }`});let r=ee.get(`input_proj.weight`),c=i.createDataView(h.projection.buffer,{format:`float32`,length:r.length,byteOffset:h.projection.byteOffset+r.offset*4}),l=s(`input-projection-${e}`,b[e].length);a.push(...new y({id:`${t.id}-input-projection-${e}`,left:n[e].descriptors,right:c,output:l,m:d,k:128,n:256}).getCommandNodes(i));let u=ee.get(`input_proj.bias`);o(`input-projection-bias-${e}`,{invocationCount:l.length,bindings:[W(`raw`,l),W(`weights`,h.projection),W(`result`,b[e],`read_write`)],body:`result[resultOffset + index] = raw[rawOffset + index] +
    weights[weightsOffset + ${u.offset}u + index % 256u];`})}o(`initialize-matcher`,{invocationCount:1,bindings:[W(`firstPrefix`,v[0]),W(`secondPrefix`,v[1]),W(`firstValidity`,n[0].validity),W(`secondValidity`,n[1].validity),W(`parameterValid`,r),W(`state`,g,`read_write`),w[0].bind(`roundDispatch`)],declarations:de(`roundDispatch`),body:`
  let firstCount = firstPrefix[firstPrefixOffset + ${d-1}u] + firstValidity[firstValidityOffset + ${d-1}u];
  let secondCount = secondPrefix[secondPrefixOffset + ${d-1}u] + secondValidity[secondValidityOffset + ${d-1}u];
  let valid = parameterValid[parameterValidOffset] != 0u;
  let running = valid && firstCount != 0u && secondCount != 0u;
  state[stateOffset + ${H.activeFirst}u] = select(0u, firstCount, running);
  state[stateOffset + ${H.activeSecond}u] = select(0u, secondCount, running);
  state[stateOffset + ${H.runFirst}u] = select(0u, firstCount, running);
  state[stateOffset + ${H.runSecond}u] = select(0u, secondCount, running);
  state[stateOffset + ${H.originalCount}u] = firstCount + secondCount;
  state[stateOffset + ${H.iterationCount}u] = 0u;
  state[stateOffset + ${H.converged}u] = select(0u, 1u, valid && !running);
  state[stateOffset + ${H.iterationLimitReached}u] = 0u;
  state[stateOffset + ${H.roundingZero}u] = 0u;
  ${w[0].write(`roundDispatch`,`select(0u, firstCount, running)`,`select(0u, secondCount, running)`)}`});let O=e=>`state[stateOffset + ${e}u]`,k=e=>`state[stateOffset + ${H.runFirst+e}u]`;function A(e,t,n,r,i){o(e,{...n.forRows(t,r),invocationCount:d*r,workgroupSize:64,...i})}for(let e=0;e<p;e++){let r=`layer-${e}`,i=h.layers[e],a=te[e],l=`transformers.${e}.self_attn`,v=`transformers.${e}.cross_attn`,y=w[e],x=(e,t,n,i)=>A(`${r}-${e}-${t}`,t,y,n,i),C=(e,t,n)=>s(`${r}-${e}-${t}`,d*n);function E(e,t,n,r,o){let s=a.get(`${n}.weight`),c=a.get(`${n}.bias`),[l,u]=s.shape,d=C(t,e,l);return x(t,e,l,{bindings:[W(`state`,g),W(`source`,r),W(`weights`,i),...o?[W(`residual`,o)]:[],W(`result`,d,`read_write`)],body:`
  let row = index / ${l}u;
  if (row >= ${k(e)}) { return; }
  let column = index % ${l}u;
  let weightBase = weightsOffset + ${s.offset}u + column * ${u}u;
  var sum = weights[weightsOffset + ${c.offset}u + column];
  for (var channel = 0u; channel < ${u}u; channel++) {
    sum += source[sourceOffset + row * ${u}u + channel] * weights[weightBase + channel];
  }
  result[resultOffset + index] = sum${o?` + residual[residualOffset + index]`:``};`}),d}function D(e,t,n,o,s){let c=C(`${t}-concatenate`,e,U);x(`${t}-concatenate`,e,U,{bindings:[W(`state`,g),W(`source`,o),W(`message`,s),W(`result`,c,`read_write`)],body:`
  let row = index / ${U}u;
  if (row >= ${k(e)}) { return; }
  let column = index % ${U}u;
  let inputIndex = row * 256u + column % 256u;
  result[resultOffset + index] = select(source[sourceOffset + inputIndex], message[messageOffset + inputIndex],
    column >= 256u);`});let l=E(e,`${t}-hidden`,`${n}.ffn.0`,c),f=C(`${t}-gelu`,e,U),p=a.get(`${n}.ffn.1.weight`),m=a.get(`${n}.ffn.1.bias`);return x(`${t}-norm`,e,64,{guardIndex:!1,bindings:[W(`state`,g),W(`hidden`,l),W(`weights`,i),W(`result`,f,`read_write`)],declarations:se+le+S,body:`
  let row = index / 64u;
  let lane = index % 64u;
  let present = row < ${k(e)};
  let base = hiddenOffset + min(row, ${d-1}u) * ${U}u;
  var magnitude = 0.0;
  for (var column = lane; column < ${U}u; column += 64u) {
    magnitude = max(magnitude, abs(select(0.0, hidden[base + column], present)));
  }
  let epsilonRoot = sqrt(1e-5);
  let exponent = frexp(max(groupMaximum(magnitude, lane), epsilonRoot)).exp;
  let anchor = shrinkNeuralValue(select(0.0, hidden[base], present), exponent);
  let roundingZero = state[stateOffset + ${H.roundingZero}u];
  var relative: array<f32, ${U/64}>;
  var total = 0.0;
  for (var column = lane; column < ${U}u; column += 64u) {
    let delta = shrinkNeuralValue(select(0.0, hidden[base + column], present), exponent) - anchor;
    let rounded = bitcast<f32>(bitcast<u32>(delta) ^ roundingZero);
    relative[column / 64u] = rounded;
    total += rounded;
  }
  let mean = groupSum(total, lane) / ${U}.0;
  var squared = 0.0;
  for (var column = lane; column < ${U}u; column += 64u) {
    let delta = relative[column / 64u] - mean;
    squared += delta * delta;
  }
  let scaledEpsilonRoot = shrinkNeuralValue(epsilonRoot, exponent);
  let variance = groupSum(squared, lane) / ${U}.0;
  let stabilized = variance + scaledEpsilonRoot * scaledEpsilonRoot;
  // A constant row can have both zero variance and an underflowed scaled epsilon.
  var inverseDeviation = 0.0;
  if (stabilized > 0.0) { inverseDeviation = inverseSqrt(stabilized); }
  if (present) {
    for (var column = lane; column < ${U}u; column += 64u) {
      let centered = (relative[column / 64u] - mean) * inverseDeviation;
      let transformed = centered * weights[weightsOffset + ${p.offset}u + column] +
        weights[weightsOffset + ${m.offset}u + column];
      result[resultOffset + row * ${U}u + column] = gelu(transformed);
    }
  }`}),u(`${r}-${t}-gelu-${e}`,f),E(e,`${t}-residual`,`${n}.ffn.3`,f,o)}function O(e,t,n,i,a,o){let s=4*f*J,c=C(`${n}-tiles`,e,s),l=C(`${n}-context`,e,256);return x(`${n}-tiles`,e,4*f*64,{guardIndex:!1,bindings:[W(`state`,g),W(`queries`,i.view),W(`keys`,a.view),W(`values`,o.view),W(`tiles`,c,`read_write`)],declarations:se+S+`
var<workgroup> attentionWeight: array<f32, 64>;`,body:`
  let group = index / 64u;
  let lane = index % 64u;
  let row = group / ${4*f}u;
  let head = (group / ${f}u) % 4u;
  let columnBase = (group % ${f}u) * 64u;
  let column = columnBase + lane;
  let present = row < ${k(e)} && column < ${k(t)};
  var logit = NEGATIVE_FLOOR;
  if (present) {
    let queryBase = queriesOffset + row * ${i.stride}u + head * 64u + ${i.start}u;
    let keyBase = keysOffset + column * ${a.stride}u + head * 64u + ${a.start}u;
    var product = 0.0;
    for (var component = 0u; component < 64u; component++) {
      let scaledQuery = shrinkNeuralValue(queries[queryBase + component], ${pe});
      product += scaledQuery * keys[keyBase + component];
    }
    logit = product;
  }
  let maximum = groupMaximum(logit, lane);
  var weight = 0.0;
  if (present) { weight = exp(logit - maximum); }
  let denominator = groupSum(weight, lane);
  attentionWeight[lane] = weight / max(denominator, 1e-30);
  workgroupBarrier();
  if (row < ${k(e)}) {
    let count = min(64u, ${k(t)} - min(columnBase, ${k(t)}));
    var mean = 0.0;
    for (var keyLane = 0u; keyLane < count; keyLane++) {
      let valueIndex = valuesOffset + (columnBase + keyLane) * ${o.stride}u +
        head * 64u + ${o.start}u + lane;
      mean += attentionWeight[keyLane] * values[valueIndex];
    }
    let base = tilesOffset + group * ${J}u;
    tiles[base + 2u + lane] = mean;
    if (lane == 0u) { tiles[base] = maximum; tiles[base + 1u] = denominator; }
  }`}),x(`${n}-merge`,e,256,{bindings:[W(`state`,g),W(`tiles`,c),W(`result`,l,`read_write`)],body:`
  let row = index / 256u;
  if (row >= ${k(e)}) { return; }
  let head = (index / 64u) % 4u;
  let lane = index % 64u;
  let tilesUsed = (${k(t)} + 63u) / 64u;
  let first = tilesOffset + (row * 4u + head) * ${f*J}u;
  var maximum = tiles[first];
  var mean = tiles[first + 2u + lane];
  var mass = tiles[first + 1u];
  for (var tile = 1u; tile < tilesUsed; tile++) {
    let base = first + tile * ${J}u;
    let nextMaximum = max(maximum, tiles[base]);
    let previousMass = mass * exp(maximum - nextMaximum);
    let tileMass = tiles[base + 1u] * exp(tiles[base] - nextMaximum);
    mass = previousMass + tileMass;
    let divisor = max(mass, 1e-30);
    mean = mean * (previousMass / divisor) + tiles[base + 2u + lane] * (tileMass / divisor);
    maximum = nextMaximum;
  }
  result[resultOffset + index] = mean;`}),u(`${r}-${n}-context-${e}`,l),l}let j=V.map(e=>{u(`${r}-input-row-map-${e}`,_[e]);let i=C(`compact`,e,256);x(`gather`,e,256,{bindings:[W(`state`,g),W(`rows`,_[e]),W(`embeddings`,b[e]),W(`result`,i,`read_write`)],body:`
  let row = index / 256u;
  if (row >= ${k(e)}) { return; }
  let original = rows[rowsOffset + row];
  result[resultOffset + index] = embeddings[embeddingsOffset + original * 256u + index % 256u];`});let a=E(e,`qkv`,`${l}.Wqkv`,i),o=C(`rotary`,e,768),s=ee.get(`posenc.Wr.weight`),{width:c,height:d}=e===0?t.first:t.second;x(`rotary`,e,768,{bindings:[W(`state`,g),W(`qkv`,a),W(`rows`,_[e]),W(`coordinates`,n[e].coordinates),W(`weights`,h.projection),W(`result`,o,`read_write`)],body:`
  let row = index / 768u;
  if (row >= ${k(e)}) { return; }
  let value = qkv[qkvOffset + index];
  let column = index % 768u;
  if (column >= 512u) { result[resultOffset + index] = value; return; }
  let pair = (column % 64u) / 2u;
  let original = rows[rowsOffset + row];
  let location = vec2f(coordinates[coordinatesOffset + original * 2u], coordinates[coordinatesOffset + original * 2u + 1u]);
  let normalized = (location - vec2f(${c}.0, ${d}.0) * 0.5) / (${Math.max(c,d)}.0 * 0.5);
  let basis = weightsOffset + ${s.offset}u + pair * 2u;
  let phase = dot(normalized, vec2f(weights[basis], weights[basis + 1u]));
  let sibling = qkv[qkvOffset + (index ^ 1u)];
  result[resultOffset + index] = value * cos(phase) +
    select(-sibling, sibling, column % 2u == 1u) * sin(phase);`}),u(`${r}-rotary-${e}`,o);let f={view:o,stride:768,start:0},p=O(e,e,`self`,f,{...f,start:256},{...f,start:512}),m=E(e,`self-message`,`${l}.out_proj`,p);return D(e,`self`,l,i,m)}),M=V.map(e=>({view:E(e,`cross-qk`,`${v}.to_qk`,j[e]),stride:256,start:0})),N=V.map(e=>({view:E(e,`cross-value`,`${v}.to_v`,j[e]),stride:256,start:0})),ne=V.map(e=>{let t=+(e===0),n=O(e,t,`cross`,M[e],M[t],N[t]),r=E(e,`cross-message`,`${v}.to_out`,n),i=D(e,`cross`,v,j[e],r);return x(`scatter`,e,256,{bindings:[W(`state`,g),W(`rows`,_[e]),W(`source`,i),W(`embeddings`,b[e],`read_write`)],body:`
  let row = index / 256u;
  if (row >= ${k(e)}) { return; }
  let original = rows[rowsOffset + row];
  embeddings[embeddingsOffset + original * 256u + index % 256u] = source[sourceOffset + index];`}),i}),F=e+1===p;if(e+1===9){o(`${r}-finish`,{...y.control(),invocationCount:1,bindings:[W(`state`,g,`read_write`)],body:`
  if (${k(0)} == 0u) { return; }
  state[stateOffset + ${H.iterationCount}u] = ${e+1}u;
  state[stateOffset + ${H.converged}u] = 1u;
  state[stateOffset + ${H.runFirst}u] = 0u;
  state[stateOffset + ${H.runSecond}u] = 0u;`});continue}let I=c(`${r}-proposed-counts`,3),L=F?void 0:V.map(e=>c(`${r}-keep-flags-${e}`,d));o(`${r}-reset-proposed-counts`,{...y.control(),invocationCount:3,bindings:[W(`counters`,I,`read_write`)],body:`counters[countersOffset + index] = 0u;`});let ie=a.get(`token_confidence.${e}.token.0.weight`),ae=a.get(`token_confidence.${e}.token.0.bias`),oe=P.get(`log_assignment.${e}.matchability.weight`),R=P.get(`log_assignment.${e}.matchability.bias`),z=Math.fround(.8+.1*Math.exp(-4*e/9));for(let e of V)x(`classify`,e,1,{bindings:[W(`state`,g),W(`source`,ne[e]),W(`weights`,i),{name:`counters`,view:I,type:`atomic<u32>`,access:`read_write`},...L?[W(`heads`,h.assignment),W(`parameters`,m),W(`keepFlags`,L[e],`read_write`)]:[]],declarations:re,body:`
  if (index >= ${k(e)}) { return; }
  var certainty = weights[weightsOffset + ${ae.offset}u];
  ${L?`var matchable = heads[headsOffset + ${R.offset}u];`:``}
  for (var channel = 0u; channel < 256u; channel++) {
    let value = source[sourceOffset + index * 256u + channel];
    certainty += value * weights[weightsOffset + ${ie.offset}u + channel];
    ${L?`matchable += value * heads[headsOffset + ${oe.offset}u + channel];`:``}
  }
  let confidence = sigmoid(certainty);
  if (confidence < ${z}) { _ = atomicAdd(&counters[countersOffset + 2u], 1u); }
  ${L?`let width = parameters[parametersOffset + 3u];
  let keep = width >= 1.0 || confidence <= ${z} || sigmoid(matchable) > 1.0 - width;
  keepFlags[keepFlagsOffset + index] = select(0u, 1u, keep);
  if (keep) { _ = atomicAdd(&counters[countersOffset + ${e}u], 1u); }`:``}`});let ce=`
  state[stateOffset + ${H.iterationCount}u] = ${e+1}u;
  let original = state[stateOffset + ${H.originalCount}u];
  let confidence = 1.0 - f32(counters[countersOffset + 2u]) / f32(original);
  let depthStop = confidence > parameters[parametersOffset + 2u];`;if(!L){o(`${r}-budget`,{...y.control(),invocationCount:1,bindings:[W(`counters`,I),W(`parameters`,m),W(`state`,g,`read_write`)],body:`${ce}
  state[stateOffset + ${H.converged}u] = select(0u, 1u, depthStop);
  state[stateOffset + ${H.iterationLimitReached}u] = select(1u, 0u, depthStop);
  state[stateOffset + ${H.runFirst}u] = 0u;
  state[stateOffset + ${H.runSecond}u] = 0u;`});continue}let B=w[e+1];o(`${r}-adapt`,{...y.control(),invocationCount:1,bindings:[W(`counters`,I),W(`parameters`,m),W(`state`,g,`read_write`),T.bind(`widthDispatch`),B.bind(`nextDispatch`)],declarations:de(`widthDispatch`)+de(`nextDispatch`),body:`${ce}
  let previousFirst = ${k(0)};
  let previousSecond = ${k(1)};
  let firstCount = select(counters[countersOffset], previousFirst, depthStop);
  let secondCount = select(counters[countersOffset + 1u], previousSecond, depthStop);
  let havePair = firstCount != 0u && secondCount != 0u;
  let running = !depthStop && havePair;
  let nextFirst = select(0u, firstCount, running);
  let nextSecond = select(0u, secondCount, running);
  let compactFirst = select(0u, previousFirst, running && firstCount < previousFirst);
  let compactSecond = select(0u, previousSecond, running && secondCount < previousSecond);
  state[stateOffset + ${H.activeFirst}u] = firstCount;
  state[stateOffset + ${H.activeSecond}u] = secondCount;
  state[stateOffset + ${H.previousFirst}u] = previousFirst;
  state[stateOffset + ${H.previousSecond}u] = previousSecond;
  state[stateOffset + ${H.runFirst}u] = nextFirst;
  state[stateOffset + ${H.runSecond}u] = nextSecond;
  state[stateOffset + ${H.converged}u] = select(1u, 0u, running);
  ${T.write(`widthDispatch`,`compactFirst`,`compactSecond`)}
  ${B.write(`nextDispatch`,`nextFirst`,`nextSecond`)}`});for(let e of V){let t=c(`${r}-width-tile-totals-${e}`,f),n=c(`${r}-width-ranks-${e}`,d),i=c(`${r}-next-rows-${e}`,d),a=`state[stateOffset + ${H.previousFirst+e}u]`,o=(t,n)=>A(`${r}-width-${t}-${e}`,e,T,1,n);o(`local-scan`,{guardIndex:!1,bindings:[W(`state`,g),W(`keepFlags`,L[e]),W(`ranks`,n,`read_write`),W(`tileTotals`,t,`read_write`)],declarations:`var<workgroup> scanValues: array<u32, 64>;`,body:`
  let lane = index % 64u;
  var keep = 0u;
  if (index < ${a}) { keep = keepFlags[keepFlagsOffset + index]; }
  scanValues[lane] = keep;
  workgroupBarrier();
  for (var stride = 1u; stride < 64u; stride <<= 1u) {
    var addend = 0u;
    if (lane >= stride) { addend = scanValues[lane - stride]; }
    workgroupBarrier();
    scanValues[lane] += addend;
    workgroupBarrier();
  }
  if (index < ${a}) { ranks[ranksOffset + index] = scanValues[lane] - keep; }
  let tile = index / 64u;
  if (lane == 63u && tile * 64u < ${a}) {
    tileTotals[tileTotalsOffset + tile] = scanValues[lane];
  }`}),o(`scatter`,{guardIndex:!1,bindings:[W(`state`,g),W(`keepFlags`,L[e]),W(`ranks`,n),W(`tileTotals`,t),W(`rows`,_[e]),W(`nextRows`,i,`read_write`)],declarations:`var<workgroup> prefixSums: array<u32, 64>;`,body:`
  let lane = index % 64u;
  let tile = index / 64u;
  var sum = 0u;
  for (var preceding = lane; preceding < min(tile, ${f}u); preceding += 64u) {
    sum += tileTotals[tileTotalsOffset + preceding];
  }
  prefixSums[lane] = sum;
  workgroupBarrier();
  for (var stride = 32u; stride != 0u; stride >>= 1u) {
    if (lane < stride) { prefixSums[lane] += prefixSums[lane + stride]; }
    workgroupBarrier();
  }
  if (index < ${a} && keepFlags[keepFlagsOffset + index] != 0u) {
    let slot = prefixSums[0] + ranks[ranksOffset + index];
    nextRows[nextRowsOffset + slot] = rows[rowsOffset + index];
  }`}),o(`adopt`,{bindings:[W(`state`,g),W(`nextRows`,i),W(`rows`,_[e],`read_write`)],body:`if (index < ${k(e)}) { rows[rowsOffset + index] = nextRows[nextRowsOffset + index]; }`})}}for(let[e,t]of w.entries())u(`round-dispatch-${e}`,t.view);u(`width-dispatch`,T.view),o(`finalize-live-counts`,{invocationCount:1,bindings:[W(`state`,g,`read_write`),E.bind(`finalDispatch`)],declarations:de(`finalDispatch`),body:`
  if (${O(0)} == 0u || ${O(1)} == 0u) {
    state[stateOffset] = 0u;
    state[stateOffset + 1u] = 0u;
  }
  ${E.write(`finalDispatch`,O(0),O(1))}`});let j=(e,t,n,r)=>A(`assignment-${e}-${t}`,t,E,n,r),M=V.map(e=>s(`assignment-projected-${e}`,d*256)),N=V.map(e=>s(`assignment-matchability-${e}`,d)),I=P.get(`log_assignment.0.final_proj.weight`),L=P.get(`log_assignment.0.final_proj.bias`),ie=P.get(`log_assignment.0.matchability.weight`),ae=P.get(`log_assignment.0.matchability.bias`);for(let e of V){let t=[W(`state`,g),W(`rows`,_[e]),W(`embeddings`,b[e]),W(`weights`,h.assignment)],n=`
  if (row >= ${O(e)}) { return; }
  let original = rows[rowsOffset + row];
  let layer = state[stateOffset + ${H.iterationCount}u] - 1u;
  let weightsBase = weightsOffset + layer * ${ne}u;
  let inputBase = embeddingsOffset + original * 256u;`;j(`projection`,e,256,{bindings:[...t,W(`result`,M[e],`read_write`)],body:`
  let row = index / 256u;
  ${n}
  let column = index % 256u;
  let weightBase = weightsBase + ${I.offset}u + column * 256u;
  var value = weights[weightsBase + ${L.offset}u + column];
  for (var channel = 0u; channel < 256u; channel++) {
    value += embeddings[inputBase + channel] * weights[weightBase + channel];
  }
  result[resultOffset + index] = value * ${fe};`}),j(`log-matchability`,e,1,{bindings:[...t,W(`result`,N[e],`read_write`)],declarations:B,body:`
  let row = index;
  ${n}
  var value = weights[weightsBase + ${ae.offset}u];
  for (var channel = 0u; channel < 256u; channel++) {
    value += embeddings[inputBase + channel] * weights[weightsBase + ${ie.offset}u + channel];
  }
  let correction = exp(-abs(value));
  let penalty = select(log(1.0 + correction), smallLogOnePlus(correction), correction <= 0.0625);
  result[resultOffset + index] = min(value, 0.0) - penalty;`})}let oe=s(`assignment-similarity`,d**2);j(`similarity`,0,d,{bindings:[W(`state`,g),W(`first`,M[0]),W(`second`,M[1]),W(`result`,oe,`read_write`)],body:`
  let row = index / ${d}u;
  let column = index % ${d}u;
  if (row >= ${O(0)} || column >= ${O(1)}) { return; }
  let firstBase = firstOffset + row * 256u;
  let secondBase = secondOffset + column * 256u;
  var value = 0.0;
  for (var channel = 0u; channel < 256u; channel++) {
    value += first[firstBase + channel] * second[secondBase + channel];
  }
  result[resultOffset + index] = value;`});let R=V.map(e=>s(`assignment-normalization-${e}`,d*2)),z=(e,t,n)=>e===0?`${t} * ${d}u + ${n}`:`${n} * ${d}u + ${t}`;for(let e of V){let t=+(e===0),n=s(`assignment-normalization-tiles-${e}`,d*f*2);j(`normalize-tiles`,e,C,{guardIndex:!1,bindings:[W(`state`,g),W(`similarity`,oe),W(`partial`,n,`read_write`)],declarations:se,body:`
  let group = index / 64u;
  let lane = index % 64u;
  let row = group / ${f}u;
  let firstColumn = (group % ${f}u) * 64u;
  let column = firstColumn + lane;
  let present = row < ${O(e)} && column < ${O(t)};
  var value = NEGATIVE_FLOOR;
  if (present) { value = similarity[similarityOffset + ${z(e,`row`,`column`)}]; }
  let maximum = groupMaximum(value, lane);
  let sum = groupSum(select(0.0, exp(value - maximum), present), lane);
  if (lane == 0u && row < ${O(e)} && firstColumn < ${O(t)}) {
    partial[partialOffset + group * 2u] = maximum;
    partial[partialOffset + group * 2u + 1u] = sum;
  }`}),j(`normalize`,e,64,{guardIndex:!1,bindings:[W(`state`,g),W(`partial`,n),W(`result`,R[e],`read_write`)],declarations:se,body:`
  let row = index / 64u;
  let lane = index % 64u;
  let tilesUsed = (${O(t)} + 63u) / 64u;
  let present = row < ${O(e)};
  let base = partialOffset + row * ${f*2}u;
  var maximum = NEGATIVE_FLOOR;
  if (present) {
    for (var tile = lane; tile < tilesUsed; tile += 64u) {
      maximum = max(maximum, partial[base + tile * 2u]);
    }
  }
  let sharedMaximum = groupMaximum(maximum, lane);
  var sum = 0.0;
  if (present) {
    for (var tile = lane; tile < tilesUsed; tile += 64u) {
      let tileOffset = base + tile * 2u;
      sum += partial[tileOffset + 1u] * exp(partial[tileOffset] - sharedMaximum);
    }
  }
  let denominator = groupSum(sum, lane);
  if (present && lane == 0u) {
    result[resultOffset + row * 2u] = sharedMaximum;
    result[resultOffset + row * 2u + 1u] = log(denominator);
  }`}),u(`assignment-normalization-${e}`,R[e])}let me=[W(`similarity`,oe),W(`firstNorm`,R[0]),W(`secondNorm`,R[1]),W(`firstMatch`,N[0]),W(`secondMatch`,N[1])],G=`
fn logAssignment(row: u32, column: u32) -> f32 {
  let value = similarity[similarityOffset + row * ${d}u + column];
  let first = firstNormOffset + row * 2u;
  let second = secondNormOffset + column * 2u;
  // Pin the float32 differences before adding the small log-denominators. Inlining alone lets
  // Metal regroup the subtractions and round away log(2) for a constant matrix of large logits.
  let roundingZero = state[stateOffset + ${H.roundingZero}u];
  let rowShift = bitcast<f32>(bitcast<u32>(value - firstNorm[first]) ^ roundingZero);
  let columnShift = bitcast<f32>(bitcast<u32>(value - secondNorm[second]) ^ roundingZero);
  return (rowShift - firstNorm[first + 1u]) +
    (columnShift - secondNorm[second + 1u]) +
    firstMatch[firstMatchOffset + row] + secondMatch[secondMatchOffset + column];
}`,K=V.map(e=>c(`assignment-best-${e}`,d));for(let e of V){let t=+(e===0),n=c(`assignment-best-tiles-${e}`,d*f),r=`logAssignment(${e===0?`row, column`:`column, row`})`;j(`argmax-tiles`,e,C,{guardIndex:!1,bindings:[W(`state`,g),...me,W(`result`,n,`read_write`)],declarations:G+ce,body:`
  let group = index / 64u;
  let lane = index % 64u;
  let row = group / ${f}u;
  let firstColumn = (group % ${f}u) * 64u;
  let column = firstColumn + lane;
  var value = -3.402823e38;
  var candidate = MISSING_ROW;
  if (row < ${O(e)} && column < ${O(t)}) {
    let score = ${r};
    if (better(score, column, value, candidate)) { value = score; candidate = column; }
  }
  let winner = groupArgmax(value, candidate, candidate, lane);
  if (lane == 0u && row < ${O(e)} && firstColumn < ${O(t)}) {
    result[resultOffset + group] = winner;
  }`}),j(`argmax`,e,64,{guardIndex:!1,bindings:[W(`state`,g),...me,W(`tileBest`,n),W(`result`,K[e],`read_write`)],declarations:G+ce,body:`
  let row = index / 64u;
  let lane = index % 64u;
  let tilesUsed = (${O(t)} + 63u) / 64u;
  let present = row < ${O(e)};
  var value = -3.402823e38;
  var candidate = MISSING_ROW;
  if (present) {
    for (var tile = lane; tile < tilesUsed; tile += 64u) {
      let column = tileBest[tileBestOffset + row * ${f}u + tile];
      if (column < ${O(t)}) {
        let score = ${r};
        if (better(score, column, value, candidate)) { value = score; candidate = column; }
      }
    }
  }
  let winner = groupArgmax(value, candidate, candidate, lane);
  if (present && lane == 0u) { result[resultOffset + row] = winner; }`})}let q=c(`mutual-flags`,d),ge=c(`mutual-partners`,d),_e=s(`mutual-scores`,d);o(`clear-mutual-flags`,{invocationCount:d,bindings:[W(`flags`,q,`read_write`)],body:`flags[flagsOffset + index] = 0u;`});let Y=s(`assignment-best-log-scores`,d);j(`score-best`,0,1,{bindings:[W(`state`,g),...me,W(`best`,K[0]),W(`result`,Y,`read_write`)],declarations:G,body:`
  if (index >= ${O(0)}) { return; }
  let column = best[bestOffset + index];
  if (column < ${O(1)}) {
    result[resultOffset + index] = logAssignment(index, column);
  }`}),j(`mutual`,0,1,{bindings:[W(`state`,g),W(`firstBest`,K[0]),W(`secondBest`,K[1]),W(`scores`,Y),W(`firstRows`,_[0]),W(`parameters`,m),W(`flags`,q,`read_write`)],declarations:B,body:`
  if (index >= ${O(0)}) { return; }
  let column = firstBest[firstBestOffset + index];
  if (column >= ${O(1)} || secondBest[secondBestOffset + column] != index) { return; }
  let score = scores[scoresOffset + index];
  let threshold = parameters[parametersOffset + 1u];
  // Compare before exp rounds the confidence near one. Near-one cutoffs also need
  // the small-argument polynomial so the log preserves individual float32 steps.
  if (threshold >= 0.9375) {
    if (!(score > smallLogOnePlus(threshold - 1.0))) { return; }
  } else if (!(exp(score) > threshold)) { return; }
  let original = firstRows[firstRowsOffset + index];
  flags[flagsOffset + original] = 1u;
`}),j(`scatter-pairs`,0,1,{bindings:[W(`state`,g),W(`best`,K[0]),W(`scores`,Y),W(`firstRows`,_[0]),W(`secondRows`,_[1]),W(`flags`,q),W(`partners`,ge,`read_write`),W(`result`,_e,`read_write`)],declarations:F,body:`
  if (index >= ${O(0)}) { return; }
  let original = firstRows[firstRowsOffset + index];
  if (flags[flagsOffset + original] == 0u) { return; }
  let column = best[bestOffset + index];
  let score = scores[scoresOffset + index];
  partners[partnersOffset + original] = secondRows[secondRowsOffset + column];
  if (score >= -0.0625) {
    result[resultOffset + original] = 1.0 + smallExpm1(score);
  } else {
    result[resultOffset + original] = exp(score);
  }`});let X=c(`pair-ranks`,d);a.push(...new x({id:`${t.id}-pair-scan`,input:q,output:X}).getCommandNodes(i));let ve=c(`required-pairs`,1);o(`total-matches`,{invocationCount:1,bindings:[W(`ranks`,X),W(`flags`,q),W(`result`,ve,`read_write`)],body:`result[resultOffset] = ranks[ranksOffset + ${d-1}u] + flags[flagsOffset + ${d-1}u];`});let Z=t.output.matches;for(let[e,t,n]of[[`leftRows`,void 0,Z.leftRows],[`rightRows`,ge,Z.rightRows],[`scores`,_e,Z.scores]])o(`output-${e}`,{invocationCount:d,bindings:[W(`flags`,q),W(`ranks`,X),...t?[W(`source`,t)]:[],W(`destination`,n,`read_write`)],body:`
  let rank = ranks[ranksOffset + index];
  if (flags[flagsOffset + index] != 0u && rank < ${Z.capacity}u) {
    destination[destinationOffset + rank] = ${t?`source[sourceOffset + index]`:`index`};
  }`});l(`output-required-matches`,ve,Z.status.requiredCount);for(let e of[`iterationCount`,`converged`,`iterationLimitReached`])l(`output-${e}`,g,Z.status[e],H[e]);for(let e of[`count`,`overflow`,`complete`]){let t=Z.status[e];if(!t)continue;let r=e===`complete`,i=`required[requiredOffset]`,a=e===`count`?`min(${i}, ${Z.capacity}u)`:e===`overflow`?`select(0u, 1u, ${i} > ${Z.capacity}u)`:`select(0u, 1u, ${i} <= ${Z.capacity}u &&
      state[stateOffset + ${H.converged}u] != 0u &&
      firstInvalid[firstInvalidOffset] == 0u && secondInvalid[secondInvalidOffset] == 0u)`;o(`output-match-${e}`,{invocationCount:1,bindings:[W(`required`,ve),...r?[W(`state`,g),W(`firstInvalid`,n[0].invalidCount),W(`secondInvalid`,n[1].invalidCount)]:[],W(`destination`,t,`read_write`)],body:`destination[destinationOffset] = ${a};`})}}var W=g,G=`GPUImageFeatureMatchLightGlue`;function K(e,t,n){let r=[],i=(n,i)=>r.push(_(e,{id:`${t}-${n}`,operation:G,...i}));function a(n,i,a,o){r.push(...new m({id:`${t}-${n}`,input:i,output:a,operation:o}).getCommandNodes(e))}function o(e,t,n,r=0){n&&i(e,{bindings:[W(`source`,t),W(`destination`,n,`read_write`)],invocationCount:n.length,body:`destination[destinationOffset + index] = source[sourceOffset + ${r}u + index];`})}function s(n,i,a,o,s,c){let l=h(e,{id:`${t}-${n}`,operation:G,count:i,countRow:a,maximumItemCount:o,invocationsPerItem:s,workgroupSize:c});return r.push(l.updateNode),{condition:l.condition,extraResources:[{buffer:l.condition.buffer,usage:`indirect`}]}}return{id:t,graph:e,nodes:r,kernel:i,reduce:a,copy:o,gate:s,floats:(n,r)=>c(e,`${t}-${n}`,`float32`,r),words:(n,r)=>c(e,`${t}-${n}`,`uint32`,r),observe(e,t){n&&r.push(...n(e,t))}}}function he(e,t){let n=e.words(`parameter-validity`,1);return e.kernel(`validate-parameters`,{invocationCount:1,bindings:[W(`parameters`,t),W(`validity`,n,`read_write`)],declarations:v,body:`
  var valid = true;
  for (var word = 0u; word < 4u; word++) {
    let value = parameters[parametersOffset + word];
    valid = valid && isFiniteValue(value) && value >= 0.0 && value <= 1.0;
  }
  validity[validityOffset] = select(0u, 1u, valid);`}),n}function q(e,t,n){f(t.id,t.graph===e,`views must belong to the target graph`);let r=K(e,t.id,n),i=he(r,t.parameters);return me(r,t,[z(r,`first`,t,i),z(r,`second`,t,i)],i),r.nodes}var ge=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=Ce(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){return q(e,this.plan)}},J=66,_e=320,Y=128,X=4294967294,ve=[`count`,`requiredCount`,`overflow`],Z=[...ve,`invalidCount`],ye=[...ve,`complete`,`iterationCount`,`converged`,`iterationLimitReached`];function be(e,t,n,r){f(e,!!n,`${t} must supply ${r.join(`, `)} scalar views`);for(let i of Object.keys(n))f(e,r.some(e=>e===i),`${t}.${i} must be one of ${r.join(`, `)}`);return u(n,r)}function xe(e,t,r){f(e,!!r,`${t}.grid must supply width and height`);let i=u(r,[`width`,`height`]),{width:a,height:o}=i;return n(e,`${t}.grid.width`,a,5,X),n(e,`${t}.grid.height`,o,5,X),i}function Se(e,t,n){let{width:r,height:i}=xe(e,t,n?.grid);f(e,Array.isArray(n.bands)&&(n.bands.length===1||n.bands.length===3),`${t}.bands must supply one grayscale or three RGB bands`);let a=Math.ceil(r/32)*32,o=Math.ceil(i/32)*32;return{width:r,height:i,paddedWidth:a,paddedHeight:o,left:Math.floor((a-r)/2),top:Math.floor((o-i)/2),bands:n.bands.map((n,r)=>{let i=`${t}.bands[${r}]`;f(e,!!n,`${i} must be a float32 buffer band`);let{format:a,storage:o,validity:s,noDataValue:c,scale:l,offset:d}=u(n,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);return f(e,a===`float32`&&o?.kind===`buffer`,`${i} must be a float32 buffer band`),f(e,c===void 0,`${i}.noDataValue must be undefined; supply validity flags`),f(e,(l===void 0||l===1)&&(d===void 0||d===0),`${i}.scale and offset must be identity (1 and 0)`),{values:o.values,validity:s}})}}function Ce(o){let c=u(o,[`id`,`first`,`second`,`weights`,`keypointCount`,`maximumIterations`,`parameters`,`output`]),m=c.id??`image-feature-match-lightglue`,h=c.keypointCount??1024,g=c.maximumIterations??9;n(m,`maximumIterations`,g,1,9),f(m,c.parameters?.buffer.graph instanceof d,`parameters must belong to a GPUCommandGraph`);let _=c.parameters.buffer.graph,{device:v}=_,y=v.limits;f(m,v.type===`webgpu`,`device.type must be webgpu`),f(m,y.maxStorageBuffersPerShaderStage>=8,`device.maxStorageBuffersPerShaderStage must be at least 8`),f(m,y.maxComputeInvocationsPerWorkgroup>=256&&y.maxComputeWorkgroupSizeX>=256&&y.maxComputeWorkgroupSizeY>=16&&y.maxComputeWorkgroupStorageSize>=8192&&y.maxComputeWorkgroupsPerDimension>=1,`device must support 256 workgroup invocations and X lanes, 16 Y lanes, 8192 workgroup bytes and at least one workgroup per axis`);let b=Math.min(Math.floor(Math.min(y.maxBufferSize,y.maxStorageBufferBindingSize)/4),X,256*y.maxComputeWorkgroupsPerDimension**3);n(m,`keypointCount`,h,1,Math.max(0,Math.floor(Math.min(Math.sqrt(b),b/2048))));let x={},S={};function C(t,r,i=0){n(m,t,r,1,X),e(v,m,t,(r+i)*4,`use smaller views, images or keypointCount`),f(m,r+i<=X,`${t} including the binding prefix must fit 32-bit WGSL indexing`),f(m,r*4<=y.maxBufferSize,`${t} must fit device.maxBufferSize (${y.maxBufferSize} bytes)`)}function w(e,n,i,a,o){r(i,[a],`${m} ${n}`,m),t(m,n,i,o),f(m,i.buffer.graph===_,`${n} must belong to the parameters graph`),f(m,(i.buffer.usage&s.STORAGE)!==0,`${n} must use Buffer.STORAGE`),f(m,i.buffer.byteLength<=y.maxBufferSize,`${n} buffer must fit device.maxBufferSize (${y.maxBufferSize} bytes)`),C(n,o,l(i)),e[n]=i}w(x,`parameters`,c.parameters,`float32`,4);let T=Se(m,`first`,c.first),E=Se(m,`second`,c.second),D=0;for(let[e,t]of[[`first`,T],[`second`,E]]){let n=t.width*t.height,r=t.paddedWidth*t.paddedHeight*32;C(`${e} padded ALIKED activation`,r);let i=Math.ceil(Math.log2(n));C(`${e} candidate sort`,2**i),D+=i*(i+1)/2;for(let[r,i]of t.bands.entries())w(x,`${e}.bands[${r}].values`,i.values,`float32`,n),i.validity!==void 0&&w(x,`${e}.bands[${r}].validity`,i.validity,`uint32`,n);f(m,Math.ceil(r/256)<=y.maxComputeWorkgroupsPerDimension**3,`${e} activation exceeds device.maxComputeWorkgroupsPerDimension`)}let O=Math.ceil(h/64);C(`keypointCount attention tiles`,h*4*O*J),C(`keypointCount assignment`,h**2),C(`keypointCount SDDH normalized corner activations`,h*16*4*128),C(`keypointCount packed transformer row map`,h*2),f(m,Math.ceil(Math.max(h*16*4,h*4*O,Math.ceil(h**2/64),Math.ceil(h*256*3/64)))<=y.maxComputeWorkgroupsPerDimension**3,`keypointCount exceeds device.maxComputeWorkgroupsPerDimension`),f(m,!!c.weights,`weights must supply ALIKED and LightGlue checkpoint views`);let k=u(c.weights,[`aliked`,`projection`,`layers`,`assignment`]);f(m,k.layers?.length===g,`weights.layers must have exactly maximumIterations (${g}) entries`);let j={...k,layers:[...k.layers]};w(x,`weights.aliked`,j.aliked,`float32`,A.length),w(x,`weights.projection`,j.projection,`float32`,ee.length),w(x,`weights.assignment`,j.assignment,`float32`,ne*g),j.layers.forEach((e,t)=>w(x,`weights.layers[${t}]`,e,`float32`,te[t].length));function M(e,t){f(m,!!t,`${e} must supply keypoint output views`);let n=u(t,[`coordinates`,`scores`,`descriptors`,`validity`,`status`]),r=be(m,`${e}.status`,n.status,Z);w(S,`${e}.coordinates`,n.coordinates,`float32`,h*2),w(S,`${e}.scores`,n.scores,`float32`,h),w(S,`${e}.descriptors`,n.descriptors,`float32`,h*128),w(S,`${e}.validity`,n.validity,`uint32`,h);for(let t of Z)(t!==`invalidCount`||r[t]!==void 0)&&w(S,`${e}.status.${t}`,r[t],`uint32`,1);return{...n,status:r}}f(m,!!c.output?.matches,`output must supply first, second and matches`);let N=u(c.output.matches,[`leftRows`,`rightRows`,`scores`,`status`]),P=be(m,`output.matches.status`,N.status,ye),F=N.leftRows?.length;n(m,`output.matches.leftRows length`,F,1,h),w(S,`output.matches.leftRows`,N.leftRows,`uint32`,F),w(S,`output.matches.rightRows`,N.rightRows,`uint32`,F),w(S,`output.matches.scores`,N.scores,`float32`,F);for(let e of ye)(e!==`complete`||P[e]!==void 0)&&w(S,`output.matches.status.${e}`,P[e],`uint32`,1);let I={first:M(`output.first`,c.output.first),second:M(`output.second`,c.output.second),matches:{...N,status:P,capacity:F}};p(m,S,{separateDispatches:!0}),a(m,S,x);let re=_e+D+g*Y;return i(m,re),{id:m,graph:_,first:T,second:E,weights:j,parameters:c.parameters,keypointCount:h,maximumIterations:g,attentionTiles:O,output:I,estimatedCommandNodeCount:re}}var Q={width:32,height:32},we=Q.width+6,Te=we+Q.width,$=16,Ee=1,De={aliked:676876,projection:33088,layer:1250817,assignment:66049};function Oe(){let e=Ee;function t(t,n){return Float32Array.from({length:t},()=>{let t=e++,r=Math.imul(t^t>>>16,2146121005);return r=Math.imul(r^r>>>15,2221713035),(((r^r>>>16)&65535)/32768-1)*n})}return{aliked:t(De.aliked,.1),projection:t(De.projection,.15),layer:t(De.layer,.08),assignment:t(De.assignment,.15)}}function ke(){let e=Float32Array.from({length:Q.width*Q.height},(e,t)=>{let n=t%Q.width,r=Math.floor(t/Q.width),i=Math.sin(n*.19+r*.32)+Math.sin(n*.47-r*.29)+Math.cos(n*r*.011),a=Math.floor(n/8),o=Math.floor(r/7),s=Math.imul(a+15*o+1,73244475)>>>0;return .5+.07*i+((s>>>22)/1023-.5)*.47}),t=(t,n)=>t>=0&&t<Q.width&&n>=0&&n<Q.height?e[n*Q.width+t]:.5,n=Float32Array.from(e,(e,n)=>{let r=n%Q.width,i=Math.floor(n/Q.width),a=(r-4)/(1-55e-5*r),o=i*(1+55e-5*a)+3,s=Math.floor(a),c=Math.floor(o),l=a-s,u=o-c;return(1-u)*((1-l)*t(s,c)+l*t(s+1,c))+u*((1-l)*t(s,c+1)+l*t(s+1,c+1))}),r=new Float32Array(Te*Q.height).fill(NaN);for(let t=0;t<Q.height;t++){let i=t*Q.width,a=i+Q.width;r.set(e.subarray(i,a),t*Te),r.set(n.subarray(i,a),t*Te+we)}return{first:e,second:n,display:r}}async function Ae(e,t){let n=await e.buffer.readAsync();return new t(n.buffer,n.byteOffset,e.length)}var je=C({parameters:T,caption:`Dots mark ALIKED keypoints and blue lines show LightGlue matches from illustrative weights.`,createInputs:({world:e})=>({world:e,...ke()}),build(e,t){function n(t,n){return{grid:Q,bands:[{id:t,format:`float32`,storage:{kind:`buffer`,values:e.upload(t,`float32`,n).view}}]}}let r=t=>e.allocate(t,`uint32`,1),i=(e,t)=>({count:t.view,requiredCount:r(`${e}-required`).view,overflow:r(`${e}-overflow`).view});function a(t){let n=e.allocate(`${t}-pixels`,`float32`,32),a=r(`${t}-count`);return{coordinates:n,count:a,views:{coordinates:n.view,scores:e.allocate(`${t}-scores`,`float32`,$).view,descriptors:e.allocate(`${t}-descriptors`,`float32`,128*$).view,validity:e.allocate(`${t}-validity`,`uint32`,$).view,status:i(t,a)}}}let o=a(`first`),s=a(`second`),c=e.allocate(`left-rows`,`uint32`,$),l=e.allocate(`right-rows`,`uint32`,$),u=r(`match-count`),d=e.allocate(`thresholds`,`float32`,4),f=Oe(),p=t=>e.upload(`weights-${t}`,`float32`,f[t]).view;return e.graph.add(new ge({first:n(`first`,t.first),second:n(`second`,t.second),keypointCount:$,maximumIterations:1,weights:{aliked:p(`aliked`),projection:p(`projection`),layers:[p(`layer`)],assignment:p(`assignment`)},parameters:d.view,output:{first:o.views,second:s.views,matches:{leftRows:c.view,rightRows:l.view,scores:e.allocate(`match-confidence`,`float32`,$).view,status:{...i(`matches`,u),iterationCount:r(`iteration-count`).view,converged:r(`converged`).view,iterationLimitReached:r(`iteration-limit-reached`).view}}}})),{outputs:{display:e.upload(`image-pair`,`float32`,t.display),first:o,second:s,leftRows:c,rightRows:l,count:u},update:({detectionThreshold:e,matchThreshold:t})=>d.write(D({detectionThreshold:e,matchThreshold:t,depthConfidence:1,widthConfidence:1}))}},async afterRun({inputs:{world:e},outputs:t,upload:n}){async function r(t,n){let[[r],i]=await Promise.all([Ae(t.count,Uint32Array),Ae(t.coordinates,Float32Array)]);return Array.from({length:r},(t,r)=>[(i[2*r]+n+.5)/Te*e.width,(1-(i[2*r+1]+.5)/Q.height)*e.height])}let[i,a,[o],s,c]=await Promise.all([r(t.first,0),r(t.second,we),Ae(t.count,Uint32Array),Ae(t.leftRows,Uint32Array),Ae(t.rightRows,Uint32Array)]),l=new Float32Array(4*o);for(let e=0;e<o;e++)l.set(i[s[e]],4*e),l.set(a[c[e]],4*e+2);return{points:i.length+a.length?n(`keypoints`,`float32x2`,Float32Array.from([...i,...a].flat())):null,segments:o?n(`match-links`,`float32x4`,l):null,endpoints:o?n(`matched-keypoints`,`float32x2`,l):null}},interaction:w(T,{kind:`pad`,hint:`filter feature matches`,x:`detectionThreshold`,y:`matchThreshold`,decorate:({detectionThreshold:e,matchThreshold:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Detection ${e.toFixed(5)} · match ${t.toFixed(4)}`})}),draw:({outputs:e,extra:t,theme:n})=>{let r=[...n.categories[0],1];return[{layer:`raster`,context:!0,values:e.display,columns:Te,rows:Q.height,ramp:`grey`,range:[0,1]},...t?.points?[{layer:`dots`,positions:t.points,radius:9}]:[],...t?.segments?[{layer:`lines`,segments:t.segments,radius:3.5,color:r}]:[],...t?.endpoints?[{layer:`dots`,positions:t.endpoints,radius:10,color:r}]:[]]}});export{je as default};