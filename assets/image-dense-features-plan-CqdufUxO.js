import{i as e,n as t,o as n,r,t as i}from"./monocular-depth-kernels-Cm3NJTax.js";import{a}from"./monocular-depth-parameters-2w3NUyEB.js";import{t as o}from"./raster-kernel-utils-DFXVd3el.js";function s(e,t,n){let r=n/2,i=n/4;return`
let slot = (index / 2u) % ${r}u;
let patchIndex = index / ${n}u;
let row = f32(patchIndex / ${e}u);
let column = f32(patchIndex % ${e}u);
let axis = select((column + 0.5) / ${e}.0, (row + 0.5) / ${t}.0, slot < ${i}u);
let coordinate = 2.0 * axis - 1.0;
let period = pow(100.0, f32(slot % ${i}u) / ${i}.0);
let phase = 6.283185307179586 * coordinate / period;
destination[destinationOffset + index] = select(cos(phase), sin(phase), index % 2u == 1u);
`}function c(e){let{embeddingWidth:t,headWidth:n,registerCount:r}=e,i=n/2;return`
let token = index / ${3*t}u;
let channel = index % ${3*t}u;
let projection = channel / ${t}u;
let layerBias = select(bias[biasOffset + channel], 0.0, projection == 1u);
let value = source[sourceOffset + index] + layerBias;
if (token <= ${r}u || projection == 2u) {
  destination[destinationOffset + index] = value;
  return;
}
let headChannel = channel % ${n}u;
let pair = headChannel % ${i}u;
let first = index - headChannel + pair;
let secondHalf = headChannel >= ${i}u;
let other = select(first + ${i}u, first, secondHalf);
let otherBias = select(bias[biasOffset + other % ${3*t}u], 0.0, projection == 1u);
let partner = source[sourceOffset + other] + otherBias;
let phase = rotaryOffset + (token - ${r+1}u) * ${n}u + pair * 2u;
let sine = select(-rotary[phase + 1u], rotary[phase + 1u], secondHalf);
destination[destinationOffset + index] = value * rotary[phase] + partner * sine;
`}function l(e,t,n,r,i,a=t){let o=r===`columns`;return`
let channel = index % ${n}u;
let cell = index / ${n}u;
let coordinate = ${o?`cell % ${a}u`:`cell / ${a}u`};
let scale = ${e}.0 / ${t}.0;
let stretch = max(1.0, scale);
let centre = (f32(coordinate) + 0.5) * scale - 0.5;
let first = max(0, i32(ceil(centre - 2.0 * stretch)));
let last = min(${e-1}, i32(floor(centre + 2.0 * stretch)));
let baseCell = ${o?`(cell / ${a}u) * ${e}u`:`cell % ${a}u`};
let baseAddress = sourceOffset + (baseCell${i?` + 1u`:``}) * ${n}u + channel;
let tapStride = ${(o?1:a)*n}u;
let firstSample = source[baseAddress + u32(first) * tapStride];
var magnitude = abs(firstSample);
var constantSamples = true;
for (var tap = first + 1; tap <= last; tap++) {
  let sample = source[baseAddress + u32(tap) * tapStride];
  magnitude = max(magnitude, abs(sample));
  constantSamples = constantSamples && sample == firstSample;
}
// Preserve constants exactly, including values at the float32 limit.
if (constantSamples) {
  destination[destinationOffset + index] = firstSample;
  return;
}
// The uint32-addressed square table has fewer than 2^16 taps per axis.
// If a sample reaches 2^110, divide by 2^18 to keep every finite tap below 2^110.
// The Keys weights have magnitude at most one, so the weighted sum stays below 2^126.
let sampleScale = select(1.0, 262144.0, magnitude >= 1.298074214633707e33);
var weighted = 0.0;
var total = 0.0;
for (var tap = first; tap <= last; tap++) {
  let distance = abs(f32(tap) - centre) / stretch;
  let nearWeight = (1.5 * distance - 2.5) * distance * distance + 1.0;
  let farWeight = ((-0.5 * distance + 2.5) * distance - 4.0) * distance + 2.0;
  let weight = select(select(0.0, farWeight, distance < 2.0), nearWeight, distance < 1.0);
  let sample = source[baseAddress + u32(tap) * tapStride] / sampleScale;
  weighted += sample * weight;
  total += weight;
}
destination[destinationOffset + index] = (weighted / total) * sampleScale;
`}var u=64,d=[`red`,`green`,`blue`];function f(e){if(`kernel`in e)return e.kernel.bindings.map(e=>e.storage);let{source:t,weights:n,destination:r}=e.matrix;return[t,n,r]}function p(f){let{width:p,height:m,model:h,layout:g,masks:_}=f,{embeddingWidth:v,headWidth:y,headCount:b,patchSize:x,positionGridSize:S,registerCount:C,variant:w}=h,T=w===`dinov3`,E=p/x,D=m/x,O=E*D,k=1+C,A=k+O,j=3*x**2,M=[],N=(e,t,n=`float32`)=>({name:e,length:t,format:n}),P=(e,t)=>({name:e,storage:t}),F=(e,t)=>({name:e,storage:t,access:`read_write`}),I=e=>{let{buffer:t,offset:n,shape:r}=g.tensors[e];return{name:e,buffer:t,offset:n,length:a(r)}},L=(e,t,n)=>M.push({name:e,kernel:t,capture:n}),R=(e,t,n,r,i=!1)=>L(e.name,{invocationCount:e.length,bindings:[...t,F(`destination`,e)],body:n,declarations:r},i?e:void 0),z=N(`invalid-image`,1,`uint32`),B={name:`invalid`,storage:z,access:`atomic`};L(`clear-invalid`,{invocationCount:1,bindings:[F(`invalid`,z)],body:`invalid[invalidOffset] = 0u;`});let V=f.initialTokens?void 0:N(`patch-input`,O*j);V&&R(V,[...d.map(e=>P(e,e)),...d.flatMap((e,t)=>_[t]?[P(`${e}Mask`,`${e}Mask`)]:[]),B],`
let patchIndex = index / ${j}u;
let component = index % ${j}u;
let channel = component / ${x**2}u;
let column = (patchIndex % ${E}u) * ${x}u + component % ${x}u;
let row = (patchIndex / ${E}u) * ${x}u + (component / ${x}u) % ${x}u;
let pixel = row * ${p}u + column;
var sample = 0.0;
var present = true;
switch channel {
  ${d.map((e,t)=>`case ${t}u: {
    sample = ${e}[${e}Offset + pixel];
    ${_[t]?`present = ${e}Mask[${e}MaskOffset + pixel] != 0u;`:``}
  }`).join(`
`)}
  default: {}
}
let valid = present && finite(sample) && sample >= 0.0 && sample <= 1.0;
if (!valid) { atomicOr(&invalid[invalidOffset], 1u); }
let means = vec3f(0.485, 0.456, 0.406);
let deviations = vec3f(0.229, 0.224, 0.225);
destination[destinationOffset + index] = (select(0.0, sample, valid) - means[channel]) / deviations[channel];
`,o,!0);let H=T?N(`rotary-table`,O*y):void 0;H&&R(H,[],s(E,D,y),void 0,!0);let U=(e,t,n,i,a)=>{let[o,s]=g.tensors[`${t}.weight`].shape,l=N(`${e}-matrix`,i*s),u=N(e,i*s);M.push({name:l.name,matrix:{source:n,weights:I(`${t}.weight`),destination:l,rows:i,inner:o,columns:s}});let d=[P(`source`,l),P(`bias`,I(`${t}.bias`))];if(a?.rotary)return d.push(P(`rotary`,a.rotary)),R(u,d,c(h),void 0,!0),u;a?.residual&&d.push(P(`residual`,a.residual.source),P(`gain`,I(a.residual.scale)));let f=a?.gelu?`gelu(value)`:a?.residual?`residual[residualOffset + index] + gain[gainOffset + channel] * value`:`value`;return R(u,d,`
let channel = index % ${s}u;
let value = source[sourceOffset + index] + bias[biasOffset + channel];
destination[destinationOffset + index] = ${f};
`,a?.gelu?r:void 0,!0),u},W=`initialTokens`;if(V){let e=U(`patch-embedding`,`patch_embed.proj`,V,O),t=N(`tokens`,A*v),n=!T&&(E!==S||D!==S),r=n&&h.positionInterpolation===`antialiased`,a;if(r){let e=N(`position-columns`,S*E*v);a=N(`position-rows`,O*v),R(e,[P(`source`,I(`pos_embed`))],l(S,E,v,`columns`,!0)),R(a,[P(`source`,e)],l(S,D,v,`rows`,!1,E))}let o=h.positionInterpolation===`legacy`?`0.1`:`0.0`,s=r?`let position = positions[positionsOffset + patchIndex * ${v}u + channel];`:n?`
let inverseScale = vec2f(${S}.0 / (${E}.0 + ${o}),
  ${S}.0 / (${D}.0 + ${o}));
let coordinate = (vec2f(f32(patchIndex % ${E}u), f32(patchIndex / ${E}u)) + vec2f(0.5)) *
  inverseScale - vec2f(0.5);
let position = sampleBicubic(coordinate, vec2u(${S}u), ${v}u, channel, sourceOffset + ${v}u);
`:`
let position = ${T?`0.0`:`source[sourceOffset + (patchIndex + 1u) * ${v}u + channel]`};
`;R(t,[P(`embedding`,e),P(`classToken`,I(`cls_token`)),...C?[P(`registers`,I(`register_tokens`))]:[],...T?[]:[P(`source`,I(`pos_embed`))],...a?[P(`positions`,a)]:[]],`
let token = index / ${v}u;
let channel = index % ${v}u;
if (token == 0u) {
  destination[destinationOffset + index] = classToken[classTokenOffset + channel]${T?``:` + source[sourceOffset + channel]`};
  return;
}
${C?`
if (token < ${k}u) {
  destination[destinationOffset + index] = registers[registersOffset + index - ${v}u];
  return;
}`:``}
let patchIndex = token - ${k}u;
${s}
destination[destinationOffset + index] = embedding[embeddingOffset + patchIndex * ${v}u + channel] + position;
`,n&&!r?i:void 0,!0),W=t}let G=(e,t,r,i=0)=>{let a=A-i,o=N(e,a*v),s=n(v,i),c=T?s.replace(`sqrt(1e-6)`,`sqrt(1e-5)`):s;return L(e,{invocationCount:a,bindings:[P(`source`,r),P(`gain`,I(`${t}.weight`)),P(`shift`,I(`${t}.bias`)),F(`destination`,o)],body:c},o),o},K=e(A,v,b);for(let e=0;e<h.blockCount;e++){let t=`blocks.${e}`,n=`block-${e}`,r=G(`${n}-norm1`,`${t}.norm1`,W),i=U(`${n}-projections`,`${t}.attn.qkv`,r,A,{rotary:H}),a=N(`${n}-attention`,A*v);L(a.name,{invocationCount:A*b*u,cooperative:!0,bindings:[P(`projections`,i),F(`destination`,a)],...K},a),W=U(`${n}-attention-residual`,`${t}.attn.proj`,a,A,{residual:{source:W,scale:`${t}.ls1.gamma`}});let o=U(`${n}-gelu`,`${t}.mlp.fc1`,G(`${n}-norm2`,`${t}.norm2`,W),A,{gelu:!0});W=U(n,`${t}.mlp.fc2`,o,A,{residual:{source:W,scale:`${t}.ls2.gamma`}})}let q=G(`patch-features`,`norm`,W,k);L(`check-patches`,{invocationCount:q.length,bindings:[P(`source`,q),B],declarations:o,body:`if (!finite(source[sourceOffset + index])) { atomicOr(&invalid[invalidOffset], 1u); }`}),f.pixelEmbeddings&&L(`upsample-pixels`,{invocationCount:p*m*v,bindings:[P(`source`,q),B,F(`destination`,`pixelEmbeddings`)],declarations:t+o,body:`
let featureRow = index / ${v}u;
let pixel = vec2u(featureRow % ${p}u, featureRow / ${p}u);
// Use a doubled lattice so that the first patch centre has coordinate patchSize - 1.
let origin = vec2u(${x-1}u);
let position = max(2u * pixel, origin) - origin;
let dimensions = vec2u(${E}u, ${D}u);
let destinationSize = 2u * ${x}u * (dimensions - vec2u(1)) + vec2u(1);
let value = sampleAlignCorners(position, dimensions, destinationSize, ${v}u, index % ${v}u);
if (!finite(value)) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + index] = value;
`});let J=(e,t,n)=>L(`publish-${e}`,{invocationCount:t,bindings:[P(`invalid`,z),F(`destination`,`${e}Embeddings`),...e===`patch`?[P(`source`,q)]:[],...n?[F(`validity`,`${e}Validity`)]:[]],declarations:o,body:`
let valid = invalid[invalidOffset] == 0u;
${e===`patch`?`
destination[destinationOffset + index] = select(missing(), source[sourceOffset + index], valid);
`:`
if (!valid) { destination[destinationOffset + index] = missing(); }
`}
${n?`
if (index % ${v}u == 0u) {
  validity[validityOffset + index / ${v}u] = u32(valid);
}`:``}
`});return J(`patch`,q.length,f.patchValidity),f.pixelEmbeddings&&J(`pixel`,p*m*v,f.pixelValidity),L(`publish-status`,{invocationCount:1,bindings:[P(`invalid`,z),F(`complete`,`complete`)],body:`complete[completeOffset] = u32(invalid[invalidOffset] == 0u);`}),M}export{f as i,u as n,p as r,d as t};