import{c as e,r as t,u as n}from"./mobile-sam-program-D76Ik7n3.js";import{r}from"./monocular-depth-kernels-Cm3NJTax.js";import{t as i}from"./raster-kernel-utils-DFXVd3el.js";import{_ as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as o}from"./analysis-validation-error-CvcPbFHS.js";import{n as s}from"./construction-snapshot-DoJVhTks.js";function c(e,t,n,r,i,a=1,o=0,s=!0){let c=Math.floor((n.side+2*o-i)/a)+1,l=n.channels*i**2,u=n.data;(i!==1||a!==1||o!==0)&&(u=e.allocate(`${t}-patches`,c**2*l,`float32`),e.kernel(u.name,{source:n.data},{destination:u},u.length,`
      let pixel = index / ${l}u;
      let tap = index % ${i**2}u;
      let channel = (index / ${i**2}u) % ${n.channels}u;
      let column = i32(pixel % ${c}u * ${a}u + tap % ${i}u) - ${o};
      let row = i32(pixel / ${c}u * ${a}u + tap / ${i}u) - ${o};
      var value = 0.0;
      if (column >= 0 && row >= 0 && column < ${n.side} && row < ${n.side}) {
        let sourcePixel = u32(row) * ${n.side}u + u32(column);
        value = source[sourceOffset + sourcePixel * ${n.channels}u + channel];
      }
      destination[destinationOffset + index] = value;
    `));let d=e.weight(`${t}.weight`,[r,n.channels,i,i],`transpose`),f=e.multiply(u,d,c**2,l,r);if(s){let n=e.weight(`${t}.bias`,[r]);e.kernel(`${t}-bias`,{weights:e.weightTensor(n)},{destination:f},f.length,`
      destination[destinationOffset + index] += weights[weightsOffset + ${n.offset}u + index % ${r}u];
    `)}return{data:f,side:c,channels:r}}function l(e,t,n){e.kernel(t,{},{destination:n},n.length,`
    destination[destinationOffset + index] = gelu(destination[destinationOffset + index]);
  `,{declarations:r})}function u(e,t,n){let r=e.allocate(`${t}-flags`,n.length,`uint32`);return e.kernel(r.name,{source:n},{flags:r},r.length,`
    flags[flagsOffset + index] = select(1u, 0u, finite(source[sourceOffset + index]));
  `,{declarations:i}),e.reduce(`${t}-invalid`,r)}var d=`
fn resizeCoordinate(pixel: vec2u, sourceSize: vec2u, destinationSize: vec2u) -> vec2f {
  let position = (vec2f(pixel) + vec2f(0.5)) * vec2f(sourceSize) / vec2f(destinationSize) - vec2f(0.5);
  return clamp(position, vec2f(0.0), vec2f(sourceSize - vec2u(1u)));
}

fn bilinearCornerIndices(position: vec2f, size: vec2u) -> vec4u {
  let first = vec2u(position);
  let second = min(first + vec2u(1u), size - vec2u(1u));
  return vec4u(first.y * size.x + first.x, first.y * size.x + second.x,
    second.y * size.x + first.x, second.y * size.x + second.x);
}

fn interpolateBilinear(corners: vec4f, fraction: vec2f) -> f32 {
  return mix(mix(corners.x, corners.y, fraction.x), mix(corners.z, corners.w, fraction.x), fraction.y);
}
`,f=`
fn efficientTAMSigmoid(value: f32) -> f32 {
  let decay = exp(-abs(value));
  return select(decay, 1.0, value >= 0.0) / (1.0 + decay);
}
`,p=`video-segment-anything`,m=1024,h=4,g=64;function _(e,t){o(e,t===`forward`||t===`reverse`,`direction must be 'forward' or 'reverse'`)}function v(e){return e?h:3}var y=Object.freeze({imageSize:512,encoderChannels:192,encoderHeads:3,encoderDepth:12,windowSize:14,windowLayers:Object.freeze([0,1,3,4,6,7,9,10]),embeddingChannels:256,decoderHeads:8,decoderDepth:2,memoryChannels:64,memoryDepth:4});function b(e,t=y){o(e,!!t,`configuration must supply the model dimensions`);let n=s(t,[`imageSize`,`encoderChannels`,`encoderHeads`,`encoderDepth`,`windowSize`,`windowLayers`,`embeddingChannels`,`decoderHeads`,`decoderDepth`,`memoryChannels`,`memoryDepth`]),r=y;a(e,`configuration.imageSize`,n.imageSize,16,r.imageSize),o(e,n.imageSize%16==0,`configuration.imageSize must be divisible by 16`),a(e,`configuration.encoderChannels`,n.encoderChannels,4,r.encoderChannels),a(e,`configuration.encoderHeads`,n.encoderHeads,1,r.encoderHeads),o(e,n.encoderChannels%n.encoderHeads===0&&n.encoderChannels/n.encoderHeads<=g,`configuration.encoderChannels must be divisible by encoderHeads with at most 64 channels per head`),a(e,`configuration.encoderDepth`,n.encoderDepth,1,r.encoderDepth),a(e,`configuration.windowSize`,n.windowSize,1,r.windowSize),o(e,Array.isArray(n.windowLayers)&&n.windowLayers.length<=n.encoderDepth,`configuration.windowLayers must be an array with at most encoderDepth indices`);let i=[...n.windowLayers];for(let t of i)a(e,`configuration.windowLayers index`,t,0,n.encoderDepth-2);return o(e,new Set(i).size===i.length,`configuration.windowLayers indices must be unique`),a(e,`configuration.embeddingChannels`,n.embeddingChannels,8,r.embeddingChannels),a(e,`configuration.decoderHeads`,n.decoderHeads,1,r.decoderHeads),o(e,n.embeddingChannels%8==0&&n.embeddingChannels%(2*n.decoderHeads)==0&&n.embeddingChannels/n.decoderHeads<=g,`configuration.embeddingChannels must be divisible by 8 and twice decoderHeads, with at most 64 channels per head`),a(e,`configuration.decoderDepth`,n.decoderDepth,1,r.decoderDepth),a(e,`configuration.memoryChannels`,n.memoryChannels,4,r.memoryChannels),o(e,n.memoryChannels%4==0&&n.embeddingChannels%n.memoryChannels===0&&n.memoryChannels<n.embeddingChannels,`configuration.memoryChannels must be divisible by 4 and a proper divisor of embeddingChannels`),a(e,`configuration.memoryDepth`,n.memoryDepth,1,r.memoryDepth),{...n,windowLayers:i}}function x(e,t,n){return a(e,`grid.width`,t,1,m),a(e,`grid.height`,n,1,m),{width:t,height:n}}function S(e){let t=(e.imageSize/16)**2*e.memoryChannels,n=7*t;return{spatialFrameLength:t,pointerStart:n,memoryLength:n+16*e.embeddingChannels}}function C(e,t,n=`forward`){let r=p;o(r,!!e,`grid must specify width and height`),_(r,n);let i=b(r,t);return w(x(r,e.width,e.height),i,n===`reverse`)}function w({width:e,height:t},n,r=!1){let{memoryLength:i}=S(n);return{memory:i,memoryState:v(r),maskLogits:e*t,lowResolutionLogits:(n.imageSize/4)**2,iou:1,objectScoreLogit:1,complete:1}}var T=7,E=16,D=30,O=2;function k(e){return`
fn hasLiveMemory() -> bool {
  let count = bankState[bankStateOffset + 1u];
  let cursor = bankState[bankStateOffset + 2u];
  return bankState[bankStateOffset] == ${e?O:1}u && count <= 15u &&
    cursor < ${D}u && (count == 15u || cursor == count);
}
`}function A(e,n){let{memoryLength:r}=S(e);return{bank:t(`memory`,r,`float32`),bankState:t(`memoryState`,v(n),`uint32`),frameIndex:t(`frameIndex`,1,`uint32`)}}function j(e,t){return`
    fn sinePosition(row: u32, channel: u32) -> f32 {
      let axisPosition = select(row / ${e}u, row % ${e}u, channel >= ${t/2}u);
      let frequency = channel % ${t/2}u;
      let phase = f32(axisPosition + 1u) * 6.283185307179586 /
        (${e}.000001 * pow(10000.0, f32(frequency / 2u) * ${4/t}));
      return select(sin(phase), cos(phase), frequency % 2u == 1u);
    }
  `}function M(e,t,n,r,i,a){let o=e.allocate(t,n.length,`float32`);return e.kernel(t,{source:n},{destination:o},n.length,`
    let row = index / ${i}u;
    if (row >= ${a}u) {
      destination[destinationOffset + index] = source[sourceOffset + index];
      return;
    }
    let pixel = row % ${r**2}u;
    let channel = index % ${i}u;
    let pair = channel / 2u;
    let axis = select(pixel % ${r}u, pixel / ${r}u, pair >= ${i/4}u);
    let phase = f32(axis) / pow(10000.0, f32(pair % ${i/4}u) * ${4/i});
    let first = sourceOffset + row * ${i}u + pair * 2u;
    let real = source[first];
    let imaginary = source[first + 1u];
    destination[destinationOffset + index] = select(
      real * cos(phase) - imaginary * sin(phase),
      imaginary * cos(phase) + real * sin(phase),
      channel % 2u == 1u
    );
  `),o}function N(t,r,i,a,o){let s=r.embeddingChannels,c=r.memoryChannels,l=r.imageSize/16,d=l**2,f=t.allocate(`conditioned-vision-input`,i.length,`float32`);if(a){let e=t.weight(`no_mem_embed`,[1,1,s]);return t.kernel(f.name,{vision:i,weights:t.weightTensor(e)},{conditioned:f},i.length,`
      conditioned[conditionedOffset + index] = vision[visionOffset + index] +
        weights[weightsOffset + ${e.offset}u + index % ${s}u];
    `),{conditioned:f,invalid:void 0}}let{bank:p,bankState:m,frameIndex:h}=A(r,o),{pointerStart:g}=S(r),_=s/c,v=T*d,y=v+E*_,b=t.allocate(`invalid-memory-state`,1,`uint32`),x=t.allocate(`memory-attention-mask`,y,`float32`);t.kernel(`mask-unused-history`,{bankState:m,...o&&{frameIndex:h}},{validity:b,attentionMask:x},y,`
    let count = bankState[bankStateOffset + 1u];
    ${o?`
    let currentFrame = frameIndex[frameIndexOffset];
    let previousFrame = bankState[bankStateOffset + 3u];
    let cursor = bankState[bankStateOffset + 2u];
    // After saturation, a cursor below the pointer capacity implies at least one full turn.
    let saturatedMinimum = select(cursor, cursor + ${D}u, cursor < 15u);
    let minimumSteps = select(count, saturatedMinimum, count == 15u);
    // At least this many higher uint32 indices must be available through the anchor.
    let valid = hasLiveMemory() && minimumSteps <= 0xffffffffu - previousFrame &&
      previousFrame > currentFrame && previousFrame - currentFrame == 1u;
    `:`let valid = hasLiveMemory();`}
    if (index == 0u) { validity[validityOffset] = select(1u, 0u, valid); }
    var age = index / ${d}u;
    if (index >= ${v}u) { age = (index - ${v}u) / ${_}u; }
    // Select the IEEE bits at run time. A constant bitcast to infinity is invalid WGSL.
    let maskBits = select(0xff800000u, 0u, valid && age <= count);
    attentionMask[attentionMaskOffset + index] = bitcast<f32>(maskBits);
  `,{declarations:k(o)});let C=t.weight(`maskmem_tpos_enc`,[T,1,1,c]),w=t.allocate(`positioned-memory-tokens`,y*c,`float32`),O=t.allocate(`memory-tokens`,y*c,`float32`);t.kernel(`gather-live-history`,{bank:p,bankState:m,attentionMask:x,weights:t.weightTensor(C)},{memoryKeys:w,memoryValues:O},w.length,`
    let token = index / ${c}u;
    let channel = index % ${c}u;
    var value = 0.0;
    var position = 0.0;
    if (bitcast<u32>(attentionMask[attentionMaskOffset + token]) == 0u) {
      let cursor = bankState[bankStateOffset + 2u];
      if (token < ${v}u) {
        let age = token / ${d}u;
        let pixel = token % ${d}u;
        var slot = 0u;
        var temporalRow = 6u;
        if (age > 0u) {
          slot = 1u + (cursor + ${D}u - age) % 6u;
          temporalRow = age - 1u;
        }
        value = bank[bankOffset + (slot * ${d}u + pixel) * ${c}u + channel];
        position = sinePosition(pixel, channel) +
          weights[weightsOffset + ${C.offset}u + temporalRow * ${c}u + channel];
      } else {
        let row = token - ${v}u;
        let age = row / ${_}u;
        var slot = 0u;
        if (age > 0u) {
          slot = 1u + (cursor + ${D}u - age) % 15u;
        }
        value = bank[bankOffset + ${g}u + slot * ${s}u +
          (row % ${_}u) * ${c}u + channel];
      }
    }
    memoryKeys[memoryKeysOffset + index] = value + position;
    memoryValues[memoryValuesOffset + index] = value;
  `,{declarations:j(l,c)});let N=u(t,`positioned-history`,w);t.kernel(f.name,{vision:i},{conditioned:f},i.length,`
    conditioned[conditionedOffset + index] = vision[visionOffset + index] +
      0.1 * sinePosition(index / ${s}u, index % ${s}u);
  `,{declarations:j(l,s)});let P=(e,r,i,a,o)=>{let u=o?y:d,f=o?c:s,p=n(t,`${e}.q_proj`,r,d,s,s),m=n(t,`${e}.k_proj`,i,u,f,s),h=n(t,`${e}.v_proj`,a,u,f,s),g=M(t,`${e}-query-rope`,p,l,s,d),_=M(t,`${e}-key-rope`,m,l,s,o?v:d),b=t.attend(`${e}-attention`,g,_,h,d,u,s,1,1,o?x:void 0);return n(t,`${e}.out_proj`,b,d,s,s)},F=f;for(let i=0;i<r.memoryDepth;i++){let r=`memory_attention.layers.${i}`,a=e(t,`${r}.norm1`,F,s),o=t.add(`${r}-self-residual`,F,P(`${r}.self_attn`,a,a,a,!1)),c=e(t,`${r}.norm2`,o,s),l=t.add(`${r}-cross-residual`,o,P(`${r}.cross_attn_image`,c,w,O,!0)),u=e(t,`${r}.norm3`,l,s),f=n(t,`${r}.linear1`,u,d,s,s*8,`relu`),p=n(t,`${r}.linear2`,f,d,s*8,s);F=t.add(`${r}-mlp-residual`,l,p)}let I=t.allocate(`invalid-memory`,1,`uint32`);return t.kernel(I.name,{validity:b,invalidValues:N},{invalid:I},1,`
    invalid[invalidOffset] = validity[validityOffset] | invalidValues[invalidValuesOffset];
  `),{conditioned:e(t,`memory_attention.norm`,F,s),invalid:I}}function P(t,r,i,a,o){let{imageSize:s,embeddingChannels:u,memoryChannels:p}=r,m=s/16,h=t.allocate(`memory-mask-canvas`,s**2,`float32`),g=s/4;t.kernel(h.name,o?{highLogits:o}:{lowLogits:a},{canvas:h},h.length,`
    ${o?`let logit = highLogits[highLogitsOffset + index];`:`
    let pixel = vec2u(index % ${s}u, index / ${s}u);
    let coordinate = resizeCoordinate(pixel, vec2u(${g}u), vec2u(${s}u));
    let corners = bilinearCornerIndices(coordinate, vec2u(${g}u));
    let values = vec4f(lowLogits[lowLogitsOffset + corners.x], lowLogits[lowLogitsOffset + corners.y],
      lowLogits[lowLogitsOffset + corners.z], lowLogits[lowLogitsOffset + corners.w]);
    let logit = interpolateBilinear(values, fract(coordinate));
    `}
    canvas[canvasOffset + index] = 20.0 * efficientTAMSigmoid(logit) - 10.0;
  `,{declarations:d+f});let _={data:h,side:s,channels:1};for(let n=0;n<4;n++){let r=`memory_encoder.mask_downsampler.encoder`,i=c(t,`${r}.${n*3}`,_,_.channels*4,3,2,1),a=e(t,`${r}.${n*3+1}`,i.data,i.channels,1e-6);l(t,`${r}.${n*3+2}-gelu`,a),_={...i,data:a}}let v=c(t,`memory_encoder.mask_downsampler.encoder.12`,_,u,1),y=c(t,`memory_encoder.pix_feat_proj`,{data:i,side:m,channels:u},u,1),b=t.add(`add-mask-to-vision`,y.data,v.data);for(let r=0;r<2;r++){let i=`memory_encoder.fuser.layers.${r}`,a=t.weight(`${i}.dwconv.weight`,[u,1,7,7]),o=t.weight(`${i}.dwconv.bias`,[u]),s=t.allocate(`${i}-spatial`,b.length,`float32`);t.kernel(s.name,{source:b,weights:t.weightTensor(a)},{depthwise:s},s.length,`
      let channel = index % ${u}u;
      let pixel = index / ${u}u;
      let column = i32(pixel % ${m}u);
      let row = i32(pixel / ${m}u);
      var total = weights[weightsOffset + ${o.offset}u + channel];
      for (var tapRow = 0; tapRow < 7; tapRow++) {
        let sourceRow = row + tapRow - 3;
        if (sourceRow < 0 || sourceRow >= ${m}) { continue; }
        for (var tapColumn = 0; tapColumn < 7; tapColumn++) {
          let sourceColumn = column + tapColumn - 3;
          if (sourceColumn < 0 || sourceColumn >= ${m}) { continue; }
          let sourceIndex = (u32(sourceRow) * ${m}u + u32(sourceColumn)) * ${u}u + channel;
          let weightIndex = channel * 49u + u32(tapRow * 7 + tapColumn);
          total += source[sourceOffset + sourceIndex] * weights[weightsOffset + ${a.offset}u + weightIndex];
        }
      }
      depthwise[depthwiseOffset + index] = total;
    `);let c=e(t,`${i}.norm`,s,u,1e-6),l=n(t,`${i}.pwconv1`,c,m**2,u,4*u,`gelu`),d=n(t,`${i}.pwconv2`,l,m**2,4*u,u),f=t.weight(`${i}.gamma`,[u]);t.kernel(`${i}-layer-scale`,{weights:t.weightTensor(f)},{output:d},d.length,`
      output[outputOffset + index] *= weights[weightsOffset + ${f.offset}u + index % ${u}u];
    `),b=t.add(`${i}-residual`,b,d)}return c(t,`memory_encoder.out_proj`,{data:b,side:m,channels:u},p,1).data}function F(e,t,n,r,i,a,o){let{bank:s,bankState:c,frameIndex:l}=A(t,r),{spatialFrameLength:u,pointerStart:d}=S(t),f=t.embeddingChannels;e.kernel(`commit-memory`,{candidate:i,pointer:a,complete:o,...!n&&{bankState:c}},{bank:s},i.length+a.length,`
    if (complete[completeOffset] == 0u) { return; }
    ${n?`let spatialSlot = 0u; let pointerSlot = 0u;`:`
      let cursor = bankState[bankStateOffset + 2u];
      let spatialSlot = 1u + cursor % 6u;
      let pointerSlot = 1u + cursor % 15u;
    `}
    if (index < ${u}u) {
      bank[bankOffset + spatialSlot * ${u}u + index] = candidate[candidateOffset + index];
    } else {
      let channel = index - ${u}u;
      bank[bankOffset + ${d}u + pointerSlot * ${f}u + channel] = pointer[pointerOffset + channel];
    }
  `),e.kernel(`advance-memory-state`,{complete:o,...r&&{frameIndex:l}},{bankState:c},1,`
    if (complete[completeOffset] == 0u) { return; }
    ${n?`
      bankState[bankStateOffset] = ${r?O:1}u;
      bankState[bankStateOffset + 1u] = 0u;
      bankState[bankStateOffset + 2u] = 0u;
    `:`
      bankState[bankStateOffset + 1u] = min(15u, bankState[bankStateOffset + 1u] + 1u);
      bankState[bankStateOffset + 2u] = (bankState[bankStateOffset + 2u] + 1u) % ${D}u;
    `}
    ${r?`bankState[bankStateOffset + 3u] = frameIndex[frameIndexOffset];`:``}
  `)}export{p as a,w as c,d,f,y as i,C as l,c as m,F as n,b as o,l as p,P as r,x as s,N as t,_ as u};