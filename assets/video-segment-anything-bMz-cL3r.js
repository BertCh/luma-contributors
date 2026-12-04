import{a as e,c as t,d as n,f as r,l as i,m as a,n as o,o as s,p as c,r as l,s as u,t as d,u as f}from"./efficienttam-memory-yyCT9pGi.js";import{rt as p}from"./dist-DkmyNt-b.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{N as h,P as g,_,j as v,v as y,w as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as x,r as S}from"./analysis-validation-error-CvcPbFHS.js";import{n as C,r as w,t as T}from"./construction-snapshot-DoJVhTks.js";import{a as E,i as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as O,c as k,d as A,i as j,l as M,n as N,r as P,s as F,t as I,u as L}from"./mobile-sam-program-D76Ik7n3.js";import{t as R}from"./raster-kernel-utils-DFXVd3el.js";import{t as z}from"./monocular-depth-kernels-Cm3NJTax.js";import{b as B}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as V}from"./gpu-neural-flash-attention-BQWmPz17.js";import{A as H,B as U,V as W}from"./pointer-overlay-BrluZLp7.js";import{n as G}from"./define-run-CmSjKmXo.js";import{bo as ee}from"./entry-preview-BpX85BBF.js";function te(e,t){let{imageSize:n,embeddingChannels:r}=t,i=n**2,o=P(`maskPrompt`,i,`uint32`),s=e.allocate(`binary-mask-prompt`,i,`float32`),l=e.allocate(`mask-prompt-high-logits`,i,`float32`),u=e.allocate(`invalid-mask-prompt-pixels`,i,`uint32`),d=e.allocate(`foreground-mask-prompt-pixels`,i,`uint32`);e.kernel(`read-mask-prompt`,{maskPrompt:o},{mask:s,highLogits:l,flags:u,foregroundRows:d},i,`
    let value = maskPrompt[maskPromptOffset + index];
    let foreground = value == 1u;
    mask[maskOffset + index] = select(0.0, 1.0, foreground);
    highLogits[highLogitsOffset + index] = select(-10.0, 10.0, foreground);
    flags[flagsOffset + index] = u32(value > 1u);
    foregroundRows[foregroundRowsOffset + index] = u32(foreground);
  `);let f=e.reduce(`invalid-mask-prompt`,u),p=e.reduce(`mask-prompt-appearance`,d),m=e.allocate(`mask-prompt-object-score`,1,`float32`),h=e.allocate(`mask-prompt-iou`,1,`float32`);e.kernel(`mask-prompt-scores`,{appearance:p},{objectScore:m,selectedScore:h},1,`
    objectScore[objectScoreOffset] = select(-10.0, 10.0, appearance[appearanceOffset] != 0u);
    selectedScore[selectedScoreOffset] = 1.0;
  `);let g=n/4,_=e.allocate(`mask-prompt-low-logits`,g**2,`float32`);e.kernel(_.name,{highLogits:l},{lowLogits:_},_.length,`
    let center = vec2i(i32(index % ${g}u), i32(index / ${g}u)) * 4;
    var total = 0.0;
    var weightSum = 0.0;
    for (var tapRow = -2; tapRow <= 5; tapRow++) {
      let row = center.y + tapRow;
      if (row < 0 || row >= ${n}) { continue; }
      let rowWeight = 1.0 - abs(f32(tapRow) - 1.5) / 4.0;
      for (var tapColumn = -2; tapColumn <= 5; tapColumn++) {
        let column = center.x + tapColumn;
        if (column < 0 || column >= ${n}) { continue; }
        let weight = rowWeight * (1.0 - abs(f32(tapColumn) - 1.5) / 4.0);
        total += weight * highLogits[highLogitsOffset + u32(row * ${n} + column)];
        weightSum += weight;
      }
    }
    lowLogits[lowLogitsOffset + index] = total / weightSum;
  `);let v=a(e,`mask_downsample`,{data:s,side:n,channels:1},1,4,4),y=`sam_prompt_encoder.mask_downscaling`,b=a(e,`${y}.0`,v,4,2,2),x=k(e,`${y}.1`,b.data,b.channels,1e-6);c(e,`${y}.2-gelu`,x);let S=a(e,`${y}.3`,{...b,data:x},16,2,2),C=k(e,`${y}.4`,S.data,S.channels,1e-6);c(e,`${y}.5-gelu`,C);let{data:w}=a(e,`${y}.6`,{...S,data:C},r,1);return{dense:w,invalid:f,objectScore:m,selectedScore:h,lowLogits:_,highLogits:l}}function K(e,t,n,r){let i=e.weight(`no_obj_ptr`,[1,r]);e.kernel(`empty-mask-prompt-pointer`,{objectScore:t,weights:e.weightTensor(i)},{pointer:n},r,`
    if (objectScore[objectScoreOffset] <= 0.0) {
      pointer[pointerOffset + index] = weights[weightsOffset + ${i.offset}u + index];
    }
  `)}var q=4,ne=0,re=1,ie=2,ae=6;function oe(e,t,n,i,a,o,s){let c=t.embeddingChannels,l=t.imageSize/16,u=o?2:0,d=ae+(Math.max(1,a+u)+1),f=`sam_prompt_encoder`,p=e.weight(`${f}.pe_layer.positional_encoding_gaussian_matrix`,[2,c/2]),m=e.weightTensor(p),h=Array.from({length:4},(t,n)=>e.weight(`${f}.point_embeddings.${n}.weight`,[1,c])),g=e.weight(`${f}.not_a_point_embed.weight`,[1,c]),_=e.weight(`${f}.no_mask_embed.weight`,[1,c]),v=s?te(e,t):void 0,y=v?.dense,b=`sam_mask_decoder`,x=e.weight(`${b}.obj_score_token.weight`,[1,c]),S=e.weight(`${b}.iou_token.weight`,[1,c]),C=e.weight(`${b}.mask_tokens.weight`,[q,c]),w=e.weightTensor(C),T=P(`points.coordinates`,a*2,`float32`),E=P(`points.labels`,a,`uint32`),D=P(`box`,4,`float32`),j={...a>0&&{points:T,labels:E},...o&&{box:D}},N=e.allocate(`invalid-prompts`,Math.max(a,1),`uint32`);e.kernel(N.name,j,{invalidRows:N},N.length,`
    var valid = true;
    ${a>0?`
      let point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
      valid = finite(point.x) && finite(point.y) && all(point >= vec2f(0.0)) &&
        point.x < ${n.width}.0 && point.y < ${n.height}.0 && labels[labelsOffset + index] <= 1u;
    `:``}
    ${o?`
      if (index == 0u) {
        let left = box[boxOffset];
        let top = box[boxOffset + 1u];
        let right = box[boxOffset + 2u];
        let bottom = box[boxOffset + 3u];
        valid = valid && finite(left) && finite(top) && finite(right) && finite(bottom) &&
          left >= 0.0 && top >= 0.0 && right > left && bottom > top &&
          right <= ${n.width}.0 && bottom <= ${n.height}.0;
      }
    `:``}
    invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);
  `,{declarations:R});let I=e.reduce(`invalid-prompt-data`,N),z=`
    fn fourierPosition(position: vec2f, channel: u32) -> f32 {
      let frequency = positionalOffset + ${p.offset}u + channel % ${c/2}u;
      let scaled = 2.0 * position - vec2f(1.0);
      let phase = 6.283185307179586 * dot(scaled,
        vec2f(positional[frequency], positional[frequency + ${c/2}u]));
      return select(sin(phase), cos(phase), channel >= ${c/2}u);
    }
  `,B=e.allocate(`video-decoder-tokens`,d*c,`float32`);e.kernel(B.name,{positional:m,outputTokens:w,invalid:I,...j},{tokens:B},B.length,`
    let channel = index % ${c}u;
    let row = index / ${c}u;
    var value = positional[positionalOffset + ${g.offset}u + channel];
    if (row == ${ne}u) {
      value = outputTokens[outputTokensOffset + ${x.offset}u + channel];
    } else if (row == ${re}u) {
      value = outputTokens[outputTokensOffset + ${S.offset}u + channel];
    } else if (row < ${ae}u) {
      value = outputTokens[outputTokensOffset + ${C.offset}u + (row - ${ie}u) * ${c}u + channel];
    } else if (invalid[invalidOffset] == 0u) {
      let prompt = row - ${ae}u;
      var weightOffset = ${g.offset}u;
      var coordinate = vec2f(0.0);
      var hasCoordinate = false;
      ${o?`
        if (prompt < 2u) {
          let first = boxOffset + prompt * 2u;
          coordinate = vec2f(box[first], box[first + 1u]);
          weightOffset = select(${h[2].offset}u, ${h[3].offset}u, prompt == 1u);
          hasCoordinate = true;
        }
      `:``}
      ${a>0?`
        if (${o?`prompt >= 2u && `:``}prompt < ${u+a}u) {
          let click = prompt - ${u}u;
          let first = pointsOffset + click * 2u;
          coordinate = vec2f(points[first], points[first + 1u]);
          weightOffset = select(${h[0].offset}u, ${h[1].offset}u,
            labels[labelsOffset + click] == 1u);
          hasCoordinate = true;
        }
      `:``}
      if (hasCoordinate) {
        let normalized = coordinate / vec2f(${n.width}.0, ${n.height}.0) +
          vec2f(0.5 / ${t.imageSize}.0);
        value = positional[positionalOffset + weightOffset + channel] + fourierPosition(normalized, channel);
      }
    }
    tokens[tokensOffset + index] = value;
  `,{declarations:z});let V=(t,n)=>{let r=e.allocate(t,i.length,`float32`);return e.kernel(t,{source:n,positional:m},{destination:r},r.length,`
      let row = index / ${c}u;
      let center = vec2f(f32(row % ${l}u), f32(row / ${l}u)) + vec2f(0.5);
      destination[destinationOffset + index] = source[sourceOffset + index] +
        fourierPosition(center / ${l}.0, index % ${c}u);
    `,{declarations:z}),r},H=(n,r,i,a,o)=>{let s=r.length/c,l=i.length/c,u=o?c/2:c,d=L(e,`${n}.q_proj`,r,s,c,u),f=L(e,`${n}.k_proj`,i,l,c,u),p=L(e,`${n}.v_proj`,a,l,c,u),m=O(e,n,d,f,p,s,l,u,t.decoderHeads);return L(e,`${n}.out_proj`,m,s,u,c)},U=B,W=e.allocate(`video-decoder-image`,i.length,`float32`);e.kernel(W.name,{image:i,...y?{densePrompt:y}:{positional:m}},{keys:W},W.length,`
    keys[keysOffset + index] = image[imageOffset + index] +
      ${y?`densePrompt[densePromptOffset + index]`:`positional[positionalOffset + ${_.offset}u + index % ${c}u]`};
  `);let G=`${b}.transformer`;for(let n=0;n<t.decoderDepth;n++){let t=`${G}.layers.${n}`,r=n===0?U:e.add(`${t}-self-position`,U,B);U=k(e,`${t}.norm1`,H(`${t}.self_attn`,r,r,U,!1),c,1e-5,n===0?void 0:U);let i=V(`${t}-image-position`,W),a=e.add(`${t}-query-position`,U,B);U=k(e,`${t}.norm2`,H(`${t}.cross_attn_token_to_image`,a,i,W,!0),c,1e-5,U);let o=L(e,`${t}.mlp.layers.0`,U,d,c,c*8,`relu`),s=L(e,`${t}.mlp.layers.1`,o,d,c*8,c);U=k(e,`${t}.norm3`,s,c,1e-5,U);let l=e.add(`${t}-updated-query-position`,U,B);W=k(e,`${t}.norm4`,H(`${t}.cross_attn_image_to_token`,i,l,U,!0),c,1e-5,W)}let ee=e.add(`${G}-final-query-position`,U,B),oe=V(`${G}-final-image-position`,W);U=k(e,`${G}.norm_final_attn`,H(`${G}.final_attn_token_to_image`,ee,oe,W,!0),c,1e-5,U);let J=(t,n)=>{let r=e.allocate(t,c,`float32`);return e.kernel(t,{queries:U},{token:r},c,`
      token[tokenOffset + index] = queries[queriesOffset + ${n*c}u + index];
    `),r},Y=(t,n,r)=>{let i=L(e,`${t}.layers.0`,n,1,c,c,`relu`),a=L(e,`${t}.layers.1`,i,1,c,c,`relu`);return L(e,`${t}.layers.2`,a,1,c,r)},se=Y(`${b}.pred_obj_score_head`,J(`object-token`,ne),1),ce=Y(`${b}.iou_prediction_head`,J(`quality-token`,re),q),le=Array.from({length:q},(e,t)=>Y(`${b}.output_hypernetworks_mlps.${t}`,J(`mask-token-${t}`,ie+t),c/8)),ue=!y&&a+u<=1,X=+!!ue,de=ue?3:1,Z=e.allocate(`selected-mask-token-index`,1,`uint32`),Q=e.allocate(`invalid-mask-head`,1,`uint32`),fe=e.allocate(`selected-iou`,1,`float32`);e.kernel(`select-video-mask`,{scores:ce,objectScore:se},{selection:Z,selectedScore:fe,invalidHead:Q},1,`
    var best = ${X}u;
    var score = efficientTAMSigmoid(scores[scoresOffset + best]);
    var valid = finite(scores[scoresOffset + best]) && finite(objectScore[objectScoreOffset]);
    for (var mask = ${X+1}u; mask < ${X+de}u; mask++) {
      let candidate = scores[scoresOffset + mask];
      let confidence = efficientTAMSigmoid(candidate);
      valid = valid && finite(candidate);
      if (confidence > score) {
        score = confidence;
        best = mask;
      }
    }
    selection[selectionOffset] = best;
    selectedScore[selectedScoreOffset] = score;
    invalidHead[invalidHeadOffset] = select(1u, 0u, valid);
  `,{declarations:R+r});let pe=e.allocate(`selected-mask-token`,c,`float32`);e.kernel(pe.name,{queries:U,selection:Z},{selectedToken:pe},c,`
    let row = selection[selectionOffset] + ${ie}u;
    selectedToken[selectedTokenOffset + index] = queries[queriesOffset + row * ${c}u + index];
  `);let $=Y(`obj_ptr_proj`,pe,c),me=e.weight(`no_obj_ptr`,[1,c]);if(e.kernel(`occluded-pointer`,{objectScore:se,weights:e.weightTensor(me)},{pointer:$},c,`
    if (objectScore[objectScoreOffset] <= 0.0) {
      pointer[pointerOffset + index] = weights[weightsOffset + ${me.offset}u + index];
    }
  `),v)return K(e,v.objectScore,$,c),{...v,invalidHead:Q,pointer:$};let he=A(e,`${b}.output_upscaling.0`,{data:W,side:l,channels:c},c/4),ge=M(e,`${b}.output_upscaling.1`,he),_e=A(e,`${b}.output_upscaling.3`,ge,c/8),ve=le.slice(X,X+de),ye=Object.fromEntries(ve.map((e,t)=>[`network${t}`,e])),be=e.allocate(`selected-low-logits`,_e.side**2,`float32`);return e.kernel(be.name,{features:_e.data,weights:e.weightTensor(_e.bias),selection:Z,objectScore:se,...ye},{lowLogits:be},be.length,`
    var logit = -1024.0;
    if (objectScore[objectScoreOffset] > 0.0) {
      let mask = selection[selectionOffset] - ${X}u;
      logit = 0.0;
      for (var channel = 0u; channel < ${_e.channels}u; channel++) {
        var coefficient = network0[network0Offset + channel];
        ${ue?`
          if (mask == 1u) { coefficient = network1[network1Offset + channel]; }
          if (mask == 2u) { coefficient = network2[network2Offset + channel]; }
        `:``}
        logit += readUpscaled(index, channel) * coefficient;
      }
    }
    lowLogits[lowLogitsOffset + index] = logit;
  `,{declarations:F(_e,`gelu`)}),{invalid:I,invalidHead:Q,lowLogits:be,pointer:$,objectScore:se,selectedScore:fe,highLogits:void 0}}var J=[`red`,`green`,`blue`],Y=14;function se(e,t,r,i){let{width:o,height:s}=r,{imageSize:c,encoderChannels:l,encoderHeads:u,embeddingChannels:d}=t,f=o*s,p=Object.fromEntries(J.map(e=>[e,P(e,f,`float32`)])),m=Object.fromEntries(J.filter((e,t)=>i[t]).map(e=>[`${e}Validity`,P(`${e}Validity`,f,`uint32`)])),h=e.allocate(`invalid-image-pixels`,f,`uint32`);e.kernel(h.name,{...p,...m},{badPixels:h},f,`
    let valid = ${J.map((e,t)=>`
      readRGB(${e}[${e}Offset + index])
      ${i[t]?`&& ${e}Validity[${e}ValidityOffset + index] != 0u`:``}`).join(` && `)};
    badPixels[badPixelsOffset + index] = select(1u, 0u, valid);
  `,{declarations:`
    ${R}
    fn readRGB(value: f32) -> bool { return finite(value) && value >= 0.0 && value <= 1.0; }
  `});let g=e.reduce(`invalid-image`,h),_=e.allocate(`normalized-rgb`,c**2*3,`float32`);e.kernel(_.name,{...p,invalid:g},{normalized:_},_.length,`
    normalized[normalizedOffset + index] = 0.0;
    if (invalid[invalidOffset] != 0u) { return; }
    let pixel = index / 3u;
    let channel = index % 3u;
    let size = vec2u(${o}u, ${s}u);
    let coordinate = resizeCoordinate(vec2u(pixel % ${c}u, pixel / ${c}u), size,
      vec2u(${c}u));
    let corners = bilinearCornerIndices(coordinate, size);
    let values = vec4f(rgbAt(channel, corners.x), rgbAt(channel, corners.y),
      rgbAt(channel, corners.z), rgbAt(channel, corners.w));
    let mean = vec3f(0.485, 0.456, 0.406);
    let deviation = vec3f(0.229, 0.224, 0.225);
    normalized[normalizedOffset + index] =
      (interpolateBilinear(values, fract(coordinate)) - mean[channel]) / deviation[channel];
  `,{declarations:`
    ${n}
    fn rgbAt(channel: u32, pixel: u32) -> f32 {
      if (channel == 0u) { return red[redOffset + pixel]; }
      if (channel == 1u) { return green[greenOffset + pixel]; }
      return blue[blueOffset + pixel];
    }
  `});let v=`image_encoder.trunk`,y=a(e,`${v}.patch_embed.proj`,{data:_,side:c,channels:3},l,16,16),{side:b}=y,x=b**2,S=e.weight(`${v}.pos_embed`,[1,197,l]);e.kernel(`add-learned-image-position`,{source:e.weightTensor(S)},{embedding:y.data},y.data.length,`
    let row = index / ${l}u;
    let channel = index % ${l}u;
    let pixel = vec2f(f32(row % ${b}u), f32(row / ${b}u));
    let coordinate = (pixel + vec2f(0.5)) * ${Y}.0 / ${b}.0 - vec2f(0.5);
    embedding[embeddingOffset + index] += sampleBicubic(coordinate, vec2u(${Y}u),
      ${l}u, channel, sourceOffset + ${S.offset+l}u);
  `,{declarations:z});let C=y.data,w=l/u;for(let n=0;n<t.encoderDepth;n++){let r=`${v}.blocks.${n}`,i=t.windowLayers.includes(n)?t.windowSize:b,a=Math.ceil(b/i),o=a**2,s=i**2,c=o*s*l,d=k(e,`${r}.norm1`,C,l,1e-6),f=e.allocate(`${r}-window-input`,c,`float32`);e.kernel(f.name,{source:d},{windowed:f},c,`
      let row = index / ${l}u;
      let window = row / ${s}u;
      let cell = row % ${s}u;
      let column = window % ${a}u * ${i}u + cell % ${i}u;
      let line = window / ${a}u * ${i}u + cell / ${i}u;
      var result = 0.0;
      if (column < ${b}u && line < ${b}u) {
        result = source[sourceOffset + (line * ${b}u + column) * ${l}u + index % ${l}u];
      }
      windowed[windowedOffset + index] = result;
    `);let p=L(e,`${r}.attn.qkv`,f,o*s,l,3*l),m=e.allocate(`${r}-query`,c,`float32`),h=e.allocate(`${r}-key`,c,`float32`),g=e.allocate(`${r}-value`,c,`float32`);e.kernel(`${r}-head-major`,{packed:p},{query:m,key:h,value:g},c,`
      let headRow = index / ${w}u;
      let window = headRow / ${s*u}u;
      let head = headRow / ${s}u % ${u}u;
      let row = window * ${s}u + headRow % ${s}u;
      let first = packedOffset + row * ${3*l}u + head * ${w}u + index % ${w}u;
      query[queryOffset + index] = packed[first];
      key[keyOffset + index] = packed[first + ${l}u];
      value[valueOffset + index] = packed[first + ${2*l}u];
    `);let _=e.attend(`${r}-attention`,m,h,g,s,s,w,o,u),y=e.allocate(`${r}-image-order`,x*l,`float32`);e.kernel(y.name,{source:_},{unwindowed:y},y.length,`
      let row = index / ${l}u;
      let channel = index % ${l}u;
      let column = row % ${b}u;
      let line = row / ${b}u;
      let window = line / ${i}u * ${a}u + column / ${i}u;
      let cell = line % ${i}u * ${i}u + column % ${i}u;
      let head = channel / ${w}u;
      let offset = ((window * ${u}u + head) * ${s}u + cell) * ${w}u;
      unwindowed[unwindowedOffset + index] = source[sourceOffset + offset + channel % ${w}u];
    `);let S=L(e,`${r}.attn.proj`,y,x,l,l),T=e.add(`${r}-attention-residual`,C,S),E=k(e,`${r}.norm2`,T,l,1e-6),D=L(e,`${r}.mlp.layers.0`,E,x,l,4*l,`gelu`),O=L(e,`${r}.mlp.layers.1`,D,x,4*l,l);C=e.add(`${r}-mlp-residual`,T,O)}let T=`image_encoder.neck.convs.0`,E=a(e,`${T}.conv_1x1`,{data:C,side:b,channels:l},d,1,1,0,!1),D=k(e,`${T}.norm_0`,E.data,d,1e-6),O=a(e,`${T}.conv_3x3`,{data:D,side:b,channels:d},d,3,1,1,!1);return{vision:k(e,`${T}.norm_1`,O.data,d,1e-6),invalid:g}}var ce=32,le=4,ue=class extends I{attentions=[];invalidAttention=this.allocate(`invalid-neural-attention`,1,`uint32`);attend(e,t,n,r,i,a,o,s,c,l){let u=this.allocate(e,s*c*i*o,`float32`),d=l?le:s===1&&c===1?ce:i,f=this.allocate(`${e}-completeness`,Math.ceil(i/d),`uint32`),p=this.attentions.length!==0;this.attentions.push({step:this.steps.length,name:e,query:t,key:n,value:r,result:u,rows:i,keys:a,width:o,batches:s,heads:c,chunkRows:d,complete:f,mask:l});let m=this.invalidAttention;return this.kernel(`${e}-collect-completeness`,{complete:f},{failure:m},1,`
      var invalid = ${p?`failure[failureOffset]`:`0u`};
      for (var chunk = 0u; chunk < ${f.length}u; chunk++) {
        invalid |= u32(complete[completeOffset + chunk] != 1u);
      }
      failure[failureOffset] = invalid;
    `),u}get estimatedCommandNodeCount(){return super.estimatedCommandNodeCount+this.attentions.reduce((e,t)=>e+Math.ceil(t.rows/t.chunkRows)*(8+Math.ceil(Math.log2(t.keys))),0)}lower(e,t,n,r){let i={...r};for(let n of this.scratch)i[n.name]=B(e,`${t}-${n.name}`,n.format,n.length);let a=e=>i[e.name],o=(t,n,r)=>{let i=a(t);return n===0&&r===i.length?i:e.createDataView(i.buffer,{format:`float32`,byteOffset:i.byteOffset+n*4,length:r})},s=this.attentions.map(r=>{let{name:s,query:c,key:l,value:u,result:d,rows:f,keys:p,width:m,batches:h,heads:g,chunkRows:_,complete:v,mask:y}=r;return Array.from({length:Math.ceil(f/_)},(r,b)=>{let x=b*_,S=Math.min(_,f-x),C=h*g*S*m,w=i[v.name];return new V({id:`${t}-${s}-${b}`,device:n,batchSize:h,headCount:g,queryCount:S,keyCount:p,queryWidth:m,valueWidth:m,query:o(c,x*m,C),key:a(l),inputValues:a(u),mask:y?{values:a(y),shape:[1,1,1,p]}:void 0,output:{values:o(d,x*m,C),status:{complete:e.createDataView(w.buffer,{format:`uint32`,byteOffset:w.byteOffset+b*4,length:1})}}})})}),c=(r,a)=>{if(r===a)return[];let o=new I,s={},c=e=>{s[e.name]=i[e.name]};for(let e of this.steps.slice(r,a))switch(o.steps.push(e),e.kind){case`kernel`:for(let t of[...Object.values(e.reads),...Object.values(e.writes)])c(t);break;case`multiply`:{let t=this.weightTensor(e.weight);o.weightGroups.set(e.weight.group,t),c(t),c(e.input),c(e.result);break}case`reduce`:c(e.input),c(e.result);break;case`add`:c(e.input),c(e.residual),c(e.result)}return N(e,t,n,o,s)},l=[],u=0;for(let[t,n]of this.attentions.entries()){l.push(...c(u,n.step));let r;for(let n of s[t]){let t=n.getCommandNodes(e);for(let e of t)l.push(r?{...e,dependsOn:[...e.dependsOn??[],r]}:e);r=t[t.length-1].id}u=n.step}return l.push(...c(u,this.steps.length)),l}};function X(e,t,r){let i=new ue,{initialize:a,reverse:s=!1,imageValidity:c,pointCount:u,hasBox:f,hasMask:p}=r,{vision:m,invalid:h}=se(i,e,t,c),g=p?void 0:d(i,e,m,a,s),_=g?.conditioned??m,{lowLogits:v,highLogits:y,selectedScore:b,objectScore:x,pointer:S,invalid:C,invalidHead:w}=oe(i,e,t,_,u,f,p),{width:T,height:E}=t,D=i.allocate(`resampled-grid-logits`,T*E,`float32`),O=y?e.imageSize:e.imageSize/4;i.kernel(`resample-grid-mask`,{source:y??v},{gridLogits:D},D.length,`
    let pixel = vec2u(index % ${T}u, index / ${T}u);
    let coordinate = resizeCoordinate(pixel, vec2u(${O}u), vec2u(${T}u, ${E}u));
    let corners = bilinearCornerIndices(coordinate, vec2u(${O}u));
    let values = vec4f(source[sourceOffset + corners.x], source[sourceOffset + corners.y],
      source[sourceOffset + corners.z], source[sourceOffset + corners.w]);
    gridLogits[gridLogitsOffset + index] = interpolateBilinear(values, fract(coordinate));
  `,{declarations:n});let k=l(i,e,m,v,y),A={lowLogits:v,gridLogits:D,pointer:S,candidate:k,vision:m,...g&&{conditioned:_}},j=Math.max(...Object.values(A).map(e=>e.length)),M=i.allocate(`invalid-frame-values`,j,`uint32`);i.kernel(M.name,A,{flags:M},j,`
    var valid = true;
    ${Object.entries(A).map(([e,t])=>`
      if (index < ${t.length}u) {
        valid = valid && finite(${e}[${e}Offset + index]);
      }`).join(`
`)}
    flags[flagsOffset + index] = select(1u, 0u, valid);
  `,{declarations:R});let N=i.reduce(`invalid-frame-numerics`,M),F=P(`output.status.complete`,1,`uint32`),I=i.invalidAttention;i.kernel(`frame-completeness`,{invalidImage:h,invalidPrompt:C,invalidHead:w,invalidOutput:N,invalidAttention:I,...g?.invalid&&{invalidMemory:g.invalid}},{complete:F},1,`
    var valid = (invalidImage[invalidImageOffset] | invalidPrompt[invalidPromptOffset] |
      invalidHead[invalidHeadOffset] | invalidOutput[invalidOutputOffset] |
      invalidAttention[invalidAttentionOffset]) == 0u;
    ${g?.invalid?`valid = valid && invalidMemory[invalidMemoryOffset] == 0u;`:``}
    complete[completeOffset] = u32(valid);
  `),o(i,e,a,s,k,S,F);let L=P(`output.lowResolutionLogits`,v.length,`float32`);i.kernel(`publish-low-resolution-mask`,{lowLogits:v,complete:F},{lowResolutionLogits:L},v.length,`
    lowResolutionLogits[lowResolutionLogitsOffset + index] =
      select(missing(), lowLogits[lowLogitsOffset + index], complete[completeOffset] != 0u);
  `,{declarations:R});let z=P(`output.iou`,1,`float32`),B=P(`output.objectScoreLogit`,1,`float32`);i.kernel(`publish-video-scores`,{selectedScore:b,objectScore:x,complete:F},{iou:z,objectScoreLogit:B},1,`
    let valid = complete[completeOffset] != 0u;
    iou[iouOffset] = select(missing(), selectedScore[selectedScoreOffset], valid);
    objectScoreLogit[objectScoreLogitOffset] = select(missing(), objectScore[objectScoreOffset], valid);
  `,{declarations:R});let V=P(`output.maskLogits`,D.length,`float32`);return i.kernel(`publish-grid-mask`,{gridLogits:D,complete:F},{maskLogits:V},V.length,`
    maskLogits[maskLogitsOffset + index] =
      select(missing(), gridLogits[gridLogitsOffset + index], complete[completeOffset] != 0u);
  `,{declarations:R}),i}var de=class{id;estimatedCommandNodeCount;device;program;bindings;constructor(n){let{id:r=e,device:i,stage:a,direction:o=`forward`,frameIndex:c,grid:l,image:d,configuration:p,weights:h,memory:v,memoryState:x,spatialContext:E,points:O,box:k,maskPrompt:A,output:j}=C(n,[`id`,`device`,`stage`,`direction`,`frameIndex`,`grid`,`image`,`configuration`,`weights`,`memory`,`memoryState`,`spatialContext`,`points`,`box`,`maskPrompt`,`output`]);this.id=r,this.device=i,S(r,a===`initialize`||a===`track`,`stage must be 'initialize' or 'track'`),f(r,o);let M=o===`reverse`;S(r,M||c===void 0,`frameIndex must be omitted for direction forward`),S(r,!!l,`grid must specify width and height`);let{width:N,height:P}=C(l,[`width`,`height`]),F=u(r,N,P),I=s(r,p);m(r,E),S(r,O!==null,`points must supply count, coordinates and labels`);let L=O!==void 0||k!==void 0||A!==void 0;S(r,a!==`track`||!L,`stage track requires points, box and maskPrompt to be omitted`),S(r,A===void 0||O===void 0&&k===void 0,`maskPrompt must be supplied without points or box`),S(r,a===`track`||L,`stage initialize requires points, box or maskPrompt`);let R=t(F,I,M);S(r,Array.isArray(d)&&d.length===3,`image must contain exactly three planar RGB bands`);let z={};M&&(z.frameIndex=Z(r,`frameIndex`,c,`uint32`,1));let B=[`red`,`green`,`blue`].map((e,t)=>{let n=d[t],i=`image[${t}]`;S(r,!!n,`${i} must be a float32 buffer band`);let{format:a,storage:o,validity:s,noDataValue:c,scale:l,offset:u}=C(n,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);return S(r,a===`float32`&&o?.kind===`buffer`,`${i} must be a float32 buffer band`),S(r,c===void 0,`${i}.noDataValue must be undefined; use a validity view`),S(r,(l===void 0||l===1)&&(u===void 0||u===0),`${i}.scale and offset must be 1 and 0; supply calibrated RGB values`),z[e]=Z(r,`${i}.storage.values`,o.values,`float32`,R.maskLogits),s!==void 0&&(z[`${e}Validity`]=Z(r,`${i}.validity`,s,`uint32`,R.maskLogits)),s!==void 0}),V=0;if(O!==void 0){let{count:e,coordinates:t,labels:n}=C(O,[`count`,`coordinates`,`labels`]);_(r,`points.count`,e,1,32),V=e,z[`points.coordinates`]=Z(r,`points.coordinates`,t,`float32`,e*2),z[`points.labels`]=Z(r,`points.labels`,n,`uint32`,e)}k!==void 0&&(z.box=Z(r,`box`,k,`float32`,4)),A!==void 0&&(z.maskPrompt=Z(r,`maskPrompt`,A,`uint32`,I.imageSize**2)),S(r,!!j,`output must supply maskLogits, lowResolutionLogits, iou, objectScoreLogit and status.complete`);let{lowResolutionLogits:H,maskLogits:U,iou:W,objectScoreLogit:G,status:ee}=C(j,[`lowResolutionLogits`,`maskLogits`,`iou`,`objectScoreLogit`,`status`]);S(r,!!ee,`output.status must supply complete`);let{complete:te}=w(r,ee,[`complete`]),K={"output.maskLogits":Z(r,`output.maskLogits`,U,`float32`,R.maskLogits),"output.lowResolutionLogits":Z(r,`output.lowResolutionLogits`,H,`float32`,R.lowResolutionLogits),"output.iou":Z(r,`output.iou`,W,`float32`,1),"output.objectScoreLogit":Z(r,`output.objectScoreLogit`,G,`float32`,1),"output.status.complete":Z(r,`output.status.complete`,te,`uint32`,1),memory:Z(r,`memory`,v,`float32`,R.memory),memoryState:Z(r,`memoryState`,x,`uint32`,R.memoryState)},q=X(I,F,{initialize:a===`initialize`,reverse:M,pointCount:V,hasBox:k!==void 0,hasMask:A!==void 0,imageValidity:B});S(r,!!h,`weights must supply the required packed storage groups`);let ne=T(h,[...q.weightGroups.keys()]);for(let[e,t]of q.weightGroups)z[t.name]=Z(r,t.name,ne[e],`float32`,t.length,!0);D(r,K,{strictAlignedBindings:!0}),b(r,K,z);let{"output.status.complete":re,...ie}=K;g(r,ie,{"output.status.complete":re}),a===`track`&&g(r,{memory:K.memory},{memoryState:K.memoryState}),this.estimatedCommandNodeCount=q.estimatedCommandNodeCount,y(r,this.estimatedCommandNodeCount),this.program=q,this.bindings={...z,...K}}getCommandNodes(e){return S(this.id,e.device===this.device,`graph.device must match the construction device`),E(e,this.id,this.bindings),j(this.id,this.device,this.program,this.bindings),this.program.lower(e,this.id,this.device,this.bindings)}};function Z(e,t,n,r,i,a=!1){return S(e,n!=null,`${t} must be a packed ${r} view with ${a?`at least `:``}${i} rows`),v(n,[r],{id:e,contributor:`GPUVideoSegmentAnything`},t),a?S(e,n.length>=i,`${t} must have at least ${i} rows`):h(e,t,n,i),S(e,(n.buffer.usage&p.STORAGE)!==0,`${t} buffer must have STORAGE usage`),n}var Q={width:32,height:32},fe={columns:Q.width,rows:Q.height},pe=[8,8],$={imageSize:32,encoderChannels:4,encoderHeads:1,encoderDepth:2,windowSize:3,windowLayers:[0],embeddingChannels:8,decoderHeads:1,decoderDepth:1,memoryChannels:4,memoryDepth:1};function me(){let e=new Float32Array(4352);e.set([1,-1],0);let t=new Float32Array(640);for(let e of[0,9,80,153])t[e]=1;t.fill(1,32,40),t.fill(1,624,632);let n=new Float32Array(2980);for(let e of[336,500,1612,1776,1940])n.fill(1,e,e+8);n[2108]=1,n.set([-1,-2,1],2285),n[2747]=3,n.fill(.001,2901,2905),n.fill(.001,2913,2917),n.fill(1,2967,2969),n.set([1,2,3,4],2971);let r=new Float32Array(162420);for(let[e,t,n]of[[16,40,4],[112,640,16],[928,9952,64],[11104,157792,256]]){for(let t of[0,1,3,4])r[e+t*n]=1;r.fill(1,t,t+n)}r[158304]=.25,r[160360]=1,r[162384]=1;let i=new Float32Array(1672);i[384]=1.5,i[392]=1,i[424]=.25,i[432]=1,i.set([1,-1],472),i.fill(1,1656,1664);let a=new Float32Array(216);a[208]=.5,a[212]=-.25;let o=new Float32Array(28);return o[0]=.75,o[4]=-.25,o[24]=-.5,{"image_encoder.trunk":e,"image_encoder.neck":t,no_mem_embed:new Float32Array(8),sam_prompt_encoder:new Float32Array(524),sam_mask_decoder:n,obj_ptr_proj:a,no_obj_ptr:Float32Array.of(-2,0,0,0,2,0,0,0),memory_encoder:r,maskmem_tpos_enc:o,memory_attention:i,mask_downsample:new Float32Array(17)}}function he(e){let t=Float32Array.from({length:Q.width*Q.height},(t,n)=>{let r=n%Q.width,i=Math.floor(n/Q.width);return .485+.229*e[Math.floor(i/16)*2+Math.floor(r/16)]}),n=t.map(e=>.456+.25*(e-.485)),r=t.map(e=>.406-.5*(e-.485)),i=new Float32Array(t.length*4);for(let e=0;e<t.length;e++)i.set([t[e]**2.2,n[e]**2.2,r[e]**2.2,1],e*4);return{red:t,green:n,blue:r,colors:i}}var ge=G({parameters:ee,rebuildOn:[`stage`],caption:`Synthetic RGB frames and illustrative weights. Place a mask, then switch to track.`,createInputs(){return{anchor:he([1.25,-.75,-.5,1]),nextFrame:he([-.8,.485,.4,.7]),prompt:[...pe]}},build(e,t,n){let{device:r,graph:a}=e,o=n.stage===0?`initialize`:`track`,s=i(Q,$),c=e.allocate(`memory`,`float32`,s.memory),l=e.allocate(`memory-state`,`uint32`,s.memoryState),u=e.allocate(`mask-prompt`,`uint32`,$.imageSize**2),d=Object.entries(me()).map(([t,n])=>e.upload(t,`float32`,n)),f=(t,n)=>[`red`,`green`,`blue`].map(r=>e.upload(`${t}-${r}`,`float32`,n[r])),p=f(`anchor`,t.anchor),m=o===`track`?f(`next`,t.nextFrame):p,h=e.allocate(`mask-logits`,`float32`,s.maskLogits),g=e.allocate(`native-logits`,`float32`,s.lowResolutionLogits),_=e.allocate(`iou`,`float32`,s.iou),v=e.allocate(`object-score`,`float32`,s.objectScoreLogit),y=e.allocate(`complete`,`uint32`,s.complete),b=(e,t,[n,i,o])=>{let s=t=>e===a?t.view:H(e,t.id,t.buffer,t.format,t.length),f=e=>({id:e.id,format:`float32`,storage:{kind:`buffer`,values:s(e)}});e.add(new de({device:r,grid:Q,configuration:$,stage:t,image:[f(n),f(i),f(o)],weights:Object.fromEntries(d.map(e=>[e.id,s(e)])),memory:s(c),memoryState:s(l),maskPrompt:t===`initialize`?s(u):void 0,output:{maskLogits:s(h),lowResolutionLogits:s(g),iou:s(_),objectScoreLogit:s(v),status:{complete:s(y)}}}))},S;if(o===`track`){let t=new x(r,{id:`video-mask-anchor`});b(t,`initialize`,p),S=e.own(t.compile())}b(a,o,m);let C=new Uint32Array(u.length);return{outputs:{maskLogits:h,colors:e.upload(`rgb`,`float32x4`,(o===`initialize`?t.anchor:t.nextFrame).colors)},update(e){let[n,i]=t.prompt;for(let t=0;t<C.length;t++)C[t]=Number(Math.hypot(t%Q.width-n,Math.floor(t/Q.width)-i)<=e.maskPrompt);if(u.write(C),S){let e=r.createCommandEncoder({id:`video-mask-anchor-commands`});try{S.encode(e,{parameters:void 0}),r.submit(e.finish())}finally{e.destroy()}}}}},interaction:{kind:`place`,hint:`move anchor mask`,rest:[(pe[0]+.5)/Q.width,(pe[1]+.5)/Q.height],resolve(e,{inputs:t,values:n,world:r}){let i=[0,0,r.width,r.height],{column:a,row:o}=U(Q.width,Q.height,i,e.x,e.y),s=a!==t.prompt[0]||o!==t.prompt[1];return t.prompt=[a,o],{rerun:s,glyphs:[{shape:`crosshair`,at:W(Q.width,Q.height,i,a,o)}],readout:`maskPrompt (${a}, ${o}), r=${n.maskPrompt} px`}}},draw:({outputs:e,values:t})=>[{layer:`image`,context:!0,colors:e.colors,...fe},{layer:`raster`,values:e.maskLogits,...fe,ramp:`sequential`,range:t.stage===0?[0,10]:[0,5],fade:!0,alpha:.85}]});export{ge as default};