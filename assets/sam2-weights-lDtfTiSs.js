import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,n as r,r as i,t as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-reduction-3lRYdrui.js";import{C as s,N as c,O as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as _,r as v}from"./wgsl-common-BKrfDSni.js";import{t as y}from"./gpu-neural-flash-attention-BQWmPz17.js";import{t as b}from"./raster-kernel-utils-DFXVd3el.js";import{r as x}from"./monocular-depth-kernels-Cm3NJTax.js";import{a as S,c as C,d as w,i as T,n as E,r as D,s as O,t as k,u as A}from"./mobile-sam-program-D76Ik7n3.js";import{c as j,o as M,s as ee}from"./u2netp-kernels-CKPzGMOC.js";import{a as N}from"./image-geometry-kernels-D4eIIcb4.js";var P=1e-5;function F(e,t,n,r,i,a,o){let{channels:s,heads:c,depth:l,feedForwardChannels:u,feedForwardLayers:d}=n,f=r.length/s,p=r,m=i,h=(t,n,r,i,a)=>{let l=n.length/s,u=r.length/s,d=a?s/2:s,f=A(e,`${t}.q_proj`,n,l,s,d),p=A(e,`${t}.k_proj`,r,u,s,d),m=A(e,`${t}.v_proj`,i,u,s,d);o?.(t,f,p);let h=S(e,t,f,p,m,l,u,d,c);return A(e,`${t}.out_proj`,h,l,d,s)},g=(t,n,r)=>C(e,t,n,s,P,r);for(let n=0;n<l;n++){let i=`${t}.layers.${n}`,o=n===0?p:e.add(`${i}-self-position`,p,r);p=g(`${i}.norm1`,h(`${i}.self_attn`,o,o,p,!1),n===0?void 0:p);let c=a(`${i}-image-position`,m),l=e.add(`${i}-query-position`,p,r);p=g(`${i}.norm2`,h(`${i}.cross_attn_token_to_image`,l,c,m,!0),p);let _=A(e,`${i}.${d[0]}`,p,f,s,u,`relu`),v=A(e,`${i}.${d[1]}`,_,f,u,s);p=g(`${i}.norm3`,v,p);let y=e.add(`${i}-updated-query-position`,p,r);m=g(`${i}.norm4`,h(`${i}.cross_attn_image_to_token`,c,y,p,!0),m)}let _=e.add(`${t}-final-query-position`,p,r),v=a(`${t}-final-image-position`,m);return p=g(`${t}.norm_final_attn`,h(`${t}.final_attn_token_to_image`,_,v,m,!0),p),{queries:p,keys:m}}function I(e,t,n,r,i,a){let o=e.allocate(`${t}-token`,i,`float32`);e.kernel(o.name,{queries:n},{source:o},i,`
    source[sourceOffset + index] = queries[queriesOffset + ${r*i}u + index];
  `);let s=A(e,`${t}.layers.0`,o,1,i,i,`relu`),c=A(e,`${t}.layers.1`,s,1,i,i,`relu`);return A(e,`${t}.layers.2`,c,1,i,a)}var L=64,R=7;function z(e,t,n,r,i,a=1,o=0){let s=Math.floor((n.side+2*o-i)/a)+1,c=i**2,l=n.channels*c,u=n.data;if(i!==1){let r=e.allocate(`${t}-patches`,s**2*l,`float32`);e.kernel(r.name,{source:n.data},{patches:r},r.length,`
      let pixel = index / ${l}u;
      let tap = index % ${c}u;
      let channel = index / ${c}u % ${n.channels}u;
      let column = i32(pixel % ${s}u * ${a}u + tap % ${i}u) - ${o};
      let row = i32(pixel / ${s}u * ${a}u + tap / ${i}u) - ${o};
      var value = 0.0;
      if (column >= 0 && row >= 0 && column < ${n.side} && row < ${n.side}) {
        let sourcePixel = u32(row) * ${n.side}u + u32(column);
        value = source[sourceOffset + sourcePixel * ${n.channels}u + channel];
      }
      patches[patchesOffset + index] = value;
    `),u=r}return e.weight(`${t}.weight`,[r,n.channels,i,i],`transpose`),{side:s,channels:r,data:A(e,t,u,s**2,l,r)}}function B(e,t,n){e.kernel(t,{},{destination:n},n.length,`
    destination[destinationOffset + index] = gelu(destination[destinationOffset + index]);
  `,{declarations:x})}function V(e,t,n,r){let i=e.allocate(`${t}-flags`,Math.ceil(n.length/L),`uint32`);return e.kernel(i.name,{source:n},{flags:i},i.length,`
    let start = index * ${L}u;
    let count = min(${L}u, ${n.length}u - start);
    var invalidWord = false;
    for (var offset = 0u; offset < count; offset++) {
      let value = source[sourceOffset + start + offset];
      if (!finite(value) ${r===void 0?``:`|| abs(value) > ${r.toExponential()}`}) {
        invalidWord = true;
        break;
      }
    }
    flags[flagsOffset + index] = u32(invalidWord);
  `,{declarations:b}),e.reduce(`${t}-invalid`,i)}function H(e){return[...e.weightGroups].map(([t,n])=>({value:V(e,`validate-weights-${t}`,n),expected:0}))}function U(e,t,n){let r=(n,r)=>{let i=e.allocate(`${t}${r}`,1,`uint32`),a=Object.fromEntries(n.map(({value:e},t)=>[`check${t}`,e])),o=n.map(({expected:e},t)=>`check${t}[check${t}Offset] == ${e}u`);return e.kernel(i.name,a,{destination:i},1,`
      destination[destinationOffset] = u32(${o.join(` && `)});
    `),i},i=n;for(let e=0;i.length>R;e++){let t=[];for(let n=0;n<i.length;n+=R){let a=i.slice(n,n+R);t.push({value:r(a,`-${e}-${n}`),expected:1})}i=t}return r(i,``)}function W(e,t){let n=D(`output.status.complete`,1,`uint32`);e.kernel(`publish-complete`,{complete:t},{destination:n},1,`
    destination[destinationOffset] = complete[completeOffset];
  `)}function G(e,t,n,r){let i=D(t,n.length,`float32`);e.kernel(`publish-${n.name}`,{source:n,complete:r},{destination:i},n.length,`
    destination[destinationOffset + index] =
      select(missing(), source[sourceOffset + index], complete[completeOffset] == 1u);
  `,{declarations:b})}var K=`image-segment-anything-2`,q=4096,te=0xde0b6b3a7640000,J={imageSize:1024,firstChannels:96,firstHeads:1,stageDepths:[1,2,7,2],windowSizes:[8,4,14,7],globalBlocks:[5,7,9],positionSide:7,channels:256,decoderHeads:8,decoderDepth:2,maskInputChannels:16};function Y(e,t){let n=t?.width,r=t?.height;return u(e,`grid.width`,n,1,q),u(e,`grid.height`,r,1,q),{width:n,height:r}}function X(e){let t=e.imageSize/16;return{embedding:t**2*e.channels,highResolutionFeatures:[(4*t)**2*(e.channels/8),(2*t)**2*(e.channels/4)]}}function Z({width:e,height:t},n,r){let i=n?3:1;return{...X(r),lowResolutionLogits:i*(r.imageSize/4)**2,maskLogits:i*e*t,iou:i,objectScoreLogit:1}}function ne(e,t=!0){return Z(Y(K,e),t,J)}var re=16,ie=16384,ae=96,oe=3,se=7,ce=256,le=class extends k{deferred=new Map;attentionCompletes=[];append(e){let t=this.steps.length,n=this.deferred.get(t)??[];n.push(e),this.deferred.set(t,n)}attention(e,t,n,r,i,a){let o=this.allocate(e,n.length,`float32`),s=Math.min(t.queryCount,a?.queryChunkRows??t.queryCount),c=Math.ceil(t.queryCount/s),l=this.allocate(`${e}-complete`,c,`uint32`);if(this.append({kind:`attention`,name:e,...t,query:n,key:r,values:i,result:o,complete:l,queryChunkRows:s,mask:a?.mask}),c===1)this.attentionCompletes.push(l);else{let t=this.allocate(`${e}-invalid-chunks`,c,`uint32`);this.kernel(t.name,{complete:l},{invalid:t},c,`
        invalid[invalidOffset + index] = u32(complete[completeOffset + index] != 1u);
      `);let n=this.reduce(`${e}-any-invalid-chunks`,t),r=this.allocate(`${e}-all-complete`,1,`uint32`);this.kernel(r.name,{anyInvalid:n},{certificate:r},1,`
        certificate[certificateOffset] = u32(anyInvalid[anyInvalidOffset] == 0u);
      `),this.attentionCompletes.push(r)}return o}sum(e,t){let n=this.allocate(e,1,`uint32`);return this.append({kind:`sum`,name:e,source:t,result:n}),n}get estimatedCommandNodeCount(){let e=super.estimatedCommandNodeCount;for(let t of this.deferred.values())for(let n of t)e+=n.kind===`sum`?4:Math.ceil(n.queryCount/n.queryChunkRows)*(3+Math.ceil(Math.log2(n.keyCount)));return e}};function ue(e,n,r,i){f(e,r.estimatedCommandNodeCount),T(e,n,r,i);for(let i of r.deferred.values())for(let r of i){if(r.kind!==`attention`)continue;let{name:i,windowCount:a,headCount:o,queryCount:c,keyCount:u,headWidth:d,queryChunkRows:f}=r,p=d>ae;(p||f<c||r.mask)&&t(e,a===1&&o===1,`${i} video attention must have one window and one head`),l(e,`${i} head width`,d,ce),l(e,`${i} workgroup storage bytes`,ie,n.limits.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`);let m=Math.ceil(u/(p?se:re));if(m<=1)continue;let h=a*o*f*m*(d+oe)*Float32Array.BYTES_PER_ELEMENT;l(e,`${i} summary byteLength`,h,n.limits.maxBufferSize),s(n,e,`${i} summary`,h,`use a device with a larger storage binding`)}}function de(e,r,i,a,s){t(r,e.device===i,`graph.device must match the construction device`),h(e,r,s);let c={...s};for(let t of a.scratch)c[t.name]=n(e,`${r}-${t.name}`,t.format,t.length);let l=e=>c[e.name],u=[],d=0,f=t=>{if(t===d)return;let n=new k;n.steps.push(...a.steps.slice(d,t));for(let[e,t]of a.weightGroups)n.weightGroups.set(e,t);u.push(...E(e,r,i,n,c)),d=t};for(let[t,n]of a.deferred){f(t);for(let t of n)if(t.kind===`sum`)u.push(...new o({id:`${r}-${t.name}`,operation:`sum`,input:l(t.source),output:l(t.result)}).getCommandNodes(e));else{let n=(t,n,r)=>{let i=l(t);return n===0&&r===i.length?i:e.createDataView(i.buffer,{format:t.format,byteOffset:i.byteOffset+n*Float32Array.BYTES_PER_ELEMENT,length:r})},a;for(let o=0;o<t.queryCount;o+=t.queryChunkRows){let s=Math.min(t.queryChunkRows,t.queryCount-o),c=o*t.headWidth,d=s*t.headWidth*t.headCount*t.windowCount,f=o/t.queryChunkRows,p=new y({id:`${r}-${t.name}${t.complete.length>1?`-chunk-${f}`:``}`,device:i,batchSize:t.windowCount,headCount:t.headCount,queryCount:s,keyCount:t.keyCount,queryWidth:t.headWidth,valueWidth:t.headWidth,query:n(t.query,c,d),key:l(t.key),inputValues:l(t.values),...t.mask&&{mask:{values:l(t.mask),shape:[1,1,1,t.keyCount]}},output:{values:n(t.result,c,d),status:{complete:n(t.complete,f,1)}}}).getCommandNodes(e);for(let e of p)u.push(a?{...e,dependsOn:[...e.dependsOn??[],a]}:e);a=p[p.length-1].id}}}return f(a.steps.length),u}var fe=6;function pe(e,t,n){let r=`sam_prompt_encoder.mask_downscaling`;return e.weight(`${r}.0.weight`,[n/4,1,2,2],`transpose`),e.weight(`${r}.0.bias`,[n/4]),e.weight(`${r}.1.weight`,[n/4]),e.weight(`${r}.1.bias`,[n/4]),e.weight(`${r}.3.weight`,[n,n/4,2,2],`transpose`),e.weight(`${r}.3.bias`,[n]),e.weight(`${r}.4.weight`,[n]),e.weight(`${r}.4.bias`,[n]),e.weight(`${r}.6.weight`,[t,n,1,1],`transpose`),e.weight(`${r}.6.bias`,[t]),r}function me(e,t,n,r,i){let a=n*4,o=i??D(`maskPrompt`,a**2,`float32`),s=V(e,`mask-prompt`,o),c=z(e,`${r}.0`,{data:o,side:a,channels:1},t.maskInputChannels/4,2,2),l=C(e,`${r}.1`,c.data,c.channels,1e-6);B(e,`${r}.2`,l);let u=z(e,`${r}.3`,{...c,data:l},t.maskInputChannels,2,2),d=C(e,`${r}.4`,u.data,u.channels,1e-6);return B(e,`${r}.5`,d),{dense:z(e,`${r}.6`,{...u,data:d},t.channels,1).data,invalid:s}}function he(e,t,n,r,i,a){let{pointCount:o,hasBox:s,hasMask:c}=r,{channels:l,imageSize:u}=t,d=u/16,f=i??D(`features.embedding`,d**2*l,`float32`),p=o+(s?2:0),m=fe+(p?p+1:i?2:0),h=`sam_prompt_encoder`,g=e.weight(`${h}.pe_layer.positional_encoding_gaussian_matrix`,[2,l/2]),_=Array.from({length:4},(t,n)=>e.weight(`${h}.point_embeddings.${n}.weight`,[1,l])),v=e.weight(`${h}.not_a_point_embed.weight`,[1,l]),y=e.weight(`${h}.no_mask_embed.weight`,[1,l]),x=pe(e,l,t.maskInputChannels),S=e.weightTensor(g),C=c||a?me(e,t,d,x,a):void 0,w=e.weight(`mask_decoder.obj_score_token.weight`,[1,l]),T=e.weight(`mask_decoder.iou_token.weight`,[1,l]),E=e.weight(`mask_decoder.mask_tokens.weight`,[4,l]),O=e.weightTensor(E),k=D(`points.coordinates`,2*o,`float32`),A=D(`points.labels`,o,`uint32`),j=D(`box`,4,`float32`),M=D(`features.status.complete`,1,`uint32`),ee={...o>0&&{points:k,labels:A},...s&&{box:j}},N=e.allocate(`invalid-sparse-prompt-rows`,Math.max(1,o),`uint32`);e.kernel(N.name,{...ee,inputComplete:M},{invalidRows:N},N.length,`
      var valid = true;
      ${o?`
        let point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
        valid = finite(point.x) && finite(point.y) && all(point >= vec2f(0.0)) &&
          all(point < vec2f(${n.width}.0, ${n.height}.0)) && labels[labelsOffset + index] <= 1u;
      `:``}
      if (index == 0u) {
        valid = valid && inputComplete[inputCompleteOffset] == 1u;
        ${s?`
          let left = box[boxOffset];
          let top = box[boxOffset + 1u];
          let right = box[boxOffset + 2u];
          let bottom = box[boxOffset + 3u];
          valid = valid && finite(left) && finite(top) && finite(right) && finite(bottom) &&
            left >= 0.0 && top >= 0.0 && right > left && bottom > top &&
            right <= ${n.width}.0 && bottom <= ${n.height}.0;
        `:``}
      }
      invalidRows[invalidRowsOffset + index] = u32(!valid);
    `,{declarations:b});let P=e.reduce(`invalid-sparse-prompts-or-features-status`,N),F=`
    fn fourierPosition(position: vec2f, channel: u32) -> f32 {
      let frequency = positionalOffset + ${g.offset}u + channel % ${l/2}u;
      let phase = 6.283185307179586 * dot(2.0 * position - vec2f(1.0),
        vec2f(positional[frequency], positional[frequency + ${l/2}u]));
      return select(sin(phase), cos(phase), channel >= ${l/2}u);
    }
  `,I=e.allocate(`decoder-tokens`,m*l,`float32`);e.kernel(I.name,{positional:S,outputTokens:O,invalid:P,...ee},{tokens:I},I.length,`
    let channel = index % ${l}u;
    let row = index / ${l}u;
    var value = positional[positionalOffset + ${v.offset}u + channel];
    if (row == 0u) {
      value = outputTokens[outputTokensOffset + ${w.offset}u + channel];
    } else if (row == 1u) {
      value = outputTokens[outputTokensOffset + ${T.offset}u + channel];
    } else if (row < ${fe}u) {
      value = outputTokens[outputTokensOffset + ${E.offset}u + (row - 2u) * ${l}u + channel];
    } else if (invalid[invalidOffset] == 0u) {
      let prompt = row - ${fe}u;
      var coordinate = vec2f(0.0);
      var weight = ${v.offset}u;
      ${s?`
        if (prompt < 2u) {
          let corner = boxOffset + prompt * 2u;
          coordinate = vec2f(box[corner], box[corner + 1u]);
          weight = select(${_[2].offset}u, ${_[3].offset}u, prompt == 1u);
        }
      `:``}
      ${o?`
        if (${s?`prompt >= 2u && `:``}prompt < ${p}u) {
          let pointIndex = prompt - ${s?2:0}u;
          let first = pointsOffset + pointIndex * 2u;
          coordinate = vec2f(points[first], points[first + 1u]);
          weight = select(${_[0].offset}u, ${_[1].offset}u, labels[labelsOffset + pointIndex] == 1u);
        }
      `:``}
      if (prompt < ${p}u) {
        let normalized = coordinate / vec2f(${n.width}.0, ${n.height}.0) + vec2f(0.5 / ${u}.0);
        value = positional[positionalOffset + weight + channel] + fourierPosition(normalized, channel);
      }
    }
    tokens[tokensOffset + index] = value;
  `,{declarations:F});let L=(t,n)=>{let r=e.allocate(t,n.length,`float32`);return e.kernel(t,{source:n,positional:S},{destination:r},r.length,`
      let pixel = index / ${l}u;
      let center = vec2f(f32(pixel % ${d}u), f32(pixel / ${d}u)) + vec2f(0.5);
      destination[destinationOffset + index] = source[sourceOffset + index] +
        fourierPosition(center / ${d}.0, index % ${l}u);
    `,{declarations:F}),r},R=e.allocate(`decoder-initial-image`,f.length,`float32`);return e.kernel(R.name,{image:f,...C?{dense:C.dense}:{positional:S}},{keys:R},R.length,`
    keys[keysOffset + index] = image[imageOffset + index] +
      ${C?`dense[denseOffset + index]`:`positional[positionalOffset + ${y.offset}u + index % ${l}u]`};
  `),{tokens:I,keys:R,addPosition:L,invalid:P,invalidMask:C?.invalid}}var Q=`mask_decoder`,ge=.05;function _e(e,t,n,r){let{side:i,channels:a,data:o}=n,s=e.allocate(t,i**2*a,`float32`);return e.kernel(t,{features:o,weights:e.weightTensor(n.bias),skip:r},{destination:s},s.length,`
    destination[destinationOffset + index] = readUpscaled(index / ${a}u, index % ${a}u) +
      skip[skipOffset + index];
  `,{declarations:O(n,`linear`)}),{side:i,channels:a,data:s}}function ve(e,t,n){let r=new le,{logits:i,scores:a,objectScore:o,lowSide:s,checks:c}=ye(r,e,t,n),l=U(r,`decode-complete`,[...c,...H(r)]);return xe(r,t,s,n.multimask,n.dynamicMultimask,i,a,l),G(r,`output.objectScoreLogit`,o,l),W(r,l),r}function ye(e,t,n,r,i,a){let{channels:o,decoderHeads:s,decoderDepth:c}=t,l=t.imageSize/16,u=X(t),d=i??D(`features.embedding`,u.embedding,`float32`),f=D(`features.highResolutionFeatures[0]`,u.highResolutionFeatures[0],`float32`),p=D(`features.highResolutionFeatures[1]`,u.highResolutionFeatures[1],`float32`),m=V(e,`embedding`,d),h=V(e,`fine-features`,f),g=V(e,`middle-features`,p),{tokens:y,addPosition:b,invalid:x,invalidMask:S,keys:T}=he(e,t,n,r,i,a),E=[],{queries:O,keys:k}=F(e,`${Q}.transformer`,{channels:o,heads:s,depth:c,feedForwardChannels:o*8,feedForwardLayers:[`mlp.layers.0`,`mlp.layers.1`]},y,T,b,(t,n,r)=>{for(let[i,a]of[[`query`,n],[`key`,r]]){let n=V(e,`${t}-${i}-range`,a,te);E.push({value:n,expected:0})}}),A=_e(e,`decoder-add-middle-skip`,w(e,`${Q}.output_upscaling.0`,{data:k,side:l,channels:o},o/4),p),j=C(e,`${Q}.output_upscaling.1`,A.data,A.channels,1e-6);B(e,`decoder-first-upscaling-gelu`,j);let M=_e(e,`decoder-add-fine-skip`,w(e,`${Q}.output_upscaling.3`,{...A,data:j},o/8),f);B(e,`decoder-second-upscaling-gelu`,M.data);let N=(t,n,r)=>I(e,t,O,n,o,r),P=N(`${Q}.pred_obj_score_head`,0,1),L=N(`${Q}.iou_prediction_head`,1,4),R=e.allocate(`iou-scores`,4,`float32`);e.kernel(R.name,{source:L},{result:R},R.length,ee,{declarations:v+_});let z=Array.from({length:4},(e,t)=>N(`${Q}.output_hypernetworks_mlps.${t}`,2+t,M.channels)),H=M.side,U=H**2,W=e.allocate(`unselected-mask-logits`,4*U,`float32`);e.kernel(W.name,{features:M.data,networkZero:z[0],networkOne:z[1],networkTwo:z[2],networkThree:z[3]},{logits:W},W.length,`
    let maskIndex = index / ${U}u;
    let base = featuresOffset + index % ${U}u * ${M.channels}u;
    var logit = 0.0;
    for (var channel = 0u; channel < ${M.channels}u; channel++) {
      var coefficient = networkZero[networkZeroOffset + channel];
      if (maskIndex == 1u) { coefficient = networkOne[networkOneOffset + channel]; }
      if (maskIndex == 2u) { coefficient = networkTwo[networkTwoOffset + channel]; }
      if (maskIndex == 3u) { coefficient = networkThree[networkThreeOffset + channel]; }
      logit += features[base + channel] * coefficient;
    }
    logits[logitsOffset + index] = logit;
  `);let G=V(e,`all-mask-logits`,W),K=V(e,`all-mask-scores`,R),q=V(e,`object-score`,P),J=[x,m,h,g,G,K,q];S&&J.push(S);let Y=[...J.map(e=>({value:e,expected:0})),...E],Z=[{value:x,expected:0},{value:m,expected:0},{value:q,expected:0},...E];return S&&Z.push({value:S,expected:0}),{logits:W,scores:R,objectScore:P,queries:O,lowSide:H,checks:Y,pointerChecks:Z}}function be(e,t,n,r){let i=e.allocate(`single-mask-intersection-rows`,r,`uint32`),a=e.allocate(`single-mask-union-rows`,r,`uint32`);e.kernel(`classify-single-mask-stability`,{logits:t},{intersection:i,unionRows:a},r,`
    let value = logits[logitsOffset + index];
    intersection[intersectionOffset + index] = u32(value > ${ge});
    unionRows[unionRowsOffset + index] = u32(value > -${ge});
  `);let o=e.sum(`single-mask-intersection-count`,i),s=e.sum(`single-mask-union-count`,a),c=e.allocate(`stable-mask-token`,1,`uint32`);return e.kernel(`select-stable-single-mask`,{scores:n,intersectionCount:o,unionCount:s},{selected:c},1,`
    let denominator = unionCount[unionCountOffset];
    let numerator = intersectionCount[intersectionCountOffset];
    var best = 0u;
    // Native Tiny's low-resolution area is 65536, so both integer products are exact.
    if (100u * numerator < 98u * denominator) {
      best = 1u;
      var bestScore = scores[scoresOffset + best];
      for (var candidate = 2u; candidate < 4u; candidate++) {
        let confidence = scores[scoresOffset + candidate];
        if (confidence > bestScore) {
          best = candidate;
          bestScore = confidence;
        }
      }
    }
    selected[selectedOffset] = best;
  `),c}function xe(e,t,n,r,i,a,o,s){let c=r?3:1,l=n**2,u=t.width*t.height,d=!r&&i?be(e,a,o,l):void 0,f=e=>d?`selected[selectedOffset]`:r?`(${e}) + 1u`:`0u`,p=d?{selected:d}:{},m=D(`output.lowResolutionLogits`,c*l,`float32`),h=e.allocate(`selected-native-logits`,m.length,`float32`);e.kernel(h.name,{logits:a,...p},{destination:h},h.length,`
    let maskIndex = ${f(`index / ${l}u`)};
    destination[destinationOffset + index] = logits[logitsOffset + maskIndex * ${l}u + index % ${l}u];
  `),e.kernel(`publish-native-logits`,{nativeLogits:h,complete:s},{destination:m},m.length,`
    let value = nativeLogits[nativeLogitsOffset + index];
    destination[destinationOffset + index] = select(missing(), clamp(value, -32.0, 32.0), complete[completeOffset] == 1u);
  `,{declarations:b});let g=D(`output.iou`,c,`float32`);e.kernel(`publish-mask-scores`,{scores:o,complete:s,...p},{iou:g},c,`
    let maskIndex = ${f(`index`)};
    let value = scores[scoresOffset + maskIndex];
    iou[iouOffset + index] = select(missing(), value, complete[completeOffset] == 1u);
  `,{declarations:b});let _=D(`output.maskLogits`,c*u,`float32`);e.kernel(`publish-original-grid-logits`,{source:h,complete:s},{result:_},_.length,`
      if (complete[completeOffset] != 1u) {
        result[resultOffset + index] = missing();
        return;
      }
      ${M}
    `,{declarations:b+j,constants:{INPUT_WIDTH:n,INPUT_HEIGHT:n,OUTPUT_WIDTH:t.width,OUTPUT_HEIGHT:t.height}})}var Se=256,Ce=128;function we(e,t,n,r,i,a){let{side:o,channels:s,data:c}=n,l=Math.ceil(o/r),u=r**2,d=e.allocate(t,a*u*s,`float32`);return e.kernel(t,{source:c},{destination:d},d.length,`
    let pixel = index / ${s}u;
    let windowIndex = pixel / ${u}u + ${i}u;
    let cell = pixel % ${u}u;
    let column = windowIndex % ${l}u * ${r}u + cell % ${r}u;
    let row = windowIndex / ${l}u * ${r}u + cell / ${r}u;
    var value = 0.0;
    if (column < ${o}u && row < ${o}u) {
      value = source[sourceOffset + (row * ${o}u + column) * ${s}u + index % ${s}u];
    }
    destination[destinationOffset + index] = value;
  `),d}function Te(e,t,n,r,i,a,o,s){let c=a/o,l=r/s,u=l**2,d=r**2,f=i*a,p=e.allocate(`${t}-queries`,f*u,`float32`),m=e.allocate(`${t}-keys`,f*d,`float32`),h=e.allocate(`${t}-values`,m.length,`float32`);return e.kernel(`${t}-split-qkv`,{projected:n},{query:p,key:m,values:h},m.length,`
    let channel = index % ${c}u;
    let keyCell = index / ${c}u % ${d}u;
    let keyWindowHead = index / ${c*d}u;
    let keyRow = keyWindowHead / ${o}u * ${d}u + keyCell;
    let keyChannel = keyWindowHead % ${o}u * ${c}u + channel;
    let keyBase = projectedOffset + keyRow * ${3*a}u + keyChannel;
    key[keyOffset + index] = projected[keyBase + ${a}u];
    values[valuesOffset + index] = projected[keyBase + ${2*a}u];
    if (index < ${p.length}u) {
      let queryCell = index / ${c}u % ${u}u;
      let queryWindowHead = index / ${c*u}u;
      let queryWindow = queryWindowHead / ${o}u;
      let queryChannel = queryWindowHead % ${o}u * ${c}u + channel;
      let sourceCell = queryCell / ${l}u * ${s*r}u +
        queryCell % ${l}u * ${s}u;
      let queryBase = projectedOffset + (queryWindow * ${d}u + sourceCell) * ${3*a}u + queryChannel;
      var maximum = projected[queryBase];
      ${s===2?`
        maximum = max(maximum, projected[queryBase + ${3*a}u]);
        maximum = max(maximum, projected[queryBase + ${r*3*a}u]);
        maximum = max(maximum, projected[queryBase + ${(r+1)*3*a}u]);
      `:``}
      query[queryOffset + index] = maximum;
    }
  `),e.attention(`${t}-window-attention`,{windowCount:i,headCount:o,queryCount:u,keyCount:d,headWidth:c},p,m,h)}function Ee(e,t,n,r,i,a,o){let{side:s,channels:c}=n,l=Math.ceil(s/a),u=l**2,d=a/o,f=d**2,p=r/i,m=s/o,h=e.allocate(`${t}-unpartitioned`,m**2*r,`float32`),g=e.weight(`${t}.attn.qkv.weight`,[3*r,c],`transpose`),_=e.weight(`${t}.attn.qkv.bias`,[3*r]);for(let s=0;s<u;s+=Se){let v=Math.min(Se,u-s),y=`${t}-windows-${s}`,b=we(e,y,n,a,s,v),x=v*a**2,S=e.allocate(`${y}-projected`,x*3*r,`float32`);e.multiply(b,g,x,c,3*r,S),e.kernel(`${y}-qkv-bias`,{weights:e.weightTensor(_)},{projected:S},S.length,`
      projected[projectedOffset + index] += weights[weightsOffset + ${_.offset}u + index % ${3*r}u];
    `);let C=Te(e,y,S,a,v,r,i,o);e.kernel(`${y}-scatter`,{attended:C},{destination:h},C.length,`
      let channel = index % ${p}u + index / ${p*f}u % ${i}u * ${p}u;
      let cell = index / ${p}u % ${f}u;
      let windowIndex = index / ${f*r}u + ${s}u;
      let column = windowIndex % ${l}u * ${d}u + cell % ${d}u;
      let row = windowIndex / ${l}u * ${d}u + cell / ${d}u;
      if (column < ${m}u && row < ${m}u) {
        destination[destinationOffset + (row * ${m}u + column) * ${r}u + channel] =
          attended[attendedOffset + index];
      }
    `)}return h}function De(e,t,n,r,i,a){let o=i/a,s=e.allocate(`${t}-global-keys`,r*i,`float32`),c=e.allocate(`${t}-global-values`,s.length,`float32`);e.kernel(`${t}-split-global-keys-and-values`,{projected:n},{key:s,values:c},s.length,`
    let row = index / ${o}u % ${r}u;
    let channel = index / ${o*r}u * ${o}u + index % ${o}u;
    let base = projectedOffset + row * ${3*i}u + channel;
    key[keyOffset + index] = projected[base + ${i}u];
    values[valuesOffset + index] = projected[base + ${2*i}u];
  `);let l=e.allocate(`${t}-global-response`,s.length,`float32`);for(let u=0;u<r;u+=Ce){let d=Math.min(Ce,r-u),f=`${t}-rows-${u}`,p=e.allocate(`${f}-query`,d*i,`float32`);e.kernel(p.name,{projected:n},{query:p},p.length,`
      let row = index / ${o}u % ${d}u + ${u}u;
      let channel = index / ${o*d}u * ${o}u + index % ${o}u;
      query[queryOffset + index] = projected[projectedOffset + row * ${3*i}u + channel];
    `);let m=e.attention(`${f}-attention`,{windowCount:1,headCount:a,queryCount:d,keyCount:r,headWidth:o},p,s,c);e.kernel(`${f}-publish`,{response:m},{destination:l},m.length,`
      let row = index / ${o}u % ${d}u + ${u}u;
      let channel = index / ${o*d}u * ${o}u + index % ${o}u;
      destination[destinationOffset + row * ${i}u + channel] = response[responseOffset + index];
    `)}return l}function Oe(e,t,n,r,i){let a=r/2,o=e.allocate(t,a**2*i,`float32`);return e.kernel(t,{source:n},{destination:o},o.length,`
    let pixel = index / ${i}u;
    let column = pixel % ${a}u * 2u;
    let row = pixel / ${a}u * 2u;
    let base = sourceOffset + (row * ${r}u + column) * ${i}u + index % ${i}u;
    destination[destinationOffset + index] = max(
      max(source[base], source[base + ${i}u]),
      max(source[base + ${r*i}u], source[base + ${(r+1)*i}u])
    );
  `),o}function ke(e,t,n,r){let{width:i,height:a}=t,o=i*a,s=[`red`,`green`,`blue`],c=Object.fromEntries(s.map(e=>[e,D(e,o,`float32`)])),l={};for(let[e,t]of s.entries())if(r[e]){let e=`${t}Mask`;l[e]=D(e,o,`uint32`)}let u=e.allocate(`invalid-rgb-pixels`,o,`uint32`);e.kernel(u.name,{...c,...l},{invalidPixels:u},o,`
      let valid = ${s.map(e=>`validRgb(${e}[${e}Offset + index])`).join(` && `)}
        ${s.map((e,t)=>r[t]?`&& ${e}Mask[${e}MaskOffset + index] != 0u`:``).join(` `)};
      invalidPixels[invalidPixelsOffset + index] = u32(!valid);
    `,{declarations:`
      ${b}
      fn validRgb(value: f32) -> bool { return finite(value) && value >= 0.0 && value <= 255.0; }
    `});let d=e.reduce(`invalid-rgb`,u),f=e.allocate(`horizontal-rgb-resize`,a*n*3,`float32`);e.kernel(f.name,c,{horizontal:f},f.length,`
    let channel = index % 3u;
    let column = index / 3u % ${n}u;
    let row = index / ${n*3}u;
    let center = sourceCenter(column, ${i}u, ${n}u);
    let radius = triangleRadius(${i}u, ${n}u);
    let taps = triangleRange(center, radius, ${i}u);
    var total = 0.0;
    var weightSum = 0.0;
    for (var tap = taps.x; tap <= taps.y; tap++) {
      let weight = triangleWeight(tap, center, radius);
      let pixel = row * ${i}u + u32(tap);
      var rgb = red[redOffset + pixel];
      if (channel == 1u) { rgb = green[greenOffset + pixel]; }
      if (channel == 2u) { rgb = blue[blueOffset + pixel]; }
      total += weight * (rgb / 255.0);
      weightSum += weight;
    }
    horizontal[horizontalOffset + index] = total / weightSum;
  `,{declarations:N});let p=e.allocate(`square-normalized-rgb`,n**2*3,`float32`);return e.kernel(p.name,{horizontal:f},{destination:p},p.length,`
    let channel = index % 3u;
    let row = index / ${n*3}u;
    let horizontalIndex = index % ${n*3}u;
    let center = sourceCenter(row, ${a}u, ${n}u);
    let radius = triangleRadius(${a}u, ${n}u);
    let taps = triangleRange(center, radius, ${a}u);
    var total = 0.0;
    var weightSum = 0.0;
    for (var tap = taps.x; tap <= taps.y; tap++) {
      let weight = triangleWeight(tap, center, radius);
      total += weight * horizontal[horizontalOffset + u32(tap) * ${n*3}u + horizontalIndex];
      weightSum += weight;
    }
    let mean = vec3f(0.485, 0.456, 0.406);
    let deviation = vec3f(0.229, 0.224, 0.225);
    destination[destinationOffset + index] = (total / weightSum - mean[channel]) / deviation[channel];
  `,{declarations:N}),{image:{data:p,side:n,channels:3},invalid:d}}function Ae(e,t,n){let{channels:r,side:i,data:a}=t,o=n.positionSide,s=n.windowSizes[0],c=e.weight(`image_encoder.trunk.pos_embed`,[1,r,o,o]),l=e.weight(`image_encoder.trunk.pos_embed_window`,[1,r,s,s]);e.kernel(`add-hiera-patch-position`,{weights:e.weightTensor(c)},{destination:a},a.length,`
    let channel = index % ${r}u;
    let pixel = index / ${r}u;
    let column = pixel % ${i}u;
    let row = pixel / ${i}u;
    let position = (vec2f(f32(column), f32(row)) + vec2f(0.5)) * ${o}.0 / ${i}.0 - vec2f(0.5);
    let anchor = vec2i(floor(position));
    let base = weightsOffset + ${c.offset}u + channel * ${o**2}u;
    var backgroundValue = 0.0;
    for (var vertical = -1; vertical <= 2; vertical++) {
      let sourceRow = anchor.y + vertical;
      let rowWeight = cubic(position.y - f32(sourceRow));
      for (var horizontal = -1; horizontal <= 2; horizontal++) {
        let sourceColumn = anchor.x + horizontal;
        let cell = u32(clamp(sourceRow, 0, ${o-1})) * ${o}u +
          u32(clamp(sourceColumn, 0, ${o-1}));
        backgroundValue += rowWeight * cubic(position.x - f32(sourceColumn)) * weights[base + cell];
      }
    }
    let tileIndex = channel * ${s**2}u + row % ${s}u * ${s}u + column % ${s}u;
    destination[destinationOffset + index] += backgroundValue + weights[weightsOffset + ${l.offset}u + tileIndex];
  `,{declarations:`
    fn cubic(distance: f32) -> f32 {
      let magnitude = abs(distance);
      if (magnitude <= 1.0) {
        return ((1.25 * magnitude - 2.25) * magnitude) * magnitude + 1.0;
      }
      if (magnitude < 2.0) {
        return ((-0.75 * magnitude + 3.75) * magnitude - 6.0) * magnitude + 3.0;
      }
      return 0.0;
    }
  `})}function je(e,t,n,r,i,a,o){let s=`image_encoder.layers.${n}`,{side:c,channels:l,data:u}=t,d=C(e,`${s}.norm1`,u,l,1e-6),f=o===2?Oe(e,`${s}-shortcut`,A(e,`${s}.proj`,d,c**2,l,r),c,r):u,p=a?Ee(e,s,{...t,data:d},r,i,a,o):De(e,s,A(e,`${s}.attn.qkv`,d,c**2,l,3*r),c**2,r,i),m=c/o,h=m**2,g=A(e,`${s}.attn.proj`,p,h,r,r),_=e.add(`${s}-attention-residual`,f,g),v=C(e,`${s}.norm2`,_,r,1e-6),y=A(e,`${s}.mlp.layers.0`,v,h,r,4*r,`gelu`),b=A(e,`${s}.mlp.layers.1`,y,h,4*r,r);return{data:e.add(`${s}-mlp-residual`,_,b),side:m,channels:r}}function Me(e,t,n,r=`image`){let i=new le,{image:a,invalid:o}=ke(i,t,e.imageSize,n),s=z(i,`image_encoder.trunk.patch_embed.proj`,a,e.firstChannels,7,4,3);Ae(i,s,e);let c=[],l=0;for(let[t,n]of e.stageDepths.entries()){for(let r=0;r<n;r++,l++){let n=t>0&&r===0,a=e.globalBlocks.includes(l)?0:e.windowSizes[n?t-1:t];s=je(i,s,l,e.firstChannels*2**t,e.firstHeads*2**t,a,n?2:1)}c.push(s)}let u=t=>z(i,`image_encoder.neck.convs.${3-t}.conv`,c[t],e.channels,1),d=u(3),f=u(2),p=i.allocate(`initial-image-embedding`,f.data.length,`float32`),m=i.weight(`no_mem_embed`,[1,1,e.channels]);i.kernel(p.name,{coarse:d.data,lateral:f.data,...r===`image`&&{weights:i.weightTensor(m)}},{embedding:p},p.length,`
      let pixel = index / ${e.channels}u;
      let channel = index % ${e.channels}u;
      let parent = pixel / ${f.side}u / 2u * ${d.side}u + pixel % ${f.side}u / 2u;
      embedding[embeddingOffset + index] = lateral[lateralOffset + index] +
        coarse[coarseOffset + parent * ${e.channels}u + channel]${r===`image`?` + weights[weightsOffset + ${m.offset}u + channel]`:``};
    `);let h=z(i,`sam2_high_resolution.conv_s0`,u(0),e.channels/8,1),g=z(i,`sam2_high_resolution.conv_s1`,u(1),e.channels/4,1),_=[[`output.embedding`,p],[`output.highResolutionFeatures[0]`,h.data],[`output.highResolutionFeatures[1]`,g.data]],v=Ne(i,o,_.map(([,e])=>V(i,`${e.name}-finite`,e)));for(let[e,t]of _)G(i,e,t,v);return W(i,v),i}function Ne(e,t,n){return U(e,`encode-complete`,[...[t,...n].map(e=>({value:e,expected:0})),...e.attentionCompletes.map(e=>({value:e,expected:1})),...H(e)])}var Pe=class{id;estimatedCommandNodeCount;device;stage;program;bindings;constructor(e){let{id:n=K,device:i,grid:o,stage:s,weights:c}=r(e,[`id`,`device`,`grid`,`stage`,`weights`]);t(n,s===`encode`||s===`decode`,`stage must be 'encode' or 'decode'`);let l=Y(n,o),{inputs:u,outputs:d,program:f}=s===`encode`?Le(n,e,l):Re(n,e,l);t(n,!!c,`weights must supply the required packed groups`);let m=a(c,[...f.weightGroups.keys()]);for(let[e,t]of f.weightGroups)u[t.name]=$(n,t.name,m[e],`float32`,t.length);g(n,d),p(n,d,u);let h={...u,...d};ue(n,i,f,h),this.id=n,this.device=i,this.stage=s,this.program=f,this.bindings=h,this.estimatedCommandNodeCount=f.estimatedCommandNodeCount}getCommandNodes(e){return de(e,`${this.id}-${this.stage}`,this.device,this.program,this.bindings)}};function $(n,r,i,a,o){return t(n,i!=null,`${r} must be a packed ${a} view with ${o} rows`),d(i,[a],`${n} ${r}`,n),c(n,r,i,o),t(n,(i.buffer.usage&e.STORAGE)!==0,`${r} buffer must have STORAGE usage`),i}function Fe(e,n,r){t(e,!!r&&typeof r==`object`,`${n} must supply complete`);let{complete:a}=i(e,r,[`complete`],n);return $(e,`${n}.complete`,a,`uint32`,1)}function Ie(e,n,i){t(e,!!i&&typeof i==`object`,`${n} must supply embedding, highResolutionFeatures and status.complete`);let{embedding:a,highResolutionFeatures:o,status:s}=r(i,[`embedding`,`highResolutionFeatures`,`status`]);t(e,Array.isArray(o)&&o.length===2,`${n}.highResolutionFeatures must contain exactly two feature maps`);let c=X(J);return{[`${n}.embedding`]:$(e,`${n}.embedding`,a,`float32`,c.embedding),[`${n}.highResolutionFeatures[0]`]:$(e,`${n}.highResolutionFeatures[0]`,o[0],`float32`,c.highResolutionFeatures[0]),[`${n}.highResolutionFeatures[1]`]:$(e,`${n}.highResolutionFeatures[1]`,o[1],`float32`,c.highResolutionFeatures[1]),[`${n}.status.complete`]:Fe(e,`${n}.status`,s)}}function Le(e,n,i){let{image:a,output:o,embeddingMode:s=`image`}=r(n,[`image`,`output`,`embeddingMode`]);t(e,s===`image`||s===`video`,`embeddingMode must be 'image' or 'video'`),t(e,Array.isArray(a)&&a.length===3,`image must contain three planar RGB bands`);let c={},l=i.width*i.height,u=[`red`,`green`,`blue`].map((n,i)=>{let o=`image[${i}]`,s=a[i];t(e,!!s,`${o} must be a float32 buffer band`);let{format:u,storage:d,validity:f,noDataValue:p,scale:m,offset:h}=r(s,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);return t(e,u===`float32`&&d?.kind===`buffer`,`${o} must be a float32 buffer band`),t(e,p===void 0,`${o}.noDataValue must be undefined; supply validity`),t(e,(m===void 0||m===1)&&(h===void 0||h===0),`${o}.scale and offset must be 1 and 0; supply calibrated RGB samples`),c[n]=$(e,`${o}.storage.values`,d.values,`float32`,l),f!==void 0&&(c[`${n}Mask`]=$(e,`${o}.validity`,f,`uint32`,l)),f!==void 0});return{inputs:c,outputs:Ie(e,`output`,o),program:Me(J,i,u,s)}}function Re(e,n,i){let{features:a,points:o,box:s,maskPrompt:c,multimask:l=!0,dynamicMultimask:u=!0,output:d,spatialContext:f}=r(n,[`features`,`points`,`box`,`maskPrompt`,`multimask`,`dynamicMultimask`,`output`,`spatialContext`]);m(e,f),t(e,typeof l==`boolean`,`multimask must be a boolean`),t(e,typeof u==`boolean`,`dynamicMultimask must be a boolean`),t(e,o!==null,`points must supply count, coordinates and labels`),t(e,o!==void 0||s!==void 0||c!==void 0,`points, box or maskPrompt must supply at least one prompt`);let p=Ie(e,`features`,a),h=ze(e,{points:o,box:s,maskPrompt:c},p);return{inputs:p,outputs:Be(e,d,i,l),program:ve(J,i,{...h,multimask:l,dynamicMultimask:u})}}function ze(e,{points:t,box:n,maskPrompt:i},a){let o=0;if(t!==void 0){let{count:n,coordinates:i,labels:s}=r(t,[`count`,`coordinates`,`labels`]);u(e,`points.count`,n,1,64),o=n,a[`points.coordinates`]=$(e,`points.coordinates`,i,`float32`,o*2),a[`points.labels`]=$(e,`points.labels`,s,`uint32`,o)}return n!==void 0&&(a.box=$(e,`box`,n,`float32`,4)),i!==void 0&&(a.maskPrompt=$(e,`maskPrompt`,i,`float32`,(J.imageSize/4)**2)),{pointCount:o,hasBox:n!==void 0,hasMask:i!==void 0}}function Be(e,n,i,a){t(e,!!n,`output must supply logits, iou, objectScoreLogit and status.complete`);let{lowResolutionLogits:o,maskLogits:s,iou:c,objectScoreLogit:l,status:u}=r(n,[`lowResolutionLogits`,`maskLogits`,`iou`,`objectScoreLogit`,`status`]),d=Z(i,a,J);return{"output.lowResolutionLogits":$(e,`output.lowResolutionLogits`,o,`float32`,d.lowResolutionLogits),"output.maskLogits":$(e,`output.maskLogits`,s,`float32`,d.maskLogits),"output.iou":$(e,`output.iou`,c,`float32`,d.iou),"output.objectScoreLogit":$(e,`output.objectScoreLogit`,l,`float32`,d.objectScoreLogit),"output.status.complete":Fe(e,`output.status`,u)}}function Ve(e){return e.startsWith(`image_encoder.layers.`)?e.replace(`image_encoder.layers.`,`image_encoder.trunk.blocks.`):e.startsWith(`mask_decoder.`)?e.replace(`mask_decoder.`,`sam_mask_decoder.`):e.startsWith(`sam2_high_resolution.`)?e.replace(`sam2_high_resolution.`,`sam_mask_decoder.`):e}function He(e){t(K,e===`encode`||e===`decode`,`stage must be 'encode' or 'decode'`);let n={width:J.imageSize,height:J.imageSize};return Ue(e===`encode`?Me(J,n,[!1,!1,!1]):ve(J,n,{pointCount:1,hasBox:!1,hasMask:!0,multimask:!0,dynamicMultimask:!0}))}function Ue(e){return{groupLengths:Object.fromEntries([...e.weightGroups].map(([e,t])=>[e,t.length])),tensors:[...e.weights.values()].map(e=>({name:Ve(e.name),shape:e.shape,group:e.group,offset:e.offset,length:e.length,transpose:e.packing===`transpose`}))}}export{U as _,Ie as a,V as b,ye as c,de as d,ue as f,Y as g,ne as h,$ as i,be as l,X as m,He as n,Be as o,J as p,Pe as r,ze as s,Ue as t,le as u,z as v,G as x,H as y};