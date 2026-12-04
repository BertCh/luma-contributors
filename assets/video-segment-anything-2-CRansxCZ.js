import{_ as e,a as t,b as n,c as r,d as i,f as a,g as o,h as s,i as c,l,m as u,o as d,p as f,s as p,t as m,u as h,v as g,x as _,y as v}from"./sam2-weights-lDtfTiSs.js";import{P as y,_ as b,w as ee}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as x,r as S}from"./analysis-validation-error-CvcPbFHS.js";import{d as C,i as w,r as T}from"./efficienttam-memory-yyCT9pGi.js";import{c as E,r as D,u as O}from"./mobile-sam-program-D76Ik7n3.js";import{a as k}from"./image-geometry-kernels-D4eIIcb4.js";import{b as A}from"./spatial-context-DmS4L1rK.js";import{n as j,r as M,t as N}from"./construction-snapshot-DoJVhTks.js";import{i as te}from"./graph-chunk-dispatch-DLy3DHz3.js";import{A as P,B as ne,V as F}from"./pointer-overlay-BrluZLp7.js";import{n as I}from"./define-run-CmSjKmXo.js";import{xo as L}from"./entry-preview-BpX85BBF.js";function re(e,t){let n=t**2,r=D(`binaryMask`,n,`uint32`),i=e.allocate(`video-binary-values`,n,`float32`),a=e.allocate(`video-binary-canvas-logits`,n,`float32`),o=e.allocate(`video-binary-pixel-classes`,n,`uint32`);e.kernel(`classify-video-binary-mask`,{binaryMask:r},{binaryValues:i,highLogits:a,classes:o},n,`
      let value = binaryMask[binaryMaskOffset + index];
      let foreground = value == 1u;
      binaryValues[binaryValuesOffset + index] = select(0.0, 1.0, foreground);
      highLogits[highLogitsOffset + index] = select(-10.0, 10.0, foreground);
      // Maximum class is 0 for an empty mask, 1 for a valid present mask and 2 for invalid input.
      classes[classesOffset + index] = min(value, 2u);
    `);let s=e.reduce(`video-binary-classification`,o),c=e.allocate(`video-binary-invalid`,1,`uint32`),l=e.allocate(`video-binary-object-score`,1,`float32`),u=e.allocate(`video-binary-iou`,1,`float32`);e.kernel(`score-video-binary-mask`,{classification:s},{invalid:c,objectScore:l,score:u},1,`
      let maskClass = classification[classificationOffset];
      invalid[invalidOffset] = u32(maskClass == 2u);
      objectScore[objectScoreOffset] = select(-10.0, 10.0, maskClass == 1u);
      score[scoreOffset] = 1.0;
    `);let d=t/4,f=e.allocate(`video-binary-native-logits`,d**2,`float32`);return e.kernel(f.name,{highLogits:a},{lowLogits:f},f.length,`
      let centerColumn = sourceCenter(index % ${d}u, ${t}u, ${d}u);
      let centerRow = sourceCenter(index / ${d}u, ${t}u, ${d}u);
      let columns = triangleRange(centerColumn, 4.0, ${t}u);
      let rows = triangleRange(centerRow, 4.0, ${t}u);
      var weightedLogit = 0.0;
      var weightSum = 0.0;
      for (var row = rows.x; row <= rows.y; row++) {
        let rowWeight = triangleWeight(row, centerRow, 4.0);
        for (var column = columns.x; column <= columns.y; column++) {
          let weight = rowWeight * triangleWeight(column, centerColumn, 4.0);
          weightedLogit += weight * highLogits[highLogitsOffset + u32(row * ${t} + column)];
          weightSum += weight;
        }
      }
      lowLogits[lowLogitsOffset + index] = weightedLogit / weightSum;
    `,{declarations:k}),{lowLogits:f,lowSide:d,pointerPrompt:g(e,`mask_downsample`,{data:i,side:t,channels:1},1,4,4).data,objectScore:l,score:u,invalid:c}}function R(e,t){return`
    fn sinePosition(row: u32, channel: u32) -> f32 {
      let axisPosition = select(row / ${e}u, row % ${e}u, channel >= ${t/2}u);
      let frequency = channel % ${t/2}u;
      let phase = f32(axisPosition + 1u) * 6.283185307179586 /
        (${e}.000001 * pow(10000.0, f32(frequency / 2u) * ${4/t}));
      return select(sin(phase), cos(phase), frequency % 2u == 1u);
    }
  `}function z(e,t,n,r,i,a){let o=e.allocate(t,n.length,`float32`);return e.kernel(t,{source:n},{destination:o},n.length,`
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
  `),o}var B=`video-segment-anything-2`,V=4294967295;function H(e,t,n){S(e,n===`decoder`||n===`binary-mask`,`inputMode must be 'decoder' or 'binary-mask'`),S(e,n!==`binary-mask`||t===`initialize`,`inputMode binary-mask requires stage initialize`)}function ie(e,t,n=0){return b(B,`frameIndex`,e,0,V),b(B,`objectId`,t,0,4294967294),b(B,`totalVideoFrames`,n,0,V),Uint32Array.of(e,t,n)}function ae(e,t,n){let r=t.imageSize/16,i=r**2*n,a=i+t.channels;return{side:r,spatialLength:i,slotLength:a,memoryLength:e*a}}function oe(e=7){b(B,`memoryCapacity`,e,1,7);let{memoryLength:t}=ae(e,f,64);return{memory:t,memoryState:3}}var U=96,W=24;function G(e,t,r,i,a,o,s){let{side:c,width:l,memoryChannels:u,memoryDepth:d,memoryCapacity:f}=t,p=c**2,m=Math.max(1,f-1),h=l/u,g=m*p,_=g+m*h,v=p*u,y=v+l,b=e.allocate(`pointer-time-sine`,m*l,`float32`);e.kernel(b.name,{admission:a,parameters:o},{pointerTime:b},b.length,`
    let live = max(1u, admission[admissionOffset]) - 1u;
    let slot = index / ${l}u;
    let channel = index % ${l}u;
    let age = live - min(live, slot);
    let frameCount = parameters[parametersOffset + 2u];
    let horizon = select(min(frameCount, 16u),
      16u, frameCount == 0u);
    // One-frame clips have no past pointers. Keep their unused age calculation finite.
    let divisor = max(horizon - 1u, 1u);
    let frequency = channel % ${l/2}u / 2u;
    let phase = f32(age) / (f32(divisor) * pow(10000.0, f32(frequency) * ${4/l}));
    pointerTime[pointerTimeOffset + index] = select(sin(phase), cos(phase), channel >= ${l/2}u);
  `);let ee=O(e,`obj_ptr_tpos_proj`,b,m,l,u),x=e.weight(`maskmem_tpos_enc`,[7,1,1,u]),S=e.allocate(`video-positioned-memory`,_*u,`float32`),C=e.allocate(`video-memory-values`,S.length,`float32`),w=e.allocate(`video-memory-attention-mask`,_,`float32`);e.kernel(`gather-video-memory`,{memory:i,admission:a,pointerPosition:ee,weights:e.weightTensor(x)},{keys:S,values:C,attentionMask:w},S.length,`
      let keyRow = index / ${u}u;
      let channel = index % ${u}u;
      let isSpatial = keyRow < ${g}u;
      let pointerRow = keyRow - min(keyRow, ${g}u);
      let slot = select(pointerRow / ${h}u, keyRow / ${p}u, isSpatial);
      let live = max(1u, admission[admissionOffset]) - 1u;
      var value = 0.0;
      var position = 0.0;
      if (slot < live) {
        let base = memoryOffset + slot * ${y}u;
        if (isSpatial) {
          let pixel = keyRow % ${p}u;
          let temporalRow = select(live - slot - 1u, 6u, slot == 0u);
          value = memory[base + pixel * ${u}u + channel];
          position = sinePosition(pixel, channel) +
            weights[weightsOffset + ${x.offset}u + temporalRow * ${u}u + channel];
        } else {
          value = memory[base + ${v}u + pointerRow % ${h}u * ${u}u + channel];
          position = pointerPosition[pointerPositionOffset + slot * ${u}u + channel];
        }
      }
      if (channel == 0u) {
        let maskBits = select(0xff800000u, 0u, slot < live);
        attentionMask[attentionMaskOffset + keyRow] = bitcast<f32>(maskBits);
      }
      keys[keysOffset + index] = value + position;
      values[valuesOffset + index] = value;
    `,{declarations:R(c,u)}),s.push({value:n(e,`video-positioned-bank`,S),expected:0});let T=e.allocate(`video-positioned-current`,r.length,`float32`);e.kernel(T.name,{vision:r},{positioned:T},r.length,`
    positioned[positionedOffset + index] =
      vision[visionOffset + index] + 0.1 * sinePosition(index / ${l}u, index % ${l}u);
  `,{declarations:R(c,l)});let D=(t,n,r,i,a)=>{let o=a?_:p,s=a?u:l,d=O(e,`${t}.q_proj`,n,p,l,l),f=O(e,`${t}.k_proj`,r,o,s,l),m=O(e,`${t}.v_proj`,i,o,s,l),h=z(e,`${t}-rotate-query`,d,c,l,p),v=z(e,`${t}-rotate-key`,f,c,l,a?g:p),y=e.attention(`${t}-attention`,{windowCount:1,headCount:1,queryCount:p,keyCount:o,headWidth:l},h,v,m,{queryChunkRows:a?W:U,mask:a?w:void 0});return O(e,`${t}.out_proj`,y,p,l,l)},k=T;for(let t=0;t<d;t++){let n=`memory_attention.layers.${t}`,r=E(e,`${n}.norm1`,k,l),i=e.add(`${n}-self-residual`,k,D(`${n}.self_attn`,r,r,r,!1)),a=E(e,`${n}.norm2`,i,l),o=e.add(`${n}-cross-residual`,i,D(`${n}.cross_attn_image`,a,S,C,!0)),s=E(e,`${n}.norm3`,o,l),c=O(e,`${n}.linear1`,s,p,l,8*l,`relu`),u=O(e,`${n}.linear2`,c,p,8*l,l);k=e.add(`${n}-mlp-residual`,o,u)}return E(e,`memory_attention.norm`,k,l)}var K=-1024,q=1024;function se(e,t,i,a=64,o=4){let s=new h,{stage:c,memoryCapacity:l}=i,d=e.channels,{side:f,spatialLength:p,memoryLength:m}=ae(l,e,a),g=D(`memory`,m,`float32`),y=D(`memoryState`,3,`uint32`),b=D(`parameters`,3,`uint32`),ee=D(`features.status.complete`,1,`uint32`),x=D(`output.status.inputIncomplete`,1,`uint32`),S=D(`output.status.overflow`,1,`uint32`),C=s.allocate(`video-admitted-count`,1,`uint32`),E=s.allocate(`video-admitted`,1,`uint32`);s.kernel(`admit-video-frame`,{parameters:b,inputComplete:ee,...c===`track`&&{memoryState:y}},{admission:C,admitted:E,overflow:S,inputIncomplete:x},1,`
      let objectIdentity = parameters[parametersOffset + 1u];
      let totalVideoFrames = parameters[parametersOffset + 2u];
      let certified = inputComplete[inputCompleteOffset] == 1u;
      var valid = objectIdentity != 0xffffffffu;
      var full = false;
      var nextCount = 1u;
      ${c===`track`?`
        let frameIndex = parameters[parametersOffset];
        let count = memoryState[memoryStateOffset];
        let previous = memoryState[memoryStateOffset + 1u];
        valid = valid && count > 0u && count <= ${l}u &&
          objectIdentity == memoryState[memoryStateOffset + 2u] &&
          frameIndex > previous && frameIndex - previous == 1u;
        full = valid && count == ${l}u;
        nextCount = count + 1u;
      `:``}
      // The clip length counts committed frames starting at the prompt, regardless of its index.
      let withinClip = totalVideoFrames == 0u || nextCount <= totalVideoFrames;
      let canCommit = valid && certified && !full && withinClip;
      admission[admissionOffset] = select(0u, nextCount, canCommit);
      admitted[admittedOffset] = u32(canCommit);
      overflow[overflowOffset] = u32(full);
      inputIncomplete[inputIncompleteOffset] = u32(!certified);
    `);let k=D(`features.embedding`,u(e).embedding,`float32`),A=[{value:E,expected:1},{value:n(s,`video-raw-embedding`,k),expected:0}],j=i.inputMode===`binary-mask`?re(s,e.imageSize):void 0,M=k;if(c===`initialize`&&!j){let e=s.weight(`no_mem_embed`,[1,1,d]);M=s.allocate(`video-initial-embedding`,k.length,`float32`),s.kernel(M.name,{vision:k,weights:s.weightTensor(e)},{conditioned:M},k.length,`
        conditioned[conditionedOffset + index] = vision[visionOffset + index] +
          weights[weightsOffset + ${e.offset}u + index % ${d}u];
      `)}else c===`track`&&(M=G(s,{side:f,width:d,memoryChannels:a,memoryDepth:o,memoryCapacity:l},k,g,C,b,A));let N=r(s,e,t,i,M,j?.pointerPrompt),{objectScore:te,queries:P}=N,ne=!j&&i.pointCount+(i.hasBox?2:0)<=1,F=j??ce(s,N,ne),{lowLogits:I,lowSide:L,objectScore:R,score:z}=F,B=le(s,t,I,L),V=ne&&`selected`in F?F.selected:void 0,H=s.allocate(`video-object-mask-token`,d,`float32`);s.kernel(H.name,{queries:P,...V&&{selected:V}},{maskToken:H},d,`
    let row = 2u${V?` + selected[selectedOffset]`:``};
    maskToken[maskTokenOffset + index] = queries[queriesOffset + row * ${d}u + index];
  `);let ie=O(s,`obj_ptr_proj.layers.0`,H,1,d,d,`relu`),oe=O(s,`obj_ptr_proj.layers.1`,ie,1,d,d,`relu`),U=O(s,`obj_ptr_proj.layers.2`,oe,1,d,d),W=s.weight(`no_obj_ptr`,[1,d]),K=s.allocate(`video-object-pointer`,d,`float32`);s.kernel(K.name,{projectedPointer:U,objectScore:R,...j&&{decoderObjectScore:te},weights:s.weightTensor(W)},{pointer:K},d,`
      pointer[pointerOffset + index] = select(
        weights[weightsOffset + ${W.offset}u + index],
        projectedPointer[projectedPointerOffset + index], objectScore[objectScoreOffset] > 0.0${j?` && decoderObjectScore[decoderObjectScoreOffset] > 0.0`:``}
      );
    `);let q=c===`initialize`&&(j||i.pointCount>0||i.hasBox)?ue(s,I,L,e.imageSize):void 0,se=T(s,{...w,imageSize:e.imageSize,embeddingChannels:d,memoryChannels:a},k,I,q),fe=s.weight(`no_obj_embed_spatial`,[1,a]),J=s.allocate(`video-memory-candidate`,p,`float32`);s.kernel(J.name,{encoded:se,objectScore:R,weights:s.weightTensor(fe)},{candidate:J},p,`
      let offset = select(weights[weightsOffset + ${fe.offset}u + index % ${a}u],
        0.0, objectScore[objectScoreOffset] > 0.0);
      candidate[candidateOffset + index] = encoded[encodedOffset + index] + offset;
    `);for(let e of[B,H,U])A.push({value:n(s,`${e.name}-finite`,e),expected:0});j&&A.push({value:j.invalid,expected:0});let Y=de(s,{admission:C,parameters:b,candidate:J,pointer:K,memory:g,memoryState:y},[...A,...j?N.pointerChecks:N.checks,...s.attentionCompletes.map(e=>({value:e,expected:1})),...v(s)]);return _(s,`output.lowResolutionLogits`,I,Y),_(s,`output.maskLogits`,B,Y),_(s,`output.iou`,z,Y),_(s,`output.objectScoreLogit`,R,Y),s}function ce(e,{logits:t,scores:n,objectScore:r,lowSide:i},a){let o=i**2,s=a?e.allocate(`video-selected-mask`,1,`uint32`):l(e,t,n,o);a&&e.kernel(`select-video-mask`,{scores:n},{selected:s},1,`
      var best = 1u;
      for (var candidate = 2u; candidate < 4u; candidate++) {
        if (scores[scoresOffset + candidate] > scores[scoresOffset + best]) { best = candidate; }
      }
      selected[selectedOffset] = best;
    `);let c=e.allocate(`video-selected-iou`,1,`float32`);e.kernel(c.name,{scores:n,selected:s},{score:c},1,`
    score[scoreOffset] = scores[scoresOffset + selected[selectedOffset]];
  `);let u=e.allocate(`video-native-logits`,o,`float32`);return e.kernel(u.name,{logits:t,objectScore:r,selected:s},{lowLogits:u},o,`
    let maskIndex = selected[selectedOffset];
    lowLogits[lowLogitsOffset + index] = select(
      ${K}.0, logits[logitsOffset + maskIndex * ${o}u + index],
      objectScore[objectScoreOffset] > 0.0
    );
  `),{selected:s,score:c,objectScore:r,lowLogits:u,lowSide:i}}function le(e,t,n,r){let i=e.allocate(`video-grid-logits`,t.width*t.height,`float32`);return e.kernel(i.name,{lowLogits:n},{gridLogits:i},i.length,`
    let pixel = vec2u(index % ${t.width}u, index / ${t.width}u);
    let coordinate = resizeCoordinate(
      pixel, vec2u(${r}u), vec2u(${t.width}u, ${t.height}u)
    );
    let corners = bilinearCornerIndices(coordinate, vec2u(${r}u));
    let values = vec4f(lowLogits[lowLogitsOffset + corners.x], lowLogits[lowLogitsOffset + corners.y],
      lowLogits[lowLogitsOffset + corners.z], lowLogits[lowLogitsOffset + corners.w]);
    gridLogits[gridLogitsOffset + index] = interpolateBilinear(values, fract(coordinate));
  `,{declarations:C}),i}function ue(e,t,n,r){let i=e.allocate(`video-clicked-memory-logits`,r**2,`float32`);return e.kernel(i.name,{lowLogits:t},{clickedLogits:i},i.length,`
    let pixel = vec2u(index % ${r}u, index / ${r}u);
    let coordinate = resizeCoordinate(pixel, vec2u(${n}u), vec2u(${r}u));
    let corners = bilinearCornerIndices(coordinate, vec2u(${n}u));
    let values = vec4f(lowLogits[lowLogitsOffset + corners.x], lowLogits[lowLogitsOffset + corners.y],
      lowLogits[lowLogitsOffset + corners.z], lowLogits[lowLogitsOffset + corners.w]);
    let logit = interpolateBilinear(values, fract(coordinate));
    clickedLogits[clickedLogitsOffset + index] = select(-${q}.0, ${q}.0, logit > 0.0);
  `,{declarations:C}),i}function de(t,{admission:r,parameters:i,candidate:a,pointer:o,memory:s,memoryState:c},l){let u=e(t,`video-frame-complete`,[...l,{value:n(t,`video-memory-candidate-finite`,a),expected:0}]),d=a.length,f=d+o.length,p=D(`output.status.complete`,1,`uint32`);return t.kernel(`commit-video-memory`,{complete:u,admission:r,parameters:i,candidate:a,pointer:o},{memory:s,memoryState:c,published:p},f,`
      let success = complete[completeOffset];
      if (index == 0u) { published[publishedOffset] = success; }
      if (success != 1u) { return; }
      let nextCount = admission[admissionOffset];
      let base = memoryOffset + (nextCount - 1u) * ${f}u;
      if (index < ${d}u) {
        memory[base + index] = candidate[candidateOffset + index];
      } else {
        memory[base + index] = pointer[pointerOffset + index - ${d}u];
      }
      if (index == 0u) {
        memoryState[memoryStateOffset] = nextCount;
        memoryState[memoryStateOffset + 1u] = parameters[parametersOffset];
        memoryState[memoryStateOffset + 2u] = parameters[parametersOffset + 1u];
      }
    `),u}var fe=class{id;estimatedCommandNodeCount;device;stage;program;bindings;constructor(e){let{id:n=B,device:r,grid:i,stage:s,features:l,parameters:u,memory:m,memoryState:h,memoryCapacity:g=7,weights:_,points:v,box:x,maskPrompt:C,binaryMask:w,inputMode:T=`decoder`,spatialContext:E,output:D}=j(e,[`id`,`device`,`grid`,`stage`,`features`,`parameters`,`memory`,`memoryState`,`memoryCapacity`,`weights`,`points`,`box`,`maskPrompt`,`binaryMask`,`inputMode`,`spatialContext`,`output`]);S(n,s===`initialize`||s===`track`,`stage must be 'initialize' or 'track'`),H(n,s,T);let O=o(n,i);A(n,E),b(n,`memoryCapacity`,g,1,7);let k=v!==void 0||x!==void 0||C!==void 0;S(n,v===void 0||typeof v==`object`&&!!v,`points must supply count, coordinates and labels`),T===`binary-mask`?S(n,!k,`inputMode binary-mask requires points, box and maskPrompt to be omitted`):(S(n,w===void 0,`binaryMask requires inputMode binary-mask`),S(n,s===`initialize`?k:!k,s===`initialize`?`stage initialize requires points, box or maskPrompt`:`stage track requires points, box and maskPrompt to be omitted`));let P=t(n,`features`,l);T===`binary-mask`&&(P.binaryMask=c(n,`binaryMask`,w,`uint32`,f.imageSize**2));let ne=p(n,{points:v,box:x,maskPrompt:C},P);P.parameters=c(n,`parameters`,u,`uint32`,3),S(n,!!D&&typeof D==`object`,`output must supply logits, scores and status`);let{lowResolutionLogits:F,maskLogits:I,iou:L,objectScoreLogit:re,status:R}=j(D,[`lowResolutionLogits`,`maskLogits`,`iou`,`objectScoreLogit`,`status`]);S(n,!!R&&typeof R==`object`,`output.status must supply complete, overflow and inputIncomplete`);let{complete:z,overflow:V,inputIncomplete:ie}=M(n,R,[`complete`,`overflow`,`inputIncomplete`],`output.status`),{memoryLength:oe}=ae(g,f,64),U=c(n,`memory`,m,`float32`,oe),W=c(n,`memoryState`,h,`uint32`,3);S(n,!U.buffer.transient,`memory must use an imported persistent buffer`),S(n,!W.buffer.transient,`memoryState must use an imported persistent buffer`);let G={...d(n,{lowResolutionLogits:F,maskLogits:I,iou:L,objectScoreLogit:re,status:{complete:z}},O,!1),"output.status.overflow":c(n,`output.status.overflow`,V,`uint32`,1),"output.status.inputIncomplete":c(n,`output.status.inputIncomplete`,ie,`uint32`,1),memory:U,memoryState:W},K=se(f,O,{stage:s,inputMode:T,memoryCapacity:g,...ne});S(n,!!_&&typeof _==`object`,`weights must supply the required packed groups`);let q=N(_,[...K.weightGroups.keys()]);for(let[e,t]of K.weightGroups)P[t.name]=c(n,t.name,q[e],`float32`,t.length);te(n,G),ee(n,G,P),s===`track`&&y(n,{"output.status.overflow":G[`output.status.overflow`],"output.status.inputIncomplete":G[`output.status.inputIncomplete`]},{memoryState:W});let ce={...P,...G};a(n,r,K,ce),this.id=n,this.device=r,this.stage=s,this.program=K,this.bindings=ce,this.estimatedCommandNodeCount=K.estimatedCommandNodeCount}getCommandNodes(e){return i(e,`${this.id}-${this.stage}`,this.device,this.program,this.bindings)}};function J(e,t=`decoder`){S(B,e===`initialize`||e===`track`,`stage must be 'initialize' or 'track'`),H(B,e,t);let{imageSize:n}=f;return m(se(f,{width:n,height:n},{stage:e,inputMode:t,memoryCapacity:7,pointCount:+(e===`initialize`&&t===`decoder`),hasBox:!1,hasMask:e===`initialize`&&t===`decoder`}))}var Y={width:32,height:24},X=s(Y,!1),pe=256,Z=64,me=256,Q=4,he=2,ge=[11,12],$=`sam_mask_decoder`,_e=`memory_encoder.mask_downsampler.encoder`,ve=[0,1,2,3];function ye(e){let{groupLengths:t,tensors:n}=J(e),r=Object.fromEntries(Object.entries(t).map(([e,t])=>[e,new Float32Array(t)])),i=new Map(n.map(e=>[e.name,e])),a=(e,t,n,a)=>{let o=i.get(e);if(!o)throw Error(`Missing SAM 2.1 preview tensor: ${e}`);let{group:s,offset:c,length:l,shape:u,transpose:d}=o,f=d?n*u[0]+t:t*(l/u[0])+n;r[s][c+f]=a},o=(e,t)=>{let n=i.get(e);if(!n)throw Error(`Missing SAM 2.1 preview tensor: ${e}`);r[n.group].fill(t,n.offset,n.offset+n.length)};if(e===`initialize`){for(let e of[0,1,2,3])a(`sam_prompt_encoder.mask_downscaling.0.weight`,0,e,.25),a(`sam_prompt_encoder.mask_downscaling.3.weight`,0,e,.25);a(`sam_prompt_encoder.mask_downscaling.1.weight`,0,0,1),a(`sam_prompt_encoder.mask_downscaling.4.weight`,0,0,1),a(`sam_prompt_encoder.mask_downscaling.6.weight`,Q,0,1.5)}else{let e=`memory_attention.layers.0`,t=`${e}.cross_attn_image`;for(let[e,n]of[124,126,252,254].entries())a(`${t}.q_proj.weight`,n,e,3),a(`${t}.k_proj.weight`,n,e,5);o(`${e}.norm2.weight`,1),a(`${t}.v_proj.weight`,0,Q,1),a(`${t}.out_proj.weight`,Q,0,2),o(`memory_attention.norm.weight`,1)}for(let e of n)/^sam_mask_decoder\.transformer\.layers\.\d+\.norm4\.weight$/.test(e.name)&&o(e.name,1);for(let e=0;e<4;e++)a(`${$}.output_upscaling.0.weight`,Q,e,1),a(`${$}.output_upscaling.0.weight`,Q,e+4,-1),a(`${$}.output_upscaling.3.weight`,0,e,1),a(`${$}.output_upscaling.3.weight`,1,e+4,1);a(`${$}.output_upscaling.1.weight`,0,0,.3),a(`${$}.output_upscaling.1.weight`,0,1,.3),a(`${$}.iou_prediction_head.layers.2.bias`,0,2,2),a(`${$}.pred_obj_score_head.layers.2.bias`,0,0,2),a(`${$}.output_hypernetworks_mlps.2.layers.2.bias`,0,0,4),a(`${$}.output_hypernetworks_mlps.2.layers.2.bias`,0,1,-4);for(let e=0;e<4;e++){for(let t of[4,5,7,8])a(`${_e}.${e*3}.weight`,0,t,.25);a(`${_e}.${e*3+1}.weight`,0,0,.3)}a(`${_e}.12.weight`,Q,0,3);for(let e of ve)a(`memory_encoder.pix_feat_proj.weight`,e,e,1),a(`memory_encoder.out_proj.weight`,e,e,1);return a(`memory_encoder.out_proj.weight`,Q,Q,1),r}function be(e){let t=(t,n,r,i)=>{let a=2*Math.PI*((t+.5)/r-e),o=2*Math.PI*((n+.5)/i);return[Math.sin(a),Math.cos(a),Math.sin(o),Math.cos(o)]},n=new Float32Array(X.embedding);for(let e=0;e<Z**2;e++)n.set(t(e%Z,Math.floor(e/Z),Z,Z),e*me);let r=new Float32Array(Y.width*Y.height*4);for(let e=0;e<Y.width*Y.height;e++){let[n,i,a,o]=t(e%Y.width,Math.floor(e/Y.width),Y.width,Y.height);r.set([.1+.05*i,.21+.1*n*a,.24+.09*o,1],e*4)}return{embedding:n,colors:r}}var xe=I({parameters:L,rebuildOn:[`stage`],caption:`Synthetic frame features and sparse illustrative weights. Place a prior mask, then switch to track.`,createInputs:()=>({anchor:be(0),next:be(.14),center:[...ge]}),build(e,t,n){let{device:r,graph:i}=e,a=n.stage===0?`initialize`:`track`,o=oe(he),s=(t,n)=>e.allocate(t,`float32`,n),c=t=>e.allocate(t,`uint32`,1),l=s(`memory`,o.memory),u=e.allocate(`memory-state`,`uint32`,o.memoryState),d=s(`prior-logits`,X.lowResolutionLogits),f=s(`fine`,X.highResolutionFeatures[0]),p=s(`middle`,X.highResolutionFeatures[1]),m=e.upload(`feature-complete`,`uint32`,Uint32Array.of(1)),h=s(`mask-logits`,X.maskLogits),g=s(`native-logits`,X.lowResolutionLogits),_=s(`iou`,1),v=s(`object-score`,1),y=c(`complete`),b=c(`overflow`),ee=c(`input-incomplete`),S=(n,a)=>{let o=a===`initialize`,s=o?t.anchor:t.next,c=e=>n===i?e.view:P(n,e.id,e.buffer,e.format,e.length),x=e.upload(`${a}-parameters`,`uint32`,ie(o?10:11,17,2)),S=o?{stage:`initialize`,maskPrompt:c(d)}:{stage:`track`};n.add(new fe({...S,device:r,grid:Y,memoryCapacity:he,memory:c(l),memoryState:c(u),parameters:c(x),features:{embedding:c(e.upload(`${a}-embedding`,`float32`,s.embedding)),highResolutionFeatures:[c(f),c(p)],status:{complete:c(m)}},weights:Object.fromEntries(Object.entries(ye(a)).map(([t,n])=>[t,c(e.upload(`${a}-${t}`,`float32`,n))])),output:{maskLogits:c(h),lowResolutionLogits:c(g),iou:c(_),objectScoreLogit:c(v),status:{complete:c(y),overflow:c(b),inputIncomplete:c(ee)}}}))},C;if(a===`track`){let t=new x(r,{id:`sam2-anchor`});S(t,`initialize`),C=e.own(t.compile())}S(i,a);let w=e.upload(`frame-colors`,`float32x4`,(a===`initialize`?t.anchor:t.next).colors),T=new Float32Array(d.length);return{outputs:{maskLogits:h,colors:w},update(e){let[n,i]=t.center;for(let t=0;t<T.length;t++){let r=(t%pe+.5)*Y.width/pe,a=(Math.floor(t/pe)+.5)*Y.height/pe;T[t]=e.maskPrompt-Math.hypot(r-n-.5,a-i-.5)}if(d.write(T),C){let e=r.createCommandEncoder({id:`sam2-anchor-commands`});try{C.encode(e,{parameters:void 0}),r.submit(e.finish())}finally{e.destroy()}}}}},interaction:{kind:`place`,hint:`move prior mask`,rest:[(ge[0]+.5)/Y.width,(ge[1]+.5)/Y.height],resolve(e,{inputs:t,values:n,world:r}){let i=[0,0,r.width,r.height],{column:a,row:o}=ne(Y.width,Y.height,i,e.x,e.y),s=a!==t.center[0]||o!==t.center[1];return t.center=[a,o],{rerun:s,glyphs:[{shape:`crosshair`,at:F(Y.width,Y.height,i,a,o)}],readout:`maskPrompt (${a}, ${o}), r=${n.maskPrompt} px`}}},draw:({outputs:e})=>[{layer:`image`,context:!0,colors:e.colors,columns:Y.width,rows:Y.height},{layer:`raster`,values:e.maskLogits,columns:Y.width,rows:Y.height,ramp:`sequential`,range:[0,10],fade:!0,smoothing:!0,alpha:.83}]});export{xe as default};