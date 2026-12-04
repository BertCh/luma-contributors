import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as n,g as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-matmul-BAxBjl_e.js";import{t as a}from"./gpu-elementwise-BHm61dT2.js";import{t as o}from"./gpu-reduction-3lRYdrui.js";import{C as s,D as c,O as l,_ as u,v as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,s as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as m}from"./raster-kernel-utils-DFXVd3el.js";import{u as h}from"./tessera-nano-kernels-P-XF5z1k.js";import{n as g,t as _}from"./optical-flow-convolution-CYzLL7Pf.js";import{r as v}from"./monocular-depth-kernels-Cm3NJTax.js";var y=1024,b=`image-segment-anything`,x=32,S=14,C=1024,w=16384,T=Object.freeze({imageSize:1024,stages:Object.freeze([Object.freeze({channels:64,depth:2,heads:2,window:7}),Object.freeze({channels:128,depth:2,heads:4,window:7}),Object.freeze({channels:160,depth:6,heads:5,window:14}),Object.freeze({channels:320,depth:2,heads:10,window:7})]),embeddingChannels:256,decoderHeads:8,decoderDepth:2,decoderFeedForwardChannels:2048});function E(t,n=T){e(t,!!n,`configuration must define the MobileSAM architecture`);let{imageSize:r,embeddingChannels:i,decoderHeads:a,decoderDepth:o,decoderFeedForwardChannels:s,stages:c}=n;u(t,`configuration.imageSize`,r,16,y),e(t,r%16==0,`configuration.imageSize must be a multiple of 16`),u(t,`configuration.embeddingChannels`,i,8,C),e(t,i%8==0,`configuration.embeddingChannels must be a multiple of 8`),u(t,`configuration.decoderHeads`,a,1,C),e(t,i%(2*a)==0&&i/a<=64,`configuration.decoderHeads must divide half the embedding width and give at most 64 channels per head`),u(t,`configuration.decoderDepth`,o,1,x),u(t,`configuration.decoderFeedForwardChannels`,s,1,w),e(t,Array.isArray(c)&&c.length===4,`configuration.stages must contain exactly four stages`);let l=n=>{let r=c[n],i=`configuration.stages[${n}]`;e(t,!!r,`${i} must define a TinyViT stage`);let{channels:a,depth:o,heads:s,window:l}=r;return u(t,`${i}.channels`,a,2,C),u(t,`${i}.depth`,o,1,x),n===0?e(t,a%2==0,`${i}.channels must be even for the stem`):(u(t,`${i}.heads`,s,1,C),e(t,a%s===0&&a/s<=64,`${i}.heads must divide channels and give at most 64 channels per head`),u(t,`${i}.window`,l,1,S)),{channels:a,depth:o,heads:s,window:l}};return{imageSize:r,embeddingChannels:i,decoderHeads:a,decoderDepth:o,decoderFeedForwardChannels:s,stages:[l(0),l(1),l(2),l(3)]}}function D(e,t,n,r){u(e,`grid.width`,t,1,y),u(e,`grid.height`,n,1,y);let i=r/Math.max(t,n);return{width:t,height:n,resizedWidth:Math.max(1,Math.round(t*i)),resizedHeight:Math.max(1,Math.round(n*i)),imageSize:r}}function O(e,t,n,r,i){let a=E(b,i);return D(b,e.width,e.height,a.imageSize),u(b,`pointCount`,t,0,32),k(e,t,n,r,a)}function k(e,t,n,r,i){let a=i.imageSize/16,o=a*4,s=r?3:1;return{embeddingSide:a,embedding:a**2*i.embeddingChannels,promptEmbedding:(5+t+(n?2:Number(t>0)))*i.embeddingChannels,lowResolutionSide:o,lowResolutionLogits:s*o**2,maskLogits:s*e.width*e.height,iou:s}}function A(e){return e===`gelu`?`gelu(value)`:e===`relu`?`max(value, 0.0)`:`value`}function j(e,t,n,r,i,a,o){if(!i&&a===`linear`&&!o)return n;let s=n;return e.kernel(t,{...i&&{weights:e.weightTensor(i)},...o&&{residual:o}},{destination:s},n.length,`
    let value = destination[destinationOffset + index]
      ${i?`+ weights[weightsOffset + ${i.offset}u + index % ${r}u]`:``}
      ${o?`+ residual[residualOffset + index]`:``};
    destination[destinationOffset + index] = ${A(a)};
  `,{declarations:a===`gelu`?v:void 0}),s}function M(e,t,n,r,i,a,o=`linear`){let s=e.weight(`${t}.weight`,[a,i],`transpose`),c=e.weight(`${t}.bias`,[a]);return j(e,t,e.multiply(n,s,r,i,a),a,c,o)}function N(e,t,n,r,i){return`
    var magnitude = sqrt(${t});
    for (var channel = 0u; channel < ${e}u; channel++) {
      magnitude = max(magnitude, abs(readNormalizationValue(index, channel)));
    }
    // Power-of-two scaling keeps finite channel differences and bounds the square accumulator.
    let scale = bitcast<f32>(bitcast<u32>(magnitude) & 0x7f800000u);
    let anchor = readNormalizationValue(index, 0u) / scale;
    var sum = 0.0;
    for (var channel = 0u; channel < ${e}u; channel++) {
      sum += readNormalizationValue(index, channel) / scale - anchor;
    }
    let mean = sum / ${e}.0;
    var squares = 0.0;
    for (var channel = 0u; channel < ${e}u; channel++) {
      let centered = (readNormalizationValue(index, channel) / scale - anchor) - mean;
      squares += centered * centered;
    }
    let scaledEpsilonRoot = sqrt(${t}) / scale;
    let deviation = sqrt(squares / ${e}.0 + scaledEpsilonRoot * scaledEpsilonRoot);
    // At extreme scales epsilon can underflow for an exactly constant row. Its centered values
    // are all zero, so the normalized row is zero and the output is the affine shift.
    let safeDeviation = select(deviation, 1.0, deviation == 0.0);
    for (var channel = 0u; channel < ${e}u; channel++) {
      let centered = (readNormalizationValue(index, channel) / scale - anchor) - mean;
      let value = (centered / safeDeviation) * weights[weightsOffset + ${n.offset}u + channel]
        + weights[weightsOffset + ${r.offset}u + channel];
      destination[destinationOffset + index * ${e}u + channel] = ${A(i)};
    }
  `}function P(e,t,n,r,i=1e-5,a){let o=e.weight(`${t}.weight`,[r]),s=e.weight(`${t}.bias`,[r]),c=e.allocate(t,n.length,`float32`);return e.kernel(t,{source:n,weights:e.weightTensor(o),...a&&{residual:a}},{destination:c},n.length/r,N(r,i,o,s,`linear`),{declarations:`
      fn readNormalizationValue(row: u32, channel: u32) -> f32 {
        let scalar = row * ${r}u + channel;
        return source[sourceOffset + scalar] ${a?`+ residual[residualOffset + scalar]`:``};
      }
    `}),c}function F(e,t,n,r,i){let{kernel:a,stride:o,batchNorm:s,depthwise:c,direct:l,activation:u=`linear`,residual:d}=i,f=Math.ceil(n.side/o),p=c?1:n.channels,m=e.weight(s?`${t}.c.weight`:`${t}.weight`,[r,p,a,a],c||l?`raw`:`transpose`,s?`${t}.bn`:void 0),h=s?e.weight(`${t}.folded.bias`,[r],`batchnorm-bias`,`${t}.bn`):void 0,y=e.weightTensor(m),b=f**2*r;if(c){let i=e.allocate(t,b,`float32`);return e.kernel(t,{source:n.data,weights:y,...d&&{residual:d}},{destination:i},b,`
      let channel = index % ${r}u;
      let pixel = index / ${r}u;
      let anchorX = i32(pixel % ${f}u * ${o}u) - 1;
      let anchorY = i32(pixel / ${f}u * ${o}u) - 1;
      var value = weights[weightsOffset + ${h.offset}u + channel];
      for (var kernelY = 0; kernelY < 3; kernelY++) {
        let sourceY = anchorY + kernelY;
        if (sourceY < 0 || sourceY >= ${n.side}) { continue; }
        for (var kernelX = 0; kernelX < 3; kernelX++) {
          let sourceX = anchorX + kernelX;
          if (sourceX < 0 || sourceX >= ${n.side}) { continue; }
          let scalar = (u32(sourceY) * ${n.side}u + u32(sourceX)) * ${r}u + channel;
          value += source[sourceOffset + scalar] * weights[weightsOffset + ${m.offset}u + channel * 9u +
            u32(kernelY * 3 + kernelX)];
        }
      }
      ${d?`value += residual[residualOffset + index];`:``}
      destination[destinationOffset + index] = ${A(u)};
    `,{declarations:u===`gelu`?v:void 0}),{data:i,side:f,channels:r}}if(l){let i=e.allocate(`${t}-convolution`,b,`float32`);return e.kernel(`${t}-convolution`,{source:n.data,weights:y},{destination:i},b,g(`linear`),{declarations:_,constants:{INPUT_WIDTH:n.side,INPUT_HEIGHT:n.side,INPUT_CHANNELS:p,OUTPUT_WIDTH:f,OUTPUT_CHANNELS:r,KERNEL_SIZE:a,STRIDE:o,WEIGHT_START:m.offset,BIAS_START:h.offset}}),{data:j(e,t,i,r,void 0,u,d),side:f,channels:r}}let x=n.data;return a===3&&(x=e.allocate(`${t}-patches`,f**2*p*9,`float32`),e.kernel(`${t}-patches`,{source:n.data},{destination:x},x.length,`
      let kernelIndex = index % 9u;
      let channel = index / 9u % ${p}u;
      let pixel = index / ${p*9}u;
      let sourceX = i32(pixel % ${f}u * ${o}u + kernelIndex % 3u) - 1;
      let sourceY = i32(pixel / ${f}u * ${o}u + kernelIndex / 3u) - 1;
      var value = 0.0;
      if (sourceX >= 0 && sourceX < ${n.side} && sourceY >= 0 && sourceY < ${n.side}) {
        value = source[sourceOffset + (u32(sourceY) * ${n.side}u + u32(sourceX)) * ${p}u + channel];
      }
      destination[destinationOffset + index] = value;
    `)),{data:j(e,t,e.multiply(x,m,f**2,p*a**2,r),r,h,u,d),side:f,channels:r}}function I(e,t,n,r){let i=e.weight(`${t}.weight`,[n.channels,r,2,2]),a=e.weight(`${t}.bias`,[r]);return{data:e.multiply(n.data,i,n.side**2,n.channels,r*4),side:n.side*2,channels:r,bias:a}}function L(e,t){let{side:n,channels:r,bias:i}=e;return`
    ${v}
    fn readUpscaled(pixel: u32, channel: u32) -> f32 {
      let column = pixel % ${n}u;
      let row = pixel / ${n}u;
      let parent = row / 2u * ${n/2}u + column / 2u;
      let child = row % 2u * 2u + column % 2u;
      let value = features[featuresOffset + parent * ${r*4}u + channel * 4u + child]
        + weights[weightsOffset + ${i.offset}u + channel];
      return ${A(t)};
    }
  `}function R(e,t,n){let{side:r,channels:i}=n,a=e.weight(`${t}.weight`,[i]),o=e.weight(`${t}.bias`,[i]),s=e.allocate(t,r**2*i,`float32`);return e.kernel(t,{features:n.data,weights:e.weightTensor(a)},{destination:s},r**2,N(i,1e-6,a,o,`gelu`),{declarations:`
      ${L(n,`linear`)}
      fn readNormalizationValue(row: u32, channel: u32) -> f32 {
        return readUpscaled(row, channel);
      }
    `}),{data:s,side:r,channels:i}}var z=128;function B(e,t,n,r,i,a,o,s,c,l){let u=s/c,d=l?.side?o:Math.min(o,z),f=Math.ceil(o/d),p=a*c*(l?.count??1),m=e.allocate(t,p*u,`float32`),g=u+2,_=f>1?e.allocate(`${t}-softmax-partials`,p*f*g,`float32`):m,v=l!==void 0,y=l&&`
    let rowDistance = u32(abs(i32(queryRow % ${o}u / ${l.side}u) - i32(keyRow % ${o}u / ${l.side}u)));
    let columnDistance = u32(abs(i32(queryRow % ${l.side}u) - i32(keyRow % ${l.side}u)));
    score += weights[weightsOffset + ${l.bias.offset}u + head * ${o}u + rowDistance * ${l.side}u + columnDistance];
  `;if(e.kernel(`${t}-attention`,{query:n,...!v&&{key:r,value:i},...l&&{weights:e.weightTensor(l.bias)}},{result:_},p*f*64,`
    if (workgroupIndex >= ${p*f}u) { return; }
    let lane = localInvocationIndex;
    let queryHead = workgroupIndex / ${f}u;
    let partitionIndex = workgroupIndex % ${f}u;
    let head = queryHead % ${c}u;
    let queryRow = queryHead / ${c}u;
    let windowFirst = queryRow / ${a}u * ${o}u;
    let keyFirst = partitionIndex * ${d}u;
    let activeKeys = min(${d}u, ${o}u - keyFirst);
    let queryStart = queryOffset + queryRow * ${v?3*s:s}u + head * ${v?3*u:u}u;
    let queryScale = inverseSqrt(${u}.0);
    var laneMaximum = NEGATIVE_FLOAT_LIMIT;
    for (var sequence = lane; sequence < activeKeys; sequence += ATTENTION_LANES) {
      let keyRow = windowFirst + keyFirst + sequence;
      let keyStart = ${v?`queryOffset + keyRow * ${3*s}u + (head * 3u + 1u) * ${u}u`:`keyOffset + keyRow * ${s}u + head * ${u}u`};
      var score = 0.0;
      for (var channel = 0u; channel < ${u}u; channel++) {
        let scaledQuery = query[queryStart + channel] * queryScale;
        score += scaledQuery * ${v?`query`:`key`}[keyStart + channel];
      }
      ${y??``}
      scores[sequence] = score;
      laneMaximum = max(laneMaximum, score);
    }
    let total = softmax(lane, activeKeys, laneMaximum);
    // Workgroup storage keeps normalization ahead of the value products even when the backend
    // reassociates floating-point expressions. Other lanes consume these probabilities.
    for (var sequence = lane; sequence < activeKeys; sequence += ATTENTION_LANES) {
      scores[sequence] = scores[sequence] / total;
    }
    workgroupBarrier();
    if (lane < ${u}u) {
      var weighted = 0.0;
      for (var sequence = 0u; sequence < activeKeys; sequence++) {
        let valueRow = windowFirst + keyFirst + sequence;
        let valueIndex = ${v?`queryOffset + valueRow * ${3*s}u + (head * 3u + 2u) * ${u}u + lane`:`valueOffset + valueRow * ${s}u + head * ${u}u + lane`};
        weighted += scores[sequence] * ${v?`query`:`value`}[valueIndex];
      }
      result[resultOffset + workgroupIndex * ${f>1?g:u}u + lane] = weighted;
    }
    ${f>1?`if (lane == 0u) {
      result[resultOffset + workgroupIndex * ${g}u + ${u}u] = maxima[0];
      result[resultOffset + workgroupIndex * ${g}u + ${u+1}u] = total;
    }`:``}
  `,{declarations:h(d),workgroupSize:64}),f>1){let n=e.allocate(`${t}-partition-probabilities`,p*f,`float32`);e.kernel(`${t}-normalize-attention-partitions`,{partial:_},{probabilities:n},p,`
      let base = partialOffset + index * ${f*g}u;
      let probabilityBase = probabilitiesOffset + index * ${f}u;
      var maximum = -3.4028234663852886e38;
      for (var partitionIndex = 0u; partitionIndex < ${f}u; partitionIndex++) {
        maximum = max(maximum, partial[base + partitionIndex * ${g}u + ${u}u]);
      }
      var sum = 0.0;
      for (var partitionIndex = 0u; partitionIndex < ${f}u; partitionIndex++) {
        let row = base + partitionIndex * ${g}u;
        sum += getPartitionWeight(row, maximum);
      }
      for (var partitionIndex = 0u; partitionIndex < ${f}u; partitionIndex++) {
        let row = base + partitionIndex * ${g}u;
        probabilities[probabilityBase + partitionIndex] = getPartitionWeight(row, maximum) / sum;
      }
      `,{declarations:`
        fn getPartitionWeight(row: u32, maximum: f32) -> f32 {
          return partial[row + ${u+1}u] * exp(partial[row + ${u}u] - maximum);
        }
      `}),e.kernel(`${t}-merge-attention`,{partial:_,probabilities:n},{destination:m},m.length,`
      let channel = index % ${u}u;
      let head = index / ${u}u;
      let base = partialOffset + head * ${f*g}u;
      let probabilityBase = probabilitiesOffset + head * ${f}u;
      var weighted = 0.0;
      for (var partitionIndex = 0u; partitionIndex < ${f}u; partitionIndex++) {
        let row = base + partitionIndex * ${g}u;
        weighted += probabilities[probabilityBase + partitionIndex] * partial[row + channel];
      }
      destination[destinationOffset + index] = weighted;
      `)}return m}function V(e){let t=e.split(`.`);return t[0]===`image_encoder`?t[1]===`layers`?t.slice(0,3).join(`.`):t.slice(0,2).join(`.`):t[0]===`mask_decoder`&&t[1]===`transformer`?t[2]===`layers`?t.slice(0,4).join(`.`):`mask_decoder.transformer.final`:t[0]}var H=class{steps=[];scratch=[];constantWords=new Map;weights=new Map;weightGroups=new Map;weight(e,t,n=`raw`,r){let i=this.weights.get(e);if(i)return i;let a=V(e),o=this.weightGroups.get(a)??{name:`weights.${a}`,length:0,format:`float32`},s=t.reduce((e,t)=>e*t,1),c={name:e,shape:t,packing:n,batchNorm:r,group:a,offset:o.length,length:s};return o.length+=s,this.weightGroups.set(a,o),this.weights.set(e,c),c}weightTensor(e){return this.weightGroups.get(e.group)}allocate(e,t,n){let r={name:e,length:t,format:n};return this.scratch.push(r),r}kernel(e,t,n,r,i,a={}){this.steps.push({kind:`kernel`,name:e,reads:t,writes:n,count:r,body:i,...a})}uploadWords(e,t){return this.constantWords.set(e,t),this.allocate(e,t.length,`uint32`)}add(e,t,n){let r=this.allocate(e,t.length,`float32`);return this.steps.push({kind:`add`,name:e,input:t,residual:n,result:r}),r}multiply(e,t,n,r,i,a){let o=a??this.allocate(`${t.name}-matmul`,n*i,`float32`);return this.steps.push({kind:`multiply`,input:e,result:o,weight:t,rows:n,inner:r,columns:i}),o}reduce(e,t){let n=this.allocate(e,1,`uint32`);return this.steps.push({kind:`reduce`,name:e,input:t,result:n}),n}get estimatedCommandNodeCount(){return this.steps.reduce((e,t)=>e+(t.kind===`reduce`?4:t.kind===`multiply`?2:1),this.constantWords.size)}};function U(e,t,n){return{name:e,length:t,format:n}}function W(t,n,i,a){d(t,i.estimatedCommandNodeCount),e(t,n?.type===`webgpu`,`device must support WebGPU compute`);let{limits:o}=n;l(t,`device workgroup invocations`,256,o.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`),l(t,`device workgroup size X`,256,o.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),l(t,`device workgroup size Y`,16,o.maxComputeWorkgroupSizeY,`maxComputeWorkgroupSizeY`),l(t,`device workgroup storage bytes`,3072,o.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`);for(let e of[...i.scratch,...i.weightGroups.values()])l(t,`${e.name} byteLength`,e.length*4,o.maxBufferSize,`maxBufferSize`),s(n,t,e.name,e.length*4,`reduce configuration dimensions`);for(let[e,i]of Object.entries(a)){l(t,`${e} buffer byteLength`,i.buffer.byteLength,o.maxBufferSize,`maxBufferSize`);let a=r(i)*Uint32Array.BYTES_PER_ELEMENT;s(n,t,e,a+i.length*i.rowByteLength,`supply a smaller packed view`)}let c=o.maxComputeWorkgroupsPerDimension;for(let e of i.steps)if(e.kind===`kernel`){let n=Object.keys(e.reads).length+Object.keys(e.writes).length;l(t,`${e.name} storage binding count`,n,o.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),l(t,`${e.name} dispatch invocations`,e.count,4294967295),l(t,`${e.name} dispatch workgroups`,Math.ceil(e.count/(e.workgroupSize??64)),c**3,`maxComputeWorkgroupsPerDimension cubed`)}else e.kind===`multiply`?l(t,`${e.weight.name} MatMul tile count`,Math.ceil(e.rows/16)*Math.ceil(e.columns/16),c**3,`maxComputeWorkgroupsPerDimension cubed`):e.kind===`add`&&l(t,`${e.name} dispatch workgroups`,Math.ceil(e.result.length/256),c**3,`maxComputeWorkgroupsPerDimension cubed`)}function G(r,s,l,u,d){e(s,r.device===l,`graph.device must match the construction device`),c(s,r,Object.values(d)),f(r,s,d);let h=new Map(Object.entries(d)),g=[],_=e=>h.get(e.name);for(let e of u.scratch){let t=u.constantWords.get(e.name);if(t){let{parameters:n,nodes:i}=p(r,`${s}-${e.name}`,t);h.set(e.name,n),g.push(...i)}else h.set(e.name,n(r,`${s}-${e.name}`,e.format,e.length))}return[...g,...u.steps.flatMap(e=>{if(e.kind===`multiply`){let{weight:t,input:n,result:a,rows:o,inner:c,columns:l}=e,d=_(u.weightTensor(t)),f=r.createDataView(d.buffer,{format:`float32`,length:t.length,byteOffset:d.byteOffset+t.offset*4});return[...new i({id:`${s}-${e.result.name}-matmul`,left:_(n),right:f,output:_(a),m:o,k:c,n:l}).getCommandNodes(r)]}return e.kind===`reduce`?[...new o({id:`${s}-${e.name}`,operation:`max`,input:_(e.input),output:_(e.result)}).getCommandNodes(r)]:e.kind===`add`?[...new a({id:`${s}-${e.name}`,operation:`add`,input:_(e.input),inputB:_(e.residual),output:_(e.result)}).getCommandNodes(r)]:[t(r,{id:`${s}-${e.name}`,operation:`image-segment-anything`,bindings:[...Object.entries(e.reads).map(([e,t])=>m(e,_(t))),...Object.entries(e.writes).map(([e,t])=>m(e,_(t),!0))],invocationCount:e.count,body:e.body,declarations:e.declarations,constants:e.constants,workgroupSize:e.workgroupSize??64,guardIndex:e.workgroupSize===void 0})]})]}export{D as _,B as a,P as c,I as d,b as f,k as g,O as h,W as i,R as l,E as m,G as n,F as o,y as p,U as r,L as s,H as t,M as u};