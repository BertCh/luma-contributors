import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{_ as n}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as r,i,r as a,t as o}from"./neural-kernel-D38m0asm.js";import{p as s,r as c}from"./wgsl-common-BKrfDSni.js";import{i as l,n as u,r as d,t as f}from"./neural-gemm-wgsl-iCGShDUy.js";import{t as p}from"./neural-quantized-weights-Duw_2nKQ.js";var m=[`id`,`device`,`output`,`shape`,`input`,`weights`,`bias`,`activation`,`residual`];function h(e){return t(e,m)}var g=2147483647,_=2**23,v=Symbol(`depthwise-groups`);function y(e,t,r,i,a,o,s,c){let l=t===`Y`?`Height`:`Width`;n(e,`shape.input${l}`,r,1,c),n(e,`shape.kernel${l}`,i,1,c),n(e,`shape.stride${t}`,a,1,c),n(e,`shape.padding${t}`,o,0,c),n(e,`shape.dilation${t}`,s,1,c);let u=r+2*o;n(e,`shape.input${l} with padding`,u,1,c);let d=(i-1)*s+1;return n(e,`shape.kernel${l} with dilation`,d,1,u),1+Math.floor((u-d)/a)}function b(n,r,i){e(n,!!r,`shape must supply spatial dimensions`);let{inputHeight:a,inputWidth:o,kernelHeight:s,kernelWidth:c,strideY:l=1,strideX:u=1,paddingY:d=0,paddingX:f=0,dilationY:p=1,dilationX:m=1}=t(r,[`inputHeight`,`inputWidth`,`kernelHeight`,`kernelWidth`,`strideY`,`strideX`,`paddingY`,`paddingX`,`dilationY`,`dilationX`]);return{inputHeight:a,inputWidth:o,kernelHeight:s,kernelWidth:c,strideY:l,strideX:u,paddingY:d,paddingX:f,dilationY:p,dilationX:m,outputHeight:y(n,`Y`,a,s,l,d,p,i),outputWidth:y(n,`X`,o,c,u,f,m,i)}}function x(e){let{outputHeight:t,outputWidth:n}=b(`neural-convolution`,e,g);return{outputHeight:t,outputWidth:n}}function S(i,a,s,c=!1){e(i,!!a,`shape must supply batch, channel and spatial dimensions`);let{batchSize:l,inputChannels:u,outputChannels:d}=t(a,[`batchSize`,`inputChannels`,`outputChannels`]),f=s===v?u:s;n(i,`shape.batchSize`,l,1,o),n(i,`shape.inputChannels`,u,1,o),n(i,`shape.outputChannels`,d,1,o),n(i,`groups`,f,1,u),e(i,u%f===0&&d%f===0,`groups must divide shape.inputChannels and shape.outputChannels`);let p=b(i,a,c?_:g),{inputHeight:m,inputWidth:h,kernelHeight:y,kernelWidth:x,outputHeight:S,outputWidth:C}=p,w=u/f,T=d/f,E=r(i,`kernel area`,y,x),D=r(i,`output spatial area`,S,C),O=r(i,`output.values element count`,l,d,D),k=r(i,`input element count`,l,u,m,h),A=r(i,`weights row width`,w,E);return r(i,`weights element count`,d,A),{batchSize:l,inputChannels:u,outputChannels:d,...p,groupCount:f,kernelArea:E,outputArea:D,inputChannelsPerGroup:w,outputChannelsPerGroup:T,inputLength:k,outputLength:O,inner:A}}var C=256;function w(e,t,n,a){let{batchSize:m,inputChannels:h,outputChannels:g,inputHeight:_,inputWidth:v,kernelWidth:y,strideY:b,strideX:x,paddingY:S,paddingX:w,dilationY:T,dilationX:E,outputWidth:D,groupCount:O,kernelArea:k,outputArea:A,inputChannelsPerGroup:j,outputChannelsPerGroup:M,inputLength:N,outputLength:P,inner:F}=n,{device:I,input:L,weights:R,bias:z,residual:B,activation:V=`identity`}=t,H=p(e,R,g,F,!!I?.features.has(`shader-f16`)),U=[i(e,`input`,L,`float32`,N),H.binding];z!==void 0&&U.push(i(e,`bias`,z,`float32`,g)),B!==void 0&&U.push(i(e,`residual`,B,`float32`,P));let W=typeof a==`object`?a:void 0;if(W){let t=r(e,`modulation element count`,m,W.offsetGroups,k,A);U.push(i(e,`offsets`,W.offsets,`float32`,r(e,`offsets element count`,t,2))),W.modulation!==void 0&&U.push(i(e,`modulation`,W.modulation,`float32`,t))}let G=`
${d(e,V)}
${H.declarations}
fn tap(plane: u32, row: i32, column: i32) -> f32 {
  if (row < 0 || column < 0 || row >= ${_}i || column >= ${v}i) { return 0.0; }
  return input[inputOffset + (plane * ${_}u + u32(row)) * ${v}u + u32(column)];
}
${W?s+c+`struct DeformableTap { value: f32, invalid: u32 }`:``}
fn sampleInput(batch: u32, inputChannel: u32, kernelTap: u32, pixel: u32) -> ${W?`DeformableTap`:`f32`} {
  let baseRow = i32((pixel / ${D}u) * ${b}u + (kernelTap / ${y}u) * ${T}u) - ${S}i;
  let baseColumn = i32((pixel % ${D}u) * ${x}u + (kernelTap % ${y}u) * ${E}u) - ${w}i;
  let plane = batch * ${h}u + inputChannel;
  ${W?`
  let offsetGroup = inputChannel / ${h/W.offsetGroups}u;
  let offsetBase = (batch * ${W.offsetGroups}u + offsetGroup) * ${k}u + kernelTap;
  let offsetIndex = offsetBase * 2u * ${A}u + pixel;
  let rowOffset = offsets[offsetsOffset + offsetIndex];
  let columnOffset = offsets[offsetsOffset + offsetIndex + ${A}u];
  if (!isFiniteValue(rowOffset) || !isFiniteValue(columnOffset)) { return DeformableTap(0.0, 1u); }
  // Base indices and padded extents are at most 2^23. Larger displacements cannot intersect
  // the input. The bound also keeps the integer addition and one-pixel neighbour in range.
  if (abs(rowOffset) > 16777216.0 || abs(columnOffset) > 16777216.0) { return DeformableTap(0.0, 0u); }
  let integerRow = trunc(rowOffset);
  let integerColumn = trunc(columnOffset);
  let row = baseRow + i32(integerRow);
  let column = baseColumn + i32(integerColumn);
  let rowFraction = rowOffset - integerRow;
  let columnFraction = columnOffset - integerColumn;
  let nextRow = row + select(1, -1, rowFraction < 0.0);
  let nextColumn = column + select(1, -1, columnFraction < 0.0);
  if (row < -1 || column < -1 || row > ${_}i || column > ${v}i) { return DeformableTap(0.0, 0u); }
  let upper = mix(tap(plane, row, column), tap(plane, row, nextColumn), abs(columnFraction));
  let lower = mix(tap(plane, nextRow, column), tap(plane, nextRow, nextColumn), abs(columnFraction));
  return DeformableTap(mix(upper, lower, abs(rowFraction))${W.modulation?` * modulation[modulationOffset + offsetBase * ${A}u + pixel]`:``}, 0u);`:`return tap(plane, baseRow, baseColumn);`}
}
`,K={bindings:U,modules:H.modules};if(a===`depthwise`){let e=k>C,t=C*64,n=Math.ceil(k/t),r=Math.min(P,Math.floor(o/64)),i=1+Math.floor(Math.log2(n)),a=l(!!z,!!B,`accumulator`,`outputChannel`,`outputIndex`);return{...K,declarations:e?`${G}
var<workgroup> laneSums: array<f32, 64>;
`:G,invocationCount:e?r*64:P,workgroupStorageBytes:e?256:0,guardIndex:!e,variant:e?`tree-reduced-depthwise`:`direct-depthwise`,body:`
  ${e?`let lane = localInvocationIndex;
  for (var outputIndex = workgroupIndex; outputIndex < ${P}u; outputIndex += ${r}u) {`:`let outputIndex = index;`}
  let pixel = outputIndex % ${A}u;
  let outputChannel = (outputIndex / ${A}u) % ${g}u;
  let batch = outputIndex / ${A*g}u;
  let inputChannel = outputChannel / ${M}u;
  ${e?`
  // Each lane streams bounded dot products into a binary tree. The bits in the
  // number of completed rounds mark the occupied subtree levels.
  var subtrees: array<f32, ${i}>;
  for (var roundIndex = 0u; roundIndex < ${n}u; roundIndex++) {
    let first = roundIndex * ${t}u;
    let end = first + min(${t}u, ${k}u - first);
    var partial = 0.0;
    for (var kernelTap = first + lane; kernelTap < end; kernelTap += 64u) {
      partial += loadWeight(outputChannel, kernelTap) * sampleInput(batch, inputChannel, kernelTap, pixel);
    }
    var level = 0u;
    for (var pending = roundIndex; (pending & 1u) != 0u; pending >>= 1u) {
      partial = subtrees[level] + partial;
      level++;
    }
    subtrees[level] = partial;
  }
  var laneSum = 0.0;
  for (var level = 0u; level < ${i}u; level++) {
    if ((${n}u & (1u << level)) != 0u) { laneSum = subtrees[level] + laneSum; }
  }
  laneSums[lane] = laneSum;
  workgroupBarrier();
  for (var distance = 32u; distance > 0u; distance >>= 1u) {
    if (lane < distance) { laneSums[lane] += laneSums[lane + distance]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let accumulator = laneSums[0];
    ${a}
  }
  if (${P}u - outputIndex <= ${r}u) { break; }
  workgroupBarrier();
  }`:`
  var accumulator = 0.0;
  for (var kernelTap = 0u; kernelTap < ${k}u; kernelTap++) {
    accumulator += loadWeight(outputChannel, kernelTap) * sampleInput(batch, inputChannel, kernelTap, pixel);
  }
  ${a}`}
`}}let q=u(M,A,I?.limits.maxComputeWorkgroupStorageSize??0,!!W);return{...K,...f({rows:M,columns:A,inner:F,matrices:m*O},q,`
${G}
fn loadLeft(matrix: u32, row: u32, channel: u32) -> f32 {
  return loadWeight((matrix % ${O}u) * ${M}u + row, channel);
}
fn loadRight(matrix: u32, channel: u32, column: u32) -> ${W?`DeformableTap`:`f32`} {
  let inputChannel = (matrix % ${O}u) * ${j}u + channel / ${k}u;
  return sampleInput(matrix / ${O}u, inputChannel, channel % ${k}u, column);
}
fn storeResult(matrix: u32, row: u32, column: u32, accumulator: f32${W?`, invalid: u32`:``}) {
  let outputChannel = (matrix % ${O}u) * ${M}u + row;
  let destination = ((matrix / ${O}u) * ${g}u + outputChannel) * ${A}u + column;
  ${W?`if (invalid != 0u) {
    values[valuesOffset + destination] = getNaN();
    return;
  }`:``}
  ${l(!!z,!!B,`accumulator`,`outputChannel`,`destination`)}
}
`,!!W)}}var T=class extends a{constructor(e){let n=h(e),{groups:r=1}=t(e,[`groups`]),i=n.id??`neural-convolution`,a=S(i,n.shape,r);super(i,n.device,n.output,a.outputLength,w(i,n,a,`implicit-gemm`))}};export{x as a,h as i,w as n,S as o,v as r,T as t};