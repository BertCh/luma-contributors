import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,n as r,o as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,N as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as p,m,s as h,t as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as _,n as v}from"./raster-grid-metadata-DO6MhI3g.js";var y=`GPURasterWaveletTransform`;function b(e,t){let{maxComputeInvocationsPerWorkgroup:n,maxComputeWorkgroupSizeX:r}=e.device.limits,i=Math.min(p(t),n,r);return 2**Math.floor(Math.log2(i))}function x(e,t,n){m(e,{id:t,operation:t,bindings:[],invocationCount:n,workgroupSize:b(e,n)})}function S(e,t){return t===`column`?{width:e.width,height:Math.ceil(e.height/2)}:{width:Math.ceil(e.width/2),height:e.height}}var C=`
override PAIR_GRID_WIDTH: u32;
override AXIS_LENGTH: u32;
override ROW_STRIDE: u32;
override VERTICAL: u32;

fn predictAverage(left: i32, right: i32) -> i32 {
  return (left >> 1u) + (right >> 1u) + (((left & 1i) + (right & 1i)) >> 1u);
}

fn updateAverage(left: i32, right: i32) -> i32 {
  return (left >> 2u) + (right >> 2u) + (((left & 3i) + (right & 3i) + 2i) >> 2u);
}

fn checkedAdd(left: i32, right: i32) -> i32 {
  let sum = bitcast<i32>(bitcast<u32>(left) + bitcast<u32>(right));
  if (((left ^ sum) & (right ^ sum)) < 0i) {
    atomicOr(&arithmeticOverflow[arithmeticOverflowOffset], 1u);
  }
  return sum;
}

fn checkedSubtract(left: i32, right: i32) -> i32 {
  let difference = bitcast<i32>(bitcast<u32>(left) - bitcast<u32>(right));
  if (((left ^ right) & (left ^ difference)) < 0i) {
    atomicOr(&arithmeticOverflow[arithmeticOverflowOffset], 1u);
  }
  return difference;
}

fn readLine(base: u32, stride: u32, position: u32) -> i32 {
  return sourceValues[sourceValuesOffset + base + position * stride];
}

fn writeLine(base: u32, stride: u32, position: u32, value: i32) {
  destinationValues[destinationValuesOffset + base + position * stride] = value;
}
`,w=`
fn getDetail(base: u32, stride: u32, pair: u32, lowLength: u32) -> i32 {
  let left = readLine(base, stride, 2u * pair);
  let right = readLine(base, stride, 2u * min(pair + 1u, lowLength - 1u));
  let odd = readLine(base, stride, 2u * pair + 1u);
  return checkedSubtract(odd, predictAverage(left, right));
}

fn liftPair(base: u32, stride: u32, pair: u32, lowLength: u32, highLength: u32) {
  let even = readLine(base, stride, 2u * pair);
  let rightDetail = getDetail(base, stride, min(pair, highLength - 1u), lowLength);
  var leftDetail = rightDetail;
  if (pair > 0u && pair < highLength) {
    leftDetail = getDetail(base, stride, pair - 1u, lowLength);
  }
  writeLine(base, stride, pair, checkedAdd(even, updateAverage(leftDetail, rightDetail)));
  if (pair < highLength) {
    writeLine(base, stride, lowLength + pair, rightDetail);
  }
}
`,T=`
fn getEven(base: u32, stride: u32, pair: u32, lowLength: u32, highLength: u32) -> i32 {
  let approximation = readLine(base, stride, pair);
  let leftPair = max(pair, 1u) - 1u;
  let rightPair = min(pair, highLength - 1u);
  let leftDetail = readLine(base, stride, lowLength + leftPair);
  let rightDetail = readLine(base, stride, lowLength + rightPair);
  return checkedSubtract(approximation, updateAverage(leftDetail, rightDetail));
}

fn liftPair(base: u32, stride: u32, pair: u32, lowLength: u32, highLength: u32) {
  let even = getEven(base, stride, pair, lowLength, highLength);
  writeLine(base, stride, 2u * pair, even);
  if (pair < highLength) {
    let rightPair = min(pair + 1u, lowLength - 1u);
    let rightEven = getEven(base, stride, rightPair, lowLength, highLength);
    let detail = readLine(base, stride, lowLength + pair);
    writeLine(base, stride, 2u * pair + 1u, checkedAdd(detail, predictAverage(even, rightEven)));
  }
}
`;function E(e,t){let{id:n,operation:r=y,shape:i,rowStride:a,axis:o,direction:s,source:c,destination:l,overflow:u}=t,d=o===`column`,{width:f,height:p}=S(i,o),m=f*p;return h(e,{id:n,operation:r,variant:`${s}-${o}`,bindings:[{name:`sourceValues`,view:c,type:`i32`,access:`read`},{name:`destinationValues`,view:l,type:`i32`,access:`read_write`},{name:`arithmeticOverflow`,view:u,type:`atomic<u32>`,access:`read_write`}],invocationCount:m,workgroupSize:b(e,m),constants:{PAIR_GRID_WIDTH:f,AXIS_LENGTH:d?i.height:i.width,ROW_STRIDE:a,VERTICAL:Number(d)},declarations:C+(s===`forward`?w:T),body:`let column = index % PAIR_GRID_WIDTH;
  let row = index / PAIR_GRID_WIDTH;
  let isVertical = VERTICAL != 0u;
  let base = select(row * ROW_STRIDE, column, isVertical);
  let stride = select(1u, ROW_STRIDE, isVertical);
  if (AXIS_LENGTH == 1u) {
    writeLine(base, stride, 0u, readLine(base, stride, 0u));
    return;
  }
  let pair = select(column, row, isVertical);
  let highLength = AXIS_LENGTH / 2u;
  liftPair(base, stride, pair, AXIS_LENGTH - highLength, highLength);`})}function D(e,t,n,r,i,a,o=y){return h(e,{id:t,operation:o,variant:`copy-rectangle`,bindings:[{name:`sourceValues`,view:n,type:`i32`,access:`read`},{name:`destinationValues`,view:r,type:`i32`,access:`read_write`}],invocationCount:r.length,workgroupSize:b(e,r.length),constants:{SOURCE_STRIDE:i,DESTINATION_STRIDE:a},declarations:`override SOURCE_STRIDE: u32;
override DESTINATION_STRIDE: u32;`,body:`let sourceIndex = (index / DESTINATION_STRIDE) * SOURCE_STRIDE + index % DESTINATION_STRIDE;
  destinationValues[destinationValuesOffset + index] = sourceValues[sourceValuesOffset + sourceIndex];`})}function O(e,t,n,r,i,a=y){let o=[{name:`arithmeticOverflow`,view:n,type:`u32`,access:`read`},{name:`outputComplete`,view:r.complete,type:`u32`,access:`read_write`},{name:`outputOverflow`,view:r.overflow,type:`u32`,access:`read_write`}];return i&&o.push({name:`inputComplete`,view:i.complete,type:`u32`,access:`read`},{name:`inputOverflow`,view:i.overflow,type:`u32`,access:`read`}),h(e,{id:t,operation:a,variant:`publish-status`,bindings:o,invocationCount:1,body:`let hasOverflow = arithmeticOverflow[arithmeticOverflowOffset] != 0u${i?` || inputOverflow[inputOverflowOffset] != 0u`:``};
  let isComplete = !hasOverflow${i?` && inputComplete[inputCompleteOffset] == 1u`:``};
  outputOverflow[outputOverflowOffset] = select(0u, 1u, hasOverflow);
  outputComplete[outputCompleteOffset] = select(0u, 1u, isComplete);`})}var k=`raster-wavelet-transform`;function A(e,t){return N(k,j(k,e),t)}function j(e,n){t(e,typeof n==`object`&&!!n,`grid must be a raster metadata object`);let i=r(n,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);return t(e,Array.isArray(i.affine)&&i.affine.length===6,`grid.affine must be an array of six finite coefficients`),t(e,i.levelZeroOrigin===void 0||Array.isArray(i.levelZeroOrigin),`grid.levelZeroOrigin must contain two finite coordinates or be omitted`),v(i)}function M(e,n,r){let[i,a,,o,s]=r,c=i*s-a*o;t(e,Number.isFinite(c)&&c!==0,`${n} must be invertible with a finite, nonzero determinant`)}function N(n,r,i){let a=_(n,r);M(n,`grid.affine`,r.affine),e(n,`grid.pixelInterpretation`,r.pixelInterpretation,[`area`,`point`]),r.level!==void 0&&l(n,`grid.level`,r.level,0,2**53-1);let{levelZeroOrigin:o}=r;t(n,o===void 0||o.length===2&&o.every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates or be omitted`);let s=Math.ceil(Math.log2(Math.max(r.width,r.height)));l(n,`levelCount`,i,0,s);let c=Array.from({length:i+1},(e,t)=>Object.freeze({level:t,width:Math.ceil(r.width/2**t),height:Math.ceil(r.height/2**t)}));return Object.freeze({rowStride:r.width,length:a,levels:Object.freeze(c)})}function P(e,n,r){if(r.level===0)return n;let i=2**r.level,[a,o,s,c,u,d]=n.affine,f=n.pixelInterpretation===`area`?(1-i)/2:0,p=Object.freeze([i*a,i*o,s+f*a+f*o,i*c,i*u,d+f*c+f*u]);t(e,p.every(Number.isFinite),`reconstructionGrid.affine must contain six finite coefficients`),M(e,`reconstructionGrid.affine`,p);let m=(n.level??0)+r.level;return l(e,`reconstructionGrid.level`,m,0,2**53-1),Object.freeze({...n,width:r.width,height:r.height,level:m,affine:p})}var F=[`complete`,`overflow`];function I(e,n,a){t(e,a&&typeof a==`object`,`${n} must supply complete and overflow`);for(let r=a;r!==null&&!i(r);r=Object.getPrototypeOf(r))for(let i of Reflect.ownKeys(r))(r===a||i!==`constructor`||typeof Object.getOwnPropertyDescriptor(r,i)?.value!=`function`)&&t(e,i===`complete`||i===`overflow`,`${n}.${String(i)} is unsupported; expected complete and overflow`);let o=r(a,F);for(let t of F){let r=`${n}.${t}`;u(o[t],[`uint32`],`${e} ${r}`,e),c(e,r,o[t],1)}return o}function L(n,i){t(n,typeof i==`object`&&!!i,`input must be a sint32 raster band object`);let a=r(i,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(n,`input.format`,a.format,[`sint32`]),t(n,a.storage!==null&&typeof a.storage==`object`,`input.storage must be a buffer storage object`);let o=r(a.storage,[`kind`,`values`]);return e(n,`input.storage.kind`,o.kind,[`buffer`]),t(n,a.validity===void 0,`input.validity must be omitted for a dense band`),t(n,a.noDataValue===void 0,`input.noDataValue must be omitted for a dense band`),t(n,a.scale===void 0||a.scale===1,`input.scale must be 1 or omitted`),t(n,a.offset===void 0||a.offset===0,`input.offset must be 0 or omitted`),o.values}function R(e,n,i,a,s,l,d){t(e,typeof s==`object`&&!!s,`output must be an object with values and status`);let{values:p,status:m}=r(s,[`values`,`status`]);u(n,[`sint32`],`${e} ${i}`,e),c(e,i,n,l),u(p,[`sint32`],`${e} output.values`,e),c(e,`output.values`,p,d);let h=a===void 0?void 0:I(e,`inputStatus`,a),g=I(e,`output.status`,m),_={"output.values":p,"output.status.complete":g.complete,"output.status.overflow":g.overflow};return f(e,_,{[i]:n,"inputStatus.complete":h?.complete,"inputStatus.overflow":h?.overflow}),o(e,_,{separateDispatches:!0}),o(e,{"output.status.complete":g.complete,"output.status.overflow":g.overflow},{strictAlignedBindings:!0}),{source:n,destination:p,inputStatus:h,outputStatus:g}}var z=class{id;layout;estimatedCommandNodeCount;reconstructionGrid;direction;levelCount;reconstructionLevel;source;destination;inputStatus;outputStatus;constructor(n){t(k,typeof n==`object`&&!!n,`props must be a wavelet transform configuration object`);let i=r(n,[`id`,`grid`,`input`,`inputStatus`,`direction`,`levelCount`,`reconstructionLevel`,`output`]),a=i.id??`raster-wavelet-transform`,{direction:o,levelCount:s}=i;e(a,`direction`,o,[`forward`,`inverse`]),t(a,o===`inverse`||i.reconstructionLevel===void 0,`reconstructionLevel must be omitted for forward transforms`);let c=j(a,i.grid),u=N(a,c,s),f=i.reconstructionLevel===void 0?0:i.reconstructionLevel;l(a,`reconstructionLevel`,f,0,s);let p=u.levels[f];o===`inverse`&&(this.reconstructionGrid=P(a,c,p));let{source:m,destination:h,inputStatus:g,outputStatus:_}=R(a,L(a,i.input),`input.storage.values`,i.inputStatus,i.output,u.length,p.width*p.height),v=2+Number(o===`inverse`||s===0)+2*(s-f);d(a,v),this.id=a,this.layout=u,this.estimatedCommandNodeCount=v,this.direction=o,this.levelCount=s,this.reconstructionLevel=f,this.source=m,this.destination=h,this.inputStatus=g,this.outputStatus=_}getCommandNodes(e){let{id:t,layout:r,direction:i,levelCount:o,reconstructionLevel:c,source:u,destination:d,inputStatus:f,outputStatus:p}=this,m=i===`inverse`,h=o-c,_=r.levels[c].width;a(e,t,{"input.storage.values":u,"inputStatus.complete":f?.complete,"inputStatus.overflow":f?.overflow,"output.values":d,"output.status.complete":p.complete,"output.status.overflow":p.overflow});let v=Int32Array.BYTES_PER_ELEMENT,y=h>0?d.length:1,b=y*v;if(s(e.device,t,`wavelet scratch`,b,`reduce the raster dimensions`),l(t,`wavelet scratch byteLength`,b,v,e.device.limits.maxBufferSize),l(t,`status storage bindings`,f?5:3,1,e.device.limits.maxStorageBuffersPerShaderStage),m||o===0)x(e,t,d.length);else{let n=S(r.levels[0],`column`),i=S(r.levels[0],`row`);x(e,t,Math.max(n.width*n.height,i.width*i.height))}let C=n(e,`${t}-arithmetic-overflow`,`uint32`,1),w=[g(e,{id:`${t}-clear-overflow`,operation:`GPURasterWaveletTransform`,view:C,type:`u32`,value:`0u`})];if((m||o===0)&&w.push(D(e,`${t}-copy-rectangle`,u,d,r.rowStride,_)),h>0){let a=n(e,`${t}-scratch`,`sint32`,y),s=m?`row`:`column`,c=m?`column`:`row`;for(let n=0;n<h;n++){let l=m?o-1-n:n,f=r.levels[l];w.push(E(e,{id:`${t}-level-${l+1}-${s}`,shape:f,rowStride:_,axis:s,direction:i,source:!m&&n===0?u:d,destination:a,overflow:C}),E(e,{id:`${t}-level-${l+1}-${c}`,shape:f,rowStride:_,axis:c,direction:i,source:a,destination:d,overflow:C}))}}return w.push(O(e,`${t}-publish-status`,C,p,f)),w}};export{A as a,O as c,j as i,x as l,R as n,E as o,N as r,D as s,z as t};