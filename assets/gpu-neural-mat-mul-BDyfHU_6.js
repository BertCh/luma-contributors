import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-matmul-BAxBjl_e.js";import{n}from"./construction-snapshot-DoJVhTks.js";import{_ as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{i,n as a,r as o,t as s}from"./neural-gemm-wgsl-iCGShDUy.js";import{a as c,i as l,r as u,t as d}from"./neural-kernel-D38m0asm.js";import{t as f}from"./neural-quantized-weights-Duw_2nKQ.js";var p=class extends u{constructor(u){let{device:p,output:m,rowCount:h,innerWidth:g,columnCount:_,left:v,right:y,transposeRight:b=!1,bias:x,residual:S,activation:C=`identity`,id:w=`neural-mat-mul`}=n(u,[`id`,`device`,`output`,`rowCount`,`innerWidth`,`columnCount`,`left`,`right`,`transposeRight`,`bias`,`residual`,`activation`]);r(w,`rowCount`,h,1,d),r(w,`innerWidth`,g,1,d),r(w,`columnCount`,_,1,d),e(w,typeof b==`boolean`,`transposeRight must be boolean`);let T=c(w,`output.values element count`,h,_),E=l(w,`left`,v,`float32`,c(w,`left element count`,h,g));c(w,`right element count`,g,_);let D=f(w,y,b?_:g,b?g:_,!!p?.features.has(`shader-f16`),`right`,b),O=D.floatValues,k=o(w,C),A=[E,D.binding];if(x!==void 0&&A.push(l(w,`bias`,x,`float32`,_)),S!==void 0&&A.push(l(w,`residual`,S,`float32`,T)),O&&!b&&x===void 0&&S===void 0&&C===`identity`){super(w,p,m,T,{bindings:A,invocationCount:Math.ceil(h/16)*Math.ceil(_/16)*256,workgroupSize:[16,16],workgroupStorageBytes:2048,createProducer:e=>new t({id:`${w}-compute`,left:v,right:O,output:e,m:h,k:g,n:_})});return}let j=a(h,_,p?.limits.maxComputeWorkgroupStorageSize??0);super(w,p,m,T,{bindings:A,modules:D.modules,...s({rows:h,columns:_,inner:g,matrices:1},j,`
${k}
${D.declarations}
fn loadLeft(matrix: u32, row: u32, channel: u32) -> f32 {
  return left[leftOffset + row * ${g}u + channel];
}
fn loadRight(matrix: u32, channel: u32, column: u32) -> f32 {
  return loadWeight(${b?`column, channel`:`channel, column`});
}
fn storeResult(matrix: u32, row: u32, column: u32, accumulator: f32) {
  let destination = row * ${_}u + column;
  ${i(!!x,!!S,`accumulator`,`column`,`destination`)}
}
`)})}};export{p as t};