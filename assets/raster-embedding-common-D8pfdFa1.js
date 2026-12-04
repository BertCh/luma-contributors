import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,j as n,u as r}from"./gpu-contributor-utils-OuVhDNj4.js";var i=1024,a=4294967295,o=-128,s=4294967295;function c(n,r,i,a=128,o=!0){t(n,`pixelCount`,r),t(n,`dimensions`,i,1,a),e(n,!o||r*i<=4294967295,`pixelCount times dimensions must stay below 2^32`)}function l(t,i,a,o,s,c){for(let o of r(a))n(o,[`float32`],`${t} ${i}`),e(t,o.length%s===0,`${i} chunks must hold complete pixel vectors`);if(e(t,a.length===o*s,`${i} must hold pixelCount times dimensions entries`),c){for(let e of r(c))n(e,[`uint32`],`${t} ${i} mask`);e(t,c.length===o,`${i} mask must hold pixelCount entries`)}}function u(t,i,a,o,s){for(let e of r(a))n(e,[`uint32`],`${t} ${i}`);e(t,a.length===Math.ceil(o*s/4),`${i} must hold ceil(pixelCount times dimensions / 4) words`)}function d(e){return`
fn readEmbeddingByte(element: u32) -> i32 {
  let word = ${e}[${e}Offset + (element >> 2u)];
  // extractBits on an i32 sign-extends the selected byte.
  return extractBits(bitcast<i32>(word), (element & 3u) * 8u, 8u);
}
fn getEmbeddingValue(byte: i32) -> f32 {
  let scaled = f32(byte) / 127.5;
  return select(scaled * scaled, -(scaled * scaled), byte < 0);
}`}function f(e,t,n,r){return{dimensions:n,rowCount:t,chunks:[{values:e,rowCount:t,rowStride:n,byteOffset:e.byteOffset,sourceRowOffset:0,validity:r}]}}export{f as a,c,s as i,l,a as n,d as o,o as r,u as s,i as t};