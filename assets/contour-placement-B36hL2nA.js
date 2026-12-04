import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t}from"./raster-band-utils-CSuUYOxG.js";var n=1073741824;function r(t,n){e(t,n.affine.length===6&&n.affine.every(Number.isFinite),`grid.affine must contain six finite values`);let[r,i,,a,o]=n.affine,s=[r,i,a,o].map(Math.fround);e(t,s.every(Number.isFinite),`grid.affine axes must be finite in float32`);let[c,l,u,d]=s,f=c*d-l*u,p=r*o-i*a;return e(t,p!==0&&f!==0,`grid.affine must be invertible before and after float32 conversion (nonzero determinant)`),e(t,Math.sign(p)===Math.sign(f),`grid.affine determinant must keep its sign after float32 conversion`),{determinant:p,packedDeterminant:f}}function i(n,i,o,s,c){let[l,u,d,f,p,m]=s.affine,{determinant:h,packedDeterminant:g}=r(n,s),[_,v]=t(n,c),y=d-_,b=m-v,x=s.pixelInterpretation===`area`?.5:0,S=c?a((u*b-p*y)/h,s.width):0,C=c?a((f*y-l*b)/h,s.height):0,w=Math.fround(y+S*l+C*u),T=Math.fround(b+S*f+C*p);e(n,Number.isFinite(w)&&Number.isFinite(T),`grid.affine sample anchor relative to localOrigin must be finite in float32`),i[o]=w,i[o+1]=T,i[o+2]=l,i[o+3]=u,i[o+4]=f,i[o+5]=p,i[o+6]=S,i[o+7]=C,i[o+8]=x,i[o+9]=Number(g<0)}function a(e,t){return Math.fround(Math.round(Math.max(0,Math.min(t-1,n,e))))}function o(e){return`
fn getContourColumnAnchor() -> i32 {
  return i32(params[paramsOffset + ${e+6}u]);
}

fn getContourRowAnchor() -> i32 {
  return i32(params[paramsOffset + ${e+7}u]);
}

fn isContourReflected() -> bool {
  return params[paramsOffset + ${e+9}u] != 0.0;
}

fn getWorldPosition(column: f32, row: f32) -> vec2<f32> {
  let sampleShift = params[paramsOffset + ${e+8}u];
  let shiftedColumn = column + sampleShift;
  let shiftedRow = row + sampleShift;
  let x = params[paramsOffset + ${e}u] +
    shiftedColumn * params[paramsOffset + ${e+2}u] +
    shiftedRow * params[paramsOffset + ${e+3}u];
  let y = params[paramsOffset + ${e+1}u] +
    shiftedRow * params[paramsOffset + ${e+5}u] +
    shiftedColumn * params[paramsOffset + ${e+4}u];
  return vec2<f32>(x, y);
}`}export{o as n,i as r,r as t};