import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./construction-snapshot-DoJVhTks.js";import{N as n,T as r,_ as i,j as a,x as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as s,t as c}from"./philox-random-CF1QEW4n.js";import{s as l,t as u}from"./raster-kernel-utils-DFXVd3el.js";var d=1e-7;function f(e={}){let t=`spectral-unmixing-parameters`,n=e.seed??0,r=e.tolerance??1e-5;i(t,`seed`,n,0,4294967295),o(t,`tolerance`,r,d,1);let a=new Uint32Array(2);return a[0]=n,new Float32Array(a.buffer)[1]=r,a}var p=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`];function m(n,r){return e(n,typeof r==`object`&&!!r,`output.status must contain four uint32 scalar views`),t(n,r,p)}function h(t,i,o,s,c=[],u){let d=i.cellCount*i.bandCount,f=[[`values`,i.values,`float32`,d],[`parameters`,i.parameters,`uint32`,2],...c];i.mask!==void 0&&f.push([`mask`,i.mask,`uint32`,d]);let m=[...o];if(u)for(let e of p)m.push([`output.status.${e}`,u[e],`uint32`,1,!0]);let h=[...f,...m];r(t,Object.fromEntries(h.map(([e,t])=>[e,t])),Object.fromEntries(h.map(([e,,t])=>[e,{required:!0,viewType:`data`,formats:[t]}])));for(let[r,i,o,s,c]of h)e(t,i!=null,`${r} must be a ${o} graph view`),a(i,[o],`${t} ${r}`,t),c?n(t,r,i,s):e(t,i.length>=s,`${r} must hold at least ${s} entries`);l(t,f.flatMap(([,e])=>e?[e]:[]),m.flatMap(([,e])=>e?[e]:[]),s)}var g=`
fn readTolerance() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 1u]);
}
fn validTolerance(tolerance: f32) -> bool {
  return finite(tolerance) && tolerance >= ${d} && tolerance <= 1.0;
}`,_=`
${s}
fn spectralRandomWord(entry: u32, phase: u32) -> u32 {
  return philox4x32(
    vec4<u32>(entry, 0u, phase, ${c.fittingMinibatchOrder.id}u),
    vec2<u32>(parameters[parametersOffset], 0x52533130u)
  ).x;
}`;function v(e,t,n,r){return`
const CELL_COUNT: u32 = ${e}u;
const BAND_COUNT: u32 = ${t}u;
${u}
fn readSpectrum(cell: u32, band: u32) -> f32 {
  return values[valuesOffset + cell * BAND_COUNT + band];
}
fn usableSpectrum(cell: u32) -> bool {
  for (var band = 0u; band < BAND_COUNT; band++) {
    let value = readSpectrum(cell, band);
    if (!finite(value)${r?` || value < 0.0`:``}${n?` || mask[maskOffset + cell * BAND_COUNT + band] == 0u`:``}) {
      return false;
    }
  }
  return true;
}`}export{v as a,m as i,_ as n,f as o,g as r,h as s,p as t};