import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{n}from"./temporal-context-xddVhAJD.js";import{D as r,j as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as o}from"./time-words-C7J95AWO.js";var s=31556952,c={second:1,millisecond:1e3,microsecond:1e6,nanosecond:1e9};function l(n,r){e(n,typeof r==`object`&&!!r,`dateAxis must be a map`);let i=t(r,[`acquisitionTimes`,`temporalContext`]),a=i.temporalContext;e(n,typeof a==`object`&&!!a,`dateAxis.temporalContext must describe an irregular Int64 time axis`);let o=t(a,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`]),s=o.axis,c=!s||typeof s!=`object`?s:s.kind===`regular`?t(s,[`kind`,`step`]):t(s,[`kind`]);return Object.freeze({acquisitionTimes:i.acquisitionTimes,temporalContext:Object.freeze({...o,axis:c})})}function u(t,r,a){let o=n(t,r.temporalContext,{encodings:[`int64-words`],axisKinds:[`irregular`]});return i(r.acquisitionTimes,[`uint32x2`],`${t} dateAxis.acquisitionTimes`),e(t,r.acquisitionTimes.length>=a,`dateAxis.acquisitionTimes must hold one row per slice`),f(o.unit)}function d(e,t,n){r(e,t,[n.acquisitionTimes])}function f(e){return s*c[e]}function p(e,t){let n=Math.fround(f(t)),r=Math.fround(1/n),i=e[0]+(e[e.length-1]-e[0])/2n;return Float32Array.from(e,e=>{let t=e-i,n=t<0n?-t:t,a=Math.fround(Number(n>>32n)),o=Math.fround(Number(n&4294967295n)),s=Math.fround(a*4294967296+o);return Math.fround((t<0n?-s:s)*r)})}function m(e){return{name:`acquisitionTimes`,view:e.acquisitionTimes,type:`u32`,access:`read`}}function h(e,t){return`${o}
const RASTER_AXIS_YEARS_PER_TICK: f32 = ${a(Math.fround(1/Math.fround(e)))};
${g}
fn rasterAxisMidpoint() -> vec2<u32> {
  let first = rasterAxisWords(0u);
  let difference = timeWordsSubtract(rasterAxisWords(${t-1}u), first);
  let low = first.x + ((difference.x >> 1u) | (difference.y << 31u));
  return vec2<u32>(low, first.y + (difference.y >> 1u) + select(0u, 1u, low < first.x));
}
fn rasterSliceYears(slice: u32) -> f32 {
  return timeWordsDifferenceToF32(rasterAxisWords(slice), rasterAxisMidpoint()) * RASTER_AXIS_YEARS_PER_TICK;
}
fn rasterYearsBetween(later: u32, earlier: u32) -> f32 {
  return timeWordsDifferenceToF32(rasterAxisWords(later), rasterAxisWords(earlier)) * RASTER_AXIS_YEARS_PER_TICK;
}
`}var g=`fn rasterAxisWords(slice: u32) -> vec2<u32> {
  return vec2<u32>(acquisitionTimes[acquisitionTimesOffset + 2u * slice], acquisitionTimes[acquisitionTimesOffset + 2u * slice + 1u]);
}`,_=`${o}
${g}`;function v(e,t,n,r){return`fn ${e}(date: vec2<u32>) -> u32 {
  var lower = 0u;
  var upper = ${n}u;
  for (var searchStep = 0u; searchStep < ${Math.ceil(Math.log2(n+1))}u; searchStep++) {
    if (lower == upper) { break; }
    let middle = lower + (upper - lower) / 2u;
    if (timeWordsCompare(${t}(middle), date) ${r===`upper`?`<=`:`<`} 0i) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  return lower;
}`}export{m as a,u as c,p as i,d as l,_ as n,h as o,l as r,v as s,s as t};