import{u as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as t,F as n,_ as r,h as i,j as a,w as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as c,r as l}from"./wgsl-common-BKrfDSni.js";function u(e,t){let r=new Map;for(let[i,a]of Object.entries(t)){if(!a)continue;let o=Array.isArray(t)?`outputs[${i}]`:i,s=a.buffer.defaultBuffer?n(a.buffer.defaultBuffer):a.buffer,c=r.get(s);if(c!==void 0)throw Error(`${e} outputs must not share buffers: ${c} conflicts with ${o}`);r.set(s,o)}}function d(t){return`
// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${l}
fn isNaNValue(value: f32) -> bool { return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u; }
${c}
fn isNoDataValue(value: f32) -> bool {
  return isNaNValue(value)${t===void 0?``:` || value == ${e(t)}`};
}`}function f(e,t,n,r,i){if(n&&(a(n,[r],`${e} ${t}`),n.length<i))throw Error(`${e} ${t} must hold at least ${i} rows`)}function p(e,t,n,i,a){r(e,t,n,i,a)}function m(e,t){t!==void 0&&s(e,`noDataValue`,t)}function h(e,t=`output`){let n={};for(let[r,a]of Object.entries(e)){let e=`${t}.${r}`;i(a)?n[e]=a:a&&typeof a==`object`&&Object.assign(n,h(a,e))}return n}function g(e,t,n){u(e,t),o(e,t,n)}function _(e,n,r){t(e,n,r)}function v(e,t){return`
fn ${e}(first: u32, count: u32, value: f32, closedRight: bool) -> u32 {
  var low = 0u;
  var high = count;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) / 2u;
    let boundary = ${t}[${t}Offset + first + middle];
    let isBelow = select(boundary <= value, boundary < value, closedRight);
    if (isBelow) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`}export{p as a,f as c,g as i,u as l,h as n,_ as o,d as r,m as s,v as t};