import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./uint64-wgsl-j3I60ZlC.js";import{y as n}from"./wgsl-kernel-nodes-fscJqtt3.js";var r=/^[\p{XID_Continue}]+$/u;function i(e,t=`u32`,i=e.charAt(0).toUpperCase()+e.slice(1)){if(n(`getBinarySearchWGSL`,`bindingName`,e),n(`getBinarySearchWGSL`,`binding offset`,`${e}Offset`),!r.test(i))throw Error(`getBinarySearchWGSL bindingName and functionSuffix must be WGSL identifiers, got ${e}, ${i}`);let a=``,s,c;if(t===`f32`){let e=`getBinarySearchOrderedKey${i}`;a=`fn ${e}(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
`,s=(t,n)=>`${e}(${t}) < ${e}(${n})`,c=(t,n)=>`${e}(${t}) <= ${e}(${n})`}else t===`u64`?(s=(e,t)=>`(${e}.x < ${t}.x || (${e}.x == ${t}.x && ${e}.y < ${t}.y))`,c=(e,t)=>`(${e}.x < ${t}.x || (${e}.x == ${t}.x && ${e}.y <= ${t}.y))`):(s=(e,t)=>`${e} < ${t}`,c=(e,t)=>`${e} <= ${t}`);let l=o(e,t,`lowerBound${i}`,s),u=o(e,t,`upperBound${i}`,c);return`
${a}${l}${u}`}function a(i,a){let s=`getUint64LowerBoundShaderModule`;n(s,`bindingName`,i),e(s,r.test(a),`functionSuffix must be a nonempty WGSL identifier suffix, received ${a}`);let c=`lowerBound${a}`;return e(s,![`max`,`bool`,`u32`,`vec2`,`isLessUint64`,c].includes(i)&&`${i}Offset`!==c,`bindingName and its generated offset must be distinct from the search function, comparison helper and WGSL built-ins, received ${i}`),{name:`analysis-uint64-lower-bound-${i}-${a}`,source:o(i,`u64`,c,(e,t)=>`isLessUint64(${e}, ${t})`),dependencies:[t]}}function o(e,t,n,r){let i=t=>t===e?`${t}_`:t,a=i(`first`),o=i(`last`),s=i(`key`),c=i(`low`),l=i(`high`),u=i(`middle`),d=i(`value`),f=`${e}Offset + ${t===`u64`?`2u * ${u}`:u}`,p=t===`u64`?`vec2<u32>(${e}[${f} + 1u], ${e}[${f}])`:`${e}[${f}]`;return`
fn ${n}(${a}: u32, ${o}: u32, ${s}: ${t===`u64`?`vec2<u32>`:t}) -> u32 {
  var ${c} = ${a};
  var ${l} = max(${a}, ${o});
  while (${c} < ${l}) {
    let ${u} = ${c} + (${l} - ${c}) / 2u;
    let ${d} = ${p};
    if (${r(d,s)}) {
      ${c} = ${u} + 1u;
    } else {
      ${l} = ${u};
    }
  }
  return ${c};
}
`}export{a as n,i as t};