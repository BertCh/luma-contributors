import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./temporal-context-xddVhAJD.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";var r=`0xffffffffu`;function i(t,n,r){e(t,!(r.length<2||r.length>17),`${n} needs 2 to 17 edges`),r.forEach((i,a)=>{e(t,!(!Number.isFinite(Math.fround(i))||i<0),`${n} edges must be finite and non-negative`),e(t,!(a>0&&Math.fround(i)<=Math.fround(r[a-1])),`${n} edges must be strictly ascending as float32`)})}function a(e){let t=String(Math.fround(e));return/[.e]/.test(t)?t:`${t}.0`}function o(e,t){let n=t.slice(1,-1).map((e,t)=>`  if (value > ${a(e)}) { band = ${t+1}u; }`);return`
fn get${e}Band(value: f32) -> u32 {
  if (value < ${a(t[0])} || value > ${a(t[t.length-1])}) {
    return ${r};
  }
  var band = 0u;
${n.join(`
`)}
  return band;
}
`}function s(e,n){return n&&t(e,n,{encodings:[`float32-relative`]})}function c(e,t){return n(e,{id:`${t.id}-entry-mask`,operation:t.operation,variant:`entry-mask`,bindings:[{name:`offsets`,view:t.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.neighbors,type:`u32`,access:`read`},{name:`entryMask`,view:t.entryMask,type:`u32`,access:`read_write`}],invocationCount:t.rows,declarations:`const ROWS: u32 = ${t.rows}u;`,body:`let start = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  for (var entry = start; entry < end; entry++) {
    let other = neighbors[neighborsOffset + entry];
    var counted = other < ROWS && other != index;
    if (counted) {
      for (var earlier = start; earlier < entry; earlier++) {
        if (neighbors[neighborsOffset + earlier] == other) {
          counted = false;
          break;
        }
      }
    }
    entryMask[entryMaskOffset + entry] = select(0u, 1u, counted);
  }`})}export{i as a,s as i,c as n,o as r,r as t};