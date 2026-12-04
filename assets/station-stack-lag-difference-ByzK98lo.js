import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{N as t,_ as n,j as r,w as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as c,r as l}from"./wgsl-common-BKrfDSni.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as d}from"./define-run-CmSjKmXo.js";import{RESULT_PANEL as f,STACK_PANEL as p,addStationDemoStack as m,createStationObservations as h,formatReading as g,pickStationCell as _}from"./station-stack-senvrwni.js";import{Rm as v}from"./entry-preview-BpX85BBF.js";function y(e,t){let r=`getGPUStationStackLagParameterValues`;return n(r,`periodCount`,t,1,4294967294),n(r,`lag`,e,1,t),new Uint32Array([e])}var b=`GPUStationStackLagDifference`,x=4294967294,S=class{id;props;constructor(o){let c=a(o,[`id`,`stationCount`,`periodCount`,`parameters`,`values`,`mask`,`output`]),l=c.id??`station-stack-lag-difference`;this.id=l;let u={id:l,contributor:b};e(l,typeof c.output==`object`&&c.output!==null,`output must be an object`);let d=a(c.output,[`lag`,`difference`,`validity`]);this.props=Object.freeze({...c,output:d}),n(l,`stationCount`,c.stationCount,1,x),n(l,`periodCount`,c.periodCount,1,x);let f=c.stationCount*c.periodCount;n(l,`stationCount * periodCount`,f,1,x);let{values:p,mask:m,parameters:h}=c,g={"output.lag":d.lag,"output.difference":d.difference,"output.validity":d.validity};for(let[e,n,i]of[[`values`,p,`float32`],[`output.lag`,d.lag,`float32`],[`output.difference`,d.difference,`float32`],[`output.validity`,d.validity,`uint32`],...m?[[`mask`,m,`uint32`]]:[]])r(n,[i],u,e),t(l,e,n,f);r(h,[`uint32`],u,`parameters`),t(l,`parameters`,h,1),i(l,g,{values:p,mask:m,parameters:h}),s(l,g)}getCommandNodes(e){let{id:t,props:n}=this,{periodCount:r,parameters:i,values:a,mask:s,output:d}=n;return o(e,t,{values:a,mask:s,parameters:i,"output.lag":d.lag,"output.difference":d.difference,"output.validity":d.validity}),[u(e,{id:`${t}-lag-difference`,operation:b,invocationCount:a.length,declarations:`${l}
${c}
fn differenceExceedsFloat32(current: f32, earlier: f32) -> bool {
  let currentBits = bitcast<u32>(current);
  let earlierBits = bitcast<u32>(earlier);
  if (((currentBits ^ earlierBits) & 0x80000000u) == 0u) { return false; }
  let currentMagnitude = currentBits & 0x7fffffffu;
  let earlierMagnitude = earlierBits & 0x7fffffffu;
  let largerMagnitude = max(currentMagnitude, earlierMagnitude);
  if (largerMagnitude < 0x7f000000u) { return false; }
  // All finite floats in this exponent bin have spacing 2^104. Find the exact room left
  // below float32 maximum before evaluating the potentially overflowing subtraction.
  let remainingUnits = 0x7f7fffffu - largerMagnitude;
  let remainingMagnitude = bitcast<u32>(ldexp(f32(remainingUnits), 104));
  return min(currentMagnitude, earlierMagnitude) > remainingMagnitude;
}`,bindings:[{name:`values`,view:a,type:`f32`,access:`read`},{name:`parameters`,view:i,type:`u32`,access:`read`},...s?[{name:`valueMask`,view:s,type:`u32`,access:`read`}]:[],{name:`lagValues`,view:d.lag,type:`f32`,access:`read_write`},{name:`difference`,view:d.difference,type:`f32`,access:`read_write`},{name:`validity`,view:d.validity,type:`u32`,access:`read_write`}],body:`var earlierValue = getNaN();
  var delta = getNaN();
  var validDifference = false;
  let lagInPeriods = parameters[parametersOffset];
  if (lagInPeriods > 0u && index % ${r}u >= lagInPeriods) {
    let earlierSlot = index - lagInPeriods;
    let earlier = values[valuesOffset + earlierSlot];
    if (isFiniteValue(earlier) ${s?`&& valueMask[valueMaskOffset + earlierSlot] != 0u`:``}) {
      earlierValue = earlier;
      let current = values[valuesOffset + index];
      if (isFiniteValue(current) ${s?`&& valueMask[valueMaskOffset + index] != 0u`:``}) {
        if (!differenceExceedsFloat32(current, earlier)) {
          delta = current - earlier;
          validDifference = true;
        }
      }
    }
  }
  lagValues[lagValuesOffset + index] = earlierValue;
  difference[differenceOffset + index] = delta;
  validity[validityOffset + index] = u32(validDifference);`})]}};function C(e,t){let n=e.allocate(`lag-values`,`float32`,96),r=e.allocate(`differences`,`float32`,96),i=e.allocate(`difference-validity`,`uint32`,96),a=e.allocate(`lag-parameter`,`uint32`,1);return e.graph.add(new S({stationCount:6,periodCount:16,parameters:a.view,values:t.values.view,mask:t.validity.view,output:{lag:n.view,difference:r.view,validity:i.view}})),{lag:n,difference:r,validity:i,writeLag:e=>a.write(y(e,16))}}var w=d({parameters:v,caption:`Synthetic station readings above, current minus lagged readings below.`,createInputs:h,build(e,t,n){let r=m(e,t,n.duplicateObservations),{writeLag:i,...a}=C(e,r);return{outputs:{stack:r.values,...a},update:e=>i(e.lag)}},rebuildOn:[`duplicateObservations`],interaction:{kind:`probe`,hint:`inspect a period`,rest:[.59,.73],resolve(e,{world:t,outputs:n,peek:r}){let{cell:i,upper:a,glyphs:o}=_(e,t),s=r(a?n.stack:n.difference)?.[i.index],c=a?void 0:r(n.lag)?.[i.index];return{glyphs:o,readout:a?`S${i.row} P${i.column} · ${g(s)}`:`S${i.row} P${i.column} · Δ ${g(s)} · lag ${g(c)}`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.stack,columns:16,rows:6,panel:p,range:[6,38]},{layer:`raster`,values:e.difference,columns:16,rows:6,panel:f,ramp:`diverging`,range:[-20,20]}]});export{C as addStationDemoLag,w as default};