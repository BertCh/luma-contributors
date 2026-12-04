import{d as e}from"./construction-snapshot-DoJVhTks.js";import{d as t,s as n,t as r,u as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as a,s as o}from"./wgsl-common-BKrfDSni.js";import{a as s,i as c}from"./raster-band-utils-CSuUYOxG.js";var l=2**24,u=`GPUTerrainStaticInundation`;function d(d,f,p,m,h){let g=`${f}-internal-dem`;if(!h){let e=c(d,g,m,p,!0),t=e.band.storage.values;return{nodes:e.nodes,band:{id:g,format:`float32`,storage:{kind:`buffer`,values:t},validity:e.band.validity}}}let _=s(d,g,m,p),v=p.width*p.height,y=e(d,`${g}-values`,`float32`,v),b=e(d,`${g}-validity`,`uint32`,v),x=e(d,`${g}-complete`,`uint32`,1),{scale:S,offset:C,integerOriginKey:w}=h,T=w===void 0,E=`rawElevation[rawElevationOffset + index]`,D=m.format===`sint32`?`bitcast<u32>(${E}) ^ 0x80000000u`:E,O=r(d,{id:`${g}-initialize`,operation:u,view:x,type:`u32`,value:`1u`}),k=n(d,{id:`${g}-rebase`,operation:u,variant:`integer-elevation-rebase`,invocationCount:v,bindings:[t(`rawElevation`,_.band.storage.values),t(`rawValidity`,_.band.validity),t(`elevation`,y,`read_write`),t(`elevationValidity`,b,`read_write`),t(`elevationComplete`,x,`atomic`)],declarations:`${o}\n${a}`,body:`
  var calibrated = getQuietNaN();
  var observed = false;
  if (rawValidity[rawValidityOffset + index] != 0u) {
    ${T?`calibrated = ${i(C)};
    observed = true;`:`
    // Bias signed words into increasing unsigned order so the distance fits in u32.
    let ordered = ${D};
    let origin = ${w}u;
    let distance = max(ordered, origin) - min(ordered, origin);
    if (distance <= ${l}u) {
      let centered = select(-f32(distance), f32(distance), ordered >= origin);
      calibrated = fma(centered, ${i(S)}, ${i(C)});
      observed = isFiniteValue(calibrated);
    }
    if (!observed) { atomicStore(&elevationComplete[elevationCompleteOffset], 0u); }`}
  }
  elevation[elevationOffset + index] = select(getQuietNaN(), calibrated, observed);
  elevationValidity[elevationValidityOffset + index] = select(0u, 1u, observed);`});return{nodes:[..._.nodes,O,k],band:{id:g,format:`float32`,storage:{kind:`buffer`,values:y},validity:b},complete:x}}export{d as t};