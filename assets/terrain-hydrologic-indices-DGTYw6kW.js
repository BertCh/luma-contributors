import{n as e}from"./construction-snapshot-DoJVhTks.js";import{r as t}from"./terrain-binding-preflight-BtK0W7sy.js";import{n,r}from"./raster-grid-utils-CJiC51Z9.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as c}from"./raster-grid-004g_EJ0.js";import{a as l}from"./raster-grid-metadata-DO6MhI3g.js";import{d as u,i as d,l as f,m as p,p as m,r as h,v as g}from"./raster-band-utils-CSuUYOxG.js";import{t as _}from"./raster-band-CkYV6eRc.js";import{g as v}from"./terrain-CcCFv0Z5.js";import{n as y}from"./define-run-CmSjKmXo.js";import{Dt as b}from"./entry-preview-BpX85BBF.js";import{r as x,s as S}from"./terrain-Dz9o1NHX.js";var C=`GPUTerrainHydrologicIndices`,w=`
fn getContourWidth(ground: vec2<f32>) -> f32 {
  if (ground.x > 0.0 && ground.y > 0.0 && isFiniteValue(ground.x) && isFiniteValue(ground.y)) {
    let column = frexp(ground.x);
    let row = frexp(ground.y);
    let exponent = column.exp + row.exp;
    // The significand product is in [0.25, 1). Scale before multiplying when
    // the product could overflow or fall below the normal float32 range.
    if (exponent > 128 || exponent < -124) {
      let halfExponent = exponent >> 1u;
      let remainder = exponent - 2 * halfExponent;
      let significand = ldexp(column.fract * row.fract, remainder);
      return ldexp(sqrt(significand), halfExponent);
    }
  }
  return sqrt(ground.x * ground.y);
}

fn getWetnessIndex(area: f32, contourWidth: f32, tangent: f32) -> f32 {
  if (contourWidth > 0.0 && isFiniteValue(contourWidth)) {
    // Resolve these limits before division can round a positive area to zero.
    if (area <= 0.0) { return -getInfinity(); }
    if (tangent == 0.0) { return getInfinity(); }
    if (tangent > 0.0 && isFiniteValue(tangent)) {
      let exponent = frexp(area).exp - frexp(contourWidth).exp;
      // Avoid forming specific catchment area if it could overflow or flush to zero.
      if (exponent >= 128 || exponent <= -126) {
        return log(area) - log(contourWidth) - log(tangent);
      }
    }
  }
  let catchment = area / contourWidth;
  // WGSL leaves division by zero and log(0) unspecified, so write the limits explicitly.
  if (catchment <= 0.0) { return -getInfinity(); }
  if (tangent > 0.0) {
    if (isFiniteValue(catchment) && isFiniteValue(tangent)) {
      let exponent = frexp(catchment).exp - frexp(tangent).exp;
      // The significand ratio is in (0.5, 2). Avoid forming a quotient that could
      // overflow or be flushed to zero as a subnormal.
      if (exponent >= 128 || exponent <= -126) {
        return log(catchment) - log(tangent);
      }
    }
    return log(catchment / tangent);
  }
  return getInfinity();
}

struct StreamPowerOperand {
  significand: f32,
  exponent: i32,
}

fn splitStreamPowerOperand(value: f32) -> StreamPowerOperand {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x00800000u) {
    // Decode a nonzero subnormal as an integer multiple of 2^-149.
    let signedMagnitude = select(f32(magnitude), -f32(magnitude), (bits & 0x80000000u) != 0u);
    let parts = frexp(signedMagnitude);
    return StreamPowerOperand(parts.fract, parts.exp - 149i);
  }
  let parts = frexp(value);
  return StreamPowerOperand(parts.fract, parts.exp);
}

fn getStreamPowerIndex(area: f32, contourWidth: f32, tangent: f32, catchment: f32) -> f32 {
  // The kernel already checked that area is finite. Check for zero by bits so nonzero
  // subnormals have a chance to reach the scaled path if the device retains them.
  let widthBits = bitcast<u32>(contourWidth);
  if ((bitcast<u32>(area) & 0x7fffffffu) != 0u && widthBits > 0u && widthBits < 0x7f800000u &&
      isFiniteValue(tangent)) {
    let areaParts = splitStreamPowerOperand(area);
    let widthParts = splitStreamPowerOperand(contourWidth);
    let catchmentExponent = areaParts.exponent - widthParts.exponent;
    // A significand ratio at least one raises the normalized exponent by one.
    let normalizedExponent = catchmentExponent +
      select(0, 1, abs(areaParts.significand) >= widthParts.significand);
    if (normalizedExponent > 128 || normalizedExponent <= -126) {
      // Preserve the sign of zero even if the rounded catchment is infinite.
      if ((bitcast<u32>(tangent) & 0x7fffffffu) == 0u) { return area * tangent; }
      let slope = splitStreamPowerOperand(tangent);
      let power = frexp((areaParts.significand / widthParts.significand) * slope.significand);
      let exponent = catchmentExponent + slope.exponent + power.exp;
      if (exponent > 128) { return select(-getInfinity(), getInfinity(), areaParts.significand > 0.0); }
      return ldexp(power.fract, exponent);
    }
  }
  return catchment * tangent;
}
`;function T(e,t,n=new Float32Array(8)){return f(`getGPUTerrainHydrologicIndicesParameterValues`,n,8),r(n,t),n[4]=e.minimumSlope??.001,n[5]=0,n[6]=0,n[7]=0,n}var E=[`descentTangent`,`specificCatchmentArea`,`wetnessIndex`,`streamPowerIndex`],D=[`id`,`grid`,`elevation`,`accumulation`,`parameters`,`cellSizeMode`,`output`],O=class{id;props;constructor(t){let n=e(t,D),r=n.id??`terrain-hydrologic-indices`,i=Object.freeze({...n,output:e(n.output,E)});this.id=r,this.props=i;let a=l(r,i.grid);g(r,i.parameters,8),c(r,i.cellSizeMode),m(r,i.grid,i.cellSizeMode),p(r,i.grid);let u=this.getOutputs();if(u.length===0)throw Error(`${r} requires at least one output`);for(let[e,t]of[[`accumulation`,i.accumulation],...u.map(([e,t])=>[`output.${e}`,t])])if(o(t,[`float32`],`${r} ${e}`),t.length!==a)throw Error(`${r} ${e} must contain one value per cell`);let d=u.map(([,e])=>e.buffer);if(new Set(d).size!==d.length)throw Error(`${r} outputs must not share buffers with each other`);s(r,u.map(([,e])=>e),[...h(i.elevation),i.accumulation,i.parameters])}getCommandNodes(e){t(e,this.id,this.props,{"canonical elevation":4*this.props.grid.width*this.props.grid.height});let{id:r,props:o}=this,{width:s,height:c}=o.grid,l=this.getOutputs();u(r,e,o.elevation,[]),a(r,e,[o.accumulation,o.parameters,...l.map(([,e])=>e)]);let f=d(e,r,o.elevation,o.grid,!0),p=[{name:`elevation`,view:f.band.storage.values,type:`f32`,access:`read`},{name:`accumulation`,view:o.accumulation,type:`f32`,access:`read`},{name:`settings`,view:o.parameters,type:`f32`,access:`read`},...l.map(([e,t])=>({name:e,view:t,type:`f32`,access:`read_write`}))],m=e=>l.map(([t])=>`${t}[${t}Offset + index] = ${e(t)};`).join(`
  `),h={descentTangent:`tangent`,specificCatchmentArea:`catchment`,wetnessIndex:`wetness`,streamPowerIndex:`getStreamPowerIndex(area, contourWidth, tangent, catchment)`},g=i(e,{id:`${r}-indices`,operation:C,variant:`indices`,bindings:p,invocationCount:s*c,declarations:`${n({width:s,height:c,cellSizeMode:o.cellSizeMode??`uniform`})}\n${w}`,body:`let row = index / GRID_WIDTH;
  let center = elevation[elevationOffset + index];
  let area = accumulation[accumulationOffset + index];
  if (!isFiniteValue(center) || !isFiniteValue(area)) {
    ${m(()=>`getQuietNaN()`)}
    return;
  }
  var steepest = 0.0;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    if (neighbor == GRID_NONE) { continue; }
    let neighborValue = elevation[elevationOffset + neighbor];
    if (!isFiniteValue(neighborValue)) { continue; }
    steepest = max(steepest, (center - neighborValue) / getD8Distance(direction, row));
  }
  var minimumSlope = settings[settingsOffset + 4u];
  if (!(minimumSlope >= 0.0) || !isFiniteValue(minimumSlope)) { minimumSlope = 0.0; }
  let tangent = max(steepest, minimumSlope);
  let ground = getGroundCellSizeAtRowCoordinate(f32(row) + 0.5);
  let contourWidth = getContourWidth(ground);
  let catchment = area / contourWidth;
  let wetness = getWetnessIndex(area, contourWidth, tangent);
  ${m(e=>h[e])}`});return[...f.nodes,g]}getOutputs(){let{output:e}=this.props;return[[`descentTangent`,e.descentTangent],[`specificCatchmentArea`,e.specificCatchmentArea],[`wetnessIndex`,e.wetnessIndex],[`streamPowerIndex`,e.streamPowerIndex]].filter(e=>!!e[1])}},k=[[-4,1],[0,.1],[0,1],[.02,.25]],A=y({parameters:b,caption:`Wetness peaks in flat, high-accumulation valleys; stream power on steep channels.`,createInputs:async e=>({...await S(e),highlight:{source:null,threshold:NaN,output:-1,sorted:new Float32Array}}),build(e,t){let n=x(e,t,{accumulationUnits:`area`});n.writeStreamThreshold(25);let r=e.allocate(`index-parameters`,`float32`,8),i=e.allocate(`descentTangent`,`float32`,t.cellCount),a=e.allocate(`catchment-area`,`float32`,t.cellCount),o=e.allocate(`wetness`,`float32`,t.cellCount),s=e.allocate(`stream-power`,`float32`,t.cellCount);e.graph.add(new O({grid:t.grid,elevation:_(n.filledElevation.view,t.grid,{id:`filled`}),accumulation:n.accumulation.view,parameters:r.view,output:{descentTangent:i.view,specificCatchmentArea:a.view,wetnessIndex:o.view,streamPowerIndex:s.view}}));let c=e.allocate(`highlighted`,`float32`,t.cellCount);return{outputs:{terrainContext:v(e,t.detail),indices:[o,s,i,a],highlighted:c},update:e=>r.write(T({minimumSlope:e.minimumSlope},t.grid))}},interaction:{kind:`level`,hint:`raise the level`,rest:[.5,.88],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=Math.round(r.output),s=a(n.indices[o]);if(!s)return{};let c=b[1].options?.[o]??`index`,l=Math.min(1,Math.max(0,(1-e.unitY-.05)/.9)),u=t.highlight;(u.source!==s||u.output!==o)&&(t.highlight={source:s,threshold:NaN,output:o,sorted:Float32Array.from(s.filter(Number.isFinite)).sort()});let d=t.highlight.sorted,f=Math.min(d.length-1,Math.floor((1-l)*d.length)),p=l<=0?1/0:d[f];return Object.is(t.highlight.threshold,p)||(n.highlighted.write(Float32Array.from(s,e=>e>=p?e:NaN)),t.highlight.threshold=p),{glyphs:[{shape:`line`,from:[0,e.y],to:[i.width,e.y],dashed:!0}],readout:`${c} >= ${Number.isFinite(p)?p.toFixed(2):`max`} · ${Math.round(l*100)}% of cells`}}},draw:({inputs:e,outputs:t,values:n})=>[t.terrainContext,{layer:`raster`,values:t.indices[Math.round(n.output)],columns:e.columns,rows:e.rows,ramp:`sequential`,range:k[Math.round(n.output)],alpha:.5,smoothing:!0},{layer:`raster`,values:t.highlighted,columns:e.columns,rows:e.rows,ramp:`sequential`,range:k[Math.round(n.output)],alpha:1}]});export{A as default};