import{r as e}from"./terrain-binding-preflight-BtK0W7sy.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as n,j as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as i,f as a,i as o,n as s,r as c}from"./raster-band-utils-CSuUYOxG.js";import{a as l}from"./raster-grid-metadata-DO6MhI3g.js";import{n as u}from"./define-run-CmSjKmXo.js";import{p as d}from"./inputs-whB07slW.js";import{t as f}from"./pointer-BJVBv5de.js";import{d as p,f as m,h,i as g,o as _,s as v,u as y}from"./terrain-CcCFv0Z5.js";import{D as b}from"./entry-preview-BpX85BBF.js";var x=class{id;props;requiredHalo=1;constructor(e){this.id=e.id??`terrain-ruggedness`,this.props=e;let{id:t}=this,{output:n}=e,{width:i,height:o}=e.grid,s=l(t,e.grid);if(!n.topographicPositionIndex&&!n.terrainRuggednessIndex&&!n.roughness&&!n.validity)throw Error(`${t} requires at least one output`);for(let[e,i]of[[`topographicPositionIndex`,n.topographicPositionIndex],[`terrainRuggednessIndex`,n.terrainRuggednessIndex],[`roughness`,n.roughness]])if(i&&(r(i,[`float32`],`${t} output.${e}`),i.length!==s))throw Error(`${t} output.${e} must contain one value per pixel`);if(n.validity&&(r(n.validity,[`uint32`],`${t} output.validity`),n.validity.length!==s))throw Error(`${t} output.validity must contain one value per pixel`);if(![`riley`,`wilson`].includes(e.terrainRuggednessAlgorithm??`riley`))throw Error(`${t} terrainRuggednessAlgorithm must be riley or wilson`);let u=e.edgeMode??`nodata`;if(![`nodata`,`extrapolate`].includes(u))throw Error(`${t} edgeMode must be nodata or extrapolate`);if(u===`extrapolate`&&(i<2||o<2))throw Error(`${t} edgeMode extrapolate requires width and height of at least 2`);a(t,[n.topographicPositionIndex,n.terrainRuggednessIndex,n.roughness,n.validity],c(e.elevation))}getCommandNodes(r){e(r,this.id,this.props,{"canonical elevation":4*this.props.grid.width*this.props.grid.height});let{id:a,props:s}=this,{output:c}=s,{width:l,height:u}=s.grid;i(a,r,s.elevation,[]),n(a,r,[c.topographicPositionIndex,c.terrainRuggednessIndex,c.roughness,c.validity]);let d=o(r,a,s.elevation,s.grid,!0),f=[{name:`elevation`,view:d.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:d.band.validity,type:`u32`,access:`read`}],p=[[`tpiValues`,c.topographicPositionIndex,`f32`],[`rugValues`,c.terrainRuggednessIndex,`f32`],[`roughnessValues`,c.roughness,`f32`],[`validityValues`,c.validity,`u32`]];for(let[e,t,n]of p)t&&f.push({name:e,view:t,type:n,access:`read_write`});let m=s.edgeMode??`nodata`,h=s.terrainRuggednessAlgorithm??`riley`,g=t(r,{id:`${a}-window`,operation:`GPUTerrainRuggedness`,variant:`${m}-${h}`,bindings:f,invocationCount:l*u,declarations:S(l,u,m),body:C(s,h)});return[...d.nodes,g]}};function S(e,t,n){let r=`const WIDTH: i32 = ${e};
const HEIGHT: i32 = ${t};
${s}
fn isSampleValid(row: i32, column: i32) -> bool {
  let sampleIndex = u32(row * WIDTH + column);
  return elevationValidity[elevationValidityOffset + sampleIndex] != 0u &&
    isFiniteValue(elevation[elevationOffset + sampleIndex]);
}
fn getSample(row: i32, column: i32) -> f32 {
  return elevation[elevationOffset + u32(row * WIDTH + column)];
}`;return n===`nodata`?r:`${r}
struct WindowSample { value: f32, valid: bool };
fn getExtrapolated(
  rowA: i32, columnA: i32, rowB: i32, columnB: i32
) -> WindowSample {
  let valid = isSampleValid(rowA, columnA) && isSampleValid(rowB, columnB);
  return WindowSample(2.0 * getSample(rowA, columnA) - getSample(rowB, columnB), valid);
}
fn getWindowSample(row: i32, column: i32, deltaRow: i32, deltaColumn: i32) -> WindowSample {
  if (row == 0 || row == HEIGHT - 1) {
    let sampleColumn = clamp(column + deltaColumn, 0, WIDTH - 1);
    if (row == 0 && deltaRow < 0) {
      return getExtrapolated(0, sampleColumn, 1, sampleColumn);
    }
    if (row == HEIGHT - 1 && deltaRow > 0) {
      return getExtrapolated(HEIGHT - 1, sampleColumn, HEIGHT - 2, sampleColumn);
    }
    let sampleRow = row + deltaRow;
    return WindowSample(getSample(sampleRow, sampleColumn), isSampleValid(sampleRow, sampleColumn));
  }
  let sampleRow = row + deltaRow;
  if (column == 0 && deltaColumn < 0) {
    return getExtrapolated(sampleRow, 0, sampleRow, 1);
  }
  if (column == WIDTH - 1 && deltaColumn > 0) {
    return getExtrapolated(sampleRow, WIDTH - 1, sampleRow, WIDTH - 2);
  }
  let sampleColumn = column + deltaColumn;
  return WindowSample(getSample(sampleRow, sampleColumn), isSampleValid(sampleRow, sampleColumn));
}`}function C(e,t){return`let row = i32(index) / WIDTH;
  let column = i32(index) % WIDTH;
  var windowValues: array<f32, 9>;
  let centerValue = getSample(row, column);
  ${(e.edgeMode??`nodata`)===`nodata`?`var isValid = row > 0 && row < HEIGHT - 1 && column > 0 && column < WIDTH - 1;
  if (isValid) {
    for (var k = 0; k < 9; k++) {
      let sampleRow = row + k / 3 - 1;
      let sampleColumn = column + k % 3 - 1;
      isValid = isValid && isSampleValid(sampleRow, sampleColumn);
      if (isValid) {
        windowValues[k] = getSample(sampleRow, sampleColumn);
      }
    }
  }`:`var isValid = isSampleValid(row, column);
  if (isValid) {
    for (var k = 0; k < 9; k++) {
      let windowSample = getWindowSample(row, column, k / 3 - 1, k % 3 - 1);
      // gdaldem replaces invalid window samples by the centre when computing edges.
      windowValues[k] = select(centerValue, windowSample.value, windowSample.valid);
    }
  }`}
  var differenceSum = 0.0;
  var absoluteSum = 0.0;
  var squareSum = 0.0;
  var minimum = windowValues[0];
  var maximum = windowValues[0];
  for (var k = 0; k < 9; k++) {
    // Differences against the centre are formed first so they stay exact near large offsets.
    let difference = windowValues[k] - centerValue;
    differenceSum += difference;
    absoluteSum += abs(difference);
    squareSum += difference * difference;
    minimum = min(minimum, windowValues[k]);
    maximum = max(maximum, windowValues[k]);
  }
  let topographicPosition = -differenceSum / 8.0;
  ${t===`riley`?`let ruggedness = sqrt(squareSum);`:`let ruggedness = absoluteSum / 8.0;`}
  let roughness = maximum - minimum;
  isValid = isValid && isFiniteValue(topographicPosition) && isFiniteValue(ruggedness) &&
    isFiniteValue(roughness);
  let invalidValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${e.output.topographicPositionIndex?`tpiValues[tpiValuesOffset + index] = select(invalidValue, topographicPosition, isValid);`:``}
  ${e.output.terrainRuggednessIndex?`rugValues[rugValuesOffset + index] = select(invalidValue, ruggedness, isValid);`:``}
  ${e.output.roughness?`roughnessValues[roughnessValuesOffset + index] = select(invalidValue, roughness, isValid);`:``}
  ${e.output.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`}var w=[[0,300],[0,300],[-40,40]];function T(e,t){switch(e){case`terrainRuggednessIndex`:return{terrainRuggednessIndex:t};case`roughness`:return{roughness:t};case`topographicPositionIndex`:return{topographicPositionIndex:t};default:throw Error(`terrain-ruggedness run: unsupported output ${String(e)}`)}}var E=u({parameters:b,caption:`Elevation in; local ruggedness out: bright where the surface is broken up.`,createInputs:e=>g(e.world,d(e,262144)),build(e,t,n){let{grid:r,band:i,elevation:a,cellCount:o}=h(e,t),s=e.allocate(`result`,`float32`,o);return e.graph.add(new x({grid:r,elevation:i,terrainRuggednessAlgorithm:n.terrainRuggednessAlgorithm===1?`wilson`:`riley`,edgeMode:n.edgeMode===1?`extrapolate`:`nodata`,output:T([`terrainRuggednessIndex`,`roughness`,`topographicPositionIndex`][n.output],s.view)})),{outputs:{elevation:a,result:s}}},interaction:{kind:`probe`,hint:`hover a cell`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let[o,s]=y(t,i,e.x,e.y),c=f(p(t,i,o,s),1,m(t,i)),l=a(n.result),u=[`TRI`,`roughness`,`TPI`][r.output];return{glyphs:[{shape:`box`,...c}],readout:`${u} ${l?Math.round(l[s*t.columns+o]):`...`} m · ${[`riley`,`wilson`][r.terrainRuggednessAlgorithm]}`}}},draw:({inputs:e,outputs:t,values:n})=>[_(e,t.elevation),v(e,t.result,{ramp:n.output===2?`diverging`:`sequential`,range:w[n.output],smoothing:!0})]});export{E as default};