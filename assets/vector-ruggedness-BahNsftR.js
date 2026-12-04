import{r as e}from"./terrain-binding-preflight-BtK0W7sy.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as r}from"./scaled-quotient-wgsl-UDyhQag6.js";import{D as i,j as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as o,f as s,i as c,l,m as u,n as d,p as f,r as p,v as m}from"./raster-band-utils-CSuUYOxG.js";import{a as h}from"./raster-grid-metadata-DO6MhI3g.js";import{a as g,o as _,t as v}from"./terrain-geomorphometry-utils-BhOWldiC.js";import{a as y,c as b,u as x}from"./raster-grid-004g_EJ0.js";import{n as S}from"./define-run-CmSjKmXo.js";import{p as C}from"./inputs-whB07slW.js";import{l as w,s as T,u as E}from"./pointer-overlay-BrluZLp7.js";import{t as D}from"./pointer-BJVBv5de.js";import{d as O,f as k,h as A,i as j,o as M,s as N,u as P}from"./terrain-CcCFv0Z5.js";import{x as F}from"./entry-preview-BpX85BBF.js";var I=3,L=5;function R(e,t,n=new Float32Array(8)){if(u(`getGPUTerrainVectorRuggednessParameterValues`,t),l(`getGPUTerrainVectorRuggednessParameterValues`,n,8),e.radius!==void 0&&(!Number.isSafeInteger(e.radius)||e.radius<1))throw Error(`getGPUTerrainVectorRuggednessParameterValues radius must be an integer of at least 1`);return n.fill(0,0,8),_(e,t,n),n[L]=e.radius??0,n}var z=class{id;props;requiredHalo;rowDirection;constructor(e){this.id=e.id??`terrain-vector-ruggedness`,this.props=e;let{id:t}=this,{output:n}=e,r=e.maximumRadius??1;if(!Number.isSafeInteger(r)||r<1)throw Error(`${t} maximumRadius must be an integer of at least 1`);this.requiredHalo=r+1;let i=h(t,e.grid);if(!n.vectorRuggedness&&!n.validity)throw Error(`${t} requires at least one output`);if(n.vectorRuggedness&&(a(n.vectorRuggedness,[`float32`],`${t} output.vectorRuggedness`),n.vectorRuggedness.length!==i))throw Error(`${t} output.vectorRuggedness must contain one value per pixel`);if(n.validity&&(a(n.validity,[`uint32`],`${t} output.validity`),n.validity.length!==i))throw Error(`${t} output.validity must contain one value per pixel`);if(m(t,e.parameters,8),x(t,e.cellSizeMode),f(t,e.grid,e.cellSizeMode),u(t,e.grid),this.rowDirection=g(t,e.grid,e.rowDirection),![`clamp`,`nodata`].includes(e.borderMode??`clamp`))throw Error(`${t} borderMode must be clamp or nodata`);s(t,[n.vectorRuggedness,n.validity],[...p(e.elevation),e.parameters])}getCommandNodes(a){e(a,this.id,this.props,{"normal and filter scratch":4*this.props.grid.width*this.props.grid.height});let{id:s,props:l}=this,{output:u}=l,{width:f,height:p}=l.grid;o(s,a,l.elevation,[]),i(s,a,[l.parameters,u.vectorRuggedness,u.validity]);let m=f*p,h=c(a,s,l.elevation,l.grid,!0),g=[`x`,`y`,`z`].map(e=>t(a,`${s}-normal-${e}`,`float32`,m)),_=n(a,{id:`${s}-normals`,operation:`GPUTerrainVectorRuggedness`,variant:`normals-${l.cellSizeMode??`uniform`}-${l.borderMode??`clamp`}`,bindings:[{name:`elevation`,view:h.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:h.band.validity,type:`u32`,access:`read`},{name:`settings`,view:l.parameters,type:`f32`,access:`read`},{name:`normalX`,view:g[0],type:`f32`,access:`read_write`},{name:`normalY`,view:g[1],type:`f32`,access:`read_write`},{name:`normalZ`,view:g[2],type:`f32`,access:`read_write`}],invocationCount:m,declarations:`const WIDTH: u32 = ${f}u;
const HEIGHT: u32 = ${p}u;
${b(this.rowDirection)}
${d}
${r}
${y(l.cellSizeMode??`uniform`,v)}`,body:`let row = i32(index / WIDTH);
  let column = i32(index % WIDTH);
  let centreElevation = elevation[elevationOffset + index];
  var isValid = true;
  var windowValues: array<f32, 9>;
  for (var k = 0; k < 9; k++) {
    var sampleRow = row + k / 3 - 1;
    var sampleColumn = column + k % 3 - 1;
    ${(l.borderMode??`clamp`)===`nodata`?`if (sampleRow < 0 || sampleRow >= i32(HEIGHT) || sampleColumn < 0 || sampleColumn >= i32(WIDTH)) {
      isValid = false;
      continue;
    }`:``}
    sampleRow = clamp(sampleRow, 0, i32(HEIGHT) - 1);
    sampleColumn = clamp(sampleColumn, 0, i32(WIDTH) - 1);
    let sampleIndex = u32(sampleRow) * WIDTH + u32(sampleColumn);
    let sampleValue = elevation[elevationOffset + sampleIndex];
    isValid = isValid && elevationValidity[elevationValidityOffset + sampleIndex] != 0u &&
      isFiniteValue(sampleValue);
    // Difference before the Horn weights are applied: a large common elevation must not
    // round away a representable local slope when the two weighted sides are subtracted.
    windowValues[k] = sampleValue - centreElevation;
  }
  let groundCell = getGroundCellSize(u32(row));
  let zFactor = settings[settingsOffset + 2u];
  // Keep the cell-size denominator and the vertical factor in exponent form. Metal fast math
  // must not form 8 * cellSize or its reciprocal at the extremes of the float32 range.
  let verticalFactor = frexp(zFactor);
  let eastDifference =
    ((windowValues[2] + 2.0 * windowValues[5] + windowValues[8]) -
     (windowValues[0] + 2.0 * windowValues[3] + windowValues[6]));
  let northDifference =
    ((windowValues[6] + 2.0 * windowValues[7] + windowValues[8]) -
     (windowValues[0] + 2.0 * windowValues[1] + windowValues[2]));
  let eastGradient = getScaledQuotient(eastDifference * verticalFactor.fract, groundCell.x, 1.0, verticalFactor.exp - 3);
  let northGradient = ROW_NORTH_SIGN * getScaledQuotient(northDifference * verticalFactor.fract, groundCell.y, 1.0, verticalFactor.exp - 3);
  isValid = isValid && groundCell.x > 0.0 && groundCell.y > 0.0 &&
    isFiniteValue(eastGradient) && isFiniteValue(northGradient);
  // Normalization squares its components. Bound those components first so finite steep
  // gradients do not overflow that square and collapse the normal to zero.
  let normalScale = max(1.0, max(abs(eastGradient), abs(northGradient)));
  let normal = normalize(vec3<f32>(
    getScaledQuotient(-eastGradient, normalScale, 1.0, 0),
    getScaledQuotient(-northGradient, normalScale, 1.0, 0),
    getScaledQuotient(1.0, normalScale, 1.0, 0)));
  let invalidValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  normalX[normalXOffset + index] = select(invalidValue, normal.x, isValid);
  normalY[normalYOffset + index] = select(invalidValue, normal.y, isValid);
  normalZ[normalZOffset + index] = select(invalidValue, normal.z, isValid);`}),x=l.maximumRadius??1,S={name:`settings`,view:l.parameters,type:`f32`,access:`read`},C=[{name:`normalX`,view:g[0],type:`f32`,access:`read`},{name:`normalY`,view:g[1],type:`f32`,access:`read`},{name:`normalZ`,view:g[2],type:`f32`,access:`read`},S];u.vectorRuggedness&&C.push({name:`vrmValues`,view:u.vectorRuggedness,type:`f32`,access:`read_write`}),u.validity&&C.push({name:`validityValues`,view:u.validity,type:`u32`,access:`read_write`});let w=`let radiusWord = settings[settingsOffset + ${L}u];
  let radius = select(RADIUS, clamp(i32(radiusWord), 1, RADIUS), radiusWord >= 1.0);`,T=e=>`let invalidValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  let isValid = isFiniteValue(normalX[normalXOffset + index]);
  var vectorSum = vec3<f32>(0.0);
  var count = 0.0;
  if (isValid) {
    ${e}
  }
  // count >= 1 whenever the centre normal is valid.
  let ruggedness = clamp(1.0 - length(vectorSum) / max(count, 1.0), 0.0, 1.0);
  ${u.vectorRuggedness?`vrmValues[vrmValuesOffset + index] = select(invalidValue, ruggedness, isValid);`:``}
  ${u.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`;if(x<I){let e=n(a,{id:`${s}-window`,operation:`GPUTerrainVectorRuggedness`,variant:`window`,bindings:C,invocationCount:m,declarations:`const WIDTH: i32 = ${f};
const HEIGHT: i32 = ${p};
const RADIUS: i32 = ${x};
${d}`,body:`let row = i32(index) / WIDTH;
  let column = i32(index) % WIDTH;
  ${w}
  ${T(`for (var sampleRow = max(row - radius, 0); sampleRow <= min(row + radius, HEIGHT - 1); sampleRow++) {
      for (var sampleColumn = max(column - radius, 0); sampleColumn <= min(column + radius, WIDTH - 1); sampleColumn++) {
        let sampleIndex = u32(sampleRow * WIDTH + sampleColumn);
        let normalXValue = normalX[normalXOffset + sampleIndex];
        if (isFiniteValue(normalXValue)) {
          vectorSum += vec3<f32>(normalXValue, normalY[normalYOffset + sampleIndex], normalZ[normalZOffset + sampleIndex]);
          count += 1.0;
        }
      }
    }`)}`});return[...h.nodes,_,e]}let E=[`x`,`y`,`z`].map(e=>t(a,`${s}-row-sum-${e}`,`float32`,m)),D=t(a,`${s}-row-count`,`uint32`,m),O=n(a,{id:`${s}-window-rows`,operation:`GPUTerrainVectorRuggedness`,variant:`window-rows`,bindings:[{name:`normalX`,view:g[0],type:`f32`,access:`read`},{name:`normalY`,view:g[1],type:`f32`,access:`read`},{name:`normalZ`,view:g[2],type:`f32`,access:`read`},{name:`rowSumX`,view:E[0],type:`f32`,access:`read_write`},{name:`rowSumY`,view:E[1],type:`f32`,access:`read_write`},{name:`rowSumZ`,view:E[2],type:`f32`,access:`read_write`},{name:`rowCounts`,view:D,type:`u32`,access:`read_write`},S],invocationCount:m,declarations:`const WIDTH: i32 = ${f};
const RADIUS: i32 = ${x};
${d}`,body:`let column = i32(index) % WIDTH;
  let rowStart = i32(index) - column;
  ${w}
  var sum = vec3<f32>(0.0);
  var count = 0u;
  for (var sampleColumn = max(column - radius, 0); sampleColumn <= min(column + radius, WIDTH - 1); sampleColumn++) {
    let sampleIndex = u32(rowStart + sampleColumn);
    let normalXValue = normalX[normalXOffset + sampleIndex];
    if (isFiniteValue(normalXValue)) {
      sum += vec3<f32>(normalXValue, normalY[normalYOffset + sampleIndex], normalZ[normalZOffset + sampleIndex]);
      count += 1u;
    }
  }
  rowSumX[rowSumXOffset + index] = sum.x;
  rowSumY[rowSumYOffset + index] = sum.y;
  rowSumZ[rowSumZOffset + index] = sum.z;
  rowCounts[rowCountsOffset + index] = count;`}),k=n(a,{id:`${s}-window`,operation:`GPUTerrainVectorRuggedness`,variant:`window-columns`,bindings:[{name:`normalX`,view:g[0],type:`f32`,access:`read`},{name:`rowSumX`,view:E[0],type:`f32`,access:`read`},{name:`rowSumY`,view:E[1],type:`f32`,access:`read`},{name:`rowSumZ`,view:E[2],type:`f32`,access:`read`},{name:`rowCounts`,view:D,type:`u32`,access:`read`},...C.slice(3)],invocationCount:m,declarations:`const WIDTH: i32 = ${f};
const HEIGHT: i32 = ${p};
const RADIUS: i32 = ${x};
${d}`,body:`let row = i32(index) / WIDTH;
  let column = i32(index) % WIDTH;
  ${w}
  ${T(`for (var sampleRow = max(row - radius, 0); sampleRow <= min(row + radius, HEIGHT - 1); sampleRow++) {
      let sampleIndex = u32(sampleRow * WIDTH + column);
      vectorSum += vec3<f32>(rowSumX[rowSumXOffset + sampleIndex], rowSumY[rowSumYOffset + sampleIndex], rowSumZ[rowSumZOffset + sampleIndex]);
      count += f32(rowCounts[rowCountsOffset + sampleIndex]);
    }`)}`});return[...h.nodes,_,O,k]}},B=S({parameters:F,caption:`Elevation in; the vector ruggedness measure out: orientation scatter, not height.`,createInputs:e=>j(e.world,C(e,65536,180)),build(e,t){let{grid:n,band:r,elevation:i,cellCount:a}=A(e,t),o=e.allocate(`parameters`,`float32`,8),s=e.allocate(`ruggedness`,`float32`,a);return e.graph.add(new z({grid:n,elevation:r,maximumRadius:7,parameters:o.view,output:{vectorRuggedness:s.view}})),{outputs:{elevation:i,ruggedness:s},update:e=>o.write(R({radius:e.radius,zFactor:e.zFactor},n))}},interaction:{kind:`reach`,hint:`size the window`,rest:[.5,1-w(T(F,`radius`),3)],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=E(T(F,`radius`),1-e.unitY),[o,s]=P(t,r,e.x,e.y),c=D(O(t,r,o,s),a,k(t,r)),l=i(n.ruggedness);return{values:{radius:a},glyphs:[{shape:`box`,...c}],readout:`radius ${a} cells (${2*a+1}x${2*a+1})${l?` · VRM ${l[s*t.columns+o].toFixed(3)}`:``}`}}},draw:({inputs:e,outputs:t})=>[M(e,t.elevation),N(e,t.ruggedness,{range:[0,.2],smoothing:!0})]});export{B as default};