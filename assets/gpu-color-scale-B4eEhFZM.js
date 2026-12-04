import{t as e}from"./classification-kernel-node-B6qbDy_U.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{O as r,_ as i,j as a,u as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as l}from"./column-classification-shared-BYgWGx4H.js";import{t as u}from"./color-scale-wgsl-CAQTOB6D.js";import{a as d,i as f,n as p,r as m,t as h}from"./column-classification-rows-Bksf58W8.js";var g={linear:0,sqrt:1,pow:2,log:3,symlog:4,quantize:5,threshold:6,quantile:7,ordinal:8};function _(e,t=new Float32Array(9)){if(t.length<9)throw Error(`GPUColorScale parameter target must hold 9 elements`);let{scale:n,interpolation:r,logMode:i,domainCount:a,paletteCount:o}=e;if(typeof n!=`string`||!Object.hasOwn(g,n))throw Error(`GPUColorScale unknown scale '${String(n)}'. Accepted values are ${Object.keys(g).join(`, `)}`);if(r!==void 0&&r!==`step`&&r!==`linear`)throw Error(`GPUColorScale unknown interpolation '${String(r)}'. Accepted values are step, linear`);if(i!==void 0&&i!==`positive-floor`&&i!==`domain-sign`)throw Error(`GPUColorScale unknown logMode '${String(i)}'. Accepted values are positive-floor, domain-sign`);let s=n===`threshold`&&a===void 0?0:a;if(s===void 0||!Number.isInteger(s)||s<0)throw Error(`GPUColorScale domainCount must be a non-negative integer`);if(!Number.isInteger(o)||o<0)throw Error(`GPUColorScale paletteCount must be a non-negative integer`);let c=(e.noDataColor??0)>>>0;return t[0]=n===`log`&&i===`domain-sign`?9:g[n],t[1]=s,t[2]=o,t[3]=+(r===`linear`),t[4]=e.clamp?1:e.extrapolate?2:0,t[5]=c&65535,t[6]=c>>>16,t[7]=e.logFloor??1e-5,t[8]=e.exponent??1,t}function v(e,t,n,r=255){return(e&255|(t&255)<<8|(n&255)<<16|(r&255)<<24)>>>0}var y=`GPUColorScale`,b=2**32-1;function x(e){let t=n(e,[`id`,`values`,`integerValues`,`mask`,`domain`,`classCount`,`palette`,`parameters`,`maximumDomainCount`,`maximumPaletteCount`,`output`]);return Object.freeze({...t,output:n(t.output,[`colors`,`classIndices`,`classCounts`])})}var S=class{id;props;estimatedCommandNodeCount;constructor(e){let t=x(e);this.id=t.id??`color-scale`,this.props=t;let n=this.id,{output:l,maximumDomainCount:u,maximumPaletteCount:d}=t;if(i(n,`maximumDomainCount`,u),i(n,`maximumPaletteCount`,d),!l.colors&&!l.classIndices&&!l.classCounts)throw Error(`${n} needs at least one output (colors, classIndices, or classCounts)`);let h=t.values.length;if(l.classCounts&&r(n,`values length with output.classCounts`,h,b),h<1)throw Error(`${n} needs at least one row`);if(f(n,`values`,t.values,[`float32`,`uint32`,`sint32`]),t.integerValues!==void 0&&![`ordinal`,`numeric`].includes(t.integerValues))throw Error(`${n} integerValues must be 'ordinal' or 'numeric'`);if(a(t.domain,[`float32`],`${n} domain`),a(t.palette,[`uint32`],`${n} palette`),a(t.parameters,[`float32`],`${n} parameters`),t.mask&&(f(n,`mask`,t.mask,[`uint32`],t.values),t.mask.length!==h))throw Error(`${n} mask length must equal values length`);if(t.domain.length<u)throw Error(`${n} domain must hold maximumDomainCount rows`);if(t.palette.length<d)throw Error(`${n} palette must hold maximumPaletteCount rows`);if(t.parameters.length<9)throw Error(`${n} parameters must hold 9 float32 values`);if(t.classCount&&(a(t.classCount,[`uint32`],`${n} classCount`),t.classCount.length<1))throw Error(`${n} classCount must contain one uint32 row`);for(let e of[`colors`,`classIndices`]){let r=l[e];if(r&&(p(n,`output.${e}`,r,`uint32`,t.values),r.length<h))throw Error(`${n} output.${e} must hold one row per value`)}if(l.classCounts&&(a(l.classCounts,[`uint32`],`${n} output.classCounts`),l.classCounts.length<d))throw Error(`${n} output.classCounts must hold maximumPaletteCount rows`);let g=[l.colors,l.classIndices,l.classCounts];m(n,g),c(n,g,[t.values,t.mask,t.domain,t.classCount,t.palette,t.parameters]),this.estimatedCommandNodeCount=o(t.values).filter(e=>e.length>0).length*(1+Number(!!(l.colors||l.classCounts)))+Number(!!l.classCounts),s(n,this.estimatedCommandNodeCount)}getCommandNodes(n){let{props:r,id:i}=this,{output:a,maximumDomainCount:s,maximumPaletteCount:c}=r;h(i,n,{values:r.values,mask:r.mask,domain:r.domain,classCount:r.classCount,palette:r.palette,parameters:r.parameters,"output.colors":a.colors,"output.classIndices":a.classIndices,"output.classCounts":a.classCounts});let f=o(r.values).reduce((e,t)=>Math.max(e,t.length),0);d(n,i,{"class scratch":f,positions:f});let p=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),m=`const MAXIMUM_DOMAIN_COUNT: u32 = ${s}u;
const MAXIMUM_PALETTE_COUNT: u32 = ${c}u;
${l}
${u}`,g=[];a.classCounts&&g.push(e(n,{id:`${i}-init`,operation:y,variant:`init`,bindings:[{name:`counts`,view:a.classCounts,type:`u32`,access:`read_write`}],invocationCount:c,body:`counts[countsOffset + index] = 0u;`}));let _=o(this.props.values);for(let r=0;r<_.length;r++){if(_[r].length===0)continue;let a={...this.props,values:o(this.props.values)[r],mask:this.props.mask?o(this.props.mask)[r]:void 0,output:{...this.props.output,classIndices:this.props.output.classIndices?o(this.props.output.classIndices)[r]:void 0,colors:this.props.output.colors?o(this.props.output.colors)[r]:void 0}},{output:s}=a,c=_.length===1?i:`${i}-chunk-${r}`,l=a.values.length,u=a.values.format===`uint32`&&a.integerValues!==`numeric`,d=a.values.format===`float32`?void 0:a.values.format===`uint32`?`u32`:`i32`,f=s.classIndices??t(n,`${c}-classes`,`uint32`,l),h=t(n,`${c}-positions`,`float32`,l);g.push(e(n,{id:`${c}-classify`,operation:y,variant:u?`classify-ordinal`:d?`classify-integer`:`classify`,bindings:[p(`values`,a.values,d??`f32`),...a.mask?[p(`rowMask`,a.mask,`u32`)]:[],...u?[]:[p(`domain`,a.domain,`f32`)],...!u&&a.classCount?[p(`classCountIn`,a.classCount,`u32`)]:[],p(`params`,a.parameters,`f32`),{name:`classes`,view:f,type:`u32`,access:`read_write`},{name:`positions`,view:h,type:`f32`,access:`read_write`}],invocationCount:l,declarations:m,body:`classes[classesOffset + index] = NO_CLASS;
  positions[positionsOffset + index] = 0.0;
  ${a.mask?`if (rowMask[rowMaskOffset + index] == 0u) {
    return;
  }`:``}
  let paletteCount = min(u32(max(params[paramsOffset + 2u], 0.0)), MAXIMUM_PALETTE_COUNT);
  if (paletteCount == 0u) {
    return;
  }
    ${u?C:w(a.classCount,d!==void 0)}`})),(s.colors||s.classCounts)&&g.push(e(n,{id:`${c}-colorize`,operation:y,variant:`colorize`,bindings:[p(`classes`,f,`u32`),...s.colors?[p(`positions`,h,`f32`),p(`palette`,a.palette,`u32`)]:[],p(`params`,a.parameters,`f32`),...s.colors?[{name:`colors`,view:s.colors,type:`u32`,access:`read_write`}]:[],...s.classCounts?[{name:`counts`,view:s.classCounts,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:l,declarations:`const IS_ORDINAL: bool = ${u};
${m}`,body:`let classIndex = classes[classesOffset + index];
  let paletteCount = min(u32(max(params[paramsOffset + 2u], 0.0)), MAXIMUM_PALETTE_COUNT);
  let isValid = classIndex != NO_CLASS && classIndex < paletteCount;
  ${s.classCounts?`if (isValid) {
    atomicAdd(&counts[countsOffset + classIndex], 1u);
  }`:``}
  ${s.colors?`let noDataColor = u32(params[paramsOffset + 5u]) | (u32(params[paramsOffset + 6u]) << 16u);
  var color = noDataColor;
  if (isValid) {
    color = palette[paletteOffset + classIndex];
    let scale = u32(max(params[paramsOffset], 0.0));
    if (!IS_ORDINAL && (scale <= 4u || scale == 9u) && params[paramsOffset + 3u] == 1.0) {
      let position = positions[positionsOffset + index];
      let lower = u32(clamp(floor(position), 0.0, f32(max(paletteCount, 2u) - 2u)));
      let upper = min(lower + 1u, paletteCount - 1u);
      color = blendColors(
        palette[paletteOffset + lower],
        palette[paletteOffset + upper],
        position - f32(lower)
      );
    }
  }
  colors[colorsOffset + index] = color;`:``}`}))}return g}},C=`let code = values[valuesOffset + index];
  if (code < paletteCount) {
    classes[classesOffset + index] = code;
  }`;function w(e,t){return`var domainCount = u32(max(params[paramsOffset + 1u], 0.0));
  ${e?`let classTotal = classCountIn[classCountInOffset];
  domainCount = select(0u, min(classTotal, MAXIMUM_DOMAIN_COUNT) + 1u, classTotal > 0u);`:``}
  domainCount = min(domainCount, min(MAXIMUM_DOMAIN_COUNT, arrayLength(&domain) - domainOffset));
  if (domainCount == 0u) {
    return;
  }
  let value = ${t?`f32(values[valuesOffset + index])`:`values[valuesOffset + index]`};
  if (isNanBits(value)) {
    return;
  }
  let scale = u32(max(params[paramsOffset], 0.0));
  let isClamped = params[paramsOffset + 4u] == 1.0;
  let isExtrapolating = params[paramsOffset + 4u] == 2.0;
  let logFloor = params[paramsOffset + 7u];
  let exponent = params[paramsOffset + 8u];
  var classIndex = NO_CLASS;
  var rampPosition = 0.0;
  if (scale == 6u || scale == 7u) {
    // Threshold and quantile: count the inner edges domain[1 .. domainCount - 2] that are <= value.
    if (domainCount < 2u) {
      return;
    }
    let valueKey = getComparisonKey(value);
    var low = 1u;
    var high = domainCount - 1u;
    while (low < high) {
      let middle = (low + high) / 2u;
      if (getComparisonKey(domain[domainOffset + middle]) <= valueKey) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    classIndex = min(low - 1u, paletteCount - 1u);
  } else if (scale == 5u) {
    if (domainCount < 2u) {
      return;
    }
    var lowEdge = domain[domainOffset];
    var highEdge = domain[domainOffset + domainCount - 1u];
    var coordinate = value;
    let edgeExponent = bitcast<u32>(max(abs(lowEdge), abs(highEdge))) & 0x7f800000u;
    // Shift large endpoints before subtracting, with headroom for a normal reciprocal.
    if (edgeExponent >= 0x7e000000u && edgeExponent < 0x7f800000u) {
      lowEdge = scaleDownFloat32(lowEdge, 3u);
      highEdge = scaleDownFloat32(highEdge, 3u);
      coordinate = scaleDownFloat32(coordinate, 3u);
    }
    let span = highEdge - lowEdge;
    var t = select(0.5, (coordinate - lowEdge) / span, span != 0.0);
    if (isNanBits(t) || (!isClamped && (t < 0.0 || t > 1.0))) {
      return;
    }
    t = clamp(t, 0.0, 1.0);
    classIndex = min(u32(floor(t * f32(paletteCount))), paletteCount - 1u);
  } else if (scale <= 4u || scale == 9u) {
    if (domainCount < 2u) {
      return;
    }
    let negativeLog = domain[domainOffset] < 0.0;
    let firstStop = transformColorValue(domain[domainOffset], scale, exponent, logFloor, negativeLog);
    let lastStop = transformColorValue(domain[domainOffset + domainCount - 1u], scale, exponent, logFloor, negativeLog);
    let transformed = transformColorValue(value, scale, exponent, logFloor, negativeLog);
    if (isNanBits(firstStop) || isNanBits(lastStop)) { return; }
    // Native finite constant domains normalize to the midpoint, including zero/wrong-sign log inputs.
    let t = normalizeColorValue(transformed, firstStop, lastStop);
    if (isNanBits(t) || (!isClamped && !isExtrapolating && (t < 0.0 || t > 1.0))) {
      return;
    }
    if ((isExtrapolating || scale == 9u) &&
        ((bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u ||
         (bitcast<u32>(t) & 0x7f800000u) == 0x7f800000u)) { return; }
    if (domainCount > 2u && paletteCount == domainCount) {
      if (!isExtrapolating && t <= 0.0) {
        rampPosition = 0.0;
      } else if (!isExtrapolating && t >= 1.0) {
        rampPosition = f32(paletteCount - 1u);
      } else {
        // Select the first/last segment outside the domain, including descending domains.
        var segment = 0u;
        let descending = lastStop < firstStop;
        for (var stopIndex = 1u; stopIndex + 1u < domainCount; stopIndex++) {
          let stop = transformColorValue(domain[domainOffset + stopIndex], scale, exponent, logFloor, negativeLog);
          if (select(stop <= transformed, stop >= transformed, descending)) {
            segment = stopIndex;
          }
        }
        let segmentStart = transformColorValue(domain[domainOffset + segment], scale, exponent, logFloor, negativeLog);
        let segmentEnd = transformColorValue(domain[domainOffset + segment + 1u], scale, exponent, logFloor, negativeLog);
        var fraction = normalizeColorValue(transformed, segmentStart, segmentEnd);
        if (isNanBits(fraction)) { return; }
        if (!isExtrapolating) {
          fraction = clamp(fraction, 0.0, 1.0);
          // Preserve the legacy duplicate-stop choice unless native log was explicitly requested.
          if (segmentStart == segmentEnd && scale != 9u) { fraction = 0.0; }
        }
        rampPosition = f32(segment) + fraction;
      }
      classIndex = u32(clamp(floor(rampPosition), 0.0, f32(paletteCount - 1u)));
    } else {
      let clampedT = clamp(t, 0.0, 1.0);
      rampPosition = select(clampedT, t, isExtrapolating) * f32(paletteCount - 1u);
      classIndex = min(u32(floor(clampedT * f32(paletteCount))), paletteCount - 1u);
    }
  } else {
    return;
  }
  if ((isExtrapolating || scale == 9u) &&
      (bitcast<u32>(rampPosition) & 0x7f800000u) == 0x7f800000u) { return; }
  classes[classesOffset + index] = classIndex;
  positions[positionsOffset + index] = rampPosition;`}export{_ as n,v as r,S as t};