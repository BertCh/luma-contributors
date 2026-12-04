import{s as e,w as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{g as n,u as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{t as a}from"./time-words-C7J95AWO.js";var o=2**-126;function s(e,t=new Float32Array(8)){i(`time-window-filter`,t.length>=8,`target must hold at least 8 float32 elements`);let{start:n,end:r,startFadeDuration:a,endFadeDuration:o}=e,[s,u]=c(`start`,n),[d,f]=c(`end`,r),p=l(`startFadeDuration`,a),m=l(`endFadeDuration`,o);return t.set([s,u,d,f,p,m,0,0]),t}function c(e,n){i(`time-window-filter`,Number.isFinite(n),`${e} must be finite`);let[r,a]=t(n),o=Math.fround(a);return i(`time-window-filter`,Number.isFinite(r)&&Number.isFinite(o),`${e} split lanes must be finite in float32`),i(`time-window-filter`,o===a,`${e} must be exactly representable as two float32 lanes`),[r,o]}function l(e,t){let n=t??0;i(`time-window-filter`,Number.isFinite(n)&&n>=0,`${e} must be finite and non-negative`);let r=Math.fround(n);return i(`time-window-filter`,Number.isFinite(r)&&(n===0||r>0),`${e} must remain finite in float32 and positive when supplied as positive`),i(`time-window-filter`,n===0||r>=o,`${e} must be zero or at least 2^-126 in float32`),r}var u=`// Exact double-single a >= b. Backends with fast-math may reassociate the sum above and drop the
// low parts, so acceptance compares the high parts first and uses the low parts only on ties.
fn isTimeAtLeast(aHigh: f32, aLow: f32, bHigh: f32, bLow: f32) -> bool {
  return aHigh > bHigh || (aHigh == bHigh && aLow >= bLow);
}`,d=`
fn getTimeLaneOrderKey(bits: u32) -> u32 {
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn isTimeBitsAtLeast(aHigh: u32, aLow: u32, bHigh: u32, bLow: u32) -> bool {
  if ((aHigh & 0x7fffffffu) > 0x7f800000u || (aLow & 0x7fffffffu) > 0x7f800000u ||
      (bHigh & 0x7fffffffu) > 0x7f800000u || (bLow & 0x7fffffffu) > 0x7f800000u) { return false; }
  let firstHigh = getTimeLaneOrderKey(aHigh);
  let secondHigh = getTimeLaneOrderKey(bHigh);
  return firstHigh > secondHigh || (firstHigh == secondHigh && getTimeLaneOrderKey(aLow) >= getTimeLaneOrderKey(bLow));
}`;function f(t,i){let a=[],o=i.timestamps.format===`uint32x2`;p(i,o);let s=n(i.timestamps),c=r(i.timestamps),l=(e,t)=>e?r(e)[t]:void 0;for(let[n,r]of c.entries()){if(r.length===0)continue;let c=l(i.timestampsLow,n),u=l(i.endTimestamps,n),f=l(i.endTimestampsLow,n),p=l(i.fadeWeights,n),h=l(i.clipFractions,n);if(o){a.push(m(t,i,n,s,r,l));continue}let g=[{name:`params`,view:i.window,type:`u32`,access:`read`},{name:`startHigh`,view:r,type:`u32`,access:`read`}];c&&g.push({name:`startLow`,view:c,type:`u32`,access:`read`}),u&&g.push({name:`endHigh`,view:u,type:`u32`,access:`read`}),f&&g.push({name:`endLow`,view:f,type:`u32`,access:`read`}),g.push({name:`outputMask`,view:l(i.mask,n),type:`u32`,access:`read_write`}),p&&g.push({name:`outputWeights`,view:p,type:`f32`,access:`read_write`}),h&&g.push({name:`outputClip`,view:h,type:`f32`,access:`read_write`});let _=f?`bitcast<f32>(endLow[endLowOffset + index])`:u?`0.0`:`rowStartLow`;a.push(e(t,{id:s?`${i.id}-chunk-${n}`:i.id,operation:`GPUTimeWindowFilter`,variant:`classify`,bindings:g,invocationCount:r.length,declarations:`
// Double-single difference (aHigh + aLow) - (bHigh + bLow). High parts are subtracted first so
// nearby large epoch values cancel exactly before the small low parts are added. The result is
// used for fade and clip ratios, where rounding is harmless.
fn timeDifference(aHigh: f32, aLow: f32, bHigh: f32, bLow: f32) -> f32 {
  return (aHigh - bHigh) + (aLow - bLow);
}

${d}`,body:`
  let windowStartHighBits = params[paramsOffset + 0u];
  let windowStartHigh = bitcast<f32>(windowStartHighBits);
  let windowStartLowBits = params[paramsOffset + 1u];
  let windowStartLow = bitcast<f32>(windowStartLowBits);
  let windowEndHighBits = params[paramsOffset + 2u];
  let windowEndHigh = bitcast<f32>(windowEndHighBits);
  let windowEndLowBits = params[paramsOffset + 3u];
  let windowEndLow = bitcast<f32>(windowEndLowBits);
  let startFade = bitcast<f32>(params[paramsOffset + 4u]);
  let endFade = bitcast<f32>(params[paramsOffset + 5u]);

  let rowStartHighBits = startHigh[startHighOffset + index];
  let rowStartHigh = bitcast<f32>(rowStartHighBits);
  let rowStartLowBits = ${c?`startLow[startLowOffset + index]`:`0u`};
  let rowStartLow = bitcast<f32>(rowStartLowBits);
  let rowEndHighBits = ${u?`endHigh[endHighOffset + index]`:`rowStartHighBits`};
  let rowEndLowBits = ${f?`endLow[endLowOffset + index]`:u?`0u`:`rowStartLowBits`};
  let rowEndHigh = bitcast<f32>(rowEndHighBits);
  let rowEndLow = ${_};

  // Ordered comparisons are false for NaN, so NaN rows are rejected. A reversed window
  // (end < start) accepts nothing, interval rows included (B-13).
  let endAfterWindowStart = timeDifference(rowEndHigh, rowEndLow, windowStartHigh, windowStartLow);
  let startBeforeWindowEnd = timeDifference(windowEndHigh, windowEndLow, rowStartHigh, rowStartLow);
  let accepted =
    isTimeBitsAtLeast(windowEndHighBits, windowEndLowBits, windowStartHighBits, windowStartLowBits) &&
    isTimeBitsAtLeast(rowEndHighBits, rowEndLowBits, windowStartHighBits, windowStartLowBits) &&
    isTimeBitsAtLeast(windowEndHighBits, windowEndLowBits, rowStartHighBits, rowStartLowBits);
  outputMask[outputMaskOffset + index] = select(0u, 1u, accepted);
  ${p?`var startRamp = 1.0;
  if (startFade > 0.0) { startRamp = clamp(endAfterWindowStart / startFade, 0.0, 1.0); }
  var endRamp = 1.0;
  if (endFade > 0.0) { endRamp = clamp(startBeforeWindowEnd / endFade, 0.0, 1.0); }
  outputWeights[outputWeightsOffset + index] = select(0.0, min(startRamp, endRamp), accepted);`:``}
  ${h?`let duration = timeDifference(rowEndHigh, rowEndLow, rowStartHigh, rowStartLow);
  var clipStart = 0.0;
  var clipEnd = 1.0;
  if (duration > 0.0) {
    clipStart = clamp(timeDifference(windowStartHigh, windowStartLow, rowStartHigh, rowStartLow) / duration, 0.0, 1.0);
    clipEnd = clamp(startBeforeWindowEnd / duration, 0.0, 1.0);
  }
  outputClip[outputClipOffset + 2u * index] = select(0.0, clipStart, accepted);
  outputClip[outputClipOffset + 2u * index + 1u] = select(0.0, clipEnd, accepted);`:``}`}))}return a}function p(e,t){let{id:n}=e;if(e.endTimestamps&&e.endTimestamps.format===`uint32x2`!==t)throw Error(`${n} endTimestamps must have the same format as timestamps`);if(t){if(e.timestampsLow||e.endTimestampsLow)throw Error(`${n} timestampsLow and endTimestampsLow require float32 timestamps`);if(e.window.format!==`uint32`)throw Error(`${n} uint32x2 word timestamps require a packed uint32 word window`);if(e.window.length<8)throw Error(`${n} word window must hold 8 uint32 values`)}else{if(e.window.format!==`float32`)throw Error(`${n} float32 timestamps require a float32 window`);if(e.window.length<8)throw Error(`${n} window must hold 8 float32 values`)}}function m(t,n,r,i,o,s){let c=s(n.endTimestamps,r),l=s(n.fadeWeights,r),u=s(n.clipFractions,r),d=[{name:`params`,view:n.window,type:`u32`,access:`read`},{name:`startWords`,view:o,type:`u32`,access:`read`}];return c&&d.push({name:`endWords`,view:c,type:`u32`,access:`read`}),d.push({name:`outputMask`,view:s(n.mask,r),type:`u32`,access:`read_write`}),l&&d.push({name:`outputWeights`,view:l,type:`f32`,access:`read_write`}),u&&d.push({name:`outputClip`,view:u,type:`f32`,access:`read_write`}),e(t,{id:i?`${n.id}-chunk-${r}`:n.id,operation:`GPUTimeWindowFilter`,variant:`classify-words`,bindings:d,invocationCount:o.length,declarations:a,body:`
  let windowStart = vec2<u32>(params[paramsOffset + 0u], params[paramsOffset + 1u]);
  let windowEnd = vec2<u32>(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let windowStartFraction = bitcast<f32>(params[paramsOffset + 4u]);
  let windowEndFraction = bitcast<f32>(params[paramsOffset + 5u]);
  let startFade = bitcast<f32>(params[paramsOffset + 6u]);
  let endFade = bitcast<f32>(params[paramsOffset + 7u]);

  let rowStart = vec2<u32>(
    startWords[startWordsOffset + 2u * index],
    startWords[startWordsOffset + 2u * index + 1u]
  );
  ${c?`let rowEnd = vec2<u32>(
    endWords[endWordsOffset + 2u * index],
    endWords[endWordsOffset + 2u * index + 1u]
  );`:`let rowEnd = rowStart;`}

  let endAfterWindowStart = timeWordsDifference(rowEnd, 0.0, windowStart, windowStartFraction);
  let startBeforeWindowEnd = timeWordsDifference(windowEnd, windowEndFraction, rowStart, 0.0);
  // A reversed window (end < start) accepts nothing, interval rows included (B-13).
  let accepted =
    isTimeWordsAtLeast(windowEnd, windowEndFraction, windowStart, windowStartFraction) &&
    isTimeWordsAtLeast(rowEnd, 0.0, windowStart, windowStartFraction) &&
    isTimeWordsAtLeast(windowEnd, windowEndFraction, rowStart, 0.0);
  outputMask[outputMaskOffset + index] = select(0u, 1u, accepted);
  ${l?`var startRamp = 1.0;
  if (startFade > 0.0) { startRamp = clamp(endAfterWindowStart / startFade, 0.0, 1.0); }
  var endRamp = 1.0;
  if (endFade > 0.0) { endRamp = clamp(startBeforeWindowEnd / endFade, 0.0, 1.0); }
  outputWeights[outputWeightsOffset + index] = select(0.0, min(startRamp, endRamp), accepted);`:``}
  ${u?`let duration = timeWordsDifference(rowEnd, 0.0, rowStart, 0.0);
  var clipStart = 0.0;
  var clipEnd = 1.0;
  if (duration > 0.0) {
    clipStart = clamp(timeWordsDifference(windowStart, windowStartFraction, rowStart, 0.0) / duration, 0.0, 1.0);
    clipEnd = clamp(startBeforeWindowEnd / duration, 0.0, 1.0);
  }
  outputClip[outputClipOffset + 2u * index] = select(0.0, clipStart, accepted);
  outputClip[outputClipOffset + 2u * index + 1u] = select(0.0, clipEnd, accepted);`:``}`})}export{s as i,d as n,f as r,u as t};