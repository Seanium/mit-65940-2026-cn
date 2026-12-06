// Bespoke Interactive Labs for MIT 6.5940 Fall 2026 (TinyML & Efficient AI Computing)
(function () {
  const REGISTRY = {
    'mit-quant-lab'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互实验室 · 线性仿射量化（Scale / Zero-Point / 量化误差）与 AWQ 通道缩放</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>量化位宽 N (bits)</span><span class="w-val" data-vb>4 bit</span></span><input type="range" min="2" max="8" step="1" value="4" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>权重范围上限 r_max</span><span class="w-val" data-vr>1.5</span></span><input type="range" min="0.5" max="8.0" step="0.5" value="1.5" data-r /></label>
          <label class="w-field"><span class="w-field-row"><span>AWQ 显著通道缩放 s</span><span class="w-val" data-vs>2.0×</span></span><input type="range" min="1" max="4" step="0.5" value="2" data-s /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const bEl = el.querySelector('[data-b]'), rEl = el.querySelector('[data-r]'), sEl = el.querySelector('[data-s]');
      const vb = el.querySelector('[data-vb]'), vr = el.querySelector('[data-vr]'), vs = el.querySelector('[data-vs]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const b = +bEl.value, rmax = +rEl.value, s = +sEl.value;
        vb.textContent = `${b} bit`; vr.textContent = `[-${rmax.toFixed(1)}, +${rmax.toFixed(1)}]`; vs.textContent = `${s.toFixed(1)}×`;
        const levels = Math.pow(2, b);
        const scale = (2 * rmax) / (levels - 1);
        const maxErr = scale / 2;
        const awqErrRatio = (1 / s) * 100;
        const memRatio = (16 / b).toFixed(1);
        badge.textContent = `${levels} 量化等级 · 较 FP16 压缩 ${memRatio}×`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">量化步长 Scale S</div><div class="w-kpi-val" style="color:var(--primary)">${scale.toFixed(4)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">最大舍入误差 S/2</div><div class="w-kpi-val">±${maxErr.toFixed(4)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">AWQ 相对误差缩减</div><div class="w-kpi-val" style="color:#10b981">降至 ${awqErrRatio.toFixed(0)}%</div></div>
          <div class="w-kpi"><div class="w-kpi-label">70B 模型权重显存</div><div class="w-kpi-val">${((70 * b) / 8).toFixed(1)} GB</div></div>
        `;
      }
      [bEl, rEl, sEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'mit-kv-budget'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · 长上下文 LLM KV Cache 显存与 StreamingLLM 裁剪收益</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>上下文长度 L (K tokens)</span><span class="w-val" data-vl>128 K</span></span><input type="range" min="4" max="512" step="4" value="128" data-l /></label>
          <label class="w-field"><span class="w-field-row"><span>KV 精度 (bits)</span><span class="w-val" data-vp>16 bit (FP16)</span></span><input type="range" min="4" max="16" step="4" value="16" data-p /></label>
          <label class="w-field"><span class="w-field-row"><span>GQA KV 头数 (8 / 32)</span><span class="w-val" data-vg>8 (GQA-4)</span></span><input type="range" min="4" max="32" step="4" value="8" data-g /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const lEl = el.querySelector('[data-l]'), pEl = el.querySelector('[data-p]'), gEl = el.querySelector('[data-g]');
      const vl = el.querySelector('[data-vl]'), vp = el.querySelector('[data-vp]'), vg = el.querySelector('[data-vg]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const Lk = +lEl.value, bits = +pEl.value, kvHeads = +gEl.value;
        vl.textContent = `${Lk} K`; vp.textContent = `${bits} bit`; vg.textContent = `${kvHeads} KV heads`;
        // Assume 80-layer 70B-class model, head_dim = 128
        const layers = 80, dHead = 128;
        const bytesPerTok = 2 * layers * kvHeads * dHead * (bits / 8);
        const totalGB = (bytesPerTok * Lk * 1024) / (1024 ** 3);
        const streamGB = (bytesPerTok * 4096) / (1024 ** 3); // 4 sink + 4092 window
        const h100ReadMs = (totalGB / 3.35) * 1000; // H100 3.35 TB/s
        badge.textContent = `单并发 KV 占 ${totalGB.toFixed(1)} GB · H100 单步读耗时 ${h100ReadMs.toFixed(1)} ms`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">每 Token KV 大小</div><div class="w-kpi-val">${(bytesPerTok/1024).toFixed(0)} KB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">完整 KV 显存占用</div><div class="w-kpi-val" style="color:var(--primary)">${totalGB.toFixed(2)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">StreamingLLM (4K 窗)</div><div class="w-kpi-val" style="color:#10b981">${streamGB.toFixed(2)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Decode 访存延迟地板</div><div class="w-kpi-val">${h100ReadMs.toFixed(1)} ms/tok</div></div>
        `;
      }
      [lEl, pEl, gEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
