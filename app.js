/* Interactive frontend controller for the ACG 2026 Billiards Project Website.
 * Single-source-of-truth hydration from data/metrics.json, zero external CDNs.
 */
(function () {
  'use strict';

  const $ = id => document.getElementById(id);

  // ---------- 1. Before / After Interactive Comparison Sliders ----------
  const SLIDER_CASES = [
    {
      id: 'w10',
      label: 'Canonical 降噪 (2 spp)',
      leftSrc: 'assets/sliders/raw_2spp.jpg',
      rightSrc: 'assets/sliders/w10_2spp.jpg',
      leftTag: 'Raw 2-spp 基线 (34.2 FPS · NF-RMSE 0.02186)',
      rightTag: 'Wave-10 Main 2-spp (122.7 FPS · MSE −98.1%)',
      desc: '同一帧 Canonical 2-spp 路径追踪：左为裸蒙特卡洛基线，右为 Wave-10（双流拆分 + 历史感知 SVGF ds=4 + Arvo-Stokes CV + 几何认证可见性快速路径）。现场按 D 键可实时切换。',
    },
    {
      id: 'lhf_svgf',
      label: 'LHF 4 玻璃球降噪 (2 spp)',
      leftSrc: 'assets/sliders/lhf_raw_2spp.jpg',
      rightSrc: 'assets/sliders/lhf_w10_2spp.jpg',
      leftTag: 'LHF Raw 2-spp (31.3 FPS · sRGB RMSE 0.0614)',
      rightTag: 'LHF Wave-10 SVGF (43.1 FPS · MSE −91.9%)',
      desc: '独立展示场景（-DACG_SCENE_LHF=1，1.5× 球径 + 4 颗玻璃球 {1,6,9,14} + 4 条 0.24 m 库边短线光）：H100 720p 实测 Wave-10 SVGF 将 MSE 压降 91.9% 且帧率反超 +38%。',
    },
    {
      id: 'canon_vs_lhf',
      label: 'Canonical vs LHF 场景 (256 spp)',
      leftSrc: 'assets/sliders/canon_gt_256.jpg',
      rightSrc: 'assets/sliders/lhf_gt_256.jpg',
      leftTag: 'Canonical 官方 9 尺球台 (ACG_SCENE_LHF=0 · 256 spp)',
      rightTag: '刘海峰 LHF 4 玻璃+4 边灯 (ACG_SCENE_LHF=1 · 256 spp)',
      desc: '同一套最终合流内核（v1.1.0-oral，默认与 v1.0.3 0 字节一致）编译期零开销切换：左为官方 9 尺规范基准，右为 1.5× 球径 + 4 玻璃球 + 四边中点短线光展示配置。',
    },
    {
      id: 'sss',
      label: '3D 随机游走 RGB SSS',
      leftSrc: 'assets/sliders/sss_off.jpg',
      rightSrc: 'assets/sliders/sss_on.jpg',
      leftTag: '常规不透明球体 (ACG_SSS=0)',
      rightTag: '分通道 RGB 随机游走 SSS + Exit-NEE Hero-MIS',
      desc: '微距特写：开启 ACG_SSS=1 后，母球呈现暖象牙透光边缘，绿球呈翡翠半透明次表面散射，出口 Hero-Channel MIS 将峰值方差从 77.6 压至 2.9。',
    },
    {
      id: 'disp',
      label: 'Cauchy 光谱色散',
      leftSrc: 'assets/sliders/disp_off.jpg',
      rightSrc: 'assets/sliders/disp_on.jpg',
      leftTag: '固定折射率玻璃球 (ACG_DISPERSION=0)',
      rightTag: 'Cauchy 380–700 nm 连续光谱色散 (ACG_DISPERSION=1)',
      desc: '微距特写：对 6 号水晶玻璃球连续采样可见光波长，按 Cauchy 公式计算波长相关折射率，劈出真实的蓝紫-橙红焦散色散带。',
    },
    {
      id: 'toon',
      label: '卡通渲染 + Sobel 描边',
      leftSrc: 'assets/sliders/photo_base.jpg',
      rightSrc: 'assets/sliders/toon_sobel.jpg',
      leftTag: '写实物理路径追踪 (默认)',
      rightTag: '4-Band 卡通着色 + 深度/法线 Sobel & ID 墨线 (ACG_TOON=1)',
      desc: '同一场景一键切换非真实感风格化：3 阶分档着色 + 琥珀玻璃 9 号球保留通透质感 + 深度/法线双通道 Sobel 抗锯齿描边。',
    },
    {
      id: 'hdr',
      label: 'HDR 2D-CDF 环境天空盒',
      leftSrc: 'assets/sliders/photo_base.jpg',
      rightSrc: 'assets/sliders/hdr_skybox.jpg',
      leftTag: '室内球房双光源 (默认)',
      rightTag: '程序 HDR 天空盒 + 2D-CDF 重要性采样 (ACG_HDR_ENV=1)',
      desc: '金属球与玻璃球清晰反射高动态范围天空与太阳圆盘，并结合 2D-CDF 重要性采样与 MIS 抑制高光萤火虫。',
    },
  ];

  function initCompareSlider() {
    const tabs = $('slider-tabs');
    const stage = $('compare-stage');
    const imgLeft = $('compare-left');
    const imgRight = $('compare-right');
    const tagLeft = $('compare-tag-left');
    const tagRight = $('compare-tag-right');
    const divider = $('compare-divider');
    const handle = $('compare-handle');
    const desc = $('compare-desc-text');
    if (!tabs || !stage) return;

    let ratio = 0.5;
    function setSplit(r) {
      ratio = Math.max(0.02, Math.min(0.98, r));
      const pct = (ratio * 100).toFixed(2) + '%';
      imgLeft.style.clipPath = `inset(0 ${(100 - ratio * 100).toFixed(2)}% 0 0)`;
      divider.style.left = pct;
      handle.style.left = pct;
    }

    function selectCase(c) {
      imgLeft.src = c.leftSrc;
      imgRight.src = c.rightSrc;
      tagLeft.textContent = c.leftTag;
      tagRight.textContent = c.rightTag;
      desc.textContent = c.desc;
      for (const b of tabs.querySelectorAll('button')) {
        b.classList.toggle('active', b.dataset.case === c.id);
      }
      setSplit(0.5);
    }

    for (const c of SLIDER_CASES) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'pill-btn';
      btn.dataset.case = c.id;
      btn.textContent = c.label;
      btn.addEventListener('click', () => selectCase(c));
      tabs.appendChild(btn);
    }

    let dragging = false;
    function updateFromClientX(clientX) {
      const rect = stage.getBoundingClientRect();
      if (rect.width > 0) setSplit((clientX - rect.left) / rect.width);
    }
    stage.addEventListener('pointerdown', e => {
      dragging = true;
      stage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });
    stage.addEventListener('pointermove', e => {
      if (dragging) updateFromClientX(e.clientX);
    });
    const endDrag = e => {
      if (!dragging) return;
      dragging = false;
      if (stage.hasPointerCapture(e.pointerId)) stage.releasePointerCapture(e.pointerId);
    };
    stage.addEventListener('pointerup', endDrag);
    stage.addEventListener('pointercancel', endDrag);

    selectCase(SLIDER_CASES[0]);
  }

  // ---------- 2. Interactive 19-Config H100 Ablation Explorer ----------
  const CASE_ORDER = [
    'C0_raw_2spp', 'C1_def_svgf_2spp', 'C3_w10_main_2spp', 'C4_w10_fast_1spp', 'C5_w10_hq_2spp',
    'L01_no_sample_split', 'L02_no_amortize', 'L03_no_rt_adaptive', 'L04_sah_bvh',
    'L05_no_analytic_penumbra', 'L06_no_selective_rr', 'L07_no_direct_split',
    'L08_no_glass_split', 'L09_no_oracles', 'L10_no_area_cv', 'L11_no_stbn',
    'L12_no_sp4', 'L13_no_ball_reproj', 'L14_no_svgf',
  ];

  const SHORT_LABELS = {
    C0_raw_2spp: 'C0 Raw 2-spp 基线',
    C1_def_svgf_2spp: 'C1 Raw + 默认 SVGF',
    C3_w10_main_2spp: 'C3 Wave-10 主 Ckpt',
    C4_w10_fast_1spp: 'C4 Wave-10 Fast (1spp)',
    C5_w10_hq_2spp: 'C5 Wave-10 HQ (无分摊)',
    L01_no_sample_split: 'L01 关双流样本拆分',
    L02_no_amortize: 'L02 关 4-Phase 静态分摊',
    L03_no_rt_adaptive: 'L03 关 RT-Adaptive SPP',
    L04_sah_bvh: 'L04 启用 auto + SAH BVH',
    L05_no_analytic_penumbra: 'L05 关半影解析软阴影',
    L06_no_selective_rr: 'L06 关 Cauchy-Schwarz RR',
    L07_no_direct_split: 'L07 关直间分离 SVGF ds=4',
    L08_no_glass_split: 'L08 关玻璃 Fresnel 分裂',
    L09_no_oracles: 'L09 关认证可见性神谕',
    L10_no_area_cv: 'L10 关 Arvo-Stokes CV',
    L11_no_stbn: 'L11 关双跳蓝噪声 STBN',
    L12_no_sp4: 'L12 关 sp=4 尾迹/光晕',
    L13_no_ball_reproj: 'L13 关移动球 Karis 重投影',
    L14_no_svgf: 'L14 关全部 GPU-SVGF',
  };

  function initAblationExplorer(metrics) {
    const cases = metrics.ablation.cases;
    const container = $('ablation-view');
    const tabs = $('ablation-tabs');
    const tooltip = $('chart-tooltip');
    if (!container || !tabs) return;

    // Hydrate KPI cards from single source of truth
    const c3 = cases.C3_w10_main_2spp;
    const c4 = cases.C4_w10_fast_1spp;
    const c5 = cases.C5_w10_hq_2spp;
    const l04 = cases.L04_sah_bvh;
    const w10 = metrics.wave10;
    const peakFast = (w10.runs && w10.runs.w10_fast_720p60) ? w10.runs.w10_fast_720p60.fps : c4.t60_fps;
    if ($('kpi-fast-fps')) $('kpi-fast-fps').textContent = `${peakFast.toFixed(1)} FPS`;
    if ($('kpi-sah-fps')) $('kpi-sah-fps').textContent = `${l04.t60_fps.toFixed(1)} FPS`;
    if ($('kpi-hq-rmse')) $('kpi-hq-rmse').textContent = `${c5.nf_rmse.toFixed(5)}`;
    if ($('kpi-hq-mse')) $('kpi-hq-mse').textContent = `MSE −${c5.mse_red_vs_raw_pct.toFixed(1)}% vs Raw · Main ${c3.t60_fps.toFixed(1)} FPS`;

    function showTip(e, id) {
      const c = cases[id];
      const r = c.regions_f27_rmse;
      tooltip.innerHTML =
        `<strong>${SHORT_LABELS[id] || id}</strong>` +
        `<div>帧耗时：<span class="mono">${c.t60_p50_ms.toFixed(2)} ms (${c.t60_fps.toFixed(1)} FPS)</span> (${c.delta_t60_pct >= 0 ? '+' : ''}${c.delta_t60_pct.toFixed(1)}%)</div>` +
        `<div>NF-RMSE：<span class="mono">${(c.nf_rmse * 1e3).toFixed(2)}×1e-3</span> (${c.delta_rmse_pct >= 0 ? '+' : ''}${c.delta_rmse_pct.toFixed(1)}%)</div>` +
        `<div>Flicker：<span class="mono">${(c.flicker * 1e3).toFixed(2)}×1e-3</span> (${c.delta_flicker_pct >= 0 ? '+' : ''}${c.delta_flicker_pct.toFixed(1)}%)</div>` +
        `<div style="margin-top:4px;color:#9eb5aa;">四分区 (×1e-3)：台布 ${(r.felt * 1e3).toFixed(2)} · 木轨 ${(r.timber * 1e3).toFixed(2)} · 地板 ${(r.floor * 1e3).toFixed(2)} · 球区 ${(r.ball_roi * 1e3).toFixed(2)}</div>`;
      tooltip.style.display = 'block';
      const x = Math.min(window.innerWidth - 320, e.clientX + 16);
      const y = Math.min(window.innerHeight - 150, e.clientY + 14);
      tooltip.style.left = `${Math.max(10, x)}px`;
      tooltip.style.top = `${Math.max(10, y)}px`;
    }
    function hideTip() { tooltip.style.display = 'none'; }

    function renderBarChart(ids, metricKey, title, unit, colorFn, maxClamp = null) {
      const rows = ids.map(id => ({ id, val: cases[id][metricKey], c: cases[id] }));
      rows.sort((a, b) => b.val - a.val);
      const maxPos = Math.max(10, ...rows.map(r => Math.min(maxClamp || 1e9, Math.max(0, r.val))));
      const minNeg = Math.min(0, ...rows.map(r => r.val));
      const span = maxPos - minNeg;
      const W = 940, leftPad = 235, rightPad = 105, rowH = 34, topPad = 36;
      const plotW = W - leftPad - rightPad;
      const H = topPad + rows.length * rowH + 20;
      const zeroX = leftPad + (-minNeg / span) * plotW;

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${title}" style="max-width:${W}px;display:block;margin:0 auto;">`;
      svg += `<text x="${leftPad}" y="20" fill="#9eb5aa" font-size="12.5" font-weight="600">${title}</text>`;
      svg += `<line x1="${zeroX.toFixed(1)}" y1="${topPad - 6}" x2="${zeroX.toFixed(1)}" y2="${H - 12}" stroke="rgba(255,255,255,0.28)" stroke-width="1.2"/>`;

      rows.forEach((row, idx) => {
        const y = topPad + idx * rowH;
        const clamped = maxClamp ? Math.min(maxClamp, row.val) : row.val;
        const xVal = leftPad + ((clamped - minNeg) / span) * plotW;
        const bx = Math.min(zeroX, xVal);
        const bw = Math.max(2, Math.abs(xVal - zeroX));
        const fill = colorFn(row.id, row.val);
        const sign = row.val > 0 ? '+' : '';
        const lbl = `${sign}${row.val.toFixed(1)}${unit}`;
        const textX = row.val >= 0 ? xVal + 8 : zeroX + 8;

        svg += `<g class="bar-row" data-id="${row.id}" style="cursor:pointer;">`;
        svg += `<rect x="0" y="${y}" width="${W}" height="${rowH - 2}" fill="transparent"/>`;
        svg += `<text x="${leftPad - 10}" y="${y + 20}" text-anchor="end" fill="#e2eee8" font-size="12.5">${SHORT_LABELS[row.id]}</text>`;
        svg += `<rect x="${bx.toFixed(1)}" y="${y + 6}" width="${bw.toFixed(1)}" height="${rowH - 14}" rx="5" fill="${fill}"/>`;
        svg += `<text x="${textX.toFixed(1)}" y="${y + 20}" fill="#e2eee8" font-size="12" font-family="SF Mono, ui-monospace, monospace">${lbl}</text>`;
        svg += `</g>`;
      });
      svg += `</svg>`;
      container.innerHTML = `<div class="chart-wrap">${svg}</div>`;
      for (const g of container.querySelectorAll('.bar-row')) {
        g.addEventListener('mousemove', e => showTip(e, g.dataset.id));
        g.addEventListener('mouseleave', hideTip);
      }
    }

    function renderSubregions() {
      const ids = ['C3_w10_main_2spp', 'C5_w10_hq_2spp', 'L09_no_oracles', 'L07_no_direct_split', 'L03_no_rt_adaptive', 'L08_no_glass_split', 'L10_no_area_cv', 'L11_no_stbn'];
      const regs = [
        ['felt', '台布 Felt', '#10b981'],
        ['timber', '木轨 Timber', '#e0ad4f'],
        ['floor', '地板 Floor', '#38bdf8'],
        ['ball_roi', '球区 Ball ROI', '#f87171'],
      ];
      const W = 940, leftPad = 225, rightPad = 40, topPad = 44, groupH = 56;
      const plotW = W - leftPad - rightPad;
      const maxVal = 10.0; // 10e-3
      const H = topPad + ids.length * groupH + 20;

      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block;margin:0 auto;">`;
      // Legend
      regs.forEach(([, label, col], idx) => {
        const lx = leftPad + idx * 165;
        svg += `<rect x="${lx}" y="10" width="12" height="12" rx="3" fill="${col}"/>`;
        svg += `<text x="${lx + 18}" y="20" fill="#d5e5de" font-size="12">${label} (×1e-3)</text>`;
      });

      ids.forEach((id, idx) => {
        const gy = topPad + idx * groupH;
        const r = cases[id].regions_f27_rmse;
        svg += `<g class="bar-row" data-id="${id}" style="cursor:pointer;">`;
        svg += `<rect x="0" y="${gy}" width="${W}" height="${groupH - 4}" fill="${id === 'C3_w10_main_2spp' ? 'rgba(16,185,129,0.08)' : 'transparent'}" rx="6"/>`;
        svg += `<text x="${leftPad - 10}" y="${gy + 28}" text-anchor="end" fill="#eef5f1" font-size="12.5" font-weight="${id === 'C3_w10_main_2spp' ? '700' : '400'}">${SHORT_LABELS[id]}</text>`;
        regs.forEach(([key, , col], ridx) => {
          const val = r[key] * 1e3;
          const by = gy + 4 + ridx * 11.5;
          const bw = Math.max(2, (Math.min(maxVal, val) / maxVal) * plotW);
          svg += `<rect x="${leftPad}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="9" rx="2.5" fill="${col}"/>`;
          svg += `<text x="${(leftPad + bw + 6).toFixed(1)}" y="${(by + 8.5).toFixed(1)}" fill="#9eb5aa" font-size="10.5" font-family="SF Mono, ui-monospace, monospace">${val.toFixed(2)}</text>`;
        });
        svg += `</g>`;
      });
      svg += `</svg>`;
      container.innerHTML = `<div class="chart-wrap">${svg}</div>`;
      for (const g of container.querySelectorAll('.bar-row')) {
        g.addEventListener('mousemove', e => showTip(e, g.dataset.id));
        g.addEventListener('mouseleave', hideTip);
      }
    }

    let sortCol = null, sortAsc = true;
    function renderTable() {
      const ids = CASE_ORDER.slice();
      if (sortCol) {
        ids.sort((a, b) => {
          const va = cases[a][sortCol], vb = cases[b][sortCol];
          return sortAsc ? va - vb : vb - va;
        });
      }
      const rowsHtml = ids.map(id => {
        const c = cases[id];
        const r = c.regions_f27_rmse;
        const cls = id === 'C3_w10_main_2spp' ? 'main-row' : (id === 'L04_sah_bvh' ? 'win-row' : '');
        const dt = `${c.delta_t60_pct >= 0 ? '+' : ''}${c.delta_t60_pct.toFixed(1)}%`;
        const dr = `${c.delta_rmse_pct >= 0 ? '+' : ''}${c.delta_rmse_pct.toFixed(1)}%`;
        return `<tr class="${cls}">
          <td class="mono">${id}</td>
          <td>${SHORT_LABELS[id]}</td>
          <td class="mono">${c.t60_p50_ms.toFixed(2)}</td>
          <td class="mono">${dt}</td>
          <td class="mono">${c.t60_fps.toFixed(1)}</td>
          <td class="mono">${(c.nf_rmse * 1e3).toFixed(2)}</td>
          <td class="mono">${dr}</td>
          <td class="mono">${(c.flicker * 1e3).toFixed(2)}</td>
          <td class="mono">${(r.felt * 1e3).toFixed(2)} / ${(r.timber * 1e3).toFixed(2)} / ${(r.floor * 1e3).toFixed(2)} / ${(r.ball_roi * 1e3).toFixed(2)}</td>
        </tr>`;
      }).join('');
      container.innerHTML = `
        <div class="table-scroll">
          <table class="data-table">
            <thead><tr>
              <th>Config ID</th>
              <th>说明</th>
              <th data-sort="t60_p50_ms">720p60 ms ⇅</th>
              <th data-sort="delta_t60_pct">Δ Time ⇅</th>
              <th data-sort="t60_fps">FPS ⇅</th>
              <th data-sort="nf_rmse">NF-RMSE (×1e-3) ⇅</th>
              <th data-sort="delta_rmse_pct">Δ RMSE ⇅</th>
              <th data-sort="flicker">Flicker (×1e-3) ⇅</th>
              <th>Felt / Timber / Floor / Ball</th>
            </tr></thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>`;
      for (const th of container.querySelectorAll('th[data-sort]')) {
        th.addEventListener('click', () => {
          const col = th.dataset.sort;
          if (sortCol === col) sortAsc = !sortAsc;
          else { sortCol = col; sortAsc = true; }
          renderTable();
        });
      }
    }

    const modes = {
      speed: () => renderBarChart(
        ['L03_no_rt_adaptive', 'L01_no_sample_split', 'L06_no_selective_rr', 'L02_no_amortize', 'L05_no_analytic_penumbra', 'L04_sah_bvh', 'C4_w10_fast_1spp', 'C5_w10_hq_2spp'],
        'delta_t60_pct',
        '速度消融：单独关闭某模块后的 720p60 帧耗时变化（正值 = 关闭后变慢，负值 = 更快）',
        '%',
        (id, v) => id === 'L04_sah_bvh' || id === 'C4_w10_fast_1spp' ? '#10b981' : (v > 30 ? '#e0ad4f' : '#38bdf8')
      ),
      quality: () => renderBarChart(
        ['L14_no_svgf', 'L09_no_oracles', 'L07_no_direct_split', 'L03_no_rt_adaptive', 'L08_no_glass_split', 'L11_no_stbn', 'L10_no_area_cv', 'L05_no_analytic_penumbra', 'L13_no_ball_reproj', 'L12_no_sp4', 'L01_no_sample_split', 'L04_sah_bvh'],
        'delta_rmse_pct',
        '画质消融：单独关闭某模块后的 NF-RMSE 劣化幅度（正值 = 关闭后噪声飙升，L14 截断显示 +444.9%）',
        '%',
        (id, v) => v > 40 ? '#f87171' : (v > 5 ? '#e0ad4f' : '#10b981'),
        120
      ),
      subregions: renderSubregions,
      table: renderTable,
    };

    tabs.addEventListener('click', e => {
      const btn = e.target.closest('button[data-mode]');
      if (!btn) return;
      for (const b of tabs.querySelectorAll('button')) b.classList.toggle('active', b === btn);
      modes[btn.dataset.mode]();
    });
    modes.speed();
  }

  // ---------- 3. Lightbox Zoom + Copy-to-Clipboard ----------
  function initLightbox() {
    const box = $('lightbox');
    const img = $('lightbox-img');
    const cap = $('lightbox-caption');
    const closeBtn = $('lightbox-close');
    if (!box) return;
    function open(src, caption) {
      img.src = src;
      cap.textContent = caption || '';
      box.classList.add('open');
    }
    function close() { box.classList.remove('open'); }
    document.addEventListener('click', e => {
      const target = e.target.closest('[data-zoom]');
      if (target) open(target.dataset.zoom || target.src, target.dataset.caption || target.alt || '');
    });
    closeBtn.addEventListener('click', close);
    box.addEventListener('click', e => { if (e.target === box) close(); });
    window.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
  }

  function initCopyButtons() {
    for (const btn of document.querySelectorAll('[data-copy]')) {
      btn.addEventListener('click', async () => {
        const pre = btn.parentElement.querySelector('code');
        if (!pre) return;
        try {
          await navigator.clipboard.writeText(pre.textContent);
          const old = btn.textContent;
          btn.textContent = '已复制 ✓';
          setTimeout(() => { btn.textContent = old; }, 1600);
        } catch (_) {
          btn.textContent = '复制失败';
        }
      });
    }
  }

  // ---------- Bootstrap ----------
  initCompareSlider();
  initLightbox();
  initCopyButtons();

  fetch('data/metrics.json', { cache: 'no-cache' })
    .then(r => { if (!r.ok) throw Error(`HTTP ${r.status}`); return r.json(); })
    .then(initAblationExplorer)
    .catch(err => {
      console.error('Failed to load metrics.json:', err);
      const c = $('ablation-view');
      if (c) c.innerHTML = '<p style="color:#f87171;">未能加载 data/metrics.json。</p>';
    });
})();
