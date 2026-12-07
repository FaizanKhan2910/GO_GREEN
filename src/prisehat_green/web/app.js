(() => {
  const $ = (id) => document.getElementById(id);
  const config = window.PRISEHAT_CONFIG || {};
  let apiBase = (config.apiBase || '').replace(/\/$/, '');
  let apiKey = config.apiKey || '';
  const locationApi = window.PrisehatLocation || null;

  const form = $('analysis-form');
  const fileInput = $('image');
  const dropZone = $('drop-zone');
  const preview = $('preview');
  const dropTitle = $('drop-title');
  const fileName = $('file-name');
  const sensorSelect = $('sensor-type');
  const externalRefInput = $('external-ref');
  const latInput = $('latitude');
  const lonInput = $('longitude');
  const wardInput = $('ward');
  const useLocationBtn = $('use-location');
  const locationStatus = $('location-status');
  const analyseBtn = $('analyse');
  const buttonLabel = analyseBtn.querySelector('.button-label');
  const errorBox = $('error');
  const confirmation = $('confirmation');
  const loadingSkeleton = $('loading-skeleton');
  const emptyState = $('empty-state');
  const dashboard = $('dashboard');
  const historySelect = $('history-select');
  const serverStatus = $('server-status');
  let backendConnected = false;

  // Explorer DOM
  const layerTabsEl = $('layer-tabs');
  const stageViewport = $('stage-viewport');
  const stageTransform = $('stage-transform');
  const stageBase = $('stage-base');
  const stageOverlayClip = $('stage-overlay-clip');
  const stageLayer = $('stage-layer');
  const compareDivider = $('compare-divider');
  const regionHighlight = $('region-highlight');
  const layerLegendEl = $('layer-legend');
  const toggleCompareBtn = $('toggle-compare');
  const downloadActiveBtn = $('download-active-layer');
  const zoomOutBtn = $('zoom-out');
  const zoomInBtn = $('zoom-in');
  const zoomResetBtn = $('zoom-reset');
  const zoomReadout = $('zoom-readout');
  const opacityGroup = $('opacity-group');
  const opacityInput = $('layer-opacity');
  const opacityReadout = $('opacity-readout');
  const compareGroup = $('compare-group');
  const compareInput = $('compare-slider');
  const compareReadout = $('compare-readout');
  const regionsListEl = $('regions-list');
  const regionGranularityEl = $('region-granularity');
  const regionNoteEl = $('region-note');
  const exportErrorEl = $('export-error');

  let selectedFile = null;
  let previewUrl = null;
  let currentResult = null;
  let activeLayerKey = 'overlay';
  let compareMode = false;
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let isPanning = false;
  let panStart = { x: 0, y: 0 };
  let selectedRegionId = null;
  let locationSourceValue = null;
  let locationAccuracyValue = null;
  let wardsGeoJson = null;
  const layerBlobUrls = new Map();

  const LAYERS = [
    { key: 'original', label: 'Original', filename: 'original.jpg', blendable: false },
    { key: 'overlay', label: 'Overlay', filename: 'overlay.png', blendable: true },
    { key: 'mask', label: 'Vegetation Mask', filename: 'mask.png', blendable: true },
    { key: 'segmentation', label: 'Segmentation', filename: 'segmentation.png', blendable: true },
    { key: 'instances', label: 'Instance Map', filename: 'instances.png', blendable: true },
    { key: 'contours', label: 'Contours', filename: 'contours.png', blendable: true },
    { key: 'density', label: 'Density Map', filename: 'density.png', blendable: true },
    { key: 'confidence', label: 'Confidence Map', filename: 'confidence.png', blendable: true },
    { key: 'non_vegetation', label: 'Non-Vegetation', filename: 'non_vegetation.png', blendable: true },
    { key: 'heatmap', label: 'Index Heatmap', filename: 'heatmap.png', blendable: true },
    { key: 'comparison', label: 'Side-by-Side', filename: 'comparison.png', blendable: false },
  ];

  function authHeaders() {
    return apiKey ? { 'X-API-Key': apiKey } : {};
  }

  function resolveApiUrl(pathOrUrl) {
    if (!pathOrUrl) return '';
    if (/^https?:\/\//i.test(pathOrUrl)) {
      try {
        const parsed = new URL(pathOrUrl);
        return (apiBase || window.location.origin).replace(/\/$/, '') + parsed.pathname + parsed.search;
      } catch (_) {
        return pathOrUrl;
      }
    }
    return (apiBase || '') + pathOrUrl;
  }

  function setError(message) {
    errorBox.textContent = message || '';
    errorBox.hidden = !message;
  }

  function setConfirmation(message) {
    confirmation.textContent = message || '';
    confirmation.hidden = !message;
  }

  function revokeLayerBlobs() {
    layerBlobUrls.forEach((url) => URL.revokeObjectURL(url));
    layerBlobUrls.clear();
  }

  function validateFile(file) {
    if (!file) return 'Choose an image first.';
    if (file.size === 0) return 'This file is empty. Choose another image.';
    if (file.size > 25 * 1024 * 1024) return 'File exceeds the 25 MB upload limit.';
    const allowedMime = ['image/jpeg', 'image/png', 'image/tiff'].includes(file.type);
    const allowedExt = /\.(jpe?g|png|tiff?)$/i.test(file.name || '');
    if (!allowedMime && (file.type || !allowedExt)) {
      return 'Unsupported file format. Please choose a JPEG, PNG, or TIFF/GeoTIFF image.';
    }
    return '';
  }

  function pickFile(file) {
    if (!file) return;
    setError('');
    setConfirmation('');
    const issue = validateFile(file);
    if (issue) {
      setError(issue);
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
    fileName.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    fileName.hidden = false;
    dropTitle.textContent = 'Click or drop to replace image';
    dropZone.classList.add('has-image');
    analyseBtn.disabled = false;
  }

  dropZone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => pickFile(fileInput.files[0]));
  ['dragenter', 'dragover'].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.add('dragging');
    });
  });
  ['dragleave', 'drop'].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragging');
    });
  });
  dropZone.addEventListener('drop', (e) => pickFile(e.dataTransfer.files[0]));

  // Mumbai ward lookup via bundled GeoJSON
  async function lookupWard(lat, lon) {
    if (!locationApi || !Number.isFinite(lat) || !Number.isFinite(lon)) return null;
    if (locationApi.isOutsideMumbai(lat, lon)) return null;
    if (!wardsGeoJson) {
      try {
        const resp = await fetch('/web/assets/wards.geojson');
        if (resp.ok) wardsGeoJson = await resp.json();
      } catch (_) {
        return null;
      }
    }
    const features = wardsGeoJson?.features || [];
    for (const feature of features) {
      const geom = feature.geometry;
      if (!geom) continue;
      const polygons = geom.type === 'Polygon' ? [geom.coordinates] : geom.type === 'MultiPolygon' ? geom.coordinates : [];
      for (const poly of polygons) {
        if (poly[0] && locationApi.pointInRing([lon, lat], poly[0])) {
          return feature.properties?.ward || feature.properties?.name || feature.properties?.NAME || null;
        }
      }
    }
    return null;
  }

  if (useLocationBtn && locationApi) {
    useLocationBtn.addEventListener('click', () => {
      locationStatus.textContent = 'Requesting GPS fix…';
      locationApi.requestLocation(
        navigator,
        async (pos) => {
          const { latitude, longitude, accuracy } = pos.coords;
          latInput.value = latitude.toFixed(6);
          lonInput.value = longitude.toFixed(6);
          locationSourceValue = 'gps';
          locationAccuracyValue = Number.isFinite(accuracy) ? Math.round(accuracy) : null;
          const ward = await lookupWard(latitude, longitude);
          if (ward) wardInput.value = ward;
          const outside = locationApi.isOutsideMumbai(latitude, longitude);
          locationStatus.textContent = outside
            ? `${locationApi.gpsStatus(accuracy)} · Outside Mumbai bounds (warning only).`
            : `${locationApi.gpsStatus(accuracy)}${ward ? ` · Ward ${ward}` : ''}`;
        },
        (err) => {
          locationStatus.textContent = err?.code === 1
            ? 'GPS permission denied. You may enter coordinates manually.'
            : 'Could not obtain GPS fix. Enter coordinates manually or upload an EXIF-tagged photo.';
        }
      );
    });
  }

  [latInput, lonInput, wardInput].forEach((input) => {
    input.addEventListener('input', () => {
      locationSourceValue = 'manual';
      locationAccuracyValue = null;
    });
  });

  // History loader
  async function refreshHistory() {
    if (!apiBase && !apiKey) return;
    try {
      const resp = await fetch(resolveApiUrl('/api/v1/analyses?limit=25'), { headers: authHeaders() });
      if (!resp.ok) return;
      const data = await resp.json();
      historySelect.innerHTML = '<option value="">Saved analyses…</option>';
      (data.items || []).forEach((item) => {
        const opt = document.createElement('option');
        opt.value = item.analysis_id;
        const ts = (item.created_at || '').replace('T', ' ').slice(0, 16);
        const ref = item.external_ref ? ` [${item.external_ref}]` : '';
        opt.textContent = `${ts}${ref} · ${item.coverage_pct}% (${item.sensor_type})`;
        historySelect.append(opt);
      });
    } catch (_) {
      // ignore background history errors
    }
  }

  historySelect.addEventListener('change', async () => {
    const id = historySelect.value;
    if (!id) return;
    setError('');
    loadingSkeleton.hidden = false;
    emptyState.hidden = true;
    try {
      const resp = await fetch(resolveApiUrl(`/api/v1/analyses/${id}`), { headers: authHeaders() });
      if (!resp.ok) throw new Error('Could not load the selected analysis.');
      const payload = await resp.json();
      await renderDashboard(payload);
      setConfirmation(`Loaded analysis ${id.slice(0, 8)}…`);
    } catch (err) {
      setError(err.message || 'Failed to load analysis.');
    } finally {
      loadingSkeleton.hidden = true;
    }
  });

  async function fetchLayerBlobUrl(layerKey) {
    if (layerBlobUrls.has(layerKey)) return layerBlobUrls.get(layerKey);
    const url = currentResult?.urls?.[layerKey];
    if (!url) return null;
    const resp = await fetch(resolveApiUrl(url), { headers: authHeaders() });
    if (!resp.ok) throw new Error(`Could not load layer "${layerKey}" (HTTP ${resp.status})`);
    const blobUrl = URL.createObjectURL(await resp.blob());
    layerBlobUrls.set(layerKey, blobUrl);
    return blobUrl;
  }

  function applyStageTransform() {
    stageTransform.style.transform = `translate(${panX}px, ${panY}px) scale(${zoom})`;
    zoomReadout.textContent = `${Math.round(zoom * 100)}%`;
  }

  function resetStageView() {
    zoom = 1;
    panX = 0;
    panY = 0;
    applyStageTransform();
  }

  function updateOverlayBlend() {
    const pct = Number(opacityInput.value);
    opacityReadout.textContent = `${pct}%`;
    stageLayer.style.opacity = String(pct / 100);
  }

  function updateCompareSplit() {
    const pct = Number(compareInput.value);
    compareReadout.textContent = `${pct}%`;
    if (compareMode) {
      stageOverlayClip.style.clipPath = `inset(0 0 0 ${pct}%)`;
      compareDivider.style.left = `${pct}%`;
      compareDivider.hidden = false;
    } else {
      stageOverlayClip.style.clipPath = 'none';
      compareDivider.hidden = true;
    }
  }

  function renderLegend(layerKey) {
    layerLegendEl.innerHTML = '';
    const legends = {
      segmentation: [
        ['#48525c', 'Non-vegetation'],
        ['#1c914e', 'Dense / Healthy vegetation'],
        ['#86c23e', 'Moderate / Sparse vegetation'],
        ['#c49844', 'Dry / Stressed vegetation'],
      ],
      overlay: [
        ['#10cd76', 'Segmented vegetation overlay'],
        ['#00e676', 'Vegetation boundary'],
      ],
      mask: [
        ['#ffffff', 'Vegetation (1)'],
        ['#000000', 'Non-vegetation (0)'],
      ],
      contours: [
        ['#00f5a0', 'Outer vegetation contour'],
        ['#ffbe3c', 'Dry / stressed contour'],
        ['#f0fffa', 'Watershed region split'],
      ],
      instances: [
        ['#22d3ee', 'Unique color per separated canopy/patch region'],
        ['#ffffff', 'Region boundary & ID (#1..#12)'],
      ],
      non_vegetation: [
        ['#16362e', 'Vegetation (masked)'],
        ['#78808c', 'Built-up / Pavement'],
        ['#ad7a4a', 'Bare soil'],
        ['#2d84c4', 'Water'],
        ['#202430', 'Deep shadow'],
        ['#c4c6ce', 'Other non-vegetation'],
      ],
    };
    if (legends[layerKey]) {
      legends[layerKey].forEach(([color, text]) => {
        const el = document.createElement('span');
        el.className = 'legend-item';
        el.innerHTML = `<span class="swatch" style="background:${color}"></span>${text}`;
        layerLegendEl.append(el);
      });
      return;
    }
    if (layerKey === 'density' || layerKey === 'heatmap') {
      const label = layerKey === 'density' ? 'Local canopy fraction: 0.0 (Sparse) → 1.0 (Dense)' : 'Vegetation index / probability: Low → High';
      layerLegendEl.innerHTML = `<span class="legend-item"><span>${label}</span><span class="gradient-ramp turbo"></span></span>`;
      return;
    }
    if (layerKey === 'confidence') {
      layerLegendEl.innerHTML = '<span class="legend-item"><span>Per-pixel confidence: 0.0 (Uncertain) → 1.0 (High)</span><span class="gradient-ramp viridis"></span></span>';
      return;
    }
    layerLegendEl.innerHTML = `<span class="muted">Viewing: ${LAYERS.find((l) => l.key === layerKey)?.label || layerKey}</span>`;
  }

  async function selectLayer(layerKey) {
    activeLayerKey = layerKey;
    layerTabsEl.querySelectorAll('.layer-tab').forEach((btn) => {
      const active = btn.dataset.layer === layerKey;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    const meta = LAYERS.find((l) => l.key === layerKey);
    const blendable = Boolean(meta?.blendable);
    opacityGroup.hidden = !blendable;
    if (!blendable && compareMode) {
      compareMode = false;
      toggleCompareBtn.setAttribute('aria-pressed', 'false');
      compareGroup.hidden = true;
    }
    toggleCompareBtn.disabled = !blendable;

    try {
      const baseBlob = await fetchLayerBlobUrl('original');
      const layerBlob = await fetchLayerBlobUrl(layerKey);
      if (layerKey === 'original' || layerKey === 'comparison') {
        stageBase.src = layerBlob || baseBlob || '';
        stageLayer.hidden = true;
      } else {
        stageBase.src = baseBlob || '';
        stageLayer.src = layerBlob || '';
        stageLayer.hidden = false;
      }
      updateOverlayBlend();
      updateCompareSplit();
      renderLegend(layerKey);
    } catch (err) {
      setError(err.message || 'Could not load visualization layer.');
    }
  }

  function highlightRegion(region) {
    selectedRegionId = region ? region.region_id : null;
    regionsListEl.querySelectorAll('.region-card').forEach((el) => {
      el.classList.toggle('selected', Number(el.dataset.regionId) === selectedRegionId);
    });
    if (!region || !currentResult?.image) {
      regionHighlight.hidden = true;
      return;
    }
    const imgW = currentResult.image.processed_width;
    const imgH = currentResult.image.processed_height;
    const vpW = stageViewport.clientWidth;
    const vpH = stageViewport.clientHeight;
    const scale = Math.min(vpW / imgW, vpH / imgH);
    const renderW = imgW * scale;
    const renderH = imgH * scale;
    const offX = (vpW - renderW) / 2;
    const offY = (vpH - renderH) / 2;
    const [x1, y1, x2, y2] = region.bbox_px;
    regionHighlight.style.left = `${offX + x1 * scale}px`;
    regionHighlight.style.top = `${offY + y1 * scale}px`;
    regionHighlight.style.width = `${Math.max(4, (x2 - x1) * scale)}px`;
    regionHighlight.style.height = `${Math.max(4, (y2 - y1) * scale)}px`;
    regionHighlight.hidden = false;
  }

  // Zoom & Pan controls
  zoomInBtn.addEventListener('click', () => { zoom = Math.min(6, zoom * 1.25); applyStageTransform(); });
  zoomOutBtn.addEventListener('click', () => { zoom = Math.max(0.5, zoom / 1.25); applyStageTransform(); });
  zoomResetBtn.addEventListener('click', resetStageView);
  stageViewport.addEventListener('wheel', (e) => {
    e.preventDefault();
    zoom = e.deltaY < 0 ? Math.min(6, zoom * 1.12) : Math.max(0.5, zoom / 1.12);
    applyStageTransform();
  }, { passive: false });
  stageViewport.addEventListener('mousedown', (e) => {
    isPanning = true;
    panStart = { x: e.clientX - panX, y: e.clientY - panY };
    stageViewport.classList.add('panning');
  });
  window.addEventListener('mousemove', (e) => {
    if (!isPanning) return;
    panX = e.clientX - panStart.x;
    panY = e.clientY - panStart.y;
    applyStageTransform();
  });
  window.addEventListener('mouseup', () => {
    isPanning = false;
    stageViewport.classList.remove('panning');
  });

  opacityInput.addEventListener('input', updateOverlayBlend);
  compareInput.addEventListener('input', updateCompareSplit);
  toggleCompareBtn.addEventListener('click', () => {
    compareMode = !compareMode;
    toggleCompareBtn.setAttribute('aria-pressed', String(compareMode));
    compareGroup.hidden = !compareMode;
    updateCompareSplit();
  });

  async function authenticatedDownload(url, downloadName) {
    exportErrorEl.hidden = true;
    try {
      const resp = await fetch(resolveApiUrl(url), { headers: authHeaders() });
      if (!resp.ok) throw new Error(`Download failed (HTTP ${resp.status})`);
      const blobUrl = URL.createObjectURL(await resp.blob());
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = downloadName;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1500);
    } catch (err) {
      exportErrorEl.textContent = err.message || 'Download failed.';
      exportErrorEl.hidden = false;
    }
  }

  downloadActiveBtn.addEventListener('click', () => {
    const meta = LAYERS.find((l) => l.key === activeLayerKey);
    const url = currentResult?.urls?.[activeLayerKey];
    if (url && meta) authenticatedDownload(url, `prisehat-${currentResult.analysis_id.slice(0, 8)}-${meta.filename}`);
  });

  function buildDonutSvg(vegPct) {
    const pct = Math.max(0, Math.min(100, Number(vegPct) || 0));
    const r = 58;
    const circ = 2 * Math.PI * r;
    const dash = (pct / 100) * circ;
    return `
      <svg viewBox="0 0 150 150" width="150" height="150" role="img" aria-label="Vegetation coverage ${pct}%">
        <circle cx="75" cy="75" r="${r}" fill="none" stroke="rgba(50,90,100,0.45)" stroke-width="16"/>
        <circle cx="75" cy="75" r="${r}" fill="none" stroke="#14b8a6" stroke-width="16"
          stroke-dasharray="${dash.toFixed(2)} ${circ.toFixed(2)}"
          stroke-linecap="round" transform="rotate(-90 75 75)"/>
        <text x="75" y="72" text-anchor="middle" fill="#eef8f7" font-size="22" font-weight="800">${pct.toFixed(1)}%</text>
        <text x="75" y="92" text-anchor="middle" fill="#93b0b5" font-size="10">VEGETATION</text>
      </svg>`;
  }

  function makeBarRow(label, value, color) {
    const num = Math.max(0, Math.min(100, Number(value) || 0));
    return `
      <div class="bar-row">
        <div class="bar-row-head"><span>${label}</span><strong>${num.toFixed(1)}%</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${num}%;background:${color}"></div></div>
      </div>`;
  }

  async function renderDashboard(payload) {
    revokeLayerBlobs();
    currentResult = payload;
    selectedRegionId = null;
    regionHighlight.hidden = true;
    resetStageView();

    const m = payload.metrics || {};
    const method = payload.method || {};
    const score = payload.score || {};
    const img = payload.image || {};
    const loc = payload.location || {};
    const structure = payload.structure || {};
    const health = payload.health || {};
    const env = payload.environmental || {};
    const conf = payload.confidence || {};
    const insights = payload.insights || {};

    // Section 1: Overview
    const badges = $('overview-badges');
    badges.innerHTML = '';
    const addBadge = (text, cls = '') => {
      const span = document.createElement('span');
      span.className = `chip ${cls}`.trim();
      span.textContent = text;
      badges.append(span);
    };
    addBadge(payload.status === 'completed' ? 'Completed' : String(payload.status || 'Done'), 'good');
    addBadge(method.is_true_ndvi ? 'True NDVI (NIR + Red)' : 'RGB Proxy (Not True NDVI)', method.is_true_ndvi ? 'good' : 'warn');
    if (method.model_version) addBadge(method.model_version);

    const warningsEl = $('warnings-banner');
    const warns = payload.warnings || [];
    if (warns.length) {
      warningsEl.textContent = `Warnings: ${warns.join(' · ')}`;
      warningsEl.hidden = false;
    } else {
      warningsEl.hidden = true;
    }

    $('overview-kpis').innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Green Score</div><div class="kpi-value">${score.value ?? '-'} / 100</div><div class="kpi-sub">${score.label || ''}</div></div>
      <div class="kpi-card"><div class="kpi-label">Vegetation Coverage</div><div class="kpi-value">${Number(m.coverage_pct ?? 0).toFixed(1)}%</div><div class="kpi-sub">${(m.green_pixels ?? 0).toLocaleString()} / ${(m.valid_pixels ?? 0).toLocaleString()} valid px</div></div>
      <div class="kpi-card"><div class="kpi-label">Segmented Regions</div><div class="kpi-value">${structure.instance_count ?? 0}</div><div class="kpi-sub">${structure.patch_count ?? 0} connected patches</div></div>
      <div class="kpi-card"><div class="kpi-label">Mean Confidence</div><div class="kpi-value">${conf.mean_confidence != null ? (conf.mean_confidence * 100).toFixed(0) + '%' : 'N/A'}</div><div class="kpi-sub">Low-conf pixels: ${conf.low_confidence_pixel_pct ?? 0}%</div></div>
      <div class="kpi-card"><div class="kpi-label">Processing Time</div><div class="kpi-value">${payload.processing_time_ms ?? '-'} ms</div><div class="kpi-sub">${img.processed_width || '?'} × ${img.processed_height || '?'} px</div></div>
    `;

    $('overview-meta').innerHTML = `
      <div><dt>Analysis ID</dt><dd class="mono">${payload.analysis_id}</dd></div>
      <div><dt>Timestamp</dt><dd>${payload.created_at || '-'}</dd></div>
      <div><dt>Model / Method</dt><dd>${method.label || '-'} (${method.index || '-'})</dd></div>
      <div><dt>Original Dimensions</dt><dd>${img.original_width || '?'} × ${img.original_height || '?'} px</dd></div>
      <div><dt>Sensor / Image Type</dt><dd>${(method.sensor_type || 'rgb').toUpperCase()}</dd></div>
      <div><dt>Location / Ward</dt><dd>${loc.ward || 'Unspecified'}${loc.latitude != null ? ` (${loc.latitude}, ${loc.longitude})` : ''}</dd></div>
    `;

    // Section 2: Explorer Tabs & Regions
    layerTabsEl.innerHTML = '';
    LAYERS.forEach((layer) => {
      if (!payload.urls?.[layer.key]) return;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'layer-tab';
      btn.role = 'tab';
      btn.dataset.layer = layer.key;
      btn.textContent = layer.label;
      btn.addEventListener('click', () => selectLayer(layer.key));
      layerTabsEl.append(btn);
    });

    regionGranularityEl.textContent = (structure.granularity || 'patches').replace(/_/g, ' ');
    regionNoteEl.textContent = structure.granularity_note || '';
    regionsListEl.innerHTML = '';
    const regions = payload.regions || [];
    if (!regions.length) {
      regionsListEl.innerHTML = '<p class="tiny muted">No distinct vegetation regions detected.</p>';
    } else {
      regions.forEach((r) => {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'region-card';
        card.dataset.regionId = String(r.region_id);
        card.innerHTML = `
          <div class="region-card-top"><span>Region #${r.region_id}</span><span>${r.share_of_vegetation_pct}% of veg</span></div>
          <div class="region-card-sub">${r.area_px.toLocaleString()} px${r.area_m2 != null ? ` (${r.area_m2} m²)` : ''} · ${(r.dominant_class || '').replace(/_/g, ' ')} · conf ${(r.mean_confidence * 100).toFixed(0)}%</div>
        `;
        card.addEventListener('click', () => {
          highlightRegion(selectedRegionId === r.region_id ? null : r);
        });
        regionsListEl.append(card);
      });
    }

    // Section 3: Coverage
    $('coverage-donut').innerHTML = buildDonutSvg(m.coverage_pct);
    const areaText = m.green_area_m2 != null
      ? `${m.green_area_m2} m² green / ${m.total_area_m2} m² total`
      : 'Unavailable (uncalibrated RGB photo)';
    $('coverage-stats').innerHTML = `
      <div class="stat-row"><span>Vegetation coverage</span><strong>${Number(m.coverage_pct ?? 0).toFixed(1)}%</strong></div>
      <div class="stat-row"><span>Non-vegetation coverage</span><strong>${Number(m.non_vegetation_coverage_pct ?? 0).toFixed(1)}%</strong></div>
      <div class="stat-row"><span>Vegetation pixels</span><strong>${(m.green_pixels ?? 0).toLocaleString()} px</strong></div>
      <div class="stat-row"><span>Non-vegetation valid pixels</span><strong>${(m.non_vegetation_pixels ?? 0).toLocaleString()} px</strong></div>
      <div class="stat-row"><span>Invalid / NoData pixels</span><strong>${(m.invalid_pixels ?? 0).toLocaleString()} px</strong></div>
      <div class="stat-row"><span>Veg : Non-Veg ratio</span><strong>${m.vegetation_to_non_vegetation_ratio ?? '∞ (100% veg)'}</strong></div>
      <div class="stat-row"><span>Physical area</span><strong>${areaText}</strong></div>
    `;

    // Section 4: Density
    const d = m.density_pct || { sparse: 0, moderate: 0, dense: 0 };
    $('density-bars').innerHTML =
      makeBarRow('Dense vegetation (of vegetation)', d.dense, '#16a34a') +
      makeBarRow('Moderate vegetation (of vegetation)', d.moderate, '#14b8a6') +
      makeBarRow('Sparse vegetation (of vegetation)', d.sparse, '#eab308');
    const ofValid = payload.density_detail?.of_valid_pixels_pct;
    $('density-valid-bars').innerHTML = ofValid
      ? `Of total valid image pixels — Dense: <strong>${ofValid.dense}%</strong> · Moderate: <strong>${ofValid.moderate}%</strong> · Sparse: <strong>${ofValid.sparse}%</strong> · Non-veg: <strong>${ofValid.non_vegetation}%</strong> · Mean local density: <strong>${payload.density_detail.mean_local_density}</strong>`
      : '';
    $('density-method-note').textContent = payload.density_detail?.methodology || '';

    // Section 5: Health
    const healthBadge = $('health-badge');
    healthBadge.textContent = method.is_true_ndvi ? 'Measured (NDVI)' : 'RGB Estimate Only';
    healthBadge.className = `chip ${method.is_true_ndvi ? 'good' : 'warn'}`;
    const healthBanner = $('health-banner');
    healthBanner.className = `notice-banner ${method.is_true_ndvi ? 'measured' : ''}`;
    healthBanner.textContent = health.limitations || 'RGB indicators are estimates only; true NDVI requires NIR.';
    if (method.is_true_ndvi) {
      $('health-metrics').innerHTML = `
        <div class="mini-kpi"><span>Mean NDVI (veg)</span><strong>${health.ndvi_mean_veg ?? '-'}</strong></div>
        <div class="mini-kpi"><span>P90 NDVI (veg)</span><strong>${health.ndvi_p90_veg ?? '-'}</strong></div>
        <div class="mini-kpi"><span>High vigor (≥0.60)</span><strong>${health.high_vigor_pct_of_veg ?? 0}%</strong></div>
        <div class="mini-kpi"><span>Moderate vigor</span><strong>${health.moderate_vigor_pct_of_veg ?? 0}%</strong></div>
        <div class="mini-kpi"><span>Low vigor / stressed</span><strong>${health.low_vigor_stressed_pct_of_veg ?? 0}%</strong></div>
      `;
    } else {
      $('health-metrics').innerHTML = `
        <div class="mini-kpi"><span>Greenness / Chlorophyll Proxy</span><strong>${health.chlorophyll_proxy_score ?? 0} / 100</strong></div>
        <div class="mini-kpi"><span>ExG Mean (veg)</span><strong>${health.greenness_proxy_mean ?? 0}</strong></div>
        <div class="mini-kpi"><span>ExGR Mean (veg)</span><strong>${health.exgr_mean ?? 0}</strong></div>
        <div class="mini-kpi"><span>VARI Mean (veg)</span><strong>${health.vari_mean ?? 0}</strong></div>
        <div class="mini-kpi"><span>Healthy Green Share</span><strong>${health.healthy_green_pct_of_veg ?? 0}%</strong></div>
        <div class="mini-kpi"><span>Yellowing / Stress Proxy</span><strong>${health.yellowing_stress_pct_of_veg ?? 0}%</strong></div>
        <div class="mini-kpi"><span>Dry / Senescent Share</span><strong>${health.dry_senescent_pct_of_veg ?? 0}%</strong></div>
        <div class="mini-kpi"><span>Color Variation (LAB σ)</span><strong>${health.color_variation_std ?? 0}</strong></div>
      `;
    }

    // Section 6: Structure
    $('structure-metrics').innerHTML = `
      <div class="mini-kpi"><span>Canopy / Patch Regions</span><strong>${structure.instance_count ?? 0}</strong></div>
      <div class="mini-kpi"><span>Connected Patches</span><strong>${structure.patch_count ?? 0}</strong></div>
      <div class="mini-kpi"><span>Avg Region Size</span><strong>${Number(structure.average_region_area_px ?? 0).toLocaleString()} px</strong></div>
      <div class="mini-kpi"><span>Largest Region</span><strong>${Number(structure.largest_region_area_px ?? 0).toLocaleString()} px</strong></div>
      <div class="mini-kpi"><span>Smallest Region</span><strong>${Number(structure.smallest_region_area_px ?? 0).toLocaleString()} px</strong></div>
      <div class="mini-kpi"><span>Edge Density</span><strong>${structure.edge_density_pct ?? 0}%</strong></div>
      <div class="mini-kpi"><span>Patch Connectivity</span><strong>${structure.patch_connectivity_pct ?? 0}%</strong></div>
      <div class="mini-kpi"><span>Fragmentation Index</span><strong>${structure.fragmentation_index ?? 0}</strong></div>
    `;
    const q = structure.quadrant_distribution_pct || {};
    $('quadrant-grid').innerHTML = `
      <div class="quad-cell"><span>Top-Left</span><strong>${q.top_left ?? 0}%</strong></div>
      <div class="quad-cell"><span>Top-Right</span><strong>${q.top_right ?? 0}%</strong></div>
      <div class="quad-cell"><span>Bottom-Left</span><strong>${q.bottom_left ?? 0}%</strong></div>
      <div class="quad-cell"><span>Bottom-Right</span><strong>${q.bottom_right ?? 0}%</strong></div>
    `;
    $('structure-note').textContent = structure.granularity_note || '';

    // Section 7: Environment
    const envBadge = $('env-badge');
    const envContent = $('env-content');
    if (env.status === 'unavailable') {
      envBadge.textContent = 'Unavailable for sensor';
      envBadge.className = 'chip warn';
      envContent.innerHTML = `<p class="muted">${env.reason || 'Detailed non-vegetation land-cover breakdown is unavailable for this image type.'}</p>`;
    } else {
      envBadge.textContent = 'RGB Heuristic Estimate';
      envBadge.className = 'chip warn';
      const segs = [
        ['Vegetation', m.coverage_pct, '#16a34a'],
        ['Built-up / Pavement', env.built_up_pavement_pct, '#78808c'],
        ['Bare Soil', env.bare_soil_pct, '#ad7a4a'],
        ['Water', env.water_pct, '#2d84c4'],
        ['Deep Shadow', env.shadow_pct, '#334155'],
        ['Other Non-Veg', env.other_non_vegetation_pct, '#cbd5e1'],
      ];
      const barHtml = segs.map(([name, val, col]) =>
        `<div title="${name}: ${val}%" style="width:${Math.max(0, Number(val) || 0)}%;background:${col}"></div>`
      ).join('');
      envContent.innerHTML = `
        <div class="stacked-bar">${barHtml}</div>
        <div class="mini-kpi-grid">
          <div class="mini-kpi"><span>Built-up / Pavement</span><strong>${env.built_up_pavement_pct ?? 'N/A'}%</strong></div>
          <div class="mini-kpi"><span>Bare Soil</span><strong>${env.bare_soil_pct ?? 'N/A'}%</strong></div>
          <div class="mini-kpi"><span>Water Coverage</span><strong>${env.water_pct ?? 'N/A'}%</strong></div>
          <div class="mini-kpi"><span>Deep Shadow</span><strong>${env.shadow_pct ?? 'N/A'}%</strong></div>
          <div class="mini-kpi"><span>Other Non-Veg</span><strong>${env.other_non_vegetation_pct ?? 'N/A'}%</strong></div>
          <div class="mini-kpi"><span>Green : Built-up Ratio</span><strong>${env.green_to_built_up_ratio ?? 'N/A'}</strong></div>
        </div>
        <p class="tiny muted" style="margin-top:10px">${env.limitations || ''}</p>
      `;
    }

    // Section 8: Insights
    $('insights-summary').textContent = insights.summary || '';
    const insightBuckets = [
      ['Key Findings', insights.key_findings],
      ['Positive Observations', insights.positive_observations],
      ['Potential Concerns', insights.potential_concerns],
      ['Spatial Observations', insights.spatial_observations],
      ['Data Limitations', insights.data_limitations],
      ['Recommended Next Steps', insights.recommended_next_steps],
    ];
    $('insights-grid').innerHTML = insightBuckets
      .filter(([, list]) => Array.isArray(list) && list.length > 0)
      .map(([title, list]) => `
        <div class="insight-card">
          <h3>${title}</h3>
          <ul>${list.map((item) => `<li>${item}</li>`).join('')}</ul>
        </div>
      `).join('');

    // Section 9: Detailed Metric Explorer
    const catalog = payload.metric_catalog || [];
    $('metric-explorer').innerHTML = catalog.map((item) => `
      <details class="metric-detail">
        <summary>
          <span>${item.name}</span>
          <span class="metric-summary-right">
            <span class="chip">${item.confidence_status}</span>
            <strong class="mono">${item.value ?? 'N/A'} ${item.unit || ''}</strong>
          </span>
        </summary>
        <div class="metric-body">
          <p><strong>Formula:</strong> <code class="mono">${item.formula}</code></p>
          <p><strong>Methodology:</strong> ${item.methodology}</p>
          <p><strong>Inputs:</strong> ${item.inputs}</p>
          <p><strong>Interpretation:</strong> ${item.interpretation}</p>
          <p><strong>Validation Status:</strong> ${item.validation_status}</p>
          <p class="muted"><strong>Limitations:</strong> ${item.limitations}</p>
        </div>
      </details>
    `).join('');

    // Section 10: Exports
    const primaryEl = $('export-primary');
    primaryEl.innerHTML = '';
    const primaryDownloads = [
      ['report', 'Download PDF Report', `prisehat-${payload.analysis_id.slice(0, 8)}-report.pdf`, 'btn-primary'],
      ['export_csv', 'Export Metrics CSV', `prisehat-${payload.analysis_id.slice(0, 8)}.csv`, 'btn-secondary'],
      ['export_json', 'Export Complete JSON', `prisehat-${payload.analysis_id.slice(0, 8)}.json`, 'btn-secondary'],
    ];
    primaryDownloads.forEach(([key, label, fname, cls]) => {
      if (!payload.urls?.[key]) return;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = cls;
      btn.textContent = label;
      btn.addEventListener('click', () => authenticatedDownload(payload.urls[key], fname));
      primaryEl.append(btn);
    });

    const layersEl = $('export-layers');
    layersEl.innerHTML = '';
    LAYERS.forEach((layer) => {
      if (!payload.urls?.[layer.key]) return;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn-ghost';
      btn.textContent = `↓ ${layer.label}`;
      btn.addEventListener('click', () => authenticatedDownload(
        payload.urls[layer.key],
        `prisehat-${payload.analysis_id.slice(0, 8)}-${layer.filename}`
      ));
      layersEl.append(btn);
    });

    emptyState.hidden = true;
    dashboard.hidden = false;
    await selectLayer(payload.urls?.overlay ? 'overlay' : 'original');
  }

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    setError('');
    setConfirmation('');
    const issue = validateFile(selectedFile);
    if (issue) {
      setError(issue);
      return;
    }

    analyseBtn.disabled = true;
    analyseBtn.classList.add('loading');
    buttonLabel.textContent = 'Running segmentation pipeline…';
    loadingSkeleton.hidden = false;
    emptyState.hidden = true;

    try {
      if (!backendConnected) {
        const ok = await checkBackendHealth();
        if (!ok) {
          throw new Error('Analysis backend is not reachable. Start the local server (uvicorn) or configure API_BASE.');
        }
      }
      const data = new FormData();
      data.append('image', selectedFile);
      data.append('sensor_type', sensorSelect.value || 'auto');
      if (externalRefInput.value.trim()) data.append('external_ref', externalRefInput.value.trim());
      if (latInput.value.trim()) data.append('latitude', latInput.value.trim());
      if (lonInput.value.trim()) data.append('longitude', lonInput.value.trim());
      if (wardInput.value.trim()) data.append('ward', wardInput.value.trim());
      if (locationSourceValue) data.append('location_source', locationSourceValue);
      if (locationAccuracyValue != null) data.append('location_accuracy_m', String(locationAccuracyValue));

      const resp = await fetch(resolveApiUrl('/api/v1/analyses'), {
        method: 'POST',
        headers: authHeaders(),
        body: data,
      });
      let payload;
      try {
        payload = await resp.json();
      } catch (_) {
        throw new Error(`Server returned an unreadable response (HTTP ${resp.status}).`);
      }
      if (!resp.ok) {
        const msg = payload?.error?.message || `Analysis failed with HTTP ${resp.status}`;
        const code = payload?.error?.code ? `[${payload.error.code}] ` : '';
        throw new Error(`${code}${msg}`);
      }
      await renderDashboard(payload);
      setConfirmation(`Segmentation & analysis complete in ${payload.processing_time_ms} ms.`);
      refreshHistory();
    } catch (err) {
      setError(err.message || 'Analysis failed.');
      if (!currentResult) emptyState.hidden = false;
    } finally {
      loadingSkeleton.hidden = true;
      analyseBtn.classList.remove('loading');
      buttonLabel.textContent = 'Run Vegetation Segmentation & Analysis';
      analyseBtn.disabled = !selectedFile;
    }
  });

  async function checkBackendHealth() {
    const candidates = apiBase ? [apiBase] : ['', 'http://localhost:8000'];
    for (const candidate of candidates) {
      const target = candidate ? `${candidate}/health` : '/health';
      try {
        const resp = await fetch(target);
        if (resp.ok) {
          const info = await resp.json();
          if (candidate) apiBase = candidate;
          if (!apiKey) apiKey = 'change-me';
          backendConnected = true;
          serverStatus.textContent = `API v${info.version} · DB v${info.db_schema_version ?? 1}`;
          serverStatus.className = 'status-pill good';
          refreshHistory();
          return true;
        }
      } catch (_) {
        // try next candidate
      }
    }
    backendConnected = false;
    serverStatus.textContent = 'Backend Offline';
    serverStatus.className = 'status-pill warn';
    return false;
  }

  checkBackendHealth();
})();
