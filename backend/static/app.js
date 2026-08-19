// JourneyGuard AI Dashboard Application Logic

let currentUploadId = null;
let currentAnalysisId = null;
let fullAnalysisData = null;
let currentSelectedCustomer = null;
let chartInstances = {};
let isAnalyzing = false;

document.addEventListener('DOMContentLoaded', () => {
  initEventListeners();
  checkGeminiHealth();
});

function initEventListeners() {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('csvFileInput');

  // Drag & Drop Zone
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });

  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
  });

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  // File input change
  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });

  // Action Buttons
  document.getElementById('btnUploadModal').addEventListener('click', () => {
    triggerFilePicker();
  });

  const btnChangeFile = document.getElementById('btnChangeFile');
  if (btnChangeFile) {
    btnChangeFile.addEventListener('click', () => {
      triggerFilePicker();
    });
  }

  const btnChangeDataset = document.getElementById('btnChangeDataset');
  if (btnChangeDataset) {
    btnChangeDataset.addEventListener('click', () => {
      triggerFilePicker();
    });
  }

  document.getElementById('btnStartAnalysis').addEventListener('click', () => {
    if (!isAnalyzing && currentUploadId) {
      startAnalysisPipeline();
    }
  });

  document.getElementById('btnExportCSV').addEventListener('click', exportEnrichedCSV);

  // Filters & Search
  document.getElementById('searchInput').addEventListener('input', renderCustomerTable);
  document.getElementById('filterRisk').addEventListener('change', renderCustomerTable);
  document.getElementById('filterFriction').addEventListener('change', renderCustomerTable);
  document.getElementById('filterDevice').addEventListener('change', renderCustomerTable);
  document.getElementById('filterCustomerType').addEventListener('change', renderCustomerTable);

  // Modal
  document.getElementById('btnCloseModal').addEventListener('click', closeModal);
  document.getElementById('customerModal').addEventListener('click', (e) => {
    if (e.target.id === 'customerModal') closeModal();
  });
  document.getElementById('btnSimulateRecovery').addEventListener('click', runRecoverySimulation);
  document.getElementById('btnGenerateDeepDive').addEventListener('click', triggerGeminiDeepDive);
  document.getElementById('btnCopyMessage').addEventListener('click', copyOutreachMessage);
}

async function checkGeminiHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    const pill = document.getElementById('geminiStatusPill');
    const text = document.getElementById('geminiStatusText');
    if (data.gemini_api_configured) {
      pill.classList.add('active');
      text.textContent = `Gemini AI: Active (${data.gemini_model || 'Flash'})`;
    } else {
      pill.classList.remove('active');
      text.textContent = 'Gemini AI: Fallback Mode';
    }
  } catch (e) {
    console.warn('Could not fetch health status:', e);
  }
}

function triggerFilePicker() {
  const fileInput = document.getElementById('csvFileInput');
  if (fileInput) {
    fileInput.value = ''; // Always clear so selecting the same file triggers change
    fileInput.click();
  }
}

// Reset previous dashboard and state before new analysis
function resetDashboardState() {
  currentAnalysisId = null;
  fullAnalysisData = null;
  currentSelectedCustomer = null;

  // Cleanly destroy Chart.js instances
  Object.keys(chartInstances).forEach((key) => {
    if (chartInstances[key] && typeof chartInstances[key].destroy === 'function') {
      try {
        chartInstances[key].destroy();
      } catch (err) {
        console.warn('Error destroying chart instance:', err);
      }
    }
  });
  chartInstances = {};

  // Reset upload card vs active banner view
  document.getElementById('activeDatasetBanner').style.display = 'none';
  document.getElementById('uploadCard').style.display = 'block';

  // Hide dashboard sections
  document.getElementById('kpiSection').style.display = 'none';
  document.getElementById('insightsSection').style.display = 'none';
  document.getElementById('chartsSection').style.display = 'none';
  document.getElementById('investigationSection').style.display = 'none';
  document.getElementById('btnExportCSV').style.display = 'none';

  // Reset search and filters
  document.getElementById('searchInput').value = '';
  document.getElementById('filterRisk').value = 'ALL';
  document.getElementById('filterFriction').value = 'ALL';
  document.getElementById('filterDevice').value = 'ALL';
  document.getElementById('filterCustomerType').value = 'ALL';

  // Hide errors
  hideUploadError();
}

function showUploadError(title, errors) {
  const errBox = document.getElementById('uploadErrorBox');
  if (!errBox) return;

  let listHtml = '';
  if (Array.isArray(errors) && errors.length > 0) {
    listHtml = '<ul>' + errors.map(e => `<li>${e}</li>`).join('') + '</ul>';
  } else if (typeof errors === 'string') {
    listHtml = `<p>${errors}</p>`;
  }

  errBox.innerHTML = `
    <i class="fa-solid fa-circle-exclamation upload-error-icon"></i>
    <div class="upload-error-content">
      <h4>${title}</h4>
      ${listHtml}
    </div>
  `;
  errBox.style.display = 'flex';
}

function hideUploadError() {
  const errBox = document.getElementById('uploadErrorBox');
  if (errBox) {
    errBox.style.display = 'none';
    errBox.innerHTML = '';
  }
}

// 1. FILE SELECTION & AUTOMATIC PIPELINE EXECUTION
async function handleFileSelected(file) {
  if (!file || !file.name.toLowerCase().endsWith('.csv')) {
    showUploadError('Invalid File Format', 'Please upload a valid .csv customer journey file.');
    return;
  }

  resetDashboardState();

  const formData = new FormData();
  formData.append('file', file);

  document.getElementById('fileSummaryBox').style.display = 'none';
  document.getElementById('progressBox').style.display = 'block';
  updateProgress('Validating CSV...', 15, 'Validating file schema and mapping column aliases...');

  try {
    const uploadRes = await fetch('/api/upload', {
      method: 'POST',
      body: formData
    });

    const uploadData = await uploadRes.json();

    if (!uploadRes.ok || !uploadData.valid) {
      document.getElementById('progressBox').style.display = 'none';
      const errs = uploadData.errors || [uploadData.detail || 'Validation failed. Please verify your CSV columns.'];
      showUploadError('CSV Validation Error', errs);
      return;
    }

    currentUploadId = uploadData.upload_id;
    showFileSummary(uploadData);

    // Automatically trigger full forensic analysis pipeline
    await runForensicAudit(currentUploadId);

  } catch (err) {
    document.getElementById('progressBox').style.display = 'none';
    showUploadError('Upload Failed', err.message || 'An unexpected error occurred during upload.');
  } finally {
    // Reset file input value so re-selecting the same file triggers change
    const fileInput = document.getElementById('csvFileInput');
    if (fileInput) fileInput.value = '';
  }
}

function showFileSummary(data) {
  document.getElementById('fileSummaryBox').style.display = 'block';

  document.getElementById('summaryFilename').textContent = data.filename;
  document.getElementById('summaryRowCount').textContent = Number(data.rows).toLocaleString();
  document.getElementById('summaryColCount').textContent = data.columns;
  document.getElementById('summaryStatus').textContent = 'Schema Validated';

  const badgeContainer = document.getElementById('detectedFieldsList');
  badgeContainer.innerHTML = '';
  if (data.detected_fields && Array.isArray(data.detected_fields)) {
    data.detected_fields.forEach(field => {
      const badge = document.createElement('span');
      badge.className = 'field-badge';
      badge.innerHTML = `<i class="fa-solid fa-check text-success"></i> ${field}`;
      badgeContainer.appendChild(badge);
    });
  }

  const btnStart = document.getElementById('btnStartAnalysis');
  btnStart.disabled = false;
  btnStart.innerHTML = '<i class="fa-solid fa-play"></i> START ANALYSIS';
}

function updateProgress(title, pct, details) {
  document.getElementById('progressStepTitle').textContent = title;
  document.getElementById('progressPctText').textContent = pct + '%';
  document.getElementById('progressBar').style.width = pct + '%';
  document.getElementById('progressDetailsText').textContent = details;
}

// 2. FORENSIC AUDIT PIPELINE — Non-blocking with live status polling
async function startAnalysisPipeline() {
  if (!currentUploadId || isAnalyzing) return;
  await runForensicAudit(currentUploadId);
}

async function runForensicAudit(uploadId) {
  if (isAnalyzing) return;
  isAnalyzing = true;

  const btnStart = document.getElementById('btnStartAnalysis');
  if (btnStart) {
    btnStart.disabled = true;
    btnStart.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
  }

  document.getElementById('progressBox').style.display = 'block';
  updateProgress('Step 1/5: Submitting to Analysis Engine...', 20, 'Sending dataset to JourneyGuard AI pipeline...');

  const formData = new FormData();
  if (uploadId) {
    formData.append('upload_id', uploadId);
  }

  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      body: formData
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showUploadError('Analysis Error', err.errors || [err.detail || 'Analysis could not be initiated.']);
      document.getElementById('progressBox').style.display = 'none';
      if (btnStart) {
        btnStart.disabled = false;
        btnStart.innerHTML = '<i class="fa-solid fa-play"></i> START ANALYSIS';
      }
      isAnalyzing = false;
      return;
    }

    const data = await res.json();

    if (data.status === 'FAILED') {
      showUploadError('Analysis Failed', data.errors || ['Processing error encountered.']);
      document.getElementById('progressBox').style.display = 'none';
      if (btnStart) {
        btnStart.disabled = false;
        btnStart.innerHTML = '<i class="fa-solid fa-play"></i> START ANALYSIS';
      }
      isAnalyzing = false;
      return;
    }

    currentAnalysisId = data.analysis_id;

    if (data.status === 'COMPLETE') {
      updateProgress('Step 5/5: Building Business Dashboard...', 100, 'Rendering executive KPIs, friction breakdown & customer investigation table...');
      setTimeout(() => loadAnalysisResults(currentAnalysisId), 300);
      return;
    }

    // Poll /api/status for live progress
    pollAnalysisStatus(currentAnalysisId);

  } catch (err) {
    showUploadError('Analysis Failed', err.message || 'Error running forensic audit.');
    document.getElementById('progressBox').style.display = 'none';
    if (btnStart) {
      btnStart.disabled = false;
      btnStart.innerHTML = '<i class="fa-solid fa-play"></i> START ANALYSIS';
    }
    isAnalyzing = false;
  }
}

// Live progress polling from backend /api/status/{id}
async function pollAnalysisStatus(analysisId) {
  const stepLabels = {
    'CSV Validation & Schema Normalization': { pct: 25, label: 'Step 1/5: CSV Validation & Schema Normalization...' },
    'ML Abandonment Risk Prediction':        { pct: 45, label: 'Step 2/5: Person 1 — ML Abandonment Model...' },
    'Gemini AI Root-Cause Analysis':         { pct: 68, label: 'Step 3/5: Person 2 — Gemini AI Root-Cause Engine...' },
    'Recovery Recommendation Engine':        { pct: 85, label: 'Step 4/5: Person 3 — Recovery Strategy Pipeline...' },
    'Building Executive Dashboard':          { pct: 97, label: 'Step 5/5: Building Business Dashboard...' },
    'Analysis Complete':                     { pct: 100, label: 'Step 5/5: Analysis Complete!' },
  };

  let maxPolls = 600;
  let polls = 0;

  const poll = async () => {
    if (polls++ > maxPolls) {
      showUploadError('Analysis Timeout', 'The analysis job took longer than expected. Please try again with a smaller dataset.');
      document.getElementById('progressBox').style.display = 'none';
      const btnStart = document.getElementById('btnStartAnalysis');
      if (btnStart) {
        btnStart.disabled = false;
        btnStart.innerHTML = '<i class="fa-solid fa-play"></i> START ANALYSIS';
      }
      isAnalyzing = false;
      return;
    }

    try {
      const statusRes = await fetch(`/api/status/${analysisId}`);
      const statusData = await statusRes.json();

      const step = statusData.progress_step || '';
      const details = statusData.progress_details || 'Processing...';
      const backendPct = statusData.progress_pct || 0;

      const mapped = stepLabels[step];
      const displayPct = mapped ? mapped.pct : Math.max(backendPct, 20);
      const displayLabel = mapped ? mapped.label : ('Processing: ' + step);

      updateProgress(displayLabel, displayPct, details);

      if (statusData.status === 'COMPLETE') {
        updateProgress('Step 5/5: Building Business Dashboard...', 100, 'Rendering executive KPIs, friction breakdown & customer investigation table...');
        setTimeout(() => loadAnalysisResults(analysisId), 300);
        return;
      }

      if (statusData.status === 'FAILED') {
        showUploadError('Analysis Pipeline Failed', statusData.errors || ['Unknown error occurred in pipeline.']);
        document.getElementById('progressBox').style.display = 'none';
        const btnStart = document.getElementById('btnStartAnalysis');
        if (btnStart) {
          btnStart.disabled = false;
          btnStart.innerHTML = '<i class="fa-solid fa-play"></i> START ANALYSIS';
        }
        isAnalyzing = false;
        return;
      }

      setTimeout(poll, 800);

    } catch (err) {
      setTimeout(poll, 1500);
    }
  };

  poll();
}

// 3. LOAD RESULTS & POPULATE DASHBOARD
async function loadAnalysisResults(analysisId) {
  try {
    const res = await fetch(`/api/results/${analysisId}`);
    const resData = await res.json();

    if (resData.status !== 'COMPLETE') {
      setTimeout(() => loadAnalysisResults(analysisId), 800);
      return;
    }

    fullAnalysisData = resData.data;

    document.getElementById('progressBox').style.display = 'none';
    document.getElementById('btnExportCSV').style.display = 'inline-flex';

    // Switch from Upload Card to Slim Active Dataset Bar
    document.getElementById('uploadCard').style.display = 'none';
    const banner = document.getElementById('activeDatasetBanner');
    banner.style.display = 'flex';

    const fn = fullAnalysisData.summary?.filename || document.getElementById('summaryFilename').textContent || 'customer_journey_data.csv';
    const rows = fullAnalysisData.summary?.total_rows || fullAnalysisData.customer_count || 0;
    const cols = fullAnalysisData.summary?.total_columns || 19;

    document.getElementById('datasetFilename').textContent = fn;
    document.getElementById('datasetRowsPill').innerHTML = `<i class="fa-solid fa-users"></i> ${Number(rows).toLocaleString()} Customers`;
    document.getElementById('datasetColsPill').innerHTML = `<i class="fa-solid fa-table-columns"></i> ${cols} Columns`;

    const btnStart = document.getElementById('btnStartAnalysis');
    if (btnStart) {
      btnStart.disabled = false;
      btnStart.innerHTML = '<i class="fa-solid fa-play"></i> START ANALYSIS';
    }
    isAnalyzing = false;

    // Show sections
    document.getElementById('kpiSection').style.display = 'grid';
    document.getElementById('insightsSection').style.display = 'block';
    document.getElementById('chartsSection').style.display = 'grid';
    document.getElementById('investigationSection').style.display = 'block';

    if (fullAnalysisData && fullAnalysisData.analytics) {
      renderKPIs(fullAnalysisData.analytics.kpis || {});
      renderInsights(fullAnalysisData.analytics.business_insights || []);
      renderCharts(fullAnalysisData.analytics);
    }
    renderCustomerTable();

    // Smooth scroll down to KPIs
    const kpiSection = document.getElementById('kpiSection');
    if (kpiSection) {
      kpiSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

  } catch (err) {
    showUploadError('Error Loading Results', err.message || 'Failed to parse analysis results.');
    isAnalyzing = false;
  }
}

// 4. RENDER KPIS
function renderKPIs(kpis) {
  document.getElementById('kpiCustomers').textContent = Number(kpis.customers_analyzed || 0).toLocaleString();
  document.getElementById('kpiAbandonmentRate').textContent = (kpis.abandonment_rate || 0) + '%';
  document.getElementById('kpiHighRisk').textContent = Number(kpis.high_risk_customers || 0).toLocaleString();
  document.getElementById('kpiRevenueAtRisk').textContent = '₹' + Math.round(Number(kpis.revenue_at_risk || 0)).toLocaleString('en-IN');
  document.getElementById('kpiRecoveryOpportunity').textContent = '₹' + Math.round(Number(kpis.recovery_opportunity || 0)).toLocaleString('en-IN');
  document.getElementById('kpiRecoveryRate').textContent = (kpis.recovery_rate || 0) + '%';
}

// 5. RENDER AI INSIGHTS
function renderInsights(insights) {
  const container = document.getElementById('insightsList');
  container.innerHTML = '';
  if (!insights || !Array.isArray(insights)) return;

  insights.forEach(text => {
    const div = document.createElement('div');
    div.className = 'insight-item';
    
    // Process bold markdown
    const formatted = String(text).replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    div.innerHTML = `<i class="fa-solid fa-circle-check"></i> <span>${formatted}</span>`;
    container.appendChild(div);
  });
}

// 6. RENDER CHARTS
function renderCharts(analytics) {
  if (!analytics) return;

  // Chart 1: Friction Overview (Doughnut)
  const frictionCanvas = document.getElementById('frictionChart');
  if (frictionCanvas) {
    if (chartInstances.friction) {
      try { chartInstances.friction.destroy(); } catch (e) {}
    }
    const frictionCtx = frictionCanvas.getContext('2d');
    const frictionOverview = analytics.friction_overview || [];
    const frictionLabels = frictionOverview.map(f => f.label || f.key);
    const frictionCounts = frictionOverview.map(f => f.count || 0);

    chartInstances.friction = new Chart(frictionCtx, {
      type: 'doughnut',
      data: {
        labels: frictionLabels,
        datasets: [{
          data: frictionCounts,
          backgroundColor: ['#ef4444', '#f59e0b', '#3b82f6', '#8b5cf6', '#14b8a6', '#64748b', '#94a3b8', '#ec4899'],
          borderWidth: 2,
          borderColor: '#1e293b'
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'right', labels: { color: '#f8fafc', font: { family: 'Inter' } } }
        }
      }
    });
  }

  // Chart 2: Journey Funnel (Horizontal Bar)
  const funnelCanvas = document.getElementById('funnelChart');
  if (funnelCanvas) {
    if (chartInstances.funnel) {
      try { chartInstances.funnel.destroy(); } catch (e) {}
    }
    const funnelCtx = funnelCanvas.getContext('2d');
    const funnelStages = (analytics.funnel && analytics.funnel.stages) ? analytics.funnel.stages : [];
    const funnelLabels = funnelStages.map(s => s.stage);
    const funnelCounts = funnelStages.map(s => s.count);

    chartInstances.funnel = new Chart(funnelCtx, {
      type: 'bar',
      data: {
        labels: funnelLabels,
        datasets: [{
          label: 'Customers',
          data: funnelCounts,
          backgroundColor: '#3b82f6',
          borderRadius: 6
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false }
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: '#334155' } },
          y: { ticks: { color: '#f8fafc' }, grid: { display: false } }
        }
      }
    });
  }

  // Chart 3: Risk Distribution (Bar)
  const riskCanvas = document.getElementById('riskChart');
  if (riskCanvas) {
    if (chartInstances.risk) {
      try { chartInstances.risk.destroy(); } catch (e) {}
    }
    const riskCtx = riskCanvas.getContext('2d');
    const riskData = analytics.risk_distribution || {};
    const riskLabels = ['Low Risk', 'Needs Monitoring', 'High Risk', 'Immediate Attention'];
    const getRiskCount = (k) => {
      if (riskData[k] && typeof riskData[k].count === 'number') return riskData[k].count;
      if (typeof riskData[k] === 'number') return riskData[k];
      return 0;
    };
    const riskCounts = [
      getRiskCount('LOW'),
      getRiskCount('MEDIUM'),
      getRiskCount('HIGH'),
      getRiskCount('CRITICAL')
    ];

    chartInstances.risk = new Chart(riskCtx, {
      type: 'bar',
      data: {
        labels: riskLabels,
        datasets: [{
          label: 'Count',
          data: riskCounts,
          backgroundColor: ['#10b981', '#3b82f6', '#f59e0b', '#ef4444'],
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: '#f8fafc' }, grid: { display: false } },
          y: { ticks: { color: '#94a3b8' }, grid: { color: '#334155' } }
        }
      }
    });
  }
}

// 7. RENDER CUSTOMER INVESTIGATION TABLE WITH FILTERS
function renderCustomerTable() {
  if (!fullAnalysisData || !fullAnalysisData.customers) return;

  const searchTxt = (document.getElementById('searchInput').value || '').toLowerCase().trim();
  const riskFilter = document.getElementById('filterRisk').value;
  const frictionFilter = document.getElementById('filterFriction').value;
  const deviceFilter = document.getElementById('filterDevice').value;
  const typeFilter = document.getElementById('filterCustomerType').value;

  const tbody = document.getElementById('customerTableBody');
  tbody.innerHTML = '';

  const filtered = fullAnalysisData.customers.filter(c => {
    // Search
    if (searchTxt && !String(c.customer_id || '').toLowerCase().includes(searchTxt)) return false;
    // Risk
    if (riskFilter !== 'ALL' && String(c.risk_level || '').toUpperCase() !== riskFilter) return false;
    // Friction
    if (frictionFilter !== 'ALL' && String(c.friction_type || '').toUpperCase() !== frictionFilter) return false;
    // Device
    if (deviceFilter !== 'ALL' && String(c.device || '').toLowerCase() !== deviceFilter.toLowerCase()) return false;
    // Customer Type
    if (typeFilter !== 'ALL' && String(c.customer_type || '').toLowerCase() !== typeFilter.toLowerCase()) return false;

    return true;
  });

  if (filtered.length === 0) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td colspan="9" style="text-align:center; padding: 2rem; color: var(--text-muted);"><i class="fa-solid fa-filter-circle-xmark" style="font-size: 1.5rem; margin-bottom: 0.5rem; display: block;"></i> No customers match the selected filter criteria.</td>`;
    tbody.appendChild(tr);
    return;
  }

  filtered.slice(0, 100).forEach(c => {
    const tr = document.createElement('tr');
    tr.onclick = () => openCustomerModal(c.customer_id);

    const riskBadgeClass = getRiskBadgeClass(c.risk_level);
    const cartValFmt = '₹' + Number(c.cart_value || 0).toLocaleString('en-IN');
    const recActionClean = String(c.recommended_action || 'NO_ACTION').replace(/_/g, ' ');
    const isHighPriority = c.recovery_priority === 'CRITICAL' || c.recovery_priority === 'HIGH';

    tr.innerHTML = `
      <td><strong>${c.customer_id}</strong></td>
      <td><i class="fa-solid fa-${c.device === 'mobile' ? 'mobile-screen' : 'laptop'}"></i> ${c.device}</td>
      <td>${cartValFmt}</td>
      <td><span class="badge badge-medium">${c.friction_type}</span></td>
      <td><span class="badge ${riskBadgeClass}">${c.risk_score}% ${c.risk_level}</span></td>
      <td>${c.root_cause}</td>
      <td><strong>${recActionClean}</strong></td>
      <td><span class="text-${isHighPriority ? 'danger' : 'success'}">${c.recovery_priority}</span></td>
      <td><button class="btn btn-outline btn-sm"><i class="fa-solid fa-eye"></i> View</button></td>
    `;
    tbody.appendChild(tr);
  });
}

function getRiskBadgeClass(level) {
  const l = String(level).toUpperCase();
  if (l === 'CRITICAL') return 'badge-critical';
  if (l === 'HIGH') return 'badge-high';
  if (l === 'MEDIUM') return 'badge-medium';
  return 'badge-low';
}

// 8. OPEN CUSTOMER DETAIL MODAL
async function openCustomerModal(customerId) {
  try {
    const res = await fetch(`/api/customer/${currentAnalysisId}/${customerId}`);
    const c = await res.json();
    currentSelectedCustomer = c;

    document.getElementById('modalCustomerId').textContent = c.customer_id;
    document.getElementById('modalCartValue').textContent = '₹' + Number(c.cart_value || 0).toLocaleString('en-IN');
    document.getElementById('modalDevice').textContent = c.device;
    document.getElementById('modalCustomerType').textContent = c.customer_type;

    const riskBadge = document.getElementById('modalRiskBadge');
    riskBadge.textContent = `${c.risk.score}% ${c.risk.level}`;
    riskBadge.className = 'badge ' + getRiskBadgeClass(c.risk.level);

    // Journey Timeline
    const timeline = document.getElementById('modalJourneyTimeline');
    timeline.innerHTML = '';

    const journeyArr = Array.isArray(c.journey) ? c.journey : [c.journey];
    journeyArr.forEach((evt, idx) => {
      const evtStr = String(evt);
      const step = document.createElement('div');
      const isError = evtStr.toLowerCase().includes('fail') || evtStr.toLowerCase().includes('exit') || evtStr.toLowerCase().includes('error');
      step.className = 'timeline-step ' + (isError ? 'step-error' : '');
      step.innerHTML = isError ? `<i class="fa-solid fa-circle-exclamation"></i> ${evtStr}` : `<i class="fa-solid fa-circle-check"></i> ${evtStr}`;
      timeline.appendChild(step);

      if (idx < journeyArr.length - 1) {
        const arrow = document.createElement('span');
        arrow.className = 'timeline-arrow';
        arrow.innerHTML = '<i class="fa-solid fa-chevron-right"></i>';
        timeline.appendChild(arrow);
      }
    });

    // AI Diagnostics
    document.getElementById('modalAiConfidence').textContent = Math.round((c.ai_analysis.confidence || 0.85) * 100) + '%';
    document.getElementById('modalRootCause').textContent = c.ai_analysis.root_cause || 'Friction detected during journey.';

    const evidenceList = document.getElementById('modalEvidenceList');
    evidenceList.innerHTML = '';
    const evidenceArr = Array.isArray(c.ai_analysis.evidence) ? c.ai_analysis.evidence : [c.ai_analysis.evidence];
    evidenceArr.forEach(item => {
      if (item) {
        const li = document.createElement('li');
        li.textContent = item;
        evidenceList.appendChild(li);
      }
    });

    // Recovery
    document.getElementById('modalActionName').textContent = String(c.recovery.action || 'NO_ACTION').replace(/_/g, ' ');
    document.getElementById('modalActionReason').textContent = c.recovery.reason || '';
    document.getElementById('modalPriority').textContent = c.recovery.priority || 'LOW';

    // Reset simulation view
    document.getElementById('simulationResult').style.display = 'none';

    // Reset Gemini Deep-Dive view
    document.getElementById('deepdiveContent').style.display = 'none';
    const btnDeepDive = document.getElementById('btnGenerateDeepDive');
    if (btnDeepDive) {
      btnDeepDive.disabled = false;
      btnDeepDive.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Generate AI Deep-Dive';
    }

    document.getElementById('customerModal').style.display = 'flex';

  } catch (err) {
    showUploadError('Error Loading Customer Profile', err.message || 'Could not fetch customer details.');
  }
}

function closeModal() {
  document.getElementById('customerModal').style.display = 'none';
}

// 9. RECOVERY SIMULATION
async function runRecoverySimulation() {
  if (!currentSelectedCustomer) return;

  try {
    const res = await fetch('/api/simulate-recovery', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        analysis_id: currentAnalysisId,
        customer_id: currentSelectedCustomer.customer_id
      })
    });
    const sim = await res.json();

    document.getElementById('simBeforeScore').textContent = `${sim.before.risk_score}% Risk`;
    document.getElementById('simAfterScore').textContent = `${sim.after.risk_score}% Risk`;
    document.getElementById('simStatus').textContent = sim.status;
    document.getElementById('simRevenue').textContent = '₹' + Number(sim.revenue_recovered || 0).toLocaleString('en-IN');

    document.getElementById('simulationResult').style.display = 'block';

  } catch (err) {
    alert('Error running simulation: ' + err.message);
  }
}

// 10. ON-DEMAND GEMINI AI FORENSIC DEEP-DIVE
async function triggerGeminiDeepDive() {
  if (!currentSelectedCustomer || !currentAnalysisId) return;

  const btnDeepDive = document.getElementById('btnGenerateDeepDive');
  btnDeepDive.disabled = true;
  btnDeepDive.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Generating Gemini Diagnosis...';

  try {
    const res = await fetch(`/api/customer-deepdive/${currentAnalysisId}/${currentSelectedCustomer.customer_id}`, {
      method: 'POST'
    });

    const data = await res.json();

    if (!data.success || !data.deepdive) {
      alert('Deep-Dive generation failed: ' + (data.error_detail || 'Unknown error.'));
      btnDeepDive.disabled = false;
      btnDeepDive.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Generate AI Deep-Dive';
      return;
    }

    const dd = data.deepdive;
    document.getElementById('deepdivePsychology').textContent = dd.psychological_root_cause;

    const evidenceList = document.getElementById('deepdiveEvidenceList');
    evidenceList.innerHTML = '';
    const evArr = Array.isArray(dd.evidence_synthesis) ? dd.evidence_synthesis : [dd.evidence_synthesis];
    evArr.forEach(item => {
      if (item) {
        const li = document.createElement('li');
        li.textContent = item;
        evidenceList.appendChild(li);
      }
    });

    document.getElementById('deepdiveChannel').textContent = dd.recommended_outreach_channel || 'WhatsApp';
    document.getElementById('deepdiveMessageText').value = dd.personalized_outreach_copy || '';
    document.getElementById('deepdiveWinback').textContent = Math.round((dd.winback_probability || 0.75) * 100) + '%';

    document.getElementById('deepdiveContent').style.display = 'block';
    btnDeepDive.disabled = false;
    btnDeepDive.innerHTML = '<i class="fa-solid fa-circle-check text-success"></i> Deep-Dive Ready';

  } catch (err) {
    alert('Error generating deep-dive: ' + err.message);
    btnDeepDive.disabled = false;
    btnDeepDive.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Generate AI Deep-Dive';
  }
}

function copyOutreachMessage() {
  const textarea = document.getElementById('deepdiveMessageText');
  if (!textarea || !textarea.value) return;

  navigator.clipboard.writeText(textarea.value).then(() => {
    const btn = document.getElementById('btnCopyMessage');
    const origText = btn.innerHTML;
    btn.innerHTML = '<i class="fa-solid fa-check"></i> Copied!';
    setTimeout(() => {
      btn.innerHTML = origText;
    }, 2000);
  }).catch(() => {
    textarea.select();
    document.execCommand('copy');
  });
}

// 11. EXPORT ENRICHED CSV
function exportEnrichedCSV() {
  if (!currentAnalysisId) return;
  window.open(`/api/export/${currentAnalysisId}`, '_blank');
}

