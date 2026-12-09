/* app.js — 4-Class Brain Tumor Classifier Frontend */

const CLASS_COLORS = {
  'Glioma': '#dc3545',
  'Meningioma': '#fd7e14',
  'No Tumor': '#28a745',
  'Pituitary': '#6f42c1'
};

const CLASS_EMOJIS = {
  'Glioma': '🔴',
  'Meningioma': '🟠',
  'No Tumor': '🟢',
  'Pituitary': '🟣'
};

let modelsChart = null;

function handleFileSelect(input) {
  const label = document.getElementById('scan-name');
  const dz = document.getElementById('dz-scan');
  if (input.files.length > 0) {
    label.textContent = '✓ Selected: ' + input.files[0].name;
    dz.classList.add('has-file');
  }
}

// Drag & drop handlers
const dropZone = document.getElementById('dz-scan');
if (dropZone) {
  dropZone.addEventListener('dragover', e => {
    e.preventDefault();
    dropZone.style.borderColor = '#dc3545';
  });
  dropZone.addEventListener('dragleave', () => {
    dropZone.style.borderColor = '';
  });
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.style.borderColor = '';
    const inp = document.getElementById('imageFile');
    if (e.dataTransfer.files.length > 0) {
      inp.files = e.dataTransfer.files;
      handleFileSelect(inp);
    }
  });
}

// Form submit
document.getElementById('uploadForm').addEventListener('submit', async function(e) {
  e.preventDefault();

  const fileInput = document.getElementById('imageFile');
  if (!fileInput.files || fileInput.files.length === 0) {
    alert('Please select or drop a brain MRI scan image (JPG, PNG).');
    return;
  }

  const btn = document.getElementById('analyseBtn');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing Scan…';
  document.getElementById('loadingDiv').classList.remove('d-none');
  document.getElementById('resultsPanel').style.display = 'none';

  const formData = new FormData(this);

  try {
    const response = await fetch('/predict', {
      method: 'POST',
      body: formData
    });
    const data = await response.json();

    if (data.error) {
      alert('Diagnostic Error: ' + data.error);
    } else {
      renderResults(data);
      document.getElementById('resultsPanel').style.display = 'block';
      document.getElementById('resultsPanel').scrollIntoView({ behavior: 'smooth' });
    }
  } catch (err) {
    alert('Server communication error: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<i class="bi bi-activity me-2"></i>Run Diagnostic Analysis';
    document.getElementById('loadingDiv').classList.add('d-none');
  }
});

function renderResults(data) {
  const pred = data.prediction;
  const xai = data.xai_explanation;

  // Badge & Label
  const badge = document.getElementById('predBadge');
  const color = CLASS_COLORS[pred.label] || '#dc3545';
  badge.style.background = color + '22';
  badge.style.border = `2px solid ${color}`;
  badge.textContent = CLASS_EMOJIS[pred.label] || '🧠';

  document.getElementById('predLabel').textContent = pred.label;
  document.getElementById('predConf').textContent = pred.confidence_pct + '%';

  // Probability Bars
  const barsContainer = document.getElementById('probBars');
  barsContainer.innerHTML = '';
  Object.entries(pred.probabilities).forEach(([label, pct]) => {
    const barColor = CLASS_COLORS[label] || '#8b949e';
    barsContainer.innerHTML += `
      <div class="prob-bar-wrap mb-2">
        <div class="d-flex justify-content-between small text-muted mb-1">
          <span>${label}</span>
          <span class="fw-bold" style="color: ${barColor}">${pct}%</span>
        </div>
        <div class="prob-bar-track" style="height: 8px; background: #21262d; border-radius: 4px;">
          <div class="prob-bar-fill" style="width: ${pct}%; height: 100%; border-radius: 4px; background: ${barColor}; transition: width 0.8s ease;"></div>
        </div>
      </div>
    `;
  });

  // Images
  document.getElementById('origImg').src = 'data:image/png;base64,' + data.original_image;
  document.getElementById('gradcamImg').src = 'data:image/png;base64,' + data.gradcam_image;

  // X-AI Content
  const suggestionsHtml = xai.suggestions.map(s => `<li class="mb-1">${s}</li>`).join('');
  document.getElementById('xaiContent').innerHTML = `
    <div class="mb-3">
      <span class="badge" style="background:${xai.color}; font-size: 0.85rem;">${xai.severity}</span>
      <span class="ms-2 text-muted small"><strong>Subtype:</strong> ${xai.subtype}</span>
    </div>
    <div class="small mb-2"><strong>Anatomical Location:</strong> ${xai.location}</div>
    <p class="small text-muted mb-3">${xai.description}</p>
    <div class="card p-3" style="background: rgba(255,255,255,0.03); border: 1px solid #30363d; border-radius: 8px;">
      <h6 class="small fw-bold text-white mb-2"><i class="bi bi-clipboard2-pulse text-danger me-2"></i>Clinical Protocol:</h6>
      <ul class="small text-muted mb-0 ps-3">
        ${suggestionsHtml}
      </ul>
    </div>
  `;

  // Multi-model Consensus
  const allModels = data.all_model_predictions;
  let modelRowsHtml = '';
  const modelNames = [];
  const modelConfs = [];
  const modelColors = [];

  Object.entries(allModels).forEach(([mName, info]) => {
    const mColor = CLASS_COLORS[info.label] || '#8b949e';
    modelRowsHtml += `
      <div class="d-flex align-items-center justify-content-between py-2 border-bottom border-secondary">
        <div>
          <strong class="text-white">${mName}</strong>
          <div class="small" style="color: ${mColor}">${info.label}</div>
        </div>
        <div class="text-end">
          <span class="badge" style="background:${mColor}">${info.confidence}%</span>
        </div>
      </div>
    `;
    modelNames.push(mName);
    modelConfs.push(info.confidence);
    modelColors.push(mColor);
  });
  document.getElementById('allModelsContent').innerHTML = modelRowsHtml;

  // Chart
  if (modelsChart) modelsChart.destroy();
  const ctx = document.getElementById('modelsChart').getContext('2d');
  modelsChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: modelNames,
      datasets: [{
        label: 'Confidence (%)',
        data: modelConfs,
        backgroundColor: modelColors.map(c => c + 'aa'),
        borderColor: modelColors,
        borderWidth: 2,
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#8b949e' }, grid: { color: '#21262d' } },
        y: { min: 0, max: 100, ticks: { color: '#8b949e' }, grid: { color: '#21262d' } }
      }
    }
  });
}
