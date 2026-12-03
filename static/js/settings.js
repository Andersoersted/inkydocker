/* Settings page: displays and image tagging. */
(function () {
  'use strict';
  const { api, toast, busy, escapeHtml, confirm } = window.Inky;
  const $ = id => document.getElementById(id);
  let modal;
  let probedName = '';

  // ---- Displays ---------------------------------------------------------------

  function deviceCard(d) {
    return `
      <div class="col" data-id="${d.id}">
        <div class="card h-100 shadow-sm device-card" style="border-left-color: ${escapeHtml(d.color)}">
          <div class="card-body">
            <div class="d-flex align-items-start mb-2">
              <div class="me-auto">
                <h3 class="h6 mb-0"><span class="status-dot ${d.online ? 'on' : ''}"></span>${escapeHtml(d.name)}</h3>
                <div class="small text-muted">${d.online ? 'Online' : 'Offline'} · <a href="${escapeHtml(d.url)}" target="_blank" rel="noopener">${escapeHtml(d.address)}</a></div>
              </div>
              <div class="dropdown">
                <button class="btn btn-sm btn-light" data-bs-toggle="dropdown" aria-label="More actions"><i class="bi bi-three-dots-vertical"></i></button>
                <ul class="dropdown-menu dropdown-menu-end">
                  <li><button class="dropdown-item" data-action="edit"><i class="bi bi-pencil me-2"></i>Edit</button></li>
                  <li><button class="dropdown-item" data-action="refresh-info"><i class="bi bi-arrow-repeat me-2"></i>Re-read display info</button></li>
                  <li><hr class="dropdown-divider"></li>
                  <li><button class="dropdown-item" data-action="update"><i class="bi bi-cloud-download me-2"></i>Update display software</button></li>
                  <li><button class="dropdown-item" data-action="system_update"><i class="bi bi-arrow-clockwise me-2"></i>System update &amp; reboot</button></li>
                  <li><a class="dropdown-item" href="${escapeHtml(d.url)}/backup" download><i class="bi bi-hdd me-2"></i>Download backup</a></li>
                  <li><hr class="dropdown-divider"></li>
                  <li><button class="dropdown-item text-danger" data-action="delete"><i class="bi bi-trash me-2"></i>Remove</button></li>
                </ul>
              </div>
            </div>
            <dl class="row small mb-0">
              <dt class="col-5 text-muted fw-normal">Model</dt><dd class="col-7 mb-1">${escapeHtml(d.display_name || 'Unknown')}</dd>
              <dt class="col-5 text-muted fw-normal">Resolution</dt><dd class="col-7 mb-1">${escapeHtml(d.resolution || '–')}</dd>
              <dt class="col-5 text-muted fw-normal">Orientation</dt><dd class="col-7 mb-1">${d.orientation === 'portrait' ? 'Portrait' : 'Landscape'}</dd>
              <dt class="col-5 text-muted fw-normal">Showing</dt><dd class="col-7 mb-0 text-truncate">${d.current ? escapeHtml(d.current.name) : '–'}</dd>
            </dl>
          </div>
        </div>
      </div>`;
  }

  function renderDevices() {
    const list = Inky.devices();
    $('deviceList').innerHTML = list.map(deviceCard).join('');
    $('noDevices').classList.toggle('d-none', list.length > 0);
  }

  function replaceDevices(list) {
    window.INKY.devices = list;
    renderDevices();
    Inky.refreshDeviceSelect();
  }

  function openDeviceForm(device) {
    $('deviceModalTitle').textContent = device ? 'Edit display' : 'Add display';
    $('deviceId').value = device ? device.id : '';
    $('deviceAddress').value = device ? device.address : '';
    $('deviceName').value = device ? device.name : '';
    $('deviceOrientation').value = device ? device.orientation : 'landscape';
    $('deviceResolution').value = device ? (device.resolution || '') : '';
    $('deviceResolution').placeholder = device ? '800x480' : 'Detected automatically';
    $('deviceColor').value = device ? device.color : '#3b82f6';
    $('deviceColor').closest('div').classList.toggle('d-none', !device);
    probedName = '';
    $('probeResult').textContent = 'The IP address or host name of the display.';
    $('probeResult').className = 'form-text';
    modal.show();
  }

  async function probe() {
    const address = $('deviceAddress').value.trim();
    if (!address) { toast('Enter the address first', 'warning'); return; }
    const result = await busy($('deviceProbe'), () => api('GET', `/api/devices/probe?address=${encodeURIComponent(address)}`));
    if (result) {
      const info = result.info;
      probedName = info.display_name;
      $('probeResult').innerHTML = `<i class="bi bi-check-circle-fill text-success"></i> Found ${escapeHtml(info.display_name)}${info.resolution ? `, ${escapeHtml(info.resolution)}` : ''}`;
      if (info.resolution) $('deviceResolution').value = info.resolution;
      if (!$('deviceName').value) $('deviceName').value = info.display_name;
    } else {
      $('probeResult').textContent = 'Could not connect. Check the address, or enter the resolution manually.';
      $('probeResult').className = 'form-text text-danger';
    }
  }

  async function saveDevice(e) {
    e.preventDefault();
    const id = $('deviceId').value;
    const payload = {
      address: $('deviceAddress').value.trim(), name: $('deviceName').value.trim(),
      orientation: $('deviceOrientation').value, resolution: $('deviceResolution').value.trim(),
    };
    if (id) payload.color = $('deviceColor').value;
    else if (probedName) payload.display_name = probedName;
    const result = await busy($('deviceSave'), () =>
      id ? api('PUT', `/api/devices/${id}`, payload) : api('POST', '/api/devices', payload));
    if (!result) return;
    modal.hide();
    const list = Inky.devices().filter(d => d.id !== result.device.id);
    list.push(result.device);
    list.sort((a, b) => a.id - b.id);
    replaceDevices(list);
    if (!id && list.length === 1) Inky.setTargetDevice(result.device.id);
    toast(id ? 'Display saved' : `Added ${result.device.name}`);
  }

  async function deviceAction(action, device, button) {
    if (action === 'edit') return openDeviceForm(device);
    if (action === 'refresh-info') {
      try {
        const result = await api('PUT', `/api/devices/${device.id}`, { refresh_info: true });
        replaceDevices(Inky.devices().map(d => d.id === device.id ? result.device : d));
        toast('Display info updated');
      } catch (err) { toast(err.message, 'danger'); }
      return;
    }
    if (action === 'delete') {
      const yes = await confirm(`Remove "${device.name}"? Its scheduled sends are removed too.`, { title: 'Remove display', ok: 'Remove', danger: true });
      if (!yes) return;
      try {
        await api('DELETE', `/api/devices/${device.id}`);
        replaceDevices(Inky.devices().filter(d => d.id !== device.id));
        toast('Display removed');
      } catch (err) { toast(err.message, 'danger'); }
      return;
    }
    const labels = { update: 'update the display software', system_update: 'run a system update and reboot' };
    if (labels[action]) {
      const yes = await confirm(`This will ${labels[action]} on "${device.name}". It may be unavailable for a few minutes.`, { title: 'Are you sure?', ok: 'Continue' });
      if (!yes) return;
      try {
        const result = await api('POST', `/api/devices/${device.id}/command/${action}`);
        toast(result.message);
      } catch (err) { toast(err.message, 'danger'); }
    }
  }

  async function refreshStatus() {
    const list = Inky.devices();
    await busy($('refreshStatus'), async () => {
      await Promise.all(list.map(d => api('GET', `/api/devices/${d.id}/status`).then(r => { d.online = r.online; }).catch(() => { d.online = false; })));
    });
    replaceDevices(list);
  }

  // ---- Tagging ----------------------------------------------------------------

  async function loadTagStatus() {
    try {
      const s = await api('GET', '/api/tagging/status');
      const parts = [`${s.total} image${s.total === 1 ? '' : 's'}`];
      if (s.pending) parts.push(`${s.pending} waiting to be tagged`);
      if (s.untagged) parts.push(`${s.untagged} without tags`);
      $('tagStatus').textContent = parts.join(' · ');
      if (s.pending) setTimeout(loadTagStatus, 5000);
    } catch (err) { $('tagStatus').textContent = err.message; }
  }

  async function tagAction(action, button) {
    if (action === 'retag-all') {
      const yes = await confirm('Replace the tags of every image, including tags you added yourself?', { title: 'Re-tag all images', ok: 'Re-tag all', danger: true });
      if (!yes) return;
    }
    const result = await busy(button, () => api('POST', `/api/tagging/${action}`));
    if (result) { toast(result.message); setTimeout(loadTagStatus, 1500); }
  }

  async function testTagging(e) {
    e.preventDefault();
    const file = $('testFile').files[0];
    if (!file) return;
    const form = new FormData();
    form.append('file', file);
    form.append('model', $('testModel').value);
    $('testResult').innerHTML = '';
    await busy($('testBtn'), async () => {
      const { task_id } = await api('POST', '/api/tagging/test', form);
      const started = Date.now();
      for (;;) {
        await new Promise(r => setTimeout(r, 1500));
        const r = await api('GET', `/api/tasks/${task_id}`);
        if (r.state === 'done') { showTest(r.result, file); return; }
        if (r.state === 'failed') throw new Error(`Tagging failed: ${r.error}`);
        if (Date.now() - started > 10 * 60 * 1000) throw new Error('Tagging is taking too long. Check the worker logs.');
      }
    });
  }

  function showTest(result, file) {
    const threshold = parseFloat($('tagConfidence').value);
    const url = URL.createObjectURL(file);
    $('testResult').innerHTML = `
      <div class="d-flex gap-3">
        <img src="${url}" class="rounded" style="width: 120px; height: 120px; object-fit: cover" alt="">
        <div class="flex-grow-1 small">
          <div class="mb-2">Tags with your saved settings: ${result.tags.map(t => `<span class="tag">${escapeHtml(t)}</span>`).join(' ') || '<em>none</em>'}</div>
          ${result.scores.map(s => `
            <div class="d-flex align-items-center gap-2 mb-1 ${s.confidence >= threshold ? '' : 'text-muted'}">
              <span style="width: 8rem" class="text-truncate">${escapeHtml(s.tag)}</span>
              <div class="progress flex-grow-1" style="height: .5rem"><div class="progress-bar ${s.confidence >= threshold ? '' : 'bg-secondary'}" style="width: ${Math.min(100, s.confidence * 200)}%"></div></div>
              <span style="width: 3rem" class="text-end">${s.confidence.toFixed(2)}</span>
            </div>`).join('')}
        </div>
      </div>`;
  }

  // ---- Wiring -----------------------------------------------------------------

  document.addEventListener('DOMContentLoaded', () => {
    modal = new bootstrap.Modal($('deviceModal'));
    renderDevices();
    if (location.hash === '#displays' && !Inky.devices().length) openDeviceForm(null);

    $('addDisplayBtn').addEventListener('click', () => openDeviceForm(null));
    $('deviceProbe').addEventListener('click', probe);
    $('deviceForm').addEventListener('submit', saveDevice);
    $('refreshStatus').addEventListener('click', refreshStatus);
    $('deviceList').addEventListener('click', e => {
      const button = e.target.closest('[data-action]');
      if (!button) return;
      const id = parseInt(button.closest('[data-id]').dataset.id, 10);
      deviceAction(button.dataset.action, Inky.devices().find(d => d.id === id), button);
    });

    $('tagMax').addEventListener('input', () => { $('tagMaxValue').textContent = $('tagMax').value; });
    $('tagConfidence').addEventListener('input', () => { $('tagConfidenceValue').textContent = parseFloat($('tagConfidence').value).toFixed(2); });
    $('taggingForm').addEventListener('submit', async e => {
      e.preventDefault();
      const result = await busy(e.submitter, () => api('PUT', '/api/settings/tagging', {
        enabled: $('tagEnabled').checked, model: $('tagModel').value,
        max_tags: parseInt($('tagMax').value, 10), min_confidence: parseFloat($('tagConfidence').value),
      }));
      if (result) toast(result.message);
    });
    $('tagUntagged').addEventListener('click', () => tagAction('tag-untagged', $('tagUntagged')));
    $('retagAll').addEventListener('click', () => tagAction('retag-all', $('retagAll')));
    $('testForm').addEventListener('submit', testTagging);
    loadTagStatus();
  });
})();
