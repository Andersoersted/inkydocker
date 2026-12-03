/* InkyDocker shared helpers: API calls, toasts, confirm dialog, target display, crop editor. */
(function () {
  'use strict';

  const DEVICE_KEY = 'inky.device';
  const deviceListeners = [];

  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  async function api(method, url, data) {
    const options = { method, headers: { 'X-CSRFToken': window.INKY.csrf, Accept: 'application/json' } };
    if (data instanceof FormData) {
      options.body = data;
    } else if (data !== undefined) {
      options.body = JSON.stringify(data);
      options.headers['Content-Type'] = 'application/json';
    }
    let response;
    try {
      response = await fetch(url, options);
    } catch (err) {
      throw new Error('Could not reach InkyDocker. Is it running?');
    }
    let json = null;
    try { json = await response.json(); } catch (err) { /* not JSON */ }
    if (response.status === 401) { window.location.reload(); }
    if (!response.ok || !json || json.ok === false) {
      throw new Error((json && json.error) || `Request failed (HTTP ${response.status})`);
    }
    return json;
  }

  function toast(message, type = 'success', delay) {
    const icons = { success: 'check-circle-fill', danger: 'exclamation-octagon-fill', warning: 'exclamation-triangle-fill', info: 'info-circle-fill' };
    const el = document.createElement('div');
    el.className = `toast align-items-center text-bg-${type} border-0`;
    el.setAttribute('role', type === 'danger' ? 'alert' : 'status');
    el.innerHTML = `<div class="d-flex"><div class="toast-body"><i class="bi bi-${icons[type] || icons.info} me-2"></i>${escapeHtml(message)}</div>
      <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button></div>`;
    document.getElementById('toasts').appendChild(el);
    const t = new bootstrap.Toast(el, { delay: delay || (type === 'danger' ? 9000 : 4000) });
    el.addEventListener('hidden.bs.toast', () => el.remove());
    t.show();
  }

  function confirmDialog(message, { title = 'Are you sure?', ok = 'OK', danger = false } = {}) {
    return new Promise(resolve => {
      const modalEl = document.getElementById('confirmModal');
      const okBtn = document.getElementById('confirmOk');
      document.getElementById('confirmTitle').textContent = title;
      document.getElementById('confirmBody').textContent = message;
      okBtn.textContent = ok;
      okBtn.className = `btn ${danger ? 'btn-danger' : 'btn-primary'}`;
      const modal = bootstrap.Modal.getOrCreateInstance(modalEl);
      let answer = false;
      const onOk = () => { answer = true; modal.hide(); };
      okBtn.addEventListener('click', onOk, { once: true });
      modalEl.addEventListener('hidden.bs.modal', () => { okBtn.removeEventListener('click', onOk); resolve(answer); }, { once: true });
      modal.show();
    });
  }

  /** Run an async action while a button shows a spinner. Errors become toasts. */
  async function busy(button, action) {
    const original = button ? button.innerHTML : null;
    if (button) {
      button.disabled = true;
      button.innerHTML = `<span class="spinner-border spinner-border-sm me-1" aria-hidden="true"></span>${button.dataset.busy || 'Working…'}`;
    }
    try {
      return await action();
    } catch (err) {
      toast(err.message, 'danger');
      return undefined;
    } finally {
      if (button) { button.disabled = false; button.innerHTML = original; }
    }
  }

  // ---- Target display ------------------------------------------------------

  function devices() { return window.INKY.devices || []; }

  function targetDevice() {
    const list = devices();
    const saved = parseInt(localStorage.getItem(DEVICE_KEY), 10);
    return list.find(d => d.id === saved) || list[0] || null;
  }

  function setTargetDevice(id) {
    localStorage.setItem(DEVICE_KEY, String(id));
    const select = document.getElementById('targetDevice');
    if (select) select.value = String(id);
    deviceListeners.forEach(cb => cb(targetDevice()));
  }

  function fillDeviceSelect(select, selectedId) {
    select.innerHTML = devices().map(d =>
      `<option value="${d.id}">${escapeHtml(d.name)}${d.online ? '' : ' (offline)'}</option>`).join('');
    if (selectedId != null) select.value = String(selectedId);
  }

  function refreshDeviceSelect() {
    const select = document.getElementById('targetDevice');
    if (!select) return;
    const current = targetDevice();
    fillDeviceSelect(select, current && current.id);
    const box = document.getElementById('targetDeviceBox');
    box.classList.toggle('d-flex', devices().length > 0);
    box.classList.toggle('d-none', devices().length === 0);
  }

  function initDeviceSelect() {
    const select = document.getElementById('targetDevice');
    if (!select) return;
    refreshDeviceSelect();
    select.addEventListener('change', () => setTargetDevice(parseInt(select.value, 10)));
  }

  /** Send a picture to the selected display. `url` is the API endpoint. */
  async function sendToTarget(url, button) {
    const device = targetDevice();
    if (!device) {
      toast('Add a display in Settings first.', 'warning');
      return;
    }
    if (button) button.dataset.busy = 'Sending…';
    const result = await busy(button, () => api('POST', url, { device_id: device.id }));
    if (result) toast(result.message || `Sent to ${device.name}`);
    return result;
  }

  // ---- Crop editor ---------------------------------------------------------

  const crop = (() => {
    let cropper = null;
    let options = null;
    let scale = 1;
    let frame = null;

    const el = id => document.getElementById(id);

    function aspectFor(deviceId) {
      const d = devices().find(x => x.id === deviceId);
      return d && d.view_width && d.view_height ? d.view_width / d.view_height : NaN;
    }

    function drawPreview() {
      frame = null;
      if (!cropper) return;
      const canvas = el('cropPreview');
      const box = canvas.parentElement.getBoundingClientRect();
      const data = cropper.getData();
      const ratio = data.width && data.height ? data.width / data.height : 1;
      const w = Math.max(1, Math.round(box.width));
      const h = Math.max(1, Math.round(w / ratio));
      const source = cropper.getCroppedCanvas({ width: w * 2, height: h * 2 });
      canvas.width = w * 2;
      canvas.height = h * 2;
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      if (source) canvas.getContext('2d').drawImage(source, 0, 0);
    }

    function schedulePreview() {
      if (!frame) frame = requestAnimationFrame(drawPreview);
    }

    function destroy() {
      if (cropper) { cropper.destroy(); cropper = null; }
    }

    function start() {
      destroy();
      const image = el('cropImage');
      const deviceId = parseInt(el('cropDevice').value, 10);
      cropper = new Cropper(image, {
        viewMode: 1,
        autoCropArea: 1,
        aspectRatio: aspectFor(deviceId),
        checkOrientation: false, // the server already sends an upright picture
        background: false,
        responsive: true,
        ready() {
          scale = options.width / image.naturalWidth;
          if (options.crop) {
            cropper.setData({ x: options.crop.x / scale, y: options.crop.y / scale,
              width: options.crop.width / scale, height: options.crop.height / scale });
          }
          schedulePreview();
        },
        crop: schedulePreview,
      });
    }

    function open(opts) {
      options = opts;
      el('cropTitle').textContent = opts.title || 'Crop';
      const select = el('cropDevice');
      const list = devices();
      select.closest('div').querySelector('label').hidden = !list.length;
      select.hidden = !list.length;
      if (list.length) {
        const target = targetDevice();
        fillDeviceSelect(select, target && target.id);
      }
      el('cropHint').textContent = list.length
        ? 'Drag the box to choose what the display shows. Scroll to zoom.'
        : 'Add a display in Settings to crop to its exact shape.';
      // Cropper needs the image loaded *and* the modal visible to measure itself.
      const image = el('cropImage');
      let loaded = false;
      let shown = false;
      const ready = () => { if (loaded && shown) start(); };
      image.onload = () => { loaded = true; ready(); };
      image.onerror = () => toast('Could not load the picture for cropping', 'danger');
      el('cropModal').addEventListener('shown.bs.modal', () => { shown = true; ready(); }, { once: true });
      image.src = opts.imageUrl;
      bootstrap.Modal.getOrCreateInstance(el('cropModal')).show();
    }

    function init() {
      if (!el('cropModal')) return;
      el('cropDevice').addEventListener('change', () => {
        if (cropper) { cropper.setAspectRatio(aspectFor(parseInt(el('cropDevice').value, 10))); }
      });
      el('cropModal').addEventListener('hidden.bs.modal', () => { destroy(); el('cropImage').removeAttribute('src'); });
      el('cropSave').addEventListener('click', async () => {
        if (!cropper) return;
        const d = cropper.getData(true);
        const device = devices().find(x => x.id === parseInt(el('cropDevice').value, 10));
        const payload = { x: Math.round(d.x * scale), y: Math.round(d.y * scale),
          width: Math.round(d.width * scale), height: Math.round(d.height * scale),
          resolution: device ? device.resolution : null };
        const result = await busy(el('cropSave'), () => api('PUT', options.saveUrl, payload));
        if (result) {
          bootstrap.Modal.getInstance(el('cropModal')).hide();
          toast('Crop saved');
          if (options.onSaved) options.onSaved(result);
        }
      });
      el('cropReset').addEventListener('click', async () => {
        const result = await busy(el('cropReset'), () => api('DELETE', options.saveUrl));
        if (result) {
          bootstrap.Modal.getInstance(el('cropModal')).hide();
          toast('Using automatic crop');
          if (options.onSaved) options.onSaved(result);
        }
      });
    }

    return { open, init };
  })();

  // ---- Misc ------------------------------------------------------------------

  function debounce(fn, wait = 250) {
    let timer;
    return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), wait); };
  }

  function formatBytes(bytes) {
    if (!bytes && bytes !== 0) return '';
    const units = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (bytes >= 1024 && i < units.length - 1) { bytes /= 1024; i++; }
    return `${bytes.toFixed(i ? 1 : 0)} ${units[i]}`;
  }

  function timeAgo(iso) {
    if (!iso) return 'never';
    const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
    if (seconds < 60) return 'just now';
    const steps = [[60, 'minute'], [24, 'hour'], [30, 'day'], [12, 'month'], [Infinity, 'year']];
    let value = seconds / 60;
    for (const [limit, unit] of steps) {
      if (value < limit) { const n = Math.floor(value); return `${n} ${unit}${n === 1 ? '' : 's'} ago`; }
      value /= limit;
    }
    return '';
  }

  window.Inky = {
    api, toast, confirm: confirmDialog, busy, escapeHtml, debounce, formatBytes, timeAgo,
    devices, targetDevice, setTargetDevice, fillDeviceSelect, refreshDeviceSelect, sendToTarget,
    onDeviceChange: cb => deviceListeners.push(cb),
    crop,
  };

  document.addEventListener('DOMContentLoaded', () => {
    initDeviceSelect();
    crop.init();
  });
})();
