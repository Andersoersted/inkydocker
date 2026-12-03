/* Screenshots page: Browserless settings and website screenshots. */
(function () {
  'use strict';
  const { api, toast, busy, escapeHtml, confirm } = window.Inky;
  const $ = id => document.getElementById(id);
  let shots = [];

  function cardHtml(s) {
    const version = s.last_updated ? new Date(s.last_updated).getTime() : 0;
    return `
      <div class="col" data-id="${s.id}">
        <div class="card pic-card h-100 shadow-sm">
          <a class="pic-thumb shot-thumb" href="${s.full}" target="_blank" rel="noopener" title="Open full screenshot">
            ${s.missing ? '<div class="text-muted p-4 text-center"><i class="bi bi-exclamation-triangle"></i> File missing – refresh it</div>'
              : `<img src="${s.thumb}&t=${version}" loading="lazy" alt="${escapeHtml(s.name)}">`}
          </a>
          <div class="card-body p-3">
            <h2 class="h6 mb-1 text-truncate">${escapeHtml(s.name)}</h2>
            <a class="small text-truncate d-block" href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(s.url)}</a>
            <div class="small text-muted mt-1"><i class="bi bi-clock"></i> Updated ${Inky.timeAgo(s.last_updated)}
              ${s.has_crop ? ' · <i class="bi bi-crop"></i> cropped' : ''}</div>
          </div>
          <div class="card-footer bg-transparent border-0 p-3 pt-0 d-flex flex-wrap gap-1">
            <button class="btn btn-sm btn-primary flex-grow-1" data-action="send" data-busy="Sending…" ${s.missing ? 'disabled' : ''}>
              <i class="bi bi-send"></i> Send</button>
            <button class="btn btn-sm btn-outline-secondary" data-action="refresh" data-busy="Capturing…" title="Take a new screenshot">
              <i class="bi bi-arrow-clockwise"></i></button>
            <button class="btn btn-sm btn-outline-secondary" data-action="crop" title="Crop" ${s.missing ? 'disabled' : ''}>
              <i class="bi bi-crop"></i></button>
            <button class="btn btn-sm btn-outline-secondary" data-action="edit" title="Edit"><i class="bi bi-pencil"></i></button>
            <button class="btn btn-sm btn-outline-danger" data-action="delete" title="Delete"><i class="bi bi-trash"></i></button>
          </div>
        </div>
      </div>`;
  }

  function render() {
    $('grid').innerHTML = shots.map(cardHtml).join('');
    $('emptyState').classList.toggle('d-none', shots.length > 0);
  }

  function upsert(shot) {
    const i = shots.findIndex(s => s.id === shot.id);
    if (i >= 0) shots[i] = shot; else shots.push(shot);
    shots.sort((a, b) => a.name.localeCompare(b.name));
    render();
  }

  async function load() {
    try {
      shots = (await api('GET', '/api/screenshots')).screenshots;
      render();
    } catch (err) { toast(err.message, 'danger'); }
  }

  function openForm(shot) {
    $('shotModalTitle').textContent = shot ? 'Edit website' : 'Add website';
    $('shotId').value = shot ? shot.id : '';
    $('shotName').value = shot ? shot.name : '';
    $('shotUrl').value = shot ? shot.url : '';
    bootstrap.Modal.getOrCreateInstance($('shotModal')).show();
  }

  async function act(action, id, button) {
    const shot = shots.find(s => s.id === id);
    if (action === 'send') {
      await Inky.sendToTarget(`/api/screenshots/${id}/send`, button);
    } else if (action === 'refresh') {
      const result = await busy(button, () => api('POST', `/api/screenshots/${id}/refresh`));
      if (result) { upsert(result.screenshot); toast('Screenshot updated'); }
    } else if (action === 'crop') {
      try {
        const info = await api('GET', `/api/screenshots/${id}`);
        Inky.crop.open({
          title: `Crop ${info.name}`, imageUrl: info.full, width: info.width, height: info.height, crop: info.crop,
          saveUrl: `/api/screenshots/${id}/crop`,
          onSaved: result => { if (result.screenshot) upsert(result.screenshot); },
        });
      } catch (err) { toast(err.message, 'danger'); }
    } else if (action === 'edit') {
      openForm(shot);
    } else if (action === 'delete') {
      const yes = await confirm(`Delete "${shot.name}"? Scheduled sends of it are removed too.`,
        { title: 'Delete screenshot', ok: 'Delete', danger: true });
      if (!yes) return;
      try {
        await api('DELETE', `/api/screenshots/${id}`);
        shots = shots.filter(s => s.id !== id);
        render();
        toast('Screenshot deleted');
      } catch (err) { toast(err.message, 'danger'); }
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    $('addBtn').addEventListener('click', () => openForm(null));

    $('browserlessForm').addEventListener('submit', async e => {
      e.preventDefault();
      const button = e.submitter;
      const result = await busy(button, () => api('PUT', '/api/browserless', {
        address: $('blAddress').value, port: $('blPort').value, token: $('blToken').value,
      }));
      if (result) {
        toast(result.message);
        $('addBtn').disabled = false;
        bootstrap.Collapse.getOrCreateInstance($('browserlessPanel')).hide();
      }
    });

    $('shotForm').addEventListener('submit', async e => {
      e.preventDefault();
      const id = $('shotId').value;
      const payload = { name: $('shotName').value.trim(), url: $('shotUrl').value.trim() };
      const result = await busy($('shotSave'), () =>
        id ? api('PUT', `/api/screenshots/${id}`, payload) : api('POST', '/api/screenshots', payload));
      if (result) {
        upsert(result.screenshot);
        bootstrap.Modal.getInstance($('shotModal')).hide();
        toast(id ? 'Screenshot saved' : 'Screenshot captured');
      }
    });

    $('grid').addEventListener('click', e => {
      const button = e.target.closest('[data-action]');
      if (!button) return;
      act(button.dataset.action, parseInt(button.closest('[data-id]').dataset.id, 10), button);
    });

    load();
  });
})();
