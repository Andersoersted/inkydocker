/* Gallery page: browse, search, upload, tag, crop and send images. */
(function () {
  'use strict';
  const { api, toast, busy, escapeHtml, confirm } = window.Inky;
  const $ = id => document.getElementById(id);
  const enc = encodeURIComponent;

  const state = { page: 0, hasMore: true, loading: false, query: '', favorites: false, images: new Map(), current: null, total: 0 };

  // ---- Now showing ----------------------------------------------------------

  function renderNowShowing() {
    const box = $('nowShowing');
    if (!box) return;
    const target = Inky.targetDevice();
    box.innerHTML = Inky.devices().map(d => `
      <button type="button" class="now-card ${target && target.id === d.id ? 'is-target' : ''}" data-device="${d.id}"
              title="Select ${escapeHtml(d.name)} as the display to send to">
        <div class="now-thumb">${d.current ? `<img src="${d.current.thumb}" alt="">` : '<i class="bi bi-image text-muted"></i>'}</div>
        <div class="text-start small lh-sm">
          <div class="fw-semibold text-truncate"><span class="status-dot ${d.online ? 'on' : ''}"></span>${escapeHtml(d.name)}</div>
          <div class="text-muted text-truncate">${d.current ? escapeHtml(d.current.name) : 'Nothing sent yet'}</div>
        </div>
      </button>`).join('');
  }

  function markSent(filename) {
    const target = Inky.targetDevice();
    if (!target) return;
    target.last_sent = filename;
    target.current = { kind: 'image', name: filename, thumb: `/thumbnail/${enc(filename)}`, full: `/images/${enc(filename)}/preview` };
    target.online = true;
    renderNowShowing();
  }

  // ---- Grid -----------------------------------------------------------------

  function tagsHtml(image) {
    if (image.pending) return '<span class="text-muted small"><span class="spinner-border spinner-border-sm me-1"></span>Tagging…</span>';
    if (!image.tags.length) return '<span class="text-muted small">No tags</span>';
    return image.tags.slice(0, 4).map(t => `<span class="tag">${escapeHtml(t)}</span>`).join('');
  }

  function cardHtml(image) {
    const f = escapeHtml(image.filename);
    return `
      <div class="col" data-filename="${f}">
        <div class="card pic-card h-100 shadow-sm">
          <button type="button" class="pic-thumb" data-action="details" title="Details">
            <img src="/thumbnail/${enc(image.filename)}" loading="lazy" alt="${f}">
          </button>
          <button type="button" class="fav-btn ${image.favorite ? 'on' : ''}" data-action="favorite" title="Favourite">
            <i class="bi bi-star${image.favorite ? '-fill' : ''}"></i></button>
          <div class="card-body p-2">
            <div class="small text-truncate fw-medium" title="${f}">${f}</div>
            <div class="tags mt-1">${tagsHtml(image)}</div>
          </div>
          <div class="card-footer bg-transparent border-0 p-2 pt-0 d-flex gap-1">
            <button type="button" class="btn btn-sm btn-primary flex-grow-1" data-action="send" data-busy="Sending…">
              <i class="bi bi-send"></i> Send</button>
            <button type="button" class="btn btn-sm btn-outline-secondary" data-action="crop" title="Crop"><i class="bi bi-crop"></i></button>
            <button type="button" class="btn btn-sm btn-outline-danger" data-action="delete" title="Delete"><i class="bi bi-trash"></i></button>
          </div>
        </div>
      </div>`;
  }

  function updateCard(image) {
    state.images.set(image.filename, Object.assign(state.images.get(image.filename) || {}, image));
    const col = document.querySelector(`#grid [data-filename="${CSS.escape(image.filename)}"]`);
    if (col) col.outerHTML = cardHtml(state.images.get(image.filename));
  }

  async function loadMore(reset = false) {
    if (state.loading || (!state.hasMore && !reset)) return;
    state.loading = true;
    if (reset) { state.page = 0; state.hasMore = true; state.images.clear(); $('grid').innerHTML = ''; }
    $('loadingSpinner').classList.remove('d-none');
    try {
      const params = new URLSearchParams({ page: state.page + 1, per_page: 40, q: state.query });
      if (state.favorites) params.set('favorites', '1');
      const data = await api('GET', `/api/images?${params}`);
      state.page = data.page;
      state.hasMore = data.has_more;
      data.images.forEach(img => state.images.set(img.filename, img));
      $('grid').insertAdjacentHTML('beforeend', data.images.map(cardHtml).join(''));
      state.total = data.total;
      showCount();
    } catch (err) {
      toast(err.message, 'danger');
      state.hasMore = false;
    } finally {
      state.loading = false;
      $('loadingSpinner').classList.add('d-none');
    }
    // Keep filling the screen if the sentinel is still visible.
    if (state.hasMore && isVisible($('sentinel'))) loadMore();
  }

  function showCount() {
    $('resultCount').textContent = `${state.total} image${state.total === 1 ? '' : 's'}`;
    $('emptyState').classList.toggle('d-none', state.total > 0);
    $('emptyText').textContent = state.query || state.favorites
      ? 'No images match your search.' : 'No images yet. Upload some, or drop files anywhere on this page.';
  }

  function isVisible(el) {
    const r = el.getBoundingClientRect();
    return r.top < window.innerHeight + 400;
  }

  // ---- Actions --------------------------------------------------------------

  async function toggleFavorite(filename) {
    const image = state.images.get(filename);
    try {
      const data = await api('PATCH', `/api/images/${enc(filename)}`, { favorite: !image.favorite });
      updateCard(data);
      if (state.current === filename) $('detailsFavorite').checked = data.favorite;
    } catch (err) { toast(err.message, 'danger'); }
  }

  async function send(filename, button) {
    const result = await Inky.sendToTarget(`/api/images/${enc(filename)}/send`, button);
    if (result) markSent(filename);
  }

  async function openCrop(filename) {
    try {
      const info = await api('GET', `/api/images/${enc(filename)}`);
      Inky.crop.open({
        title: `Crop ${filename}`,
        imageUrl: `/images/${enc(filename)}/preview`,
        width: info.width, height: info.height, crop: info.crop,
        saveUrl: `/api/images/${enc(filename)}/crop`,
        onSaved: () => { if (state.current === filename) openDetails(filename, false); },
      });
    } catch (err) { toast(err.message, 'danger'); }
  }

  async function remove(filename) {
    const yes = await confirm(`Delete "${filename}"? Scheduled sends of this image are removed too.`,
      { title: 'Delete image', ok: 'Delete', danger: true });
    if (!yes) return;
    try {
      await api('DELETE', `/api/images/${enc(filename)}`);
      document.querySelector(`#grid [data-filename="${CSS.escape(filename)}"]`)?.remove();
      state.images.delete(filename);
      state.total = Math.max(0, state.total - 1);
      showCount();
      if (state.current === filename) bootstrap.Modal.getInstance($('detailsModal'))?.hide();
      toast('Image deleted');
    } catch (err) { toast(err.message, 'danger'); }
  }

  // ---- Details modal ----------------------------------------------------------

  let editTags = [];

  function renderTags() {
    $('tagEditor').innerHTML = editTags.length
      ? editTags.map((t, i) => `<span class="tag tag-lg">${escapeHtml(t)}<button type="button" data-remove="${i}" aria-label="Remove ${escapeHtml(t)}">&times;</button></span>`).join('')
      : '<span class="text-muted small">No tags yet</span>';
  }

  async function saveTags() {
    try {
      const data = await api('PATCH', `/api/images/${enc(state.current)}`, { tags: editTags });
      updateCard(data);
      $('tagStatus').textContent = 'Saved';
    } catch (err) { toast(err.message, 'danger'); }
  }

  function addTagFromInput() {
    const value = $('tagInput').value.trim().toLowerCase();
    if (!value) return;
    value.split(',').map(v => v.trim()).filter(Boolean).forEach(v => { if (!editTags.includes(v)) editTags.push(v); });
    $('tagInput').value = '';
    renderTags();
    saveTags();
  }

  async function openDetails(filename, show = true) {
    state.current = filename;
    $('detailsTitle').textContent = filename;
    if (show) {
      $('detailsImage').src = `/images/${enc(filename)}/preview`;
      bootstrap.Modal.getOrCreateInstance($('detailsModal')).show();
    }
    try {
      const info = await api('GET', `/api/images/${enc(filename)}`);
      $('detailsSize').textContent = `${info.width} × ${info.height}`;
      $('detailsFilesize').textContent = Inky.formatBytes(info.filesize);
      $('detailsCrop').textContent = info.crop ? 'Custom' : 'Automatic (centre)';
      $('detailsFavorite').checked = info.favorite;
      editTags = info.tags.slice();
      $('tagStatus').textContent = info.pending ? 'Automatic tagging is running…' : '';
      renderTags();
      updateCard(info);
    } catch (err) { toast(err.message, 'danger'); }
  }

  async function retag() {
    const filename = state.current;
    const result = await busy($('detailsRetag'), () => api('POST', `/api/images/${enc(filename)}/tag`));
    if (!result) return;
    updateCard(result);
    $('tagStatus').textContent = 'Automatic tagging is running…';
    pollTagging();
  }

  // ---- Upload -----------------------------------------------------------------

  async function upload(files) {
    files = Array.from(files).filter(f => f.size > 0);
    if (!files.length) return;
    const bar = $('uploadProgress');
    const fill = bar.querySelector('.progress-bar');
    bar.classList.remove('d-none');
    let done = 0;
    const failed = [];
    for (const file of files) {
      fill.style.width = `${(done / files.length) * 100}%`;
      fill.textContent = `Uploading ${done + 1} of ${files.length}`;
      const form = new FormData();
      form.append('file', file);
      try {
        const result = await api('POST', '/api/images', form);
        failed.push(...result.errors);
      } catch (err) {
        failed.push(err.message);
      }
      done += 1;
    }
    fill.style.width = '100%';
    setTimeout(() => bar.classList.add('d-none'), 600);
    const ok = files.length - failed.length;
    if (ok) toast(`Uploaded ${ok} image${ok === 1 ? '' : 's'}`);
    if (failed.length) toast(failed.join('\n'), 'danger');
    loadMore(true);
    pollTagging();
  }

  // ---- Tagging progress -------------------------------------------------------

  let pollTimer = null;
  async function pollTagging() {
    clearTimeout(pollTimer);
    try {
      const status = await api('GET', '/api/tagging/status');
      const badge = $('taggingBadge');
      const busyNow = status.pending > 0;
      badge.classList.toggle('d-none', !busyNow);
      badge.querySelector('span:last-child').textContent = `Tagging ${status.pending} image${status.pending === 1 ? '' : 's'}…`;
      // Refresh cards that were waiting for tags.
      const waiting = [...state.images.values()].filter(i => i.pending).map(i => i.filename);
      for (const filename of waiting.slice(0, 20)) {
        const info = await api('GET', `/api/images/${enc(filename)}`);
        if (!info.pending) {
          updateCard(info);
          if (state.current === filename) { editTags = info.tags.slice(); renderTags(); $('tagStatus').textContent = ''; }
        }
      }
      if (busyNow || waiting.length) pollTimer = setTimeout(pollTagging, 4000);
    } catch (err) { /* try again later */ pollTimer = setTimeout(pollTagging, 15000); }
  }

  // ---- Wiring -----------------------------------------------------------------

  function init() {
    renderNowShowing();
    Inky.onDeviceChange(renderNowShowing);
    $('nowShowing')?.addEventListener('click', e => {
      const card = e.target.closest('[data-device]');
      if (card) Inky.setTargetDevice(parseInt(card.dataset.device, 10));
    });

    $('grid').addEventListener('click', e => {
      const button = e.target.closest('[data-action]');
      if (!button) return;
      const filename = button.closest('[data-filename]').dataset.filename;
      const action = button.dataset.action;
      if (action === 'details') openDetails(filename);
      else if (action === 'favorite') toggleFavorite(filename);
      else if (action === 'send') send(filename, button);
      else if (action === 'crop') openCrop(filename);
      else if (action === 'delete') remove(filename);
    });

    $('search').addEventListener('input', Inky.debounce(() => { state.query = $('search').value.trim(); loadMore(true); }, 300));
    $('favoritesOnly').addEventListener('change', () => { state.favorites = $('favoritesOnly').checked; loadMore(true); });

    $('uploadBtn').addEventListener('click', () => $('fileInput').click());
    $('fileInput').addEventListener('change', () => { upload($('fileInput').files); $('fileInput').value = ''; });

    // Drag & drop anywhere on the page.
    let dragDepth = 0;
    const hasFiles = e => Array.from(e.dataTransfer?.types || []).includes('Files');
    window.addEventListener('dragenter', e => { if (hasFiles(e)) { dragDepth++; $('dropOverlay').classList.remove('d-none'); } });
    window.addEventListener('dragleave', e => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; $('dropOverlay').classList.add('d-none'); } });
    window.addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
    window.addEventListener('drop', e => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth = 0;
      $('dropOverlay').classList.add('d-none');
      upload(e.dataTransfer.files);
    });

    // Details modal
    $('detailsFavorite').addEventListener('change', () => toggleFavorite(state.current));
    $('tagEditor').addEventListener('click', e => {
      const i = e.target.dataset.remove;
      if (i === undefined) return;
      editTags.splice(parseInt(i, 10), 1);
      renderTags();
      saveTags();
    });
    $('tagAdd').addEventListener('click', addTagFromInput);
    $('tagInput').addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); addTagFromInput(); } });
    $('detailsSend').addEventListener('click', () => send(state.current, $('detailsSend')));
    $('detailsCropBtn').addEventListener('click', () => openCrop(state.current));
    $('detailsRetag').addEventListener('click', retag);
    $('detailsDelete').addEventListener('click', () => remove(state.current));
    $('detailsModal').addEventListener('hidden.bs.modal', () => { state.current = null; $('detailsImage').removeAttribute('src'); });

    new IntersectionObserver(entries => { if (entries[0].isIntersecting) loadMore(); }, { rootMargin: '400px' })
      .observe($('sentinel'));
    loadMore(true);
    pollTagging();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
