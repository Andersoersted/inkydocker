/* Schedule page: FullCalendar view plus a create/edit dialog. */
(function () {
  'use strict';
  const { api, toast, busy, escapeHtml, confirm } = window.Inky;
  const $ = id => document.getElementById(id);
  const enc = encodeURIComponent;

  let calendar;
  let modal;
  let selected = null;          // { filename, kind, name, thumb }
  let shots = [];
  const picker = { page: 0, hasMore: false, query: '' };

  // ---- Date helpers (datetime-local <-> Date, in the browser's time zone) -----

  const pad = n => String(n).padStart(2, '0');
  function toLocalInput(date) {
    return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
  }
  function fromLocalInput(value) {
    const date = new Date(value);  // parsed as local time
    return isNaN(date) ? null : date.toISOString();
  }

  // ---- Picture picker -------------------------------------------------------

  function renderSelected() {
    const box = $('selectedPicture');
    if (!selected) {
      box.innerHTML = '<span class="text-muted">Nothing selected – choose an image or screenshot below</span>';
    } else {
      box.innerHTML = `<img src="${selected.thumb}" alt=""><div class="small"><div class="fw-semibold">${escapeHtml(selected.name)}</div>
        <div class="text-muted">${selected.kind === 'screenshot' ? 'Screenshot' : 'Image'}</div></div>`;
    }
    $('refreshRow').classList.toggle('d-none', !selected || selected.kind !== 'screenshot');
    document.querySelectorAll('.picker-item').forEach(el =>
      el.classList.toggle('active', !!selected && el.dataset.filename === selected.filename));
  }

  function pickerItem(p) {
    return `<button type="button" class="picker-item ${selected && selected.filename === p.filename ? 'active' : ''}"
      data-filename="${escapeHtml(p.filename)}" data-kind="${p.kind}" data-name="${escapeHtml(p.name)}" data-thumb="${p.thumb}"
      title="${escapeHtml(p.name)}"><img src="${p.thumb}" loading="lazy" alt=""><span>${escapeHtml(p.name)}</span></button>`;
  }

  async function loadImages(reset) {
    if (reset) { picker.page = 0; $('pickImageGrid').innerHTML = ''; }
    try {
      const params = new URLSearchParams({ page: picker.page + 1, per_page: 30, q: picker.query });
      const data = await api('GET', `/api/images?${params}`);
      picker.page = data.page;
      picker.hasMore = data.has_more;
      const items = data.images.map(i => ({ filename: i.filename, kind: 'image', name: i.filename, thumb: `/thumbnail/${enc(i.filename)}` }));
      $('pickImageGrid').insertAdjacentHTML('beforeend', items.map(pickerItem).join(''));
      if (!data.total) $('pickImageGrid').innerHTML = '<p class="text-muted small m-2">No images found.</p>';
      $('pickMore').classList.toggle('d-none', !picker.hasMore);
    } catch (err) { toast(err.message, 'danger'); }
  }

  async function loadShots() {
    try {
      shots = (await api('GET', '/api/screenshots')).screenshots;
      $('pickShotGrid').innerHTML = shots.length
        ? shots.map(s => pickerItem({ filename: s.filename, kind: 'screenshot', name: s.name, thumb: s.thumb })).join('')
        : '<p class="text-muted small m-2">No screenshots yet. Add them on the Screenshots page.</p>';
    } catch (err) { toast(err.message, 'danger'); }
  }

  // ---- Dialog -----------------------------------------------------------------

  function openDialog({ event = null, start = null } = {}) {
    $('eventError').classList.add('d-none');
    Inky.fillDeviceSelect($('eventDevice'), (Inky.targetDevice() || {}).id);
    if (event) {
      const p = event.extendedProps;
      $('eventTitle').textContent = 'Edit schedule';
      $('eventId').value = p.eventId;
      // Editing a series edits its next run; earlier/later occurrences are derived from it.
      const next = calendar.getEvents().find(e => e.extendedProps.eventId === p.eventId && e.extendedProps.isNext);
      $('eventWhen').value = toLocalInput((next || event).start);
      if (p.deviceId) $('eventDevice').value = String(p.deviceId);
      $('eventRepeat').value = p.recurrence;
      $('eventRefresh').checked = p.refreshScreenshot;
      selected = { filename: p.filename, kind: p.kind, name: event.title, thumb: p.thumb };
      if (p.lastError) {
        $('eventError').textContent = `Last attempt failed: ${p.lastError}`;
        $('eventError').classList.remove('d-none');
      }
      $('eventExtraActions').classList.remove('invisible');
      $('eventSkip').classList.toggle('d-none', p.recurrence === 'none');
    } else {
      $('eventTitle').textContent = 'New schedule';
      $('eventId').value = '';
      const when = start || new Date(Date.now() + 60 * 60 * 1000);
      if (!start) when.setMinutes(0, 0, 0);
      $('eventWhen').value = toLocalInput(when);
      $('eventRepeat').value = 'none';
      $('eventRefresh').checked = true;
      selected = null;
      $('eventExtraActions').classList.add('invisible');
    }
    renderSelected();
    modal.show();
  }

  async function save(e) {
    e.preventDefault();
    if (!selected) { toast('Choose an image or screenshot', 'warning'); return; }
    const datetime = fromLocalInput($('eventWhen').value);
    if (!datetime) { toast('Choose a valid date and time', 'warning'); return; }
    const payload = {
      datetime,
      device_id: parseInt($('eventDevice').value, 10),
      recurrence: $('eventRepeat').value,
      filename: selected.filename,
      refresh_screenshot: selected.kind === 'screenshot' && $('eventRefresh').checked,
    };
    const id = $('eventId').value;
    const result = await busy($('eventSave'), () =>
      id ? api('PUT', `/api/schedule/events/${id}`, payload) : api('POST', '/api/schedule/events', payload));
    if (result) {
      modal.hide();
      calendar.refetchEvents();
      toast(id ? 'Schedule updated' : 'Schedule created');
    }
  }

  async function remove() {
    const id = $('eventId').value;
    const repeating = $('eventRepeat').value !== 'none';
    const yes = await confirm(repeating ? 'Delete this repeating schedule and all its future runs?' : 'Delete this scheduled send?',
      { title: 'Delete schedule', ok: 'Delete', danger: true });
    if (!yes) return;
    try {
      await api('DELETE', `/api/schedule/events/${id}`);
      modal.hide();
      calendar.refetchEvents();
      toast('Schedule deleted');
    } catch (err) { toast(err.message, 'danger'); }
  }

  async function skip() {
    const result = await busy($('eventSkip'), () => api('POST', `/api/schedule/events/${$('eventId').value}/skip`));
    if (result) { modal.hide(); calendar.refetchEvents(); toast('Next run skipped'); }
  }

  async function runNow() {
    const result = await busy($('eventRunNow'), () => api('POST', `/api/schedule/events/${$('eventId').value}/run`));
    if (result) toast('Sent to the display');
  }

  // ---- Calendar ---------------------------------------------------------------

  function initCalendar() {
    const narrow = window.innerWidth < 768;
    calendar = new FullCalendar.Calendar($('calendar'), {
      initialView: narrow ? 'listWeek' : 'timeGridWeek',
      headerToolbar: { left: 'prev,next today', center: 'title', right: narrow ? 'listWeek,dayGridMonth' : 'timeGridDay,timeGridWeek,dayGridMonth,listWeek' },
      buttonText: { today: 'Today', day: 'Day', week: 'Week', month: 'Month', list: 'List' },
      firstDay: 1,
      nowIndicator: true,
      height: narrow ? 'auto' : Math.max(520, window.innerHeight - 260),
      slotDuration: '00:30:00',
      scrollTime: '07:00:00',
      eventTimeFormat: { hour: '2-digit', minute: '2-digit', hour12: false },
      slotLabelFormat: { hour: '2-digit', minute: '2-digit', hour12: false },
      selectable: Inky.devices().length > 0,
      selectMirror: true,
      editable: true,
      eventDurationEditable: false,
      defaultTimedEventDuration: '00:30',
      events: (info, success, failure) => {
        api('GET', `/api/schedule/events?start=${enc(info.startStr)}&end=${enc(info.endStr)}`)
          .then(data => success(data.events))
          .catch(err => { toast(err.message, 'danger'); failure(err); });
      },
      select: info => { calendar.unselect(); openDialog({ start: info.start }); },
      eventClick: info => { info.jsEvent.preventDefault(); openDialog({ event: info.event }); },
      eventDrop: async info => {
        try {
          await api('PUT', `/api/schedule/events/${info.event.extendedProps.eventId}`, { datetime: info.event.start.toISOString() });
          calendar.refetchEvents();
          toast('Schedule moved');
        } catch (err) { info.revert(); toast(err.message, 'danger'); }
      },
      eventContent: arg => {
        const p = arg.event.extendedProps;
        const icon = p.lastError ? '<i class="bi bi-exclamation-triangle-fill"></i> ' : (p.recurrence !== 'none' ? '<i class="bi bi-arrow-repeat"></i> ' : '');
        const thumb = p.thumb && arg.view.type !== 'dayGridMonth' ? `<img src="${p.thumb}" alt="">` : '';
        return { html: `<div class="fc-inky">${thumb}<div class="fc-inky-text"><b>${arg.timeText}</b> ${icon}${escapeHtml(arg.event.title)}
          <div class="fc-inky-device">${escapeHtml(p.deviceName)}</div></div></div>` };
      },
    });
    calendar.render();
  }

  document.addEventListener('DOMContentLoaded', () => {
    modal = new bootstrap.Modal($('eventModal'));
    initCalendar();
    $('newEventBtn').addEventListener('click', () => openDialog());
    $('eventForm').addEventListener('submit', save);
    $('eventDelete').addEventListener('click', remove);
    $('eventSkip').addEventListener('click', skip);
    $('eventRunNow').addEventListener('click', runNow);
    $('pickMore').addEventListener('click', () => loadImages(false));
    $('pickSearch').addEventListener('input', Inky.debounce(() => { picker.query = $('pickSearch').value.trim(); loadImages(true); }, 300));
    $('eventModal').addEventListener('click', e => {
      const item = e.target.closest('.picker-item');
      if (!item) return;
      selected = { filename: item.dataset.filename, kind: item.dataset.kind, name: item.dataset.name, thumb: item.dataset.thumb };
      renderSelected();
    });
    $('eventModal').addEventListener('show.bs.modal', () => {
      if (!$('pickImageGrid').children.length) loadImages(true);
      loadShots();
    });
    // Keep the calendar fresh (sent events, new errors) while the page is open.
    setInterval(() => { if (!document.hidden && !$('eventModal').classList.contains('show')) calendar.refetchEvents(); }, 60000);
  });
})();
