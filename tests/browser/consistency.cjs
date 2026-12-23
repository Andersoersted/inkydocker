// Run with the same Playwright and FRONTEND_DIST_DIR as library.py. No server or hardware needed.
const { chromium } = require('playwright-core')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const dist = process.env.FRONTEND_DIST_DIR || path.resolve(__dirname, '../../frontend/dist')
const origin = 'http://hub.invalid'
const picture = '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="480"><rect width="800" height="480" fill="#aed4e2"/><circle cx="550" cy="118" r="63" fill="#fff1cd"/><path fill="#477986" d="M0 370L270 120 600 400 800 200V480H0Z"/><path fill="#25484c" d="M0 320L385 425 640 280 800 330V480H0Z"/></svg>'
// The hardware frame for a portrait display arrives rotated clockwise.
const portrait = '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="480"><g transform="translate(800 0) rotate(90)"><rect width="480" height="800" fill="#aed4e2"/><circle cx="330" cy="210" r="63" fill="#fff1cd"/><path fill="#477986" d="M0 460L190 296 400 525 480 380V800H0Z"/><path fill="#25484c" d="M0 520L265 630 400 500 480 550V800H0Z"/></g></svg>'
const item = { id: 8, kind: 'photo', title: 'Lake', thumbnail_url: '/thumb', media_url: '/thumb',
  filename: 'lake.jpg', width: 800, height: 480, tags: [], favorite: false }
const now = '2026-12-12T10:00:00+01:00'
const days = Object.fromEntries(Array.from({ length: 42 }, (_, i) =>
  [new Date(Date.UTC(2026, 10, 30 + i)).toISOString().slice(0, 10), null]))

async function review(browser, width, colorScheme) {
  const page = await browser.newPage({ viewport: { width, height: 844 }, colorScheme,
    hasTouch: width < 600, timezoneId: 'America/New_York' })
  page.setDefaultTimeout(4500)
  const errors = [], writes = []
  page.on('pageerror', e => errors.push(e.message))
  const devices = ['Kontoret', 'Kitchen'].map((friendly_name, i) => ({
    id: i+1, friendly_name, online: true, managed: true, resolution: '800x480',
    display_name: '7-Colour 800x480 (AC073TC1A)', address: '192.0.2.'+(i+1), capabilities: [],
    color: '#235bb9', orientation: i ? 'portrait' : 'landscape', auto_update_kind: 'app',
    delivery_status: 'success', last_sent: item, last_sent_at: '2026-12-12T09:00:00',
  }))
  const albums = [1,2].map(id => ({ id, immich_album_id: 'a'+id, name: 'Trips', enabled: true, asset_count: 7 }))
  let historyError = true, settingsError = true, galleryRequests = 0, previewError = false, cropError = false
  await page.route('**/*', route => {
    const req = route.request(), url = new URL(req.url()), p = url.pathname
    const json = data => route.fulfill({ json: data })
    const fail = () => route.fulfill({ status: 503, json: { error: 'Test failure' } })
    if (url.origin !== origin) return route.abort()
    if (p === '/') return route.fulfill({ path: path.join(dist, 'index.html') })
    if (p.startsWith('/assets/') || p.startsWith('/favicon') || p === '/apple-touch-icon.png' || p === '/site.webmanifest') {
      return route.fulfill({ path: path.join(dist, p) })
    }
    if (req.method() !== 'GET') {
      writes.push({ p, body: p.endsWith('/upload') ? req.postDataBuffer()?.length : req.postDataJSON() })
      if (p.endsWith('/settings')) {
        const body = writes.at(-1).body
        if ('browserless_url' in body) return fail()
        return json({ settings: { ...body, immich_has_api_key: true }, ai_status: {} })
      }
      if (p.endsWith('/immich/test')) return json({ message: 'Connection succeeded' })
      return json({ status: 'queued', saved: true, item })
    }
    if (p.endsWith('/preview') || p === '/thumb') {
      if (previewError && p.endsWith('/preview')) return fail()
      return route.fulfill({ contentType: 'image/svg+xml', body: p.endsWith('/devices/2/preview') ? portrait : picture })
    }
    if (p.endsWith('/events')) return route.fulfill({ status: 204 })
    if (p.endsWith('/devices')) return json({ devices })
    if (p.endsWith('/discover')) return json({ nodes: [] })
    if (p.endsWith('/history')) return historyError ? fail() : json({ history: [] })
    if (p.endsWith('/settings')) return settingsError ? fail() : json({ settings: { ai_min_confidence: 0.6, ai_max_tags: 4, immich_url: '', browserless_url: '', browserless_token: '' }, ai_models: [], ai_status: {} })
    if (p.endsWith('/ai/status')) return json({ ai_status: {} })
    if (p.endsWith('/status')) return json({ device: devices[+p.split('/')[4]-1],
      info: { https: true, revision: 'abc', available_revision: 'def' },
      metrics: { supported: true, cpu_percent: 5, memory_percent: 50, disk_percent: 11,
        ...(!devices[0].managed && { uptime_seconds: 3600, temperature_c: 39 }) } })
    if (p.endsWith('/immich/albums')) return json({ albums: [] })
    if (p.endsWith('/subscriptions')) return json({ subscriptions: albums })
    if (p.endsWith('/schedules')) return json({ schedules: [], timezone: 'Europe/Copenhagen' })
    if (p.endsWith('/upcoming')) return json({ timezone: 'Europe/Copenhagen',
      runs: [{ device_id: 1, name: 'Morning', next_run_at: now }] })
    if (p.includes('/plan/')) return json({ now, days, plans: {}, timezone: 'Europe/Copenhagen' })
    if (p.endsWith('/content')) {
      galleryRequests++
      const empty = ['live','widget'].includes(url.searchParams.get('kind')) || url.searchParams.get('q') === 'missing'
      return json({ items: empty ? [] : [item], total: empty ? 0 : 1 })
    }
    if (p.endsWith('/crop')) return cropError ? fail() : json({ crop: null })
    if (p.endsWith('/content/8')) return json({ item })
    errors.push(p)
    return fail()
  })
  const button = name => page.getByRole('button', { name, exact: true })
  const nav = name => page.getByRole('navigation', { name: 'Hub' }).getByRole('button', { name }).click()
  const dialog = page.getByRole('dialog')
  const escape = () => page.keyboard.press('Escape')
  const snapshot = async name => {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      [...document.querySelectorAll('dialog[open]')].every(el => el.scrollWidth <= el.clientWidth)), name+' overflow at '+width)
    if (process.env.SCREENSHOTS) {
      fs.mkdirSync(process.env.SCREENSHOTS, { recursive: true })
      await page.screenshot({ animations: 'disabled', path: path.join(process.env.SCREENSHOTS, name+'-'+width+'-'+colorScheme+'.png') })
    }
  }
  await page.goto(origin)
  await button('Preview Lake').waitFor()
  await page.getByText(/10:00.*Europe\/Copenhagen/).waitFor()
  await nav('Schedule')
  await page.getByLabel('Target display').selectOption('2')
  await page.locator('summary').first().click()
  assert.equal(await page.getByLabel('Filter plan by display').inputValue(), '2')
  await page.getByLabel('Filter plan by display').selectOption('')
  await button('New Schedule').click()
  assert.equal(await dialog.getByLabel('Target display').inputValue(), '2')
  await dialog.getByText(/All times in Europe\/Copenhagen/).waitFor()
  await escape()
  await nav('Library')
  await button('Preview Lake').waitFor()
  assert(await page.evaluate(() => document.fonts.check('16px "Familjen Grotesk Variable"')), 'Bundled font is not loaded')
  const more = page.getByRole('button', { name: 'More actions for Lake' })
  if (await more.isVisible()) await more.click()
  else await page.getByRole('heading', { name: 'Lake' }).hover()
  await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/content/8/send')),
    page.locator('.image-actions').getByTitle('Send to Kitchen').click(),
  ])
  assert.equal(writes.at(-1)?.body.device_id, 2)
  await nav('Displays')
  await button('Manage').last().click()
  const count = galleryRequests
  const frame = page.locator('figure img')
  await frame.evaluate(img => img.decode())
  const controls = await button('More').boundingBox()
  const box = await frame.boundingBox()
  assert(controls.y + controls.height < box.y && box.y < 844)
  assert.equal(await frame.evaluate(img => getComputedStyle(img).rotate), '-90deg')
  await snapshot('manage-portrait')
  await button('Pi & updates').click()
  await page.getByText('Memory', { exact: true }).waitFor()
  assert.equal(await page.getByText(/CPU temperature|Uptime/).count(), 0)
  assert.equal(await button('Logs').count(), 0)
  await button('Update now').click()
  assert.match(await dialog.innerText(), /Kitchen/)
  assert(await button('Cancel').evaluate(b => b === document.activeElement))
  await snapshot('update-confirmation')
  await escape()
  assert(await button('Update now').evaluate(b => b === document.activeElement))
  assert.equal(writes.length, 1)
  await button('Send history').click()
  await button('Retry').waitFor()
  assert.equal(await page.getByText(/No images sent/).count(), 0)
  historyError = false
  await button('Retry').click()
  await page.getByText(/No images sent/).waitFor()
  assert.equal(galleryRequests, count)
  await button('Back to Displays').click()
  await button('Manage').first().click()
  await frame.evaluate(img => img.decode())
  await page.waitForFunction(() => document.querySelector('[aria-label="Refresh"]:enabled'))
  await snapshot('manage-landscape')
  assert.equal(await button('Refresh').count(), 1)
  assert(await button('More').evaluate(b => b.compareDocumentPosition(document.querySelector('figure img')) & Node.DOCUMENT_POSITION_FOLLOWING))
  await button('Choose content').click()
  const wall = page.getByRole('region', { name: 'Display preview' })
  await wall.getByRole('heading', { name: 'Kontoret' }).waitFor()
  await button('Preview Lake').waitFor()
  await snapshot('room')
  if (width === 390) assert((await button('Preview Lake').boundingBox()).y < 844, 'Gallery below fold')
  await button('Choose Kitchen').filter({ visible: true }).click()
  await wall.getByRole('heading', { name: 'Kitchen' }).waitFor()
  await button('Add Content').click()
  await snapshot('add')
  await escape()
  await page.getByLabel('Search Library').fill('missing')
  await button('Clear filters').click()
  await button('Preview Lake').click()
  cropError = width === 390 && colorScheme === 'dark'
  await button('Framing').click()
  if (cropError) {
    await dialog.getByText('Could not load the saved crop.').waitFor()
    assert(await button('Save Only').isDisabled())
    cropError = false
    await button('Retry').click()
  }
  await dialog.getByRole('button', { name: 'Schedule', exact: true }).click()
  await dialog.getByLabel('Start time').fill('15:00')
  await button('Add to day').click()
  await dialog.waitFor({ state: 'hidden' })
  assert.equal(writes.at(-1).p, '/api/v1/schedules/plan/2')
  assert.equal(writes.at(-1).body.slots[0].content_id, 8)
  await page.getByText('Day plan updated for Kitchen').waitFor()
  // The Library shortcut preserves the album ID even with duplicate names.
  await nav('Library')
  await button('Open Trips · #2').click()
  await page.getByRole('heading', { name: 'Trips · #2' }).waitFor()
  await snapshot('album')
  // One photo from the album goes on the day like any other photo.
  await button('Pick Lake').click()
  await page.getByText('1 photo picked').waitFor()
  await button('Schedule this').click()
  await dialog.getByRole('heading', { name: 'Lake' }).waitFor()
  await button('Add to day').click()
  await dialog.waitFor({ state: 'hidden' })
  assert.equal(writes.at(-1).body.slots[0].content_id, 8)
  assert.equal(writes.at(-1).body.slots[0].album, null)
  await button('Trips · #2').click()
  await button('Schedule Trips · #2').waitFor()
  await button('Schedule Lake').click()
  await dialog.getByRole('heading', { name: 'Lake' }).waitFor()
  await snapshot('schedule-album-photo')
  await escape()
  await nav('Library')
  await button('Rotate whole album').click()
  assert.equal(await dialog.getByLabel('Change photo every').inputValue(), '180')
  await dialog.getByLabel('Start time').fill('09:00')
  await button('Advanced schedule').click()
  assert.equal(await dialog.getByLabel('Subscribed Immich album').inputValue(), 'a2')
  assert.equal(await dialog.getByLabel('Target display').inputValue(), '2')
  assert.equal(await dialog.getByLabel('From', { exact: true }).inputValue(), '09:00')
  await escape()
  await page.locator('summary').first().click()
  await button('New Schedule').click()
  await button('Photo Rotation').click()
  await button('Immich album').click()
  await page.getByLabel('Subscribed Immich album').selectOption('a2')
  assert.equal(await page.getByLabel('Repeat every (minutes)').inputValue(), '180')
  await button('Create Schedule').click()
  await dialog.waitFor({ state: 'hidden' })
  assert.equal(writes.at(-1).body.device_id, 2)
  assert.equal(writes.at(-1).body.immich_album_id, 'a2')
  await page.getByText('Advanced schedule created').waitFor()
  await button('New Schedule').click()
  devices.pop()
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')))
  await dialog.getByText(/no longer available/i).waitFor()
  assert(await button('Create Schedule').isDisabled())
  await escape()
  await nav('Settings')
  await button('Retry').waitFor()
  settingsError = false
  await button('Retry').click()
  await page.getByRole('heading', { name: 'Settings' }).waitFor()
  if (width === 390 && colorScheme === 'dark') {
    const browserless = page.getByLabel('Browserless URL')
    await browserless.fill('https://draft.invalid')
    await page.getByLabel('Immich IP / Server URL').fill('https://photos.invalid')
    await button('Save & test Immich').click()
    await page.getByText('Connection succeeded').waitFor()
    assert(!('browserless_url' in writes.at(-2).body))
    assert.equal(await browserless.inputValue(), 'https://draft.invalid')
    await button('Save Settings').click()
    await page.getByRole('alert').filter({ hasText: 'Test failure' }).waitFor()
    assert.equal(await browserless.inputValue(), 'https://draft.invalid')

    // A disconnected first send has no confirmed frame to replace.
    const updateDevice = async changes => {
      Object.assign(devices[0], changes)
      await Promise.all([
        page.waitForResponse(r => r.url().endsWith('/devices')),
        page.evaluate(() => document.dispatchEvent(new Event('visibilitychange'))),
      ])
    }
    await updateDevice({ friendly_name: 'WestWingConferenceRoomAndEntranceHall', online: false,
      delivery_status: null, last_sent: null, last_sent_at: null })
    await nav('Displays')
    await button('Manage').click()
    await page.getByText('No image yet').waitFor()
    await page.getByText('Offline', { exact: true }).waitFor()
    const previousWrites = writes.length
    await button('More').click()
    await button('Clear screen').click()
    await dialog.getByText(/when it reconnects/).waitFor()
    await snapshot('clear-offline')
    await button('Cancel').click()
    assert.equal(writes.length, previousWrites)
    await button('More').click()
    await Promise.all([
      page.waitForResponse(r => r.url().endsWith('/devices/1/upload')),
      page.locator('input[type=file]').setInputFiles({ name: 'lake.svg', mimeType: 'image/svg+xml', buffer: Buffer.from(picture) }),
    ])
    assert.equal(writes.length, previousWrites + 1)
    assert(writes.at(-1).body > 0)
    await updateDevice({ delivery_status: 'queued', frame_pending: true })
    await page.getByText('Queued', { exact: true }).waitFor()
    assert.equal(await frame.count(), 0)
    await snapshot('first-queued')
    previewError = true
    await updateDevice({ online: true, delivery_status: 'success', frame_pending: false, last_sent_at: now })
    await page.getByText('Preview unavailable').waitFor()
    previewError = false
    await button('Refresh').click()
    await frame.evaluate(img => img.decode())
    await button('Back to Displays').click()
    await updateDevice({ managed: false, friendly_name: 'Studio', delivery_status: null })
    await button('Manage').click()
    await button('Logs').waitFor()
    await button('Pi & updates').click()
    await page.getByText('39 °C').waitFor()
    await page.getByText('1 h 0 min').waitFor()
    await snapshot('standalone')
  }
  assert.deepEqual(errors, [])
  await page.close()
  console.log('PASS', width, colorScheme)
}

;(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM })
  try {
    for (const width of [390,1280,768,320]) for (const theme of ['dark','light']) await review(browser,width,theme)
  } finally { await browser.close() }
})().catch(err => { console.error(err); process.exitCode = 1 })
