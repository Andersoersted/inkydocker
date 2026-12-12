const { chromium } = require('playwright-core')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const [, , url, mode] = process.argv

async function run(browser) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
  const errors = []
  const pages = []
  page.setDefaultTimeout(7500)
  page.on('pageerror', e => errors.push(e.message))
  page.on('response', r => {
    if (r.status() >= 400) errors.push([r.status(), r.url()])
    if (new URL(r.url()).pathname === '/api/v1/content') pages.push(r.url())
  })
  const button = name => page.getByRole('button', { name, exact: true })
  const title = name => page.getByRole('heading', { name, exact: true })
  const label = name => page.getByText(name, { exact: true })
  const dialog = page.getByRole('dialog')
  async function snapshot(name) {
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
      'Horizontal overflow on ' + name)
    if (process.env.SCREENSHOTS) {
      fs.mkdirSync(process.env.SCREENSHOTS, { recursive: true })
      await page.screenshot({ path: path.join(process.env.SCREENSHOTS, name + '.png') })
    }
  }

  await page.clock.install()
  await page.addInitScript(() => {
    // Keep a handle to simulate a proxy closing the live stream.
    const NativeEvents = window.EventSource
    window.EventSource = class extends NativeEvents {
      constructor(...args) {
        super(...args)
        window.dashboardStream = this
      }
    }
  })
  await page.goto(url)
  await title('Landscape 5000').waitFor()
  await page.waitForLoadState('load')
  await page.clock.fastForward(65_000)
  assert.equal(pages.length, 1)
  assert.equal(await page.getByRole('heading').count(), 49)
  await snapshot('library-desktop')

  // Simulate out-of-band tagging via the real post-commit event path.
  const tagged = await page.request.patch(url + '/api/v1/content/5000', { data: { tags: ['sunrise'] } })
  assert(tagged.ok())
  await label('sunrise').waitFor()
  assert.equal(pages.length, 2)
  await page.evaluate(() => {
    window.dashboardStream.close()
    window.dashboardStream.dispatchEvent(new Event('error'))
  })
  const updated = await page.request.patch(url + '/api/v1/content/5000', { data: { tags: ['sunset'] } })
  assert(updated.ok())
  await page.clock.fastForward(31_000)
  await page.waitForFunction(() => window.dashboardStream.readyState === EventSource.OPEN)
  await label('sunset').waitFor()
  assert(pages.length <= 4, 'Reconnect must not reload the entire Library')
  await button('Next page').first().click()
  await title('Landscape 4952').waitFor()
  await page.getByRole('textbox', { name: 'Search Library' }).fill('Landscape 0001')
  await title('Landscape 0001').waitFor()
  assert.equal(await title('Landscape 4952').count(), 0)
  await page.getByLabel('Filter by Immich album').selectOption('landscapes')
  await title('Landscape 0002').waitFor()
  await button('Favorites').click()
  await title('Landscape 0002').waitFor({ state: 'hidden' })
  await title('Landscape 0001').waitFor()
  await page.setViewportSize({ width: 390, height: 844 })
  await snapshot('library-mobile')

  // Measure on this host. The page clock has been advanced for idle tests.
  const sent = page.waitForResponse(r => new URL(r.url()).pathname === '/api/v1/content/1/send')
  const start = performance.now()
  await button('Send').click()
  const { history: queued } = await (await sent).json()
  assert(queued.delivery_id)
  await label('Refreshing').waitFor()
  await label('Displayed').waitFor()
  const visible = performance.now()
  const visibleUtc = Date.now()
  const { history } = await (await page.request.get(url + '/api/v1/devices/1/history')).json()
  const receipt = history.find(row => row.delivery_id === queued.delivery_id)
  assert.equal(receipt?.status, 'success')
  const utc = value => Date.parse(/[Z+]/.test(value) ? value : value + 'Z')
  const confirmed = utc(receipt.completed_at)
  console.log(JSON.stringify({ delivery: queued.delivery_id, event: 'displayed', simulated_delay_ms: 1000,
    click_to_visible_ms: Math.round(visible - start), queued_to_confirmed_ms: confirmed - utc(receipt.sent_at),
    confirmed_to_visible_ms: visibleUtc - confirmed }))
  await page.getByRole('img', { name: 'Landscape 0001' }).first().evaluate(img => img.decode())
  await snapshot('confirmed-mobile')
  await page.getByTitle('Crop & Edit').click()
  await title('Display & Crop Studio').waitFor()
  await button('Schedule').last().click()
  await dialog.getByRole('option', { name: 'Landscape 0001' }).waitFor({ state: 'attached' })
  assert.equal(await page.getByLabel('Content to display').inputValue(), '1')
  await snapshot('off-page-schedule')
  await button('Create Schedule').click()
  await dialog.waitFor({ state: 'hidden' })

  await button('Schedule').click()
  await title('Landscape 0001').waitFor()
  await button('New Schedule').click()
  await button('Photo Rotation').click()
  await button('Pick photos').click()
  await button('Landscape 5000').click()
  await button('Next page').click()
  await button('Landscape 4976').click()
  await page.getByLabel('Find photos').fill('Landscape 0001')
  await button('Landscape 0001').click()
  await button('Standalone').click()
  await snapshot('rotation-mobile')
  await button('Create Schedule').click()
  await dialog.waitFor({ state: 'hidden' })
  const { schedules } = await (await page.request.get(url + '/api/v1/schedules')).json()
  assert(schedules.some(r => r.content_id === 1))
  assert.deepEqual(schedules.find(r => r.rule_type === 'playlist').playlist_content_ids, [5000, 4976, 1])

  await page.setViewportSize({ width: 1280, height: 900 })
  await button('Displays').click()
  await button('Manage').click()
  await label('Updates and reboots require an HTTPS hub connection.').waitFor()
  assert(await button('Update now').isDisabled())
  assert(await button('Reboot Node').isDisabled())
  await button('Send History').click()
  await title('Recent Sends').waitFor()
  const preview = page.getByAltText('Current e-ink screen')
  await preview.evaluate(img => img.decode())
  const before = await preview.getAttribute('src')
  const original = schedules.find(r => r.content_id === 1)
  assert((await page.request.post(url + '/api/v1/schedules/' + original.id + '/run')).ok())
  await label('Unchanged').last().waitFor()
  assert.equal(await preview.getAttribute('src'), before)
  fs.writeFileSync(mode, 'fail')
  const delivery = await page.request.post(url + '/api/v1/content/2/send', { data: { device_id: 1 } })
  assert(delivery.ok())
  await label('Failed').last().waitFor()
  assert.equal(await preview.getAttribute('src'), before)
  await snapshot('failed-history')

  // The fake panel and source image are both 800 × 480. Zooming to 2× and
  // dragging right should move the saved 400 × 240 source window left.
  await button('Library').click()
  await page.getByLabel('Search Library').fill('Landscape 0001')
  await title('Landscape 0001').waitFor()
  await page.getByTitle('Crop & Edit').click()
  const zoom = page.getByLabel('Crop zoom')
  await page.locator('.reactEasyCrop_Image').evaluate(img => img.decode())
  await zoom.fill('2')
  await label('200%').waitFor()
  const area = await page.locator('.reactEasyCrop_CropArea').boundingBox()
  const x = area.x + area.width / 2
  const y = area.y + area.height / 2
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + 60, y, { steps: 8 })
  await page.mouse.up()
  await snapshot('zoomed-crop')
  async function saveCrop() {
    await button('Save Only').click()
    await label('Saved crop & metadata').waitFor()
    const saved = await page.request.get(url + '/api/v1/content/1/crop?device_id=1')
    return (await saved.json()).crop
  }
  const crop = await saveCrop()
  assert.deepEqual([crop.width, crop.height, crop.y], [400, 240, 120])
  assert(crop.x > 0 && crop.x < 200)
  await button('Close crop studio').click()
  await page.getByTitle('Crop & Edit').click()
  await label('200%').waitFor()
  const reopened = await saveCrop()
  assert.deepEqual([reopened.x, reopened.y, reopened.width, reopened.height], [crop.x, 120, 400, 240])
  assert.deepEqual(errors, [])
  console.log('PASS 5,000 photos, idle, paging, SSE reconnect, album, favorites, crop zoom/drag/restore, ordered rotation, live delivery, unchanged and failed refresh')
}

;(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM })
  try { await run(browser) } finally { await browser.close() }
})().catch(err => { console.error(err); process.exitCode = 1 })
