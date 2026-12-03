"""
Website screenshots through a Browserless (headless Chrome) server.
"""
import asyncio
import os
import uuid
from urllib.parse import quote, urlparse

VIEWPORT = {"width": 1280, "height": 900}
PAGE_TIMEOUT_MS = 45000

# Buttons of the common consent managers (OneTrust, Cookiebot, Didomi, Usercentrics...).
CONSENT_SELECTORS = [
    "#onetrust-accept-btn-handler", "#accept-recommended-btn-handler",
    "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll", "#CybotCookiebotDialogBodyButtonAccept",
    "#didomi-notice-agree-button", "[data-testid='uc-accept-all-button']",
    ".fc-cta-consent", ".cc-allow", ".cc-accept", ".cc-dismiss", "#cookie_action_close_header",
    ".cmplz-accept", "#truste-consent-button", ".qc-cmp2-summary-buttons button[mode='primary']",
    "#accept-cookies", "#acceptAllCookies", "#cookie-accept", "#cookies-accept-all",
    "button[data-cookiebanner='accept_button']", "[aria-label='Accept all']", "[aria-label='Accept cookies']",
]
# Exact button texts (lower case) that accept cookies, in a few languages.
CONSENT_TEXTS = [
    "accept all", "accept all cookies", "accept cookies", "allow all", "allow all cookies",
    "allow cookies", "i agree", "agree", "agree and close", "accept", "accept & close", "got it",
    "accepter alle", "accepter alle cookies", "tillad alle", "tillad alle cookies", "accepter", "godkend",
    "alle akzeptieren", "alle cookies akzeptieren", "akzeptieren", "zustimmen",
    "tout accepter", "accepter tout", "j'accepte", "aceptar todo", "aceptar todas", "aceptar",
    "alles accepteren", "accepteren", "acceptera alla", "godta alle", "hyväksy kaikki",
]
CONSENT_SCRIPT = """
(selectors, texts) => {
  const visible = el => el && el.offsetParent !== null;
  let clicked = 0;
  for (const s of selectors) {
    try { document.querySelectorAll(s).forEach(el => { if (visible(el)) { el.click(); clicked++; } }); } catch (e) {}
  }
  if (clicked) return clicked;
  const candidates = document.querySelectorAll('button, [role="button"], input[type="button"], input[type="submit"], a');
  for (const el of candidates) {
    if (!visible(el)) continue;
    if (el.tagName === 'A') {
      const href = el.getAttribute('href') || '';
      if (href && !href.startsWith('#') && !href.startsWith('javascript')) continue;  // never navigate away
    }
    const text = (el.innerText || el.value || '').trim().toLowerCase();
    if (text && text.length <= 40 && texts.includes(text)) { el.click(); return 1; }
  }
  return 0;
}
"""
# Hide consent overlays that could not be dismissed by clicking.
HIDE_BANNERS_CSS = """
#onetrust-consent-sdk, #onetrust-banner-sdk, #CybotCookiebotDialog, #didomi-host, #usercentrics-root,
.fc-consent-root, .cc-window, .cc-banner, #cookie-law-info-bar, .cmplz-cookiebanner, #truste-consent-track,
.qc-cmp2-container, [id^='sp_message_container'], #cookiebanner, #cookie-banner, .cookie-banner,
#cookie-consent, .cookie-consent { display: none !important; }
html, body { overflow: auto !important; }
"""


class ScreenshotError(Exception):
    """A user-facing screenshot problem."""


def ws_endpoint(config):
    address = (config.address or "").strip().rstrip("/")
    if not address:
        raise ScreenshotError("Browserless is not configured yet. Add its address on the Screenshots page.")
    parsed = urlparse(address if "://" in address else f"ws://{address}")
    scheme = {"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme or "ws")
    host = parsed.hostname or address
    port = parsed.port or config.port
    url = f"{scheme}://{host}:{port}" if port else f"{scheme}://{host}"
    if config.token:
        url += f"?token={quote(config.token)}"
    return url


def new_filename(name):
    slug = "".join(c if c.isalnum() else "_" for c in (name or "page").lower()).strip("_")[:40] or "page"
    return f"screenshot_{slug}_{uuid.uuid4().hex[:8]}.jpg"


def friendly_error(exc):
    message = str(exc)
    if "ERR_NAME_NOT_RESOLVED" in message:
        return "Could not find that website. Check the URL."
    if "ERR_CONNECTION_REFUSED" in message:
        return "The website refused the connection. It may be down or blocking automated browsers."
    if "Connect call failed" in message or "ConnectionRefused" in message or "Errno 111" in message \
            or "WebSocket" in message or "InvalidURI" in message or "InvalidHandshake" in message:
        return "Could not connect to Browserless. Check the address, port and token."
    if isinstance(exc, ScreenshotError):
        return message
    return f"Screenshot failed: {message}"


async def _dismiss_consent(page):
    """Click "accept" on cookie banners and hide leftovers. Returns number of clicks."""
    clicked = 0
    for frame in page.frames:
        try:
            clicked += int(await frame.evaluate(CONSENT_SCRIPT, CONSENT_SELECTORS, CONSENT_TEXTS) or 0)
        except Exception:
            pass  # cross-origin or detached frames
    try:
        await page.addStyleTag({"content": HIDE_BANNERS_CSS})
    except Exception:
        pass
    return clicked


async def _capture(url, config, path):
    import pyppeteer
    from pyppeteer.errors import TimeoutError as PageTimeout

    browser = await pyppeteer.connect(browserWSEndpoint=ws_endpoint(config))
    try:
        page = await browser.newPage()
        await page.setViewport(VIEWPORT)
        try:
            # networkidle2 lets dashboards finish loading; give up waiting after 45 s.
            await page.goto(url, {"waitUntil": "networkidle2", "timeout": PAGE_TIMEOUT_MS})
        except PageTimeout:
            pass
        if await _dismiss_consent(page):
            # Some consent managers reload the page after accepting.
            try:
                await page.waitForNavigation({"waitUntil": "networkidle2", "timeout": 5000})
            except PageTimeout:
                pass
            await _dismiss_consent(page)  # re-apply the CSS if the page reloaded
        await asyncio.sleep(2)
        await page.screenshot({"path": path, "type": "jpeg", "quality": 90, "fullPage": True})
    finally:
        try:
            await browser.close()
        except Exception:
            pass


def capture(url, config, path):
    """Capture `url` into `path` (written atomically). Raises ScreenshotError."""
    if not url.startswith(("http://", "https://")):
        raise ScreenshotError("The URL must start with http:// or https://")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{uuid.uuid4().hex}.tmp.jpg"
    try:
        asyncio.run(_capture(url, config, tmp))
        os.replace(tmp, path)
    except Exception as exc:
        raise ScreenshotError(friendly_error(exc)) from exc
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
