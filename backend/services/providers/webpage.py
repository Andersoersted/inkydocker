"""Browserless HTTP screenshot provider for webpage snapshots.

Uses Browserless's `/function` endpoint with `?blockAds=true` and DuckDuckGo's
`@duckduckgo/autoconsent` bundle (plus a scoped multi-language fallback clicker)
to dismiss cookie/GDPR banners across main documents, open Shadow DOMs, and
cross-origin iframes before capturing the screenshot. Automatically falls back
to `/screenshot` if `/function` is disabled or unsupported.
"""

from __future__ import annotations

import base64
from functools import lru_cache
import gzip
from io import BytesIO
import os
from pathlib import Path
import tempfile

import httpx
from PIL import Image

from backend.services.url_safety import validate_external_url


class WebpageCaptureError(Exception):
    """Raised when capturing a webpage screenshot fails."""


_AUTOCONSENT_PATHS = (
    Path(__file__).resolve().parent / "assets" / "autoconsent.standalone.js",
    Path(__file__).resolve().parents[3]
    / "frontend"
    / "node_modules"
    / "@duckduckgo"
    / "autoconsent"
    / "dist"
    / "autoconsent.standalone.js",
)


@lru_cache(maxsize=1)
def _load_autoconsent_gzip_b64() -> str:
    """Load and gzip+base64-encode @duckduckgo/autoconsent's standalone bundle."""
    for candidate in _AUTOCONSENT_PATHS:
        if candidate.is_file():
            compressed = gzip.compress(candidate.read_bytes(), compresslevel=9)
            return base64.b64encode(compressed).decode("ascii")
    return ""


def has_autoconsent_bundle() -> bool:
    """Return True when the @duckduckgo/autoconsent bundle is available."""
    return bool(_load_autoconsent_gzip_b64())


# Executed inside Browserless's Puppeteer `/function` endpoint.
# Returns raw lossless PNG bytes directly (Browserless v2 auto-detects `image/png`).
_PUPPETEER_CAPTURE_FN = r"""
export default async ({ page, context }) => {
  await page.setViewport({
    width: context.width,
    height: context.height,
    deviceScaleFactor: context.deviceScaleFactor || 2,
  });

  try {
    await page.goto(context.url, {
      waitUntil: "networkidle2",
      timeout: 60000,
    });
  } catch {
    await page.goto(context.url, {
      waitUntil: "domcontentloaded",
      timeout: 30000,
    }).catch(() => {});
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  // Let late-loading CMP scripts (e.g. CookieInformation uc.js / Cookiebot) render.
  await sleep(600);

  let autoconsentSource = "";
  if (context.autoconsentGzipB64) {
    try {
      const bin = atob(context.autoconsentGzipB64);
      const raw = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) raw[i] = bin.charCodeAt(i);
      const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
      autoconsentSource = await new Response(stream).text();
    } catch {
      autoconsentSource = "";
    }
  }

  // Layer 1: Run DuckDuckGo @duckduckgo/autoconsent across the main frame and all iframes.
  // Passing the script string directly to frame.evaluate() executes via CDP Runtime.evaluate,
  // bypassing strict page Content-Security-Policy (script-src / unsafe-eval).
  let dismissed = false;
  if (autoconsentSource) {
    for (const frame of page.frames()) {
      try {
        const frameUrl = frame.url();
        if (!frameUrl || frameUrl === "about:blank") continue;
        await frame.evaluate(autoconsentSource);
      } catch {
        // Ignore detached or restricted frames.
      }
    }

    const deadline = Date.now() + 4500;
    while (Date.now() < deadline) {
      let allTerminal = true;
      for (const frame of page.frames()) {
        try {
          const state = await frame.evaluate(() => {
            const s = window.autoconsentStandalone;
            if (!s) return { terminal: true, acted: false };
            const lc = s.instance?.state?.lifecycle || "";
            const msgs = s.messages || [];
            const acted = msgs.some(
              (m) => m.type === "autoconsentDone" || (m.type === "optOutResult" && m.result)
            );
            const errored = msgs.some((m) => m.type === "autoconsentError");
            const terminal = acted || errored || lc === "done" || lc === "nothingDetected";
            return { terminal, acted };
          });
          if (state.acted) dismissed = true;
          if (!state.terminal) allTerminal = false;
        } catch {
          // Ignore detached frames.
        }
      }
      if (dismissed || allTerminal) break;
      await sleep(200);
    }
  }

  // Layer 2: Scoped CMP fallback across all frames + open Shadow DOM for banners
  // not matched by autoconsent rules (only clicks buttons inside consent dialogs).
  if (!dismissed) {
    for (const frame of page.frames()) {
      try {
        const clicked = await frame.evaluate(() => {
          try {
            if (window.CookieInformation && typeof window.CookieInformation.declineAllCategories === "function") {
              window.CookieInformation.declineAllCategories();
              return true;
            }
          } catch {}
          try {
            if (window.Cookiebot && typeof window.Cookiebot.decline === "function") {
              window.Cookiebot.decline();
              return true;
            }
          } catch {}

          const knownSelectors = [
            "#coiPage-1 button.coi-banner__decline",
            "#cookie-information-template-wrapper button[onclick*='decline']",
            "#cookie-information-template-wrapper .coi-banner__accept",
            "#CybotCookiebotDialogBodyLevelButtonLevelOptinDeclineAll",
            "#CybotCookiebotDialogBodyButtonDecline",
            "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
            "#onetrust-reject-all-handler",
            "#onetrust-accept-btn-handler",
            "#didomi-notice-disagree-button",
            "#didomi-notice-agree-button",
            "button[data-testid='uc-deny-all-button']",
            "button[data-testid='uc-accept-all-button']",
            ".qc-cmp2-summary-buttons button[mode='secondary']",
            ".qc-cmp2-summary-buttons button[mode='primary']",
            "button.sp_choice_type_13",
            "button.sp_choice_type_11",
            "button[aria-label='Reject all']",
            "button[aria-label='Accept all']",
          ];

          const collectRoots = (root, out = []) => {
            out.push(root);
            for (const el of root.querySelectorAll("*")) {
              if (el.shadowRoot) collectRoots(el.shadowRoot, out);
            }
            return out;
          };
          const isVisible = (el) => {
            if (!el) return false;
            const style = window.getComputedStyle(el);
            if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") {
              return false;
            }
            const r = el.getBoundingClientRect();
            return r.width > 4 && r.height > 4;
          };

          const roots = collectRoots(document);
          for (const sel of knownSelectors) {
            for (const root of roots) {
              const btn = root.querySelector(sel);
              if (isVisible(btn)) {
                btn.click();
                return true;
              }
            }
          }

          const containerRe = /cookie|consent|gdpr|privacy|cmp|cybot|onetrust|didomi|usercentrics|coi/i;
          const buttonRe = /^(afvis alle|kun nødvendige|tillad kun nødvendige|afvis|accepter alle|tillad alle|godkend alle|accepter|tillad|reject all|decline all|deny all|necessary only|only necessary|essential only|accept all|allow all|agree|i agree|got it|alle ablehnen|nur notwendige|alle akzeptieren|avvisa alla|endast nödvändiga|acceptera alla|avslå alle|godta alle)$/i;

          for (const root of roots) {
            const buttons = root.querySelectorAll("button, a[role='button'], input[type='button'], input[type='submit']");
            for (const btn of buttons) {
              if (!isVisible(btn)) continue;
              const label = (btn.innerText || btn.textContent || btn.getAttribute("aria-label") || btn.value || "")
                .replace(/\s+/g, " ")
                .trim();
              if (!label || label.length > 48 || !buttonRe.test(label)) continue;
              let cur = btn;
              let inConsent = false;
              for (let i = 0; i < 8 && cur; i += 1) {
                const sig = `${cur.id || ""} ${typeof cur.className === "string" ? cur.className : ""} ${cur.getAttribute?.("aria-label") || ""}`;
                if (containerRe.test(sig) || cur.getAttribute?.("role") === "dialog" || cur.getAttribute?.("aria-modal") === "true") {
                  inConsent = true;
                  break;
                }
                cur = cur.parentElement;
              }
              if (inConsent) {
                btn.click();
                return true;
              }
            }
          }
          return false;
        });
        if (clicked) {
          dismissed = true;
          break;
        }
      } catch {
        // Ignore frame errors.
      }
    }
  }

  // Layer 3: Allow dismissal fade-out animations to finish and clear leftover backdrops.
  if (dismissed) {
    await sleep(700);
  }
  try {
    await page.evaluate(() => {
      const cleanupSelectors = [
        "#cookie-information-template-wrapper",
        "#coiOverlay",
        "#ccb-coiOverlay",
        "#CybotCookiebotDialog",
        "#CybotCookiebotDialogBodyUnderlay",
        "#onetrust-consent-sdk",
        "#didomi-host",
        "#usercentrics-root",
      ];
      for (const sel of cleanupSelectors) {
        for (const el of document.querySelectorAll(sel)) {
          const style = window.getComputedStyle(el);
          if (style.display !== "none" && style.visibility !== "hidden") {
            el.style.setProperty("display", "none", "important");
          }
        }
      }
      for (const el of [document.documentElement, document.body]) {
        if (el && window.getComputedStyle(el).overflow === "hidden") {
          el.style.setProperty("overflow", "auto", "important");
        }
      }
    });
  } catch {}

  return await page.screenshot({
    type: "png",
    fullPage: Boolean(context.fullPage),
  });
};
""".strip()


# Fallback script/CSS used only if `/function` is disabled on the Browserless server.
_FALLBACK_DISMISS_SCRIPT = r"""
(() => {
  try {
    if (window.CookieInformation && typeof window.CookieInformation.declineAllCategories === "function") {
      window.CookieInformation.declineAllCategories();
      return;
    }
    if (window.Cookiebot && typeof window.Cookiebot.decline === "function") {
      window.Cookiebot.decline();
      return;
    }
    const selectors = [
      "#coiPage-1 button.coi-banner__decline",
      "#CybotCookiebotDialogBodyLevelButtonLevelOptinDeclineAll",
      "#onetrust-reject-all-handler",
      "#didomi-notice-disagree-button",
      "button[data-testid='uc-deny-all-button']",
      ".qc-cmp2-summary-buttons button[mode='secondary']",
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el) { el.click(); return; }
    }
  } catch {}
})();
""".strip()

_FALLBACK_HIDE_CSS = (
    "#cookie-information-template-wrapper, #coiOverlay, #ccb-coiOverlay, "
    "#CybotCookiebotDialog, #CybotCookiebotDialogBodyUnderlay, "
    "#onetrust-consent-sdk, #didomi-host, #usercentrics-root "
    "{ display: none !important; } "
    "html, body { overflow: auto !important; }"
)

_FALLBACK_STATUS_CODES = {400, 404, 405, 413, 500, 501}


def _request_screenshot_fallback(
    client: httpx.Client,
    base: str,
    url: str,
    params: dict[str, str],
    width: int,
    height: int,
    full_page: bool,
    device_scale_factor: int = 2,
) -> httpx.Response:
    """Fall back to Browserless's `/screenshot` endpoint if `/function` is unavailable."""
    endpoint = f"{base}/screenshot"
    payload = {
        "url": url,
        "options": {
            "type": "png",
            "fullPage": full_page,
        },
        "viewport": {
            "width": width,
            "height": height,
            "deviceScaleFactor": device_scale_factor,
        },
        "gotoOptions": {
            "waitUntil": "networkidle2",
            "timeout": 60000,
        },
        "addScriptTag": [{"content": _FALLBACK_DISMISS_SCRIPT}],
        "addStyleTag": [{"content": _FALLBACK_HIDE_CSS}],
    }
    response = client.post(endpoint, params=params, json=payload)
    if response.status_code == 400 and "blockAds" in params:
        retry_params = {k: v for k, v in params.items() if k != "blockAds"}
        response = client.post(endpoint, params=retry_params, json=payload)
    response.raise_for_status()
    return response


def capture_webpage_screenshot(
    url: str,
    browserless_url: str,
    filepath: str,
    token: str = "",
    width: int = 1280,
    height: int = 768,
    full_page: bool = False,
    device_scale_factor: int = 2,
    timeout: float = 90.0,
) -> str:
    """Capture a clean lossless webpage screenshot via Browserless with automatic cookie dismissal."""
    try:
        url = validate_external_url(url)
    except ValueError as exc:
        raise WebpageCaptureError(str(exc)) from exc
    base = (browserless_url or "").strip().rstrip("/")
    if not base:
        raise WebpageCaptureError(
            "Browserless URL is not configured. Set it in Settings first."
        )
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    try:
        base = validate_external_url(base)
    except ValueError as exc:
        raise WebpageCaptureError(f"Invalid Browserless URL: {exc}") from exc

    if base == "http://browserless:3000" and not token:
        token = os.environ.get("BROWSERLESS_TOKEN", "")
    params: dict[str, str] = {"blockAds": "true"}
    if token:
        params["token"] = token

    scale = max(1, min(3, int(device_scale_factor)))
    function_payload = {
        "code": _PUPPETEER_CAPTURE_FN,
        "context": {
            "url": url,
            "width": width,
            "height": height,
            "fullPage": full_page,
            "deviceScaleFactor": scale,
            "autoconsentGzipB64": _load_autoconsent_gzip_b64(),
        },
    }

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(f"{base}/function", params=params, json=function_payload)
            content_type = response.headers.get("content-type", "").lower()
            if response.status_code in _FALLBACK_STATUS_CODES or (
                response.status_code == 200 and "application/json" in content_type
            ):
                response = _request_screenshot_fallback(
                    client, base, url, params, width, height, full_page, scale
                )
            else:
                response.raise_for_status()

            # A failed refresh must leave the last good screenshot intact.
            with Image.open(BytesIO(response.content)) as image:
                image.load()
            target = Path(filepath)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete_on_close=False) as tmp:
                tmp.write(response.content)
                tmp.close()
                os.replace(tmp.name, target)
        return filepath
    except httpx.TimeoutException as exc:
        raise WebpageCaptureError("Timed out waiting for Browserless screenshot.") from exc
    except httpx.HTTPStatusError as exc:
        raise WebpageCaptureError(
            f"Browserless returned HTTP {exc.response.status_code}."
        ) from exc
    except Exception as exc:
        raise WebpageCaptureError("Could not load a valid screenshot from Browserless.") from exc
