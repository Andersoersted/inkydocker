import { useState } from 'react'
import { Monitor } from 'lucide-react'
import type { Device } from '../api/client'
import { confirmedPreview } from './DeliveryStatus'

export interface FramePreview {
  url: string
  title: string
  /** Straight from the panel, so a portrait display still needs turning. */
  hardware?: boolean
  /** A photo to crop into the frame, rather than a render made for this display. */
  cover?: boolean
  onError?: () => void
}

export function DisplayFrame({ device, preview }: { device: Device; preview?: FramePreview }) {
  const url = preview?.url ?? confirmedPreview(device)
  const [failed, setFailed] = useState<string>()
  const [width, height] = device.resolution.toLowerCase().split('x').map(Number)
  const ratio = width > 0 && height > 0 ? width / height : 800 / 480
  const portrait = device.orientation === 'portrait'
  const aspect = portrait ? 1 / ratio : ratio
  // Confirmed managed frames contain the hardware rotation. The content
  // preview endpoint already returns the upright, device-specific crop.
  const rotate = (preview ? preview.hardware : device.managed) && portrait

  return (
    <div className="display-wall" data-portrait={aspect < 1}>
      <div className="display-frame">
        <div className="display-mat">
          <div className="@container relative overflow-hidden" style={{ aspectRatio: aspect }}>
            {url && failed !== url ? (
              <img key={url} src={url} alt={preview?.title ?? device.last_sent?.title ?? 'Confirmed preview'}
                className={'absolute top-1/2 left-1/2 max-w-none -translate-1/2 ' + ((preview ? preview.cover : !device.managed) ? 'object-cover' : 'object-contain')}
                style={{
                  width: rotate ? (100 / aspect) + '%' : '100%',
                  height: rotate ? (100 * aspect) + '%' : '100%',
                  rotate: rotate ? '-90deg' : undefined,
                }}
                onError={() => {
                  setFailed(url)
                  preview?.onError?.()
                }} />
            ) : (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center text-sm text-[#48666e]">
                <Monitor className="size-5" />
                <span className="@max-[7rem]:sr-only">{url || device.last_sent_at ? 'Preview unavailable' : 'No image yet'}</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
