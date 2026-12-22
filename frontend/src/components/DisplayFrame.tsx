import { useState } from 'react'
import { Monitor } from 'lucide-react'
import type { Device } from '../api/client'
import { confirmedPreview } from './DeliveryStatus'

interface DisplayFrameProps {
  device: Device
  compact?: boolean
  preview?: { url: string; title: string; hardware?: boolean; onError?: () => void }
}

export function DisplayFrame({ device, compact, preview }: DisplayFrameProps) {
  const url = preview?.url ?? confirmedPreview(device)
  const [failed, setFailed] = useState<string>()
  const [width, height] = device.resolution.toLowerCase().split('x').map(Number)
  const ratio = width > 0 && height > 0 ? width / height : 800 / 480
  const portrait = device.orientation === 'portrait'
  const aspect = portrait ? 1 / ratio : ratio
  // Confirmed managed frames contain the hardware rotation. The content
  // preview endpoint already returns the upright, device-specific crop.
  const rotate = (preview ? preview.hardware : device.managed) && portrait
  const maxWidth = aspect < 1 ? (compact ? '32px' : 'min(50%, 28vh)') : undefined

  return (
    <div className={compact ? 'display-wall compact' : 'display-wall'}>
      {url && failed !== url ? (
        <div className="display-frame" style={{ maxWidth }}>
          <div className="display-mat">
            <div className="relative overflow-hidden" style={{ aspectRatio: aspect }}>
              <img key={url} src={url} alt={preview?.title ?? device.last_sent?.title ?? 'Confirmed preview'}
                className="absolute top-1/2 left-1/2 max-w-none -translate-1/2 object-contain"
                style={{
                  width: rotate ? (100 / aspect) + '%' : '100%',
                  height: rotate ? (100 * aspect) + '%' : '100%',
                  rotate: rotate ? '-90deg' : undefined,
                }}
                onError={() => {
                  setFailed(url)
                  preview?.onError?.()
                }} />
            </div>
          </div>
        </div>
      ) : (
        <div className="flex aspect-5/3 w-full flex-col items-center justify-center gap-2 text-center text-sm text-stone-600">
          <Monitor className="size-5" />
          {!compact && (url || device.last_sent_at ? 'Preview unavailable' : 'No image yet')}
        </div>
      )}
    </div>
  )
}
