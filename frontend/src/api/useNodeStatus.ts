import { useQuery } from '@tanstack/react-query'
import { api, type Device } from './client'

export function useNodeStatus(device: Device) {
  return useQuery({
    // Probing a standalone display updates last_seen_at. Keep this query
    // independent of managed device events to avoid triggering another probe.
    queryKey: [device.managed ? 'node-status' : 'standalone-status', device.id],
    queryFn: () => api.getNodeStatus(device.id),
    refetchInterval: device.managed ? false : 10_000,
  })
}
