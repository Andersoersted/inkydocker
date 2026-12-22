// SQLite stores UTC instants without an offset. Schedule wall times instead belong to the hub.
export function localTimestamp(value: string) {
  const instant = new Date(/(Z|[+-]\d\d:\d\d)$/.test(value) ? value : value + 'Z')
  return instant.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export function zoneHint(zone?: string) {
  return zone && zone !== Intl.DateTimeFormat().resolvedOptions().timeZone ? zone : ''
}

export function hubDate(date: Date, zone?: string) {
  return date.toLocaleDateString('sv-SE', { timeZone: zone })
}
