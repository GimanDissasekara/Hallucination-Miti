// Force-download a same-origin URL as a file with a chosen name.
// The mesh endpoints (/api/jobs/.../mesh/* and /outputs/meshes/*) are same-origin
// through the Vite proxy, so we can fetch → blob → anchor-click, which downloads
// the file instead of navigating the browser to it. Falls back to opening the
// URL directly if the fetch fails.
export async function downloadFile(url, filename) {
  if (!url) return false
  try {
    const res = await fetch(url)
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const blob = await res.blob()
    const objUrl = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = objUrl
    a.download = filename
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(objUrl)
    return true
  } catch {
    window.open(url, '_blank', 'noopener')
    return false
  }
}
