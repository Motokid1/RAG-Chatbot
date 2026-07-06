/**
 * api/client.js
 * Thin wrapper around fetch for all backend calls.
 */

const BASE = '/api'

// ── Sessions ──────────────────────────────────────────────────────────────────

export async function fetchSessions() {
  const res = await fetch(`${BASE}/sessions`)
  if (!res.ok) throw new Error('Failed to fetch sessions')
  return res.json()
}

export async function createSession(name = 'New chat') {
  const res = await fetch(`${BASE}/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  })
  if (!res.ok) throw new Error('Failed to create session')
  return res.json()
}

export async function renameSession(sessionId, name) {
  const res = await fetch(`${BASE}/sessions/${sessionId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  })
  if (!res.ok) throw new Error('Failed to rename session')
  return res.json()
}

export async function deleteSession(sessionId) {
  const res = await fetch(`${BASE}/sessions/${sessionId}`, { method: 'DELETE' })
  if (!res.ok) throw new Error('Failed to delete session')
  return res.json()
}

export async function fetchMessages(sessionId) {
  const res = await fetch(`${BASE}/sessions/${sessionId}/messages`)
  if (!res.ok) throw new Error('Failed to fetch messages')
  return res.json()
}

// ── Chat (SSE streaming) ──────────────────────────────────────────────────────

/**
 * Sends a chat message and streams the response via SSE.
 *
 * @param {string} sessionId
 * @param {string} query
 * @param {function} onToken   - called with each streamed token string
 * @param {function} onDone    - called with { sources, web_fallback } on completion
 * @param {function} onError   - called with error message string
 */
export async function streamChat(sessionId, query, { onToken, onDone, onError }) {
  const res = await fetch(`${BASE}/sessions/${sessionId}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query }),
  })

  if (!res.ok) {
    onError?.('Server error: ' + res.statusText)
    return
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() // keep incomplete line in buffer

    for (const line of lines) {
      if (!line.startsWith('data: ')) continue
      try {
        const event = JSON.parse(line.slice(6))
        if (event.type === 'token')  onToken?.(event.content)
        if (event.type === 'done')   onDone?.(event)
        if (event.type === 'error')  onError?.(event.message)
      } catch {
        // ignore malformed SSE lines
      }
    }
  }
}

// ── Ingest ────────────────────────────────────────────────────────────────────

export async function ingestDocument(file) {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${BASE}/ingest`, { method: 'POST', body: form })
  if (!res.ok) throw new Error('Ingest failed')
  return res.json()
}
