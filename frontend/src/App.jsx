/**
 * App.jsx
 * Root component. Manages session list state and active session selection.
 */

import { useState, useEffect, useCallback } from 'react'
import SessionSidebar from './components/SessionSidebar'
import ChatWindow from './components/ChatWindow'
import { fetchSessions } from './api/client'

export default function App() {
  const [sessions, setSessions] = useState([])
  const [activeSessionId, setActiveSessionId] = useState(null)

  const loadSessions = useCallback(async () => {
    const data = await fetchSessions()
    setSessions(data)
    // Auto-select most recent if nothing selected
    if (!activeSessionId && data.length > 0) {
      setActiveSessionId(data[0]._id)
    }
  }, [activeSessionId])

  useEffect(() => {
    loadSessions()
  }, [])

  return (
    <div className="flex h-screen overflow-hidden bg-gray-950">
      <SessionSidebar
        sessions={sessions}
        activeId={activeSessionId}
        onSelect={setActiveSessionId}
        onSessionsChange={loadSessions}
      />

      <main className="flex flex-col flex-1 min-w-0">
        {/* Top bar */}
        <header className="flex items-center px-6 py-3.5 border-b border-gray-800 bg-gray-900/50">
          <h1 className="text-sm font-semibold text-gray-200">
            {sessions.find((s) => s._id === activeSessionId)?.name ?? 'LangGraph RAG Chatbot'}
          </h1>
          <div className="ml-auto flex gap-2">
            <Badge label="RRF" color="indigo" />
            <Badge label="Reranker" color="purple" />
            <Badge label="CRAG" color="teal" />
            <Badge label="MongoDB" color="green" />
          </div>
        </header>

        <ChatWindow sessionId={activeSessionId} />
      </main>
    </div>
  )
}

function Badge({ label, color }) {
  const colors = {
    indigo: 'bg-indigo-950 text-indigo-400 border-indigo-800',
    purple: 'bg-purple-950 text-purple-400 border-purple-800',
    teal:   'bg-teal-950  text-teal-400  border-teal-800',
    green:  'bg-green-950 text-green-400 border-green-800',
  }
  return (
    <span className={`text-xs px-2 py-0.5 rounded-full border ${colors[color]}`}>
      {label}
    </span>
  )
}
