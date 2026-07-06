/**
 * components/SessionSidebar.jsx
 * Left sidebar showing all chat sessions.
 * Features: create, rename (double-click), delete, switch.
 */

import { useState } from 'react'
import { Plus, Trash2, MessageSquare, Check, X, Upload } from 'lucide-react'
import { createSession, deleteSession, renameSession, ingestDocument } from '../api/client'

export default function SessionSidebar({ sessions, activeId, onSelect, onSessionsChange }) {
  const [editingId, setEditingId] = useState(null)
  const [editName, setEditName] = useState('')
  const [uploading, setUploading] = useState(false)
  const [uploadMsg, setUploadMsg] = useState('')

  // ── Create new session ────────────────────────────────────────────────────

  async function handleCreate() {
    const session = await createSession('New chat')
    onSessionsChange()
    onSelect(session._id)
  }

  // ── Rename ────────────────────────────────────────────────────────────────

  function startEdit(session) {
    setEditingId(session._id)
    setEditName(session.name)
  }

  async function confirmRename(id) {
    if (editName.trim()) await renameSession(id, editName.trim())
    setEditingId(null)
    onSessionsChange()
  }

  function cancelEdit() {
    setEditingId(null)
  }

  // ── Delete ────────────────────────────────────────────────────────────────

  async function handleDelete(e, id) {
    e.stopPropagation()
    await deleteSession(id)
    onSessionsChange()
    if (activeId === id) onSelect(null)
  }

  // ── Document upload ───────────────────────────────────────────────────────

  async function handleUpload(e) {
    const file = e.target.files?.[0]
    if (!file) return
    setUploading(true)
    setUploadMsg('')
    try {
      const result = await ingestDocument(file)
      setUploadMsg(`✓ ${result.filename}: ${result.chunks_indexed} chunks`)
    } catch {
      setUploadMsg('Upload failed.')
    } finally {
      setUploading(false)
      e.target.value = ''
    }
  }

  return (
    <aside className="flex flex-col w-64 h-full bg-gray-900 border-r border-gray-800">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-4 border-b border-gray-800">
        <span className="text-sm font-semibold text-gray-200 tracking-wide">Chats</span>
        <button
          onClick={handleCreate}
          className="p-1.5 rounded-lg text-gray-400 hover:text-white hover:bg-gray-700 transition-colors"
          title="New chat"
        >
          <Plus size={16} />
        </button>
      </div>

      {/* Session list */}
      <div className="flex-1 overflow-y-auto py-2 space-y-0.5 px-2">
        {sessions.length === 0 && (
          <p className="text-xs text-gray-500 text-center mt-8 px-4">
            No chats yet. Click + to start.
          </p>
        )}

        {sessions.map((s) => (
          <div
            key={s._id}
            onClick={() => onSelect(s._id)}
            onDoubleClick={() => startEdit(s)}
            className={`
              group flex items-center gap-2 px-3 py-2.5 rounded-lg cursor-pointer
              transition-colors select-none
              ${activeId === s._id
                ? 'bg-indigo-600/20 text-indigo-200'
                : 'text-gray-400 hover:bg-gray-800 hover:text-gray-200'
              }
            `}
          >
            <MessageSquare size={14} className="shrink-0 opacity-60" />

            {editingId === s._id ? (
              /* Inline rename input */
              <div className="flex items-center gap-1 flex-1 min-w-0" onClick={(e) => e.stopPropagation()}>
                <input
                  autoFocus
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') confirmRename(s._id)
                    if (e.key === 'Escape') cancelEdit()
                  }}
                  className="flex-1 bg-gray-700 text-white text-sm px-2 py-0.5 rounded outline-none min-w-0"
                />
                <button onClick={() => confirmRename(s._id)} className="text-green-400 hover:text-green-300">
                  <Check size={13} />
                </button>
                <button onClick={cancelEdit} className="text-gray-400 hover:text-gray-200">
                  <X size={13} />
                </button>
              </div>
            ) : (
              /* Normal display */
              <>
                <span className="flex-1 truncate text-sm">{s.name}</span>
                <button
                  onClick={(e) => handleDelete(e, s._id)}
                  className="shrink-0 opacity-0 group-hover:opacity-100 text-gray-500 hover:text-red-400 transition-all"
                  title="Delete"
                >
                  <Trash2 size={13} />
                </button>
              </>
            )}
          </div>
        ))}
      </div>

      {/* Document upload */}
      <div className="border-t border-gray-800 px-4 py-3">
        <label className={`
          flex items-center gap-2 text-xs cursor-pointer
          ${uploading ? 'text-gray-500' : 'text-gray-400 hover:text-indigo-300'}
          transition-colors
        `}>
          <Upload size={13} />
          {uploading ? 'Uploading...' : 'Upload document'}
          <input
            type="file"
            accept=".pdf,.txt,.md,.docx"
            onChange={handleUpload}
            disabled={uploading}
            className="hidden"
          />
        </label>
        {uploadMsg && (
          <p className="text-xs text-green-400 mt-1 truncate">{uploadMsg}</p>
        )}
      </div>
    </aside>
  )
}
