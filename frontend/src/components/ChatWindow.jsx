/**
 * components/ChatWindow.jsx
 * Main chat area with streaming message display.
 */

import { useState, useEffect, useRef, useCallback } from 'react'
import { Send, Globe, FileText, AlertCircle, Bot, User } from 'lucide-react'
import { fetchMessages, streamChat } from '../api/client'

function MessageBubble({ msg }) {
  const isUser = msg.role === 'user'

  return (
    <div className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}>
      {/* Avatar */}
      {!isUser && (
        <div className="shrink-0 w-7 h-7 rounded-full bg-indigo-600 flex items-center justify-center mt-1">
          <Bot size={14} className="text-white" />
        </div>
      )}

      <div className={`max-w-[75%] flex flex-col gap-1 ${isUser ? 'items-end' : 'items-start'}`}>
        {/* Bubble */}
        <div className={`
          rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap break-words
          ${isUser
            ? 'bg-indigo-600 text-white rounded-br-sm'
            : 'bg-gray-800 text-gray-100 rounded-bl-sm'
          }
        `}>
          {msg.content}
          {msg.streaming && <span className="cursor" />}
        </div>

        {/* Sources / metadata */}
        {msg.sources?.length > 0 && (
          <div className="flex flex-wrap gap-1.5 mt-0.5">
            {msg.sources.map((s, i) => (
              <span key={i} className="flex items-center gap-1 text-xs text-indigo-400 bg-indigo-950/60 px-2 py-0.5 rounded-full">
                {s.startsWith('http') ? <Globe size={10} /> : <FileText size={10} />}
                {s.startsWith('http') ? new URL(s).hostname : s}
              </span>
            ))}
          </div>
        )}

        {msg.web_fallback && (
          <span className="flex items-center gap-1 text-xs text-amber-400 mt-0.5">
            <Globe size={11} />
            Retrieved from web (docs not sufficient)
          </span>
        )}

        {msg.error && (
          <span className="flex items-center gap-1 text-xs text-red-400 mt-0.5">
            <AlertCircle size={11} />
            {msg.error}
          </span>
        )}
      </div>

      {/* User avatar */}
      {isUser && (
        <div className="shrink-0 w-7 h-7 rounded-full bg-gray-700 flex items-center justify-center mt-1">
          <User size={14} className="text-gray-300" />
        </div>
      )}
    </div>
  )
}

export default function ChatWindow({ sessionId }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const bottomRef = useRef(null)
  const textareaRef = useRef(null)

  // Load history when session changes
  useEffect(() => {
    if (!sessionId) {
      setMessages([])
      return
    }
    fetchMessages(sessionId)
      .then(setMessages)
      .catch(console.error)
  }, [sessionId])

  // Auto-scroll to bottom
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const handleSend = useCallback(async () => {
    const query = input.trim()
    if (!query || loading || !sessionId) return

    setInput('')
    setLoading(true)

    // Optimistically add user message
    const userMsg = { role: 'user', content: query }
    setMessages((prev) => [...prev, userMsg])

    // Add streaming placeholder for assistant
    const assistantMsgId = Date.now()
    setMessages((prev) => [...prev, {
      role: 'assistant',
      content: '',
      streaming: true,
      _id: assistantMsgId,
    }])

    await streamChat(sessionId, query, {
      onToken: (token) => {
        setMessages((prev) =>
          prev.map((m) =>
            m._id === assistantMsgId
              ? { ...m, content: m.content + token }
              : m
          )
        )
      },
      onDone: ({ sources, web_fallback }) => {
        setMessages((prev) =>
          prev.map((m) =>
            m._id === assistantMsgId
              ? { ...m, streaming: false, sources, web_fallback }
              : m
          )
        )
        setLoading(false)
      },
      onError: (message) => {
        setMessages((prev) =>
          prev.map((m) =>
            m._id === assistantMsgId
              ? { ...m, streaming: false, content: '', error: message }
              : m
          )
        )
        setLoading(false)
      },
    })
  }, [input, loading, sessionId])

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  if (!sessionId) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center text-gray-500">
        <Bot size={40} className="mb-4 opacity-30" />
        <p className="text-sm">Select a chat or create a new one</p>
      </div>
    )
  }

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* Messages */}
      <div className="flex-1 overflow-y-auto px-6 py-6 space-y-5">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-gray-600 text-sm">
            <Bot size={32} className="mb-3 opacity-40" />
            <p>Ask anything. Upload a document first for RAG.</p>
          </div>
        )}

        {messages.map((msg, i) => (
          <MessageBubble key={msg._id || i} msg={msg} />
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="px-6 pb-6 pt-2">
        <div className="flex items-end gap-3 bg-gray-800 rounded-2xl px-4 py-3 border border-gray-700 focus-within:border-indigo-500/50 transition-colors">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question... (Enter to send, Shift+Enter for newline)"
            rows={1}
            disabled={loading}
            className="flex-1 resize-none bg-transparent text-sm text-gray-100 placeholder-gray-500 outline-none max-h-40 overflow-y-auto"
            style={{ lineHeight: '1.5' }}
            onInput={(e) => {
              e.target.style.height = 'auto'
              e.target.style.height = Math.min(e.target.scrollHeight, 160) + 'px'
            }}
          />
          <button
            onClick={handleSend}
            disabled={!input.trim() || loading}
            className="shrink-0 p-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
          >
            <Send size={15} className="text-white" />
          </button>
        </div>
        <p className="text-xs text-gray-600 mt-2 text-center">
          RAG · Reranking · Corrective RAG · Persistent memory
        </p>
      </div>
    </div>
  )
}
