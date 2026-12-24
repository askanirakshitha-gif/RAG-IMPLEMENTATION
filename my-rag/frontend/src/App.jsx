import { useCallback, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import {
  AlertCircle,
  BookOpen,
  Bot,
  CheckCircle2,
  Database,
  FileText,
  Loader2,
  MessageSquarePlus,
  RefreshCw,
  Send,
  Settings,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import {
  askQuestion,
  checkHealth,
  deleteDocument,
  extractErrorMessage,
  listDocuments,
  uploadDocuments,
} from './api/client'

function makeConversationId() {
  return `conv-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState(false)

  const [documents, setDocuments] = useState([])
  const [loadingDocs, setLoadingDocs] = useState(false)
  const [deletingId, setDeletingId] = useState(null)

  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [isDragging, setIsDragging] = useState(false)

  const [conversationId, setConversationId] = useState(makeConversationId)
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [asking, setAsking] = useState(false)
  const [showSettings, setShowSettings] = useState(false)

  const [toasts, setToasts] = useState([])

  const fileInputRef = useRef(null)
  const messagesEndRef = useRef(null)

  const pushToast = useCallback((type, text) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`
    setToasts((prev) => [...prev, { id, type, text }])
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id))
    }, 5000)
  }, [])

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id))
  }, [])

  const refreshHealth = useCallback(async () => {
    try {
      const data = await checkHealth()
      setHealth(data)
      setHealthError(false)
    } catch {
      setHealth(null)
      setHealthError(true)
    }
  }, [])

  const refreshDocuments = useCallback(async () => {
    setLoadingDocs(true)
    try {
      const data = await listDocuments()
      setDocuments(Array.isArray(data.documents) ? data.documents : [])
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'Failed to load documents.'))
    } finally {
      setLoadingDocs(false)
    }
  }, [pushToast])

  useEffect(() => {
    let active = true
    ;(async () => {
      try {
        const data = await checkHealth()
        if (active) {
          setHealth(data)
          setHealthError(false)
        }
      } catch {
        if (active) {
          setHealth(null)
          setHealthError(true)
        }
      }

      if (!active) return
      setLoadingDocs(true)
      try {
        const docsData = await listDocuments()
        if (active) {
          setDocuments(Array.isArray(docsData.documents) ? docsData.documents : [])
        }
      } catch (error) {
        if (active) {
          pushToast('error', extractErrorMessage(error, 'Failed to load documents.'))
        }
      } finally {
        if (active) {
          setLoadingDocs(false)
        }
      }
    })()

    return () => {
      active = false
    }
  }, [pushToast])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, asking])

  const handleFilesSelected = async (fileList) => {
    const files = Array.from(fileList || [])
    if (files.length === 0) return

    const nonPdf = files.find((f) => !f.name.toLowerCase().endsWith('.pdf'))
    if (nonPdf) {
      pushToast('error', `Only PDF files are supported: ${nonPdf.name}`)
      return
    }

    setUploading(true)
    setUploadProgress(0)
    try {
      const result = await uploadDocuments(files, setUploadProgress)
      const succeeded = result.succeeded ?? 0
      const failed = result.failed ?? 0

      if (succeeded > 0) {
        const totalChunks = (result.files || []).reduce(
          (acc, f) => acc + (f.chunk_count || 0),
          0,
        )
        pushToast(
          'success',
          `Uploaded ${succeeded} PDF${succeeded > 1 ? 's' : ''} (${totalChunks} chunk${totalChunks !== 1 ? 's' : ''} indexed).`,
        )
      }
      if (failed > 0) {
        const firstErr =
          result.files?.find((f) => !f.success)?.error ||
          'Some files failed to process.'
        pushToast('error', `${failed} file(s) failed: ${firstErr}`)
      }

      await Promise.all([refreshDocuments(), refreshHealth()])
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'PDF upload failed.'))
    } finally {
      setUploading(false)
      setUploadProgress(0)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  const handleDrop = (event) => {
    event.preventDefault()
    setIsDragging(false)
    if (uploading) return
    handleFilesSelected(event.dataTransfer.files)
  }

  const handleDelete = async (doc) => {
    if (deletingId) return
    setDeletingId(doc.document_id)
    try {
      const res = await deleteDocument(doc.document_id)
      pushToast(
        'success',
        `Deleted "${doc.source}" (${res.deleted_chunks} chunk${res.deleted_chunks !== 1 ? 's' : ''} removed).`,
      )
      await Promise.all([refreshDocuments(), refreshHealth()])
    } catch (error) {
      pushToast(
        'error',
        extractErrorMessage(error, `Failed to delete "${doc.source}".`),
      )
    } finally {
      setDeletingId(null)
    }
  }

  const handleAsk = async (event) => {
    event?.preventDefault()
    const trimmed = question.trim()
    if (!trimmed || asking) return

    const userMsg = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: trimmed,
    }
    setMessages((prev) => [...prev, userMsg])
    setQuestion('')
    setAsking(true)

    try {
      const data = await askQuestion({
        question: trimmed,
        conversationId,
      })
      const assistantMsg = {
        id: `a-${Date.now()}`,
        role: 'assistant',
        content: data.answer,
        sources: Array.isArray(data.sources) ? data.sources : [],
        retrievedChunkCount: data.retrieved_chunk_count ?? 0,
      }
      setMessages((prev) => [...prev, assistantMsg])
    } catch (error) {
      const msg = extractErrorMessage(error, 'Failed to generate answer.')
      setMessages((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: 'assistant',
          isError: true,
          content: msg,
          sources: [],
        },
      ])
      pushToast('error', msg)
    } finally {
      setAsking(false)
    }
  }

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      handleAsk()
    }
  }

  const handleNewChat = () => {
    setMessages([])
    setConversationId(makeConversationId())
  }

  return (
    <div className="app-shell">
      {/* Toasts */}
      <div className="toast-container" aria-live="polite">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast ${toast.type}`}>
            {toast.type === 'success' ? (
              <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            ) : (
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            )}
            <div className="toast-body">{toast.text}</div>
            <button
              type="button"
              className="icon-btn"
              onClick={() => dismissToast(toast.id)}
              aria-label="Dismiss notification"
            >
              <X size={14} />
            </button>
          </div>
        ))}
      </div>

      {/* Sidebar */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <BookOpen size={20} />
          </div>
          <div>
            <h1 className="brand-title">RAG Assistant</h1>
            <p className="brand-subtitle">PDF Knowledge Base</p>
          </div>
        </div>

        <div className="health-card">
          <div className="health-row">
            <span className={`status-pill ${health && !healthError ? 'ok' : 'error'}`}>
              <span className="status-dot" />
              {health && !healthError ? 'Backend Connected' : 'Backend Offline'}
            </span>
            <button
              type="button"
              className="icon-btn"
              onClick={refreshHealth}
              title="Refresh backend status"
              aria-label="Refresh backend status"
            >
              <RefreshCw size={14} />
            </button>
          </div>
          {health && (
            <div className="health-meta">
              <span>LLM: {health.llm_model || health.llm_provider}</span>
              <span>Vector: {health.vector_store.toUpperCase()}</span>
              <span>Index: {health.index_ready ? 'Ready' : 'Empty'}</span>
            </div>
          )}
        </div>

        <div
          className={`upload-zone ${isDragging ? 'dragging' : ''} ${uploading ? 'disabled' : ''}`}
          onClick={() => !uploading && fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            if (!uploading) setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
              fileInputRef.current?.click()
            }
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            multiple
            onChange={(e) => handleFilesSelected(e.target.files)}
            disabled={uploading}
          />
          {uploading ? (
            <Loader2 size={24} className="upload-icon spin" />
          ) : (
            <Upload size={24} className="upload-icon" />
          )}
          <p className="upload-title">
            {uploading ? 'Uploading & Indexing PDFs…' : 'Upload PDF Documents'}
          </p>
          <p className="upload-hint">
            Click or drag &amp; drop one or more PDF files
          </p>
          {uploading && (
            <div className="progress-wrap">
              <div className="progress-bar">
                <div
                  className="progress-fill"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
              <div className="progress-label">
                <span>
                  {uploadProgress < 100
                    ? 'Uploading to server…'
                    : 'Chunking & embedding…'}
                </span>
                <span>{uploadProgress}%</span>
              </div>
            </div>
          )}
        </div>

        <div className="section-header">
          <span>Indexed Documents ({documents.length})</span>
          <button
            type="button"
            className="icon-btn"
            onClick={refreshDocuments}
            disabled={loadingDocs}
            title="Refresh documents"
            aria-label="Refresh documents"
          >
            <RefreshCw size={14} className={loadingDocs ? 'spin' : ''} />
          </button>
        </div>

        <div className="doc-list">
          {loadingDocs && documents.length === 0 ? (
            <div className="empty-docs">
              <Loader2 size={16} className="spin" /> Loading documents…
            </div>
          ) : documents.length === 0 ? (
            <div className="empty-docs">
              No PDFs indexed yet. Upload a document above to start asking questions.
            </div>
          ) : (
            documents.map((doc) => (
              <div key={doc.document_id} className="doc-item">
                <div className="doc-item-main">
                  <FileText size={16} className="doc-icon" />
                  <div style={{ minWidth: 0 }}>
                    <p className="doc-name" title={doc.source}>
                      {doc.source}
                    </p>
                    <p className="doc-meta">
                      {doc.total_pages != null
                        ? `${doc.total_pages} page${doc.total_pages !== 1 ? 's' : ''} · `
                        : ''}
                      {doc.chunk_count} chunk{doc.chunk_count !== 1 ? 's' : ''}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  className="icon-btn danger"
                  onClick={() => handleDelete(doc)}
                  disabled={deletingId === doc.document_id}
                  title={`Delete ${doc.source}`}
                  aria-label={`Delete ${doc.source}`}
                >
                  {deletingId === doc.document_id ? (
                    <Loader2 size={15} className="spin" />
                  ) : (
                    <Trash2 size={15} />
                  )}
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      {/* Chat Area */}
      <main className="chat-area">
        <header className="chat-header">
          <div>
            <h2 className="chat-header-title">Ask Your Documents</h2>
            <p className="chat-header-sub">
              Grounded answers via FastAPI RAG + FAISS + Gemini
            </p>
          </div>
          <div className="header-actions">
            <button
              type="button"
              className="ghost-btn"
              onClick={() => {
                setShowSettings(false)
                handleNewChat()
              }}
            >
              <MessageSquarePlus size={15} />
              New Chat
            </button>
            <button
              type="button"
              className={`ghost-btn ${showSettings ? 'active' : ''}`}
              onClick={() => setShowSettings((prev) => !prev)}
            >
              <Settings size={15} />
              Settings
            </button>
          </div>
        </header>

        {showSettings ? (
          <section className="settings-view">
            <div className="settings-container">
              <h2 className="settings-title">Settings</h2>
              <p className="settings-subtitle">
                System configuration and health status.
              </p>

              <div className="settings-card">
                <div className="settings-card-header">
                  <div className="settings-card-title">
                    <span className="settings-card-icon">
                      <Database size={17} />
                    </span>
                    <span>Connectors</span>
                  </div>
                </div>
                <div className="settings-row">
                  <span className="settings-label">Vector Store</span>
                  <span className="settings-badge">
                    {health?.vector_store || 'faiss'}
                  </span>
                </div>
                <div className="settings-row">
                  <span className="settings-label">LLM Provider</span>
                  <span className="settings-badge">
                    {health?.llm_provider || 'google_genai'}
                  </span>
                </div>
                <div className="settings-row">
                  <span className="settings-label">Authentication</span>
                  <span className="settings-badge">Disabled</span>
                </div>
              </div>

              <div className="settings-card">
                <div className="settings-card-header">
                  <div className="settings-card-title">
                    <span className="settings-card-icon">
                      <Bot size={17} />
                    </span>
                    <span>System Health</span>
                  </div>
                  <button
                    type="button"
                    className="ghost-btn"
                    onClick={refreshHealth}
                  >
                    <RefreshCw size={14} />
                    Refresh
                  </button>
                </div>
                <div className="settings-row">
                  <span className="settings-label">Vector Store</span>
                  <span className="settings-health-status">
                    <span
                      className={`settings-health-dot ${health && !healthError ? '' : 'offline'}`}
                    />
                    {health && !healthError ? 'HEALTHY' : 'UNREACHABLE'}
                  </span>
                </div>
                <div className="settings-row">
                  <span className="settings-label">LLM</span>
                  <span className="settings-health-status">
                    <span
                      className={`settings-health-dot ${health?.llm_configured && !healthError ? '' : 'offline'}`}
                    />
                    {health?.llm_configured && !healthError
                      ? 'REACHABLE'
                      : 'UNREACHABLE'}
                  </span>
                </div>
              </div>
            </div>
          </section>
        ) : (
        <>
        <section className="messages">
          {messages.length === 0 && !asking ? (
            <div className="welcome">
              <div className="brand-icon" style={{ margin: '0 auto' }}>
                <BookOpen size={20} />
              </div>
              <h2>Ready to answer from your PDFs</h2>
              <p>
                Upload one or more PDF files in the sidebar, then ask questions.
                Every answer is generated strictly through the backend RAG pipeline
                with source filenames and page citations.
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`message ${msg.role} ${msg.isError ? 'is-error' : ''}`}
              >
                <div className="bubble">
                  {msg.role === 'assistant' ? (
                    <div className="markdown">
                      <ReactMarkdown>{msg.content}</ReactMarkdown>
                    </div>
                  ) : (
                    msg.content
                  )}

                  {msg.role === 'assistant' &&
                    !msg.isError &&
                    msg.sources?.length > 0 && (
                      <div className="citations">
                        <div className="citations-header">
                          <span>Sources</span>
                          <span>
                            {msg.retrievedChunkCount} chunk
                            {msg.retrievedChunkCount !== 1 ? 's' : ''} retrieved
                          </span>
                        </div>
                        <div className="citation-list">
                          {msg.sources.map((src, idx) => (
                            <span
                              key={`${src.chunk_id || src.source}-${idx}`}
                              className="citation-chip"
                              title={src.chunk_id ? `Chunk ID: ${src.chunk_id}` : undefined}
                            >
                              <FileText size={12} />
                              <span>{src.source}</span>
                              {src.page != null && (
                                <span className="citation-page">p. {src.page}</span>
                              )}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                </div>
              </div>
            ))
          )}

          {asking && (
            <div className="message assistant">
              <div className="bubble">
                <span className="thinking">
                  <Loader2 size={15} className="spin" />
                  Searching indexed documents and generating answer…
                </span>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </section>

        <div className="composer-wrap">
          <form className="composer" onSubmit={handleAsk}>
            <textarea
              rows={1}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                documents.length > 0
                  ? 'Ask a question about your uploaded PDFs…'
                  : 'Upload a PDF first, then ask a question…'
              }
              disabled={asking}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={!question.trim() || asking}
              aria-label="Send question"
            >
              {asking ? (
                <Loader2 size={18} className="spin" />
              ) : (
                <Send size={18} />
              )}
            </button>
          </form>
          <p className="composer-hint">
            Press Enter to send · Shift+Enter for newline · All queries route through the FastAPI backend
          </p>
        </div>
        </>
        )}
      </main>
    </div>
  )
}
