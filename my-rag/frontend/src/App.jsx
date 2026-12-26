import { useCallback, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import {
  AlertCircle,
  BookOpen,
  Bot,
  CheckCircle2,
  Database,
  FileText,
  GitCompare,
  History,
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
  askQuestionStream,
  checkHealth,
  deleteDocument,
  extractErrorMessage,
  getPdfPageUrl,
  listAnswers,
  listComparisons,
  listConflicts,
  listDocuments,
  listDocumentVersions,
  regenerateAnswer,
  reviewConflict,
  uploadDocuments,
} from './api/client'

const FRESHNESS_LABELS = {
  valid: 'Valid',
  stale: 'Stale',
  needs_review: 'Needs Review',
}

const CLAIM_LABELS = {
  supported: 'Supported',
  contradicted: 'Contradicted',
  not_found: 'Not Found',
  unverified: 'Unverified',
}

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
  const [showConflicts, setShowConflicts] = useState(false)
  const [conflicts, setConflicts] = useState([])
  const [comparisons, setComparisons] = useState([])
  const [loadingConflicts, setLoadingConflicts] = useState(false)
  const [reviewingId, setReviewingId] = useState(null)
  const [activeEvidence, setActiveEvidence] = useState(null)
  const [evidencePageSize, setEvidencePageSize] = useState({ width: 612, height: 792 })
  const [regeneratingId, setRegeneratingId] = useState(null)
  const [savedAnswers, setSavedAnswers] = useState([])
  const [showHistory, setShowHistory] = useState(false)
  const [versionTargetDoc, setVersionTargetDoc] = useState(null)
  const [versionHistoryModal, setVersionHistoryModal] = useState(null)
  const [loadingVersions, setLoadingVersions] = useState(false)
  const [compareAnswerPair, setCompareAnswerPair] = useState(null)

  const [toasts, setToasts] = useState([])

  const fileInputRef = useRef(null)
  const versionFileInputRef = useRef(null)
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
      if (!active) return
      try {
        const ansData = await listAnswers()
        if (active && Array.isArray(ansData.answers)) {
          setSavedAnswers(ansData.answers)
        }
      } catch {
        // non-blocking initial answer history load
      }
    })()

    return () => {
      active = false
    }
  }, [pushToast])

  const refreshSavedAnswers = useCallback(async () => {
    try {
      const ansData = await listAnswers()
      if (Array.isArray(ansData.answers)) {
        setSavedAnswers(ansData.answers)
      }
    } catch {
      // non-blocking
    }
  }, [])

  const openVersionHistory = async (doc) => {
    setLoadingVersions(true)
    setVersionHistoryModal({ doc, versions: [] })
    try {
      const data = await listDocumentVersions(doc.document_id)
      setVersionHistoryModal({
        doc,
        versions: Array.isArray(data.versions) ? data.versions : [],
      })
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'No version history found for this document.'))
      setVersionHistoryModal(null)
    } finally {
      setLoadingVersions(false)
    }
  }

  const triggerNewVersionUpload = (doc) => {
    setVersionTargetDoc(doc)
    versionFileInputRef.current?.click()
  }

  const handleNewVersionFileSelected = async (fileList) => {
    const file = fileList?.[0]
    const targetDoc = versionTargetDoc
    setVersionTargetDoc(null)
    if (versionFileInputRef.current) {
      versionFileInputRef.current.value = ''
    }
    if (!file || !targetDoc) return
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      pushToast('error', 'Only PDF files are supported.')
      return
    }

    setUploading(true)
    setUploadProgress(0)
    try {
      const result = await uploadDocuments(
        [file],
        setUploadProgress,
        targetDoc.document_id,
      )
      const uploaded = result.files?.[0]
      if (uploaded?.success) {
        pushToast(
          'success',
          `Uploaded v${uploaded.version_number} for "${targetDoc.source}" (${uploaded.chunk_count} chunks).`,
        )
      } else {
        pushToast('error', uploaded?.error || 'New version upload failed.')
      }
      await Promise.all([refreshDocuments(), refreshHealth(), refreshSavedAnswers()])
      const ansData = await listAnswers({ conversationId })
      if (Array.isArray(ansData.answers)) {
        const byId = new Map(ansData.answers.map((a) => [a.id, a]))
        setMessages((prev) =>
          prev.map((m) => {
            if (m.role !== 'assistant' || !m.answerId) return m
            const updated = byId.get(m.answerId)
            if (!updated) return m
            return {
              ...m,
              freshnessStatus: updated.freshness_status,
              stalenessReason: updated.staleness_reason,
              supersededBy: updated.superseded_by_answer_id,
            }
          }),
        )
      }
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'New version upload failed.'))
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, asking])

  const handleFilesSelected = async (fileList) => {
    const files = Array.from(fileList || [])
    if (files.length === 0) return

    const allowed = /\.(pdf|png|jpe?g|webp|bmp|tiff?)$/i
    const unsupported = files.find((f) => !allowed.test(f.name))
    if (unsupported) {
      pushToast('error', `Supported files: PDF and photos (PNG, JPG, WEBP, BMP, TIFF). Got: ${unsupported.name}`)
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
      try {
        const ansData = await listAnswers({ conversationId })
        if (Array.isArray(ansData.answers)) {
          const byId = new Map(ansData.answers.map((a) => [a.id, a]))
          setMessages((prev) =>
            prev.map((m) => {
              if (m.role !== 'assistant' || !m.answerId) return m
              const updated = byId.get(m.answerId)
              if (!updated) return m
              return {
                ...m,
                freshnessStatus: updated.freshness_status,
                stalenessReason: updated.staleness_reason,
                supersededBy: updated.superseded_by_answer_id,
              }
            }),
          )
        }
      } catch {
        // non-blocking freshness refresh
      }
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
      try {
        const ansData = await listAnswers({ conversationId })
        if (Array.isArray(ansData.answers)) {
          const byId = new Map(ansData.answers.map((a) => [a.id, a]))
          setMessages((prev) =>
            prev.map((m) => {
              if (m.role !== 'assistant' || !m.answerId) return m
              const updated = byId.get(m.answerId)
              if (!updated) return m
              return {
                ...m,
                freshnessStatus: updated.freshness_status,
                stalenessReason: updated.staleness_reason,
                supersededBy: updated.superseded_by_answer_id,
              }
            }),
          )
        }
      } catch {
        // non-blocking freshness refresh
      }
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
    const assistantId = `a-${Date.now()}`
    setMessages((prev) => [
      ...prev,
      userMsg,
      {
        id: assistantId,
        role: 'assistant',
        content: '',
        sources: [],
        claims: [],
        verifying: false,
        retrievedChunkCount: 0,
      },
    ])
    setQuestion('')
    setAsking(true)

    try {
      await askQuestionStream({
        question: trimmed,
        conversationId,
        onEvent: (eventName, payload) => {
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== assistantId) return m
              if (eventName === 'sources') {
                return {
                  ...m,
                  sources: Array.isArray(payload.sources) ? payload.sources : [],
                  retrievedChunkCount: payload.retrieved_chunk_count ?? 0,
                }
              }
              if (eventName === 'token') {
                return {
                  ...m,
                  content: m.content + (payload.text || ''),
                }
              }
              if (eventName === 'verifying') {
                return { ...m, verifying: true }
              }
              if (eventName === 'verification') {
                return {
                  ...m,
                  verifying: false,
                  claims: Array.isArray(payload.claims) ? payload.claims : [],
                }
              }
              if (eventName === 'error') {
                return {
                  ...m,
                  verifying: false,
                  isError: true,
                  content: payload.error || 'Failed to generate answer.',
                }
              }
              if (eventName === 'done') {
                return {
                  ...m,
                  answerId: payload.answer_id || m.answerId,
                  freshnessStatus: payload.freshness_status || m.freshnessStatus || 'valid',
                  verifying: false,
                  content: payload.answer || m.content,
                  sources: Array.isArray(payload.sources) ? payload.sources : m.sources,
                  claims: Array.isArray(payload.claims) ? payload.claims : m.claims,
                  retrievedChunkCount:
                    payload.retrieved_chunk_count ?? m.retrievedChunkCount,
                }
              }
              return m
            }),
          )
        },
      })
    } catch (error) {
      const msg = extractErrorMessage(error, 'Failed to generate answer.')
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { ...m, verifying: false, isError: true, content: msg }
            : m,
        ),
      )
      pushToast('error', msg)
    } finally {
      setAsking(false)
    }
  }

  const openEvidence = async (claim) => {
    const ev = claim.evidence?.[0]
    if (!ev?.document_id || !ev?.page_number) {
      pushToast('error', 'No stored PDF page available for this claim.')
      return
    }
    const url = getPdfPageUrl(
      ev.document_id,
      ev.page_number,
      ev.version_number,
      ev.source,
    )
    try {
      const resp = await fetch(url)
      if (!resp.ok) {
        let errDetail = 'Stored PDF page is not available for this document.'
        try {
          const errJson = await resp.json()
          errDetail = errJson?.error || errJson?.detail || errDetail
        } catch {
          // keep fallback message
        }
        throw new Error(errDetail)
      }
      const w = parseFloat(resp.headers.get('X-Page-Width')) || 612
      const h = parseFloat(resp.headers.get('X-Page-Height')) || 792
      const blob = await resp.blob()
      const objectUrl = URL.createObjectURL(blob)
      setEvidencePageSize({ width: w, height: h })
      setActiveEvidence({
        claim,
        evidence: ev,
        imageUrl: objectUrl,
      })
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'Could not load PDF page.'))
    }
  }

  const closeEvidence = () => {
    if (activeEvidence?.imageUrl) {
      URL.revokeObjectURL(activeEvidence.imageUrl)
    }
    setActiveEvidence(null)
  }

  const openPageLink = async ({ documentId, source, versionNumber, pageNumber, title, text, status = 'unverified' }) => {
    await openEvidence({
      claim_text: text || title || '',
      status,
      evidence: [
        {
          document_id: documentId,
          source: source || 'document.pdf',
          version_number: versionNumber || null,
          page_number: pageNumber,
          bboxes: [],
        },
      ],
    })
  }

  const refreshConflictsAndComparisons = useCallback(async () => {
    setLoadingConflicts(true)
    try {
      const confData = await listConflicts()
      setConflicts(Array.isArray(confData.conflicts) ? confData.conflicts : [])

      const allChanges = []
      for (const doc of documents) {
        try {
          const cmpData = await listComparisons(doc.document_id)
          if (Array.isArray(cmpData.changes)) {
            allChanges.push(...cmpData.changes.map((c) => ({ ...c, source: doc.source })))
          }
        } catch {
          // ignore legacy docs without SQLite comparison rows
        }
      }
      setComparisons(allChanges)
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'Failed to load comparisons and conflicts.'))
    } finally {
      setLoadingConflicts(false)
    }
  }, [documents, pushToast])

  const handleReviewConflict = async (conflictId, status) => {
    if (reviewingId) return
    setReviewingId(conflictId)
    try {
      const updated = await reviewConflict(conflictId, status)
      setConflicts((prev) =>
        prev.map((c) => (c.id === conflictId ? updated : c)),
      )
      pushToast('success', `Marked conflict as ${status}.`)
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'Failed to update conflict status.'))
    } finally {
      setReviewingId(null)
    }
  }

  const handleRegenerate = async (msg) => {
    if (!msg.answerId || regeneratingId) return
    setRegeneratingId(msg.answerId)
    try {
      const res = await regenerateAnswer(msg.answerId)
      const newAns = res.new_answer
      setMessages((prev) => [
        ...prev.map((m) =>
          m.id === msg.id
            ? { ...m, supersededBy: newAns.id }
            : m,
        ),
        {
          id: `a-${Date.now()}`,
          answerId: newAns.id,
          role: 'assistant',
          content: newAns.answer,
          freshnessStatus: newAns.freshness_status || 'valid',
          stalenessReason: newAns.staleness_reason || null,
          sources: Array.isArray(res.sources) ? res.sources : [],
          claims: Array.isArray(res.claims) ? res.claims : [],
          retrievedChunkCount: Array.isArray(res.sources) ? res.sources.length : 0,
        },
      ])
      pushToast('success', 'Regenerated answer from latest document version (previous answer kept in history).')
    } catch (error) {
      pushToast('error', extractErrorMessage(error, 'Failed to regenerate answer.'))
    } finally {
      setRegeneratingId(null)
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
            accept=".pdf,application/pdf,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,image/*"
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
          <input
            ref={versionFileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            style={{ display: 'none' }}
            onChange={(e) => handleNewVersionFileSelected(e.target.files)}
            disabled={uploading}
          />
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
              <div key={doc.document_id} className="doc-item doc-item-vertical">
                <div className="doc-item-top">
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
                <div className="doc-actions">
                  <button
                    type="button"
                    className="doc-action-btn"
                    onClick={() => triggerNewVersionUpload(doc)}
                    disabled={uploading}
                  >
                    <Upload size={12} />
                    Upload New Version
                  </button>
                  <button
                    type="button"
                    className="doc-action-btn"
                    onClick={() => openVersionHistory(doc)}
                  >
                    <History size={12} />
                    Versions
                  </button>
                </div>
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
                setShowConflicts(false)
                handleNewChat()
              }}
            >
              <MessageSquarePlus size={15} />
              New Chat
            </button>
            <button
              type="button"
              className={`ghost-btn ${showHistory ? 'active' : ''}`}
              onClick={() => {
                const next = !showHistory
                setShowHistory(next)
                setShowConflicts(false)
                setShowSettings(false)
                if (next) refreshSavedAnswers()
              }}
            >
              <History size={15} />
              Answers ({savedAnswers.length})
            </button>
            <button
              type="button"
              className={`ghost-btn ${showConflicts ? 'active' : ''}`}
              onClick={() => {
                const next = !showConflicts
                setShowConflicts(next)
                setShowHistory(false)
                setShowSettings(false)
                if (next) refreshConflictsAndComparisons()
              }}
            >
              <GitCompare size={15} />
              Conflicts
            </button>
            <button
              type="button"
              className={`ghost-btn ${showSettings ? 'active' : ''}`}
              onClick={() => {
                setShowSettings((prev) => !prev)
                setShowHistory(false)
                setShowConflicts(false)
              }}
            >
              <Settings size={15} />
              Settings
            </button>
          </div>
        </header>

        {showHistory ? (
          <section className="settings-view">
            <div className="diff-container">
              <div className="settings-card-header">
                <div>
                  <h2 className="settings-title">Saved Answers</h2>
                  <p className="settings-subtitle" style={{ marginBottom: 0 }}>
                    Loaded from the database on page load with freshness status and version history.
                  </p>
                </div>
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={refreshSavedAnswers}
                >
                  <RefreshCw size={14} />
                  Refresh
                </button>
              </div>
              {savedAnswers.length === 0 ? (
                <div className="settings-card empty-docs">
                  No saved answers yet. Ask a question to create your first verified answer.
                </div>
              ) : (
                savedAnswers.map((ans) => {
                  const replacement = ans.superseded_by_answer_id
                    ? savedAnswers.find((a) => a.id === ans.superseded_by_answer_id)
                    : null
                  return (
                    <div key={ans.id} className="settings-card">
                      <div className="settings-card-header">
                        <div className="diff-badges">
                          <span
                            className={`claim-badge freshness-${ans.freshness_status || 'valid'}`}
                          >
                            {FRESHNESS_LABELS[ans.freshness_status] || 'Valid'}
                          </span>
                          <span style={{ fontWeight: 600, fontSize: 14 }}>
                            {ans.question}
                          </span>
                        </div>
                        <div className="header-actions">
                          {replacement && (
                            <button
                              type="button"
                              className="ghost-btn regenerate-btn"
                              onClick={() =>
                                setCompareAnswerPair({ oldAns: ans, newAns: replacement })
                              }
                            >
                              Compare Old vs New
                            </button>
                          )}
                          {!ans.superseded_by_answer_id &&
                            (ans.freshness_status === 'stale' ||
                              ans.freshness_status === 'needs_review') && (
                              <button
                                type="button"
                                className="ghost-btn regenerate-btn"
                                disabled={regeneratingId === ans.id}
                                onClick={async () => {
                                  setRegeneratingId(ans.id)
                                  try {
                                    const res = await regenerateAnswer(ans.id)
                                    await refreshSavedAnswers()
                                    setCompareAnswerPair({
                                      oldAns: res.old_answer,
                                      newAns: res.new_answer,
                                    })
                                    pushToast('success', 'Regenerated answer (old answer kept in history).')
                                  } catch (error) {
                                    pushToast('error', extractErrorMessage(error, 'Failed to regenerate answer.'))
                                  } finally {
                                    setRegeneratingId(null)
                                  }
                                }}
                              >
                                {regeneratingId === ans.id ? (
                                  <Loader2 size={13} className="spin" />
                                ) : (
                                  <RefreshCw size={13} />
                                )}
                                Regenerate
                              </button>
                            )}
                        </div>
                      </div>
                      {ans.staleness_reason && (
                        <p className="diff-reason">{ans.staleness_reason}</p>
                      )}
                      <p className="diff-text">{ans.answer}</p>
                    </div>
                  )
                })
              )}
            </div>
          </section>
        ) : showConflicts ? (
          <section className="settings-view">
            <div className="diff-container">
              <div className="settings-card-header">
                <div>
                  <h2 className="settings-title">Changes &amp; Conflicts</h2>
                  <p className="settings-subtitle" style={{ marginBottom: 0 }}>
                    Side-by-side version changes and possible cross-document conflicts.
                  </p>
                </div>
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={refreshConflictsAndComparisons}
                  disabled={loadingConflicts}
                >
                  <RefreshCw size={14} className={loadingConflicts ? 'spin' : ''} />
                  Refresh
                </button>
              </div>

              <h3 className="diff-section-title">
                Possible Conflicts ({conflicts.length})
              </h3>
              {conflicts.length === 0 ? (
                <div className="settings-card empty-docs">
                  No possible conflicts detected yet. Upload a new version or second document to compare.
                </div>
              ) : (
                conflicts.map((conf) => (
                  <div key={conf.id} className="settings-card">
                    <div className="settings-card-header">
                      <div className="diff-badges">
                        <span className="claim-badge badge-not_found">
                          Possible Conflict
                        </span>
                        <span className={`claim-badge conflict-status-${conf.status}`}>
                          {conf.status}
                        </span>
                        {conf.number_mismatch && (
                          <span className="settings-badge">Number mismatch</span>
                        )}
                      </div>
                      <div className="header-actions">
                        <button
                          type="button"
                          className="ghost-btn regenerate-btn"
                          disabled={reviewingId === conf.id || conf.status === 'confirmed'}
                          onClick={() => handleReviewConflict(conf.id, 'confirmed')}
                        >
                          Confirm
                        </button>
                        <button
                          type="button"
                          className="ghost-btn regenerate-btn"
                          disabled={reviewingId === conf.id || conf.status === 'dismissed'}
                          onClick={() => handleReviewConflict(conf.id, 'dismissed')}
                        >
                          Dismiss
                        </button>
                      </div>
                    </div>
                    <p className="diff-reason">{conf.reason}</p>
                    <div className="side-by-side">
                      <div className="diff-pane">
                        <div className="diff-pane-header">
                          <span>{conf.source_name} (v{conf.source_version})</span>
                          {conf.source_page != null && (
                            <button
                              type="button"
                              className="page-link-btn"
                              onClick={() =>
                                openPageLink({
                                  documentId: conf.source_document_id,
                                  source: conf.source_name,
                                  versionNumber: conf.source_version,
                                  pageNumber: conf.source_page,
                                  text: conf.source_text,
                                  status: 'contradicted',
                                })
                              }
                            >
                              p. {conf.source_page}
                            </button>
                          )}
                        </div>
                        <p className="diff-text">{conf.source_text}</p>
                      </div>
                      <div className="diff-pane">
                        <div className="diff-pane-header">
                          <span>{conf.target_name} (v{conf.target_version})</span>
                          {conf.target_page != null && (
                            <button
                              type="button"
                              className="page-link-btn"
                              onClick={() =>
                                openPageLink({
                                  documentId: conf.target_document_id,
                                  source: conf.target_name,
                                  versionNumber: conf.target_version,
                                  pageNumber: conf.target_page,
                                  text: conf.target_text,
                                  status: 'contradicted',
                                })
                              }
                            >
                              p. {conf.target_page}
                            </button>
                          )}
                        </div>
                        <p className="diff-text">{conf.target_text}</p>
                      </div>
                    </div>
                  </div>
                ))
              )}

              <h3 className="diff-section-title">
                Version Changes ({comparisons.length})
              </h3>
              {comparisons.length === 0 ? (
                <div className="settings-card empty-docs">
                  No version comparisons recorded yet.
                </div>
              ) : (
                comparisons.map((chg) => (
                  <div key={chg.id} className="settings-card">
                    <div className="settings-card-header">
                      <div className="diff-badges">
                        <span className="settings-badge">{chg.change_type}</span>
                        <span>
                          {chg.source} (v{chg.old_version} → v{chg.new_version})
                        </span>
                        {chg.section_heading && (
                          <span className="diff-reason">{chg.section_heading}</span>
                        )}
                      </div>
                    </div>
                    {(chg.changed_numbers?.length > 0 ||
                      chg.changed_dates?.length > 0 ||
                      chg.changed_obligations?.length > 0) && (
                      <div className="diff-badges" style={{ marginBottom: 10 }}>
                        {chg.changed_numbers?.length > 0 && (
                          <span className="settings-badge">
                            Numbers: {chg.changed_numbers.join(', ')}
                          </span>
                        )}
                        {chg.changed_dates?.length > 0 && (
                          <span className="settings-badge">
                            Dates: {chg.changed_dates.join(', ')}
                          </span>
                        )}
                        {chg.changed_obligations?.length > 0 && (
                          <span className="settings-badge">
                            Obligations: {chg.changed_obligations.join(', ')}
                          </span>
                        )}
                      </div>
                    )}
                    <div className="side-by-side">
                      <div className="diff-pane">
                        <div className="diff-pane-header">
                          <span>Old (v{chg.old_version})</span>
                          {chg.old_page != null && (
                            <button
                              type="button"
                              className="page-link-btn"
                              onClick={() =>
                                openPageLink({
                                  documentId: chg.document_id,
                                  source: chg.source,
                                  versionNumber: chg.old_version,
                                  pageNumber: chg.old_page,
                                  text: chg.old_text,
                                })
                              }
                            >
                              p. {chg.old_page}
                            </button>
                          )}
                        </div>
                        <p className="diff-text">{chg.old_text || '—'}</p>
                      </div>
                      <div className="diff-pane">
                        <div className="diff-pane-header">
                          <span>New (v{chg.new_version})</span>
                          {chg.new_page != null && (
                            <button
                              type="button"
                              className="page-link-btn"
                              onClick={() =>
                                openPageLink({
                                  documentId: chg.document_id,
                                  source: chg.source,
                                  versionNumber: chg.new_version,
                                  pageNumber: chg.new_page,
                                  text: chg.new_text,
                                })
                              }
                            >
                              p. {chg.new_page}
                            </button>
                          )}
                        </div>
                        <p className="diff-text">{chg.new_text || '—'}</p>
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </section>
        ) : showSettings ? (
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

                  {msg.role === 'assistant' && !msg.isError && msg.answerId && (
                    <div className="freshness-bar">
                      <span
                        className={`claim-badge freshness-${msg.freshnessStatus || 'valid'}`}
                      >
                        {FRESHNESS_LABELS[msg.freshnessStatus] || 'Valid'}
                      </span>
                      {msg.stalenessReason && (
                        <span className="freshness-reason">{msg.stalenessReason}</span>
                      )}
                      {msg.supersededBy ? (
                        <span className="freshness-superseded">
                          Superseded (kept in history)
                        </span>
                      ) : (
                        (msg.freshnessStatus === 'stale' ||
                          msg.freshnessStatus === 'needs_review') && (
                          <button
                            type="button"
                            className="ghost-btn regenerate-btn"
                            onClick={() => handleRegenerate(msg)}
                            disabled={regeneratingId === msg.answerId}
                          >
                            {regeneratingId === msg.answerId ? (
                              <Loader2 size={13} className="spin" />
                            ) : (
                              <RefreshCw size={13} />
                            )}
                            Regenerate
                          </button>
                        )
                      )}
                    </div>
                  )}

                  {msg.role === 'assistant' && msg.verifying && (
                    <div className="verifying-banner">
                      <Loader2 size={13} className="spin" />
                      <span>Verifying claims against retrieved sources…</span>
                    </div>
                  )}

                  {msg.role === 'assistant' &&
                    !msg.isError &&
                    msg.claims?.length > 0 && (
                      <div className="claims-section">
                        <div className="citations-header">
                          <span>Claim Verification</span>
                          <span>{msg.claims.length} claim(s)</span>
                        </div>
                        <div className="claims-list">
                          {msg.claims.map((claim) => {
                            const statusKey = CLAIM_LABELS[claim.status]
                              ? claim.status
                              : 'unverified'
                            const ev = claim.evidence?.[0]
                            return (
                              <button
                                key={claim.id}
                                type="button"
                                className={`claim-row claim-${statusKey}`}
                                onClick={() => openEvidence(claim)}
                                title={
                                  ev?.page_number
                                    ? `Click to view ${ev.source} page ${ev.page_number}`
                                    : 'No evidence page attached'
                                }
                              >
                                <span className={`claim-badge badge-${statusKey}`}>
                                  {CLAIM_LABELS[statusKey]}
                                </span>
                                <span className="claim-text">{claim.claim_text}</span>
                                {ev?.page_number != null && (
                                  <span className="claim-page-ref">
                                    p. {ev.page_number}
                                  </span>
                                )}
                              </button>
                            )
                          })}
                        </div>
                      </div>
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
                            <button
                              key={`${src.chunk_id || src.source}-${idx}`}
                              type="button"
                              className="citation-chip citation-chip-btn"
                              title={
                                src.page != null
                                  ? `Click to view ${src.source} page ${src.page}`
                                  : src.chunk_id
                                    ? `Chunk ID: ${src.chunk_id}`
                                    : undefined
                              }
                              onClick={() =>
                                openEvidence({
                                  claim_text: src.section_heading || `${src.source}${src.page != null ? ` (p. ${src.page})` : ''}`,
                                  status: 'supported',
                                  evidence: [
                                    {
                                      document_id: src.document_id,
                                      source: src.source,
                                      version_number: src.version_number || null,
                                      page_number: src.page,
                                      bboxes: Array.isArray(src.bboxes) ? src.bboxes : [],
                                    },
                                  ],
                                })
                              }
                            >
                              <FileText size={12} />
                              <span>{src.source}</span>
                              {src.page != null && (
                                <span className="citation-page">p. {src.page}</span>
                              )}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                </div>
              </div>
            ))
          )}

          {asking &&
            !messages[messages.length - 1]?.content &&
            !messages[messages.length - 1]?.verifying && (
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
      {activeEvidence && (
        <div className="evidence-modal-backdrop" onClick={closeEvidence}>
          <div
            className="evidence-modal"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="evidence-modal-header">
              <div>
                <h3 className="evidence-modal-title">
                  {activeEvidence.evidence.source} — Page{' '}
                  {activeEvidence.evidence.page_number}
                  {activeEvidence.evidence.version_number
                    ? ` (v${activeEvidence.evidence.version_number})`
                    : ''}
                </h3>
                <p className="evidence-modal-sub">
                  <span
                    className={`claim-badge badge-${CLAIM_LABELS[activeEvidence.claim.status] ? activeEvidence.claim.status : 'unverified'}`}
                  >
                    {CLAIM_LABELS[activeEvidence.claim.status] || 'Unverified'}
                  </span>{' '}
                  {activeEvidence.claim.claim_text}
                </p>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={closeEvidence}
                aria-label="Close evidence viewer"
              >
                <X size={18} />
              </button>
            </div>
            <div className="evidence-page-frame">
              <div className="evidence-page-inner">
                <img
                  src={activeEvidence.imageUrl}
                  alt={`PDF page ${activeEvidence.evidence.page_number}`}
                />
                {(activeEvidence.evidence.bboxes || []).map((box, idx) => (
                  <div
                    key={idx}
                    className={`evidence-bbox bbox-${CLAIM_LABELS[activeEvidence.claim.status] ? activeEvidence.claim.status : 'unverified'}`}
                    style={{
                      left: `${(box.x0 / evidencePageSize.width) * 100}%`,
                      top: `${(box.top / evidencePageSize.height) * 100}%`,
                      width: `${((box.x1 - box.x0) / evidencePageSize.width) * 100}%`,
                      height: `${((box.bottom - box.top) / evidencePageSize.height) * 100}%`,
                    }}
                  />
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
      {versionHistoryModal && (
        <div
          className="evidence-modal-backdrop"
          onClick={() => setVersionHistoryModal(null)}
        >
          <div className="evidence-modal" onClick={(e) => e.stopPropagation()}>
            <div className="evidence-modal-header">
              <div>
                <h3 className="evidence-modal-title">
                  Version History — {versionHistoryModal.doc.source}
                </h3>
                <p className="evidence-modal-sub">
                  Document ID: {versionHistoryModal.doc.document_id}
                </p>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setVersionHistoryModal(null)}
                aria-label="Close version history"
              >
                <X size={18} />
              </button>
            </div>
            <div className="version-modal-body">
              {loadingVersions ? (
                <p className="diff-reason">
                  <Loader2 size={14} className="spin" /> Loading versions…
                </p>
              ) : versionHistoryModal.versions.length === 0 ? (
                <p className="diff-reason">No versions recorded yet.</p>
              ) : (
                versionHistoryModal.versions.map((v) => (
                  <div key={v.version_id} className="settings-row">
                    <div>
                      <strong>v{v.version_number}</strong>{' '}
                      <span className="settings-badge">{v.status}</span>
                      <div className="doc-meta">
                        {v.total_pages} page(s) · {new Date(v.created_at).toLocaleString()}
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {compareAnswerPair && (
        <div
          className="evidence-modal-backdrop"
          onClick={() => setCompareAnswerPair(null)}
        >
          <div className="evidence-modal" onClick={(e) => e.stopPropagation()}>
            <div className="evidence-modal-header">
              <div>
                <h3 className="evidence-modal-title">Old vs New Answer</h3>
                <p className="evidence-modal-sub">
                  {compareAnswerPair.oldAns.question}
                </p>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setCompareAnswerPair(null)}
                aria-label="Close answer comparison"
              >
                <X size={18} />
              </button>
            </div>
            <div className="version-modal-body">
              <div className="side-by-side">
                <div className="diff-pane">
                  <div className="diff-pane-header">
                    <span>Old Answer</span>
                    <span
                      className={`claim-badge freshness-${compareAnswerPair.oldAns.freshness_status || 'stale'}`}
                    >
                      {FRESHNESS_LABELS[compareAnswerPair.oldAns.freshness_status] || 'Stale'}
                    </span>
                  </div>
                  <p className="diff-text">{compareAnswerPair.oldAns.answer}</p>
                </div>
                <div className="diff-pane">
                  <div className="diff-pane-header">
                    <span>New Answer</span>
                    <span
                      className={`claim-badge freshness-${compareAnswerPair.newAns.freshness_status || 'valid'}`}
                    >
                      {FRESHNESS_LABELS[compareAnswerPair.newAns.freshness_status] || 'Valid'}
                    </span>
                  </div>
                  <p className="diff-text">{compareAnswerPair.newAns.answer}</p>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
