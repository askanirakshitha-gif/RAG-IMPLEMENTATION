import axios from 'axios'

const DEFAULT_API_BASE_URL = import.meta.env.DEV
  ? 'http://127.0.0.1:8000'
  : 'https://rag-implementation-57o1.onrender.com'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL
).replace(/\/+$/, '')

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
})

export function extractErrorMessage(error, fallback = 'Request failed.') {
  if (axios.isAxiosError(error)) {
    const data = error.response?.data
    if (data && typeof data === 'object') {
      if (typeof data.error === 'string' && data.error.trim()) {
        return data.error
      }
      if (typeof data.detail === 'string' && data.detail.trim()) {
        return data.detail
      }
      if (Array.isArray(data.files) && data.files.length > 0) {
        const fileErr = data.files.find((f) => f.error)?.error
        if (fileErr) return fileErr
      }
    }
    if (error.code === 'ERR_NETWORK') {
      return `Cannot reach backend API at ${API_BASE_URL}. Make sure FastAPI is running.`
    }
    return error.message || fallback
  }
  return error instanceof Error ? error.message : fallback
}

export async function checkHealth() {
  const { data } = await apiClient.get('/api/health')
  return data
}

export async function listDocuments() {
  const { data } = await apiClient.get('/api/documents')
  return data
}

export async function uploadDocuments(files, onProgress, documentId = null) {
  const formData = new FormData()
  for (const file of files) {
    formData.append('files', file)
  }
  if (documentId) {
    formData.append('document_id', documentId)
  }

  const { data } = await apiClient.post('/api/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (progressEvent) => {
      if (onProgress && progressEvent.total) {
        const percent = Math.round(
          (progressEvent.loaded * 100) / progressEvent.total,
        )
        onProgress(percent)
      }
    },
  })
  return data
}

export async function listDocumentVersions(documentId) {
  const { data } = await apiClient.get(
    `/api/documents/${encodeURIComponent(documentId)}/versions`,
  )
  return data
}

export async function deleteDocument(documentId) {
  const { data } = await apiClient.delete(
    `/api/documents/${encodeURIComponent(documentId)}`,
  )
  return data
}

export async function askQuestion({ question, conversationId = null, topK = null }) {
  const payload = { question }
  if (conversationId) payload.conversation_id = conversationId
  if (topK) payload.top_k = topK

  const { data } = await apiClient.post('/api/query', payload)
  return data
}

export async function listAnswers({ conversationId = null, userId = null } = {}) {
  const params = {}
  if (conversationId) params.conversation_id = conversationId
  if (userId) params.user_id = userId
  const { data } = await apiClient.get('/api/answers', { params })
  return data
}

export async function regenerateAnswer(answerId) {
  const { data } = await apiClient.post(
    `/api/answers/${encodeURIComponent(answerId)}/regenerate`,
  )
  return data
}

export async function listComparisons(documentId) {
  const { data } = await apiClient.get(
    `/api/documents/${encodeURIComponent(documentId)}/comparisons`,
  )
  return data
}

export async function listConflicts() {
  const { data } = await apiClient.get('/api/conflicts')
  return data
}

export async function reviewConflict(conflictId, status) {
  const { data } = await apiClient.post(
    `/api/conflicts/${encodeURIComponent(conflictId)}/review`,
    { status },
  )
  return data
}

export function getPdfPageUrl(
  documentId,
  pageNumber,
  versionNumber = null,
  source = null,
) {
  const params = new URLSearchParams()
  if (versionNumber) params.set('version', String(versionNumber))
  if (source) params.set('source', String(source))
  const qs = params.toString()
  return `${API_BASE_URL}/api/documents/${encodeURIComponent(documentId)}/pages/${pageNumber}${qs ? `?${qs}` : ''}`
}

export async function askQuestionStream({
  question,
  conversationId = null,
  topK = null,
  onEvent,
}) {
  const payload = { question }
  if (conversationId) payload.conversation_id = conversationId
  if (topK) payload.top_k = topK

  const response = await fetch(`${API_BASE_URL}/api/query/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

  if (!response.ok) {
    let errMsg = `Request failed (${response.status})`
    try {
      const errData = await response.json()
      errMsg = errData?.error || errData?.detail || errMsg
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(errMsg)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    const blocks = buffer.split('\n\n')
    buffer = blocks.pop() || ''

    for (const block of blocks) {
      let eventName = 'message'
      const dataLines = []
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim()
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim())
        }
      }
      if (dataLines.length > 0 && onEvent) {
        const parsed = JSON.parse(dataLines.join('\n'))
        onEvent(eventName, parsed)
      }
    }
  }
}
