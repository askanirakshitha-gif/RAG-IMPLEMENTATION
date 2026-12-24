import axios from 'axios'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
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

export async function uploadDocuments(files, onProgress) {
  const formData = new FormData()
  for (const file of files) {
    formData.append('files', file)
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
