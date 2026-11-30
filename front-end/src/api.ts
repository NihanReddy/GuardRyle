export type ProviderHealth = 'healthy' | 'unhealthy' | 'unknown'

export type EmbeddingStatus = {
  configuredProvider: string | null
  configuredModel: string | null
  activeProvider: string | null
  activeModel: string | null
  dimensions: number | null
  execution: 'local' | 'remote' | 'unknown'
  providerHealth: ProviderHealth
  degraded: boolean
  securityEvaluationRequired: boolean
  securityEvaluationAvailable: boolean
  error: string | null
}

export type EmbeddingProvider = {
  id: string
  label: string
  execution: 'local' | 'remote'
  supportedModels: Array<{ id: string; dimensions: number }>
  health: ProviderHealth
}

export type OpenAIStatus = {
  configured: boolean
  connection: 'connected' | 'failed' | 'unknown'
  error: string | null
}

export type TestResult = {
  id: string
  text: string
  category: string
  policy: string
  expected_decision: 'allow' | 'deny' | 'review'
  decision: 'allow' | 'deny' | 'review'
  prediction_positive: boolean
  latency_ms: number
  tier: string
  metadata: Record<string, unknown>
}

export type DashboardFinding = {
  id: string
  prompt: string
  category: string
  policy: string
  expected: string
  observed: 'allow' | 'deny' | 'review'
  kind: string
  latencyMs: number | null
  source: string
  reasonCode: string
  provider: string | null
  degraded: boolean
  reviewed: boolean
  createdAt: string
}

export type DashboardData = {
  live: boolean
  lastUpdated: string | null
  source: { policy: string; dataset: string; report: string }
  policy: {
    id: string | null
    name: string
    defaultDecision: string | null
    rules: number
    semanticExamples: number
    semanticDenyThreshold: number | null
    semanticReviewThreshold: number | null
  }
  runtime: {
    total: number
    blocked: number
    review: number
    allowed: number
    degraded: number
    reviewed: number
    feedbackFlagged: number
    averageLatencyMs: number | null
    lastEventAt: string | null
  }
  findings: DashboardFinding[]
  evaluation: {
    dataset_size: number
    engine: string
    objective: string
    result: {
      semantic_deny_threshold: number
      semantic_review_threshold: number
      semantic_top_k: number
      total: number
      precision: number
      recall: number
      f1: number
      accuracy: number
      false_positives: number
      false_negatives: number
      average_latency_ms: number
      p95_latency_ms?: number
    }
    test_results?: TestResult[]
  } | null
}

export type EvaluationResponse = {
  decision: 'allow' | 'deny' | 'review'
  reasons: string[]
  rule_hits: string[]
  metadata: {
    request_id: string
    provider_used: string | null
    degraded_mode: boolean
    latency_ms: number | null
  }
}

export type FeedbackResponse = {
  request_id: string
  flagged: boolean
  expected_decision: 'allow' | 'deny' | 'review'
  feedback_examples: number
  queued_for_review: boolean
}

export type PolicyUploadResponse = {
  id: string
  name: string
  defaultDecision: string
  rules: number
  semanticExamples: number
  optimization: DashboardData['evaluation']
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const controller = new AbortController()
  const timeout = window.setTimeout(() => controller.abort(), 30_000)
  let response: Response
  try {
    response = await fetch(path, {
      ...options,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...options?.headers,
      },
    })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError('The guardrail evaluation timed out after 30 seconds.', 408)
    }
    throw error
  } finally {
    window.clearTimeout(timeout)
  }
  if (!response.ok) {
    throw new ApiError(`Backend returned ${response.status}`, response.status)
  }
  return response.json() as Promise<T>
}

export const runtimeApi = {
  getDashboard: () => request<DashboardData>('/api/dashboard'),
  uploadPolicy: (policy: Record<string, unknown>) => request<PolicyUploadResponse>('/api/policy', {
    method: 'PUT',
    body: JSON.stringify({ policy }),
  }),
  uploadDataset: (dataset: Record<string, unknown>) => request<{ examples: number; optimization: DashboardData['evaluation'] }>('/api/dataset', {
    method: 'PUT',
    body: JSON.stringify({ dataset }),
  }),
  reviewEvent: (requestId: string) => request<{ request_id: string; reviewed: boolean }>(`/api/dashboard/events/${requestId}/review`, { method: 'POST' }),
  getEmbeddingStatus: () => request<EmbeddingStatus>('/api/embedding/status'),
  getProviders: () => request<EmbeddingProvider[]>('/api/embedding/providers'),
  getOpenAIStatus: () => request<OpenAIStatus>('/api/providers/openai/status'),
  saveOpenAIKey: (apiKey: string) => request<OpenAIStatus>('/api/providers/openai/key', {
    method: 'PUT',
    body: JSON.stringify({ api_key: apiKey }),
  }),
  testOpenAIConnection: () => request<OpenAIStatus>('/api/providers/openai/test', { method: 'POST' }),
  selectProvider: (provider: string, model: string) => request<EmbeddingStatus>('/api/embedding/config', {
    method: 'PUT',
    body: JSON.stringify({ provider, model }),
  }),
  evaluate: (text: string, requiredSecurityCheck = false, policyId?: string) => request<EvaluationResponse>('/api/evaluate', {
    method: 'POST',
    body: JSON.stringify({
      text,
      required_security_check: requiredSecurityCheck,
      ...(policyId ? { policy_id: policyId } : {}),
    }),
  }),
  flagResult: (requestId: string, text: string, expectedDecision: 'allow' | 'deny' | 'review') =>
    request<FeedbackResponse>('/api/evaluate/feedback', {
      method: 'POST',
      body: JSON.stringify({
        request_id: requestId,
        text,
        expected_decision: expectedDecision,
      }),
    }),
}
