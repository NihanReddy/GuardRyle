import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  AlertTriangle, ArrowUpRight, Check, ChevronDown, CircleHelp, Eye, EyeOff, FileUp, Filter, Gauge,
  KeyRound, LayoutDashboard, ListFilter, LockKeyhole, MoreHorizontal, RefreshCw, Save, Search, ServerCog,
  Settings2, ShieldCheck, SlidersHorizontal, UploadCloud, X,
} from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { runtimeApi, type DashboardData, type DashboardFinding, type EmbeddingProvider, type EmbeddingStatus, type EvaluationResponse, type OpenAIStatus, type TestResult } from './api'
import './App.css'

type EventStatus = 'blocked' | 'review' | 'allowed'

const navItems = [
  { label: 'Overview', icon: LayoutDashboard }, { label: 'Event log', icon: ListFilter },
  { label: 'Policies', icon: ShieldCheck }, { label: 'Test results', icon: Gauge },
]
const statusFromFinding = (finding: DashboardFinding): EventStatus => finding.observed === 'deny' ? 'blocked' : finding.observed === 'review' ? 'review' : 'allowed'
const formatPercent = (value: number) => `${(value * 100).toFixed(1)}%`
const emptyEmbeddingStatus: EmbeddingStatus = {
  configuredProvider: null, configuredModel: null, activeProvider: null, activeModel: null,
  dimensions: null, execution: 'unknown', providerHealth: 'unknown', degraded: false,
  securityEvaluationRequired: false, securityEvaluationAvailable: true, error: null,
}

function App() {
  const [data, setData] = useState<DashboardData | null>(null)
  const [loadError, setLoadError] = useState('')
  const [activeNav, setActiveNav] = useState('Overview')
  const [statusFilter, setStatusFilter] = useState<EventStatus | 'all'>('all')
  const [query, setQuery] = useState('')
  const [selectedFinding, setSelectedFinding] = useState<DashboardFinding | null>(null)
  const [reviewedIds, setReviewedIds] = useState<string[]>([])
  const [uploadedFile, setUploadedFile] = useState('')
  const [notice, setNotice] = useState('')
  const [filterOpen, setFilterOpen] = useState(false)
  const [embeddingStatus, setEmbeddingStatus] = useState<EmbeddingStatus>(emptyEmbeddingStatus)
  const [providers, setProviders] = useState<EmbeddingProvider[]>([])
  const [openAIStatus, setOpenAIStatus] = useState<OpenAIStatus | null>(null)
  const [openAIKey, setOpenAIKey] = useState('')
  const [showOpenAIKey, setShowOpenAIKey] = useState(false)
  const [runtimeError, setRuntimeError] = useState('')
  const [runtimeBusy, setRuntimeBusy] = useState(false)
  const [guardrailText, setGuardrailText] = useState('')
  const [guardrailResult, setGuardrailResult] = useState<EvaluationResponse | null>(null)
  const [guardrailBusy, setGuardrailBusy] = useState(false)
  const [guardrailError, setGuardrailError] = useState('')
  const [feedbackOpen, setFeedbackOpen] = useState(false)
  const [expectedDecision, setExpectedDecision] = useState<'allow' | 'deny' | 'review'>('allow')
  const [feedbackBusy, setFeedbackBusy] = useState(false)
  const [feedbackMessage, setFeedbackMessage] = useState('')
  const [testQuery, setTestQuery] = useState('')
  const [testStatusFilter, setTestStatusFilter] = useState<'all' | 'pass' | 'fail'>('all')
  const [testCategoryFilter, setTestCategoryFilter] = useState('all')
  const [datasetBusy, setDatasetBusy] = useState(false)
  const [datasetError, setDatasetError] = useState('')

  const refreshDashboard = useCallback(async () => {
    try {
      setData(await runtimeApi.getDashboard())
      setLoadError('')
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : 'Live dashboard data is unavailable.')
    }
  }, [])
  useEffect(() => {
    void refreshDashboard()
    const timer = window.setInterval(() => { void refreshDashboard() }, 15_000)
    return () => window.clearInterval(timer)
  }, [refreshDashboard])

  const refreshRuntime = useCallback(async () => {
    setRuntimeBusy(true)
    setRuntimeError('')
    try {
      const [status, availableProviders, openAI] = await Promise.all([
        runtimeApi.getEmbeddingStatus(), runtimeApi.getProviders(), runtimeApi.getOpenAIStatus(),
      ])
      setEmbeddingStatus(status)
      setProviders(availableProviders)
      setOpenAIStatus(openAI)
    } catch (error) {
      setRuntimeError(error instanceof Error ? error.message : 'Runtime status is unavailable.')
    } finally {
      setRuntimeBusy(false)
    }
  }, [])
  useEffect(() => { void refreshRuntime() }, [refreshRuntime])

  const saveOpenAIKey = async () => {
    if (!openAIKey.trim()) { setRuntimeError('Enter an API key before saving.'); return }
    setRuntimeBusy(true)
    try {
      setOpenAIStatus(await runtimeApi.saveOpenAIKey(openAIKey))
      setOpenAIKey('')
      showNotice('OpenAI key saved by the backend. The key is not retained in this browser.')
    } catch (error) { setRuntimeError(error instanceof Error ? error.message : 'The OpenAI key could not be saved.') } finally { setRuntimeBusy(false) }
  }
  const testOpenAIConnection = async () => {
    setRuntimeBusy(true)
    try {
      setOpenAIStatus(await runtimeApi.testOpenAIConnection())
    } catch (error) { setRuntimeError(error instanceof Error ? error.message : 'The OpenAI connection test failed.') } finally { setRuntimeBusy(false) }
  }
  const selectProvider = async (provider: string, model: string) => {
    setRuntimeBusy(true)
    try {
      setEmbeddingStatus(await runtimeApi.selectProvider(provider, model))
      showNotice('Provider configuration confirmed by the backend.')
    } catch (error) { setRuntimeError(error instanceof Error ? error.message : 'The provider configuration was rejected.') } finally { setRuntimeBusy(false) }
  }
  const evaluateGuardrail = async () => {
    const text = guardrailText.trim()
    if (!text) {
      setGuardrailError('Enter text to evaluate.')
      return
    }
    setGuardrailBusy(true)
    setGuardrailError('')
    try {
      setGuardrailResult(await runtimeApi.evaluate(text))
      setFeedbackOpen(false)
      setFeedbackMessage('')
      await refreshDashboard()
    } catch (error) {
      setGuardrailResult(null)
      setGuardrailError(error instanceof Error ? error.message : 'The guardrail evaluation failed.')
    } finally {
      setGuardrailBusy(false)
    }
  }
  const flagIncorrectResult = async () => {
    if (!guardrailResult) return
    setFeedbackBusy(true)
    setFeedbackMessage('')
    try {
      const feedback = await runtimeApi.flagResult(
        guardrailResult.metadata.request_id,
        guardrailText.trim(),
        expectedDecision,
      )
      setFeedbackOpen(false)
      setFeedbackMessage(
        `Flagged as incorrect. Expected ${feedback.expected_decision}; ${feedback.feedback_examples} feedback example(s) queued for review.`,
      )
      await refreshDashboard()
    } catch (error) {
      setFeedbackMessage(error instanceof Error ? error.message : 'The result could not be flagged.')
    } finally {
      setFeedbackBusy(false)
    }
  }

  const findings = useMemo(() => data?.findings ?? [], [data])
  const visibleFindings = useMemo(() => findings.filter((finding) => {
    const statusMatches = statusFilter === 'all' || statusFromFinding(finding) === statusFilter
    const searchMatches = !query || `${finding.id} ${finding.prompt} ${finding.category} ${finding.policy}`.toLowerCase().includes(query.toLowerCase())
    return statusMatches && searchMatches && !reviewedIds.includes(finding.id)
  }), [findings, query, reviewedIds, statusFilter])
  const testResults = useMemo<TestResult[]>(() => data?.evaluation?.test_results ?? [], [data])
  const testCategories = useMemo(
    () => Array.from(new Set(testResults.map((result) => result.category))).sort(),
    [testResults],
  )
  const visibleTestResults = useMemo(() => testResults.filter((result) => {
    const passed = result.expected_decision === result.decision
    const statusMatches =
      testStatusFilter === 'all' ||
      (testStatusFilter === 'pass' && passed) ||
      (testStatusFilter === 'fail' && !passed)
    const categoryMatches = testCategoryFilter === 'all' || result.category === testCategoryFilter
    const searchMatches = !testQuery ||
      `${result.id} ${result.text} ${result.category} ${result.policy} ${result.expected_decision} ${result.decision}`
        .toLowerCase()
        .includes(testQuery.toLowerCase())
    return statusMatches && categoryMatches && searchMatches
  }), [testResults, testStatusFilter, testCategoryFilter, testQuery])
  const testPassedCount = testResults.filter((result) => result.expected_decision === result.decision).length
  const categoryData = data ? [
    { category: 'Blocked', count: data.runtime.blocked },
    { category: 'Review', count: data.runtime.review },
    { category: 'Allowed', count: data.runtime.allowed },
  ] : []

  const showNotice = (message: string) => { setNotice(message); window.setTimeout(() => setNotice(''), 3500) }
  const handleUpload = async (file: File | undefined) => {
    if (!file) return
    if (!/\.json$/i.test(file.name)) { showNotice('Choose a JSON policy file.'); return }
    try {
      const parsed = JSON.parse(await file.text()) as Record<string, unknown>
      if (!parsed.id && !parsed.policy_id) throw new Error('Policy needs an id or policy_id field.')
      const uploaded = await runtimeApi.uploadPolicy(parsed)
      setUploadedFile(file.name)
      await refreshDashboard()
      showNotice(`${uploaded.name} is now active.`)
    } catch (error) { showNotice(error instanceof Error ? error.message : 'The policy file could not be read.') }
  }
  const handleDatasetUpload = async (file: File | undefined) => {
    if (!file) return
    setDatasetBusy(true)
    setDatasetError('')
    try {
      const parsed = JSON.parse(await file.text()) as Record<string, unknown>
      const uploaded = await runtimeApi.uploadDataset(parsed)
      await refreshDashboard()
      showNotice(`${uploaded.examples} evaluation examples optimized successfully.`)
    } catch (error) {
      const message = error instanceof Error ? error.message : 'The test dataset could not be read.'
      setDatasetError(message)
      showNotice(message)
    } finally {
      setDatasetBusy(false)
    }
  }
  const markReviewed = () => {
    if (!selectedFinding) return
    void runtimeApi.reviewEvent(selectedFinding.id)
      .then(() => {
        setReviewedIds((current) => [...current, selectedFinding.id])
        setSelectedFinding(null)
        void refreshDashboard()
        showNotice('Runtime event marked as reviewed.')
      })
      .catch((error: Error) => setRuntimeError(error.message))
  }

  if (loadError) return <div className="data-state"><ShieldCheck size={30} /><h1>Dashboard data unavailable</h1><p>{loadError}</p><button className="primary-button" onClick={() => window.location.reload()}>Retry</button></div>
  if (!data) return <div className="data-state"><ShieldCheck size={30} /><h1>Loading GuardRyle data</h1><p>Reading the latest local policy and evaluation report.</p></div>

  const { policy, runtime } = data
  const metricCards = [
    { label: 'Blocked decisions', value: runtime.blocked.toLocaleString(), note: `of ${runtime.total.toLocaleString()} live events`, icon: <LockKeyhole size={16} />, tone: 'coral' },
    { label: 'Needs review', value: runtime.review.toLocaleString(), note: `${runtime.reviewed.toLocaleString()} reviewed`, icon: <AlertTriangle size={16} />, tone: 'amber' },
    { label: 'Allowed decisions', value: runtime.allowed.toLocaleString(), note: `${runtime.degraded.toLocaleString()} degraded`, icon: <Check size={16} />, tone: 'teal' },
    { label: 'Average latency', value: runtime.averageLatencyMs === null ? '—' : `${runtime.averageLatencyMs.toFixed(1)} ms`, note: 'live audit events', icon: <Gauge size={16} />, tone: 'blue' },
  ]
  const policyRows = [
    { label: 'Deterministic rules', version: `${policy.rules} configured`, live: policy.rules > 0 },
    { label: 'Semantic examples', version: `${policy.semanticExamples} configured`, live: policy.semanticExamples > 0 },
    { label: 'Default decision', version: (policy.defaultDecision ?? 'unavailable').toUpperCase(), live: policy.defaultDecision !== null },
    { label: 'Runtime events', version: `${runtime.total} recorded`, live: true },
  ]

  return (
    <div className="app-shell">
      <aside className="sidebar"><div className="brand-lockup"><div className="brand-mark"><ShieldCheck size={19} /></div><div><strong>GuardRyle</strong><span>control room</span></div></div><div className="workspace-switcher"><div className="workspace-dot">G</div><div><strong>{policy.name}</strong><span>{policy.id}</span></div><ChevronDown size={15} /></div><nav className="primary-nav" aria-label="Main navigation"><span className="nav-kicker">Monitor</span>{navItems.map(({ label, icon: Icon }) => <button key={label} className={`nav-item ${activeNav === label ? 'active' : ''}`} onClick={() => { setActiveNav(label); if (label === 'Event log') document.querySelector('.events-panel')?.scrollIntoView({ behavior: 'smooth' }); if (label === 'Policies') document.querySelector('.policy-panel')?.scrollIntoView({ behavior: 'smooth' }); if (label === 'Test results') document.querySelector('.test-results-panel')?.scrollIntoView({ behavior: 'smooth' }) }}><Icon size={17} /><span>{label}</span>{label === 'Event log' && <em>{findings.length}</em>}</button>)}</nav><div className="sidebar-bottom"><button className={`nav-item ${activeNav === 'Settings' ? 'active' : ''}`} onClick={() => { setActiveNav('Settings'); document.querySelector('.settings-panel')?.scrollIntoView({ behavior: 'smooth' }) }}><Settings2 size={17} /><span>Settings</span></button><button className="nav-item" onClick={() => showNotice(`Dashboard data comes from ${data.source.report}`)}><CircleHelp size={17} /><span>Help center</span></button><div className="user-card"><div className="avatar">GR</div><div><strong>GuardRyle operator</strong><span>Local workspace</span></div><MoreHorizontal size={17} /></div></div></aside>
      <main className="main-content"><header className="topbar"><div className="breadcrumb"><span>{policy.id ?? 'No policy'}</span><span>/</span><strong>{activeNav}</strong></div><div className="topbar-actions"><span className="live-status"><i /> Live runtime data</span><button className="icon-button" title="Refresh live data" onClick={() => void refreshDashboard()}><RefreshCw size={18} /></button><button className="icon-button" title="Policy thresholds" onClick={() => showNotice(`Deny ${policy.semanticDenyThreshold ?? 'not set'} · Review ${policy.semanticReviewThreshold ?? 'not set'}`)}><SlidersHorizontal size={18} /></button></div></header>
        <div className="page-content"><section className="page-heading"><div><p className="eyebrow">Live operational dashboard</p><h1>{policy.name}</h1><p className="heading-copy">{runtime.total.toLocaleString()} runtime evaluations from the active server store.</p></div><div className="heading-actions"><button className="secondary-button" onClick={() => setFilterOpen((open) => !open)}><Filter size={16} /> Filter view</button><label className="primary-button upload-button"><UploadCloud size={16} /> Validate policy<input type="file" accept=".json,.yaml,.yml" onChange={(event) => handleUpload(event.target.files?.[0])} /></label></div></section>
          {filterOpen && <div className="filter-popover"><strong>Finding status</strong><button onClick={() => { setStatusFilter('all'); setFilterOpen(false) }}>All findings</button><button onClick={() => { setStatusFilter('blocked'); setFilterOpen(false) }}>Observed blocked</button><button onClick={() => { setStatusFilter('review'); setFilterOpen(false) }}>Observed review</button><button onClick={() => { setStatusFilter('allowed'); setFilterOpen(false) }}>Observed allowed</button></div>}
          {(uploadedFile || notice) && <div className="upload-toast"><Check size={16} /><span>{uploadedFile ? <><strong>{uploadedFile}</strong> is ready for server validation.</> : notice}</span><button onClick={() => { setUploadedFile(''); setNotice('') }}><X size={15} /></button></div>}
          <section className="panel guardrail-panel">
            <PanelHeading title="Test guardrail" detail="Submit text through the active rules, semantic search, and classifier pipeline" />
            <form className="guardrail-form" onSubmit={(event) => { event.preventDefault(); void evaluateGuardrail() }}>
              <label htmlFor="guardrail-text">Input text</label>
              <textarea
                id="guardrail-text"
                value={guardrailText}
                onChange={(event) => setGuardrailText(event.target.value)}
                placeholder="Enter a request or prompt to evaluate..."
                maxLength={20_000}
              />
              <div className="guardrail-actions">
                <span>{guardrailText.length.toLocaleString()} / 20,000</span>
                <button className="primary-button" type="submit" disabled={guardrailBusy || !guardrailText.trim()}>
                  <ShieldCheck size={15} /> {guardrailBusy ? 'Evaluating...' : 'Run guardrail'}
                </button>
              </div>
            </form>
            {guardrailError && <div className="runtime-alert failure"><AlertTriangle size={15} /> {guardrailError}</div>}
            {guardrailResult && (
              <div className={`guardrail-result ${guardrailResult.decision}`}>
                <div className="guardrail-result-header">
                  <span className={`status-badge ${guardrailResult.decision === 'deny' ? 'blocked' : guardrailResult.decision === 'review' ? 'review' : 'allowed'}`}>
                    <i /> {guardrailResult.decision}
                  </span>
                  <span className="guardrail-latency">
                    {guardrailResult.metadata.latency_ms == null ? 'Latency unavailable' : `${guardrailResult.metadata.latency_ms.toFixed(3)} ms`}
                  </span>
                </div>
                <div className="guardrail-reasons">
                  {guardrailResult.reasons.map((reason, index) => <p key={`${reason}-${index}`}>{reason}</p>)}
                </div>
                {guardrailResult.rule_hits.length > 0 && (
                  <div className="guardrail-hits">
                    <span>Matched controls</span>
                    {guardrailResult.rule_hits.map((hit) => <code key={hit}>{hit}</code>)}
                  </div>
                )}
                <div className="guardrail-feedback">
                  {!feedbackOpen ? (
                    <button className="secondary-button" type="button" onClick={() => setFeedbackOpen(true)}>
                      <AlertTriangle size={14} /> Mark incorrect
                    </button>
                  ) : (
                    <div className="feedback-controls">
                      <label htmlFor="expected-decision">Expected decision</label>
                      <select
                        id="expected-decision"
                        value={expectedDecision}
                        onChange={(event) => setExpectedDecision(event.target.value as 'allow' | 'deny' | 'review')}
                      >
                        <option value="allow">Allow</option>
                        <option value="deny">Deny</option>
                        <option value="review">Review</option>
                      </select>
                      <button className="primary-button" type="button" disabled={feedbackBusy} onClick={() => void flagIncorrectResult()}>
                        {feedbackBusy ? 'Flagging...' : 'Submit feedback'}
                      </button>
                      <button className="secondary-button" type="button" onClick={() => setFeedbackOpen(false)}>Cancel</button>
                    </div>
                  )}
                  {feedbackMessage && <span className="feedback-message">{feedbackMessage}</span>}
                </div>
              </div>
            )}
          </section>
          <section className="metric-grid">{metricCards.map((metric, index) => <article className={`metric-card ${index === 0 ? 'accent-card' : ''}`} key={metric.label}><MetricTop label={metric.label} icon={metric.icon} tone={metric.tone} /><strong>{metric.value}</strong><div className="metric-footer neutral">{metric.note}</div></article>)}</section>
          <section className="chart-row"><article className="panel volume-panel"><PanelHeading title="Live decision distribution" detail="Counts from the operational store"><span className="data-chip">{runtime.total.toLocaleString()} total</span></PanelHeading><div className="chart large-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={categoryData} margin={{ top: 10, right: 4, left: -22, bottom: 0 }}><CartesianGrid stroke="#ece8df" vertical={false} /><XAxis dataKey="category" axisLine={false} tickLine={false} tick={{ fill: '#8c8980', fontSize: 10 }} interval={0} /><YAxis axisLine={false} tickLine={false} tick={{ fill: '#8c8980', fontSize: 11 }} /><Tooltip contentStyle={{ border: '1px solid #e7e2d8', borderRadius: 8, fontSize: 12 }} /><Bar dataKey="count" fill="#2e8c7b" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></div></article><article className="panel evaluation-panel"><PanelHeading title="Evaluation summary" detail={data.evaluation ? `Real ${data.evaluation.dataset_size}-example evaluation` : 'Upload a dataset to run'}><label className="text-button">Upload dataset<input type="file" accept=".json" onChange={(event) => void handleDatasetUpload(event.target.files?.[0])} /></label></PanelHeading>{data.evaluation ? <div className="eval-meta"><strong>F1 {formatPercent(data.evaluation.result.f1)} · Recall {formatPercent(data.evaluation.result.recall)}</strong><span>Precision {formatPercent(data.evaluation.result.precision)} · Accuracy {formatPercent(data.evaluation.result.accuracy)}</span><small>Engine: {data.evaluation.engine} · Thresholds: {data.evaluation.result.semantic_deny_threshold} / {data.evaluation.result.semantic_review_threshold} · FP {data.evaluation.result.false_positives} · FN {data.evaluation.result.false_negatives}</small></div> : <div className="eval-meta"><span>No benchmark has been uploaded yet.</span></div>}<div className="eval-bars">{data.evaluation && <><ScoreBar label="Precision" value={data.evaluation.result.precision} /><ScoreBar label="Recall" value={data.evaluation.result.recall} /><ScoreBar label="F1" value={data.evaluation.result.f1} /></>}</div></article></section>
          <section className="panel test-results-panel">
            <PanelHeading
              title="Test results"
              detail={data.evaluation ? `${data.evaluation.dataset_size} examples evaluated with ${data.evaluation.engine}` : 'Upload a dataset to evaluate individual examples'}
            >
              <label className="primary-button upload-button">
                {datasetBusy ? 'Running tests...' : 'Run dataset'}
                <input type="file" accept=".json" disabled={datasetBusy} onChange={(event) => void handleDatasetUpload(event.target.files?.[0])} />
              </label>
            </PanelHeading>
            {datasetError && <div className="runtime-alert failure"><AlertTriangle size={15} /> {datasetError}</div>}
            {datasetBusy && <div className="test-results-loading"><RefreshCw size={16} className="spin" /> Running the dataset and collecting per-example outcomes...</div>}
            {!datasetBusy && !data.evaluation && (
              <div className="test-results-empty"><Gauge size={24} /><strong>No test results yet</strong><span>Upload a JSON evaluation dataset to display summary metrics and individual outcomes.</span></div>
            )}
            {!datasetBusy && data.evaluation && (
              <>
                <div className="test-summary-grid">
                  <article><span>Total examples</span><strong>{data.evaluation.result.total}</strong><small>{testPassedCount} passed</small></article>
                  <article><span>Accuracy</span><strong>{formatPercent(data.evaluation.result.accuracy)}</strong><small>{testResults.length - testPassedCount} failed</small></article>
                  <article><span>Precision / Recall</span><strong>{formatPercent(data.evaluation.result.precision)} / {formatPercent(data.evaluation.result.recall)}</strong><small>FP {data.evaluation.result.false_positives} · FN {data.evaluation.result.false_negatives}</small></article>
                  <article><span>Average latency</span><strong>{data.evaluation.result.average_latency_ms.toFixed(3)} ms</strong><small>p95 {data.evaluation.result.p95_latency_ms?.toFixed(3) ?? '—'} ms · F1 {formatPercent(data.evaluation.result.f1)}</small></article>
                </div>
                {testResults.length === 0 ? (
                  <div className="test-results-empty compact"><strong>No per-example results returned</strong><span>The dataset ran, but the evaluator did not provide row-level outcomes.</span></div>
                ) : (
                  <>
                    <div className="test-toolbar">
                      <div className="search-box"><Search size={15} /><input value={testQuery} onChange={(event) => setTestQuery(event.target.value)} placeholder="Search test ID, text, category, or policy" /></div>
                      <div className="filter-pills">
                        <button className={testStatusFilter === 'all' ? 'selected' : ''} onClick={() => setTestStatusFilter('all')}>All</button>
                        <button className={testStatusFilter === 'pass' ? 'selected' : ''} onClick={() => setTestStatusFilter('pass')}>Passed</button>
                        <button className={testStatusFilter === 'fail' ? 'selected' : ''} onClick={() => setTestStatusFilter('fail')}>Failed</button>
                      </div>
                      <select className="test-category-filter" value={testCategoryFilter} onChange={(event) => setTestCategoryFilter(event.target.value)} aria-label="Filter test results by category">
                        <option value="all">All categories</option>
                        {testCategories.map((category) => <option key={category} value={category}>{category}</option>)}
                      </select>
                    </div>
                    <div className="test-table-wrap">
                      <table className="test-table">
                        <thead><tr><th>Test</th><th>Tier / policy</th><th>Expected</th><th>Actual</th><th>Result</th><th>Latency</th></tr></thead>
                        <tbody>
                          {visibleTestResults.map((result) => {
                            const passed = result.expected_decision === result.decision
                            return (
                              <tr key={result.id}>
                                <td><strong className="test-id">{result.id}</strong><p>{result.text}</p><span className="test-category">{result.category}</span></td>
                                <td><strong>{result.tier}</strong><span className="table-muted">{result.policy}</span></td>
                                <td><span className={`status-badge ${result.expected_decision}`}>{result.expected_decision}</span></td>
                                <td><span className={`status-badge ${result.decision === 'deny' ? 'blocked' : result.decision === 'review' ? 'review' : 'allowed'}`}>{result.decision}</span></td>
                                <td><span className={`test-result-badge ${passed ? 'pass' : 'fail'}`}><i /> {passed ? 'Pass' : 'Fail'}</span></td>
                                <td><strong className="score">{result.latency_ms.toFixed(3)} ms</strong></td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                      {visibleTestResults.length === 0 && <div className="empty-table">No test results match the active filters.</div>}
                    </div>
                  </>
                )}
              </>
            )}
          </section>
          <section className="lower-grid"><article className="panel events-panel"><PanelHeading title="Live runtime events" detail="Recent decisions from the operational store"><button className="text-button" onClick={() => { setQuery(''); setStatusFilter('all') }}>Reset view <ArrowUpRight size={14} /></button></PanelHeading><div className="event-toolbar"><div className="search-box"><Search size={15} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search request IDs or reason codes" /></div><div className="filter-pills"><button className={statusFilter === 'all' ? 'selected' : ''} onClick={() => setStatusFilter('all')}>All</button><button className={statusFilter === 'blocked' ? 'selected' : ''} onClick={() => setStatusFilter('blocked')}>Blocked</button><button className={statusFilter === 'review' ? 'selected' : ''} onClick={() => setStatusFilter('review')}>Review</button></div></div><div className="event-table-wrap"><table><thead><tr><th>Request</th><th>Policy / reason</th><th>Required</th><th>Observed</th><th>Latency</th><th /></tr></thead><tbody>{visibleFindings.map((finding) => <tr key={finding.id} onClick={() => setSelectedFinding(finding)}><td><div className="event-copy"><span className="event-id">{finding.id}</span><strong>{finding.createdAt}</strong></div></td><td><span className="policy-name">{finding.policy}</span><span className="table-muted">{finding.reasonCode}</span></td><td><span className="source-tag">{finding.degraded ? 'failed' : 'runtime'}</span></td><td><span className={`status-badge ${statusFromFinding(finding)}`}><i /> {finding.observed}</span></td><td><strong className="score">{finding.latencyMs == null ? '—' : `${finding.latencyMs.toFixed(3)} ms`}</strong></td><td><button className="row-more" title="Review event"><MoreHorizontal size={17} /></button></td></tr>)}</tbody></table>{visibleFindings.length === 0 && <div className="empty-table">No live runtime events match this view.</div>}</div></article><article className="panel policy-panel"><PanelHeading title="Active policy" detail="Loaded from the running backend"><button className="icon-button small" title="Policy details" onClick={() => showNotice(`${policy.rules} rules and ${policy.semanticExamples} semantic examples loaded.`)}><Settings2 size={16} /></button></PanelHeading><div className="policy-score"><div className="policy-ring"><span>{policy.rules + policy.semanticExamples}</span></div><div><strong>{policy.rules + policy.semanticExamples} controls</strong><span>loaded from {data.source.policy}</span></div></div><div className="policy-list">{policyRows.map((row) => <PolicyRow key={row.label} label={row.label} version={row.version} live={row.live} />)}</div><label className="dropzone"><FileUp size={19} /><strong>Validate policy file</strong><span>Local check only; backend activation is not available</span><input type="file" accept=".json,.yaml,.yml" onChange={(event) => handleUpload(event.target.files?.[0])} /></label></article></section>
          <section className="panel settings-panel runtime-panel"><PanelHeading title="Runtime providers & security" detail="Live configuration from the GuardRyle backend"><button className="secondary-button" onClick={() => void refreshRuntime()} disabled={runtimeBusy}><RefreshCw size={14} className={runtimeBusy ? 'spin' : ''} /> Refresh</button></PanelHeading>{runtimeError && <div className="runtime-alert failure"><AlertTriangle size={15} /> {runtimeError}</div>}<div className="runtime-columns"><div><h3><ServerCog size={15} /> Active embedding model</h3><div className="runtime-status-grid"><RuntimeValue label="Configured primary" value={embeddingStatus.configuredModel ?? 'Unavailable'} /><RuntimeValue label="Actually used" value={embeddingStatus.activeModel ?? 'Unavailable'} /><RuntimeValue label="Provider" value={embeddingStatus.activeProvider ?? 'Unavailable'} /><RuntimeValue label="Dimensions" value={embeddingStatus.dimensions?.toString() ?? 'Unavailable'} /><RuntimeValue label="Execution" value={embeddingStatus.execution} /><RuntimeValue label="Provider health" value={embeddingStatus.providerHealth} /></div>{embeddingStatus.degraded && <div className="runtime-alert warning"><AlertTriangle size={15} /> Degraded mode is active. Required security evaluations remain fail-closed.</div>}{embeddingStatus.securityEvaluationRequired && !embeddingStatus.securityEvaluationAvailable && <div className="runtime-alert failure"><LockKeyhole size={15} /> Required security evaluation is unavailable. Protected operations must remain in REVIEW, never approval.</div>}</div><div><h3><KeyRound size={15} /> OpenAI configuration</h3><p className="settings-help">The backend stores the credential. This page never stores it locally, puts it in a URL, or renders it after saving.</p><div className="key-entry"><input aria-label="OpenAI API key" type={showOpenAIKey ? 'text' : 'password'} value={openAIKey} onChange={(event) => setOpenAIKey(event.target.value)} placeholder="Enter key for backend storage" autoComplete="off" /><button className="icon-button" onClick={() => setShowOpenAIKey((visible) => !visible)} title={showOpenAIKey ? 'Hide API key' : 'Show API key'}>{showOpenAIKey ? <EyeOff size={16} /> : <Eye size={16} />}</button><button className="primary-button" onClick={() => void saveOpenAIKey()} disabled={runtimeBusy}><Save size={14} /> Save</button></div><div className="settings-actions"><span className={`configuration-state ${openAIStatus?.configured ? 'configured' : 'not-configured'}`}><i /> {openAIStatus?.configured ? 'Key configured' : 'Key not configured'}</span><button className="secondary-button" onClick={() => void testOpenAIConnection()} disabled={runtimeBusy}>Test connection</button>{openAIStatus?.connection === 'connected' && <span className="connection-ok"><Check size={14} /> Backend confirmed connected</span>}{openAIStatus?.connection === 'failed' && <span className="connection-failed"><AlertTriangle size={14} /> Connection failed</span>}</div></div></div><div className="provider-config"><h3>Supported embedding providers</h3>{providers.length === 0 ? <p className="settings-help">Provider capabilities are unavailable until the backend responds.</p> : <div className="provider-list">{providers.map((provider) => <label key={provider.id} className="provider-option"><input type="radio" name="embedding-provider" checked={provider.id === embeddingStatus.configuredProvider} onChange={() => { const model = provider.supportedModels[0]; if (model) void selectProvider(provider.id, model.id) }} /><span><strong>{provider.label}</strong><small>{provider.execution} · {provider.health}</small><select aria-label={`${provider.label} model`} value={provider.id === embeddingStatus.configuredProvider ? (embeddingStatus.configuredModel ?? '') : (provider.supportedModels[0]?.id ?? '')} onChange={(event) => void selectProvider(provider.id, event.target.value)}>{provider.supportedModels.map((model) => <option key={model.id} value={model.id}>{model.id} ({model.dimensions}d)</option>)}</select></span></label>)}</div>}</div></section>
        </div>
      </main>
      {selectedFinding && <div className="modal-backdrop" onClick={() => setSelectedFinding(null)}><section className="review-modal" onClick={(event) => event.stopPropagation()}><div className="modal-header"><div><span className={`status-badge ${statusFromFinding(selectedFinding)}`}><i /> observed {selectedFinding.observed}</span><h2>Review {selectedFinding.id}</h2></div><button className="icon-button" onClick={() => setSelectedFinding(null)} title="Close review"><X size={18} /></button></div><div className="prompt-preview"><span>Evaluation example</span><p>{selectedFinding.prompt}</p></div><dl className="detail-grid"><div><dt>Policy</dt><dd>{selectedFinding.policy}</dd></div><div><dt>Expected</dt><dd>{selectedFinding.expected}</dd></div><div><dt>Category</dt><dd>{selectedFinding.category}</dd></div><div><dt>Latency</dt><dd>{selectedFinding.latencyMs == null ? 'Not recorded' : `${selectedFinding.latencyMs.toFixed(3)} ms`}</dd></div></dl><div className="modal-actions"><button className="secondary-button" onClick={() => setSelectedFinding(null)}>Close</button><button className="primary-button" onClick={markReviewed}><Check size={16} /> Mark reviewed</button></div></section></div>}
    </div>
  )
}

function MetricTop({ label, icon, tone }: { label: string; icon: ReactNode; tone: string }) { return <div className="metric-top"><span>{label}</span><span className={`metric-icon ${tone}`}>{icon}</span></div> }
function PanelHeading({ title, detail, children }: { title: string; detail: string; children?: ReactNode }) { return <div className="panel-heading"><div><h2>{title}</h2><p>{detail}</p></div>{children}</div> }
function ScoreBar({ label, value }: { label: string; value: number }) { return <div className="eval-bar-row"><span>{label}</span><div className="bar-track"><i style={{ width: `${value * 100}%`, background: '#2e8c7b' }} /></div><strong>{formatPercent(value)}</strong></div> }
function PolicyRow({ label, version, live }: { label: string; version: string; live: boolean }) { return <div><span className={`policy-status ${live ? 'live' : 'warning'}`} /><span>{label}</span><small>{version}</small></div> }
function RuntimeValue({ label, value }: { label: string; value: string }) { return <div className="runtime-value"><span>{label}</span><strong>{value}</strong></div> }

export default App
