import React, { useEffect, useState } from 'react'
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'

const PAGES = [
  { id: 'dashboard', label: '1. Dashboard' },
  { id: 'scanner', label: '2. APK Scanner' },
  { id: 'importance', label: '3. Feature Importance' },
  { id: 'privacy', label: '4. Privacy Allocation' },
  { id: 'research', label: '5. Model Evaluation' },
  { id: 'history', label: '6. Scan History' },
]

const EPSILONS = [1, 2, 4, 8, 16]
const STRATEGIES = ['uniform', 'importance', 'inverse']
const CLASSIFIERS = [
  { value: 'XGBoost', label: 'XGBoost' },
  { value: 'RandomForest', label: 'Random Forest' },
  { value: 'ANN', label: 'ANN (MLP Neural Net)' },
]

export default function App() {
  const [page, setPage] = useState('dashboard')

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          LDP Malware Guard
          <span>Importance-Guided Privacy Allocation</span>
        </div>
        {PAGES.map((p) => (
          <button
            key={p.id}
            className={`nav-btn ${page === p.id ? 'active' : ''}`}
            onClick={() => setPage(p.id)}
          >
            {p.label}
          </button>
        ))}
      </aside>
      <main className="main">
        {page === 'dashboard' && <DashboardPage />}
        {page === 'scanner' && <ScannerPage />}
        {page === 'importance' && <ImportancePage />}
        {page === 'privacy' && <PrivacyPage />}
        {page === 'research' && <ResearchPage />}
        {page === 'history' && <HistoryPage />}
      </main>
    </div>
  )
}

function DashboardPage() {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    fetch('/api/dashboard/summary')
      .then((r) => (r.ok ? r.json() : Promise.reject(r.statusText)))
      .then(setData)
      .catch((e) => setError(`Failed to load summary: ${e}`))
  }, [])

  if (error) return <div className="alert-error">{error}</div>
  if (!data) return <div className="card">Loading dashboard...</div>

  const cleanBest = data.clean_baseline?.XGBoost || data.clean_baseline?.RandomForest || {}

  return (
    <div>
      <h1>Importance-Guided LDP Android Malware Detection</h1>
      <p className="subtitle">
        Static APK analysis with local feature-wise Binary Randomized Response before server inference.
      </p>

      <div className="grid-4">
        <div className="card">
          <div className="stat-label">Total Apps Scanned</div>
          <div className="stat-value">{data.counts.total_scans}</div>
        </div>
        <div className="card">
          <div className="stat-label">Malware Detected</div>
          <div className="stat-value" style={{ color: 'var(--danger)' }}>
            {data.counts.malware_count}
          </div>
        </div>
        <div className="card">
          <div className="stat-label">Benign Detected</div>
          <div className="stat-value" style={{ color: 'var(--success)' }}>
            {data.counts.benign_count}
          </div>
        </div>
        <div className="card">
          <div className="stat-label">Clean XGBoost F1 / PR-AUC</div>
          <div className="stat-value" style={{ fontSize: '1.35rem' }}>
            {((cleanBest.f1 || 0) * 100).toFixed(1)}% / {((cleanBest.pr_auc || 0) * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      <div className="card">
        <h3>Drebin-215 Dataset Composition</h3>
        <p className="subtitle" style={{ marginBottom: '0.75rem' }}>
          Clean deduplicated records: {data.dataset_stats.clean_rows} ({data.dataset_stats.n_malware} malware,{' '}
          {data.dataset_stats.n_benign} benign; {data.dataset_stats.duplicates_removed} duplicates removed).
        </p>
      </div>

      <div className="card">
        <h3>Recent Scans</h3>
        {data.recent_scans.length === 0 ? (
          <p className="subtitle">No scans recorded yet. Use the APK Scanner to analyse an application.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Date (UTC)</th>
                <th>App Identifier</th>
                <th>Prediction</th>
                <th>Strategy</th>
                <th>Epsilon</th>
              </tr>
            </thead>
            <tbody>
              {data.recent_scans.map((s) => (
                <tr key={s.id}>
                  <td>{new Date(s.scan_date).toLocaleString()}</td>
                  <td>{s.app_identifier}</td>
                  <td>
                    <span className={`badge ${s.predicted_class === 'MALWARE' ? 'badge-malware' : 'badge-benign'}`}>
                      {s.predicted_class}
                    </span>
                  </td>
                  <td>{s.privacy_method}</td>
                  <td>{s.epsilon}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}

function ScannerPage() {
  const [file, setFile] = useState(null)
  const [epsilon, setEpsilon] = useState(4)
  const [strategy, setStrategy] = useState('importance')
  const [classifier, setClassifier] = useState('XGBoost')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  const handleScan = async (e) => {
    e.preventDefault()
    if (!file) {
      setError('Please select an .apk file first.')
      return
    }
    setError('')
    setResult(null)
    setLoading(true)

    const formData = new FormData()
    formData.append('file', file)
    formData.append('epsilon', epsilon)
    formData.append('strategy', strategy)
    formData.append('classifier', classifier)

    try {
      const res = await fetch('/api/scan', { method: 'POST', body: formData })
      const body = await res.json()
      if (!res.ok) {
        setError(body.detail || 'Scan failed.')
      } else {
        setResult(body)
      }
    } catch (err) {
      setError(`Network error: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h1>APK Static Scanner (LDP-Protected)</h1>
      <p className="subtitle">
        Safely extracts static features via Androguard (never executes APKs) and applies local Binary Randomized
        Response before server classification.
      </p>

      <div className="card">
        <form onSubmit={handleScan}>
          <div className="form-row">
            <div className="form-group">
              <label>Android APK File (.apk)</label>
              <input type="file" accept=".apk" onChange={(e) => setFile(e.target.files?.[0] || null)} />
            </div>
            <div className="form-group">
              <label>Classifier Model</label>
              <select value={classifier} onChange={(e) => setClassifier(e.target.value)}>
                {CLASSIFIERS.map((c) => (
                  <option key={c.value} value={c.value}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="form-group">
              <label>Privacy Budget (Epsilon)</label>
              <select value={epsilon} onChange={(e) => setEpsilon(Number(e.target.value))}>
                {EPSILONS.map((eps) => (
                  <option key={eps} value={eps}>
                    ε = {eps}
                  </option>
                ))}
              </select>
            </div>
            <div className="form-group">
              <label>Allocation Strategy</label>
              <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                {STRATEGIES.map((st) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>
            </div>
            <button className="btn" type="submit" disabled={loading}>
              {loading ? 'Analyzing...' : 'Scan APK'}
            </button>
          </div>
        </form>
      </div>

      {error && <div className="alert-error">{error}</div>}

      {result && (
        <div className="card">
          <h3>
            Prediction:{' '}
            <span className={`badge ${result.predicted_class === 'MALWARE' ? 'badge-malware' : 'badge-benign'}`}>
              {result.predicted_class}
            </span>
          </h3>
          <p style={{ marginTop: '0.5rem' }}>
            <strong>App:</strong> {result.app_identifier} | <strong>SHA-256:</strong>{' '}
            <code>{result.sha256.slice(0, 16)}...</code>
          </p>
          <p style={{ marginTop: '0.35rem' }}>
            <strong>Model:</strong> {result.classifier} | <strong>Malware Probability:</strong>{' '}
            {(result.malware_probability * 100).toFixed(2)}% (Calibrated Threshold:{' '}
            {(result.decision_threshold * 100).toFixed(1)}%)
          </p>
          <div className="alert-info" style={{ marginTop: '0.75rem' }}>
            {result.probability_disclaimer}
          </div>
          <p>
            <strong>Privacy Settings:</strong> {result.privacy_settings.strategy} (ε ={' '}
            {result.privacy_settings.epsilon_total}, composition verified:{' '}
            {String(result.privacy_settings.composition_verified)})
          </p>
          <p style={{ marginTop: '0.5rem' }}>
            <strong>Matched Schema Features ({result.extraction_summary.matched_features_count}):</strong>
          </p>
          <div className="feature-pills">
            {result.extraction_summary.matched_features.map((f) => (
              <span key={f} className="pill">
                {f}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function ImportancePage() {
  const [data, setData] = useState(null)

  useEffect(() => {
    fetch('/api/features/importance')
      .then((r) => r.json())
      .then(setData)
  }, [])

  if (!data) return <div className="card">Loading feature importance...</div>

  const top15 = data.ranking_records.slice(0, 15)

  return (
    <div>
      <h1>Permutation Feature Importance</h1>
      <p className="subtitle">
        Computed on the validation set using Random Forest (F1 drop under feature permutation) to prevent test
        leakage. Top {data.top_k} features are normalized to sum to 1.0.
      </p>

      <div className="card" style={{ height: 460 }}>
        <h3>Top 15 Features by Normalized Importance</h3>
        <ResponsiveContainer width="100%" height="90%">
          <BarChart data={top15} layout="vertical" margin={{ left: 140, right: 20, top: 10, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#263248" />
            <XAxis type="number" stroke="#94a3b8" />
            <YAxis type="category" dataKey="feature" stroke="#94a3b8" width={135} tick={{ fontSize: 11 }} />
            <Tooltip contentStyle={{ background: '#111827', border: '1px solid #263248' }} />
            <Bar dataKey="normalized_importance" fill="#38bdf8" name="Normalized Importance" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="card">
        <h3>Selected Top {data.top_k} Features</h3>
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Feature</th>
              <th>Normalized Importance</th>
              <th>Permutation Mean</th>
              <th>Impurity Importance</th>
            </tr>
          </thead>
          <tbody>
            {data.ranking_records.map((r) => (
              <tr key={r.feature}>
                <td>{r.rank}</td>
                <td>
                  <code>{r.feature}</code>
                </td>
                <td>{r.normalized_importance.toFixed(4)}</td>
                <td>{r.permutation_importance.toFixed(4)}</td>
                <td>{r.impurity_importance.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function PrivacyPage() {
  const [epsilon, setEpsilon] = useState(4)
  const [strategy, setStrategy] = useState('importance')
  const [data, setData] = useState(null)

  useEffect(() => {
    fetch(`/api/privacy/allocation?epsilon=${epsilon}&strategy=${strategy}`)
      .then((r) => r.json())
      .then(setData)
  }, [epsilon, strategy])

  if (!data) return <div className="card">Loading privacy allocation...</div>

  const current = data.allocations[strategy]
  const chartData = current.per_feature.slice(0, 15)

  return (
    <div>
      <h1>Privacy Budget Allocation (Sequential Composition)</h1>
      <p className="subtitle">
        Compare how total privacy budget ε is distributed across features under Uniform, Importance-Guided, and
        Inverse allocation.
      </p>

      <div className="card">
        <div className="form-row">
          <div className="form-group">
            <label>Total Epsilon (ε)</label>
            <select value={epsilon} onChange={(e) => setEpsilon(Number(e.target.value))}>
              {EPSILONS.map((eps) => (
                <option key={eps} value={eps}>
                  ε = {eps}
                </option>
              ))}
            </select>
          </div>
          <div className="form-group">
            <label>Allocation Strategy</label>
            <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
              {STRATEGIES.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </div>
          <div style={{ marginLeft: 'auto' }}>
            <span className="badge badge-info">
              Sum(ε_i) = {current.sum_epsilon.toFixed(6)} | Composition Valid: {String(current.composition_valid)}
            </span>
          </div>
        </div>
      </div>

      <div className="card" style={{ height: 420 }}>
        <h3>Per-Feature Epsilon (Top 15 Features)</h3>
        <ResponsiveContainer width="100%" height="90%">
          <BarChart data={chartData} margin={{ bottom: 60 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#263248" />
            <XAxis dataKey="feature" stroke="#94a3b8" angle={-35} textAnchor="end" interval={0} tick={{ fontSize: 10 }} />
            <YAxis stroke="#94a3b8" />
            <Tooltip contentStyle={{ background: '#111827', border: '1px solid #263248' }} />
            <Bar dataKey="epsilon_i" fill="#818cf8" name="Feature ε_i" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

function ResearchPage() {
  const [data, setData] = useState(null)
  const [clfFilter, setClfFilter] = useState('XGBoost')

  useEffect(() => {
    fetch('/api/models/metrics')
      .then((r) => r.json())
      .then(setData)
  }, [])

  if (!data) return <div className="card">Loading experimental results...</div>

  const filtered = data.ldp_results.filter((r) => r.classifier === clfFilter)
  const cleanInfo = data.clean_baseline?.[clfFilter] || { f1: 0, pr_auc: 0 }
  const chartData = EPSILONS.map((eps) => {
    const row = { epsilon: eps }
    STRATEGIES.forEach((st) => {
      const match = filtered.find((r) => r.epsilon === eps && r.strategy === st)
      if (match) {
        row[`${st}_f1`] = Number(match.f1_mean.toFixed(4))
        row[`${st}_prauc`] = Number(match.pr_auc_mean.toFixed(4))
      }
    })
    return row
  })

  return (
    <div>
      <h1>Model Evaluation & Privacy-Utility Trade-off</h1>
      <p className="subtitle">
        Stratified 60/20/20 split on Drebin-215 ({data.dataset_stats.clean_rows} apps, 40 features, 3 seeds).
        Models use anti-overfitting regularization and validation-calibrated decision thresholds.
      </p>

      <div className="card">
        <div className="form-row">
          <div className="form-group">
            <label>Classifier</label>
            <select value={clfFilter} onChange={(e) => setClfFilter(e.target.value)}>
              {CLASSIFIERS.map((c) => (
                <option key={c.value} value={c.value}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>
          <div style={{ marginLeft: 'auto' }}>
            <span className="badge badge-info">
              Clean Baseline F1: {(cleanInfo.f1 * 100).toFixed(2)}% | PR-AUC:{' '}
              {(cleanInfo.pr_auc * 100).toFixed(2)}%
            </span>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card" style={{ height: 340 }}>
          <h3>Epsilon vs. F1-Score ({clfFilter})</h3>
          <ResponsiveContainer width="100%" height="88%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#263248" />
              <XAxis dataKey="epsilon" stroke="#94a3b8" />
              <YAxis domain={[0.2, 1]} stroke="#94a3b8" />
              <Tooltip contentStyle={{ background: '#111827', border: '1px solid #263248' }} />
              <Legend />
              <Line type="monotone" dataKey="importance_f1" stroke="#38bdf8" name="Importance-Guided" strokeWidth={2} />
              <Line type="monotone" dataKey="uniform_f1" stroke="#f59e0b" name="Uniform" strokeWidth={2} />
              <Line type="monotone" dataKey="inverse_f1" stroke="#f43f5e" name="Inverse" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="card" style={{ height: 340 }}>
          <h3>Epsilon vs. PR-AUC ({clfFilter})</h3>
          <ResponsiveContainer width="100%" height="88%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#263248" />
              <XAxis dataKey="epsilon" stroke="#94a3b8" />
              <YAxis domain={[0.2, 1]} stroke="#94a3b8" />
              <Tooltip contentStyle={{ background: '#111827', border: '1px solid #263248' }} />
              <Legend />
              <Line type="monotone" dataKey="importance_prauc" stroke="#38bdf8" name="Importance-Guided" strokeWidth={2} />
              <Line type="monotone" dataKey="uniform_prauc" stroke="#f59e0b" name="Uniform" strokeWidth={2} />
              <Line type="monotone" dataKey="inverse_prauc" stroke="#f43f5e" name="Inverse" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card">
        <h3>Detailed Metrics ({clfFilter})</h3>
        <table>
          <thead>
            <tr>
              <th>Epsilon</th>
              <th>Strategy</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1 (mean ± std)</th>
              <th>PR-AUC</th>
              <th>FPR / FNR</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((r) => (
              <tr key={`${r.epsilon}-${r.strategy}`}>
                <td>{r.epsilon}</td>
                <td>{r.strategy}</td>
                <td>{(r.accuracy_mean * 100).toFixed(2)}%</td>
                <td>{(r.precision_mean * 100).toFixed(2)}%</td>
                <td>{(r.recall_mean * 100).toFixed(2)}%</td>
                <td>
                  {(r.f1_mean * 100).toFixed(2)}% ± {(r.f1_std * 100).toFixed(2)}%
                </td>
                <td>{(r.pr_auc_mean * 100).toFixed(2)}%</td>
                <td>
                  {(r.fpr_mean * 100).toFixed(1)}% / {(r.fnr_mean * 100).toFixed(1)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function HistoryPage() {
  const [scans, setScans] = useState([])
  const [selected, setSelected] = useState(null)

  useEffect(() => {
    fetch('/api/scans')
      .then((r) => r.json())
      .then(setScans)
  }, [])

  return (
    <div>
      <h1>Scan History</h1>
      <p className="subtitle">
        Stores scan metadata only (no raw sensitive feature vectors are persisted on the server).
      </p>

      <div className="card">
        {scans.length === 0 ? (
          <p className="subtitle">No scans recorded yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Date (UTC)</th>
                <th>App Identifier</th>
                <th>Prediction</th>
                <th>Probability</th>
                <th>Strategy</th>
                <th>Epsilon</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {scans.map((s) => (
                <tr key={s.id}>
                  <td>{s.id}</td>
                  <td>{new Date(s.scan_date).toLocaleString()}</td>
                  <td>{s.app_identifier}</td>
                  <td>
                    <span className={`badge ${s.predicted_class === 'MALWARE' ? 'badge-malware' : 'badge-benign'}`}>
                      {s.predicted_class}
                    </span>
                  </td>
                  <td>{(s.malware_probability * 100).toFixed(1)}%</td>
                  <td>{s.privacy_method}</td>
                  <td>{s.epsilon}</td>
                  <td>
                    <button className="btn" style={{ padding: '0.3rem 0.65rem' }} onClick={() => setSelected(s)}>
                      View
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {selected && (
        <div className="card">
          <h3>Scan #{selected.id} Details</h3>
          <p>
            <strong>App:</strong> {selected.app_identifier}
          </p>
          <p>
            <strong>SHA-256:</strong> <code>{selected.sha256}</code>
          </p>
          <p>
            <strong>Notes:</strong> {selected.notes}
          </p>
        </div>
      )}
    </div>
  )
}
