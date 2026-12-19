import { useState, useEffect, useRef, useCallback } from 'react';
import ReactMarkdown from 'react-markdown';
import { getResearchTask } from '../services/api';
import RankingAnalysis from '../components/RankingAnalysis';
import '../styles/ResearchPage.css';

const POLL_INTERVAL = 1000;

const STATUS_CONFIG = {
  pending:    { text: 'Queued',      color: '#6f788a', icon: '⏳' },
  processing: { text: 'Researching', color: '#3158c9', icon: '🔍' },
  completed:  { text: 'Complete',    color: '#2d8056', icon: '✓'  },
  failed:     { text: 'Failed',      color: '#b73548', icon: '✕'  },
};

function CopyIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="16" height="16">
      <rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
    </svg>
  );
}
function CheckIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" width="16" height="16">
      <polyline points="20 6 9 17 4 12"/>
    </svg>
  );
}
function DownloadIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="16" height="16">
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>
    </svg>
  );
}

export default function ResearchPage({ task, onNewResearch, onTaskUpdate }) {
  const [result, setResult]             = useState(task);
  const [elapsedTime, setElapsedTime]   = useState(0);
  const [copied, setCopied]             = useState(false);
  const [copyError, setCopyError]       = useState('');
  const [activeViewTab, setActiveViewTab] = useState('report'); // 'report' | 'scores'
  
  const timerRef = useRef(null);
  const pollRef  = useRef(null);

  // Polling: check task status every 3 seconds until done
  useEffect(() => {
    if (!task?.id) return;
    setResult(task);
    setElapsedTime(0);
    setActiveViewTab('report');

    // Start elapsed time counter
    timerRef.current = setInterval(() => setElapsedTime(t => t + 1), 1000);

    const poll = async () => {
      try {
        const updated = await getResearchTask(task.id);
        setResult(updated);
        if (onTaskUpdate) onTaskUpdate(updated);
        if (updated.status === 'completed' || updated.status === 'failed') {
          clearInterval(timerRef.current);
          clearInterval(pollRef.current);
        }
      } catch (err) {
        console.error('Polling error:', err);
      }
    };

    poll();
    pollRef.current = setInterval(poll, POLL_INTERVAL);

    return () => {
      clearInterval(timerRef.current);
      clearInterval(pollRef.current);
    };
  }, [task, onTaskUpdate]);

  const handleCopy = useCallback(async () => {
    if (result?.results) {
      try {
        await navigator.clipboard.writeText(result.results);
        setCopied(true);
        setCopyError('');
        setTimeout(() => setCopied(false), 2000);
      } catch {
        setCopyError('Clipboard access was denied by the browser.');
      }
    }
  }, [result?.results]);

  const handleDownload = useCallback(() => {
    if (!result?.results) return;
    const blob = new Blob([result.results], { type: 'text/markdown' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href     = url;
    a.download = `research-${result.topic?.slice(0, 30).replace(/\s+/g, '-')}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }, [result]);

  const status = STATUS_CONFIG[result?.status] || STATUS_CONFIG.pending;
  const isProcessing = result?.status === 'pending' || result?.status === 'processing';

  const formatTime = (s) => s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`;

  const rankedPapers = result?.ranked_papers || [];
  const rankedWeb = result?.ranked_web || [];
  const scoreResultsCount = rankedPapers.length + rankedWeb.length;
  const rankingInfo = result?.ranking_model_info || {
    formula: "Final score uses available signals; weights are renormalized when source metadata is missing",
    weights: { relevance: 0.50, citation: 0.25, recency: 0.15, authority: 0.10 },
    model_name: "cross-encoder/ms-marco-MiniLM-L-6-v2",
    lambda_decay: 0.10
  };
  const rankingWeights = rankingInfo.weights || {
    relevance: 0.50,
    citation: 0.25,
    recency: 0.15,
    authority: 0.10,
  };

  return (
    <div className="research-page">
      {/* ── Header ── */}
      <div className="research-header fade-up">
        <div className="topic-badge">
          <span className="topic-icon">🔬</span>
          <h2 className="topic-title">{result?.topic}</h2>
        </div>
        <div className="header-actions">
          <div className="status-pill" style={{ '--status-color': status.color }}>
            {isProcessing && <span className="spinner" style={{ width: 12, height: 12 }} />}
            <span className="status-text">{status.text}</span>
          </div>
          {isProcessing && (
            <span className="elapsed">{formatTime(elapsedTime)}</span>
          )}
          {result?.status === 'completed' && (
            <>
              <button id="copy-report-btn" className="action-btn" onClick={handleCopy} title="Copy markdown">
                {copied ? <CheckIcon /> : <CopyIcon />}
                <span>{copyError ? 'Copy failed' : copied ? 'Copied!' : 'Copy'}</span>
              </button>
              <button id="download-report-btn" className="action-btn" onClick={handleDownload} title="Download as .md">
                <DownloadIcon />
                <span>Download</span>
              </button>
            </>
          )}
          <button id="new-research-page-btn" className="new-btn" onClick={onNewResearch}>
            + New Research
          </button>
        </div>
      </div>

      {/* ── Processing State with Dynamic Ranking Pipeline ── */}
      {isProcessing && (
        <div className="processing-view fade-up">
          <div className="processing-card">
            <div className="pulse-ring" />
            <div className="processing-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" width="36" height="36">
                <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/>
              </svg>
            </div>
            <h3>{result?.mode === 'deep' ? 'Deep research in progress' : 'Quick research in progress'}</h3>
            
            <div className="progress-dynamic">
              <p style={{ margin: 0, fontWeight: 600, color: 'var(--text-primary)', fontSize: '14px' }}>
                {result?.progress_step || 'Executing Ranking Pipeline...'}
              </p>
              
              {/* Live counts */}
              {result?.progress_details && Object.keys(result.progress_details).length > 0 && (
                <div style={{ display: 'flex', gap: '14px', justifyContent: 'center', marginTop: '12px', fontSize: '12px', color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
                  {result.progress_details.semantic_scholar !== undefined && <span className="stat-pill">📚 {result.progress_details.semantic_scholar} Semantic Scholar</span>}
                  {result.progress_details.arxiv !== undefined && <span className="stat-pill">🔬 {result.progress_details.arxiv} arXiv preprints</span>}
                  {result.progress_details.academic_ranked !== undefined && <span className="stat-pill">⚖️ {result.progress_details.academic_ranked} ranked papers</span>}
                  {result.progress_details.web_fetching !== undefined && <span className="stat-pill">🌐 {result.progress_details.web_fetching} web sources</span>}
                </div>
              )}
            </div>

          </div>
        </div>
      )}

      {/* ── Failed State ── */}
      {result?.status === 'failed' && (
        <div className="failed-view fade-up">
          <div className="failed-card">
            <span className="failed-icon">⚠️</span>
            <h3>Research Failed</h3>
            <p>{result.results || 'An unexpected error occurred. Please try again.'}</p>
            <button id="retry-btn" className="retry-btn" onClick={onNewResearch}>Try Again</button>
          </div>
        </div>
      )}

      {/* ── Completed Results View ── */}
      {result?.status === 'completed' && (
        <div className="result-view fade-up">
          {/* Top Meta & Tab Navigation Bar */}
          <div className="result-meta">
            <div className="result-meta-left">
              {/* Tab Switcher */}
              <div className="view-tab-switcher">
                <button
                  id="tab-report-btn"
                  className={`tab-btn ${activeViewTab === 'report' ? 'tab-btn-active' : ''}`}
                  onClick={() => setActiveViewTab('report')}
                >
                  <span>📑 Synthesized Report</span>
                </button>
                <button
                  id="tab-scores-btn"
                  className={`tab-btn ${activeViewTab === 'scores' ? 'tab-btn-active' : ''}`}
                  onClick={() => setActiveViewTab('scores')}
                >
                  <span>📊 Semantic Scores</span>
                  {scoreResultsCount > 0 && (
                    <span className="tab-count-badge">{scoreResultsCount}</span>
                  )}
                </button>
              </div>

              <span className="result-badge">
                ✅ Complete {result?.mode === 'deep' && '(Deep Verified)'}
              </span>
            </div>
            <span className="result-time">Completed in {formatTime(Math.round(result.duration_seconds ?? elapsedTime))}</span>
          </div>

          {result.summary_note && (
            <p className="result-note" role="status">{result.summary_note}</p>
          )}

          {/* View Tab 1: Synthesized Markdown Report */}
          {activeViewTab === 'report' && (
            <>
              <div className="report-dashboard">
                <section className="report-coverage-card">
                  <p className="dashboard-kicker">Research coverage &amp; synthesis</p>
                  <h3>Evidence collected for this report</h3>
                  <div className="coverage-stats">
                    <div><strong>{rankedPapers.length}</strong><span>Papers shown</span></div>
                    <div><strong>{rankedWeb.length}</strong><span>Web sources</span></div>
                    <div><strong>{scoreResultsCount}</strong><span>Retrieved items</span></div>
                  </div>
                  <p className="coverage-summary">
                    {result.summary_note || 'The report combines retrieved evidence with source-aware relevance and ranking signals.'}
                  </p>
                </section>

                <section className="report-analysis-card">
                  <div className="report-analysis-heading">
                    <div>
                      <p className="dashboard-kicker">Ranking overview</p>
                      <h3>Multi-signal analysis</h3>
                    </div>
                    <span className="report-status">✓ Analysis complete</span>
                  </div>
                  <div className="report-weights">
                    {[
                      ['Relevance (R)', rankingWeights.relevance, 'weight-relevance'],
                      ['Citation impact (C)', rankingWeights.citation, 'weight-citation'],
                      ['Recency (Rec)', rankingWeights.recency, 'weight-recency'],
                      ['Source authority (A)', rankingWeights.authority, 'weight-authority'],
                    ].map(([label, weight, colorClass]) => (
                      <div className={`report-weight ${colorClass}`} key={label}>
                        <strong>{label}: {(weight * 100).toFixed(0)}%</strong>
                        <span>{label === 'Relevance (R)' ? 'Semantic cross-encoder matching' : label === 'Citation impact (C)' ? 'Citation count / density' : label === 'Recency (Rec)' ? 'Publication-date signal' : 'Journal & index impact'}</span>
                      </div>
                    ))}
                  </div>
                  <div className="report-pipeline">
                    <p className="dashboard-kicker">Execution pipeline</p>
                    <div className="pipeline-steps">
                      {['User query', 'Paper discovery', 'Retrieval', 'Source verification', 'Relevance scoring'].map((step, index) => (
                        <span className="pipeline-step" key={step}>
                          <i>{index + 1}</i>{step}
                        </span>
                      ))}
                    </div>
                  </div>
                </section>
              </div>
              <div className="markdown-body">
                <ReactMarkdown>{result.results || 'No report generated.'}</ReactMarkdown>
              </div>
            </>
          )}

          {/* View Tab 2: Semantic relevance and source score breakdown */}
          {activeViewTab === 'scores' && (
            <RankingAnalysis 
              papers={rankedPapers}
              webResults={rankedWeb}
              modelInfo={rankingInfo}
              isProcessing={false}
            />
          )}
        </div>
      )}
    </div>
  );
}

