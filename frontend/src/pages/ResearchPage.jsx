import { useState, useEffect, useRef, useCallback } from 'react';
import ReactMarkdown from 'react-markdown';
import { getResearchTask } from '../services/api';
import RankingAnalysis from '../components/RankingAnalysis';
import '../styles/ResearchPage.css';

const POLL_INTERVAL = 3000; // ms between status checks

const STATUS_CONFIG = {
  pending:    { text: 'Queued',      color: '#9aa0b4', icon: '⏳' },
  processing: { text: 'Researching', color: '#4a90d9', icon: '🔍' },
  completed:  { text: 'Complete',    color: '#4caf8a', icon: '✓'  },
  failed:     { text: 'Failed',      color: '#e05c5c', icon: '✕'  },
};

const PROCESSING_STEPS = [
  { label: 'Paper Discovery (Semantic Scholar & arXiv)', icon: '📚' },
  { label: 'Source Verification & SHA-256 Hashing', icon: '🛡️' },
  { label: 'Cross-Encoder Semantic Relevance (50%)', icon: '🧠' },
  { label: 'Citation Impact & Recency Decay Calculation', icon: '📈' },
  { label: 'Weighted Ranking & Score Sorting', icon: '⚖️' },
  { label: 'Synthesizing Final Evidence Report', icon: '⚗️' },
];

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
  const [activeStep, setActiveStep]     = useState(0);
  const [activeViewTab, setActiveViewTab] = useState('report'); // 'report' | 'ranking' | 'pipeline'
  
  const timerRef = useRef(null);
  const pollRef  = useRef(null);
  const stepRef  = useRef(null);

  // Polling: check task status every 3 seconds until done
  useEffect(() => {
    if (!task?.id) return;
    setResult(task);
    setElapsedTime(0);
    setActiveStep(0);

    // Start elapsed time counter
    timerRef.current = setInterval(() => setElapsedTime(t => t + 1), 1000);

    // Animate progress steps while processing
    stepRef.current = setInterval(() => {
      setActiveStep(s => (s + 1) % PROCESSING_STEPS.length);
    }, 2500);

    const poll = async () => {
      try {
        const updated = await getResearchTask(task.id);
        setResult(updated);
        if (onTaskUpdate) onTaskUpdate(updated);
        if (updated.status === 'completed' || updated.status === 'failed') {
          clearInterval(timerRef.current);
          clearInterval(pollRef.current);
          clearInterval(stepRef.current);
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
      clearInterval(stepRef.current);
    };
  }, [task?.id]);

  const handleCopy = useCallback(() => {
    if (result?.results) {
      navigator.clipboard.writeText(result.results).then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 2000);
      });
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
  const rankingInfo = result?.ranking_model_info || {
    formula: "Final Score = 0.50*Relevance + 0.25*Citation + 0.15*Recency + 0.10*Authority",
    weights: { relevance: 0.50, citation: 0.25, recency: 0.15, authority: 0.10 },
    model_name: "cross-encoder/ms-marco-MiniLM-L-6-v2",
    lambda_decay: 0.10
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
                <span>{copied ? 'Copied!' : 'Copy'}</span>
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
            <h3>{result?.mode === 'deep' ? 'Deep Research & Ranking Pipeline…' : 'Researching & Ranking Papers…'}</h3>
            
            <div className="progress-dynamic" style={{ margin: '16px 0', padding: '14px 20px', background: 'rgba(74, 144, 217, 0.05)', borderRadius: '14px', width: '100%', border: '1px solid rgba(74, 144, 217, 0.15)' }}>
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

            {/* Pipeline Stage Indicators */}
            <div className="processing-pipeline-list">
              {PROCESSING_STEPS.map((step, idx) => (
                <div 
                  key={step.label} 
                  className={`pipeline-step-row ${idx === activeStep ? 'active-step-row' : (idx < activeStep ? 'done-step-row' : '')}`}
                >
                  <span className="step-row-icon">{step.icon}</span>
                  <span className="step-row-label">{step.label}</span>
                  {idx === activeStep ? (
                    <span className="spinner" style={{ width: 10, height: 10 }} />
                  ) : idx < activeStep ? (
                    <span className="step-check">✓</span>
                  ) : (
                    <span className="step-pending-dot" />
                  )}
                </div>
              ))}
            </div>

            <div className="typing-indicator" style={{ marginTop: '8px' }}>
              <span className="typing-dot" /><span className="typing-dot" /><span className="typing-dot" />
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

      {/* ── Completed Results View (Tabs: Report vs Ranking Analysis) ── */}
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
                  id="tab-ranking-btn"
                  className={`tab-btn ${activeViewTab === 'ranking' ? 'tab-btn-active' : ''}`}
                  onClick={() => setActiveViewTab('ranking')}
                >
                  <span>⚖️ Ranking Analysis</span>
                  {rankedPapers.length > 0 && (
                    <span className="tab-count-badge">{rankedPapers.length}</span>
                  )}
                </button>
              </div>

              <span className="result-badge">
                ✅ Complete {result?.mode === 'deep' && '(Deep Verified)'}
              </span>
            </div>
            <span className="result-time">Completed in {formatTime(elapsedTime)}</span>
          </div>

          {/* View Tab 1: Synthesized Markdown Report */}
          {activeViewTab === 'report' && (
            <div className="markdown-body">
              <ReactMarkdown>{result.results || 'No report generated.'}</ReactMarkdown>
            </div>
          )}

          {/* View Tab 2: Full Ranking Analysis Dashboard */}
          {activeViewTab === 'ranking' && (
            <RankingAnalysis 
              papers={rankedPapers}
              modelInfo={rankingInfo}
              isProcessing={false}
            />
          )}
        </div>
      )}
    </div>
  );
}

