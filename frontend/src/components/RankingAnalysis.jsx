// components/RankingAnalysis.jsx
// PURPOSE: Renders the complete Ranking Algorithm Analysis UI:
//  1. Ranking Formula with actual backend weights (50% Relevance, 25% Citation, 15% Recency, 10% Authority)
//  2. Ranking Pipeline stage visualization
//  3. Full Ranked Papers Table with real backend scores
//  4. Visual Score Contribution & Factor Breakdown for every paper

import React, { useState } from 'react';
import { motion } from 'framer-motion';
import '../styles/RankingAnalysis.css';

const PIPELINE_STAGES = [
  { id: 'query', label: 'User Query', icon: '💬', desc: 'Query formulated and sent to engine' },
  { id: 'discovery', label: 'Paper Discovery', icon: '🔍', desc: 'Semantic Scholar + arXiv multi-angle search' },
  { id: 'retrieval', label: 'Paper Retrieval', icon: '📚', desc: 'Extracting title, abstract & metadata' },
  { id: 'verification', label: 'Source Verification', icon: '🛡️', desc: 'Content verification & SHA-256 validation' },
  { id: 'relevance', label: 'Relevance (50%)', icon: '🧠', desc: 'Cross-Encoder (ms-marco-MiniLM-L-6-v2) min-max normalized' },
  { id: 'citation', label: 'Citation Impact (25%)', icon: '📈', desc: 'Logarithmic normalization C = log(1+c)/log(1+cmax)' },
  { id: 'recency', label: 'Recency Score (15%)', icon: '⏳', desc: 'Exponential decay Rec = exp(-0.1 * Age)' },
  { id: 'authority', label: 'Source Authority (10%)', icon: '🏛️', desc: 'Policy lookup (Journal 1.0, Conf 0.9, arXiv 0.75, Web 0.6)' },
  { id: 'final', label: 'Ranking Score', icon: '⚖️', desc: 'Weighted sum: 0.50*R + 0.25*C + 0.15*Rec + 0.10*A' },
  { id: 'sort', label: 'Sort by Score', icon: '📊', desc: 'Descending order sorting for highest-value placement' },
  { id: 'report', label: 'Final Report', icon: '📑', desc: 'Synthesis with ranked evidence' },
];

export default function RankingAnalysis({ papers = [], modelInfo = {}, isProcessing = false }) {
  const [selectedPaperId, setSelectedPaperId] = useState(null);
  const [filterQuery, setFilterQuery] = useState('');

  // Fallback default formula weights from backend ranker
  const weights = modelInfo?.weights || {
    relevance: 0.50,
    citation: 0.25,
    recency: 0.15,
    authority: 0.10,
  };

  const formulaStr = modelInfo?.formula || "Final Score = 0.50 × Relevance + 0.25 × Citation + 0.15 × Recency + 0.10 × Authority";
  const crossEncoderModel = modelInfo?.model_name || "cross-encoder/ms-marco-MiniLM-L-6-v2";

  // Filter papers if search text entered
  const filteredPapers = papers.filter(p => {
    if (!filterQuery) return true;
    const title = (p.title || '').toLowerCase();
    const source = (p.source || '').toLowerCase();
    return title.includes(filterQuery.toLowerCase()) || source.includes(filterQuery.toLowerCase());
  });

  const activePaper = (selectedPaperId 
    ? papers.find(p => (p.id || p._id || p.title) === selectedPaperId) 
    : papers[0]) || papers[0];

  return (
    <div className="ranking-analysis-container fade-up">
      {/* ── 1. Header & Technical Badge ── */}
      <div className="ranking-header-card">
        <div className="ranking-title-group">
          <div className="ranking-icon-badge">⚖️</div>
          <div>
            <h2 className="ranking-main-title">Multi-Signal Ranking Analysis</h2>
            <p className="ranking-sub-desc">
              Real-time explainability for the Deep Research ranking engine. Evaluated using Cross-Encoder semantic attention and multi-factor mathematical signals.
            </p>
          </div>
        </div>
        <div className="ranking-badge-group">
          <span className="algo-tag">Transformer Cross-Encoder</span>
          <span className="algo-tag model-tag">{crossEncoderModel}</span>
          <span className="algo-tag verified-tag">100% Backend Verified</span>
        </div>
      </div>

      {/* ── 2. Ranking Formula Card ── */}
      <div className="ranking-formula-card">
        <div className="formula-header">
          <span className="formula-icon">📐</span>
          <h3>Active Ranking Formula & Signal Weights</h3>
        </div>
        
        <div className="formula-math-display">
          <code>{formulaStr}</code>
        </div>

        <div className="weights-grid">
          <div className="weight-box relevance-box">
            <div className="weight-top">
              <span className="weight-label">Relevance (R)</span>
              <span className="weight-pct">{(weights.relevance * 100).toFixed(0)}%</span>
            </div>
            <p className="weight-desc">Cross-Encoder semantic similarity min-max normalized to [0, 1].</p>
            <div className="weight-bar-bg"><div className="weight-bar-fill rel-fill" style={{ width: `${weights.relevance * 100}%` }} /></div>
          </div>

          <div className="weight-box citation-box">
            <div className="weight-top">
              <span className="weight-label">Citation Impact (C)</span>
              <span className="weight-pct">{(weights.citation * 100).toFixed(0)}%</span>
            </div>
            <p className="weight-desc">Log-scaled citation count: log(1+c) / log(1+c_max).</p>
            <div className="weight-bar-bg"><div className="weight-bar-fill cit-fill" style={{ width: `${weights.citation * 100}%` }} /></div>
          </div>

          <div className="weight-box recency-box">
            <div className="weight-top">
              <span className="weight-label">Recency (Rec)</span>
              <span className="weight-pct">{(weights.recency * 100).toFixed(0)}%</span>
            </div>
            <p className="weight-desc">Exponential decay: exp(-λ × Age), λ = 0.10.</p>
            <div className="weight-bar-bg"><div className="weight-bar-fill rec-fill" style={{ width: `${weights.recency * 100}%` }} /></div>
          </div>

          <div className="weight-box authority-box">
            <div className="weight-top">
              <span className="weight-label">Source Authority (A)</span>
              <span className="weight-pct">{(weights.authority * 100).toFixed(0)}%</span>
            </div>
            <p className="weight-desc">Source policy rating: 1.00 Journal/SS, 0.90 Conf, 0.75 arXiv, 0.60 Web.</p>
            <div className="weight-bar-bg"><div className="weight-bar-fill auth-fill" style={{ width: `${weights.authority * 100}%` }} /></div>
          </div>
        </div>
      </div>

      {/* ── 3. Ranking Pipeline Flow Visualization ── */}
      <div className="ranking-pipeline-card">
        <div className="pipeline-header">
          <span className="pipeline-icon">🔄</span>
          <div>
            <h3>Execution Pipeline Flow</h3>
            <p>Step-by-step pipeline executed by the backend for every candidate paper.</p>
          </div>
        </div>
        
        <div className="pipeline-flow-steps">
          {PIPELINE_STAGES.map((stage, i) => (
            <div key={stage.id} className="pipeline-node-wrapper">
              <div className={`pipeline-node ${!isProcessing ? 'node-complete' : (i < 4 ? 'node-complete' : 'node-active')}`}>
                <span className="node-icon">{stage.icon}</span>
                <span className="node-label">{stage.label}</span>
                <span className="node-status-dot" />
              </div>
              {i < PIPELINE_STAGES.length - 1 && <span className="pipeline-arrow">→</span>}
            </div>
          ))}
        </div>
      </div>

      {/* ── 4. Ranked Papers Table ── */}
      <div className="ranking-table-card">
        <div className="table-header-row">
          <div>
            <h3>Ranked Candidate Papers ({papers.length} Total Evaluated)</h3>
            <p>Candidate papers ordered descending by calculated Final Ranking Score.</p>
          </div>
          <div className="table-search-box">
            <input
              type="text"
              placeholder="Search ranked papers…"
              value={filterQuery}
              onChange={e => setFilterQuery(e.target.value)}
              className="table-search-input"
            />
          </div>
        </div>

        {filteredPapers.length > 0 ? (
          <div className="ranking-table-wrapper">
            <table className="ranking-data-table">
              <thead>
                <tr>
                  <th style={{ width: '70px' }}>Rank</th>
                  <th>Paper Title & Details</th>
                  <th style={{ width: '110px' }}>Relevance (50%)</th>
                  <th style={{ width: '110px' }}>Citation (25%)</th>
                  <th style={{ width: '100px' }}>Recency (15%)</th>
                  <th style={{ width: '100px' }}>Authority (10%)</th>
                  <th style={{ width: '130px' }}>Final Score</th>
                </tr>
              </thead>
              <tbody>
                {filteredPapers.map((paper, idx) => {
                  const rankNum = paper.rank || idx + 1;
                  const score = paper.ranking?.final_score ?? paper._score ?? 0;
                  const rel = paper.ranking?.relevance ?? paper._relevance_score ?? 0;
                  const cit = paper.ranking?.citation ?? paper._citation_score ?? 0;
                  const rec = paper.ranking?.recency ?? paper._recency_score ?? 0;
                  const auth = paper.ranking?.authority ?? paper._authority_score ?? 0;
                  const isTop = rankNum === 1;
                  const paperKey = paper.id || paper._id || paper.title;
                  const isSelected = activePaper && (activePaper.id || activePaper.title) === paperKey;

                  return (
                    <tr 
                      key={paperKey || idx}
                      className={`ranking-row ${isTop ? 'top-rank-row' : ''} ${isSelected ? 'selected-row' : ''}`}
                      onClick={() => setSelectedPaperId(paperKey)}
                    >
                      <td>
                        <div className={`rank-badge ${rankNum <= 3 ? `rank-top-${rankNum}` : ''}`}>
                          {rankNum === 1 ? '🥇 #1' : rankNum === 2 ? '🥈 #2' : rankNum === 3 ? '🥉 #3' : `#${rankNum}`}
                        </div>
                      </td>
                      <td>
                        <div className="paper-info-cell">
                          <span className="paper-title-text" title={paper.title}>{paper.title}</span>
                          <div className="paper-meta-tags">
                            <span className="meta-tag source-tag">{paper.source || 'Semantic Scholar'}</span>
                            <span className="meta-tag year-tag">{paper.year || 'N/A'}</span>
                            <span className="meta-tag cite-tag">{paper.citations ?? 0} citations</span>
                            {paper.doi && <span className="meta-tag doi-tag">DOI</span>}
                          </div>
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{rel.toFixed(3)}</span>
                          <div className="cell-bar"><div className="cell-bar-fill rel-bar" style={{ width: `${Math.min(rel * 100, 100)}%` }} /></div>
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{cit.toFixed(3)}</span>
                          <div className="cell-bar"><div className="cell-bar-fill cit-bar" style={{ width: `${Math.min(cit * 100, 100)}%` }} /></div>
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{rec.toFixed(3)}</span>
                          <div className="cell-bar"><div className="cell-bar-fill rec-bar" style={{ width: `${Math.min(rec * 100, 100)}%` }} /></div>
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{auth.toFixed(3)}</span>
                          <div className="cell-bar"><div className="cell-bar-fill auth-bar" style={{ width: `${Math.min(auth * 100, 100)}%` }} /></div>
                        </div>
                      </td>
                      <td>
                        <div className="final-score-pill">
                          <span className="final-score-num">{score.toFixed(4)}</span>
                          <span className="final-pct">({(score * 100).toFixed(1)}%)</span>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="no-papers-msg">
            <p>No ranking data available yet. Run a research query to view live ranked papers.</p>
          </div>
        )}
      </div>

      {/* ── 5. Detailed Score Breakdown for Selected Paper ── */}
      {activePaper && (
        <div className="breakdown-spotlight-card">
          <div className="spotlight-header">
            <span className="spotlight-badge">Deep Score Breakdown</span>
            <span className="spotlight-rank">Rank #{activePaper.rank || 1} of {papers.length}</span>
          </div>

          <h3 className="spotlight-title">{activePaper.title}</h3>
          <p className="spotlight-abstract">{activePaper.abstract || 'No abstract preview available.'}</p>

          <div className="spotlight-metrics-grid">
            {/* Final Combined Score */}
            <div className="spotlight-metric-box main-score-box">
              <span className="metric-box-label">Combined Ranking Score</span>
              <div className="metric-big-val">
                {(activePaper.ranking?.final_score ?? activePaper._score ?? 0).toFixed(4)}
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill total-bar" 
                  style={{ width: `${Math.min((activePaper.ranking?.final_score ?? activePaper._score ?? 0) * 100, 100)}%` }}
                />
              </div>
              <span className="metric-sub-note">0.50·R + 0.25·C + 0.15·Rec + 0.10·A</span>
            </div>

            {/* Relevance */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Semantic Relevance (50%)</span>
                <span className="metric-contribution">+{(weights.relevance * (activePaper.ranking?.relevance ?? activePaper._relevance_score ?? 0)).toFixed(4)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{(activePaper.ranking?.relevance ?? activePaper._relevance_score ?? 0).toFixed(3)}</span>
                {activePaper.ranking?.raw_relevance !== undefined && (
                  <span className="raw-tag">raw logit: {activePaper.ranking.raw_relevance.toFixed(2)}</span>
                )}
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill rel-bar" 
                  style={{ width: `${Math.min((activePaper.ranking?.relevance ?? activePaper._relevance_score ?? 0) * 100, 100)}%` }}
                />
              </div>
            </div>

            {/* Citation Impact */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Citation Impact (25%)</span>
                <span className="metric-contribution">+{(weights.citation * (activePaper.ranking?.citation ?? activePaper._citation_score ?? 0)).toFixed(4)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{(activePaper.ranking?.citation ?? activePaper._citation_score ?? 0).toFixed(3)}</span>
                <span className="raw-tag">{activePaper.citations ?? 0} citations</span>
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill cit-bar" 
                  style={{ width: `${Math.min((activePaper.ranking?.citation ?? activePaper._citation_score ?? 0) * 100, 100)}%` }}
                />
              </div>
            </div>

            {/* Recency Decay */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Recency Decay (15%)</span>
                <span className="metric-contribution">+{(weights.recency * (activePaper.ranking?.recency ?? activePaper._recency_score ?? 0)).toFixed(4)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{(activePaper.ranking?.recency ?? activePaper._recency_score ?? 0).toFixed(3)}</span>
                <span className="raw-tag">Year: {activePaper.year || 'N/A'}</span>
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill rec-bar" 
                  style={{ width: `${Math.min((activePaper.ranking?.recency ?? activePaper._recency_score ?? 0) * 100, 100)}%` }}
                />
              </div>
            </div>

            {/* Source Authority */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Source Authority (10%)</span>
                <span className="metric-contribution">+{(weights.authority * (activePaper.ranking?.authority ?? activePaper._authority_score ?? 0)).toFixed(4)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{(activePaper.ranking?.authority ?? activePaper._authority_score ?? 0).toFixed(3)}</span>
                <span className="raw-tag">{activePaper.source || 'Semantic Scholar'}</span>
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill auth-bar" 
                  style={{ width: `${Math.min((activePaper.ranking?.authority ?? activePaper._authority_score ?? 0) * 100, 100)}%` }}
                />
              </div>
            </div>
          </div>

          {/* Cumulative Stacked Bar */}
          <div className="cumulative-bar-card">
            <span className="cumulative-title">Cumulative Factor Contribution to Final Score:</span>
            <div className="stacked-bar">
              <div 
                className="stack-segment stack-rel" 
                style={{ width: `${(weights.relevance * (activePaper.ranking?.relevance ?? activePaper._relevance_score ?? 0)) * 100}%` }}
                title={`Relevance: +${(weights.relevance * (activePaper.ranking?.relevance ?? activePaper._relevance_score ?? 0)).toFixed(3)}`}
              />
              <div 
                className="stack-segment stack-cit" 
                style={{ width: `${(weights.citation * (activePaper.ranking?.citation ?? activePaper._citation_score ?? 0)) * 100}%` }}
                title={`Citation: +${(weights.citation * (activePaper.ranking?.citation ?? activePaper._citation_score ?? 0)).toFixed(3)}`}
              />
              <div 
                className="stack-segment stack-rec" 
                style={{ width: `${(weights.recency * (activePaper.ranking?.recency ?? activePaper._recency_score ?? 0)) * 100}%` }}
                title={`Recency: +${(weights.recency * (activePaper.ranking?.recency ?? activePaper._recency_score ?? 0)).toFixed(3)}`}
              />
              <div 
                className="stack-segment stack-auth" 
                style={{ width: `${(weights.authority * (activePaper.ranking?.authority ?? activePaper._authority_score ?? 0)) * 100}%` }}
                title={`Authority: +${(weights.authority * (activePaper.ranking?.authority ?? activePaper._authority_score ?? 0)).toFixed(3)}`}
              />
            </div>
            <div className="stack-legend">
              <span className="legend-item"><span className="legend-dot rel-dot" /> Relevance (50%)</span>
              <span className="legend-item"><span className="legend-dot cit-dot" /> Citation (25%)</span>
              <span className="legend-item"><span className="legend-dot rec-dot" /> Recency (15%)</span>
              <span className="legend-item"><span className="legend-dot auth-dot" /> Authority (10%)</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
