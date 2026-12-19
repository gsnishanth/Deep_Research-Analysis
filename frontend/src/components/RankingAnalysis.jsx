// components/RankingAnalysis.jsx
// PURPOSE: Renders the complete Ranking Algorithm Analysis UI:
//  1. Ranking Formula with backend base weights and per-result score breakdowns
//  2. Ranking Pipeline stage visualization
//  3. Full Ranked Papers Table with real backend scores
//  4. Visual Score Contribution & Factor Breakdown for every paper

import React, { useState } from 'react';
import '../styles/RankingAnalysis.css';

const PIPELINE_STAGES = [
  { id: 'query', label: 'User Query', icon: '💬', desc: 'Query formulated and sent to engine' },
  { id: 'discovery', label: 'Paper Discovery', icon: '🔍', desc: '  Semantic Scholar + arXiv multi-angle search' },
  { id: 'retrieval', label: 'Paper Retrieval', icon: '📚', desc: 'Extracting title, abstract & metadata' },
  { id: 'verification', label: 'Source Verification', icon: '🛡️', desc: 'Content verification & SHA-256 validation' },
  { id: 'relevance', label: 'Relevance (50%)', icon: '🧠', desc: 'Cross-Encoder logit mapped through a sigmoid; not a calibrated probability' },
  { id: 'citation', label: 'Citation Impact (25%)', icon: '📈', desc: 'Logarithmic normalization C = log(1+c)/log(1+cmax)' },
  { id: 'recency', label: 'Recency Score (15%)', icon: '⏳', desc: 'Exponential decay Rec = exp(-0.1 * Age)' },
  { id: 'authority', label: 'Source Authority (10%)', icon: '🏛️', desc: 'Policy lookup (Journal 1.0, Conf 0.9, arXiv 0.75, Web 0.6)' },
  { id: 'final', label: 'Ranking Score', icon: '⚖️', desc: 'Available signals weighted and renormalized when metadata is missing' },
  { id: 'sort', label: 'Sort by Score', icon: '📊', desc: 'Descending order sorting for highest-value placement' },
  { id: 'report', label: 'Final Report', icon: '📑', desc: 'Synthesis with ranked evidence' },
];

function getExternalUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : '';
  } catch {
    return '';
  }
}

function hasCitationMetadata(value) {
  if (value == null || value === '') return false;
  if (typeof value === 'string' && !value.trim()) return false;
  const count = Number(value);
  return Number.isInteger(count) && count >= 0;
}

function hasYearMetadata(value) {
  return /^\d{4}$/.test(String(value ?? '').trim());
}

function formatYear(value) {
  return hasYearMetadata(value) ? String(value).trim() : 'Not provided';
}

function formatCitationCount(value) {
  return hasCitationMetadata(value) ? `${Number(value)} citations` : 'Citation count not provided';
}

function getExplainableFinalScore(item, relevance, authority) {
  const score = item.ranking?.final_score ?? item._score;
  return Number.isFinite(relevance) && Number.isFinite(authority) && Number.isFinite(score)
    ? score
    : undefined;
}

export default function RankingAnalysis({ papers = [], webResults = [], modelInfo = {}, isProcessing = false }) {
  const [selectedPaperId, setSelectedPaperId] = useState(null);
  const [filterQuery, setFilterQuery] = useState('');

  // Fallback default formula weights from backend ranker
  const weights = modelInfo?.weights || {
    relevance: 0.50,
    citation: 0.25,
    recency: 0.15,
    authority: 0.10,
  };

  const formulaStr = modelInfo?.formula || "Final score uses available signals; weights are renormalized when source metadata is missing.";
  const crossEncoderModel = modelInfo?.model_name || "cross-encoder/ms-marco-MiniLM-L-6-v2";
  const paperCountHeading = modelInfo?.paper_scoring_status === 'available'
    && Number.isInteger(modelInfo?.total_evaluated)
    ? `Ranked Candidate Papers (${modelInfo.total_evaluated} Total Evaluated)`
    : modelInfo?.paper_scoring_status === 'unavailable'
      ? `Candidate Papers (${modelInfo?.total_candidates ?? papers.length} Retrieved; Scores Unavailable)`
      : `Ranked Candidate Papers (${papers.length} Shown)`;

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
  const activeRelevance = activePaper?.ranking?.relevance ?? activePaper?._relevance_score;
  const activeAuthority = activePaper?.ranking?.authority ?? activePaper?._authority_score;
  const activeCitation = hasCitationMetadata(activePaper?.citations)
    ? activePaper?.ranking?.citation ?? activePaper?._citation_score
    : undefined;
  const activeScores = {
    relevance: activeRelevance,
    citation: activeCitation,
    recency: activePaper?.ranking?.recency ?? activePaper?._recency_score,
    authority: activeAuthority,
    final: activePaper ? getExplainableFinalScore(activePaper, activeRelevance, activeAuthority) : undefined,
  };
  const activeWeights = activePaper?.ranking?.weights || weights;
  const formatScore = (value) => Number.isFinite(value) ? value.toFixed(3) : 'Unavailable';
  const formatContribution = (value, weight) => (
    Number.isFinite(value) ? `+${(weight * value).toFixed(4)}` : 'Not included'
  );

  return (
    <div className="ranking-analysis-container fade-up">
      {/* ── 1. Header & Technical Badge ── */}
      <div className="ranking-header-card">
        <div className="ranking-title-group">
          <div className="ranking-icon-badge">⚖️</div>
          <div>
            <h2 className="ranking-main-title">Multi-Signal Ranking Analysis</h2>
            <p className="ranking-sub-desc">
              Scores are computed from Cross-Encoder relevance and provider metadata. Missing provider data is marked unavailable, not inferred.
            </p>
          </div>
        </div>
        <div className="ranking-badge-group">
          <span className="algo-tag">Transformer Cross-Encoder</span>
          <span className="algo-tag model-tag">{crossEncoderModel}</span>
          <span className="algo-tag verified-tag">
            {modelInfo?.scoring_status === 'unavailable' ? 'Some scores unavailable' : 'Scores computed by backend'}
          </span>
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
            <p className="weight-desc">Cross-Encoder logit mapped to [0, 1]; stable across result sets, not a calibrated probability.</p>
            <div className="weight-bar-bg"><div className="weight-bar-fill rel-fill" style={{ width: `${weights.relevance * 100}%` }} /></div>
          </div>

          <div className="weight-box citation-box">
            <div className="weight-top">
              <span className="weight-label">Citation Impact (C)</span>
              <span className="weight-pct">{(weights.citation * 100).toFixed(0)}%</span>
            </div>
            <p className="weight-desc">log(1 + citations) / log(1 + maximum citations); excluded when the provider omits the count.</p>
            <div className="weight-bar-bg"><div className="weight-bar-fill cit-fill" style={{ width: `${weights.citation * 100}%` }} /></div>
          </div>

          <div className="weight-box recency-box">
            <div className="weight-top">
              <span className="weight-label">Recency (Rec)</span>
              <span className="weight-pct">{(weights.recency * 100).toFixed(0)}%</span>
            </div>
            <p className="weight-desc">Exponential decay: exp(-λ × Age), λ = 0.10; omitted when year is unavailable.</p>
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
            <h3>{paperCountHeading}</h3>
            <p>
              Base weights: relevance 50%, citation impact 25%, recency 15%, and authority 10%.
              If a result lacks metadata for a signal, that signal is excluded and the remaining
              weights are proportionally renormalized for that result.
            </p>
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
                  <th style={{ width: '110px' }}>Relevance</th>
                  <th style={{ width: '130px' }} title="Log-normalized citation count; omitted when the provider does not return citation metadata">Citation score</th>
                  <th style={{ width: '100px' }}>Recency</th>
                  <th style={{ width: '100px' }}>Authority</th>
                  <th style={{ width: '130px' }}>Final Score</th>
                </tr>
              </thead>
              <tbody>
                {filteredPapers.map((paper, idx) => {
                  const sourceUrl = getExternalUrl(paper.url);
                  const rankNum = paper.rank || idx + 1;
                  const rel = paper.ranking?.relevance ?? paper._relevance_score;
                  const cit = hasCitationMetadata(paper.citations)
                    ? paper.ranking?.citation ?? paper._citation_score
                    : undefined;
                  const rec = paper.ranking?.recency ?? paper._recency_score;
                  const auth = paper.ranking?.authority ?? paper._authority_score;
                  const score = getExplainableFinalScore(paper, rel, auth);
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
                          {sourceUrl ? (
                            <a className="paper-title-text paper-source-link" href={sourceUrl} target="_blank" rel="noopener noreferrer" title={`Open ${paper.title}`}>
                              {paper.title}
                            </a>
                          ) : (
                            <span className="paper-title-text" title={paper.title}>{paper.title}</span>
                          )}
                          <div className="paper-meta-tags">
                            <span className="meta-tag source-tag">{paper.source || 'Semantic Scholar'}</span>
                            <span className="meta-tag year-tag">{formatYear(paper.year)}</span>
                            <span className="meta-tag cite-tag">{formatCitationCount(paper.citations)}</span>
                            {paper.doi && <span className="meta-tag doi-tag">DOI</span>}
                          </div>
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{formatScore(rel)}</span>
                          {Number.isFinite(rel) && <div className="cell-bar"><div className="cell-bar-fill rel-bar" style={{ width: `${Math.min(rel * 100, 100)}%` }} /></div>}
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{hasCitationMetadata(paper.citations) ? formatScore(cit) : 'Not provided'}</span>
                          {Number.isFinite(cit) && <div className="cell-bar"><div className="cell-bar-fill cit-bar" style={{ width: `${Math.min(cit * 100, 100)}%` }} /></div>}
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{hasYearMetadata(paper.year) ? formatScore(rec) : 'Not provided'}</span>
                          {Number.isFinite(rec) && <div className="cell-bar"><div className="cell-bar-fill rec-bar" style={{ width: `${Math.min(rec * 100, 100)}%` }} /></div>}
                        </div>
                      </td>
                      <td>
                        <div className="score-cell">
                          <span className="score-val">{formatScore(auth)}</span>
                          {Number.isFinite(auth) && <div className="cell-bar"><div className="cell-bar-fill auth-bar" style={{ width: `${Math.min(auth * 100, 100)}%` }} /></div>}
                        </div>
                      </td>
                      <td>
                        <div className="final-score-pill">
                          <span className="final-score-num">{Number.isFinite(score) ? score.toFixed(4) : 'Unavailable'}</span>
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

      <div className="ranking-table-card web-scores-card">
        <div className="table-header-row">
          <div>
            <h3>Top Tavily Web Pages ({Math.min(webResults.length, 10)} of {webResults.length})</h3>
            <p>Web pages ranked by Cross-Encoder relevance and the available metadata signals.</p>
          </div>
        </div>
        <p className="score-method-note">
          {modelInfo?.scoring_status === 'unavailable'
            ? 'The semantic scoring model did not finish for every source. Uncomputed scores are labeled Unavailable. Missing publication-year or citation metadata is labeled Not provided and is never inferred.'
            : 'Relevance is a model-derived score, not a calibrated probability. Missing publication-year or citation metadata is labeled Not provided and excluded from the weighted total; authority is a source-policy estimate.'}
        </p>
        {webResults.length > 0 ? (
          <div className="ranking-table-wrapper">
            <table className="ranking-data-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Page</th>
                  <th>Semantic relevance</th>
                  <th>Published year</th>
                  <th>Citations</th>
                  <th>Authority</th>
                  <th>Final score</th>
                </tr>
              </thead>
              <tbody>
                {webResults.slice(0, 10).map((page, index) => {
                  const rank = page.rank || index + 1;
                  const sourceUrl = getExternalUrl(page.url);
                  const relevance = page.ranking?.relevance ?? page._relevance_score;
                  const authority = page.ranking?.authority ?? page._authority_score;
                  const finalScore = getExplainableFinalScore(page, relevance, authority);
                  return (
                    <tr key={page.url || page.title || index}>
                      <td><span className="rank-badge">#{rank}</span></td>
                      <td className="web-page-cell">
                        {sourceUrl ? (
                          <a className="paper-title-text paper-source-link" href={sourceUrl} target="_blank" rel="noopener noreferrer">
                            {page.title || page.url}
                          </a>
                        ) : (page.title || 'Untitled page')}
                        <span className="web-page-url">{page.url}</span>
                      </td>
                      <td>{Number.isFinite(relevance) ? relevance.toFixed(3) : 'Unavailable'}</td>
                      <td>{formatYear(page.year)}</td>
                      <td>{hasCitationMetadata(page.citations) ? Number(page.citations) : 'Not provided'}</td>
                      <td>{Number.isFinite(authority) ? authority.toFixed(3) : 'Unavailable'}</td>
                      <td>{Number.isFinite(finalScore) ? finalScore.toFixed(4) : 'Unavailable'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="no-papers-msg">
            <p>No web pages were returned for this search. Check Tavily configuration or retry later.</p>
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
                {Number.isFinite(activeScores.final) ? activeScores.final.toFixed(4) : 'Unavailable'}
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill total-bar" 
                  style={{ width: `${Math.min((activeScores.final || 0) * 100, 100)}%` }}
                />
              </div>
              <span className="metric-sub-note">Weights are renormalized for signals missing from the source.</span>
            </div>

            {/* Relevance */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Semantic Relevance ({(activeWeights.relevance * 100).toFixed(0)}%)</span>
                <span className="metric-contribution">{formatContribution(activeScores.relevance, activeWeights.relevance)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{formatScore(activeScores.relevance)}</span>
                {activePaper.ranking?.raw_relevance !== undefined && (
                  <span className="raw-tag">raw logit: {activePaper.ranking.raw_relevance.toFixed(2)}</span>
                )}
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill rel-bar" 
                  style={{ width: `${Math.min((activeScores.relevance || 0) * 100, 100)}%` }}
                />
              </div>
            </div>

            {/* Citation Impact */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Citation Impact ({(activeWeights.citation * 100).toFixed(0)}%)</span>
                <span className="metric-contribution">{formatContribution(activeScores.citation, activeWeights.citation)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{hasCitationMetadata(activePaper.citations) ? formatScore(activeScores.citation) : 'Not provided'}</span>
                <span className="raw-tag">{formatCitationCount(activePaper.citations)}</span>
              </div>
              {Number.isFinite(activeScores.citation) && <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill cit-bar" 
                  style={{ width: `${Math.min(activeScores.citation * 100, 100)}%` }}
                />
              </div>}
            </div>

            {/* Recency Decay */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Recency Decay ({(activeWeights.recency * 100).toFixed(0)}%)</span>
                <span className="metric-contribution">{formatContribution(activeScores.recency, activeWeights.recency)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{hasYearMetadata(activePaper.year) ? formatScore(activeScores.recency) : 'Not provided'}</span>
                <span className="raw-tag">Year: {formatYear(activePaper.year)}</span>
              </div>
              {Number.isFinite(activeScores.recency) && <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill rec-bar" 
                  style={{ width: `${Math.min(activeScores.recency * 100, 100)}%` }}
                />
              </div>}
            </div>

            {/* Source Authority */}
            <div className="spotlight-metric-box">
              <div className="metric-box-top">
                <span className="metric-box-label">Source Authority ({(activeWeights.authority * 100).toFixed(0)}%)</span>
                <span className="metric-contribution">{formatContribution(activeScores.authority, activeWeights.authority)}</span>
              </div>
              <div className="metric-mid-val">
                <span>{formatScore(activeScores.authority)}</span>
                <span className="raw-tag">{activePaper.source || 'Semantic Scholar'}</span>
              </div>
              <div className="metric-bar-wrapper">
                <div 
                  className="metric-bar-fill auth-bar" 
                  style={{ width: `${Math.min((activeScores.authority || 0) * 100, 100)}%` }}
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
                style={{ width: `${(activeWeights.relevance * (activeScores.relevance || 0)) * 100}%` }}
                title={`Relevance: +${(activeWeights.relevance * (activeScores.relevance || 0)).toFixed(3)}`}
              />
              <div 
                className="stack-segment stack-cit" 
                style={{ width: `${(activeWeights.citation * (activeScores.citation || 0)) * 100}%` }}
                title={`Citation: +${(activeWeights.citation * (activeScores.citation || 0)).toFixed(3)}`}
              />
              <div 
                className="stack-segment stack-rec" 
                style={{ width: `${(activeWeights.recency * (activeScores.recency || 0)) * 100}%` }}
                title={`Recency: +${(activeWeights.recency * (activeScores.recency || 0)).toFixed(3)}`}
              />
              <div 
                className="stack-segment stack-auth" 
                style={{ width: `${(activeWeights.authority * (activeScores.authority || 0)) * 100}%` }}
                title={`Authority: +${(activeWeights.authority * (activeScores.authority || 0)).toFixed(3)}`}
              />
            </div>
            <div className="stack-legend">
              <span className="legend-item"><span className="legend-dot rel-dot" /> Relevance ({(activeWeights.relevance * 100).toFixed(0)}%)</span>
              <span className="legend-item"><span className="legend-dot cit-dot" /> Citation ({(activeWeights.citation * 100).toFixed(0)}%)</span>
              <span className="legend-item"><span className="legend-dot rec-dot" /> Recency ({(activeWeights.recency * 100).toFixed(0)}%)</span>
              <span className="legend-item"><span className="legend-dot auth-dot" /> Authority ({(activeWeights.authority * 100).toFixed(0)}%)</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
