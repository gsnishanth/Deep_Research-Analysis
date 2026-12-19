// pages/HomePage.jsx
// PURPOSE: The main landing page — the "Let's jump in, Deepak" screen.
// This is what the user sees before submitting their first research query.
// It contains the centered heading, subtitle chips, and the research input bar.

import { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import '../styles/HomePage.css';

const MicIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" width="22" height="22">
    <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
    <path d="M19 10v2a7 7 0 0 1-14 0v-2" /><line x1="12" y1="19" x2="12" y2="23" />
    <line x1="8" y1="23" x2="16" y2="23" />
  </svg>
);

const ArrowIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" width="22" height="22">
    <line x1="5" y1="12" x2="19" y2="12" /><polyline points="12 5 19 12 12 19" />
  </svg>
);

const PlusIcon = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" width="22" height="22">
    <line x1="12" y1="5" x2="12" y2="19" /><line x1="5" y1="12" x2="19" y2="12" />
  </svg>
);

const SUGGESTION_CHIPS = [
  { emoji: '🧬', label: 'CRISPR gene editing breakthroughs' },
  { emoji: '🤖', label: 'Large language models 2026' },
  { emoji: '🌍', label: 'Climate change mitigation strategies' },
  { emoji: '⚛️', label: 'Quantum computing progress' },
  { emoji: '💊', label: 'mRNA vaccine technology' },
];

export default function HomePage({ onSubmit, isLoading }) {
  const [topic, setTopic] = useState('');
  const [instructions, setInstructions] = useState('');
  const [showInstructions, setShowInstructions] = useState(false);
  const [mode, setMode] = useState('quick');
  const [voiceMessage, setVoiceMessage] = useState('');
  const recognitionRef = useRef(null);

  useEffect(() => () => recognitionRef.current?.stop(), []);

  const handleSubmit = () => {
    const trimmed = topic.trim();
    if (!trimmed || isLoading) return;
    onSubmit(trimmed, instructions.trim(), mode);
    setTopic('');
    setInstructions('');
    setShowInstructions(false);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleChipClick = (label) => {
    setTopic(label);
  };

  const handleVoiceInput = () => {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      recognitionRef.current = null;
      setVoiceMessage('');
      return;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceMessage('Voice input is not supported by this browser.');
      return;
    }

    const recognition = new SpeechRecognition();
    recognition.lang = navigator.language || 'en-US';
    recognition.interimResults = false;
    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript.trim();
      setTopic((current) => `${current} ${transcript}`.trim());
      setVoiceMessage('');
    };
    recognition.onerror = () => setVoiceMessage('Voice input could not be completed. Try again.');
    recognition.onend = () => {
      recognitionRef.current = null;
      setVoiceMessage((message) => message === 'Listening…' ? '' : message);
    };

    recognitionRef.current = recognition;
    setVoiceMessage('Listening…');
    try {
      recognition.start();
    } catch {
      recognitionRef.current = null;
      setVoiceMessage('Voice input could not start. Check microphone permissions and try again.');
    }
  };

  return (
    <div className="home-page">
      {/* Greeting */}

      <motion.div
        className="greeting"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
      >
        <h1 className="greeting-title">Let's dive in </h1>
        <p className="greeting-subtitle">Ask anything. I'll research and rank insights across academic papers and the web.</p>
      </motion.div>


      {/* Suggestion chips */}
      <motion.div 
        className="chips"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.1 }}
      >
        {SUGGESTION_CHIPS.map((chip) => (
          <button
            key={chip.label}
            type="button"
            className="chip"
            aria-label={`Use suggested topic: ${chip.label}`}
            onClick={() => handleChipClick(chip.label)}
          >
            <span>{chip.emoji}</span>
            <span>{chip.label}</span>
          </button>
        ))}
      </motion.div>

      {/* Research input */}
      <motion.div 
        className="input-wrapper"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.2 }}
      >
        <div className={`input-box ${isLoading ? 'loading' : ''}`}>
          {/* Left: attach / instructions toggle */}
          <button
            type="button"
            className="input-btn left-btn"
            onClick={() => setShowInstructions(!showInstructions)}
            title="Add specific instructions"
            aria-label={showInstructions ? 'Hide research instructions' : 'Add research instructions'}
            aria-expanded={showInstructions}
            aria-controls="research-instructions-input"
          >
            <PlusIcon />
          </button>

          {/* Main textarea */}
          <textarea
            id="research-topic-input"
            className="topic-input"
            placeholder="Ask a research question…"
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={1}
            disabled={isLoading}
          />

          {/* Right controls */}
          <div className="input-right">
            <div className="mode-selector" role="group" aria-label="Research mode">
              <button
                type="button"
                className={`mode-option ${mode === 'quick' ? 'mode-option-active' : ''}`}
                onClick={() => setMode('quick')}
                aria-pressed={mode === 'quick'}
                title="Quick research"
              >
                Quick
              </button>
              <button
                type="button"
                className={`mode-option ${mode === 'deep' ? 'mode-option-active' : ''}`}
                onClick={() => setMode('deep')}
                aria-pressed={mode === 'deep'}
                title="Deep, multi-source research"
              >
                Deep
              </button>
            </div>
            <button
              type="button"
              className="input-btn mic-btn"
              title="Voice input"
              aria-label={recognitionRef.current ? 'Stop voice input' : 'Start voice input'}
              aria-pressed={Boolean(recognitionRef.current)}
              onClick={handleVoiceInput}
              disabled={isLoading}
            >
              <MicIcon />
            </button>
            <button
              type="button"
              className={`send-btn ${topic.trim() && !isLoading ? 'active' : ''}`}
              onClick={handleSubmit}
              disabled={!topic.trim() || isLoading}
              title="Start research"
              aria-label="Start research"
            >
              {isLoading
                ? <span className="spinner" style={{ width: 16, height: 16 }} />
                : <><span>Search</span><ArrowIcon /></>
              }
            </button>
          </div>
        </div>

        {voiceMessage && <p className="voice-status" role="status">{voiceMessage}</p>}

        {/* Optional instructions panel */}
        {showInstructions && (
          <motion.div 
            className="instructions-panel"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
          >
            <textarea
              id="research-instructions-input"
              className="instructions-input"
              placeholder="Add specific instructions (e.g. 'Focus only on 2023–2024 papers', 'Explain like I'm 5')…"
              value={instructions}
              onChange={(e) => setInstructions(e.target.value)}
              rows={2}
            />
          </motion.div>
        )}
      </motion.div>

      <motion.div
        className="source-proof"
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.3 }}
      >
        <span className="source-proof-label">Research sources</span>
        <span>◉ Semantic Scholar</span><span>◌ arXiv</span><span>✦ Tavily</span>
      </motion.div>
      <p className="disclaimer">
        Quick mode is faster. Deep mode spends more time verifying evidence across sources.
      </p>
    </div>
  );
}
