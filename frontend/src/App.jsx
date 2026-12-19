// App.jsx
// PURPOSE: Root component. Manages global state:
//   - sidebarOpen: whether the sidebar is expanded
//   - currentTask: the active research task being viewed
//   - history: list of all tasks submitted this session
//   - backendOk: whether the backend is reachable

import { useState, useEffect, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import Sidebar from './components/Sidebar';
import ParticleNetwork from './components/ParticleNetwork';
import HomePage from './pages/HomePage';
import ResearchPage from './pages/ResearchPage';
import AuthPage from './pages/AuthPage';
import {
  clearStoredAccessToken,
  createResearchTask,
  deleteResearchTask,
  getCurrentUser,
  getStoredAccessToken,
  listResearchTasks,
  logoutUser,
  storeAccessToken,
  checkHealth,
} from './services/api';
import './App.css';

export default function App() {
  const [accessToken, setAccessToken] = useState(getStoredAccessToken);
  const [authReady, setAuthReady] = useState(false);
  const [currentUser, setCurrentUser] = useState(null);
  const [authError, setAuthError] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [currentTask, setCurrentTask] = useState(null);
  const [history, setHistory]         = useState([]);
  const [isLoading, setIsLoading]     = useState(false);
  const [backendOk, setBackendOk]     = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsCheckLoading, setSettingsCheckLoading] = useState(false);
  const [settingsMessage, setSettingsMessage] = useState('');

  useEffect(() => {
    let active = true;
    if (!accessToken) {
      setCurrentUser(null);
      setAuthReady(true);
      return () => { active = false; };
    }

    setAuthReady(false);
    getCurrentUser()
      .then(user => {
        if (active) setCurrentUser(user);
      })
      .catch(error => {
        if (!active) return;
        clearStoredAccessToken();
        setAccessToken(null);
        setCurrentUser(null);
        setAuthError(error.message);
      })
      .finally(() => {
        if (active) setAuthReady(true);
      });

    return () => { active = false; };
  }, [accessToken]);

  useEffect(() => {
    if (!currentUser) {
      setHistory([]);
      return undefined;
    }
    let active = true;
    checkHealth()
      .then(async ok => {
        if (!active) return [];
        setBackendOk(ok);
        if (ok) return listResearchTasks(30);
        return [];
      })
      .then(tasks => {
        if (active) setHistory(tasks || []);
      })
      .catch(error => {
        if (active) {
          setBackendOk(false);
          setAuthError(error.message);
        }
      });
    return () => { active = false; };
  }, [currentUser]);

  useEffect(() => {
    const expireSession = () => {
      clearStoredAccessToken();
      setAccessToken(null);
      setCurrentUser(null);
      setCurrentTask(null);
      setHistory([]);
      setAuthError('Your session expired. Sign in again.');
    };
    window.addEventListener('auth-expired', expireSession);
    return () => window.removeEventListener('auth-expired', expireSession);
  }, []);

  // Called when user submits a research topic from HomePage
  const handleSubmit = async (topic, instructions, mode) => {
    setIsLoading(true);
    try {
      const task = await createResearchTask(topic, instructions, mode);
      setHistory(prev => [task, ...prev]);
      setCurrentTask(task);
    } catch (err) {
      console.error('Failed to create task:', err);
      alert(err.message);
    } finally {
      setIsLoading(false);
    }
  };

  // Called when user clicks "New Research" or sidebar item
  const handleNewResearch = () => setCurrentTask(null);
  const handleExplore = () => {
    setCurrentTask(null);
    window.setTimeout(() => document.getElementById('research-topic-input')?.focus(), 0);
  };
  const handleOpenLibrary = () => {
    setSidebarOpen(true);
    window.setTimeout(() => document.getElementById('sidebar-history')?.scrollIntoView({ behavior: 'smooth' }), 0);
  };
  const handleSettingsConnectionCheck = async () => {
    setSettingsCheckLoading(true);
    setSettingsMessage('');
    try {
      const available = await checkHealth();
      setBackendOk(available);
      setSettingsMessage(available
        ? 'The backend is responding and ready for research requests.'
        : 'The backend did not respond. Start the API server, then try again.');
    } catch (error) {
      setBackendOk(false);
      setSettingsMessage(error.message || 'Could not check the backend connection.');
    } finally {
      setSettingsCheckLoading(false);
    }
  };

  // When history item is clicked, update sidebar's active task
  const handleSelectTask = (task) => {
    setCurrentTask(task);
  };

  // Delete a task from history
  const handleDeleteTask = async (taskId) => {
    try {
      await deleteResearchTask(taskId);
      setHistory(prev => prev.filter(t => t.id !== taskId));
      if (currentTask?.id === taskId) setCurrentTask(null);
    } catch (err) {
      console.error('Failed to delete task:', err);
      alert(err.message);
    }
  };

  const handleAuthenticated = (session) => {
    storeAccessToken(session.access_token);
    setAuthError('');
    setAccessToken(session.access_token);
  };

  const handleLogout = async () => {
    try {
      await logoutUser();
    } catch (err) {
      console.error('Failed to invalidate server session:', err);
    } finally {
      clearStoredAccessToken();
      setAccessToken(null);
      setCurrentUser(null);
      setCurrentTask(null);
      setHistory([]);
    }
  };

  // Update a task in the history list (e.g., when it completes)
  const handleTaskUpdate = useCallback((updatedTask) => {
    setHistory(prev =>
      prev.map(t => t.id === updatedTask.id ? { ...t, ...updatedTask } : t)
    );
  }, []);

  if (!authReady) {
    return <main className="auth-page" role="status">Checking your sign-in…</main>;
  }
  if (!currentUser) {
    return <AuthPage onAuthenticated={handleAuthenticated} initialError={authError} />;
  }

  return (
    <div className="app-shell">
      {/* Dynamic AI Particle background */}
      <ParticleNetwork />

      {/* Sidebar */}
      <Sidebar
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(o => !o)}
        history={history}
        onSelectTask={handleSelectTask}
        onDeleteTask={handleDeleteTask}
        onNewResearch={handleNewResearch}
        onExplore={handleExplore}
        onShowLibrary={handleOpenLibrary}
        onOpenSettings={() => setSettingsOpen(true)}
        activeTaskId={currentTask?.id}
        user={currentUser}
        onLogout={handleLogout}
      />

      {/* Main content area — shifts right when sidebar opens */}
      <main className={`main-content ${sidebarOpen ? 'sidebar-open' : ''}`}>
        {/* Top bar */}
        <header className="top-bar">
          <div className="top-left">
            {!sidebarOpen && (
              <button
                id="open-sidebar-btn"
                className="open-sidebar-btn"
                onClick={() => setSidebarOpen(true)}
                type="button"
                aria-label="Open sidebar"
                aria-controls="app-sidebar"
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="16" height="16">
                  <line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/>
                </svg>
                Open sidebar
              </button>
            )}
            <div className="brand-lockup" aria-label="Deep Research Analysis">
              <span className="brand-orbit" aria-hidden="true">
                <svg viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="1.4">
                  <ellipse cx="16" cy="16" rx="12" ry="5.2" />
                  <ellipse cx="16" cy="16" rx="12" ry="5.2" transform="rotate(60 16 16)" />
                  <ellipse cx="16" cy="16" rx="12" ry="5.2" transform="rotate(120 16 16)" />
                  <circle cx="16" cy="16" r="2" fill="currentColor" stroke="none" />
                </svg>
              </span>
              <span>Deep Research Analysis</span>
            </div>
          </div>
          <div className="top-right">
            {!backendOk && (
              <span className="backend-badge offline" title="Backend is not reachable">⚠ Backend offline</span>
            )}
            <button
              id="settings-icon-btn"
              className="icon-btn top-icon"
              title="Settings"
              aria-label="Settings"
              aria-expanded={settingsOpen}
              aria-controls="application-settings"
              onClick={() => setSettingsOpen(open => !open)}
              type="button"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" width="18" height="18">
                <circle cx="12" cy="12" r="3"/>
                <path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/>
              </svg>
            </button>
            {settingsOpen && (
              <section id="application-settings" className="settings-popover" role="dialog" aria-label="Application settings">
                <div className="settings-popover-header">
                  <strong>Settings &amp; research details</strong>
                  <button
                    type="button"
                    className="settings-close"
                    onClick={() => setSettingsOpen(false)}
                    aria-label="Close settings"
                  >
                    ×
                  </button>
                </div>
                <div className="settings-status-row">
                  <span>Backend</span>
                  <strong className={backendOk ? 'settings-online' : 'settings-offline'}>
                    {backendOk ? 'Connected' : 'Offline'}
                  </strong>
                </div>
                <p className="settings-api-url">
                  API endpoint <code>{import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'}</code>
                </p>
                <button
                  type="button"
                  className="settings-check-btn"
                  onClick={handleSettingsConnectionCheck}
                  disabled={settingsCheckLoading}
                >
                  {settingsCheckLoading ? 'Checking connection…' : 'Recheck connection'}
                </button>
                {settingsMessage && <p className="settings-message" role="status">{settingsMessage}</p>}
                <div className="settings-details">
                  <h3>Research modes</h3>
                  <p><strong>Quick</strong> prioritizes a fast multi-source search and concise synthesis.</p>
                  <p><strong>Deep</strong> allows more time for retrieval, scoring, and a fuller evidence summary.</p>
                  <h3>Ranking weights</h3>
                  <p>Relevance 50%, citation impact 25%, recency 15%, and source authority 10%. Missing provider metadata is excluded and the remaining weights are renormalized.</p>
                  <p className="settings-managed-note">Search providers and model credentials are configured by the backend operator.</p>
                </div>
              </section>
            )}
          </div>
        </header>

        {/* Page content */}
        <AnimatePresence mode="wait">
          {currentTask ? (
            <motion.div
              key="research"
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -20 }}
              transition={{ duration: 0.3 }}
              style={{ width: '100%', height: '100%' }}
            >
              <ResearchPage task={currentTask} onNewResearch={handleNewResearch} onTaskUpdate={handleTaskUpdate} />
            </motion.div>
          ) : (
            <motion.div
              key="home"
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: 20 }}
              transition={{ duration: 0.3 }}
              style={{ width: '100%', height: '100%' }}
            >
              <HomePage onSubmit={handleSubmit} isLoading={isLoading} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}
