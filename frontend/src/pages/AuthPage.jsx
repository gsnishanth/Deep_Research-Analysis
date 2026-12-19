import { useState } from 'react';
import { requestSignupCode, signIn, verifySignupCode } from '../services/api';
import '../styles/AuthPage.css';

function PasswordVisibilityToggle({ visible, onToggle, label }) {
  return (
    <button
      type="button"
      className="password-visibility-toggle"
      aria-label={visible ? `Hide ${label}` : `Show ${label}`}
      aria-pressed={visible}
      title={visible ? `Hide ${label}` : `Show ${label}`}
      onClick={onToggle}
    >
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
        <path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Z" />
        {visible ? <circle cx="12" cy="12" r="2.5" /> : <path d="m4 4 16 16" />}
      </svg>
    </button>
  );
}

export default function AuthPage({ onAuthenticated, initialError = '' }) {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [passwordVisible, setPasswordVisible] = useState(false);
  const [confirmPasswordVisible, setConfirmPasswordVisible] = useState(false);
  const [code, setCode] = useState('');
  const [action, setAction] = useState('signin');
  const [step, setStep] = useState('form');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState(initialError);

  const handleSignIn = async (event) => {
    event.preventDefault();
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const session = await signIn(email.trim(), password);
      onAuthenticated(session);
    } catch (signInError) {
      setError(signInError.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRequestSignupCode = async (event) => {
    event?.preventDefault();
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const response = await requestSignupCode(email.trim(), password, confirmPassword);
      setStep('verification');
      setMessage(response.message);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const handleVerifySignupCode = async (event) => {
    event.preventDefault();
    setBusy(true);
    setError('');
    try {
      const session = await verifySignupCode(email.trim(), code.trim());
      onAuthenticated(session);
    } catch (verificationError) {
      setError(verificationError.message);
    } finally {
      setBusy(false);
    }
  };

  const selectAction = (nextAction) => {
    if (action === nextAction) return;
    setAction(nextAction);
    setStep('form');
    setPassword('');
    setConfirmPassword('');
    setPasswordVisible(false);
    setConfirmPasswordVisible(false);
    setCode('');
    setMessage('');
    setError('');
  };

  const description = step === 'verification'
    ? `Enter the six-digit verification code sent to ${email.trim()}.`
    : action === 'signin'
      ? 'Sign in with your email address and password.'
      : 'Create your account, then verify your email address.';

  return (
    <main className="auth-page">
      <section className="auth-form-panel">
        <section className="auth-card" aria-labelledby="auth-title">
        <div className="auth-brand-mark" aria-hidden="true">
          <svg viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="1.4">
            <ellipse cx="16" cy="16" rx="12" ry="5.2" />
            <ellipse cx="16" cy="16" rx="12" ry="5.2" transform="rotate(60 16 16)" />
            <ellipse cx="16" cy="16" rx="12" ry="5.2" transform="rotate(120 16 16)" />
            <circle cx="16" cy="16" r="2.1" fill="currentColor" stroke="none" />
          </svg>
        </div>
        <p className="auth-eyebrow">Deep Research Analysis</p>
        <h1 id="auth-title">
          {step === 'verification'
            ? 'Verify your email'
            : action === 'signin'
              ? 'Welcome back'
              : 'Create your account'}
        </h1>
        <p className="auth-description">{description}</p>

        {step === 'form' ? (
          <>
            <div className="auth-action-switch" role="group" aria-label="Account action">
              <button
                type="button"
                className={action === 'signin' ? 'selected' : ''}
                aria-pressed={action === 'signin'}
                onClick={() => selectAction('signin')}
              >
                Sign in
              </button>
              <button
                type="button"
                className={action === 'signup' ? 'selected' : ''}
                aria-pressed={action === 'signup'}
                onClick={() => selectAction('signup')}
              >
                Create account
              </button>
            </div>
            <form onSubmit={action === 'signin' ? handleSignIn : handleRequestSignupCode}>
              <label className="auth-label" htmlFor="auth-email">Email address</label>
              <div className="auth-email-field">
                <span className="auth-email-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                    <rect x="3" y="5" width="18" height="14" rx="2" />
                    <path d="m3 7 9 6 9-6" />
                  </svg>
                </span>
                <input
                  id="auth-email"
                  type="email"
                  autoComplete="email"
                  maxLength={254}
                  required
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  placeholder="Email address"
                />
              </div>
              <label className="auth-label auth-password-label" htmlFor="auth-password">Password</label>
              <div className="auth-password-field">
                <span className="auth-password-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                    <rect x="4" y="10" width="16" height="11" rx="2" />
                    <path d="M8 10V7a4 4 0 0 1 8 0v3" />
                  </svg>
                </span>
                <input
                  id="auth-password"
                  type={passwordVisible ? 'text' : 'password'}
                  autoComplete={action === 'signup' ? 'new-password' : 'current-password'}
                  minLength={8}
                  maxLength={128}
                  required
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder="Password"
                />
                <PasswordVisibilityToggle
                  visible={passwordVisible}
                  onToggle={() => setPasswordVisible((visible) => !visible)}
                  label="password"
                />
              </div>
              {action === 'signup' && (
                <>
                  <label className="auth-label auth-password-label" htmlFor="auth-confirm-password">
                    Confirm password
                  </label>
                  <div className="auth-password-field">
                    <span className="auth-password-icon" aria-hidden="true">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                        <rect x="4" y="10" width="16" height="11" rx="2" />
                        <path d="M8 10V7a4 4 0 0 1 8 0v3" />
                      </svg>
                    </span>
                    <input
                      id="auth-confirm-password"
                      type={confirmPasswordVisible ? 'text' : 'password'}
                      autoComplete="new-password"
                      minLength={8}
                      maxLength={128}
                      required
                      value={confirmPassword}
                      onChange={(event) => setConfirmPassword(event.target.value)}
                      placeholder="Confirm password"
                    />
                    <PasswordVisibilityToggle
                      visible={confirmPasswordVisible}
                      onToggle={() => setConfirmPasswordVisible((visible) => !visible)}
                      label="confirmed password"
                    />
                  </div>
                  <p className="auth-password-hint">Use at least 8 characters.</p>
                </>
              )}
              <button className="auth-submit" type="submit" disabled={busy}>
                {busy
                  ? action === 'signin' ? 'Signing in…' : 'Sending verification code…'
                  : action === 'signin' ? 'Sign in' : 'Create account'}
              </button>
            </form>
          </>
        ) : (
          <form onSubmit={handleVerifySignupCode}>
            <label className="auth-label" htmlFor="auth-code">Six-digit code</label>
            <input
              id="auth-code"
              type="text"
              inputMode="numeric"
              autoComplete="one-time-code"
              pattern="[0-9]{6}"
              maxLength={6}
              required
              value={code}
              onChange={(event) => setCode(event.target.value.replace(/\D/g, '').slice(0, 6))}
              placeholder="000000"
            />
            <button className="auth-submit" type="submit" disabled={busy || code.length !== 6}>
              {busy ? 'Verifying…' : 'Verify and create account'}
            </button>
            <div className="auth-secondary-actions">
              <button type="button" onClick={handleRequestSignupCode} disabled={busy}>Resend code</button>
              <button
                type="button"
                onClick={() => {
                  setStep('form');
                  setCode('');
                  setError('');
                  setMessage('');
                }}
                disabled={busy}
              >
                Back
              </button>
            </div>
          </form>
        )}

        {message && <p className="auth-message" role="status">{message}</p>}
        {error && <p className="auth-error" role="alert">{error}</p>}
        {step === 'verification' && (
          <p className="auth-footnote">The code expires after 10 minutes and can be used once.</p>
        )}
        </section>
      </section>
      <aside className="auth-preview-panel" aria-label="Research platform preview">
        <div className="auth-preview-card">
          <p className="preview-eyebrow">Deep research platform · verified knowledge</p>
          <h2>Evidence, organized for better decisions</h2>
          <div className="preview-stats">
            <div><strong>03</strong><span>Research sources</span><small>Scholar, arXiv, web</small></div>
            <div><strong>04</strong><span>Ranking signals</span><small>Transparent scoring</small></div>
            <div><strong>Live</strong><span>Research synthesis</span><small>Updated as it runs</small></div>
          </div>
          <div className="preview-visuals" aria-hidden="true">
            <div className="preview-chart preview-line-chart">
              <span>Source coverage</span>
              <svg viewBox="0 0 150 56" fill="none">
                <path d="M5 47C23 43 29 32 48 36s26-19 44-15 26 12 48-14" />
                <circle cx="140" cy="7" r="3" />
              </svg>
            </div>
            <div className="preview-chart preview-source-list">
              <span>Evidence sources</span>
              <i>Semantic Scholar</i><i>arXiv preprints</i><i>Web research</i>
            </div>
            <div className="preview-chart preview-bar-chart">
              <span>Ranking signals</span>
              <div>{[38, 62, 46, 78, 56, 88, 66].map((height, index) => <i key={index} style={{ height: `${height}%` }} />)}</div>
            </div>
          </div>
          <div className="preview-badges">
            <span>✓ Source-linked</span><span>◎ Citation-aware</span><span>↗ Exportable</span>
          </div>
        </div>
      </aside>
    </main>
  );
}
