// services/api.js
// PURPOSE: Centralized API client for talking to our FastAPI backend.
// All fetch calls live here — components never call fetch() directly.
// This way if the backend URL changes, we fix it in one place.

const BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const AUTH_TOKEN_KEY = 'deep_research_access_token';

export function getStoredAccessToken() {
  return localStorage.getItem(AUTH_TOKEN_KEY);
}

export function storeAccessToken(token) {
  localStorage.setItem(AUTH_TOKEN_KEY, token);
}

export function clearStoredAccessToken() {
  localStorage.removeItem(AUTH_TOKEN_KEY);
}

async function request(url, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = getStoredAccessToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);

  const response = await fetch(url, { ...options, headers });
  if (response.status === 401 && token) {
    window.dispatchEvent(new Event('auth-expired'));
  }
  return response;
}

async function errorFromResponse(response, fallback) {
  const body = await response.json().catch(() => ({}));
  const detail = typeof body.detail === 'string' ? body.detail : fallback;
  return new Error(detail);
}

export async function signIn(email, password) {
  const res = await fetch(`${BASE_URL}/api/auth/signin`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw await errorFromResponse(res, 'Could not sign in.');
  return res.json();
}

export async function requestSignupCode(email, password, confirmPassword) {
  const res = await fetch(`${BASE_URL}/api/auth/signup/request-code`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password, confirm_password: confirmPassword }),
  });
  if (!res.ok) throw await errorFromResponse(res, 'Could not send an email verification code.');
  return res.json();
}

export async function verifySignupCode(email, code) {
  const res = await fetch(`${BASE_URL}/api/auth/verify-code`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, code }),
  });
  if (!res.ok) throw await errorFromResponse(res, 'Could not verify your email address.');
  return res.json();
}

export async function getCurrentUser() {
  const res = await request(`${BASE_URL}/api/auth/me`);
  if (!res.ok) throw await errorFromResponse(res, 'Could not verify your session.');
  return res.json();
}

export async function logoutUser() {
  const res = await request(`${BASE_URL}/api/auth/logout`, { method: 'POST' });
  if (!res.ok && res.status !== 204) {
    throw await errorFromResponse(res, 'Could not sign out.');
  }
}

/**
 * Fetch all past research tasks (for sidebar history on page load).
 */
export async function listResearchTasks(limit = 20) {
  const res = await request(`${BASE_URL}/api/research/?limit=${limit}`);
  if (!res.ok) throw await errorFromResponse(res, 'Failed to list research tasks.');
  return res.json();
}

/**
 * Submit a new research topic.
 * Returns the task object with an `id` to poll for results.
 */
export async function createResearchTask(topic, instructions = '', mode = 'quick') {
  const res = await request(`${BASE_URL}/api/research/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ topic, instructions: instructions || null, mode }),
  });
  if (!res.ok) throw await errorFromResponse(res, 'Failed to create research task.');
  return res.json();
}

/**
 * Poll the status and results of a research task by ID.
 * Status can be: "pending" | "processing" | "completed" | "failed"
 */
export async function getResearchTask(taskId) {
  const res = await request(`${BASE_URL}/api/research/${taskId}`);
  if (!res.ok) throw await errorFromResponse(res, 'Failed to fetch research task.');
  return res.json();
}

/**
 * Delete a research task from the database.
 */
export async function deleteResearchTask(taskId) {
  const res = await request(`${BASE_URL}/api/research/${taskId}`, { method: 'DELETE' });
  if (!res.ok && res.status !== 204) {
    throw await errorFromResponse(res, 'Failed to delete research task.');
  }
}

/**
 * Check if the backend is reachable.
 */
export async function checkHealth() {
  const res = await fetch(`${BASE_URL}/health`);
  return res.ok;
}
