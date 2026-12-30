import type { AuthSession } from './types';

const STORAGE_KEY = 'insurance-mall-auth-v3';

export function readSession(): AuthSession | null {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as Partial<AuthSession>;
    return typeof value.accessToken === 'string' && typeof value.user?.id === 'number'
      ? value as AuthSession : null;
  } catch {
    return null;
  }
}

export function saveSession(session: AuthSession): void {
  window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(session));
  window.localStorage.removeItem('insurance-mall-auth-v2');
}

export function clearSession(): void {
  window.sessionStorage.removeItem(STORAGE_KEY);
  window.localStorage.removeItem('insurance-mall-auth-v2');
}

