import { readSession, clearSession } from './auth';
import type { AuthSession, ChatHistory, ChatThread, InsuranceCategory, PlanInterrupt, Product, UserSummary } from './types';

const API_ORIGIN = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');
export const API_BASE = `${API_ORIGIN}/api/v1`;

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = 'ApiError';
  }
}

async function apiFetch(path: string, init: RequestInit = {}, publicRequest = false): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set('Content-Type', 'application/json');
  const session = publicRequest ? null : readSession();
  if (session) headers.set('Authorization', `Bearer ${session.accessToken}`);
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!response.ok) {
    if (response.status === 401 && session) {
      clearSession();
      window.dispatchEvent(new Event('auth-expired'));
    }
    const error = await response.json().catch(() => null);
    const message = typeof error?.detail === 'string' ? error.detail : error?.message;
    throw new ApiError(message ?? '请求失败，请稍后重试', response.status);
  }
  return response;
}

async function request<T>(path: string, init?: RequestInit, publicRequest = false): Promise<T> {
  const response = await apiFetch(path, init, publicRequest);
  return response.status === 204 ? undefined as T : response.json() as Promise<T>;
}

export async function login(username: string, password: string): Promise<AuthSession> {
  const result = await request<{ access_token: string; user: UserSummary }>(
    '/auth/login', { method: 'POST', body: JSON.stringify({ username, password }) }, true,
  );
  return { accessToken: result.access_token, user: result.user };
}

export async function register(username: string, email: string, password: string): Promise<AuthSession> {
  const result = await request<{ access_token: string; user: UserSummary }>(
    '/auth/register', { method: 'POST', body: JSON.stringify({ username, email, password }) }, true,
  );
  return { accessToken: result.access_token, user: result.user };
}

export function currentUser(): Promise<UserSummary> {
  return request<UserSummary>('/auth/me');
}

export function listProducts(category: InsuranceCategory | 'all', signal?: AbortSignal): Promise<Product[]> {
  const params = new URLSearchParams();
  if (category !== 'all') params.set('category', category);
  const query = params.toString();
  return request<Product[]>(`/products${query ? `?${query}` : ''}`, { signal }, true);
}

export function markPlanItemInsured(planId: string, itemId: string): Promise<unknown> {
  return request(`/insurance-plans/${encodeURIComponent(planId)}/items/${encodeURIComponent(itemId)}/insured`,
    { method: 'PATCH' });
}
export function getInsurancePlan(planId: string): Promise<unknown> {
  return request(`/insurance-plans/${encodeURIComponent(planId)}`);
}
export function listChatThreads(): Promise<ChatThread[]> {
  return request('/chat-threads');
}
export function createChatThread(title = '保险咨询'): Promise<ChatThread> {
  return request('/chat-threads', { method: 'POST', body: JSON.stringify({ title }) });
}
export function getChatHistory(threadId: string): Promise<ChatHistory> {
  return request(`/chat-threads/${threadId}/messages`);
}
export function renameChatThread(threadId: string, title: string): Promise<ChatThread> {
  return request(`/chat-threads/${threadId}`, { method: 'PATCH', body: JSON.stringify({ title }) });
}
export async function deleteChatThread(threadId: string): Promise<void> {
  await request(`/chat-threads/${threadId}`, { method: 'DELETE' });
}

interface StreamHandlers {
  onMessage: (chunk: string) => void;
  onAdditionalInfo?: (info: unknown) => void;
  onInterrupt?: (interrupt: PlanInterrupt) => void;
}

export async function streamChat(
  threadId: string, input: { message?: string; confirmation_id?: string }, handlers: StreamHandlers,
): Promise<void> {
  const response = await apiFetch('/chat', {
    method: 'POST', body: JSON.stringify({ thread_id: threadId, ...input }),
  });
  if (!response.body) throw new ApiError('消息发送失败', response.status);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? '';
      parts.forEach((part) => handleEvent(part, handlers));
    }
    if (buffer.trim()) handleEvent(buffer, handlers);
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

function handleEvent(text: string, handlers: StreamHandlers) {
  const lines = text.split(/\r?\n/);
  const event = lines.find((line) => line.startsWith('event:'))?.slice(6).trim();
  const data = lines.filter((line) => line.startsWith('data:')).map((line) => line.slice(5).trimStart()).join('\n');
  if (!data) return;
  let value: unknown = data;
  try { value = JSON.parse(data); } catch { /* SSE can contain plain text */ }
  if (event === 'message') handlers.onMessage(typeof value === 'string' ? value : JSON.stringify(value));
  if (event === 'error') {
    const message = typeof value === 'string' ? value : (value as { message?: string })?.message;
    throw new ApiError(message ?? '服务暂时不可用', 503);
  }
  if (event === 'sources' && Array.isArray(value)) {
    handlers.onAdditionalInfo?.({ type: 'clause_sources', sources: value.map((s) => ({
      ...s, source_id: s.id, clause_no: s.clause_number,
    })) });
  }
  if (event === 'confirmation' && value && typeof value === 'object') {
    const data = value as { id: string; plan: unknown };
    handlers.onInterrupt?.({ confirmationId: data.id, plan: data.plan,
      confirm_info: '确认保存保险方案', action: ['approve', 'reject'] });
  }
  if (event === 'additional_info') handlers.onAdditionalInfo?.(value);
}

