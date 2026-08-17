/**
 * The single place this application talks to the network.
 *
 * Components never call `fetch` directly — they go through hooks, which go
 * through the resource modules (`twin.ts`), which go through this client.
 */

import { API_BASE_URL, API_TIMEOUT_MS } from '@/config/env';
import { ApiError } from './errors';
import type { ApiErrorBody } from './types';

export interface RequestOptions {
  /** Caller-supplied abort signal, combined with the internal timeout. */
  signal?: AbortSignal;
  timeoutMs?: number;
}

function buildUrl(path: string): string {
  const base = API_BASE_URL.endsWith('/') ? API_BASE_URL.slice(0, -1) : API_BASE_URL;
  const suffix = path.startsWith('/') ? path : `/${path}`;
  return `${base}${suffix}`;
}

/** Best-effort extraction of FastAPI's `{"detail": "..."}`. Never throws. */
async function readErrorDetail(response: Response): Promise<string | undefined> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === 'object' && 'detail' in body) {
      const detail = (body as ApiErrorBody).detail;
      if (typeof detail === 'string') return detail;
    }
  } catch {
    /* Non-JSON error bodies are expected; fall through. */
  }
  return undefined;
}

/**
 * Perform a GET and return the decoded JSON body as `unknown`.
 *
 * Returning `unknown` is deliberate: callers are forced through a runtime
 * parser (see `parsers.ts`) rather than asserting a type onto whatever the
 * server happened to send.
 */
export async function getJson(
  path: string,
  options: RequestOptions = {},
): Promise<unknown> {
  const timeoutMs = options.timeoutMs ?? API_TIMEOUT_MS;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort('timeout'), timeoutMs);

  const onExternalAbort = () => controller.abort('external');
  options.signal?.addEventListener('abort', onExternalAbort, { once: true });

  let response: Response;
  try {
    response = await fetch(buildUrl(path), {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });
  } catch (cause) {
    // An abort surfaces here as a DOMException; distinguish *why* it aborted.
    if (controller.signal.aborted) {
      if (options.signal?.aborted) {
        throw new ApiError('aborted', 'Request cancelled', { cause });
      }
      throw new ApiError(
        'timeout',
        `No response from the backend within ${timeoutMs}ms.`,
        { cause },
      );
    }
    throw new ApiError(
      'network',
      'Could not reach the backend API. Is the FastAPI server running?',
      { cause },
    );
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener('abort', onExternalAbort);
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response);
    throw new ApiError(
      response.status === 404 ? 'not-found' : 'http',
      detail ?? `Backend responded with HTTP ${response.status}.`,
      { status: response.status, detail },
    );
  }

  try {
    return (await response.json()) as unknown;
  } catch (cause) {
    throw new ApiError('malformed', 'Backend response was not valid JSON.', {
      status: response.status,
      cause,
    });
  }
}

/**
 * Perform a POST with a JSON body and return the decoded JSON body as
 * `unknown`. Same timeout/abort/error-mapping behaviour as `getJson`.
 */
export async function postJson(
  path: string,
  body: unknown,
  options: RequestOptions = {},
): Promise<unknown> {
  const timeoutMs = options.timeoutMs ?? API_TIMEOUT_MS;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort('timeout'), timeoutMs);

  const onExternalAbort = () => controller.abort('external');
  options.signal?.addEventListener('abort', onExternalAbort, { once: true });

  let response: Response;
  try {
    response = await fetch(buildUrl(path), {
      method: 'POST',
      headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
  } catch (cause) {
    if (controller.signal.aborted) {
      if (options.signal?.aborted) {
        throw new ApiError('aborted', 'Request cancelled', { cause });
      }
      throw new ApiError(
        'timeout',
        `No response from the backend within ${timeoutMs}ms.`,
        { cause },
      );
    }
    throw new ApiError(
      'network',
      'Could not reach the backend API. Is the FastAPI server running?',
      { cause },
    );
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener('abort', onExternalAbort);
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response);
    throw new ApiError(
      response.status === 404 ? 'not-found' : 'http',
      detail ?? `Backend responded with HTTP ${response.status}.`,
      { status: response.status, detail },
    );
  }

  try {
    return (await response.json()) as unknown;
  } catch (cause) {
    throw new ApiError('malformed', 'Backend response was not valid JSON.', {
      status: response.status,
      cause,
    });
  }
}
