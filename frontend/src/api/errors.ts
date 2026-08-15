/**
 * Error taxonomy for the API layer.
 *
 * Every failure mode the UI must distinguish gets its own `kind`, so
 * components can render an accurate message instead of a generic "something
 * went wrong". Crucially, none of these ever resolve to fallback data.
 */

export type ApiErrorKind =
  /** Could not reach the backend at all (server down, proxy misconfigured). */
  | 'network'
  /** The request exceeded API_TIMEOUT_MS. */
  | 'timeout'
  /** Backend responded 404 — e.g. an unknown spatial unit. */
  | 'not-found'
  /** Any other non-2xx response. */
  | 'http'
  /** 2xx, but the body was not JSON or did not match the expected contract. */
  | 'malformed'
  /** The request was deliberately aborted (component unmounted, refetch). */
  | 'aborted';

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status?: number;
  /** `detail` from FastAPI's HTTPException body, when present. */
  readonly detail?: string;

  constructor(
    kind: ApiErrorKind,
    message: string,
    options: { status?: number; detail?: string; cause?: unknown } = {},
  ) {
    super(message, { cause: options.cause });
    this.name = 'ApiError';
    this.kind = kind;
    this.status = options.status;
    this.detail = options.detail;
  }

  /** Human-readable headline suitable for an error panel title. */
  get title(): string {
    switch (this.kind) {
      case 'network':
        return 'Backend unreachable';
      case 'timeout':
        return 'Request timed out';
      case 'not-found':
        return 'Not found';
      case 'malformed':
        return 'Unexpected response';
      case 'aborted':
        return 'Request cancelled';
      case 'http':
      default:
        return this.status ? `Request failed (${this.status})` : 'Request failed';
    }
  }

  /** Retrying a malformed/404 response without a backend change is pointless. */
  get isRetryable(): boolean {
    return this.kind === 'network' || this.kind === 'timeout' || this.kind === 'http';
  }
}

export function toApiError(error: unknown): ApiError {
  if (error instanceof ApiError) return error;
  if (error instanceof Error) {
    return new ApiError('network', error.message, { cause: error });
  }
  return new ApiError('network', 'Unknown error', { cause: error });
}
