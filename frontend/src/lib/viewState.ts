/**
 * The five states every data-bearing surface in this app must be able to show.
 *
 * These are deliberately distinct. Collapsing `pending` into `unavailable`, or
 * `unavailable` into `error`, would misrepresent the system: "the source is
 * approved but not yet supplied" is a different fact from "this capability has
 * not been built" and from "the request failed".
 */

import type { ApiError } from '@/api/errors';
import type { StateStatus } from '@/api/types';

export type ViewState =
  /** Request in flight. */
  | 'loading'
  /** Request failed. */
  | 'error'
  /** Backend responded, but the value is legitimately not yet supplied. */
  | 'pending'
  /** The capability itself does not exist yet. */
  | 'unavailable'
  /** Real data present. */
  | 'success';

export interface ViewStateInput<T> {
  isLoading: boolean;
  isError: boolean;
  error?: ApiError | null;
  data?: T | undefined;
}

/** Map a react-query result onto a `ViewState`. */
export function resolveViewState<T>(input: ViewStateInput<T>): ViewState {
  if (input.isLoading) return 'loading';
  if (input.isError) return 'error';
  if (input.data === undefined || input.data === null) return 'unavailable';
  return 'success';
}

/**
 * Map a Digital Twin record status onto a `ViewState`.
 *
 * `available` becomes `success` only when a value is genuinely present; the
 * backend guarantees that pairing, and `parsers.ts` re-verifies it.
 */
export function viewStateFromRecordStatus(
  status: StateStatus | undefined,
): ViewState {
  switch (status) {
    case 'available':
      return 'success';
    case 'pending':
      return 'pending';
    case 'unavailable':
      return 'unavailable';
    default:
      return 'unavailable';
  }
}

export const VIEW_STATE_LABEL: Record<ViewState, string> = {
  loading: 'Loading',
  error: 'Error',
  pending: 'Pending',
  unavailable: 'Unavailable',
  success: 'Available',
};
