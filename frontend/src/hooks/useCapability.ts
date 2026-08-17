/**
 * Resolves a declared backend capability to a renderable view state.
 *
 * For a `not-implemented` capability this performs NO network request and
 * returns `unavailable` together with the descriptor, so the UI can explain
 * precisely which contract is missing and why — instead of showing a spinner
 * that will never resolve, or inventing data.
 */

import { getCapability, type CapabilityDescriptor, type CapabilityId } from '@/api/capabilities';
import type { ViewState } from '@/lib/viewState';

export interface CapabilityResult {
  descriptor: CapabilityDescriptor;
  /** `'unavailable'` for anything not yet implemented on the backend. */
  state: Extract<ViewState, 'unavailable' | 'success'>;
  isImplemented: boolean;
}

export function useCapability(id: CapabilityId): CapabilityResult {
  const descriptor = getCapability(id);
  const isImplemented = descriptor.status === 'integrated';

  return {
    descriptor,
    state: isImplemented ? 'success' : 'unavailable',
    isImplemented,
  };
}
