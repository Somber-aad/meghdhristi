/**
 * Map layer registry.
 *
 * The map is composed from this list rather than from hardcoded children, so
 * adding a future climate grid or raster overlay is a registry entry plus a
 * renderer — not a rewrite of TwinMap.
 *
 * A layer whose `capability` is not implemented renders no geometry and is
 * shown in the controls as disabled, with the reason. Layers are never drawn
 * from invented data.
 */

import type { CapabilityId } from '@/api/capabilities';

export type MapLayerId =
  | 'aoi'
  | 'observed'
  | 'prediction'
  | 'hazard'
  | 'risk';

export interface MapLayerDefinition {
  id: MapLayerId;
  label: string;
  description: string;
  /**
   * `null` means the layer is satisfied by the twin-state response itself
   * (the AOI geometry). Otherwise it depends on a declared capability.
   */
  capability: CapabilityId | null;
  /** Whether it starts switched on when data is available. */
  defaultVisible: boolean;
}

export const MAP_LAYERS: MapLayerDefinition[] = [
  {
    id: 'aoi',
    label: 'Study area (AOI)',
    description:
      'Canonical Greater Mumbai boundary, served as GeoJSON inside the Digital Twin state response.',
    capability: null,
    defaultVisible: true,
  },
  {
    id: 'observed',
    label: 'Observed climate',
    description:
      'Observed rainfall / temperature / humidity rendered over the AOI.',
    capability: 'timeseries.observed',
    defaultVisible: false,
  },
  {
    id: 'prediction',
    label: 'Rainfall prediction',
    description: 'Model-predicted next-day rainfall surface.',
    capability: 'rainfall.prediction',
    defaultVisible: false,
  },
  {
    id: 'hazard',
    label: 'Flood hazard',
    description: 'Modelled flood hazard extent and depth.',
    capability: 'flood.risk',
    defaultVisible: false,
  },
  {
    id: 'risk',
    label: 'Risk & exposure',
    description: 'Population-weighted flood risk.',
    capability: 'flood.risk',
    defaultVisible: false,
  },
];
