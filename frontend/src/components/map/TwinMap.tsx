import { useState } from 'react';
import { BaseMap } from './BaseMap';
import { AOILayer } from './AOILayer';
import { MapControls } from './MapControls';
import { MAP_LAYERS, type MapLayerId } from './layers';
import { StateBlock } from '@/components/ui/StateBlock';
import { useTwinState } from '@/hooks/useTwinState';
import { resolveViewState } from '@/lib/viewState';
import styles from './TwinMap.module.css';

const DEFAULT_ACTIVE = new Set<MapLayerId>(
  MAP_LAYERS.filter((l) => l.defaultVisible).map((l) => l.id),
);

/**
 * Layer-based twin map: BaseMap + AOILayer today, with ObservedLayer /
 * PredictionLayer / HazardLayer / RiskLayer registered in `layers.ts` for
 * when their backing capability ships. Composition happens through the
 * registry so a future layer is additive, not a rewrite.
 */
export function TwinMap({ height }: { height?: string }) {
  const query = useTwinState();
  const [activeLayers, setActiveLayers] = useState(DEFAULT_ACTIVE);

  const state = resolveViewState({
    isLoading: query.isPending,
    isError: query.isError,
    error: query.error,
    data: query.data,
  });

  function toggleLayer(id: MapLayerId) {
    setActiveLayers((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  if (state !== 'success') {
    return (
      <div className={styles.placeholder} style={height ? { height } : undefined}>
        <StateBlock
          state={state}
          size="lg"
          title={
            state === 'loading'
              ? 'Loading study area…'
              : state === 'error'
                ? 'Could not load the study area'
                : 'Study area unavailable'
          }
          message={
            state === 'loading'
              ? 'Fetching the Greater Mumbai AOI from the Digital Twin state.'
              : undefined
          }
          error={query.error}
          onRetry={() => void query.refetch()}
        />
      </div>
    );
  }

  return (
    <div className={styles.container} style={height ? { height } : undefined}>
      <BaseMap>
        {activeLayers.has('aoi') && (
          <AOILayer
            geometry={query.data!.spatialUnit.geometry}
            bbox={query.data!.spatialUnit.bbox}
          />
        )}
      </BaseMap>
      <MapControls activeLayers={activeLayers} onToggle={toggleLayer} />
    </div>
  );
}
