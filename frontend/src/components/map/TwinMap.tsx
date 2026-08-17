import { useState } from 'react';
import { BaseMap } from './BaseMap';
import { AOILayer } from './AOILayer';
import { ClimateAOILayer } from './ClimateAOILayer';
import { MapControls } from './MapControls';
import { MAP_LAYERS, type MapLayerId } from './layers';
import { StateBlock } from '@/components/ui/StateBlock';
import { useTwinState } from '@/hooks/useTwinState';
import { useTimeseries, useRainfallPrediction } from '@/hooks/useRainfall';
import { resolveViewState } from '@/lib/viewState';
import { formatDate, formatValue } from '@/lib/format';
import styles from './TwinMap.module.css';

const DEFAULT_ACTIVE = new Set<MapLayerId>(
  MAP_LAYERS.filter((l) => l.defaultVisible).map((l) => l.id),
);

// Normalises fill intensity only — Mumbai monsoon days routinely exceed this,
// so it is a display scale, not a claim about a maximum possible value.
const RAINFALL_INTENSITY_SCALE_MM = 50;

/**
 * Layer-based twin map: BaseMap + AOILayer + ClimateAOILayer, composed
 * through the `layers.ts` registry so a future spatial layer is additive.
 *
 * "Observed climate" and "rainfall prediction" have no spatial grid behind
 * them — the backend returns one AOI-wide number for each (`/timeseries/*`,
 * `/rainfall/prediction`), not a raster. Rather than fabricate spatial
 * detail the data doesn't have, both layers shade the real AOI boundary by
 * that real number and say so in their tooltip.
 */
export function TwinMap({ height }: { height?: string }) {
  const query = useTwinState();
  const [activeLayers, setActiveLayers] = useState(DEFAULT_ACTIVE);

  const observedActive = activeLayers.has('observed');
  const predictionActive = activeLayers.has('prediction');

  const observedQuery = useTimeseries('rainfall', undefined, observedActive);
  const predictionQuery = useRainfallPrediction(predictionActive);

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

  const geometry = query.data!.spatialUnit.geometry;
  const bbox = query.data!.spatialUnit.bbox;

  const latestObserved = observedQuery.data?.observations.at(-1) ?? null;
  const observedLabel = observedQuery.isPending && observedActive
    ? 'Loading…'
    : latestObserved
      ? `${formatValue(latestObserved.value, { decimals: 1 })} mm on ${formatDate(latestObserved.date)}`
      : observedActive
        ? 'No observations returned'
        : null;

  const predictionLabel = predictionQuery.isPending && predictionActive
    ? 'Loading…'
    : predictionQuery.data
      ? `${formatValue(predictionQuery.data.predictionMm, { decimals: 1 })} mm for ${formatDate(predictionQuery.data.forecastDate)}`
      : predictionActive
        ? 'No prediction returned'
        : null;

  return (
    <div className={styles.container} style={height ? { height } : undefined}>
      <BaseMap>
        {activeLayers.has('aoi') && <AOILayer geometry={geometry} bbox={bbox} />}
        {observedActive && latestObserved && (
          <ClimateAOILayer
            geometry={geometry}
            value={latestObserved.value}
            scaleMax={RAINFALL_INTENSITY_SCALE_MM}
            color="#38bdf8"
            tooltip={`Observed rainfall (latest): ${formatValue(latestObserved.value, { decimals: 1 })} mm on ${formatDate(latestObserved.date)}. AOI-wide daily total, not a spatial grid.`}
          />
        )}
        {predictionActive && predictionQuery.data && (
          <ClimateAOILayer
            geometry={geometry}
            value={predictionQuery.data.predictionMm}
            scaleMax={RAINFALL_INTENSITY_SCALE_MM}
            color="#c084fc"
            tooltip={`Predicted rainfall (T+1): ${formatValue(predictionQuery.data.predictionMm, { decimals: 1 })} mm for ${formatDate(predictionQuery.data.forecastDate)}. Model ${predictionQuery.data.modelExperiment}; not real-time. AOI-wide, not a spatial grid.`}
          />
        )}
      </BaseMap>
      <MapControls
        activeLayers={activeLayers}
        onToggle={toggleLayer}
        valueLabels={{ observed: observedLabel, prediction: predictionLabel }}
      />
    </div>
  );
}
