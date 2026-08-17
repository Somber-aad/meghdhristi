/**
 * Scenarios page.
 *
 * Two distinct capabilities live here, and they must not be conflated:
 *
 *   1. Rainfall model What-If (`rainfall.scenario`, integrated): genuine
 *      inference-time sensitivity analysis on the persisted Experiment 6
 *      XGBoost model — perturb the model's own lag_1..lag_7 inputs and see
 *      how its T+1 rainfall prediction changes. This is real, works today,
 *      and is explicitly labelled non-causal.
 *
 *   2. Flood-hazard What-If (`scenario.simulate`, not-implemented): the
 *      what-if simulation engine (Phase 8) has not been started — it
 *      depends on the flood hazard engine (Phase 6) and risk/exposure
 *      model (Phase 7), neither of which exist. This section still
 *      explains the dependency chain honestly and does NOT present a form
 *      that would imply flood-hazard simulation could be triggered.
 */

import { useEffect, useState, type FormEvent } from 'react';
import { useCapability } from '@/hooks/useCapability';
import { useRainfallPrediction, useRainfallScenario } from '@/hooks/useRainfall';
import { observationsFromFeatureVector, SCENARIO_DAY_LABELS } from '@/lib/scenario';
import { formatValue } from '@/lib/format';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { StateBlock } from '@/components/ui/StateBlock';
import { StatusBadge } from '@/components/ui/StatusBadge';
import styles from './ScenariosPage.module.css';

export function ScenariosPage() {
  const simCap = useCapability('scenario.simulate');
  const riskCap = useCapability('flood.risk');

  return (
    <div className={styles.page}>
      <PageHeader
        title="Scenarios"
        description="What-if analysis for the Greater Mumbai AOI: rainfall-model input sensitivity is available today; flood-hazard/risk simulation is not."
      />

      <RainfallScenarioSection />

      {/* Flood-hazard What-If — genuinely not implemented */}
      <Card
        title="Flood-Hazard What-If"
        action={<StatusBadge state="unavailable" label="Not yet implemented" />}
      >
        <StateBlock
          state="unavailable"
          title="Flood-hazard simulation engine not built"
          message={
            <>
              <p>
                A flood-hazard scenario takes user-supplied rainfall parameters
                (intensity, duration, antecedent saturation) and returns a modelled
                hazard/risk response compared against a baseline. Building this requires
                the entire stack below it to exist first.
              </p>
              <p>
                Simulating a flood response in the browser from a rainfall input would
                produce a <strong>scientifically fabricated result</strong> — the physics
                and spatial geometry are not modelled at all in the current system. This
                is separate from the rainfall-model What-If above, which only perturbs
                the XGBoost model's own inputs and makes no flood claim.
              </p>
            </>
          }
          capability={simCap.descriptor}
          size="lg"
        />
      </Card>

      {/* Dependency chain */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Dependency Chain</h2>
        <p className={styles.sectionDesc}>
          Simulation is the highest-level capability in the system. It depends on
          everything below it being functional.
        </p>

        <div className={styles.chain}>
          <DependencyStep
            phase="Phase 4"
            label="Rainfall prediction (XGBoost)"
            status="success"
            description="Trained and serving (Experiment 6, two-stage occurrence + log-amount). See the rainfall model What-If above and the Rainfall page for metrics."
          />
          <ChainArrow />
          <DependencyStep
            phase="Phase 6"
            label="Flood hazard engine"
            status="unavailable"
            description="Not started. Requires DEM-based inundation modelling and drainage capacity analysis."
          />
          <ChainArrow />
          <DependencyStep
            phase="Phase 7"
            label="Risk & exposure model"
            status="unavailable"
            description="Not started. Requires the hazard engine plus a population grid overlay."
          />
          <ChainArrow />
          <DependencyStep
            phase="Phase 8"
            label="Simulation engine"
            status="unavailable"
            description="Not started. Orchestrates all of the above for a given input scenario."
          />
        </div>
      </section>

      {/* Flood risk dependency repeated for completeness */}
      <Card
        title={`Dependency: ${riskCap.descriptor.label}`}
        action={<StatusBadge state={riskCap.state} size="sm" />}
      >
        <StateBlock
          state="unavailable"
          title="Flood risk engine required"
          message="Scenario simulation cannot produce meaningful output without the flood hazard and risk model (Phases 6–7). See the Flood Risk page for the full dependency breakdown."
          capability={riskCap.descriptor}
          size="md"
        />
      </Card>
    </div>
  );
}

interface DependencyStepProps {
  phase: string;
  label: string;
  status: 'unavailable' | 'pending' | 'success';
  description: string;
}

function DependencyStep({ phase, label, status, description }: DependencyStepProps) {
  return (
    <div className={styles.step}>
      <div className={styles.stepHeader}>
        <span className={styles.stepPhase}>{phase}</span>
        <span className={styles.stepLabel}>{label}</span>
        <StatusBadge state={status} size="sm" />
      </div>
      <p className={styles.stepDesc}>{description}</p>
    </div>
  );
}

function ChainArrow() {
  return (
    <div className={styles.arrow} aria-hidden="true">
      <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.5">
        <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 13.5L12 21m0 0l-7.5-7.5M12 21V3" />
      </svg>
    </div>
  );
}

/**
 * The genuine What-If: perturb the persisted Experiment 6 model's own
 * lag_1..lag_7 inputs and compare against the real current baseline
 * prediction. Defaults the scenario window to the baseline's actual
 * observations (from GET /rainfall/prediction) so the starting point is
 * real data, not an invented sample.
 */
function RainfallScenarioSection() {
  const scenarioCap = useCapability('rainfall.scenario');
  const predictionQuery = useRainfallPrediction();
  const scenarioMutation = useRainfallScenario();
  const [scenarioObs, setScenarioObs] = useState<number[] | null>(null);

  const baselineObs = predictionQuery.data
    ? observationsFromFeatureVector(predictionQuery.data.featureVector)
    : null;

  useEffect(() => {
    if (baselineObs && scenarioObs === null) setScenarioObs(baselineObs);
  }, [baselineObs, scenarioObs]);

  function handleFieldChange(index: number, raw: string) {
    setScenarioObs((current) => {
      const base = current ?? baselineObs ?? [0, 0, 0, 0, 0, 0, 0];
      const next = [...base];
      const parsed = Number(raw);
      next[index] = raw === '' ? 0 : Number.isFinite(parsed) ? parsed : base[index];
      return next;
    });
  }

  function handleReset() {
    if (baselineObs) setScenarioObs(baselineObs);
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!predictionQuery.data || !baselineObs || !scenarioObs) return;
    scenarioMutation.mutate({
      forecast_date: predictionQuery.data.forecastDate,
      baseline_observations: baselineObs,
      scenario_observations: scenarioObs,
    });
  }

  return (
    <Card
      title={scenarioCap.descriptor.label}
      subtitle="Inference-time sensitivity analysis on the persisted Experiment 6 model — not a causal simulation and not a flood-hazard assessment."
      action={<StatusBadge state={scenarioCap.state} size="sm" />}
    >
      {predictionQuery.isPending && (
        <StateBlock state="loading" title="Loading current baseline prediction…" size="md" />
      )}

      {predictionQuery.isError && (
        <StateBlock
          state="error"
          title="Could not load the baseline prediction"
          error={predictionQuery.error}
          onRetry={() => void predictionQuery.refetch()}
          size="md"
        />
      )}

      {predictionQuery.data && baselineObs && (
        <form className={styles.scenarioForm} onSubmit={handleSubmit}>
          <p className={styles.sectionDesc}>
            Baseline is the real current prediction for <strong>{predictionQuery.data.forecastDate}</strong>{' '}
            (historical dataset — not real-time; see the Rainfall page). Edit the 7-day rainfall window below to
            explore how the model&apos;s output changes.
          </p>

          <div className={styles.fieldGrid}>
            {SCENARIO_DAY_LABELS.map((dayLabel, index) => (
              <label key={dayLabel} className={styles.field}>
                <span className={styles.fieldLabel}>{dayLabel}</span>
                <input
                  className={styles.fieldInput}
                  type="number"
                  min={0}
                  step="0.1"
                  value={scenarioObs?.[index] ?? baselineObs[index]}
                  onChange={(e) => handleFieldChange(index, e.target.value)}
                />
                <span className={styles.fieldUnit}>mm</span>
              </label>
            ))}
          </div>

          <div className={styles.formActions}>
            <Button type="submit" variant="primary" disabled={scenarioMutation.isPending}>
              {scenarioMutation.isPending ? 'Running…' : 'Run Scenario'}
            </Button>
            <Button type="button" variant="ghost" onClick={handleReset}>
              Reset to baseline
            </Button>
          </div>
        </form>
      )}

      {scenarioMutation.isError && (
        <StateBlock
          state="error"
          title="Scenario request failed"
          error={scenarioMutation.error}
          size="md"
        />
      )}

      {scenarioMutation.data && (
        <div className={styles.scenarioResult}>
          <div className={styles.resultGrid}>
            <div className={styles.resultCard}>
              <span className={styles.resultLabel}>Baseline</span>
              <span className={`${styles.resultValue} tabular`}>
                {formatValue(scenarioMutation.data.baseline.predictionMm)} mm
              </span>
            </div>
            <div className={styles.resultCard}>
              <span className={styles.resultLabel}>Scenario</span>
              <span className={`${styles.resultValue} tabular`}>
                {formatValue(scenarioMutation.data.scenario.predictionMm)} mm
              </span>
            </div>
            <div className={styles.resultCard}>
              <span className={styles.resultLabel}>Absolute change</span>
              <span
                className={`${styles.resultValue} tabular ${
                  scenarioMutation.data.absoluteChangeMm > 0
                    ? styles.changePositive
                    : scenarioMutation.data.absoluteChangeMm < 0
                      ? styles.changeNegative
                      : ''
                }`}
              >
                {scenarioMutation.data.absoluteChangeMm > 0 ? '+' : ''}
                {formatValue(scenarioMutation.data.absoluteChangeMm)} mm
              </span>
            </div>
            <div className={styles.resultCard}>
              <span className={styles.resultLabel}>Percent change</span>
              <span className={`${styles.resultValue} tabular`}>
                {scenarioMutation.data.percentChange !== null
                  ? `${scenarioMutation.data.percentChange > 0 ? '+' : ''}${formatValue(scenarioMutation.data.percentChange, { decimals: 1 })}%`
                  : 'n/a (zero baseline)'}
              </span>
            </div>
          </div>
          <p className={styles.scenarioLabel}>{scenarioMutation.data.label}</p>
        </div>
      )}
    </Card>
  );
}
