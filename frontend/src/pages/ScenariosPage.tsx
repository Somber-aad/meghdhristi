/**
 * Scenarios page.
 *
 * HONEST STATE: The what-if simulation engine (Phase 8) has not been started.
 * It depends on the flood hazard engine (Phase 6), which also does not exist.
 *
 * This page explains the dependency chain and the exact reason simulation is
 * not available. It does NOT present any form that would give the impression
 * that simulation could be triggered — that would be misleading.
 */

import { useCapability } from '@/hooks/useCapability';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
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
        description="What-if simulation: explore how changes in rainfall intensity, duration and antecedent soil moisture affect flood hazard and risk."
        actions={
          <StatusBadge state="unavailable" label="Not yet implemented" />
        }
      />

      {/* Primary capability state */}
      <Card
        title={simCap.descriptor.label}
        action={<StatusBadge state={simCap.state} size="sm" />}
      >
        <StateBlock
          state="unavailable"
          title="What-if simulation engine not built"
          message={
            <>
              <p>
                Scenario simulation takes user-supplied rainfall parameters (intensity,
                duration, antecedent saturation) and returns a modelled hazard/risk
                response compared against a baseline. Building this requires the entire
                stack below it to exist first.
              </p>
              <p>
                Simulating a flood response in the browser from a rainfall input would
                produce a <strong>scientifically fabricated result</strong> — the physics
                and spatial geometry are not modelled at all in the current system.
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
            status="unavailable"
            description="Feature matrix ready (723 rows, 23 features), but XGBoost training has not run. No model artifact exists."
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
