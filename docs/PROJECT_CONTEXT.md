# Project Context

## Purpose

An AI-powered digital twin of India's climate for disaster management. The
system ingests climate and environmental data, models physical state, and
predicts disaster risk to support decision-making.

## MVP Scope

- **Study area:** Greater Mumbai
- **Disaster pathway:** Extreme rainfall → flood risk
- **Climate variables:** rainfall, temperature, humidity
- **Environmental variables:** elevation/DEM, soil moisture
- **Historical target:** flood events / flood extent
- **Exposure:** population
- **Satellite data:** INSAT/MOSDAC, limited to the variables above

No additional climate/satellite variables are added without explicit
approval (see [DECISIONS.md](DECISIONS.md)).

## High-Level System Flow

Data Sources → Data Processing → Digital Twin State → ML Models →
Flood Hazard → Risk + Exposure → What-If Simulation → Dashboard

## Current Technology Direction

Python 3.11, React + TypeScript, FastAPI, PostgreSQL + PostGIS, Pandas,
NumPy, Xarray, XGBoost, PyTorch, Leaflet, Plotly, Docker/Docker Compose.

Stack is intentionally minimal — dependencies are added only when a phase
genuinely requires them.

## MVP vs. Future Phases

- **Phases 0–10** are the implementation scope of the MVP (see
  [ROADMAP.md](ROADMAP.md)).
- **Phases 11–16** are future advanced development (multi-hazard expansion,
  continuous ingestion, automatic retraining, broader geography, etc.) and
  are documented for direction only — not implemented until explicitly
  scoped.
