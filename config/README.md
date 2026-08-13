# Configuration

- `data_sources/` — one config file per external data source (copy
  `TEMPLATE.yaml`). No URLs, dataset IDs, credentials, or provider
  assumptions should be hardcoded in application code; reference these
  files instead.

Real credentials go in a local `.env` (never committed) — see
`../.env.example` for the expected variable names.
