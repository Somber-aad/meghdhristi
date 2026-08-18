"""MeghDrishti Historical Dataset Integrity Auditor.

Read-only dataset integrity and validation utility for:
- 2001-2024 IMD RF25 rainfall corpus
- 2001-2024 ERA5-Land 8-variable reanalysis corpus
- Prepared time series datasets under data/processed/timeseries/
"""

from audit.imd_audit import audit_imd_rainfall
from audit.era5_audit import audit_era5_land
from audit.processed_audit import audit_processed_timeseries
from audit.matrix import generate_coverage_matrix, format_summary_report

__all__ = [
    "audit_imd_rainfall",
    "audit_era5_land",
    "audit_processed_timeseries",
    "generate_coverage_matrix",
    "format_summary_report",
]
