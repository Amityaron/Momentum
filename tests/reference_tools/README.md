# Test-only reference adapters

These modules support independent mathematical and artifact regression checks. They are excluded from installed application packages and have no executable script guards. The applications import production.calculation_settings and production.model_artifacts instead.

Frozen mathematical sources are under tests/fixtures/legacy. CSV references are under data/reference/historical. Operator configuration is config/system.yaml.
