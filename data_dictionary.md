# Data dictionary

## Raw prediction inputs
| Field | Type | Unit | Meaning |
|---|---|---|---|
| `Type` | categorical (`L`, `M`, `H`) | — | Product quality variant |
| `Air temperature [K]` | numeric | kelvin | Ambient air temperature |
| `Process temperature [K]` | numeric | kelvin | Process temperature |
| `Rotational speed [rpm]` | numeric | rpm | Rotational speed |
| `Torque [Nm]` | numeric | newton-metre | Torque |
| `Tool wear [min]` | numeric | minutes | Tool wear duration |
| `Machine failure` | binary integer | — | Target: 0 = no failure, 1 = failure |

## Engineered model features
The `Type` input is one-hot encoded into `Type_H`, `Type_L`, and `Type_M`; the five numerical features are scaled using the fitted `scaler.joblib`. The final model has eight columns, in the order stored in `feature_columns.joblib`.

Dataset: AI4I 2020, UCI ML Repository, DOI: https://doi.org/10.24432/C5HS5C. Identifiers (`UDI`, `Product ID`) and failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded to avoid using identifiers or leakage-prone indicators.
