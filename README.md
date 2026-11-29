
# NEXUS AI LAB

NEXUS AI LAB is a modular, multi-agent AI engineering platform designed to streamline machine learning project development through coordinated specialist agents.

The platform aims to transform a project description into a reproducible, evaluated machine-learning prototype with dataset information, preprocessing details, model artifacts, evaluation metrics, and a technical report.

## Project Objectives

- Accept structured AI/ML project requirements.
- Research the problem and identify a suitable ML approach.
- Discover and rank relevant datasets from multiple providers.
- Prepare and validate selected datasets.
- Train and evaluate suitable machine-learning models.
- Generate reports containing results, metrics, and limitations.
- Coordinate specialist agents through a central orchestrator.

## Technology Stack

- **Language:** Python 3.11
- **Backend:** Python modular services (FastAPI integration planned)
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Validation:** Pydantic
- **Configuration:** Pydantic Settings, python-dotenv
- **Dataset Discovery:** Hugging Face Hub, OpenML, UCI ML Repository
- **Testing:** Pytest
- **Version Control:** Git and GitHub
- **Planned Frontend:** HTML, CSS, JavaScript

## System Architecture

NEXUS follows a modular architecture:

```text

NEXUS AI LAB
|
|-- Core
|   |-- Configuration
|   |-- Logging
|   |-- Application Initialization
|
|-- Schemas
|   |-- Agent Communication
|   |-- Project Requests
|   |-- Dataset Metadata
|   |-- Dataset Candidates
|   |-- Preparation Configuration
|
|-- Agents
|   |-- Research Agent
|   |-- Dataset Discovery Agent
|   |-- Data Preparation Agent
|   |-- Model Development Agent (Planned)
|   |-- Evaluation Agent (Planned)
|   |-- Reporting Agent (Planned)
|
|-- Providers
|   |-- Hugging Face
|   |-- OpenML
|   |-- UCI Repository
|
|-- Services
|   |-- Agent Executor
|   |-- Dataset Discovery
|   |-- Dataset Ranking
|   |-- Dataset Inspector
|   |-- Data Preprocessor
|
|-- Orchestrator
|   |-- Workflow Engine
|   |-- Task Manager
|
|-- Tests
|   |-- Unit Tests
|   |-- Integration Tests
|
|-- Data
|-- Artifacts
|-- Logs

```

## Implemented Capabilities

### 1. Core Architecture

- Centralized application configuration.
- Environment-based settings.
- Structured logging.
- Pydantic schemas for project requests, datasets, agents, and task communication.
- Standardized agent execution results.

### 2. Workflow Orchestration

- Workflow planning across six specialist stages.
- Task registration and lifecycle management.
- Task status validation.
- Execution tracking.
- Dataset discovery can be skipped when a dataset is already supplied.

### 3. Research Agent

- Validates project information.
- Infers likely problem types using deterministic rules.
- Identifies likely input modalities.
- Recommends ML approaches and evaluation metrics.
- Produces a structured research brief.

The current Research Agent uses rule-based Python logic. It does not yet use an LLM or perform live web research.

### 4. Multi-Provider Dataset Discovery

The Dataset Discovery system currently supports:

- Hugging Face Hub
- OpenML
- UCI Machine Learning Repository

It can:

- Search multiple providers independently.
- Normalize provider results into a common candidate schema.
- Preserve provider-specific metadata.
- Handle individual provider failures without stopping other searches.
- Remove duplicate provider records and URLs.
- Preserve distinct datasets with similar names.

### 5. Intelligent Dataset Ranking

Discovered candidates are ranked using eight transparent heuristic criteria:

| Criterion | Weight |
|---|---:|
| Objective relevance | 25% |
| Problem type compatibility | 15% |
| Modality compatibility | 10% |
| Quality evidence | 15% |
| Target suitability | 15% |
| License suitability | 10% |
| Documentation quality | 5% |
| Recency and maintenance | 5% |
| **Total** | **100%** |

The ranker returns scores, score breakdowns, and ranking explanations.

A relevance safeguard caps clearly incompatible candidates when objective relevance is absent and both task type and modality are reported as incompatible.

These scores are heuristic recommendations, not probabilities or proof of dataset quality.

### 6. Dataset Discovery Agent

The Dataset Discovery Agent:

- Validates project input.
- Calls the project-based discovery service.
- Returns ranked dataset candidates.
- Reports provider errors.
- Produces JSON-serializable results.
- Documents limitations and licensing review requirements.

It integrates with the common AgentExecutor.


### 7. Dataset Inspection and Quality Analysis

The Dataset Inspector currently supports:

- CSV
- Excel (`.xlsx`, `.xls`)
- JSON
- Parquet

It provides:

- Dataset dimensions and column information.
- Missing-value detection.
- Duplicate-row detection.
- Numeric descriptive statistics.
- IQR-based numeric outlier detection.
- Data-quality warnings and recommendations.
- File type, file size, and allowed-directory validation.

The inspection process does not automatically remove outliers or modify the original dataset.

### 8. Data Preprocessing Service

The preprocessing service currently supports:

- Missing-value handling through configurable strategies.
- Numeric feature scaling.
- Categorical feature encoding.
- Duplicate-row handling during training preparation.
- Target-column preservation.
- Consistent feature transformations during inference.
- Handling of previously unseen categorical values.
- Validation of missing and unexpected features.

Supported scaling strategies include Standard, MinMax, Robust, and None.

Supported categorical encoding strategies include One-Hot, Ordinal, and None.

The preprocessing service maintains fitted transformations for subsequent inference transformations.

### 9. Data Preparation Agent

The Data Preparation Agent integrates dataset inspection and preprocessing into the multi-agent execution pipeline.

It can:

- Validate project and preparation configuration.
- Resolve and load a selected dataset.
- Generate a dataset quality report.
- Apply configured preprocessing.
- Save prepared datasets separately from source datasets.
- Preserve the original dataset.
- Generate collision-safe output filenames to avoid overwriting previous preparation results.
- Return structured, JSON-serializable execution results.
- Report preprocessing warnings and limitations.

The agent is integrated with the common AgentExecutor and workflow orchestration architecture.


## Dataset Discovery Limitations

- Dataset metadata is primarily provider-reported.
- Metadata has not necessarily been independently verified.
- Dataset discovery does not currently download or validate selected datasets.
- Dataset ranking does not guarantee suitability.
- Missing license information must be reviewed manually.
- Kaggle authentication and provider integration are not yet implemented.
- Google Dataset Search integration is not yet implemented.
- No model training is performed by the current discovery workflow.



## Data Preparation Limitations

- The Data Preparation Agent currently applies `fit_transform` to the dataset supplied to it.
- The ML Trainer implements a separate train/test evaluation workflow: it splits the data before fitting preprocessing transformations, fits preprocessing on training features only, and transforms test features using the fitted preprocessor.
- A standalone `CrossValidator` supports classification and regression using Stratified K-Fold and K-Fold splitting, respectively.
- Cross-validation fits preprocessing independently within each training fold to reduce data leakage.
- Hyperparameter optimization supports Grid Search and Randomized Search with configurable parameter spaces and cross-validation.
- Model explainability uses permutation importance and native feature importance where supported.
- Advanced evaluation includes classification and regression metrics, optional probability-based metrics, and training-versus-test generalization diagnostics.
- Outlier detection reports potential outliers; it does not automatically treat or remove them.
- Current real-world benchmarks demonstrate compatibility with selected datasets, not broad dataset reliability or production-scale performance.
- Synthetic automated tests do not establish real-world model accuracy.

## Testing

Run the complete automated test suite from the project root:

```powershell
$python = "$env:LOCALAPPDATA\venvs\nexus-ai-lab\Scripts\python.exe"

& $python -m pytest tests/ -v
```

Check dependency health:

```powershell
& $python -m pip check
```

Run the real-world benchmark:

```powershell
& $python scripts/run_real_world_benchmark.py
```

The benchmark report is generated at:

`artifacts/benchmarks/real_world_benchmark.json`

### Latest Verified Test Results

| Validation | Result |
|---|---:|
| Complete automated test suite | 251 passed |
| Dependency health | No broken requirements (previously verified) |
| Git whitespace validation | No errors reported (previously verified) |

### Dataset Validation Strategy

NEXUS uses two complementary validation approaches:

**1. Synthetic datasets**

Used for repeatable automated unit and integration tests, including expected behavior, missing and invalid data, error handling, edge cases, and regression testing.

**2. Real-world datasets**

The benchmark script currently evaluates:

- Wine dataset: multiclass classification (178 rows, 13 features).
- Diabetes dataset: regression (442 rows, 10 features).
- Dataset compatibility and preprocessing.
- Model comparison using Logistic Regression, Decision Tree, Random Forest, and Linear Regression where applicable.
- Holdout evaluation using an 80/20 train/test split.
- Five-fold cross-validation with mean and standard deviation metrics.

Synthetic test success must not be interpreted as proof of real-world reliability or predictive accuracy.

Real-world benchmark results are initial experiments, not proof of generalization or production readiness.

### Real-World Benchmark Results

**Holdout evaluation — 80/20 split, random_state=42**

| Dataset | Winning model | Metric |
|---|---|---:|
| Wine Classification | Logistic Regression | Weighted F1: 0.9833 ± 0.0136 |
| Diabetes Regression | Linear Regression | R²: 0.4785 ± 0.0850 |

**Five-fold cross-validation — random_state=42**

| Dataset | Winning model | Metric |
|---|---|---:|
| Wine Classification | Logistic Regression | Accuracy: 0.9833 ± 0.0136 |
| Diabetes Regression | Linear Regression | R²: 0.4785 ± 0.0850 |

The Wine holdout result and cross-validation result select different winning models. This illustrates why a single train/test split should not be treated as sufficient evidence of model generalization.

The Diabetes cross-validation R² indicates that Linear Regression explains approximately 47.85% of target variance on average across the five validation folds.

These benchmarks use selected datasets and fixed configurations. They do not establish production readiness or guarantee performance on unseen datasets.

## Development Progress

| Day | Development milestone | Status |
|---|---|---|
| 1 | Environment and project initialization | Completed |
| 2 | Core architecture and schemas | Completed |
| 3 | Workflow orchestration foundation | Completed |
| 4 | Research Agent and agent execution pipeline | Completed |
| 5 | Multi-provider dataset discovery and ranking | Completed |
| 6 | Dataset inspection, preprocessing and Data Preparation Agent | Completed |
| 7 | ML model registry, training workflow and artifact management | Implemented and tested |
| 8 | Initial real-world classification and regression benchmarks | Executed |
| 9 | Standalone cross-validation and real-world benchmark integration | Implemented, tested and executed |
| 10 | Advanced model evaluation, probability metrics and generalization diagnostics | Implemented and tested |

## Planned Development

- Class imbalance handling and additional evaluation strategies.
- Class imbalance handling and additional evaluation strategies.
- Dataset downloading and controlled local dataset management.
- Model Development Agent integration.
- Evaluation Agent and technical report generation.
- FastAPI endpoints and frontend integration.
- End-to-end workflow automation.
- Production hardening, deployment and portfolio documentation.

## Engineering Principles

- Modular and maintainable architecture.
- Reproducible ML workflows.
- Explicit validation and error handling.
- Transparent ranking and evaluation.
- No unsupported claims about model performance.
- Dataset licensing and limitations must be reviewed.
- Automated tests for critical components.

## Repository

GitHub: https://github.com/dakshbhavnani/NEXUS-AI-LAB

## Hyperparameter Optimization

NEXUS AI LAB includes a custom hyperparameter optimization engine.

### Search strategies
- Grid Search
- Randomized Search
- Custom parameter spaces

### Supported models
- Logistic Regression
- Decision Tree
- Random Forest
- Linear Regression

### Evaluation
- Classification: weighted F1 score.
- Regression: R² score.
- Stratified K-Fold and K-Fold cross-validation.
- Configurable folds and random state.
- Fold-local preprocessing to prevent validation data leakage.

### Important
The optimizer selects hyperparameters using cross-validation.
The selected configuration must be refitted on training data
and evaluated on a separate held-out test set.

## Model Explainability

NEXUS AI LAB includes a model explainability engine that helps users understand which input features contribute most to a trained model's predictive performance.

### Key capabilities

- **Permutation Feature Importance:** Measures how much model performance decreases when an individual feature is shuffled.
- **Native Feature Importance:** Retrieves feature importance from models that expose `feature_importances_` or model coefficients through `coef_`.
- **Classification Support:** Uses weighted F1-score to evaluate feature importance.
- **Regression Support:** Uses R² score to evaluate feature importance.
- **Ranked Results:** Returns features ordered by permutation importance.
- **Reproducibility:** Supports configurable permutation repetitions and random state.
- **Input Validation:** Checks model fitting status, feature data, target dimensions, task type, and configuration.

### Training Workflow Integration

Explainability is automatically calculated after the best-performing model is selected.

The analysis uses the held-out test partition after preprocessing has been fitted on training data. It does not use the training partition to calculate permutation importance.

The training result includes an `explainability` field containing:

- Task type and scoring metric.
- Number of analyzed features.
- Native feature importance when supported by the selected model.
- Ranked permutation importance results.
- Number of permutation repetitions.
- Random state used for reproducibility.

### Technical Approach

Permutation importance works by measuring the difference between the model's baseline performance and its performance after randomly shuffling one feature.

A larger performance decrease indicates that the model relies more heavily on that feature for its predictions.

### Important Limitations

- Feature importance indicates predictive usefulness, not causation.
- Correlated features can distribute or mask one another's importance.
- Importance results depend on the dataset, model, metric, and evaluation partition.
- Native importance values from different model families are not necessarily directly comparable.
- The current implementation provides global feature importance, not individual prediction explanations.
- SHAP-based explanations are not currently implemented.

### Tests

Run the explainability tests:

```powershell
python -m pytest tests/test_explainability.py -v
```

Run the trainer and workflow integration tests:

```powershell
python -m pytest tests/test_ml_trainer.py tests/test_ml_workflow.py -v
```

## Advanced Model Evaluation

NEXUS AI LAB includes an advanced model evaluation service for classification and regression workflows. It provides detailed performance metrics, probability-based classification evaluation, and training-versus-test generalization diagnostics.

### Classification Evaluation

The classification evaluation service calculates:

- Accuracy.
- Balanced accuracy.
- Weighted precision, recall and F1-score.
- Matthews correlation coefficient (MCC).
- Confusion matrix.
- Per-class precision, recall, F1-score, support and specificity.

When predicted probabilities are available, the service additionally calculates:

- Binary ROC-AUC.
- Binary average precision (PR-AUC).
- Multiclass macro one-vs-rest ROC-AUC.
- Multiclass macro average precision.
- Per-class average precision for multiclass classification.

Probability-based metrics are marked unavailable with an explanatory reason when the required probability data or class representation is insufficient.

### Regression Evaluation

The regression evaluation service calculates:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- R² score.
- Explained variance.
- Median absolute error.
- Maximum error.

It also generates residual diagnostics, including mean, median, standard deviation, mean absolute residual and maximum absolute residual.

### Generalization Diagnostics

The evaluation service compares training and test metrics to identify potential generalization gaps.

Classification comparisons include accuracy, balanced accuracy and weighted F1-score.

Regression comparisons include MAE, RMSE and R².

The resulting report includes training and test values, generalization gaps, evaluation row counts and interpretation notes.

Training metrics are in-sample measurements and can be optimistic. Generalization gaps should be interpreted in the context of dataset size, variability and cross-validation results.

### Cross-Validation Integration

The standalone `CrossValidator` supports:

- Stratified K-Fold classification evaluation.
- K-Fold regression evaluation.
- Fold-local preprocessing to reduce data leakage.
- Fold-level performance metrics.
- Mean and standard deviation across folds.
- Classification metrics including accuracy, balanced accuracy, weighted precision, recall, F1-score and MCC.
- Regression metrics including MAE, MSE, RMSE, R² and explained variance.

The current model-selection criteria are weighted F1-score for classification and R² for regression.

### Training Workflow Integration

The ML Trainer integrates advanced evaluation after selecting the best-performing model.

It generates training and held-out test evaluation reports. For classification models that support `predict_proba`, probability-based metrics are also calculated.

The training result includes:

- `advanced_evaluation`
- `generalization_diagnostics`
- `explainability`

These results are returned through the ML workflow.

### Important Limitations

- ROC-AUC and average precision require suitable probability predictions and class representation.
- AUC metrics are evaluation measures, not the current hyperparameter selection criteria.
- Training metrics are in-sample and may overestimate performance.
- A positive generalization gap indicates weaker test performance for the compared metric, but does not independently prove overfitting.
- Cross-validation results depend on the dataset, fold configuration and random state.
- Metrics from different datasets or evaluation configurations should not be compared without considering their context.
- The current evaluation service does not establish production readiness or guarantee performance on unseen data.

### Tests

Run the evaluation tests:

```powershell
& $python -m pytest tests/test_evaluation.py tests/test_cross_validator.py -v
```

Run trainer and workflow integration tests:

```powershell
& $python -m pytest tests/test_ml_trainer.py tests/test_ml_workflow.py -v
```


## End-to-End Workflow Orchestration

NEXUS AI LAB includes a sequential multi-agent workflow runner that coordinates the complete supervised machine learning lifecycle.

### Workflow stages

1. **Research** — analyzes the project description and identifies the problem type and technical approach.
2. **Dataset Discovery** — searches supported dataset providers when a local dataset is not supplied.
3. **Data Preparation** — inspects dataset quality, preprocessing requirements, missing values, duplicates, and feature characteristics.
4. **Model Development** — trains and compares supported machine learning models, with optional optimization and imbalance handling.
5. **Evaluation** — evaluates held-out predictions and provides model performance and generalization diagnostics.
6. **Reporting** — generates structured JSON and Markdown workflow reports.

The runner coordinates task execution, transfers outputs between agents, tracks workflow status, and handles failures by cancelling pending tasks.

### Current workflow requirements and limitations

- A local dataset file is required for data preparation and model training.
- Dataset Discovery currently returns candidate metadata; it does not automatically download datasets.
- Supervised model development currently supports classification and regression.
- Data preparation generates a separate processed dataset and quality report. Model training uses the original dataset so preprocessing can be fitted on training data only, avoiding data leakage.
- Evaluation uses held-out predictions produced during model development.
- Reports are generated in JSON and Markdown formats.

### Real-World Benchmark Validation

NEXUS was benchmarked using the Wine Classification and Diabetes Progression datasets.

| Dataset | Evaluation | Best model | Result |
|---|---|---|---:|
| Wine | Holdout accuracy | Random Forest | 100.00% |
| Wine | 5-fold CV accuracy | Logistic Regression | 98.33% |
| Diabetes | Holdout R² | Linear Regression | 0.4526 |
| Diabetes | 5-fold CV R² | Linear Regression | 0.4785 |

Benchmark datasets were evaluated using both holdout testing and five-fold cross-validation. Results demonstrate strong Wine classification performance and moderate Diabetes regression performance.

Detailed benchmark output:
`artifacts/benchmarks/real_world_benchmark.json`
