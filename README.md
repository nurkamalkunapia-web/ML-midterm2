# The Hidden Districts of Almaty — Urban Mobility & MLOps Pipeline

An end-to-end Machine Learning and MLOps project investigating urban mobility patterns across city zones. Using NYC TLC taxi trip data (Jan–Mar 2024) as an open-data proxy for Almaty, this project tests the thesis: **urban mobility clusters reflect built infrastructure rather than resident demographics.**

## Key Stages & Features

* **1. Unsupervised Clustering & Thesis Validation:**
  * Aggregated trip data into a `zone × day × hour` tensor and clustered zones by 48-hour normalized weekday/weekend demand profiles using **KMeans** and **Agglomerative Clustering**.
  * Validated optimal cluster count ($K=3$) via Silhouette, Calinski-Harabasz, and Davies-Bouldin scores, **20-fold bootstrap ARI**, and a permutation **null model** ($p < 0.05$).
  * Demonstrated via 5-fold cross-validated Logistic Regression that **infrastructure features** (subway density, distance to Midtown, airport/core flags) predict mobility types significantly better than demographic features (median income, population density).

* **2. Generative Modeling (VAE & cGAN):**
  * Trained a **Variational Autoencoder (VAE)** to explore latent mobility representations, smooth weekday-to-holiday interpolations, and $\beta$-sweep trade-offs.
  * Trained a **Conditional GAN (cGAN)** with oversampling to generate synthetic daily demand curves for rare events (snowstorms and federal holidays), evaluated via Fréchet Distance, Recall, Diversity, mode-collapse checks, **TSTR** (Train on Synthetic, Test on Real), and nearest-neighbor privacy checks.

* **3. Fairness Audit & Mitigation:**
  * Built a Poisson **HistGradientBoosting** demand forecaster without exposing income features and audited error disparities (WAPE and bias gaps with 95% bootstrap CIs) across income quartiles (Q1 vs. Q4).
  * Identified volume/infrastructure proxy effects and applied sample reweighting ($\text{volume}^{-\alpha}$) to map the accuracy–fairness trade-off curve.

* **4. Production MLOps Service (`districts_app/`):**
  * Deployed the KMeans mobility classifier as a lightweight **FastAPI** microservice (`/predict`, `/health`) with **Pydantic** input validation.
  * Containerized with **Docker**, automated linting (`ruff`) and 7 unit/API tests (`pytest`) via **GitHub Actions CI**, and tracked experiments in **MLflow**.
  * Simulated gradual **data drift** (new bus lane opening) monitored via **PSI (Population Stability Index)** and **KS-test**, complete with a versioned rollback plan and a comprehensive **Model Card**.

## Repository Structure

```text
├── RK2_Kunapiya_Nurkamal_Variant1.ipynb   # Main research, modeling, and simulation notebook
└── districts_app/                         # Production FastAPI & MLOps service
    ├── app/
    │   ├── main.py                        # FastAPI endpoints (/predict, /health)
    │   └── drift.py                       # PSI & KS drift monitoring functions
    ├── model/
    │   └── mobility_types.json            # Exported KMeans cluster centroids & metadata
    ├── tests/
    │   └── test_api.py                    # 7 pytest unit & integration tests
    ├── .github/workflows/ci.yml           # GitHub Actions CI pipeline
    ├── Dockerfile                         # Container configuration
    ├── requirements.txt                   # Production dependencies
    ├── MODEL_CARD.md                      # Ethical & technical model documentation
    └── README.md                          # Deployment & rollback instructions
