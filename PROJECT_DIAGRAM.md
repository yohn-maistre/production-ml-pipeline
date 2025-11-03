# Architecture Diagram: Scalable Churn Prediction Pipeline

This diagram illustrates the end-to-end MLOps architecture designed for the churn prediction system. The design is modular, scalable, and incorporates an innovative, LLM-augmented monitoring loop to ensure robustness and continuous improvement in a production environment serving 10,000+ predictions daily.

```mermaid
graph TD
    %% Define Styles
    classDef datastore fill:#fff2cc,stroke:#d6b656,stroke-width:2px;
    classDef process fill:#e6f2ff,stroke:#0066cc,stroke-width:2px;
    classDef cicd fill:#fce6ff,stroke:#9900cc,stroke-width:2px;
    classDef serving fill:#d4edda,stroke:#155724,stroke-width:2px;
    classDef llm fill:#fff0b3,stroke:#ffc107,stroke-width:2px;

    %% 1. CI/CD Pipeline (Model Factory)
    subgraph "1. CI/CD Pipeline (Model Factory)"
        direction LR
        A["Git Repository<br/>(Source Code)"] --> B("CI/CD Trigger<br/>e.g., GitHub Actions")
        B --> C{"Run Notebooks 1 & 2"}
        C --> D["MLflow Tracking Server"]
        C --> E(("Model Registry<br/>- preprocessor.joblib<br/>- catboost_final.onnx"))
        class A,B,C,D,E cicd;
    end

    %% 2. Production Serving at Scale
    subgraph "2. Production Serving at Scale (CD)"
        direction TB
        F["Client App"] --> G{"Load Balancer"}
        G --> H("Kubernetes Cluster")
        subgraph "K8s Pods"
            direction LR
            Pod1["Pod 1<br/>Triton/FastAPI"] <--> E
            Pod2["Pod 2<br/>Triton/FastAPI"] <--> E
            Pod3["Pod N...<br/>Triton/FastAPI"] <--> E
        end
        H --> J(("Prediction Logs<br/>(Elasticsearch/S3)"))
        class F,G serving;
        class H,Pod1,Pod2,Pod3 serving;
        class J datastore;
    end

    %% 3. Automated Monitoring & Retraining Loop
    subgraph "3. Automated Monitoring & Retraining Loop"
        direction TB
        K["Scheduled Job<br/>(Airflow/Kubeflow)"] --> L{"Generate Drift Report<br/>(Notebook 3)"}
        J --> L
        E --> L
        L --> M{"Drift<br/>Detected?"}
        M --> N["End Cycle"]
        M --> O("Export drift_report.json")
        O --> P{"LLM Agent #1<br/>Root Cause Analysis"}
        P --> Q{"Create Jira Ticket<br/>& Post to Slack"}
        Q --> X{"Trigger Retraining"}
        X --> B
        class K,L,M,N,O,Q,X process;
        class P llm;
    end
```

### Architecture Breakdown

This architecture is broken down into three core, interconnected stages that represent a full MLOps lifecycle.

#### 1. CI/CD Pipeline (The Model Factory)
This stage is responsible for automated model creation and versioning. It functions as a "Model Factory" that is triggered by code changes.
- **Trigger**: When a data scientist pushes new code (e.g., an improved feature engineering technique) to the `main` branch of the **Git Repository**, a **CI/CD pipeline** (like GitHub Actions) is automatically triggered.
- **Execution**: The pipeline executes notebooks `1_data_preprocessing.ipynb` and `2_model_training.ipynb` in a clean environment. This process creates the feature preprocessor, trains the model, and runs all evaluations.
- **Versioning & Registration**: All parameters, metrics, and the final model artifacts (`preprocessor.joblib`, `catboost_final.onnx`) are logged to the **MLflow Tracking Server**. The validated model is then versioned and registered in the **MLflow Model Registry**, creating an immutable, production-ready asset.

#### 2. Production Serving at Scale
This stage is designed for high-throughput, low-latency inference, capable of handling well over 10,000 daily predictions.
- **Deployment**: The CI/CD pipeline packages the serving application (FastAPI/Triton) into a **Docker container** and deploys it to a **Kubernetes Cluster**.
- **Scalability**: A **Load Balancer** distributes incoming API requests from client applications across multiple running containers (Pods). Kubernetes' **Horizontal Pod Autoscaler (HPA)** automatically scales the number of pods up or down based on traffic, ensuring performance and cost-efficiency.
- **Inference**: Each pod runs a high-performance server like **NVIDIA Triton** (ideal for ONNX models) or a standard FastAPI app. It fetches the latest registered model from the **Model Registry** to make predictions.
- **Logging**: Every prediction request and response is written to a centralized **Prediction Log** store (e.g., Elasticsearch or an S3 data lake), which is crucial for the monitoring loop.

#### 3. Automated Monitoring & Retraining Loop
This is the proactive, self-improving part of the system. It continuously monitors model performance and can automatically trigger retraining.
- **Detection**: A **Scheduled Job** (orchestrated by Airflow or Kubeflow) periodically runs the `3_deployment_and_monitoring.ipynb` script. This script generates an `evidently` **Drift Report** by comparing the live data from the Prediction Logs against the original training data from the Model Registry.
- **Automated Triage (The LLM Vision)**: If significant data drift is detected, the system exports a JSON version of the drift report. This report is fed to **LLM Agent #1**, which acts as an AI data scientist. It performs a **Root Cause Analysis**, hypothesizes the business impact, and automatically creates a detailed Jira ticket and a Slack alert for the team.
- **Automated Retraining Trigger**: Based on the severity of the drift identified by the LLM agent, the system can automatically trigger a new run of the CI/CD pipeline, kicking off the process of retraining, validating, and deploying a new model version. This closes the loop, creating a system that adapts to changing data over time.
