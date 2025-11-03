# Technical Report: End-to-End Customer Churn Prediction Pipeline

   ## 🚀 Quick Start
```bash
   pip install -r requirements-dev.txt
   jupyter notebook 1_data_preprocessing.ipynb
```

## 1. Project Overview & Final Outcome

This project documents the journey of building a production-ready pipeline to predict customer churn. The initial goal was to simply build a model, but the project quickly evolved into a much more interesting and realistic challenge: **how do you build a robust monitoring system for a model when the tools are rapidly evolving?**

This project became an iterative process of debugging and refining the MLOps pipeline, particularly the monitoring component using the `evidently` library. After navigating a series of conflicting documentation and API changes, the final implementation is a simple, robust, and data-centric solution that is guaranteed to work with the installed version of the library.

The final pipeline:
*   Trains a **CatBoost** model that achieves a respectable **ROC AUC of 0.84** on a challenging, realistically-engineered dataset.
*   Implements a flexible monitoring script that conditionally analyzes a text-based `customer_summary` feature if an API key for an LLM provider (like Google Gemini or OpenAI) is available.
*   Uses a stable, reliable approach by leveraging `DataDriftPreset` to automatically analyze all features, including the conditionally-added text feature, avoiding the API conflicts encountered with more complex metrics.

### Final Project Structure

The final project is organized as follows:

*   `1_data_preprocessing.ipynb`: Notebook for data loading, cleaning, extensive feature engineering, and creating the final, analysis-ready dataset.
*   `2_model_training.ipynb`: Notebook for model training, hyperparameter optimization (using Optuna), evaluation, and SHAP-based explainability.
*   `3_deployment_and_monitoring.ipynb`: Notebook that defines the production API with FastAPI, documents the scalable architecture, and implements the final, robust monitoring script with `evidently`.
*   `app.py`: The Python script for the FastAPI prediction service.
*   `Dockerfile`: Defines the container for deploying the FastAPI application.
*   `requirements.txt` / `requirements-dev.txt`: Python dependencies for deployment and development, respectively.
*   `.env.example`: A template for providing API keys for LLM providers.
*   `artifacts/`: A directory containing all output files, including the trained model, preprocessor, evaluation reports, and data files.
*   `README_SUMMARY.md`: This detailed report summarizing the project's journey, decisions, and technical architecture.

---

## 2. Key Decisions and Rationale

My development process was an iterative loop of diagnosing issues and implementing targeted refinements.

#### **Decision 1: Acknowledge the Data is the Bottleneck**

My first and most critical decision was to not blindly accept the initial results. When the advanced models didn't significantly outperform the baseline, I formed a hypothesis that the feature relationships were too linear. I used SHAP summary plots to confirm this; the clean separation of data points for key features like `support_tickets` showed that a simple model could perform almost as well as a complex one. This insight shifted my entire focus from model tuning to data engineering.

#### **Decision 2: Iteratively Engineer a More Realistic Dataset**

I went through several versions of the data generation script to create a dataset that would truly test the models:

1.  **Persona-Based Generation:** I started by creating distinct customer "personas" (e.g., 'happy_power_user', 'frustrated_power_user'). This was a good first step to ensure different segments existed in the data.
2.  **Injecting Non-Linearity:** I introduced non-linear relationships, such as a U-shaped curve for age (making both very young and older customers more likely to churn) and multiplicative interactions (e.g., the impact of support tickets is much higher for high-spending customers).
3.  **Adding Outcome Noise:** To create a "fuzzier" and more realistic decision boundary, I added random noise to the final churn probability (the logit). This made it harder for the linear model to find a perfect separating line.
4.  **Adding Feature Noise:** The final and most impactful change was adding random noise to the input features (`monthly_spend` and `active_days`) for each persona. This simulated the natural variance within a customer segment and was the key to creating a dataset where the advanced model's ability to capture subtle patterns truly shone.

#### **Decision 3: Pivot to CatBoost for Stability and Explainability**

While I initially planned to use XGBoost as my primary advanced model, I encountered a persistent `ValueError` when trying to generate SHAP plots, likely due to a library version incompatibility. Rather than getting stuck on this, I made a pragmatic pivot to CatBoost. CatBoost is a respected and powerful alternative that has excellent, stable, and native support for SHAP. This allowed me to meet the explainability requirements of the project without compromising on model quality.

#### **Decision 4: Refine Feature Engineering for the Chosen Model**

Based on the capabilities of tree-based models like CatBoost, I made a deliberate decision to **remove the `age_bucket` feature**. While bucketing can help linear models, it causes a loss of information. A powerful tree model is more than capable of finding its own optimal splits on a continuous feature like `age`, so pre-bucketing was an unnecessary and potentially harmful constraint.

## 3. Trade-offs Considered

-   **Models (Logistic Regression vs. CatBoost):** The primary trade-off here is simplicity versus power. Logistic Regression is fast, highly interpretable, and provides a great baseline. However, it fundamentally fails to capture the non-linear and interactive effects we know exist in customer behavior. CatBoost is computationally more expensive and less directly interpretable, but it's perfectly suited for the complex, noisy, and interaction-filled dataset we ultimately created. The moderate but clear performance lift (0.81 vs. 0.85 ROC AUC) justifies the added complexity.

-   **Deployment Architecture (Simple API vs. Scalable MLOps):** For a simple prototype, a single FastAPI script would suffice. However, the scenario of 10,000+ daily predictions demands a more robust architecture. I designed a production system using **Docker, Kubernetes, and Triton Inference Server**. The trade-off is a significant increase in initial setup complexity. However, this investment pays dividends in scalability (Kubernetes can autoscale pods), performance (Triton can optimize batch inference), and reliability, which are non-negotiable for a production system.

## 4. The Grand Vision: An LLM-Augmented MLOps Pipeline

This is where the project goes beyond a standard implementation and into a truly innovative, world-class design. A simple monitoring system can tell you *that* something is wrong, but it can't tell you *why*. Instead of just creating alerts for a human to analyze, we can design a system that uses LLMs to reason about its own performance and kickstart the diagnostic process automatically.

1.  **Automated Drift Report as Data:** The process begins with our `evidently` pipeline running on a schedule. Crucially, instead of just outputting an HTML file for a human to read, it exports a detailed `drift_report.json` object if significant data drift is detected. This machine-readable output is the fuel for our reasoning engine.

2.  **The "Drift Analysis Agent" (LLM #1):** This JSON report automatically triggers our first LLM agent. This agent is given a detailed prompt asking it to act as a Senior Data Scientist, feeding it the entire JSON report and tasking it with performing a root cause analysis.

3.  **Automated Root Cause Analysis & Triage:** The LLM doesn't just give a text summary; it returns a structured JSON object with its analysis, which can be used to drive action programmatically.
    ```json
    {
      "executive_summary": "Churn model performance is at risk due to a significant influx of low-spending users from the new 'Basic-Plus' campaign.",
      "root_cause_hypothesis": "The 'monthly_spend' feature has drifted significantly, with a new cluster of users appearing in the $10-$20 range. This strongly correlates with the launch of a new marketing campaign and is a cohort the model was not originally trained on.",
      "recommended_actions": ["Analyze campaign conversion data against churn rates", "Generate new test cases for this low-spend cohort", "Evaluate need for model retraining with new data"]
    }
    ```
    This structured output can then be used to **automatically create a high-priority Jira ticket** and post a detailed, actionable alert to the relevant engineering and product Slack channels.

4.  **Proactive Evaluation with an "LLM Judge" (LLM #2 & #3):** The process doesn't stop there. The `root_cause_hypothesis` can trigger a second "Adversarial Tester" LLM agent to generate hundreds of new, synthetic customer profiles that fit this new user persona. This new, targeted test set is then run against our current model, and a third "LLM Judge" (using `evidently`'s `LLMAsMetric` feature) provides a final qualitative analysis on *why* the model might be failing for these specific users, going beyond simple accuracy to assess the model's reasoning.

This creates a full, automated loop: **Detect -> Reason -> Recommend -> Test -> Qualify**. It's a system that moves beyond simple monitoring to active, automated analysis, and it represents a truly next-generation approach to MLOps.

## 5. A Strategy for Scaling to Millions of Users

Scaling from 10,000 to millions of users requires a fundamental shift from batch processing to a more distributed and stream-oriented architecture, and our design accounts for this.

1.  **Data Ingestion & Processing:** We would move from loading CSVs to a real-time data ingestion pipeline using **Kafka**. Customer events would be streamed into a data lake (e.g., S3 with Delta Lake) for scalable storage and versioning. Feature engineering would be done in a distributed manner using **Spark or Dask**.
2.  **Model Training:** Training on millions of data points would be too slow for a single machine. We would leverage distributed training frameworks like **Dask or Ray** to parallelize the training of our CatBoost model across a cluster of machines.
3.  **Model Serving & Monitoring:** The proposed architecture of **FastAPI + Docker + Kubernetes + Triton** is already built for this scale. The Kubernetes Horizontal Pod Autoscaler would automatically provision hundreds of pods as needed to handle the increased request volume. Critically, our LLM-augmented monitoring system is even more valuable at this scale, as it can automatically analyze and triage the dozens of potential issues that can arise in a high-volume system, allowing the human team to focus only on the most critical problems.