# HR AI Decision Support Assistant

## Project Overview

This project develops an end-to-end **AI-powered HR decision support assistant** designed to help HR professionals analyze employee information, identify employee satisfaction risk, retrieve HR policies, and generate structured recommendations.

The system combines **machine learning, feature engineering, SQL, Retrieval-Augmented Generation (RAG), and an LLM-based tool-calling workflow** into a single HR assistant.

Rather than allowing the LLM to generate unsupported employee information, the assistant connects the language model to controlled tools for employee records, machine learning predictions, and HR policy retrieval. Machine learning predictions are treated as **decision-support signals rather than final employment decisions**.

The project demonstrates how predictive analytics and generative AI can be integrated into a practical enterprise HR workflow.

---

## Business Problem

HR teams often have employee information distributed across performance, compensation, training, workload, engagement, and policy systems. Reviewing these signals manually can make it difficult to identify employees who may be experiencing low satisfaction, burnout pressure, limited career growth, or compensation concerns.

This project explores how an AI assistant can help HR professionals:

- Analyze employee satisfaction and workplace patterns.
- Identify potential employee satisfaction risk.
- Retrieve employee information from structured data.
- Generate ML-based satisfaction predictions.
- Search HR policies using natural-language questions.
- Provide structured HR recommendations supported by available data.
- Reduce unsupported LLM responses through controlled tool use and structured outputs.

The system is intended to **support HR professionals**, not replace human judgment in employment decisions.

---

## Dataset

The employee dataset contains **1,200 employee records** and includes information related to:

- Department
- Job level
- Location
- Tenure
- Age
- Remote work
- Projects completed
- Training hours and training scores
- Performance appraisal ratings
- Manager and peer feedback
- Workload
- Monthly overtime
- Leave usage
- Promotion history
- Salary percentile
- Employee engagement
- Recognition
- Internal mobility interest
- Employee satisfaction

Employee and manager IDs are retained for database lookup and application functionality but excluded from machine learning training.

---

## Exploratory Data Analysis

The project performs univariate, bivariate, and multivariate exploratory analysis to better understand employee characteristics and workplace relationships.

EDA includes analysis of:

- Employee satisfaction by department
- Satisfaction by job level
- Satisfaction by remote-work frequency
- Workload and overtime
- Burnout pressure
- Compensation categories
- Career stagnation
- Recognition and compensation differences
- Training effectiveness
- Productivity
- Department and location differences

Spearman correlation analysis was also used to examine relationships between engineered employee indicators and satisfaction.

### Selected EDA Findings

Among the engineered features, **burnout pressure showed the strongest relationship with employee satisfaction**, with a Spearman correlation of approximately **-0.46**.

Other relationships included:

- Career stagnation: approximately **-0.16**
- Compensation gap: approximately **-0.12**
- Recognition gap: approximately **+0.12**
- Workload-productivity ratio: approximately **+0.09**

These results suggest that employee satisfaction is influenced by multiple workplace factors rather than a single characteristic.

---

## Feature Engineering

Several business-oriented features were created to transform raw HR variables into more interpretable workforce indicators.

Examples include:

### Burnout Pressure Index

Combines workplace pressure indicators such as workload and overtime to represent potential employee burnout pressure.

### Career Stagnation Index

Captures signals associated with employee tenure and limited career progression.

### Compensation Gap

Measures differences between employee compensation positioning and other employee performance indicators.

### Compensation Category

Groups salary percentile into HR-readable categories:

- Below Market
- Lower Middle
- Upper Middle
- High

### Recognition Gap

Compares normalized employee appraisal performance with normalized salary positioning.

### Training Effectiveness

Combines training participation with training performance.

### Workload Productivity Ratio

Measures completed projects relative to employee workload.

### Remote Work Ratio

Represents the proportion of the standard workweek performed remotely.

### Workload–Overtime Interaction

Captures the combined effect of workload pressure and monthly overtime.

These engineered variables improve both exploratory analysis and the business interpretability of the employee data.

---

## Machine Learning Model

The predictive component estimates an employee's **satisfaction score**.

### Model

**Random Forest Regressor**

The model uses:

- 80/20 train-test split
- Standardization for numerical features
- Ordinal encoding for job level (`L1 → L5`)
- One-hot encoding for nominal categorical features
- Random Forest regression

Employee ID, manager ID, the satisfaction target, and the derived satisfaction-risk variable are excluded from the training features.

### Model Performance

The final model achieved:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | **3.32** |
| R² | **0.622** |
| Model Features | **37** |

An MAE of 3.32 means the predicted satisfaction score differs from the actual score by approximately 3.3 points on average in the held-out test data.

The R² of 0.622 indicates that the model explains approximately 62.2% of the variation in employee satisfaction within the test data.

---

## Satisfaction Risk Classification

Predicted satisfaction scores are translated into HR-readable risk categories:

| Predicted Satisfaction | Risk |
|---|---|
| Below 55 | High |
| 55–71.99 | Medium |
| 72+ | Low |

This allows the underlying regression model to provide both a numerical prediction and an easier-to-interpret HR risk indicator.

---

## Model Persistence

The trained preprocessing and Random Forest pipeline is saved using **Joblib**.

The saved artifact contains:

- Complete preprocessing pipeline
- Trained Random Forest model
- Required feature list

The project reloads the saved model and performs inference to verify that the persisted artifact works independently of the training process.

---

# HR Assistant Architecture

The project extends the predictive model into a broader AI HR assistant.

```text
                    User / HR Professional
                             |
                             v
                     LLM HR Assistant
                             |
                    Tool Selection Layer
                             |
          +------------------+------------------+
          |                  |                  |
          v                  v                  v
    Employee Database    ML Prediction      HR Policy Search
        (SQLite)        (Random Forest)        (RAG)
          |                  |                  |
          v                  v                  v
   Employee Records    Satisfaction Score   FAISS Vector Store
                       + Risk Category       + HR Documents
          \                  |                  /
           \                 |                 /
            +----------------+----------------+
                             |
                             v
                   Structured HR Response
```

---

## SQLite Employee Database

A local **SQLite database** provides structured employee information to the assistant.

The database contains tables for:

- Employees
- Performance/appraisal information
- Training records

Parameterized SQL queries are used to retrieve employee information safely.

This separates structured employee data from the LLM and allows the assistant to retrieve employee-specific facts only when needed.

---

## Retrieval-Augmented Generation (RAG)

The assistant includes an HR policy retrieval system.

HR policy documents are:

1. Loaded from text files.
2. Divided into smaller chunks.
3. Converted into embeddings.
4. Stored in a **FAISS vector database**.
5. Retrieved based on semantic similarity to the user's question.

The notebook successfully indexes **10 policy chunks**.

This enables questions such as:

> "What is the maternity leave policy?"

Instead of relying only on the LLM's internal knowledge, the assistant retrieves relevant company policy content before constructing an answer.

---

## LLM Tool Calling

The HR assistant uses **LangChain and OpenAI tool calling** to determine when external information is required.

Available tools include:

### Employee Profile Tool

Retrieves employee records from SQLite.

### Employee ML Features Tool

Retrieves only the employee attributes required by the machine learning model.

### Satisfaction Prediction Tool

Runs the trained Random Forest model and returns:

- Predicted satisfaction score
- Satisfaction risk level

### HR Policy Search Tool

Searches the FAISS policy vector store for relevant company policy information.

This design allows the LLM to act as an **orchestration and communication layer** while deterministic systems handle employee records, predictions, and policy retrieval.

---

## Controlled AI Workflow

The system prompt establishes several important governance rules:

- Do not invent employee records.
- Do not invent policy clauses.
- Do not invent ML predictions.
- Retrieve employee information using tools.
- Retrieve policy information from the policy knowledge base.
- Fetch ML-ready employee features before generating a prediction.
- Treat ML predictions as decision-support information rather than final employment decisions.
- Keep confidential employee information focused on the user's request.

The project also exposes the **tool-selection trace**, allowing developers to see:

1. The user's request.
2. Which tool the LLM selected.
3. Which Python function was executed.
4. A preview of the tool result.

This improves transparency and makes the assistant's workflow easier to evaluate and debug.

---

## Structured Output and Validation

**Pydantic** schemas are used to constrain the assistant's output.

Employee risk assessments can include:

- Employee ID
- Satisfaction score
- Risk level
- Key drivers
- Recommended actions
- Confidence

General HR assistant responses are also structured into fields such as:

- Answer type
- Summary
- Evidence
- Recommendations
- Follow-up questions

Structured outputs help reduce inconsistent responses and make the assistant easier to integrate into a future application or API.

---

## Technology Stack

**Data & Machine Learning**
- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Joblib
- SciPy

**Data Storage**
- SQLite

**Generative AI**
- OpenAI
- LangChain
- Tool Calling
- Structured Outputs
- Pydantic

**RAG**
- OpenAI Embeddings
- FAISS
- Recursive text splitting

**Visualization & EDA**
- Matplotlib
- Seaborn

---

## Example Use Case

An HR professional could ask:

> "Tell me about employee E10003 and predict their satisfaction risk."

The assistant can determine that employee information and prediction are required, retrieve the employee's profile from SQLite, retrieve the appropriate ML features, call the satisfaction model, and return a structured response.

This demonstrates an important enterprise AI principle: **the LLM does not need to perform every task itself**. Instead, it can coordinate specialized systems that are better suited for database retrieval, predictive modeling, and document search.

---

## Key Project Highlights

- Built an end-to-end HR AI decision-support workflow.
- Conducted univariate, bivariate, and multivariate workforce EDA.
- Engineered business-oriented HR features.
- Trained a Random Forest employee satisfaction model.
- Achieved **MAE = 3.32** and **R² = 0.622** on the test set.
- Persisted and reloaded the complete ML pipeline for inference.
- Created an SQLite employee information layer.
- Implemented employee-specific database retrieval.
- Built an HR policy RAG pipeline with FAISS and OpenAI embeddings.
- Integrated ML prediction, database retrieval, and RAG as LLM tools.
- Added structured Pydantic output validation.
- Added AI governance constraints to reduce unsupported responses.
- Implemented a visible tool-selection trace for transparency and debugging.
- Designed the ML system as decision support rather than automated employment decision-making.

---

## Future Improvements

Potential next steps include:

- Add model explainability using SHAP or feature-level explanations.
- Add cross-validation and hyperparameter optimization.
- Compare additional regression algorithms.
- Add authentication and role-based access control.
- Add audit logging for employee-data access and AI recommendations.
- Expand the HR policy knowledge base.
- Add evaluation metrics for RAG retrieval quality.
- Evaluate LLM tool-selection accuracy.
- Add human approval workflows for higher-risk recommendations.
- Deploy the assistant through a Streamlit, FastAPI, or web interface.
- Add production monitoring for model drift and prediction quality.

---

## Responsible AI Considerations

Because HR systems involve sensitive employee information and potentially high-impact decisions, predictions generated by this project should not be used as the sole basis for employment actions.

A production implementation should include:

- Human review
- Role-based access controls
- Data privacy protections
- Bias and fairness testing
- Model monitoring
- Audit logging
- Prediction explanations
- Policy and model versioning
- Clear escalation procedures

The goal of the system is to **augment HR decision-making with data and AI while preserving human oversight and accountability**.

---

## Project Purpose

This project demonstrates how traditional machine learning and generative AI can work together in an enterprise application.

The Random Forest model provides predictive analytics, SQLite provides reliable structured employee data, RAG grounds policy questions in company documents, and the LLM provides a natural-language interface and orchestrates the appropriate tools.

Together, these components demonstrate an **end-to-end AI application architecture** rather than a standalone machine learning model.
