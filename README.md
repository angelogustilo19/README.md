<img width="100%" src="assets/header.svg" alt="Angelo Gustilo - Full-Stack AI Systems Engineer"/>

<div align="center">

[![Typing SVG](https://readme-typing-svg.herokuapp.com?font=Russo+One&weight=700&size=28&duration=3000&pause=1000&color=C9A227&center=true&vCenter=true&random=false&width=600&lines=FULL-STACK+AI+SYSTEMS+ENGINEER;BUILDING+CLOUD-NATIVE+INTELLIGENCE;TURNING+IDEAS+INTO+DEPLOYED+REALITY)](https://git.io/typing-svg)

**Full-Stack AI Systems Engineer** • **Production AI • Cloud Native • Deployed**

![MS](https://img.shields.io/badge/M.S._Information_Systems_Management-Stanton_University-14213D?style=flat-square)

</div>

<img src="assets/divider.svg">

## SUMMARY

I architect and deploy production AI systems on cloud infrastructure, with authentication, persistence, orchestration, and concurrent multi-user access.

My focus is taking an AI system from prototype to a containerized, Kubernetes-orchestrated deployment on GCP, with attention to infrastructure cost.

Data in, business insights out. AI that drives decisions and revenue.

<img src="assets/divider.svg">

## TECHNOLOGIES

<div align="center">

<a href="https://skillicons.dev">
  <img src="https://skillicons.dev/icons?i=gcp,aws,azure,kubernetes,docker,fastapi,python,tensorflow,kafka,react,mysql,tailwind&perline=13" alt="Tech Stack"/>
</a>

</div>

<img src="assets/divider.svg">

## PROJECTS

<div align="center">

### FEATURED PROJECT

</div>

### DEFENDER - AI-Powered Banking Fraud Prevention

> *Detection rate improved from 2.9% to 86-100% across fraud types.*

![Featured](https://img.shields.io/badge/FEATURED-FFD700?style=for-the-badge&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![GCP](https://img.shields.io/badge/GCP-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![Production](https://img.shields.io/badge/PRODUCTION-14213D?style=for-the-badge&logoColor=white)

A deep learning platform that reframes fraud detection from binary classification to multi-class analysis. Each fraud type leaves a distinct signature that binary models miss.

<details>
<summary><b>SCREENSHOTS</b></summary>

<div align="center">

**All 68 Deep Learning Models**
<img src="defender/assets/68-deep-learning-models.png" alt="All 68 Deep Learning Models" width="700"/>

**Business Impact & Cost-Benefit Analysis**
<img src="defender/assets/business-impact.png" alt="Business Impact Dashboard" width="700"/>
<br><br>
<img src="defender/assets/threshold-business-impact.png" alt="Threshold Optimization" width="700"/>

**Fraud Pattern Analysis**
<img src="defender/assets/fraud-sequence-timeline.png" alt="Fraud Sequence Timeline" width="700"/>
<br><br>
<img src="defender/assets/timegap-analysis.png" alt="Time Gap Analysis" width="700"/>

**Customer Fraud Profiling**
<img src="defender/assets/customer-fraud-types.png" alt="Customer Fraud Types" width="700"/>
<br><br>
<img src="defender/assets/customer-fraud-individual.png" alt="Individual Customer Fraud" width="700"/>
<br><br>
<img src="defender/assets/customer-pattern-trigger.png" alt="Customer Pattern Triggers" width="700"/>
<br><br>
<img src="defender/assets/key-insights-customer-fraud.png" alt="Key Insights" width="700"/>

**Heatmaps & Coordinated Fraud**
<img src="defender/assets/heatmap-1.png" alt="Fraud Heatmap 1" width="700"/>
<br><br>
<img src="defender/assets/heatmap-2.png" alt="Fraud Heatmap 2" width="700"/>
<br><br>
<img src="defender/assets/coordinated-fraud.png" alt="Coordinated Fraud Detection" width="700"/>

</div>

</details>

<details>
<summary><b>PRODUCTION DEPLOYMENT</b></summary>

<br>

Deployed on GCP with automated operations.

<div align="center">
<img src="defender/assets/vm-production-running.png" alt="Production VM Running on GCP" width="700"/>
</div>

Each VM startup triggers an automated notification containing the dashboard URL.

<div align="center">
<img src="defender/assets/vm-startup-notification.png" alt="Automated Startup Notification" width="500"/>
</div>

</details>

<details>
<summary><b>TECHNICAL DETAILS</b></summary>

<br>

**PROBLEM:** Traditional binary fraud detection plateaued at 2.9% detection. Fraudulent transactions are often indistinguishable from normal activity under a binary label.

**APPROACH:** Classify the type of fraud rather than only whether fraud is present. Multi-class classification exposes patterns that binary approaches miss.

**SCALE:**
- 40,000 banking transactions across 4 channels (ATM, POS, Digital, Branch)
- 11 distinct fraud patterns identified and modeled
- 68 deep learning models trained across 17 analysis categories
- Star schema data warehouse with 87 tables

**KEY ENGINEERING:**
- LSTM, GRU, Transformer, and CNN-LSTM architectures for sequential pattern detection
- Ensemble prediction combining XGBoost, Neural Network, and Isolation Forest
- Real-time risk scoring API with cost-benefit threshold optimization (0.30 threshold, 0.4% FPR)
- 9-page interactive Streamlit dashboard with Plotly visualizations
- Production deployment on GCP Kubernetes at under $25/month

**RESULTS:**
- Binary classification baseline: 2.9% detection
- Multi-class classification: 86-100% detection per fraud type
- Best GRU model: 0.6036 AUC for cost-benefit optimization
- 32x improvement in fraud detection

**STACK:** PyTorch | FastAPI | Streamlit | MySQL | Kubernetes | GCP | Plotly

</details>

<div align="center">

[![Repo](https://img.shields.io/badge/VIEW_REPO-14213D?style=for-the-badge&logo=github&logoColor=white)](./defender)

</div>

---

### MOMENTUM AI - Cloud Computing & Banking Assistant

> *AI assistant for cloud architecture and banking, deployed in production.*

![Featured](https://img.shields.io/badge/FEATURED-FFD700?style=for-the-badge&logoColor=black)
![RAG](https://img.shields.io/badge/RAG-8E75B2?style=for-the-badge&logoColor=white)
![Full Stack](https://img.shields.io/badge/FULL_STACK-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![GCP](https://img.shields.io/badge/GCP-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)
![Production](https://img.shields.io/badge/PRODUCTION-14213D?style=for-the-badge&logoColor=white)

A hybrid AI system for cloud computing guidance and banking expertise, covering GCP infrastructure questions and financial analysis.

<details>
<summary><b>SCREENSHOTS</b></summary>

<div align="center">
<img src="assets/momentum-login.png" alt="Momentum AI Login" width="500"/>
<br><br>

![Momentum AI Demo](assets/chatbot-demo.gif)

</div>

</details>

<details>
<summary><b>TECHNICAL DETAILS</b></summary>

<br>

**PROBLEM:** Users need guidance on both cloud architecture and banking concepts, and most AI systems lack depth in both domains.

**APPROACH:** Intent detection routes queries to specialized engines for cloud computing (GCP, Kubernetes, infrastructure) or banking (financial analysis, loan calculations), with RAG enhancement.

**KEY ENGINEERING:**
- Multi-tier LLM fallback: Gemini 2.5 Flash → GPT-3.5 → Ollama
- FAISS vector search for retrieval-augmented responses
- Per-user authentication, chat history, and session persistence
- Command palette with keyboard shortcuts (Cmd/Ctrl+K)
- CI/CD via GitHub Actions → Docker → K3s on GCP

**STACK:** FastAPI | React 18 | Material-UI | MySQL | Kubernetes | Traefik | GCP

</details>

<div align="center">

[![Repo](https://img.shields.io/badge/VIEW_REPO-14213D?style=for-the-badge&logo=github&logoColor=white)](./momentum-ai)

</div>

---

### CLOUD-NATIVE RAG PLATFORM

> *Production-grade retrieval-augmented generation, deployed on Kubernetes.*

![Kubernetes](https://img.shields.io/badge/KUBERNETES-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![GCP](https://img.shields.io/badge/GCP-4285F4?style=for-the-badge&logo=google-cloud&logoColor=white)
![Production](https://img.shields.io/badge/PRODUCTION-14213D?style=for-the-badge&logoColor=white)

Re-architected from prototype to a fully containerized platform supporting concurrent multi-user workloads.

<details>
<summary><b>SCREENSHOTS</b></summary>

<div align="center">
<img src="assets/k8s-deployment.png" alt="Kubernetes Deployment on GCP" width="700"/>
</div>

</details>

<details>
<summary><b>TECHNICAL DETAILS</b></summary>

<br>

**CHALLENGE:** Turn a working prototype into a system that handles real users, real load, and production conditions.

**WHAT I BUILT:**
- FastAPI backend with authenticated REST endpoints for conversational AI
- Gemini 2.5 Flash integration with structured reasoning pipelines
- System prompts constrained for domain-specific responses (cloud architecture, finance)
- React frontend deployed as a Kubernetes-managed service
- MySQL with persistent volumes, so data survives pod restarts
- Traefik ingress exposing the application securely

**ISSUES RESOLVED:**
- Container image pull authentication failures
- Kubernetes DNS and service resolution
- Environment variable injection mismatches
- Database connectivity under concurrent load

**RESULT:** Multi-user deployment validated in production with no crashes and no data loss.

</details>

---

### SALES PREDICTION WITH REAL-TIME KAFKA STREAMING

> *Predict sales, stream predictions, and monitor them in real time.*

![TensorFlow](https://img.shields.io/badge/TENSORFLOW-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Kafka](https://img.shields.io/badge/KAFKA-231F20?style=for-the-badge&logo=apachekafka&logoColor=white)
![Streaming](https://img.shields.io/badge/REAL_TIME-4285F4?style=for-the-badge&logoColor=white)

End-to-end ML pipeline combining TensorFlow regression with Apache Kafka for live prediction streaming and monitoring.

<details>
<summary><b>SCREENSHOTS</b></summary>

<div align="center">
<img src="assets/sales-prediction-analysis.png" alt="Sales Prediction Analysis" width="700"/>
<br><br>
<img src="assets/kafdrop-streaming.png" alt="Kafdrop Real-Time Streaming" width="700"/>
</div>

</details>

<details>
<summary><b>TECHNICAL DETAILS</b></summary>

<br>

**GOAL:** Predict aggregated sales performance and stream predictions in real time for monitoring.

**DATA PROCESSING:**
- EDA on 500 customer transaction records covering seasonality, marketing ROI, and churn demographics
- Missing value imputation and outlier removal using the IQR method
- Feature engineering informed by correlation analysis

**ML PIPELINE:**
- Linear regression baseline for interpretability
- TensorFlow neural network (2 hidden layers) modeling non-linear relationships between marketing spend, seasonality, and sales

**REAL-TIME STREAMING:**
- Kafka message broker streams 81 prediction records to the `sales_predictions` topic
- Kafdrop web UI visualizes predictions with error analysis
- Message schema includes prediction index, predicted and actual sales, and error metrics

**STACK:** TensorFlow | Pandas | Apache Kafka | Kafdrop | Docker | Docker Compose

</details>

<div align="center">

[![Repo](https://img.shields.io/badge/VIEW_REPO-14213D?style=for-the-badge&logo=github&logoColor=white)](./sales-prediction)

</div>

---

### AAPL STOCK ANALYSIS

> *My first project: predicting Apple stock with machine learning.*

![LSTM](https://img.shields.io/badge/LSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/SCIKIT_LEARN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Finance](https://img.shields.io/badge/FINANCE-14213D?style=for-the-badge&logoColor=white)

A financial analysis project combining technical indicators, risk metrics, Monte Carlo simulation, and deep learning to analyze and predict Apple stock behavior using five years of historical data.

<details>
<summary><b>TECHNICAL DETAILS</b></summary>

<br>

**GOAL:** Build a complete stock analysis pipeline, from data collection to ML predictions, to learn the fundamentals of data science and machine learning.

**TECHNICAL ANALYSIS:**
- RSI, MACD, Bollinger Bands, and moving averages for trend identification
- Rule-based trading signal system combining momentum indicators
- Risk metrics: Value at Risk (VaR), Sortino Ratio, maximum drawdown

**ML PIPELINE:**
- Bidirectional LSTM neural network for sequence pattern recognition
- Random Forest ensemble model as a baseline
- Monte Carlo simulation generating 1,000 probabilistic price scenarios

**KEY LEARNINGS:**
- Financial data preprocessing and feature engineering
- The gap between backtesting accuracy and real-world performance

**STACK:** Python | TensorFlow/Keras | scikit-learn | pandas | yfinance | matplotlib

</details>

<div align="center">

[![Repo](https://img.shields.io/badge/VIEW_REPO-14213D?style=for-the-badge&logo=github&logoColor=white)](./aapl-stock-analysis)

</div>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## CURRENTLY

- Open to AI engineering roles, including full-stack AI systems, RAG platforms, and cloud deployment
- Focused on bridging the gap between development and production reliability
- Available immediately

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif">

## CONTACT

I welcome conversations about cloud architecture, production AI systems, and job opportunities.

<div align="center">

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/angelogustilo)
[![Email](https://img.shields.io/badge/Email-14213D?style=for-the-badge&logo=gmail&logoColor=white)](mailto:angelogustilo19@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/angelogustilo19)

</div>
