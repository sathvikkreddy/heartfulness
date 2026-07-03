# Heart Disease CDSS Architecture

```mermaid
flowchart LR
    subgraph UserLayer["User / Clinical Operator"]
        Clinician["Clinician enters 13 patient parameters"]
    end

    subgraph Presentation["Presentation Layer"]
        Streamlit["Streamlit Frontend<br/>frontend/streamlit_app.py"]
    end

    subgraph Backend["Application Routing Layer"]
        FastAPI["FastAPI Service<br/>/health<br/>/model-info<br/>/predict"]
        Schema["Schema Validator<br/>Pydantic PatientFeatures"]
    end

    subgraph MLPipeline["ML Inference Pipeline"]
        Preprocess["Preprocessing Filter<br/>StandardScaler"]
        Classifier["Classifier Engine<br/>RandomForestClassifier"]
        Threshold["Decision Filter<br/>threshold = 0.58"]
        Explain["Explanation Filter<br/>request-specific top factors"]
    end

    subgraph Registry["Model Artifact Registry"]
        Pointer["production_model.json"]
        Model["heart_rf_v1.0.0.joblib"]
        Metadata["heart_rf_v1.0.0_metadata.json"]
    end

    subgraph Observability["Privacy-Safe Telemetry"]
        Logs["logs/prediction_events.jsonl<br/>no patient features stored"]
    end

    Clinician --> Streamlit
    Streamlit -->|"POST /predict JSON"| FastAPI
    FastAPI --> Schema
    Schema --> Preprocess
    Preprocess --> Classifier
    Classifier --> Threshold
    Threshold --> Explain
    Explain -->|"risk label, probability,<br/>model version, factors"| FastAPI
    FastAPI --> Streamlit
    Streamlit --> Clinician

    FastAPI --> Pointer
    Pointer --> Model
    Pointer --> Metadata
    Model --> Classifier
    Metadata --> FastAPI

    FastAPI --> Logs
```

## Pattern Mapping

- **Client-Server / Model-as-a-Service:** Streamlit is the client. FastAPI owns validation, model loading, inference, explanation, and telemetry.
- **Pipes and Filters:** The request flows through schema validation, preprocessing, classifier inference, threshold decisioning, explanation, response formatting, and telemetry.
