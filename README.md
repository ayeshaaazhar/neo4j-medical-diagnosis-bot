# Medical Knowledge Graph & Diagnosis AI

A hybrid AI system that builds a **medical knowledge graph** from natural language text and performs **probabilistic disease diagnosis** using a Bayesian Network. It combines graph databases, NLP, and probabilistic reasoning into a single end-to-end pipeline.

## Overview

This project reads plain-English sentences describing diseases and their symptoms (e.g. *"Flu has symptoms Fever, Cough, Body Aches, Fatigue."*), extracts structured entities using **spaCy NLP**, and stores them as a graph in **Neo4j**. It then layers a **Bayesian Network** on top of key symptoms to estimate the probability of specific diagnoses given a patient's reported symptoms, and demonstrates graph querying over synthetic patient data.

## Features

- **Knowledge Graph Construction** — Parses a text knowledge base and builds a Neo4j graph of `Disease` –[`HAS_SYMPTOM`]→ `Symptom` relationships, with properties like severity and prevalence.
- **NLP-Based Entity Extraction** — Uses spaCy along with regex pattern matching to robustly extract disease/symptom pairs from free-form sentences.
- **Probabilistic Diagnosis** — A Bayesian Network (via `pgmpy`) models conditional dependencies between symptoms (Fever, Cough, Headache) and diseases (Flu, COVID-19, Migraine, Pneumonia), returning ranked diagnosis probabilities.
- **Graph Querying** — Example Cypher queries to find diseases matching a set of symptoms, and to analyze synthetic patient data (correlations, age-group symptom distribution, multi-symptom filtering).
- **Complex Sentence Parsing** — Handles more elaborate sentence structures (e.g. "Alice has Fever and Cough, therefore she might have Flu or COVID-19").
- **Synthetic Patient Data** — Generates and stores sample patients linked to symptoms for realistic querying and statistics.

## Tech Stack

| Component            | Purpose                                  |
|-----------------------|-------------------------------------------|
| [Neo4j](https://neo4j.com/)          | Graph database for diseases/symptoms/patients |
| [spaCy](https://spacy.io/)          | NLP entity extraction                    |
| [pgmpy](https://pgmpy.org/)          | Bayesian Network modeling & inference    |
| Python (`re`, `sys`) | Text parsing and orchestration           |

## Project Structure

```
medical-knowledge-graph-ai/
├── medical_knowledge_graph.py   # Main script — runs the full pipeline
├── knowledge.txt                # Disease-symptom knowledge base (input)
├── requirements.txt              # Python dependencies
└── README.md
```

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/medical-knowledge-graph-ai.git
cd medical-knowledge-graph-ai
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Set up Neo4j
- Install [Neo4j Desktop](https://neo4j.com/download/) or run a local Neo4j server.
- Create a database and set the credentials to match `medical_knowledge_graph.py` (or update them there):
  ```python
  uri = "bolt://127.0.0.1:7687"
  username = "neo4j"
  password = "AILABPROJECT"
  ```
- Make sure the server is running before executing the script (default Bolt port: `7687`).

### 4. Run the script
```bash
python medical_knowledge_graph.py
```

## How It Works

1. **Load & Parse** — Reads `knowledge.txt` line by line and uses spaCy + regex to extract `(disease, [symptoms])` pairs.
2. **Build the Graph** — Writes `Disease` and `Symptom` nodes into Neo4j, connected via `HAS_SYMPTOM` relationships with metadata (severity, prevalence, frequency).
3. **Query the Graph** — Runs example Cypher queries to find diseases matching given symptoms (e.g. `Fever + Cough`).
4. **Diagnose Probabilistically** — Builds a Bayesian Network over a subset of diseases/symptoms and runs variable elimination inference to rank likely diagnoses for a given symptom profile.
5. **Patient Simulation** — Adds sample patients with symptoms/locations/ages, then runs analytical queries (correlations, demographics, multi-symptom filters).

## Example Output

```
--- Test Case 1: Patient with Fever and Cough ---
Flu:
  Probability: 70.00%
COVID-19:
  Probability: 60.00%
Pneumonia:
  Probability: 50.00%

Most Likely Diagnosis: Flu (70.00%)
```

## Notes & Limitations

- The Bayesian Network currently models only a subset of diseases (Flu, COVID-19, Migraine, Pneumonia) and 3 symptoms (Fever, Cough, Headache); it can be extended to cover the full knowledge base.
- Neo4j credentials are hardcoded for local development — replace with environment variables before any real deployment.
- `knowledge.txt` uses a simple `"<Disease> has symptoms <A, B, C, D>."` format; sentences outside this pattern fall back to spaCy's generic entity recognition, which may not always extract correctly.
