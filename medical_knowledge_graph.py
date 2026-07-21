
from neo4j import GraphDatabase
import spacy
import re
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
import sys

# ============================================================================ 
# TASK 1 & 2: Neo4j Connection Setup
# ============================================================================

uri = "bolt://127.0.0.1:7687"
username = "neo4j"
password = "AILABPROJECT"

try:
    driver = GraphDatabase.driver(uri, auth=(username, password))
    driver.verify_connectivity()
    print(" Successfully connected to Neo4j")
except Exception as e:
    print("\n Could not connect to Neo4j. Please check:")
    print("   Is Neo4j server running? (http://localhost:7474 or Neo4j Desktop)")
    print("   Is the Bolt address correct (bolt://127.0.0.1:7687)?")
    print("   Are username/password correct?")
    print("Exception message:", e)
    sys.exit(1)

# Load spaCy model for NLP
try:
    nlp = spacy.load("en_core_web_sm")
    print(" spaCy model loaded successfully")
except Exception as e:
    print("\n spaCy model 'en_core_web_sm' not found.")
    print("Run this in your environment and then retry:")
    print("  python -m pip install -U spacy")
    print("  python -m spacy download en_core_web_sm")
    print("Exception message:", e)
    driver.close()
    sys.exit(1)

# ============================================================================ 
# TASK 3: Text File Reading
# ============================================================================

def read_knowledge_file(filename='knowledge.txt'):
    """Read the knowledge text file"""
    print(f"\n{'='*60}")
    print(f" TASK 3: Reading {filename}...")
    print(f"{'='*60}")
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            lines = file.readlines()
        print(f" Found {len(lines)} entries\n")
        return lines
    except FileNotFoundError:
        print(f"\n Error: {filename} not found! Please create it in the same directory.")
        return []

# ============================================================================ 
# TASK 4: Sentence Conversion Using NLP API
# ============================================================================

def extract_entities_with_nlp(sentence):
    """
    TASK 4: Use spaCy NLP to extract disease and symptoms from sentence
    This function uses both NLP and pattern matching for robust extraction
    """
    sentence = sentence.strip()
    doc = nlp(sentence)
    
    # Method 1: Pattern matching for "X has symptoms Y, Z" format
    match = re.match(r'^\s*(.+?)\s+has\s+symptoms?\s+(.+?)[\.\s]*$', sentence, re.IGNORECASE)
    if match:
        disease = match.group(1).strip()
        symptoms_str = match.group(2).strip().rstrip('.')
        symptoms = [s.strip() for s in re.split(r',\s*|\s+and\s+', symptoms_str) if s.strip()]
        
        # Use NLP to verify entities
        entities = [ent.text for ent in doc.ents]
        print(f"  NLP Entities detected: {entities if entities else 'None (using pattern match)'}")
        
        return disease, symptoms
    
    # Method 2: Pure NLP entity extraction (fallback)
    entities = [ent.text for ent in doc.ents]
    if len(entities) >= 2:
        disease = entities[0]
        symptoms = entities[1:]
        print(f"  NLP Entities detected: {entities}")
        return disease, symptoms
    
    print(f"    Could not extract entities from: {sentence}")
    return None, None

# ============================================================================ 
# TASK 5: Generate and Execute Neo4j Queries
# ============================================================================

def clear_database(tx):
    """Clear existing data to avoid duplicates when re-running"""
    tx.run("MATCH (n) DETACH DELETE n")

def create_disease_and_symptoms(tx, disease_name, symptoms, severity="moderate", prevalence="common"):
    """
    TASK 5 & 8: Create disease and symptom nodes with extended properties
    Includes severity and prevalence as additional information (Task 8)
    """
    # Create Disease node with extended properties (Task 8 requirement)
    tx.run("""
        MERGE (d:Disease {name: $disease_name})
        ON CREATE SET 
            d.description = 'Medical condition',
            d.severity = $severity,
            d.prevalence = $prevalence,
            d.created_at = datetime()
    """, disease_name=disease_name, severity=severity, prevalence=prevalence)
    
    # Create Symptom nodes and relationships with extended properties
    for symptom in symptoms:
        if not symptom:
            continue
        
        # Create Symptom node with commonality property (Task 8)
        tx.run("""
            MERGE (s:Symptom {name: $symptom_name})
            ON CREATE SET s.commonality = 'common', s.type = 'physical'
        """, symptom_name=symptom)
        
        # Create relationship with severity attribute (Task 8)
        tx.run("""
            MATCH (d:Disease {name: $disease_name})
            MATCH (s:Symptom {name: $symptom_name})
            MERGE (d)-[r:HAS_SYMPTOM]->(s)
            ON CREATE SET r.severity = 'moderate', r.frequency = 'common'
        """, disease_name=disease_name, symptom_name=symptom)

def load_knowledge_from_file(filename='knowledge.txt'):
    """
    TASK 3, 4, 5: Read file, extract entities with NLP, create Neo4j queries
    """
    lines = read_knowledge_file(filename)
    if not lines:
        return []
    
    print(f"\n{'='*60}")
    print(f" TASK 4 & 5: NLP Processing & Neo4j Query Generation")
    print(f"{'='*60}")
    
    success_count = 0
    all_diseases = []
    
    with driver.session() as session:
        # Clear existing data to avoid duplicates
        print("Clearing existing database...")
        session.execute_write(clear_database)
        print("✓ Database cleared\n")
        
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            print(f"\n[{i}] Processing: {line}")
            
            # TASK 4: Extract entities using NLP
            disease, symptoms = extract_entities_with_nlp(line)
            
            if disease and symptoms:
                try:
                    # TASK 5: Generate and execute Neo4j queries
                    session.execute_write(create_disease_and_symptoms, disease, symptoms)
                    print(f"   Added: {disease} → {len(symptoms)} symptoms")
                    all_diseases.append((disease, symptoms))
                    success_count += 1
                except Exception as e:
                    print(f"   Failed to add {disease}: {e}")
            else:
                print(f"   Skipped (could not parse)")
    
    print(f"\n{'='*60}")
    print(f" Successfully added {success_count} diseases to knowledge graph!")
    print(f"{'='*60}")
    return all_diseases

# ============================================================================ 
# TASK 6: Bayesian Network for Medical Diagnosis
# ============================================================================

def create_bayesian_network():
    """
    TASK 6: Create Bayesian Network for probabilistic diagnosis
    Enhanced with more realistic probability distributions
    """
    print(f"\n{'='*60}")
    print(f" TASK 6: Creating Bayesian Network for Diagnosis...")
    print(f"{'='*60}")
    
    # Define network structure
    model = BayesianNetwork([
        ('Fever', 'Flu'),
        ('Cough', 'Flu'),
        ('Fever', 'COVID-19'),
        ('Cough', 'COVID-19'),
        ('Headache', 'Migraine'),
        ('Fever', 'Pneumonia'),
        ('Cough', 'Pneumonia')
    ])
    
    # Prior probabilities for symptoms
    cpd_fever = TabularCPD(
        variable='Fever', 
        variable_card=2, 
        values=[[0.7], [0.3]],  # [No Fever, Fever]
        state_names={'Fever': ['No', 'Yes']}
    )
    
    cpd_cough = TabularCPD(
        variable='Cough', 
        variable_card=2, 
        values=[[0.8], [0.2]],  # [No Cough, Cough]
        state_names={'Cough': ['No', 'Yes']}
    )
    
    cpd_headache = TabularCPD(
        variable='Headache', 
        variable_card=2, 
        values=[[0.75], [0.25]],  # [No Headache, Headache]
        state_names={'Headache': ['No', 'Yes']}
    )
    
    # Conditional probabilities for diseases given symptoms
    cpd_flu = TabularCPD(
        variable='Flu', 
        variable_card=2,
        values=[
            [0.95, 0.7, 0.8, 0.3],   # P(No Flu | Fever, Cough combinations)
            [0.05, 0.3, 0.2, 0.7]    # P(Flu | Fever, Cough combinations)
        ],
        evidence=['Fever', 'Cough'], 
        evidence_card=[2, 2],
        state_names={'Flu': ['No', 'Yes'], 'Fever': ['No', 'Yes'], 'Cough': ['No', 'Yes']}
    )
    
    cpd_covid = TabularCPD(
        variable='COVID-19', 
        variable_card=2,
        values=[
            [0.98, 0.8, 0.85, 0.4],   # P(No COVID | Fever, Cough)
            [0.02, 0.2, 0.15, 0.6]    # P(COVID | Fever, Cough)
        ],
        evidence=['Fever', 'Cough'], 
        evidence_card=[2, 2],
        state_names={'COVID-19': ['No', 'Yes'], 'Fever': ['No', 'Yes'], 'Cough': ['No', 'Yes']}
    )
    
    cpd_migraine = TabularCPD(
        variable='Migraine', 
        variable_card=2,
        values=[[0.9, 0.2], [0.1, 0.8]],  # P(Migraine | Headache)
        evidence=['Headache'], 
        evidence_card=[2],
        state_names={'Migraine': ['No', 'Yes'], 'Headache': ['No', 'Yes']}
    )
    
    cpd_pneumonia = TabularCPD(
        variable='Pneumonia',
        variable_card=2,
        values=[
            [0.97, 0.85, 0.88, 0.5],   # P(No Pneumonia | Fever, Cough)
            [0.03, 0.15, 0.12, 0.5]    # P(Pneumonia | Fever, Cough)
        ],
        evidence=['Fever', 'Cough'],
        evidence_card=[2, 2],
        state_names={'Pneumonia': ['No', 'Yes'], 'Fever': ['No', 'Yes'], 'Cough': ['No', 'Yes']}
    )
    
    # Add CPDs to model
    model.add_cpds(cpd_fever, cpd_cough, cpd_headache, cpd_flu, cpd_covid, cpd_migraine, cpd_pneumonia)
    
    # Validate model
    assert model.check_model()
    print(" Bayesian Network created and validated successfully!")
    print(f"  Nodes: {model.nodes()}")
    print(f"  Edges: {model.edges()}")
    
    return model

def diagnose_with_bayesian_network(model, symptoms_dict):
    """
    TASK 6: Use Bayesian Network for probabilistic diagnosis
    """
    print(f"\n{'='*60}")
    print(f" TASK 6: Bayesian Network Diagnosis")
    print(f"{'='*60}")
    print(f"Input Symptoms: {symptoms_dict}")
    
    inference = VariableElimination(model)
    diseases = ['Flu', 'COVID-19', 'Migraine', 'Pneumonia']
    
    results = []
    for disease in diseases:
        try:
            result = inference.query(variables=[disease], evidence=symptoms_dict)
            prob_yes = result.values[1]  # Probability of having the disease
            results.append((disease, prob_yes))
            print(f"\n{disease}:")
            print(f"  Probability: {prob_yes:.2%}")
        except Exception as e:
            print(f"\n{disease}: Cannot infer - {e}")
    
    # Sort by probability and show most likely diagnosis
    results.sort(key=lambda x: x[1], reverse=True)
    if results:
        print(f"\n Most Likely Diagnosis: {results[0][0]} ({results[0][1]:.2%})")
    
    return results

# ============================================================================ 
# TASK 7: Query the Knowledge Graph
# ============================================================================

def query_diseases_by_symptoms(*symptoms):
    """
    TASK 7: Query Neo4j knowledge graph based on symptoms
    """
    if not symptoms or all(not s for s in symptoms):
        print(" No symptoms provided for query.")
        return []
    
    print(f"\n{'='*60}")
    print(f" TASK 7: Querying diseases with symptoms: {', '.join(symptoms)}")
    print(f"{'='*60}")
    
    with driver.session() as session:
        result = session.run("""
            MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
            WHERE s.name IN $symptoms
            WITH d, collect(DISTINCT s.name) as matching_symptoms
            RETURN d.name as disease, 
                   matching_symptoms,
                   d.severity as severity,
                   d.prevalence as prevalence,
                   size(matching_symptoms) as match_count
            ORDER BY match_count DESC, d.name
        """, symptoms=list(symptoms))
        
        diseases = []
        for record in result:
            disease = record['disease']
            matching = record['matching_symptoms']
            severity = record.get('severity', 'unknown')
            match_count = record['match_count']
            
            print(f"  • {disease} (Severity: {severity})")
            print(f"    Matching symptoms ({match_count}): {', '.join(matching)}")
            diseases.append(disease)
        
        if not diseases:
            print("  No diseases found with these symptoms.")
        
        return diseases

def query_all_symptoms_for_disease(disease_name):
    """Get all symptoms for a specific disease"""
    with driver.session() as session:
        result = session.run("""
            MATCH (d:Disease {name: $disease})-[:HAS_SYMPTOM]->(s:Symptom)
            RETURN collect(s.name) as symptoms
        """, disease=disease_name)
        record = result.single()
        return record['symptoms'] if record else []

#========================================================================
# TASK 8: Handle Complex Sentences and Patient Data
# =========================================================================

def parse_complex_sentence(sentence):
    
    print(f"\n{'='*60}")
    print(f" TASK 8: Parsing Complex Sentence")
    print(f"{'='*60}")
    print(f"Input: {sentence}")
    
    # Pattern to extract symptoms from "has X and Y" format
    symptom_pattern = r'has\s+(.+?),?\s+(?:therefore|so|thus)'
    match = re.search(symptom_pattern, sentence, re.IGNORECASE)
    
    if match:
        symptoms_str = match.group(1)
        symptoms = [s.strip() for s in re.split(r'\s+and\s+|\s*,\s*', symptoms_str)]
        print(f"Extracted symptoms: {symptoms}")
        return symptoms
    
    # Fallback: use NLP
    doc = nlp(sentence)
    symptoms = [ent.text for ent in doc.ents if ent.label_ in ['SYMPTOM', 'DISEASE']]
    print(f"NLP extracted: {symptoms if symptoms else 'None'}")
    return symptoms

def add_patient_data(tx, patient_name, age, symptoms, location="Unknown"):
    """
    TASK 8: Add patient data with extended information (age, location)
    """
    # Create Patient node with extended properties
    tx.run("""
        MERGE (p:Patient {name: $name}) 
        SET p.age = $age, 
            p.location = $location,
            p.recorded_at = datetime()
    """, name=patient_name, age=age, location=location)
    
    # Link patient to symptoms
    for symptom in symptoms:
        if not symptom:
            continue
        tx.run("MERGE (s:Symptom {name: $symptom})", symptom=symptom)
        tx.run("""
            MATCH (p:Patient {name: $name})
            MATCH (s:Symptom {name: $symptom})
            MERGE (p)-[r:HAS_SYMPTOM]->(s)
            ON CREATE SET r.reported_at = datetime()
        """, name=patient_name, symptom=symptom)

def add_multiple_patients():
   
    print(f"\n{'='*60}")
    print(f" TASK 8: Adding Multiple Patient Records")
    print(f"{'='*60}")
    
    # Sample patient data 
    patients_data = [
    ("Ahmed Khan", 28, ["Fever", "Cough"], "Lahore"),
    ("Fatima Ali", 35, ["Headache", "Nausea"], "Karachi"),
    ("Hassan Malik", 42, ["Fever", "Shortness of Breath"], "Islamabad"),
    ("Ayesha Ahmed", 29, ["Cough", "Fatigue"], "Lahore"),
    ("Zainab Hussain", 55, ["Chest Pain", "Shortness of Breath"], "Rawalpindi"),
    ("Bilal Raza", 31, ["Fever", "Cough", "Fatigue"], "Faisalabad"),
    ("Arwa Sheikh", 27, ["Headache", "Fever"], "Multan"),
    ("Usman Tariq", 48, ["Cough", "Chest Pain"], "Peshawar"),
    ("Maryam Siddiqui", 33, ["Nausea", "Fatigue"], "Quetta"),
    ("Ali Haider", 39, ["Fever", "Headache", "Cough"], "Sialkot"),
    ("Hira Iqbal", 26, ["Shortness of Breath", "Fatigue"], "Lahore"),
    ("Kamran Abbas", 52, ["Chest Pain", "Cough", "Fatigue"], "Karachi"),
    ("Nida Farooq", 30, ["Fever", "Nausea"], "Islamabad"),
    ("Saad Butt", 44, ["Headache", "Fatigue"], "Lahore"),
    ("Zara Yousaf", 36, ["Cough", "Fever", "Shortness of Breath"], "Gujranwala")
]
    
    success_count = 0
    
    with driver.session() as session:
        for name, age, symptoms, location in patients_data:
            try:
                session.execute_write(add_patient_data, name, age, symptoms, location)
                print(f"   Added patient: {name} (Age: {age}, Location: {location})")
                print(f"    Symptoms: {', '.join(symptoms)}")
                success_count += 1
            except Exception as e:
                print(f"  Failed to add {name}: {e}")
    
    print(f"\n{'='*60}")
    print(f" Successfully added {success_count}/{len(patients_data)} patients!")
    print(f"{'='*60}")
    
    return success_count

def display_patient_statistics():
    """Display comprehensive statistics about patients in the system"""
    print(f"\n{'='*60}")
    print(f" PATIENT STATISTICS & ANALYSIS")
    print(f"{'='*60}")
    
    with driver.session() as session:
        # Total patients
        patient_count = session.run(
            "MATCH (p:Patient) RETURN count(p) as count"
        ).single()["count"]
        
        print(f"\n Overview:")
        print(f"  Total Patients: {patient_count}")
        
        if patient_count == 0:
            print("  No patients in the system.")
            return
        
        # Patients by location
        print(f"\n Geographic Distribution:")
        location_stats = session.run("""
            MATCH (p:Patient)
            RETURN p.location as location, count(p) as count
            ORDER BY count DESC
        """)
        for record in location_stats:
            print(f"  • {record['location']}: {record['count']} patient(s)")
        
        # Age distribution
        print(f"\n Age Statistics:")
        age_stats = session.run("""
            MATCH (p:Patient)
            RETURN min(p.age) as youngest, 
                   max(p.age) as oldest, 
                   toInteger(avg(p.age)) as average
        """).single()
        print(f"  Youngest: {age_stats['youngest']} years")
        print(f"  Oldest: {age_stats['oldest']} years")
        print(f"  Average: {age_stats['average']} years")
        
        # Most common symptoms among patients
        print(f"\n Most Common Symptoms Among Patients:")
        symptom_stats = session.run("""
            MATCH (p:Patient)-[:HAS_SYMPTOM]->(s:Symptom)
            RETURN s.name as symptom, count(p) as patient_count
            ORDER BY patient_count DESC
            LIMIT 10
        """)
        for i, record in enumerate(symptom_stats, 1):
            print(f"  {i}. {record['symptom']}: {record['patient_count']} patient(s)")
        
        # Patients with multiple symptoms (complex cases)
        print(f"\n  Complex Cases (3+ symptoms):")
        complex_cases = session.run("""
            MATCH (p:Patient)-[:HAS_SYMPTOM]->(s:Symptom)
            WITH p, collect(s.name) as symptoms
            WHERE size(symptoms) >= 3
            RETURN p.name as name, 
                   p.age as age,
                   p.location as location,
                   symptoms,
                   size(symptoms) as symptom_count
            ORDER BY symptom_count DESC
            LIMIT 5
        """)
        
        complex_count = 0
        for record in complex_cases:
            complex_count += 1
            print(f"\n  • {record['name']} (Age: {record['age']}, {record['location']})")
            print(f"    {record['symptom_count']} symptoms: {', '.join(record['symptoms'])}")
        
        if complex_count == 0:
            print("  No complex cases found.")

def analyze_patient_disease_correlation():
    """
    TASK 8 Advanced: Analyze which patients might have which diseases
    based on symptom matching
    """
    print(f"\n{'='*60}")
    print(f" PATIENT-DISEASE CORRELATION ANALYSIS")
    print(f"{'='*60}")
    
    with driver.session() as session:
        # Find patients and their possible diseases based on symptom overlap
        correlations = session.run("""
            MATCH (p:Patient)-[:HAS_SYMPTOM]->(s:Symptom)<-[:HAS_SYMPTOM]-(d:Disease)
            WITH p, d, collect(DISTINCT s.name) as matching_symptoms
            WHERE size(matching_symptoms) >= 1
            RETURN p.name as patient,
                   p.age as age,
                   d.name as disease,
                   matching_symptoms,
                   size(matching_symptoms) as match_count
            ORDER BY p.name, match_count DESC
        """)
        
        current_patient = None
        patient_count = 0
        
        for record in correlations:
            if current_patient != record['patient']:
                current_patient = record['patient']
                patient_count += 1
                print(f"\n {record['patient']} (Age: {record['age']})")
                print(f"   Possible Diseases:")
            
            print(f"     • {record['disease']} ({record['match_count']} matching symptoms)")
            print(f"       Symptoms: {', '.join(record['matching_symptoms'])}")
        
        if patient_count == 0:
            print("\n   No correlations found. This may happen if:")
            print("     - Patients have symptoms not in disease knowledge base")
            print("     - Database needs more disease-symptom relationships")

def query_patients_by_criteria():
    """
    TASK 8: Advanced patient queries demonstrating complex sentence handling
    """
    print(f"\n{'='*60}")
    print(f" TASK 8: Advanced Patient Queries")
    print(f"{'='*60}")
    
    with driver.session() as session:
        # Query 1: Patients with specific symptom
        print("\n  Patients with Fever:")
        result = session.run("""
            MATCH (p:Patient)-[:HAS_SYMPTOM]->(s:Symptom {name: 'Fever'})
            RETURN p.name as name, p.age as age, p.location as location
            ORDER BY p.age
        """)
        for record in result:
            print(f"   • {record['name']} (Age: {record['age']}, {record['location']})")
        
        # Query 2: Patients from specific location with multiple symptoms
        print("\n  Patients from Lahore with multiple symptoms:")
        result = session.run("""
            MATCH (p:Patient {location: 'Lahore'})-[:HAS_SYMPTOM]->(s:Symptom)
            WITH p, collect(s.name) as symptoms
            WHERE size(symptoms) >= 2
            RETURN p.name as name, p.age as age, symptoms, size(symptoms) as count
            ORDER BY count DESC
        """)
        for record in result:
            print(f"   • {record['name']} (Age: {record['age']})")
            print(f"     {record['count']} symptoms: {', '.join(record['symptoms'])}")
        
        # Query 3: Age groups and common symptoms
        print("\n  Symptom distribution by age group:")
        result = session.run("""
            MATCH (p:Patient)-[:HAS_SYMPTOM]->(s:Symptom)
            WITH CASE 
                WHEN p.age < 30 THEN 'Young (< 30)'
                WHEN p.age < 45 THEN 'Middle (30-44)'
                ELSE 'Senior (45+)'
            END as age_group, s.name as symptom
            RETURN age_group, symptom, count(*) as frequency
            ORDER BY age_group, frequency DESC
        """)
        
        current_group = None
        for record in result:
            if current_group != record['age_group']:
                current_group = record['age_group']
                print(f"\n   {current_group}:")
            print(f"     • {record['symptom']}: {record['frequency']} patient(s)")

# ============================================================================ 
# Statistics and Display Functions
# ============================================================================

def display_knowledge_graph_stats():
    """Display comprehensive statistics about the knowledge graph"""
    print(f"\n{'='*60}")
    print(f" KNOWLEDGE GRAPH STATISTICS")
    print(f"{'='*60}")
    
    with driver.session() as session:
        # Count nodes
        disease_count = session.run("MATCH (d:Disease) RETURN count(d) as count").single()["count"]
        symptom_count = session.run("MATCH (s:Symptom) RETURN count(s) as count").single()["count"]
        patient_count = session.run("MATCH (p:Patient) RETURN count(p) as count").single()["count"]
        relationship_count = session.run("MATCH ()-[r:HAS_SYMPTOM]->() RETURN count(r) as count").single()["count"]
        
        print(f"Total Diseases: {disease_count}")
        print(f"Total Unique Symptoms: {symptom_count}")
        print(f"Total Patients: {patient_count}")
        print(f"Total Relationships: {relationship_count}")
        print(f"{'='*60}")
        
        # Show sample diseases
        print(f"\n Sample Diseases (First 10):")
        for record in session.run("""
            MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
            WITH d, collect(s.name) as symptoms
            RETURN d.name as disease, 
                   symptoms,
                   d.severity as severity
            ORDER BY d.name
            LIMIT 10
        """):
            symptoms_str = ", ".join(record["symptoms"][:5])
            if len(record["symptoms"]) > 5:
                symptoms_str += f"... (+{len(record['symptoms'])-5} more)"
            severity = record.get('severity', 'N/A')
            print(f"  • {record['disease']} (Severity: {severity})")
            print(f"    Symptoms: {symptoms_str}")

# ============================================================================ 
# MAIN FUNCTION - Executes all tasks
# ============================================================================

def main():
    """Main function that executes all project tasks"""
    print("\n" + "="*60)
    print(" MEDICAL KNOWLEDGE GRAPH SYSTEM")
    print("    Complete Implementation - All Tasks (1-8)")
    print("="*60)
    
    try:
        # TASK 3, 4, 5: Load knowledge from file using NLP and create graph
        all_diseases = load_knowledge_from_file('knowledge.txt')
        
        if not all_diseases:
            print("\n No diseases loaded. Exiting.")
            return
        
        # Display statistics
        display_knowledge_graph_stats()
        
        # TASK 7: Query the knowledge graph
        print("\n" + "="*60)
        print("TASK 7: EXAMPLE QUERIES")
        print("="*60)
        
        query_diseases_by_symptoms('Fever')
        query_diseases_by_symptoms('Fever', 'Cough')
        query_diseases_by_symptoms('Headache', 'Nausea')
        
        # TASK 6: Bayesian Network diagnosis
        bn_model = create_bayesian_network()
        
        print("\n" + "="*60)
        print("TASK 6: BAYESIAN NETWORK DIAGNOSIS EXAMPLES")
        print("="*60)
        
        print("\n--- Test Case 1: Patient with Fever and Cough ---")
        diagnose_with_bayesian_network(bn_model, {'Fever': 1, 'Cough': 1, 'Headache': 0})
        
        print("\n--- Test Case 2: Patient with only Headache ---")
        diagnose_with_bayesian_network(bn_model, {'Fever': 0, 'Cough': 0, 'Headache': 1})
        
        print("\n--- Test Case 3: Patient with Fever only ---")
        diagnose_with_bayesian_network(bn_model, {'Fever': 1, 'Cough': 0, 'Headache': 0})
        
        # ========================================================================
        # TASK 8: Complex sentence handling and patient data (ENHANCED WITH 15 PATIENTS)
        # ========================================================================
        print("\n" + "="*60)
        print("TASK 8: COMPLEX SENTENCE PARSING & PATIENT DATA")
        print("="*60)
        
        # Example 1: Parse complex sentence (original requirement)
        complex_sentence = "Alice has Fever and Cough, therefore she might have Flu or COVID-19."
        symptoms = parse_complex_sentence(complex_sentence)
        
        # Add multiple patients to demonstrate extensibility (15 patients total)
        patient_count = add_multiple_patients()
        
        # Display comprehensive patient statistics
        display_patient_statistics()
        
        # Advanced: Analyze patient-disease correlations
        analyze_patient_disease_correlation()
        
        # Advanced: Demonstrate complex patient queries
        query_patients_by_criteria()
        
        # Final summary
        print(f"\n{'='*60}")
        print(" ALL TASKS COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        print("\nCompleted Tasks:")
        print("   Task 1: Setup and Installation")
        print("   Task 2: Neo4j Connection")
        print("   Task 3: Text File Reading")
        print("   Task 4: NLP Entity Extraction")
        print("   Task 5: Neo4j Query Generation")
        print("   Task 6: Bayesian Network Diagnosis")
        print("   Task 7: Knowledge Graph Querying")
        print("   Task 8: Complex Sentences & Extended Properties")
        print(f"\n Summary Statistics:")
        print(f"   Diseases in Knowledge Base: {len(all_diseases)}")
        print(f"   Patients Added: {patient_count}")
        
        # Get final counts from database
        with driver.session() as session:
            final_stats = session.run("""
                MATCH (d:Disease) WITH count(d) as diseases
                MATCH (s:Symptom) WITH diseases, count(s) as symptoms
                MATCH (p:Patient) WITH diseases, symptoms, count(p) as patients
                MATCH ()-[r:HAS_SYMPTOM]->() 
                RETURN diseases, symptoms, patients, count(r) as relationships
            """).single()
            
            if final_stats:
                print(f"   Total Graph Nodes: {final_stats['diseases'] + final_stats['symptoms'] + final_stats['patients']}")
                print(f"   Total Relationships: {final_stats['relationships']}")
        
        print(f"{'='*60}")
        
    except FileNotFoundError:
        print("\n Error: knowledge.txt not found! Please create it in the same directory.")
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        driver.close()
        print("\n Neo4j connection closed")
        print("="*60)

if __name__ == "__main__":
    main()