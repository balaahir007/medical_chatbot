from flask import Flask, render_template, request
from dotenv import load_dotenv
import os
import re

from src.helper import download_embeddings, load_pdf_file, text_split
from langchain_community.vectorstores import FAISS

# --------------------------------------------------
# App setup
# --------------------------------------------------
app = Flask(__name__)
load_dotenv()

# --------------------------------------------------
# Embeddings
# --------------------------------------------------
embeddings = download_embeddings()

# --------------------------------------------------
# FAISS Vector Store
# --------------------------------------------------
DATA_PATH = "data"
FAISS_PATH = "faiss_index"

if not os.path.exists(FAISS_PATH):
    print("Creating FAISS index...")
    documents = load_pdf_file(DATA_PATH)
    text_chunks = text_split(documents)
    vector_store = FAISS.from_documents(text_chunks, embeddings)
    vector_store.save_local(FAISS_PATH)
else:
    print("Loading existing FAISS index...")
    vector_store = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

retriever = vector_store.as_retriever(search_kwargs={"k": 3})


# --------------------------------------------------
# Medical Question Checker
# --------------------------------------------------
def is_medical_question(query: str) -> bool:
    """Check if question is medical-related"""
    medical_keywords = [
        'health', 'medical', 'doctor', 'disease', 'symptom', 'treatment',
        'medicine', 'drug', 'therapy', 'pain', 'illness', 'patient',
        'hospital', 'diet', 'exercise', 'nutrition', 'vaccine',
        'covid', 'flu', 'cold', 'cancer', 'diabetes', 'heart', 'blood',
        'pressure', 'cholesterol', 'mental', 'depression', 'anxiety',
        'sleep', 'infection', 'allergy', 'asthma', 'weight', 'healthy',
        'wellness', 'fitness', 'body', 'skin', 'hair', 'bone', 'muscle',
        'pregnancy', 'baby', 'child', 'elderly', 'senior', 'cure', 'heal',
        'wound', 'fever', 'cough', 'breath', 'clinic', 'checkup',
        'sick', 'sickness', 'ill', 'hurt', 'ache', 'aching',
        'nausea', 'vomit', 'diarrhea', 'constipation', 'headache',
        'migraine', 'dizzy', 'dizziness', 'weakness', 'fatigue', 'tired',
        'swelling', 'swollen', 'rash', 'bruise', 'bleed',
        'bleeding', 'fracture', 'broken', 'sprain', 'strain',
        'surgery', 'operation', 'biopsy', 'scan', 'xray', 'ultrasound',
        'prescription', 'dose', 'dosage', 'side effect',
        'vaccination', 'immunization', 'physical',
        'psychiatry', 'psychology', 'therapist',
        'dentist', 'dental', 'eye', 'vision', 'hearing', 'ear',
        'calorie', 'protein', 'vitamin',
        'supplement', 'workout', 'yoga',
        'meditation', 'stress', 'panic', 'phobia',
        'bipolar', 'schizophrenia', 'autism', 'adhd', 'dyslexia',
        'obesity', 'overweight', 'underweight', 'anorexia', 'bulimia',
        'arthritis', 'osteoporosis', 'rheumatoid', 'gout',
        'hypertension', 'hypotension', 'arrhythmia', 'palpitation',
        'stroke', 'aneurysm', 'embolism', 'thrombosis', 'clot',
        'pneumonia', 'bronchitis', 'tuberculosis',
        'gastric', 'ulcer', 'ibs', 'crohn', 'colitis', 'hepatitis',
        'kidney', 'dialysis', 'liver', 'pancreas', 'thyroid',
        'hormone', 'insulin', 'glucose', 'metabolism',
        'triglyceride', 'lipid', 'sodium', 'calcium', 'potassium',
        'anemia', 'leukemia', 'lymphoma', 'melanoma', 'carcinoma',
        'tumor', 'chemotherapy', 'radiation', 'oncology',
        'dermatology', 'cardiology', 'neurology', 'orthopedics',
        'pediatrics', 'geriatrics', 'obstetrics', 'gynecology',
        'urology', 'immunology', 'pathology',
        'emergency', 'er', 'icu', 'ward', 'bed',
        'nurse', 'physician', 'specialist', 'surgeon', 'consultant',
        'diagnosis', 'prognosis', 'autopsy',
        'first aid', 'cpr', 'rescue', 'ambulance',
        'pregnant', 'trimester', 'labor', 'delivery',
        'newborn', 'infant', 'toddler', 'puberty', 'menopause',
        'contraception', 'birth control', 'abortion', 'miscarriage',
        'hiv', 'aids', 'std', 'sti', 'herpes', 'gonorrhea', 'syphilis',
        'coronavirus', 'pandemic', 'epidemic', 'quarantine',
        'booster', 'pfizer', 'moderna', 'astrazeneca',
        'otc', 'generic', 'brand',
        'antibiotic', 'antiviral', 'antifungal', 'antiseptic',
        'painkiller', 'aspirin', 'ibuprofen',
        'acetaminophen', 'tylenol', 'advil', 'naproxen',
        'antihistamine', 'decongestant',
        'probiotic', 'prebiotic', 'enzyme', 'mineral',
        'herbal', 'natural', 'alternative', 'homeopathy', 'acupuncture'
    ]
    
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in medical_keywords)


# --------------------------------------------------
# Answer Function with Medical Filter
# --------------------------------------------------
def retrieval_only_answer(query: str) -> str:
    """Generate medical answer based on context"""
    
    # Check if question is medical-related
    if not is_medical_question(query):
        return (
            "I'm a Medical Assistant specialized in health and medical questions only. "
            "I can't help with that topic.\n\n"
            "Is there anything health-related I can assist you with? "
            "For example: symptoms, treatments, medications, diet, exercise, wellness, etc."
        )

    docs = retriever.get_relevant_documents(query)

    if not docs or not docs[0].page_content.strip():
        return (
            "I don't have information about this in the medical database. "
            "Please consult with a qualified healthcare professional for accurate medical advice."
        )

    # Combine retrieved context
    context = " ".join([d.page_content.strip() for d in docs if d.page_content])
    context = re.sub(r'\s+', ' ', context)[:1500]

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', context)
    clean_sentences = [
        s.strip() for s in sentences 
        if len(s.strip()) > 20 and len(s.strip()) < 300
    ]

    if not clean_sentences:
        return (
            "I found some information but it's not clear enough to provide a proper answer. "
            "Please consult a healthcare professional."
        )

    # Build answer with proper spacing between sentences
    answer = ""
    
    # First sentence
    first_sentence = clean_sentences[0].strip()
    if not first_sentence.endswith(('.', '!', '?')):
        first_sentence += '.'
    answer += first_sentence + "\n\n"

    # Second sentence
    if len(clean_sentences) > 1:
        second_sentence = clean_sentences[1].strip()
        if not second_sentence.endswith(('.', '!', '?')):
            second_sentence += '.'
        answer += second_sentence + "\n\n"

    # Third sentence
    if len(clean_sentences) > 2:
        third_sentence = clean_sentences[2].strip()
        if not third_sentence.endswith(('.', '!', '?')):
            third_sentence += '.'
        answer += third_sentence + "\n\n"

    # Add disclaimer with spacing
    answer += "⚕️ Disclaimer:\n"
    answer += "This is educational information only. Always consult a qualified healthcare professional for medical advice.\n"

    return answer


# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():
    user_msg = request.form.get("msg", "").strip()
    
    if not user_msg:
        return "Please type a question."
    
    if len(user_msg) > 500:
        return "Your question is too long. Please keep it under 500 characters."
    
    answer = retrieval_only_answer(user_msg)
    return answer


# --------------------------------------------------
# Run server
# --------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
