import streamlit as st
import pandas as pd
import numpy as np

from sqlalchemy import create_engine, text

# Sentence Transformer Imports
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# LOAD SENTENCE TRANSFORMER MODEL
# =========================================================

@st.cache_resource
def load_model():

    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# =========================================================
# POSTGRESQL CONNECTION
# =========================================================
#LOCAL POSTGRES
#engine = create_engine(
#    "postgresql://postgres:1234567@localhost:5432/tnpdcl_dev"
#)

#SUPABASE
engine = create_engine(
    "postgresql://postgres.juhqhjemoehevjobkpfk:snRfjNZ_yAf9KU.@aws-1-ap-southeast-1.pooler.supabase.com:6543/postgres"
)

# =========================================================
# STREAMLIT PAGE
# =========================================================

st.set_page_config(
    page_title="Smart Feeder Chatbot",
    layout="wide"
)

st.title("Smart Feeder Chatbot")

st.write("You may ask questions based on the Feeder Master Data of Coimbatore Region 2025 like 'show feeders in coimbatore north circle'")

# =========================================================
# SIDEBAR SAMPLE QUESTIONS
# =========================================================

st.sidebar.header("Sample Questions")

st.sidebar.write("""
- show divisions
- show subdivisions
- show circles
- show regions
- show substations
- show feeders
- count feeders
- count divisions
- count circles
- count regions
- count substations
- count subdivisions
- feeder count by division
- feeder count by circle
- feeder count by substation
- show substations in coimbatore north
- show feeders in arasur
- show feeders in coimbatore north circle
- show substations in coimbatore south circle
- find division for 22 KV SIRUVANI
- find substation for siruvani
- find device id for 22 KV SIRUVANI
- show feeders with meter make secure
- show device ids
- show meter makes
- show all data
""")

# =========================================================
# SEMANTIC QUESTION MAPPING
# =========================================================

question_mapping = {

    "feeder count by division": [
    "feeder count by division",
    "division wise feeder count",
    "feeders by division",
    "count feeders by division"
    ],

    "feeder count by circle": [
        "feeder count by circle",
        "circle wise feeder count",
        "feeders by circle",
        "count feeders by circle"
    ],
    
    "feeder count by substation": [
        "feeder count by substation",
        "substation wise feeder count",
        "feeders by substation",
        "count feeders by substation"
    ],
    
    "count feeders": [
        "count feeders",
        "how many feeders",
        "total feeders",
        "number of feeders",
        "feeder count"
    ],

    "count divisions": [
        "count divisions",
        "how many divisions",
        "number of divisions"
    ],

    "count substations": [
        "count substations",
        "how many substations",
        "number of substations"
    ],

    "count circles": [
        "count circles",
        "how many circles"
    ],

    "count regions": [
        "count regions",
        "how many regions"
    ],

    "count subdivisions": [
        "count subdivisions",
        "how many subdivisions"
    ],

    "show divisions": [
        "show divisions",
        "display divisions",
        "list divisions",
        "what are the divisions"
    ],

    "show subdivisions": [
        "show subdivisions",
        "list subdivisions",
        "display subdivisions"
    ],

    "show circles": [
        "show circles",
        "list circles",
        "display circles"
    ],

    "show regions": [
        "show regions",
        "list regions",
        "display regions"
    ],

    "show substations": [
        "show substations",
        "list substations",
        "display substations"
    ],

    "show feeders": [
        "show feeders",
        "list feeders",
        "display feeders"
    ],

    "show device ids": [
        "show device ids",
        "list device ids"
    ],

    "show meter makes": [
        "show meter makes",
        "list meter makes"
    ],

    "show all data": [
        "show all data",
        "list all data"
    ]
}

# =========================================================
# CREATE EMBEDDINGS
# =========================================================

all_example_questions = []
mapped_questions = []

for main_question, variations in question_mapping.items():

    for variation in variations:

        all_example_questions.append(variation)

        mapped_questions.append(main_question)

example_embeddings = model.encode(all_example_questions)

# =========================================================
# FIND BEST MATCH
# =========================================================

def get_best_match(user_question):

    user_embedding = model.encode([user_question])

    similarity_scores = cosine_similarity(
        user_embedding,
        example_embeddings
    )[0]

    best_index = np.argmax(similarity_scores)

    best_score = similarity_scores[best_index]

    matched_question = mapped_questions[best_index]

    return matched_question, best_score

# =========================================================
# NORMALIZE DYNAMIC QUESTIONS
# =========================================================

def normalize_dynamic_question(question):

    # ---------------------------------
    # FEEDERS IN SUBSTATION
    # ---------------------------------

    feeder_patterns = [
        "display feeders at",
        "list feeders at",
        "feeders at",
        "show feeders in",
        "feeders in",
        "show feeders at",
        "show all feeders in",
        "show all feeders at"
    ]

    for pattern in feeder_patterns:

        if pattern in question:

            location = question.replace(pattern, "").strip()

            return f"show feeders in {location}"

    # ---------------------------------
    # SUBSTATIONS IN CIRCLE
    # ---------------------------------

    substation_patterns = [
        "display substations in",
        "list substations in",
        "show substations in",
        "substations in",
        "show substations at",
        "display substations at"
    ]

    for pattern in substation_patterns:

        if pattern in question:

            location = question.replace(pattern, "").strip()

            return f"show substations in {location}"

    return question    

# =========================================================
# COMMON FUNCTION
# =========================================================

def run_query(query, title, params=None):

    with st.spinner("Fetching data..."):

        with engine.connect() as connection:

            if params:

                result = pd.read_sql(
                    text(query),
                    connection,
                    params=params
                )

            else:

                result = pd.read_sql(query, connection)

    st.subheader(title)

    st.success(f"{len(result)} records found")

    st.dataframe(result, use_container_width=True)

# =========================================================
# USER INPUT
# =========================================================

question = st.text_input("Ask your question")

# =========================================================
# CHATBOT LOGIC
# =========================================================

if question:

    question = question.lower().strip()

     # Normalize dynamic question patterns
    question = normalize_dynamic_question(question)

    # =====================================================
    # SEMANTIC QUESTION MATCHING
    # =====================================================

    matched_question, confidence = get_best_match(question)

    dynamic_keywords = [
        "show feeders in",
        "show substations in",
        "find division for",
        "find substation for",
        "find device id for",
        "meter make"
    ]

    is_dynamic = any(
        keyword in question
        for keyword in dynamic_keywords
    )

    if not is_dynamic and confidence > 0.60:

        st.caption(f"Matched Question: {matched_question}")
        st.caption(f"Confidence Score: {confidence:.2f}")

        question = matched_question

    # =====================================================
    # GROUPING QUERIES
    # =====================================================

    if "feeder count by division" in question:

        query = """
        SELECT division,
               COUNT(*) AS feeder_count
        FROM feeder_db.coimbatore_master_data_2025
        GROUP BY division
        ORDER BY feeder_count DESC
        """

        run_query(query, "Feeder Count by Division")

    elif "feeder count by circle" in question:

        query = """
        SELECT circle,
               COUNT(*) AS feeder_count
        FROM feeder_db.coimbatore_master_data_2025
        GROUP BY circle
        ORDER BY feeder_count DESC
        """

        run_query(query, "Feeder Count by Circle")

    elif "feeder count by substation" in question:

        query = """
        SELECT substation,
               COUNT(*) AS feeder_count
        FROM feeder_db.coimbatore_master_data_2025
        GROUP BY substation
        ORDER BY feeder_count DESC
        """

        run_query(query, "Feeder Count by Substation")

    # =====================================================
    # COUNT QUERIES
    # =====================================================

    elif (
        "count feeder" in question
        and "by division" not in question
        and "by circle" not in question
        and "by substation" not in question
    ):

        query = """
        SELECT COUNT(*) AS feeder_count
        FROM feeder_db.coimbatore_master_data_2025
        """

        run_query(query, "Feeder Count")

    elif "count division" in question:

        query = """
        SELECT COUNT(DISTINCT division) AS division_count
        FROM feeder_db.coimbatore_master_data_2025
        """

        run_query(query, "Division Count")

    elif "count subdivision" in question:

        query = """
        SELECT COUNT(DISTINCT subdivision) AS subdivision_count
        FROM feeder_db.coimbatore_master_data_2025
        """

        run_query(query, "Subdivision Count")

    elif "count substation" in question:

        query = """
        SELECT COUNT(DISTINCT substation) AS substation_count
        FROM feeder_db.coimbatore_master_data_2025
        """

        run_query(query, "Substation Count")

    elif "count circle" in question:

        query = """
        SELECT COUNT(DISTINCT circle) AS circle_count
        FROM feeder_db.coimbatore_master_data_2025
        """

        run_query(query, "Circle Count")

    elif "count region" in question:

        query = """
        SELECT COUNT(DISTINCT region) AS region_count
        FROM feeder_db.coimbatore_master_data_2025
        """

        run_query(query, "Region Count")

    # =====================================================
    # LOOKUP QUERIES
    # =====================================================

    elif "find division for" in question:

        feeder_name = (
            question
            .replace("find division for", "")
            .replace("feeder", "")
            .strip()
        )

        query = """
        SELECT feeder,
               division
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(feeder) LIKE :feeder
        """

        run_query(
            query,
            f"Division for {feeder_name}",
            {
                "feeder": f"%{feeder_name}%"
            }
        )

    elif "find substation for" in question:

        feeder_name = (
            question
            .replace("find substation for", "")
            .replace("feeder", "")
            .strip()
        )

        query = """
        SELECT feeder,
               substation
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(feeder) LIKE :feeder
        """

        run_query(
            query,
            f"Substation for {feeder_name}",
            {
                "feeder": f"%{feeder_name}%"
            }
        )

    elif "find device id for" in question:

        feeder_name = (
            question
            .replace("find device id for", "")
            .replace("feeder", "")
            .strip()
        )

        query = """
        SELECT feeder,
               device_id
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(feeder) LIKE :feeder
        """

        run_query(
            query,
            f"Device ID for {feeder_name}",
            {
                "feeder": f"%{feeder_name}%"
            }
        )

    # =====================================================
    # DYNAMIC FILTER QUERIES
    # =====================================================

    elif "show feeders in" in question and "circle" in question:

        circle_name = (
            question
            .replace("show feeders in", "")
            .replace("circle", "")
            .strip()
        )

        query = """
        SELECT circle,
               feeder,
               feeder_code
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(circle) LIKE :circle
        ORDER BY feeder
        """

        run_query(
            query,
            f"Feeders in {circle_name} circle",
            {
                "circle": f"%{circle_name}%"
            }
        )

    elif "show substations in" in question and "circle" in question:

        circle_name = (
            question
            .replace("show substations in", "")
            .replace("circle", "")
            .strip()
        )

        query = """
        SELECT DISTINCT circle,
                        substation
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(circle) LIKE :circle
        ORDER BY substation
        """

        run_query(
            query,
            f"Substations in {circle_name} circle",
            {
                "circle": f"%{circle_name}%"
            }
        )

    elif "show substations in" in question:

        circle_name = (
            question
            .replace("show substations in", "")
            .strip()
        )

        query = """
        SELECT DISTINCT substation,
                        circle
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(circle) LIKE :circle
        ORDER BY substation
        """

        run_query(
            query,
            f"Substations in {circle_name}",
            {
                "circle": f"%{circle_name}%"
            }
        )

    elif "show feeders in" in question:

        substation_name = (
            question
            .replace("show feeders in", "")
            .strip()
        )

        st.caption(f"Detected Substation: {substation_name}")

        query = """
        SELECT substation,
               feeder,
               feeder_code
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(substation) LIKE :substation
        ORDER BY feeder
        """

        run_query(
            query,
            f"Feeders in {substation_name}",
            {
                "substation": f"%{substation_name}%"
            }
        )

    # =====================================================
    # METER MAKE QUERIES
    # =====================================================

    elif "meter make" in question and "feeder" in question:

        meter_make = question.split("meter make")[-1].strip()

        query = """
        SELECT feeder,
               meter_make
        FROM feeder_db.coimbatore_master_data_2025
        WHERE LOWER(meter_make) LIKE :meter_make
        ORDER BY feeder
        """

        run_query(
            query,
            f"Feeders with meter make {meter_make}",
            {
                "meter_make": f"%{meter_make}%"
            }
        )

    # =====================================================
    # GENERIC LIST QUERIES
    # =====================================================

    elif "show subdivision" in question:

        query = """
        SELECT DISTINCT subdivision
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY subdivision
        """

        run_query(query, "Subdivisions")

    elif "show division" in question:

        query = """
        SELECT DISTINCT division
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY division
        """

        run_query(query, "Divisions")

    elif "show circle" in question:

        query = """
        SELECT DISTINCT circle
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY circle
        """

        run_query(query, "Circles")

    elif "show region" in question:

        query = """
        SELECT DISTINCT region
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY region
        """

        run_query(query, "Regions")

    elif "show substation" in question:

        query = """
        SELECT DISTINCT substation
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY substation
        """

        run_query(query, "Substations")

    elif "show feeder" in question:

        query = """
        SELECT feeder,
               feeder_code
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY feeder
        """

        run_query(query, "Feeders")

    elif "show device id" in question:

        query = """
        SELECT DISTINCT device_id
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY device_id
        """

        run_query(query, "Device IDs")

    elif "show meter make" in question:

        query = """
        SELECT DISTINCT meter_make
        FROM feeder_db.coimbatore_master_data_2025
        ORDER BY meter_make
        """

        run_query(query, "Meter Makes")

    elif "show all data" in question:

        query = """
        SELECT *
        FROM feeder_db.coimbatore_master_data_2025
        LIMIT 500
        """

        run_query(query, "Master Data")

    # =====================================================
    # UNKNOWN QUESTION
    # =====================================================

    else:

        st.warning("Question not understood")

        st.info("""
Try asking questions like:

- how many feeders
- display divisions
- what are the circles
- show feeders in arasur
- find division for siruvani
- show substations in coimbatore north
""")

st.markdown("---")

st.caption(
    "Developed using Streamlit + PostgreSQL + Sentence Transformers"
)
