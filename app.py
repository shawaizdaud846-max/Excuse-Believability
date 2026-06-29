import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA

# --- PAGE SETUP ---
st.set_page_config(page_title="Excuse Believability Tester", page_icon="🤥", layout="wide")

st.title("🤥 The 'Excuse Believability' Tester")
st.markdown("""
    Welcome to the ultimate excuse evaluator. Paste the excuse you plan on giving your boss or professor, 
    and our pre-trained NLP model will calculate exactly how it perceives your narrative energy.
""")
st.markdown("---")

# --- 1. LOAD PRETRAINED MODEL (CACHED) ---
@st.cache_resource
def load_nlp_model():
    # Loading a free, lightweight, high-performance embedding model
    return SentenceTransformer('all-MiniLM-L6-v2')

with st.spinner("Loading AI Brain (all-MiniLM-L6-v2)... Please wait."):
    model = load_nlp_model()

# --- 2. USER INPUTS ---
st.subheader("🕵️‍♂️ Step 1: Input Your Alibi")

default_excuse = "My alarm didn't go off because my cat fell asleep on my phone screen and accidentally turned on airplane mode."
user_excuse = st.text_area("Type or paste your excuse here:", value=default_excuse, height=100)

# Predefined Archetypes to compare against (Strict Rule: No Preprocessing allowed)
archetypes = [
    "A Genuine Medical & Family Emergency",
    "Classic Dog Ate My Homework Energy",
    "Complete Sci-Fi Fiction & Over-elaborate Lie",
    "Lazy Procrastination and Sleeping In"
]

# --- 3. CORE NLP PROCESSING (NO PREPROCESSING) ---
if st.button("Evaluate My Believability 📊"):
    if not user_excuse.strip():
        st.error("Please enter a valid excuse to analyze!")
    else:
        # Combine inputs into one list for the transformer model
        all_texts = [user_excuse] + archetypes
        
        # STRICT RULE COMPLIANCE: Direct raw strings passed to the model without manual cleaning/tokenization
        embeddings = model.encode(all_texts)
        
        # Separate the excuse embedding from the benchmark archetype embeddings
        excuse_vector = embeddings[0].reshape(1, -1)
        archetype_vectors = embeddings[1:]
        
        # Calculate scores using Cosine Similarity
        similarity_scores = cosine_similarity(excuse_vector, archetype_vectors)[0]
        
        # Build Dataframe
        results_df = pd.DataFrame({
            "Archetype": archetypes,
            "Similarity Score": similarity_scores
        }).sort_values(by="Similarity Score", ascending=False)
        
        # Display Top Result
        top_match = results_df.iloc[0]['Archetype']
        top_score = results_df.iloc[0]['Similarity Score']
        
        st.success(f"### 🚨 Analysis Verdict: Your excuse closest aligns with: **'{top_match}'** (Score: {top_score:.4f})")
        st.markdown("---")
        
        # --- 4. REQUIRED GRAPHS SECTION ---
        st.header("📊 Visualization Matrix")
        col1, col2 = st.columns(2)
        
        with col1:
            # GRAPH 1: BAR CHART (Top similar categories)
            st.subheader("1. Archetype Similarity Breakdown")
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.barplot(
                x="Similarity Score", 
                y="Archetype", 
                data=results_df, 
                ax=ax1, 
                palette="Reds_r"
            )
            ax1.set_xlim(0, 1)
            ax1.set_xlabel("Semantic Cosine Similarity Score")
            ax1.set_ylabel("")
            st.pyplot(fig1)
            
        with col2:
            # GRAPH 2: HEATMAP (Pairwise similarity matrix)
            st.subheader("2. Pairwise Similarity Overlap Matrix")
            pairwise_matrix = cosine_similarity(embeddings)
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            
            # Short labels for heatmap axes to keep it clean
            labels = ["Your Excuse", "Emergency", "Dog Ate HW", "Sci-Fi Lie", "Lazy"]
            sns.heatmap(
                pairwise_matrix, 
                annot=True, 
                cmap="YlOrRd", 
                fmt=".4f", 
                xticklabels=labels, 
                yticklabels=labels, 
                ax=ax2, 
                cbar=False
            )
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig2)
            
        # GRAPH 3: 2D EMBEDDING PLOT (PCA space mapping)
        st.subheader("3. 2D Semantic Embedding Projection (PCA Space)")
        st.markdown("_This spatial plot projects high-dimensional embeddings down to 2D coordinates. Closer items are contextually related._")
        
        pca = PCA(n_components=2)
        reduced_coords = pca.fit_transform(embeddings)
        
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        # Plot archetype points
        ax3.scatter(reduced_coords[1:, 0], reduced_coords[1:, 1], color="blue", s=150, label="Archetypes", marker="o")
        # Plot user excuse point as a distinct star
        ax3.scatter(reduced_coords[0, 0], reduced_coords[0, 1], color="red", s=300, label="Your Excuse", marker="*")
        
        # Annotate points with clean labeling
        plot_labels = ["YOUR EXCUSE"] + archetypes
        for i, label in enumerate(plot_labels):
            ax3.text(
                reduced_coords[i, 0] + 0.02, 
                reduced_coords[i, 1] + 0.02, 
                label, 
                fontsize=10, 
                weight="bold" if i==0 else "normal"
            )
            
        ax3.grid(True, linestyle="--", alpha=0.5)
        ax3.legend()
        st.pyplot(fig3)
        
        # --- 5. PAUL'S CRITICAL THINKING STANDARDS SECTION ---
        st.markdown("---")
        st.header("🧠 Critical Thinking Analysis (Paul's Standards)")
        
        with st.expander("Click to view Evaluation Notes based on Paul's Critical Thinking Standards", expanded=True):
            st.markdown(f"""
            * **Clarity:** The system ingests raw text representing a user's situational excuse and explicitly compares its mathematical distance against predefined linguistic archetypes. A higher proximity score indicates shared conceptual patterns.
            * **Accuracy:** Vector generations and numerical metrics are produced natively by the open-source **all-MiniLM-L6-v2** Transformer architecture. No synthetic weighting, alterations, or subjective configurations have been injected into the core mathematical models.
            * **Precision:** Avoidance of generalized qualitative terms such as 'good' or 'bad' excuses is achieved by rendering absolute, localized scalar values (e.g., your closest archetype scored exactly **{top_score:.4f}** via cosine mapping).
            * **Relevance:** The visualization models correspond strictly to the output variables: the Bar Chart isolates sorted comparative benchmarks, the Heatmap maps multidirectional cluster intersections, and the PCA plot presents a direct coordinate spatial mapping.
            * **Logic:** The top designation of **'{top_match}'** makes sound structural sense because the model is pre-trained to recognize deep semantic cross-references (for instance, linking words like 'phone', 'alarm', or 'cat' to contextual categories of human error, negligence, or fabrications).
            * **Significance:** The primary metric derived indicates that your input structurally aligns closest with **'{top_match}'**, providing the ultimate focal point for analyzing how an authority figure would contextually classify your explanation.
            * **Fairness (Model Limitation):** This AI lacks real-world conscious validation, fact-checking features, or organic empathy. It assesses sentence structures mathematically based on static training arrays; hence, it cannot discern if an outlandish statement is a literal truth or a complete fabrication.
            """)
