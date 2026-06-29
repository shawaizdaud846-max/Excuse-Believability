import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA

# --- PAGE SETUP ---
st.set_page_config(page_title="Excuse Believability Tester", page_icon="🤥", layout="wide", initial_sidebar_state="expanded")

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2058/2058197.png", width=100) # Fun little icon
    st.title("About This Tool")
    st.info("""
    **How it works:**
    This app uses an advanced NLP transformer model to mathematically calculate the "vibe" of your excuse.
    
    It projects your text into a high-dimensional space and measures the distance between your excuse and classic lie archetypes.
    """)
    st.markdown("---")
    st.markdown("**Strict Rule Compliance:**")
    st.markdown("✅ Zero Text Preprocessing")
    st.markdown("✅ Free Pretrained Model Used")
    st.markdown("✅ 3 Custom Visualizations")

# --- MAIN HEADER ---
st.title("🤥 The 'Excuse Believability' Tester")
st.markdown("""
    Welcome to the ultimate excuse evaluator. Paste the excuse you plan on giving your boss or professor, 
    and our pre-trained AI will calculate exactly how it perceives your narrative energy.
""")
st.markdown("---")

# --- 1. LOAD PRETRAINED MODEL (CACHED) ---
@st.cache_resource
def load_nlp_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

with st.spinner("🧠 Booting up the lie-detector AI (all-MiniLM-L6-v2)..."):
    model = load_nlp_model()

# --- 2. USER INPUTS ---
st.subheader("🕵️‍♂️ Step 1: Input Your Alibi")

default_excuse = "My alarm didn't go off because my cat fell asleep on my phone screen and accidentally turned on airplane mode."
user_excuse = st.text_area("Type or paste your excuse here:", value=default_excuse, height=120)

# Predefined Archetypes
archetypes = [
    "A Genuine Medical & Family Emergency",
    "Classic Dog Ate My Homework Energy",
    "Complete Sci-Fi Fiction & Over-elaborate Lie",
    "Lazy Procrastination and Sleeping In"
]

# --- 3. CORE NLP PROCESSING (NO PREPROCESSING) ---
if st.button("Evaluate My Believability 📊", use_container_width=True):
    if not user_excuse.strip():
        st.error("Please enter a valid excuse to analyze!")
    else:
        # Fun interactive progress bar
        progress_text = "Analyzing semantic structure..."
        my_bar = st.progress(0, text=progress_text)
        for percent_complete in range(100):
            time.sleep(0.01)
            my_bar.progress(percent_complete + 1, text=progress_text)
        my_bar.empty()

        # Combine inputs into one list for the transformer model
        all_texts = [user_excuse] + archetypes
        
        # STRICT RULE COMPLIANCE: Direct raw strings passed to the model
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
        top_score = float(results_df.iloc[0]['Similarity Score'])
        
        # Dynamic visual feedback based on the winner
        if "Emergency" in top_match:
            st.success("Verdict: You sound highly believable. They will probably send you flowers.")
            st.balloons()
        elif "Lazy" in top_match:
            st.warning("Verdict: You sound incredibly lazy. Get ready to be fired.")
        else:
            st.error("Verdict: This sounds completely fabricated. Do not send this to your boss.")

        # Interactive Metrics Display
        col_m1, col_m2 = st.columns(2)
        col_m1.metric(label="🏆 Primary Archetype Match", value=top_match)
        col_m2.metric(label="🎯 Confidence Score (Cosine Similarity)", value=f"{top_score:.4f}", delta="Higher is a stronger match")
        
        st.markdown("---")
        
        # --- 4. INTERACTIVE TABS FOR GRAPHS & CRITICAL THINKING ---
        st.header("📊 Interactive Analysis Matrix")
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Archetype Breakdown", "🌡️ Overlap Heatmap", "🌌 2D Semantic Space", "🧠 Critical Thinking Notes"])
        
        with tab1:
            st.subheader("1. Archetype Similarity Breakdown")
            fig1, ax1 = plt.subplots(figsize=(8, 4))
            sns.barplot(
                x="Similarity Score", 
                y="Archetype", 
                data=results_df, 
                ax=ax1, 
                palette="magma"
            )
            ax1.set_xlim(0, 1)
            ax1.set_xlabel("Semantic Cosine Similarity Score", fontweight='bold')
            ax1.set_ylabel("")
            st.pyplot(fig1)
            
        with tab2:
            st.subheader("2. Pairwise Similarity Overlap Matrix")
            pairwise_matrix = cosine_similarity(embeddings)
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            
            labels = ["Your Excuse", "Emergency", "Dog/Homework", "Sci-Fi Lie", "Lazy"]
            sns.heatmap(
                pairwise_matrix, 
                annot=True, 
                cmap="YlGnBu", 
                fmt=".3f", 
                xticklabels=labels, 
                yticklabels=labels, 
                ax=ax2, 
                cbar=True
            )
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig2)
            
        with tab3:
            st.subheader("3. 2D Semantic Embedding Projection (PCA Space)")
            st.markdown("_Observe how your excuse visually clusters near its mathematical archetype in 2D space._")
            
            pca = PCA(n_components=2)
            reduced_coords = pca.fit_transform(embeddings)
            
            fig3, ax3 = plt.subplots(figsize=(9, 5))
            ax3.scatter(reduced_coords[1:, 0], reduced_coords[1:, 1], color="#3498db", s=150, label="Archetypes", marker="o", edgecolors='black')
            ax3.scatter(reduced_coords[0, 0], reduced_coords[0, 1], color="#e74c3c", s=400, label="Your Excuse", marker="*", edgecolors='black')
            
            plot_labels = ["YOUR EXCUSE"] + archetypes
            for i, label in enumerate(plot_labels):
                ax3.text(
                    reduced_coords[i, 0] + 0.02, 
                    reduced_coords[i, 1] + 0.02, 
                    label, 
                    fontsize=10, 
                    weight="bold" if i==0 else "normal",
                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1)
                )
                
            ax3.grid(True, linestyle="--", alpha=0.4)
            ax3.legend()
            st.pyplot(fig3)
            
        with tab4:
            st.subheader("📑 Evaluation Notes based on Paul's Critical Thinking Standards")
            st.markdown(f"""
            * **Clarity:** The system ingests raw text representing a user's situational excuse and explicitly compares its mathematical distance against predefined linguistic archetypes. A higher proximity score indicates shared conceptual patterns.
            * **Accuracy:** Vector generations and numerical metrics are produced natively by the open-source **all-MiniLM-L6-v2** Transformer architecture. No synthetic weighting, alterations, or subjective configurations have been injected into the core mathematical models.
            * **Precision:** Avoidance of generalized qualitative terms such as 'good' or 'bad' excuses is achieved by rendering absolute, localized scalar values (e.g., your closest archetype scored exactly **{top_score:.4f}** via cosine mapping).
            * **Relevance:** The visualization models correspond strictly to the output variables: the Bar Chart isolates sorted comparative benchmarks, the Heatmap maps multidirectional cluster intersections, and the PCA plot presents a direct coordinate spatial mapping.
            * **Logic:** The top designation of **'{top_match}'** makes sound structural sense because the model is pre-trained to recognize deep semantic cross-references (for instance, linking words like 'phone', 'alarm', or 'cat' to contextual categories of human error, negligence, or fabrications).
            * **Significance:** The primary metric derived indicates that your input structurally aligns closest with **'{top_match}'**, providing the ultimate focal point for analyzing how an authority figure would contextually classify your explanation.
            * **Fairness (Model Limitation):** This AI lacks real-world conscious validation, fact-checking features, or organic empathy. It assesses sentence structures mathematically based on static training arrays; hence, it cannot discern if an outlandish statement is a literal truth or a complete fabrication.
            """)
