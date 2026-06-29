# 🤥 The "Excuse Believability" Tester

An interactive Streamlit web application that uses a pretrained Natural Language Processing (NLP) embedding model to evaluate how a user-submitted excuse maps against standard behavioral archetypes.

### 🔗 Project Links
* **Deployed App URL:** [INSERT YOUR STREAMLIT COMMUNITY CLOUD DEPLOYED LINK HERE]
* **GitHub Repository:** [INSERT YOUR GITHUB REPOSITORY LINK HERE]

### 🤖 Pretrained Model Utilized
* **Model Name:** `all-MiniLM-L6-v2` (via the `sentence-transformers` library)
* **Type:** Free, open-source sentence-embedding transformer model.
* **Preprocessing Notice:** In compliance with explicit project criteria, **zero preprocessing, text-cleaning, stemming, or tokenization operations were performed** on the raw inputs.

### 📊 Application Visualizations
1.  **Bar Chart:** Displays sorted cosine similarity metrics for every predefined evaluation archetype.
2.  **Heatmap Matrix:** Represents internal pairwise cross-similarities between the input statement and all archetypes.
3.  **2D PCA Scatter Plot:** Projects deep embedding dimensions onto a standard coordinate plane to map conceptual distances visually.

### 📸 Execution Screenshots
![Main App Interface]([INSERT LINK TO YOUR SCREENSHOT OR ADD TO REPO])
