
import streamlit as st
import sys
from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from data_loader import load_expression_data
from preprocessing import preprocess_expression
from differential_expression import perform_differential_analysis
from biomarker import analyze_biomarkers
from model_training import train_model
from reporting import generate_research_report
from chatbot import build_research_context, ask_research_chatbot

from visualizations import (
    create_top_genes_chart,
    create_volcano_plot,
    create_expression_comparison,
    create_confusion_matrix_chart,
    create_pca_plot,
    create_gene_expression_heatmap,
    create_roc_curve
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="OncoInsight AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "expression": None,
    "deg": None,
    "biomarkers": None,
    "metrics": None,
    "model": None,
    "chat_history": [],
    "research_context": "",
    "report_path": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==========================================
# BIOLOGY THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #061918, #0A2422);
    color: #E5F5EF;
}

[data-testid="stSidebar"] {
    background-color: #0B2926;
    border-right: 1px solid #174B40;
}

h1, h2, h3 {
    color: #6DE6BE !important;
}

p, label {
    color: #D2EAE2;
}

[data-testid="stMetric"] {
    background-color: #10332E;
    border: 1px solid #20584B;
    padding: 18px;
    border-radius: 12px;
}

.stButton > button {
    background-color: #087F68;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #0BA987;
    color: white;
}

.stTextInput input {
    background-color: #102F2B;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🧬 OncoInsight AI")
st.sidebar.caption("BREAST CANCER RESEARCH PLATFORM")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Research Dashboard",
        "Gene Analysis",
        "Biomarkers",
        "AI Research Chatbot",
        "Research Reports"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### PROJECT INFORMATION")
st.sidebar.caption("Dataset: TCGA-BRCA")
st.sidebar.caption("AI Model: Llama 3.2")
st.sidebar.caption("ML Algorithm: Logistic Regression")
st.sidebar.caption("Framework: Python + Streamlit")

# ==========================================
# HOME
# ==========================================

if page == "Home":

    st.title("🧬 OncoInsight AI")

    st.subheader(
        "AI-Based Breast Cancer Research Platform"
    )

    st.markdown("""
    Welcome to your intelligent bioinformatics research workspace.

    This platform analyses breast cancer gene expression data
    and explores molecular differences between tumour and
    normal breast tissue.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "TCGA-BRCA")
    col2.metric("Genes", "20,252")
    col3.metric("Samples", "1,211")

    st.divider()

    st.subheader("Research Modules")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### 📊 Research Dashboard")
        st.write("Explore analysis results and ML performance.")

        st.markdown("### 🧬 Gene Analysis")
        st.write("Study differential gene expression.")

        st.markdown("### 🔬 Biomarker Exploration")
        st.write("Explore upregulated and downregulated genes.")

    with c2:

        st.markdown("### 🤖 AI Research Chatbot")
        st.write("Ask research questions using Llama 3.2.")

        st.markdown("### 📄 Research Reports")
        st.write("Generate and download research reports.")

    st.info(
        "Select a module from the sidebar to begin."
    )

# ==========================================
# RESEARCH DASHBOARD
# ==========================================

elif page == "Research Dashboard":

    st.title("📊 Research Dashboard")

    st.write(
        "Comprehensive overview of TCGA-BRCA analysis."
    )

    if st.button("🚀 Run Complete Research Analysis"):

        try:

            with st.spinner("Loading and analysing dataset..."):

                raw_data = load_expression_data()

                expression = preprocess_expression(raw_data)

                deg = perform_differential_analysis(expression)

                biomarkers = analyze_biomarkers(deg)

                model, metrics = train_model(expression)

                st.session_state["expression"] = expression
                st.session_state["deg"] = deg
                st.session_state["biomarkers"] = biomarkers
                st.session_state["metrics"] = metrics
                st.session_state["model"] = model

                st.session_state["research_context"] = (
                    build_research_context(
                        deg,
                        metrics,
                        biomarkers
                    )
                )

            st.success("Research analysis completed!")

        except Exception as error:

            st.error(f"Analysis failed: {error}")

    # ======================================
    # DISPLAY RESEARCH RESULTS
    # ======================================

    if st.session_state["deg"] is not None:

        expression = st.session_state["expression"]
        deg = st.session_state["deg"]
        metrics = st.session_state["metrics"]
        biomarkers = st.session_state["biomarkers"]
        model = st.session_state["model"]

        st.divider()

        st.subheader("Gene Expression Statistics")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Genes Analysed",
            f"{len(deg):,}"
        )

        c2.metric(
            "Significant Genes",
            f"{deg['Significant'].sum():,}"
        )

        c3.metric(
            "Upregulated",
            f"{len(biomarkers['upregulated']):,}"
        )

        c4.metric(
            "Downregulated",
            f"{len(biomarkers['downregulated']):,}"
        )

        # ==================================
        # MACHINE LEARNING METRICS
        # ==================================

        st.divider()

        st.subheader("Machine Learning Performance")

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
        c2.metric("Precision", f"{metrics['Precision']:.2%}")
        c3.metric("Recall", f"{metrics['Recall']:.2%}")
        c4.metric("F1 Score", f"{metrics['F1 Score']:.2%}")
        c5.metric("ROC AUC", f"{metrics['ROC AUC']:.4f}")

        # ==================================
        # VOLCANO PLOT
        # ==================================

        st.divider()

        st.subheader("Differential Expression: Volcano Plot")

        st.plotly_chart(
            create_volcano_plot(deg),
            use_container_width=True
        )

        # ==================================
        # TOP SIGNIFICANT GENES
        # ==================================

        st.subheader("Top Significant Genes")

        st.plotly_chart(
            create_top_genes_chart(deg),
            use_container_width=True
        )

        # ==================================
        # PCA PLOT
        # ==================================

        st.divider()

        st.subheader("🧬 Principal Component Analysis (PCA)")

        st.write(
            "PCA projects gene-expression profiles into two dimensions "
            "to help explore similarities between tumour and normal samples."
        )

        try:

            st.plotly_chart(
                create_pca_plot(expression),
                use_container_width=True
            )

        except Exception as error:

            st.error(f"PCA plot could not be created: {error}")

        # ==================================
        # GENE EXPRESSION HEATMAP
        # ==================================

        st.divider()

        st.subheader("🔥 Gene Expression Heatmap")

        st.write(
            "The heatmap displays expression patterns for selected "
            "significant genes across tumour and normal samples."
        )

        try:

            st.plotly_chart(
                create_gene_expression_heatmap(expression, deg),
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Gene expression heatmap could not be created: {error}"
            )

        # ==================================
        # ROC CURVE
        # ==================================

        st.divider()

        st.subheader("📈 ROC Curve")

        st.write(
            "The ROC curve shows how well the trained model separates "
            "tumour and normal samples at different classification thresholds."
        )

        try:

            st.plotly_chart(
                create_roc_curve(model, expression),
                use_container_width=True
            )

        except Exception as error:

            st.error(f"ROC curve could not be created: {error}")

        # ==================================
        # RESEARCH DISCLAIMER
        # ==================================

        st.divider()

        st.warning(
            "Exploratory research results only. The model is not a "
            "clinically validated diagnostic tool."
        )

    else:

        st.info(
            "Click Run Complete Research Analysis to load your results."
        )

# ==========================================
# GENE ANALYSIS
# ==========================================

elif page == "Gene Analysis":

    st.title("🧬 Gene Expression Analysis")

    if st.session_state["expression"] is None:

        st.warning(
            "Run the Complete Research Analysis first "
            "from the Research Dashboard."
        )

    else:

        expression = st.session_state["expression"]

        gene = st.selectbox(
            "Select a gene",
            options=sorted(expression.index.astype(str))
        )

        st.subheader(f"{gene} Expression Comparison")

        st.plotly_chart(
            create_expression_comparison(expression, gene),
            use_container_width=True
        )

        st.write(
            "The box plot compares expression levels "
            "between tumour and normal samples."
        )

# ==========================================
# BIOMARKERS
# ==========================================

elif page == "Biomarkers":

    st.title("🔬 Biomarker Exploration")

    if st.session_state["biomarkers"] is None:

        st.warning(
            "Run the Complete Research Analysis first."
        )

    else:

        biomarkers = st.session_state["biomarkers"]

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Top Upregulated Genes")

            st.dataframe(
                biomarkers["top_upregulated"],
                use_container_width=True
            )

        with col2:

            st.subheader("Top Downregulated Genes")

            st.dataframe(
                biomarkers["top_downregulated"],
                use_container_width=True
            )

        st.caption(
            "These are computational candidate biomarkers, "
            "not clinically validated biomarkers."
        )

# ==========================================
# AI RESEARCH CHATBOT
# ==========================================

elif page == "AI Research Chatbot":

    st.title("🤖 AI Research Assistant")

    st.write(
        "Ask questions about your breast cancer research results."
    )

    if st.session_state["deg"] is None:

        st.warning(
            "Run the Complete Research Analysis first "
            "to connect the chatbot with actual findings."
        )

    else:

        for message in st.session_state["chat_history"]:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input(
            "Ask about genes, biomarkers or ML results..."
        )

        if question:

            st.session_state["chat_history"].append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Llama 3.2 is thinking..."):

                    answer = ask_research_chatbot(
                        question,
                        st.session_state["research_context"]
                    )

                st.markdown(answer)

            st.session_state["chat_history"].append({
                "role": "assistant",
                "content": answer
            })

        if st.button("Clear Chat History"):

            st.session_state["chat_history"] = []
            st.rerun()

# ==========================================
# RESEARCH REPORTS
# ==========================================

elif page == "Research Reports":

    st.title("📄 Research Reports")

    if st.session_state["deg"] is None:

        st.warning(
            "Run the Complete Research Analysis first."
        )

    else:

        st.write(
            "Generate and download your research report."
        )

        if st.button("Generate Research Report"):

            try:

                report_path = generate_research_report(
                    st.session_state["deg"],
                    st.session_state["metrics"],
                    st.session_state["biomarkers"]
                )

                st.session_state["report_path"] = str(report_path)

                st.success("Research report generated!")

            except Exception as error:

                st.error(f"Report generation failed: {error}")

        if st.session_state["report_path"]:

            report_path = Path(
                st.session_state["report_path"]
            )

            if report_path.exists():

                with open(report_path, "rb") as file:

                    st.download_button(
                        label="⬇️ Download Research Report",
                        data=file,
                        file_name="Breast_Cancer_Research_Report.txt",
                        mime="text/plain"
                    )

# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()
st.sidebar.caption("OncoInsight AI | Bioinformatics Research")
