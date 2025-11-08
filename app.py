import streamlit as st
import pandas as pd
from exploration_and_models import train_logistic, train_tree, generate_visuals, decision_tree_visual, logistic_feature_importance


# ---- Page Config ----
st.set_page_config(
    page_title="Bank Marketing Project",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- Custom CSS for banking theme ----
st.markdown("""
<style>
    /* Page background */
    .reportview-container, .main {
        background-color: #f9f9f9;
    }
    /* Button style */
    .stButton>button {
        background-color: #F97316;  /* Orange */
        color: white;
        border-radius: 12px;
        padding: 8px 20px;
        font-weight: bold;
        font-size: 16px;
    }
    .stButton>button:hover {
        background-color: #D9480F;  /* Darker orange */
        color: white;
    }
    /* Container/Card style */
    .stContainer {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
    }
    /* Metric labels color */
    .css-10trblm e16nr0p33 {
        color: #B91C1C;
    }
</style>
""", unsafe_allow_html=True)

# ---- Main Title ----
st.markdown(
    "<h1 style='text-align:center; color:#B91C1C; font-family:Arial Black'>AI Class Project 1 - Bank Marketing Project</h1>", 
    unsafe_allow_html=True
)
st.markdown("---")

# ---- CSV Upload ----
uploaded_file = st.file_uploader("Upload Bank Marketing CSV file", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file, sep=";")
    st.success("CSV uploaded successfully!")

    # ---- Sidebar Controls ----
    st.sidebar.header("Decision Tree Settings")
    dt_max_depth = st.sidebar.slider("Max Depth", 2, 20, 5)
    dt_min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)

    # ---- Tabs ----
    tabs = st.tabs(["Logistic Regression", "Decision Tree", "Data Visuals"])

    # -------- LOGISTIC REGRESSION --------
    with tabs[0]:
        with st.container():
            st.markdown("<h3 style='color:#D9480F'>Logistic Regression</h3>", unsafe_allow_html=True)
            if st.button("Run Logistic Regression"):
                report, conf_matrix, metrics, preds_df = train_logistic(df, return_metrics=True, return_preds=True)
                
                # Key Metrics as Cards
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Accuracy", metrics["accuracy"])
                col2.metric("Precision", metrics["precision"])
                col3.metric("Recall", metrics["recall"])
                col4.metric("F1 Score", metrics["f1_score"])

                # ---- Logistic Regression Feature Importance ----
                st.markdown("### Feature Importance")
                fig_logistic_feat = logistic_feature_importance(df)
                st.plotly_chart(fig_logistic_feat, use_container_width=True)

                # Tables
                st.markdown("**Classification Report**")
                st.dataframe(report.style.background_gradient(cmap='Oranges'))
                st.markdown("**Confusion Matrix**")
                st.dataframe(conf_matrix.style.background_gradient(cmap='Reds'))

                # Download predictions
                st.download_button(
                    "Download Predictions CSV",
                    preds_df.to_csv(index=False),
                    file_name="logistic_predictions.csv",
                    mime="text/csv"
                )

    # -------- DECISION TREE --------
    with tabs[1]:
        with st.container():
            st.markdown("<h3 style='color:#B91C1C'>Decision Tree</h3>", unsafe_allow_html=True)
        
        if st.button("Run Decision Tree"):
            # Train Decision Tree and get metrics + predictions
            report, conf_matrix, metrics, preds_df = train_tree(
                df, 
                max_depth=dt_max_depth, 
                min_samples_split=dt_min_samples_split, 
                return_metrics=True, 
                return_preds=True
            )

            # ---- Key Metrics as Cards ----
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", metrics["accuracy"])
            col2.metric("Precision", metrics["precision"])
            col3.metric("Recall", metrics["recall"])
            col4.metric("F1 Score", metrics["f1_score"])

            # ---- Tables ----
            st.markdown("**Classification Report**")
            st.dataframe(report.style.background_gradient(cmap='Oranges'))
            
            st.markdown("**Confusion Matrix**")
            st.dataframe(conf_matrix.style.background_gradient(cmap='Reds'))

            # ---- Download Predictions ----
            st.download_button(
                "Download Predictions CSV",
                preds_df.to_csv(index=False),
                file_name="tree_predictions.csv",
                mime="text/csv"
            )

            # ---- Interactive Decision Tree Visualization ----
            st.markdown("### Decision Tree Visualization")
            fig_tree, fig_feat = decision_tree_visual(
                df, 
                max_depth=dt_max_depth, 
                min_samples_split=dt_min_samples_split
            )
            st.pyplot(fig_tree, use_container_width=True)

            # ---- Feature Importance ----
            st.markdown("### Feature Importance")
            st.plotly_chart(fig_feat, use_container_width=True)


    # -------- DATA VISUALS --------
    with tabs[2]:
        with st.container():
            st.markdown("<h3 style='color:#F97316'>Data Visualizations</h3>", unsafe_allow_html=True)
            visuals = generate_visuals(df)
            for title, fig in visuals.items():
                st.markdown(f"**{title}**")
                st.pyplot(fig, use_container_width=True)

else:
    st.info("Please upload a CSV file to continue.")


