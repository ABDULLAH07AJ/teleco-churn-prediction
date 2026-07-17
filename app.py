import streamlit as st
import pandas as pd
import numpy as np
import time
import urllib.request
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing    import LabelEncoder, StandardScaler
from sklearn.model_selection  import train_test_split
from sklearn.tree             import DecisionTreeClassifier
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier
from sklearn.svm              import SVC
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score, confusion_matrix)
from imblearn.over_sampling   import SMOTE

from mlxtend.preprocessing     import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# =================================================
# Page configuration
# =================================================
st.set_page_config(
    page_title = "DSC306 - Data Mining Terminal Project",
    page_icon  = ":bar_chart:",
    layout     = "wide",
)

SEED = 42

# =================================================
# Cached data loading & model training
# =================================================
@st.cache_data
def load_and_preprocess():
    df = pd.read_excel("Telco_customer_churn.xlsx")
    drop_cols = [
        "CustomerID","Count","Country","State","City",
        "Zip Code","Lat Long","Latitude","Longitude",
        "Churn Label","Churn Score","CLTV","Churn Reason",
    ]
    df = df.drop(columns=drop_cols, errors="ignore")
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"].fillna(df["Total Charges"].median(), inplace=True)
    TARGET = "Churn Value"

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET]
    cat_cols = [c for c in df.columns if c not in num_cols and c != TARGET]

    le_store = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_store[col] = le

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=SEED, stratify=y)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    smote  = SMOTE(random_state=SEED)
    X_tr_sm_arr, y_tr_sm_arr = smote.fit_resample(X_tr_s, y_tr.values)

    return X, y, X_tr_sm_arr, X_te_s, y_tr_sm_arr, y_te, scaler, le_store, X.columns.tolist()

@st.cache_resource
def train_all_models(X_tr_sm, y_tr_sm):
    models = {
        "Decision Tree"      : DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random Forest"      : RandomForestClassifier(n_estimators=150, max_depth=12,
                                                       min_samples_leaf=5, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=SEED),
        "SVM"                : SVC(kernel="rbf", probability=True, random_state=SEED),
    }
    for m in models.values():
        m.fit(X_tr_sm, y_tr_sm)
    return models

@st.cache_data
def compute_model_metrics(_models, X_te_s, y_te):
    metrics = {}
    for name, m in _models.items():
        y_pred = m.predict(X_te_s)
        metrics[name] = {
            "Accuracy" : round(accuracy_score(y_te, y_pred), 4),
            "Precision": round(precision_score(y_te, y_pred, zero_division=0), 4),
            "Recall"   : round(recall_score(y_te, y_pred, zero_division=0), 4),
            "F1 Score" : round(f1_score(y_te, y_pred, zero_division=0), 4),
        }
    return metrics

@st.cache_data
def load_groceries_ohe():
    url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/groceries.csv"
    response = urllib.request.urlopen(url)
    lines = [l.decode('utf-8') for l in response.readlines()]
    dataset = []
    for line in lines:
        transaction = [item.strip() for item in line.strip().split(',') if item.strip()]
        if transaction:
            dataset.append(transaction)

    te = TransactionEncoder()
    arr = te.fit(dataset).transform(dataset)
    df_ohe = pd.DataFrame(arr, columns=te.columns_)
    return df_ohe

# =================================================
# Load everything
# =================================================
with st.spinner("Loading data and training models..."):
    X, y, X_tr_sm, X_te_s, y_tr_sm, y_te, scaler, le_store, feat_cols = load_and_preprocess()
    models   = train_all_models(X_tr_sm, y_tr_sm)
    metrics  = compute_model_metrics(models, X_te_s, y_te)
    df_ohe   = load_groceries_ohe()

# =================================================
# Sidebar navigation
# =================================================
st.sidebar.title("DSC306 - Terminal Project")
st.sidebar.markdown("**COMSATS University Islamabad** \nBS Data Science | Data Mining")
st.sidebar.markdown("---")
section = st.sidebar.radio(
    "Navigate to:",
    ["Section A - Churn Predictor", "Section B - Market Basket Analyser"],
)
st.sidebar.markdown("---")
st.sidebar.info("Ensure `Telco_customer_churn.xlsx` is in the same directory as `app.py`.")

# =================================================
# SECTION A - CHURN PREDICTOR
# =================================================
if section == "Section A - Churn Predictor":
    st.title("Section A - Telco Customer Churn Predictor")
    st.markdown("Enter customer details below to predict whether the customer will churn.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Customer Demographics")
        gender         = st.selectbox("Gender",             ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen",     ["No", "Yes"])
        partner        = st.selectbox("Has Partner",        ["No", "Yes"])
        dependents     = st.selectbox("Has Dependents",     ["No", "Yes"])
        tenure         = st.slider("Tenure (Months)", 0, 72, 12)

        st.subheader("Service Details")
        phone_service   = st.selectbox("Phone Service",    ["No", "Yes"])
        multiple_lines  = st.selectbox("Multiple Lines",   ["No", "Yes", "No phone service"])
        internet_svc    = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security",  ["No", "Yes", "No internet service"])
        online_backup   = st.selectbox("Online Backup",    ["No", "Yes", "No internet service"])

    with col2:
        st.subheader("Additional Services")
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support      = st.selectbox("Tech Support",      ["No", "Yes", "No internet service"])
        streaming_tv      = st.selectbox("Streaming TV",      ["No", "Yes", "No internet service"])
        streaming_movies  = st.selectbox("Streaming Movies",  ["No", "Yes", "No internet service"])

        st.subheader("Account Information")
        contract         = st.selectbox("Contract Type",    ["Month-to-month", "One year", "Two year"])
        paperless        = st.selectbox("Paperless Billing",["No", "Yes"])
        payment_method   = st.selectbox("Payment Method",   [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges  = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
        total_charges    = st.number_input("Total Charges ($)", min_value=0.0,
                                           max_value=9000.0, value=monthly_charges * tenure)

    st.subheader("Select Classifier")
    clf_name = st.selectbox("Model", list(models.keys()))

    if st.button("Predict Churn", use_container_width=True):
        input_dict = {
            "Gender"               : gender,
            "Senior Citizen"       : "Yes" if senior_citizen == "Yes" else "No",
            "Partner"              : partner,
            "Dependents"           : dependents,
            "Tenure Months"        : tenure,
            "Phone Service"        : phone_service,
            "Multiple Lines"       : multiple_lines,
            "Internet Service"     : internet_svc,
            "Online Security"      : online_security,
            "Online Backup"        : online_backup,
            "Device Protection"    : device_protection,
            "Tech Support"         : tech_support,
            "Streaming TV"         : streaming_tv,
            "Streaming Movies"     : streaming_movies,
            "Contract"             : contract,
            "Paperless Billing"    : paperless,
            "Payment Method"       : payment_method,
            "Monthly Charges"      : monthly_charges,
            "Total Charges"        : total_charges,
        }
        row = pd.DataFrame([input_dict])
        for col in le_store:
            if col in row.columns:
                try:
                    row[col] = le_store[col].transform(row[col].astype(str))
                except ValueError:
                    row[col] = 0
        for col in feat_cols:
            if col not in row.columns:
                row[col] = 0
        row = row[feat_cols]
        row_scaled = scaler.transform(row)

        model       = models[clf_name]
        prediction  = model.predict(row_scaled)[0]
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(row_scaled)[0][1]
        else:
            prob = float(prediction)

        st.markdown("---")
        if prediction == 1:
            st.error(f"PREDICTION: CHURN - This customer is likely to churn.  \nChurn Probability: `{prob:.2%}`")
        else:
            st.success(f"PREDICTION: NO CHURN - This customer is likely to stay.  \nChurn Probability: `{prob:.2%}`")

        st.subheader(f"{clf_name} - Model Evaluation Metrics")
        m = metrics[clf_name]
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Accuracy",  f"{m['Accuracy']:.2%}")
        mc2.metric("Precision", f"{m['Precision']:.2%}")
        mc3.metric("Recall",    f"{m['Recall']:.2%}")
        mc4.metric("F1 Score",  f"{m['F1 Score']:.2%}")

    st.markdown("---")
    st.subheader("All Models - Comparative Metrics")
    df_metrics = pd.DataFrame(metrics).T.reset_index().rename(columns={"index":"Model"})
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)

# =================================================
# SECTION B - MARKET BASKET ANALYSER
# =================================================
else:
    st.title("Section B - Market Basket Analyser")
    st.markdown(
        "Groceries dataset loaded automatically (9,835 transactions, 169 items).  \n"
        "Adjust thresholds and run either algorithm below."
    )
    st.info(f"Transaction matrix ready: {df_ohe.shape[0]:,} rows x {df_ohe.shape[1]} columns")

    st.subheader("Algorithm Parameters")
    pc1, pc2 = st.columns(2)
    with pc1:
        min_sup  = st.slider("Minimum Support",    0.01, 0.20, 0.03, 0.005,
                             help="Fraction of transactions an itemset must appear in")
    with pc2:
        min_conf = st.slider("Minimum Confidence", 0.10, 0.90, 0.40, 0.05,
                             help="Minimum conditional probability for rules")

    ba1, ba2 = st.columns(2)
    run_apr = ba1.button("Run Apriori",   use_container_width=True)
    run_fpg = ba2.button("Run FP-Growth", use_container_width=True)

    def run_mba(algo_func, algo_name, color):
        with st.spinner(f"Running {algo_name}..."):
            t0  = time.perf_counter()
            try:
                fi  = algo_func(df_ohe, min_support=min_sup, use_colnames=True)
            except ValueError as e:
                st.error(f"{algo_name} error: {e}  \nTry lowering the minimum support threshold.")
                return
            t1  = time.perf_counter()
            rt  = t1 - t0

            if fi.empty:
                st.warning(f"No frequent itemsets found. Lower the minimum support threshold.")
                return

            rules = association_rules(fi, metric="confidence", min_threshold=min_conf)
            rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)

        st.markdown(f"### {algo_name} Results")

        s1, s2, s3 = st.columns(3)
        s1.metric("Frequent Itemsets", f"{len(fi):,}")
        s2.metric("Association Rules",  f"{len(rules):,}")
        s3.metric("Runtime",            f"{rt:.3f}s")

        top_fi = fi.sort_values("support", ascending=False).head(15).copy()
        top_fi["label"] = top_fi["itemsets"].apply(lambda x: ", ".join(sorted(x)))
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.barh(top_fi["label"][::-1], top_fi["support"][::-1], color=color, edgecolor="white")
        ax.set_xlabel("Support")
        ax.set_title(f"Top 15 Frequent Itemsets - {algo_name}", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        if not rules.empty:
            st.markdown("**Top 10 Rules by Lift:**")
            display_df = rules[["antecedents","consequents","support","confidence","lift"]].head(10).copy()
            display_df["antecedents"] = display_df["antecedents"].apply(lambda x: ", ".join(sorted(x)))
            display_df["consequents"] = display_df["consequents"].apply(lambda x: ", ".join(sorted(x)))
            display_df.columns = ["Antecedent","Consequent","Support","Confidence","Lift"]
            display_df = display_df.round(4)
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.warning("No rules generated at current confidence threshold. Try lowering minimum confidence.")

    if run_apr:
        run_mba(apriori,  "Apriori",   "#1E8449")
    if run_fpg:
        run_mba(fpgrowth, "FP-Growth", "#2471A3")

    if not run_apr and not run_fpg:
        st.markdown("---")
        st.markdown("Adjust the sliders above and click **Run Apriori** or **Run FP-Growth** to analyse.")