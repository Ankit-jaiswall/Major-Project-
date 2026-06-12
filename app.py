"""
Animal Husbandry Management System
Using Machine Learning | Python + Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date, timedelta
import os
import warnings
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, mean_squared_error,
                             r2_score, confusion_matrix, classification_report)
import generate_data

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Animal Husbandry ML System",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# THEME
# ─────────────────────────────────────────
st.markdown("""
<style>
.main{background:#f5f7fa;color:#2c3e50}
.stApp{background:#f5f7fa}
h1,h2,h3,h4,h5,h6{color:#2c3e50!important}
.stButton>button{background:#2c7be5;color:#fff;border:none;border-radius:8px}
.stButton>button:hover{background:#1a68d1}
.block-container{padding-top:1.5rem}
.stMetric{background:#fff;border-radius:10px;padding:10px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
div[data-testid="metric-container"]{background:#fff;border-radius:10px;
    padding:12px 16px;box-shadow:0 1px 4px rgba(0,0,0,.08)}
.st-expander{background:#fff;border-radius:10px}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# AUTO-GENERATE DATASETS IF MISSING
# ─────────────────────────────────────────
import os

# FIX: always use correct folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# create data folder if missing
os.makedirs(DATA_DIR, exist_ok=True)

# AUTO-GENERATE DATASETS IF MISSING
generate_data.ensure_all()

# ─────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────
def _init():
    defaults = {
        "logged_in":   False,
        "username":    "",
        "animals":     [],          # list of dicts
        "health_logs": [],
        "milk_logs":   [],
        "feed_logs":   [],
        "breed_logs":  [],
        "pending_nav": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
USERS = {"admin": "farm123", "farmer": "cow456", "demo": "demo"}

def login_page():
    st.markdown("""
    <div style='text-align:center;padding:3rem 0 1rem'>
        <img src='https://img.icons8.com/color/96/cow.png' width=90/>
        <h1 style='margin:0.5rem 0 0'>Animal Husbandry ML System</h1>
        <p style='color:#7f8c8d'>Smart farm management powered by AI</p>
    </div>""", unsafe_allow_html=True)

    col = st.columns([1, 1.2, 1])[1]
    with col:
        with st.form("login_form"):
            st.subheader("Sign in")
            user = st.text_input("Username", placeholder="admin / farmer / demo")
            pwd  = st.text_input("Password", type="password", placeholder="••••••••")
            submitted = st.form_submit_button("Login →", use_container_width=True)
            if submitted:
                if user in USERS and USERS[user] == pwd:
                    st.session_state.logged_in = True
                    st.session_state.username  = user
                    st.rerun()
                else:
                    st.error("Invalid credentials")
        st.caption("Demo accounts → admin/farm123  |  demo/demo")

def coerce_numeric(s):
    s2 = s.astype(str).str.replace(r'[^0-9.\-]','',regex=True)
    return pd.to_numeric(s2, errors='coerce')

def to_datetime_series(s):
    return pd.to_datetime(s.astype(str), errors='coerce', infer_datetime_format=True)

def datetime_to_float(s):
    if not np.issubdtype(s.dtype, np.datetime64):
        s = pd.to_datetime(s, errors='coerce')
    v = s.view('int64').astype('float64')
    v[s.isna()] = np.nan
    return v / 1e9

def make_numeric_for_ml(X):
    X = X.copy()
    for c in X.columns:
        if np.issubdtype(X[c].dtype, np.datetime64):
            X[c] = datetime_to_float(X[c])
    return X

def corr_numeric(df):
    tmp = pd.DataFrame(index=df.index)
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.number):
            tmp[c] = df[c]
        elif np.issubdtype(df[c].dtype, np.datetime64):
            tmp[c] = datetime_to_float(df[c])
    tmp = tmp.select_dtypes(include=[np.number])
    tmp = tmp.loc[:, tmp.nunique(dropna=True) > 1]
    return tmp.corr() if tmp.shape[1] >= 2 else None

# ─────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_dataset(filename, max_rows=15000):
    path = f"data/{filename}"
    if not os.path.exists(path):
        return None, f"Not found: {path}"
    try:
        df = pd.read_csv(path, nrows=max_rows, low_memory=False, dtype=str)
        df.columns = df.columns.str.strip()
        for col in df.columns:
            cl = col.lower()
            s  = df[col].astype(str).str.strip()
            if any(k in cl for k in ['date','month','time','year']):
                dt = to_datetime_series(s)
                if dt.notna().sum() >= max(3, int(.3*len(dt))):
                    df[col] = dt; continue
            num = coerce_numeric(s)
            if num.notna().sum() >= max(3, int(.3*len(num))):
                df[col] = num
            else:
                df[col] = s
        return df, None
    except Exception as e:
        return None, str(e)

DATASET_MAP = {
    "Animal Behavior":   "animal_behavior.csv",
    "Animal Disease":    "animal_disease.csv",
    "Milk Production":   "milk_production.csv",
    "Livestock Disease": "livestock_disease.csv",
    "Dairy Prices":      "dairy_prices.csv",
    "Meat & Dairy":      "meat_dairy.csv",
}

def all_datasets():
    return {name: {"filename": fn, "loaded": os.path.exists(f"data/{fn}")}
            for name, fn in DATASET_MAP.items()}

# ─────────────────────────────────────────
# ML HELPERS
# ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_clf(df_hash, df, target, features):
    X = make_numeric_for_ml(df[features].copy()).fillna(0)
    y = df[target].copy()
    le_map = {}
    for c in X.select_dtypes(include='object').columns:
        le = LabelEncoder(); X[c] = le.fit_transform(X[c].astype(str)); le_map[c] = le
    target_le = None
    if y.dtype == 'object':
        target_le = LabelEncoder(); y = pd.Series(target_le.fit_transform(y.astype(str)))
    X = X.reset_index(drop=True); y = y.reset_index(drop=True)
    counts = y.value_counts()
    valid  = counts[counts >= 2].index
    if len(valid) < 2:
        raise ValueError("Need ≥2 classes with ≥2 samples")
    mask = y.isin(valid); X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
    try:
        X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    except Exception:
        X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=.2,random_state=42)
    mdl = RandomForestClassifier(n_estimators=100,max_depth=10,random_state=42,n_jobs=-1)
    mdl.fit(X_tr, y_tr)
    y_pred = mdl.predict(X_te)
    classes = target_le.classes_ if target_le else np.unique(y)
    return {"model":mdl,"accuracy":accuracy_score(y_te,y_pred),
            "features":features,"le_map":le_map,"target_le":target_le,
            "X_te":X_te,"y_te":y_te,"y_pred":y_pred,"classes":classes}

@st.cache_resource(show_spinner=False)
def train_reg(df_hash, df, target, features):
    X = make_numeric_for_ml(df[features].copy()).fillna(0)
    y = df[target].copy()
    if np.issubdtype(y.dtype, np.datetime64): y = datetime_to_float(y)
    le_map = {}
    for c in X.select_dtypes(include='object').columns:
        le = LabelEncoder(); X[c] = le.fit_transform(X[c].astype(str)); le_map[c] = le
    X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=.2,random_state=42)
    mdl = GradientBoostingRegressor(n_estimators=100,max_depth=4,random_state=42,learning_rate=.1)
    mdl.fit(X_tr, y_tr)
    y_pred = mdl.predict(X_te)
    return {"model":mdl,"r2":r2_score(y_te,y_pred),
            "rmse":float(np.sqrt(mean_squared_error(y_te,y_pred))),
            "mae":float(np.mean(np.abs(y_te-y_pred))),
            "features":features,"le_map":le_map,
            "X_te":X_te,"y_te":y_te,"y_pred":y_pred}

def predict_disease_live(model_result, input_dict):
    """Predict from a live input dict using a trained clf result."""
    mdl = model_result["model"]
    le_map = model_result["le_map"]
    target_le = model_result["target_le"]
    features = model_result["features"]
    row = pd.DataFrame([{f: input_dict.get(f, 0) for f in features}])
    row = make_numeric_for_ml(row).fillna(0)
    for c in row.select_dtypes(include='object').columns:
        if c in le_map:
            row[c] = le_map[c].transform(row[c].astype(str))
    proba = mdl.predict_proba(row)[0]
    pred_idx = np.argmax(proba)
    classes = target_le.classes_ if target_le else model_result["classes"]
    pred_label = classes[pred_idx] if target_le is None else target_le.inverse_transform([pred_idx])[0]
    return pred_label, float(proba[pred_idx]), dict(zip(classes, proba))

# ─────────────────────────────────────────
# SMALL UI PIECES
# ─────────────────────────────────────────
def metric_row(*items):
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        with col:
            if delta is not None:
                st.metric(label, value, delta)
            else:
                st.metric(label, value)

def section(title, icon=""):
    st.markdown(f"### {icon} {title}")

def pill(text, color="#d4edda", fg="#155724"):
    return f"<span style='background:{color};color:{fg};border-radius:20px;padding:3px 10px;font-size:12px;font-weight:500'>{text}</span>"

def status_pill(ok):
    return pill("✅ Available","#d4edda","#155724") if ok else pill("❌ Missing","#fdecea","#611a15")

# ─────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────

# ── HOME ────────────────────────────────
def page_home():
    st.title("🐄 Animal Husbandry ML Management System")
    st.caption(f"Welcome, **{st.session_state.username}** | {datetime.now().strftime('%d %b %Y, %H:%M')}")

    ds = all_datasets()
    loaded = sum(1 for d in ds.values() if d["loaded"])
    animals = st.session_state.animals
    sick = sum(1 for h in st.session_state.health_logs if h.get("status") == "Sick")

    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("Datasets Ready", f"{loaded}/{len(ds)}")
    with c2: st.metric("Animals Registered", len(animals))
    with c3: st.metric("Sick Animals", sick, delta=None)
    with c4: st.metric("Milk Entries Today",
        sum(1 for m in st.session_state.milk_logs
            if m.get("date") == str(date.today())))

    st.markdown("---")
    st.subheader("🚀 Quick Actions")
    q1,q2,q3,q4,q5 = st.columns(5)
    nav_btns = [
        (q1,"➕ Register Animal","🐄 Animal Records"),
        (q2,"🏥 Log Health","🏥 Health Monitor"),
        (q3,"🥛 Log Milk","🥛 Milk Production"),
        (q4,"🦠 Predict Disease","🦠 Disease Prediction"),
        (q5,"📊 Explore Data","📊 Data Explorer"),
    ]
    for col, label, dest in nav_btns:
        with col:
            if st.button(label, use_container_width=True):
                st.session_state.pending_nav = dest
                st.rerun()

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("📦 Dataset Status")
        for name, info in ds.items():
            c_l, c_r = st.columns([3,1])
            with c_l: st.write(name)
            with c_r: st.markdown(status_pill(info["loaded"]), unsafe_allow_html=True)

    with col_r:
        st.subheader("🐄 Recent Animals")
        if animals:
            recent = pd.DataFrame(animals[-8:][::-1])[["id","breed","age","weight","gender"]]
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.info("No animals registered yet. Go to Animal Records →")

    # milk chart if any entries
    if st.session_state.milk_logs:
        st.subheader("🥛 Farm Milk – Last 30 Days")
        df_m = pd.DataFrame(st.session_state.milk_logs)
        df_m["date"] = pd.to_datetime(df_m["date"])
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=30)
        df_m = df_m[df_m["date"] >= cutoff]
        if not df_m.empty:
            daily = df_m.groupby("date")["litres"].sum().reset_index()
            fig = px.bar(daily, x="date", y="litres", labels={"litres":"Litres","date":"Date"}, color_discrete_sequence=["#2c7be5"])
            st.plotly_chart(fig, use_container_width=True)

# ── ANIMAL RECORDS ───────────────────────
def page_animals():
    st.title("🐄 Animal Records")
    tabs = st.tabs(["➕ Register", "📋 View All", "🔍 Search"])

    with tabs[0]:
        st.subheader("Register New Animal")
        with st.form("reg_form", clear_on_submit=True):
            c1,c2 = st.columns(2)
            with c1:
                aid      = st.text_input("Animal ID *", placeholder="e.g. COW-001")
                breed    = st.selectbox("Breed", ["Holstein","Jersey","Sahiwal","Murrah Buffalo",
                                                   "Gir","Tharparkar","Goat - Sirohi","Sheep - Marwari","Other"])
                species  = st.selectbox("Species", ["Cattle","Buffalo","Goat","Sheep"])
                gender   = st.radio("Gender", ["Female","Male"], horizontal=True)
            with c2:
                age      = st.number_input("Age (years)", 0.0, 30.0, 2.0, 0.5)
                weight   = st.number_input("Weight (kg)", 10, 1000, 350)
                vacc     = st.selectbox("Vaccination Status", ["Up to Date","Partial","None"])
                purchase = st.date_input("Purchase / Birth Date", value=date.today())
            notes = st.text_area("Notes (optional)")
            if st.form_submit_button("✅ Register Animal", use_container_width=True):
                if not aid.strip():
                    st.error("Animal ID is required.")
                elif any(a["id"] == aid.strip() for a in st.session_state.animals):
                    st.error(f"ID '{aid}' already exists.")
                else:
                    st.session_state.animals.append({
                        "id": aid.strip(), "breed": breed, "species": species,
                        "gender": gender, "age": age, "weight": weight,
                        "vaccination": vacc, "purchase_date": str(purchase), "notes": notes,
                        "registered": str(datetime.now().strftime("%Y-%m-%d %H:%M"))
                    })
                    st.success(f"✅ Animal '{aid}' registered successfully!")
                    st.balloons()

    with tabs[1]:
        if not st.session_state.animals:
            st.info("No animals registered yet.")
        else:
            df = pd.DataFrame(st.session_state.animals)
            c1,c2,c3 = st.columns(3)
            with c1: st.metric("Total Animals", len(df))
            with c2: st.metric("Female", len(df[df.gender=="Female"]))
            with c3: st.metric("Vaccinated", len(df[df.vaccination=="Up to Date"]))
            st.dataframe(df, use_container_width=True, hide_index=True)

            # charts
            if len(df) >= 2:
                col_a, col_b = st.columns(2)
                with col_a:
                    fig = px.pie(df, names="breed", title="Breed Distribution")
                    st.plotly_chart(fig, use_container_width=True)
                with col_b:
                    fig = px.histogram(df, x="age", nbins=10, title="Age Distribution",
                                       color_discrete_sequence=["#2c7be5"])
                    st.plotly_chart(fig, use_container_width=True)

            # delete
            st.markdown("---")
            to_del = st.selectbox("Delete animal by ID", ["—"] + [a["id"] for a in st.session_state.animals])
            if to_del != "—" and st.button("🗑 Delete", type="primary"):
                st.session_state.animals = [a for a in st.session_state.animals if a["id"] != to_del]
                st.success(f"Deleted {to_del}.")
                st.rerun()

    with tabs[2]:
        q = st.text_input("Search by ID, breed, or species")
        if q:
            results = [a for a in st.session_state.animals
                       if q.lower() in (a["id"]+a["breed"]+a["species"]).lower()]
            if results:
                st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
            else:
                st.warning("No matches found.")

# ── HEALTH MONITOR ───────────────────────
def page_health():
    st.title("🏥 Health Monitoring")
    tabs = st.tabs(["📝 Log Health Check", "📋 Health Records", "📊 Health Analytics"])

    with tabs[0]:
        animals = st.session_state.animals
        if not animals:
            st.warning("Register animals first.")
        else:
            with st.form("health_form", clear_on_submit=True):
                c1,c2 = st.columns(2)
                with c1:
                    aid  = st.selectbox("Animal ID", [a["id"] for a in animals])
                    temp = st.number_input("Body Temperature (°C)", 36.0, 43.0, 38.5, 0.1)
                    app  = st.selectbox("Appetite", ["Normal","Reduced","Nil"])
                    act  = st.selectbox("Activity Level", ["Normal","Lethargic","Hyperactive"])
                with c2:
                    status = st.selectbox("Overall Status", ["Healthy","Sick","Recovering","Under Observation"])
                    symp   = st.multiselect("Symptoms", ["Fever","Cough","Diarrhoea","Nasal Discharge",
                                                          "Limping","Udder Swelling","Weight Loss","Lethargy","None"])
                    vacc   = st.text_input("Vaccination given (if any)", "None")
                    vet    = st.text_input("Veterinarian / Action taken", "")
                notes = st.text_area("Notes")
                if st.form_submit_button("✅ Save Health Record", use_container_width=True):
                    st.session_state.health_logs.append({
                        "animal_id": aid, "date": str(date.today()),
                        "temperature": temp, "appetite": app, "activity": act,
                        "status": status, "symptoms": ", ".join(symp),
                        "vaccination": vacc, "vet_action": vet, "notes": notes
                    })
                    st.success("Health record saved!")

    with tabs[1]:
        if not st.session_state.health_logs:
            st.info("No health records yet.")
        else:
            df = pd.DataFrame(st.session_state.health_logs)
            filter_id = st.selectbox("Filter by Animal ID",["All"] + sorted(df.animal_id.unique().tolist()))
            if filter_id != "All":
                df = df[df.animal_id == filter_id]
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("📥 Download CSV", df.to_csv(index=False), "health_records.csv")

    with tabs[2]:
        if not st.session_state.health_logs:
            st.info("No data to analyse yet.")
        else:
            df = pd.DataFrame(st.session_state.health_logs)
            c1,c2,c3 = st.columns(3)
            with c1: st.metric("Total Checks", len(df))
            with c2: st.metric("Sick", len(df[df.status=="Sick"]))
            with c3: st.metric("Healthy", len(df[df.status=="Healthy"]))
            col_a, col_b = st.columns(2)
            with col_a:
                fig = px.pie(df, names="status", title="Health Status Distribution")
                st.plotly_chart(fig, use_container_width=True)
            with col_b:
                fig = px.histogram(df, x="temperature", nbins=15, title="Temperature Distribution",
                                   color_discrete_sequence=["#e74c3c"])
                st.plotly_chart(fig, use_container_width=True)

# ── MILK PRODUCTION ──────────────────────
def page_milk():
    st.title("🥛 Milk Production")
    tabs = st.tabs(["📝 Daily Entry", "📋 Records", "📊 Analytics", "🔮 ML Forecast"])

    with tabs[0]:
        animals = [a for a in st.session_state.animals if a["species"] in ["Cattle","Buffalo"]]
        if not animals:
            st.warning("Register cattle or buffalo first.")
        else:
            with st.form("milk_form", clear_on_submit=True):
                c1,c2 = st.columns(2)
                with c1:
                    aid    = st.selectbox("Animal ID", [a["id"] for a in animals])
                    entry  = st.date_input("Date", value=date.today())
                    litres = st.number_input("Morning milk (L)", 0.0, 50.0, 8.0, 0.1)
                    eve    = st.number_input("Evening milk (L)", 0.0, 50.0, 6.0, 0.1)
                with c2:
                    fat    = st.number_input("Fat %", 0.0, 10.0, 4.0, 0.1)
                    snf    = st.number_input("SNF %", 0.0, 15.0, 8.5, 0.1)
                    quality= st.selectbox("Quality", ["Grade A","Grade B","Rejected"])
                    notes  = st.text_input("Notes")
                if st.form_submit_button("✅ Save Entry", use_container_width=True):
                    st.session_state.milk_logs.append({
                        "animal_id": aid, "date": str(entry),
                        "litres": round(litres + eve, 2),
                        "morning": litres, "evening": eve,
                        "fat_pct": fat, "snf_pct": snf,
                        "quality": quality, "notes": notes
                    })
                    st.success(f"Saved {round(litres+eve,2)} L for {aid}")

    with tabs[1]:
        if not st.session_state.milk_logs:
            st.info("No entries yet.")
        else:
            df = pd.DataFrame(st.session_state.milk_logs)
            filter_id = st.selectbox("Filter by Animal ID",["All"] + sorted(df.animal_id.unique().tolist()))
            if filter_id != "All":
                df = df[df.animal_id == filter_id]
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("📥 Download CSV", df.to_csv(index=False), "milk_records.csv")

    with tabs[2]:
        if not st.session_state.milk_logs:
            st.info("No data yet.")
        else:
            df = pd.DataFrame(st.session_state.milk_logs)
            df["date"] = pd.to_datetime(df["date"])
            c1,c2,c3 = st.columns(3)
            with c1: st.metric("Total Litres", f"{df.litres.sum():.1f}")
            with c2: st.metric("Daily Avg", f"{df.groupby('date').litres.sum().mean():.1f} L")
            with c3: st.metric("Best Day", f"{df.groupby('date').litres.sum().max():.1f} L")
            daily = df.groupby("date")["litres"].sum().reset_index()
            fig = px.line(daily, x="date", y="litres", markers=True,
                          title="Daily Farm Milk Production",
                          labels={"litres":"Litres","date":"Date"},
                          color_discrete_sequence=["#2c7be5"])
            st.plotly_chart(fig, use_container_width=True)
            if df.animal_id.nunique() > 1:
                by_animal = df.groupby("animal_id")["litres"].sum().reset_index()
                fig2 = px.bar(by_animal, x="animal_id", y="litres",
                              title="Total Production by Animal",
                              color_discrete_sequence=["#27ae60"])
                st.plotly_chart(fig2, use_container_width=True)

    with tabs[3]:
        st.subheader("ML-based Milk Forecasting (Kaggle Dataset)")
        df_csv, err = load_dataset("milk_production.csv")
        if err:
            st.error(err)
        else:
            prod_col = next((c for c in df_csv.columns
                             if any(k in c.lower() for k in ['production','milk','pounds'])
                             and pd.api.types.is_numeric_dtype(df_csv[c])), None)
            date_col = next((c for c in df_csv.columns
                             if any(k in c.lower() for k in ['month','date','year'])
                             and np.issubdtype(df_csv[c].dtype, np.datetime64)), None)
            if date_col:
                df_csv["Year"]  = df_csv[date_col].dt.year
                df_csv["Month_Num"] = df_csv[date_col].dt.month
                df_csv["Day_of_Year"] = df_csv[date_col].dt.dayofyear
            if prod_col:
                num_feats = [c for c in ["Year","Month_Num","Day_of_Year"] if c in df_csv.columns]
                if num_feats and st.button("🚀 Train Forecasting Model", type="primary"):
                    result = train_reg(str(df_csv.shape), df_csv, prod_col, num_feats)
                    st.success("✅ Model trained!")
                    c1,c2,c3 = st.columns(3)
                    with c1: st.metric("R²",   f"{result['r2']:.3f}")
                    with c2: st.metric("RMSE", f"{result['rmse']:.2f}")
                    with c3: st.metric("MAE",  f"{result['mae']:.2f}")
                    # actual vs predicted
                    df_pred = pd.DataFrame({"Actual": result["y_te"].values, "Predicted": result["y_pred"]})
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(y=df_pred["Actual"],    name="Actual",    line=dict(color="#2c7be5")))
                    fig.add_trace(go.Scatter(y=df_pred["Predicted"], name="Predicted", line=dict(color="#e74c3c",dash="dash")))
                    fig.update_layout(title="Actual vs Predicted Milk Production", xaxis_title="Sample", yaxis_title="Production")
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Could not find production column in milk_production.csv")

# ── DISEASE PREDICTION ───────────────────
def page_disease():
    st.title("🦠 Disease Prediction")
    tabs = st.tabs(["🔮 Live Prediction", "🤖 Train ML Model", "📊 Dataset Analysis"])

    # ── load & train once
    df_csv, err = load_dataset("animal_disease.csv")

    with tabs[0]:
        st.subheader("Enter Animal Symptoms for Instant Prediction")
        if err:
            st.error(f"Could not load disease dataset: {err}")
        else:
            with st.form("pred_form"):
                c1,c2 = st.columns(2)
                with c1:
                    temp  = st.number_input("Temperature (°C)", 36.0, 43.0, 39.0, 0.1)
                    app   = st.slider("Appetite Score (1=Nil, 5=Normal)", 1, 5, 3)
                    milk_r= st.slider("Milk Reduction (%)", 0, 100, 20)
                with c2:
                    act   = st.selectbox("Activity Level", ["Low","Normal","High"])
                    nasal = st.selectbox("Nasal Discharge", ["No","Yes"])
                    lame  = st.selectbox("Lameness", ["No","Yes"])
                    udder = st.selectbox("Udder Swelling", ["No","Yes"])
                age_in = st.number_input("Animal Age (years)", 1, 20, 4)
                predict_btn = st.form_submit_button("🔮 Predict Disease", use_container_width=True)

            if predict_btn:
                features_needed = ["Temperature","Appetite_Score","Milk_Reduction_Percent",
                                   "Activity_Level","Nasal_Discharge","Lameness",
                                   "Udder_Swelling","Age_Years"]
                avail = [f for f in features_needed if f in df_csv.columns]
                target = "Disease"
                if target not in df_csv.columns:
                    st.error("Disease column not found in dataset.")
                else:
                    with st.spinner("Running model…"):
                        result = train_clf(str(df_csv.shape), df_csv, target, avail)
                        input_dict = {
                            "Temperature": temp, "Appetite_Score": app,
                            "Milk_Reduction_Percent": milk_r,
                            "Activity_Level": act, "Nasal_Discharge": nasal,
                            "Lameness": lame, "Udder_Swelling": udder,
                            "Age_Years": age_in
                        }
                        pred, conf, proba_dict = predict_disease_live(result, input_dict)

                    color = "#d4edda" if pred == "Healthy" else "#fdecea"
                    fg    = "#155724" if pred == "Healthy" else "#611a15"
                    st.markdown(f"""
                    <div style='background:{color};color:{fg};border-radius:12px;
                                padding:1.5rem;text-align:center;margin:1rem 0'>
                        <h2 style='color:{fg};margin:0'>Predicted: {pred}</h2>
                        <p style='margin:0.5rem 0 0;font-size:1.1rem'>Confidence: {conf*100:.1f}%</p>
                    </div>""", unsafe_allow_html=True)

                    if pred != "Healthy":
                        action_map = {
                            "Mastitis":    "Consult veterinarian. Isolate animal. Begin antibiotic treatment.",
                            "FMD":         "Quarantine immediately. Report to animal health department. Supportive care.",
                            "Brucellosis": "Blood test confirmation needed. Inform authorities. Zoonotic risk.",
                            "Pneumonia":   "Keep animal warm and dry. Veterinary antibiotic therapy."
                        }
                        action = action_map.get(pred, "Consult a veterinarian for further diagnosis.")
                        st.warning(f"⚠️ Recommended Action: {action}")

                    st.markdown("#### Probability by Disease")
                    prob_df = pd.DataFrame({"Disease": list(proba_dict.keys()),
                                            "Probability": list(proba_dict.values())}).sort_values("Probability",ascending=False)
                    fig = px.bar(prob_df, x="Disease", y="Probability",
                                 color="Probability", color_continuous_scale="RdYlGn",
                                 range_y=[0,1])
                    st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.subheader("Train Custom ML Model on Disease Dataset")
        if err:
            st.error(err)
        else:
            all_cols = df_csv.columns.tolist()
            target = st.selectbox("Target column", all_cols,
                                  index=all_cols.index("Disease") if "Disease" in all_cols else 0)
            features = st.multiselect("Feature columns",
                                      [c for c in all_cols if c != target],
                                      default=[c for c in all_cols if c != target][:8])
            if features and st.button("🚀 Train Model", type="primary"):
                with st.spinner("Training…"):
                    result = train_clf(str(df_csv.shape)+str(features), df_csv, target, features)
                st.success(f"✅ Accuracy: {result['accuracy']*100:.2f}%")
                imp = pd.DataFrame({"Feature":features,
                                    "Importance":result["model"].feature_importances_})\
                         .sort_values("Importance",ascending=False)
                fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                             title="Feature Importance", color_discrete_sequence=["#2c7be5"])
                st.plotly_chart(fig, use_container_width=True)
                # confusion matrix
                classes = result["classes"]
                cm = confusion_matrix(result["y_te"], result["y_pred"])
                fig2 = px.imshow(cm, x=classes, y=classes, text_auto=True,
                                 labels=dict(x="Predicted",y="Actual"),
                                 color_continuous_scale="Blues",
                                 title="Confusion Matrix")
                st.plotly_chart(fig2, use_container_width=True)

    with tabs[2]:
        st.subheader("Dataset Overview")
        if err:
            st.error(err)
        else:
            st.info(f"🗄 {df_csv.shape[0]} rows × {df_csv.shape[1]} columns")
            st.dataframe(df_csv.head(10), use_container_width=True)
            if "Disease" in df_csv.columns:
                dist = df_csv["Disease"].value_counts().reset_index()
                dist.columns = ["Disease","Count"]
                fig = px.pie(dist, names="Disease", values="Count", title="Disease Distribution")
                st.plotly_chart(fig, use_container_width=True)

# ── FEEDING MANAGEMENT ───────────────────
def page_feeding():
    st.title("🌾 Feeding Management")
    tabs = st.tabs(["📝 Log Feed", "📋 Records", "📊 Analytics"])

    with tabs[0]:
        animals = st.session_state.animals
        if not animals:
            st.warning("Register animals first.")
        else:
            with st.form("feed_form", clear_on_submit=True):
                c1,c2 = st.columns(2)
                with c1:
                    aid      = st.selectbox("Animal ID", [a["id"] for a in animals])
                    feed_dt  = st.date_input("Date", date.today())
                    session  = st.selectbox("Feeding Session", ["Morning","Afternoon","Evening"])
                with c2:
                    feed_type= st.selectbox("Feed Type", ["Green Fodder","Dry Fodder","Concentrate",
                                                           "Silage","Mineral Mix","Bypass Protein","Hay"])
                    qty      = st.number_input("Quantity (kg)", 0.0, 100.0, 5.0, 0.5)
                    cost     = st.number_input("Cost (₹)", 0.0, 10000.0, 50.0, 5.0)
                notes = st.text_input("Notes")
                if st.form_submit_button("✅ Save Feed Log", use_container_width=True):
                    st.session_state.feed_logs.append({
                        "animal_id": aid, "date": str(feed_dt), "session": session,
                        "feed_type": feed_type, "qty_kg": qty, "cost_inr": cost, "notes": notes
                    })
                    st.success(f"Feed log saved for {aid}")

    with tabs[1]:
        if not st.session_state.feed_logs:
            st.info("No feed logs yet.")
        else:
            df = pd.DataFrame(st.session_state.feed_logs)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("📥 Download CSV", df.to_csv(index=False), "feed_logs.csv")

    with tabs[2]:
        if not st.session_state.feed_logs:
            st.info("No data yet.")
        else:
            df = pd.DataFrame(st.session_state.feed_logs)
            c1,c2,c3 = st.columns(3)
            with c1: st.metric("Total Feed (kg)", f"{df.qty_kg.sum():.1f}")
            with c2: st.metric("Total Cost (₹)", f"₹{df.cost_inr.sum():,.0f}")
            with c3: st.metric("Entries", len(df))
            col_a, col_b = st.columns(2)
            with col_a:
                by_type = df.groupby("feed_type")["qty_kg"].sum().reset_index()
                fig = px.pie(by_type, names="feed_type", values="qty_kg", title="Feed by Type (kg)")
                st.plotly_chart(fig, use_container_width=True)
            with col_b:
                by_type2 = df.groupby("feed_type")["cost_inr"].sum().reset_index()
                fig = px.bar(by_type2, x="feed_type", y="cost_inr", title="Cost by Feed Type",
                             color_discrete_sequence=["#f39c12"])
                st.plotly_chart(fig, use_container_width=True)

# ── BREEDING MANAGEMENT ──────────────────
def page_breeding():
    st.title("🐮 Breeding Management")
    tabs = st.tabs(["📝 Log Breeding", "📋 Records", "⚠️ Due Soon"])

    with tabs[0]:
        animals = [a for a in st.session_state.animals if a["gender"] == "Female"]
        if not animals:
            st.warning("No female animals registered.")
        else:
            with st.form("breed_form", clear_on_submit=True):
                c1,c2 = st.columns(2)
                with c1:
                    aid    = st.selectbox("Female Animal ID", [a["id"] for a in animals])
                    method = st.selectbox("Breeding Method", ["Natural","Artificial Insemination (AI)"])
                    b_date = st.date_input("Breeding Date", date.today())
                with c2:
                    sire   = st.text_input("Sire / Bull ID (if known)", "")
                    preg   = st.selectbox("Pregnancy Status", ["Bred","Confirmed Pregnant",
                                                                "Open","Dry","Delivered"])
                    exp_dt = st.date_input("Expected Delivery Date",
                                           value=date.today() + timedelta(days=280))
                notes = st.text_area("Notes")
                if st.form_submit_button("✅ Save Breeding Record", use_container_width=True):
                    st.session_state.breed_logs.append({
                        "animal_id": aid, "breeding_date": str(b_date),
                        "method": method, "sire": sire, "status": preg,
                        "expected_delivery": str(exp_dt), "notes": notes
                    })
                    st.success("Breeding record saved!")

    with tabs[1]:
        if not st.session_state.breed_logs:
            st.info("No breeding records yet.")
        else:
            df = pd.DataFrame(st.session_state.breed_logs)
            c1,c2 = st.columns(2)
            with c1: st.metric("Total Records", len(df))
            with c2: st.metric("Pregnant", len(df[df.status=="Confirmed Pregnant"]))
            st.dataframe(df, use_container_width=True, hide_index=True)
            fig = px.pie(df, names="status", title="Pregnancy Status Distribution")
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("📥 Download CSV", df.to_csv(index=False), "breeding_records.csv")

    with tabs[2]:
        if not st.session_state.breed_logs:
            st.info("No records yet.")
        else:
            df = pd.DataFrame(st.session_state.breed_logs)
            df["expected_delivery"] = pd.to_datetime(df["expected_delivery"], errors="coerce")
            today = pd.Timestamp.now()
            df["days_left"] = (df["expected_delivery"] - today).dt.days
            due = df[(df.days_left >= 0) & (df.days_left <= 30)].sort_values("days_left")
            if due.empty:
                st.success("No deliveries due in the next 30 days.")
            else:
                st.warning(f"⚠️ {len(due)} animal(s) due within 30 days!")
                st.dataframe(due[["animal_id","expected_delivery","days_left","status"]],
                             use_container_width=True, hide_index=True)

# ── DATA EXPLORER ────────────────────────
def page_explorer():
    st.title("📊 Data Explorer")
    ds = all_datasets()
    avail = {n: i for n, i in ds.items() if i["loaded"]}
    if not avail:
        st.error("No datasets available.")
        return

    choice = st.selectbox("Select Dataset", list(avail.keys()))
    df, err = load_dataset(avail[choice]["filename"])
    if err:
        st.error(err); return

    st.info(f"📦 {df.shape[0]} rows × {df.shape[1]} columns")
    t1,t2,t3 = st.tabs(["📋 Data", "📊 Visualise", "🔍 Quality"])

    with t1:
        n = st.slider("Rows to display", 5, 200, 20)
        st.dataframe(df.head(n), use_container_width=True)
        with st.expander("Summary Statistics"):
            st.dataframe(df.describe(include="all"), use_container_width=True)

    with t2:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        corr = corr_numeric(df)
        if corr is not None:
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, title="Correlation Heatmap")
            st.plotly_chart(fig, use_container_width=True)
        if num_cols:
            c1,c2 = st.columns(2)
            with c1:
                xc = st.selectbox("X axis", num_cols, key="ex_x")
            with c2:
                yc = st.selectbox("Y axis", num_cols, index=min(1,len(num_cols)-1), key="ex_y")
            col_c = st.selectbox("Color by (optional)", ["None"] + cat_cols, key="ex_col")
            fig = px.scatter(df.sample(min(1000,len(df)),random_state=42),
                             x=xc, y=yc, color=(col_c if col_c!="None" else None))
            st.plotly_chart(fig, use_container_width=True)

    with t3:
        c1,c2 = st.columns(2)
        with c1:
            miss = df.isnull().sum()
            st.dataframe(pd.DataFrame({"Column":miss.index,"Missing":miss.values,
                                       "Pct":(miss/len(df)*100).round(2)}).sort_values("Missing",ascending=False),
                         use_container_width=True, hide_index=True)
        with c2:
            st.metric("Duplicate rows", df.duplicated().sum())
            unique = df.nunique()
            st.dataframe(pd.DataFrame({"Column":unique.index,"Unique":unique.values}).head(12),
                         use_container_width=True, hide_index=True)

# ── HEALTH ANALYSIS (Kaggle) ─────────────
def page_health_ml():
    st.title("🏥 Health Analysis (ML)")
    df, err = load_dataset("animal_behavior.csv")
    if err:
        st.error(err); return
    st.success(f"✅ {len(df)} records")
    st.dataframe(df.head(8), use_container_width=True)
    all_cols = df.columns.tolist()
    target   = st.selectbox("Target", all_cols)
    features = st.multiselect("Features", [c for c in all_cols if c != target],
                              default=[c for c in all_cols if c != target][:5])
    if features and st.button("🚀 Train", type="primary"):
        is_clf = df[target].nunique() < 20 or df[target].dtype == "object"
        with st.spinner("Training…"):
            result = (train_clf(str(df.shape)+str(features), df, target, features) if is_clf
                      else train_reg(str(df.shape)+str(features), df, target, features))
        if result:
            if "accuracy" in result:
                st.metric("Accuracy", f"{result['accuracy']*100:.2f}%")
                imp = pd.DataFrame({"Feature":features,
                                    "Importance":result["model"].feature_importances_})\
                         .sort_values("Importance",ascending=False)
                fig = px.bar(imp,x="Importance",y="Feature",orientation="h",
                             color_discrete_sequence=["#2c7be5"])
                st.plotly_chart(fig, use_container_width=True)
                cm = confusion_matrix(result["y_te"], result["y_pred"])
                fig2 = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                 labels=dict(x="Predicted",y="Actual"), title="Confusion Matrix")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                c1,c2,c3 = st.columns(3)
                with c1: st.metric("R²",   f"{result['r2']:.3f}")
                with c2: st.metric("RMSE", f"{result['rmse']:.2f}")
                with c3: st.metric("MAE",  f"{result['mae']:.2f}")

# ── ADVANCED ANALYTICS ────────────────────
def page_analytics():
    st.title("📈 Advanced Analytics")
    ds = all_datasets()
    avail = {n: i for n, i in ds.items() if i["loaded"]}
    choice = st.selectbox("Dataset", list(avail.keys()))
    df, err = load_dataset(avail[choice]["filename"])
    if err:
        st.error(err); return
    corr = corr_numeric(df)
    if corr is not None:
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numeric variability for a correlation matrix.")
    st.subheader("Summary Statistics")
    st.dataframe(df.describe(include="all"), use_container_width=True)

# ── REPORTS ──────────────────────────────
def page_reports():
    st.title("📄 Reports & Export")
    t1,t2 = st.tabs(["📊 System Report","📥 Export Data"])

    with t1:
        if st.button("📄 Generate Report", type="primary"):
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            lines = [
                "="*60,
                "ANIMAL HUSBANDRY ML SYSTEM — REPORT",
                "="*60,
                f"Generated : {now}",
                f"User      : {st.session_state.username}",
                "",
                "FARM RECORDS",
                f"  Animals registered  : {len(st.session_state.animals)}",
                f"  Health log entries  : {len(st.session_state.health_logs)}",
                f"  Milk log entries    : {len(st.session_state.milk_logs)}",
                f"  Feed log entries    : {len(st.session_state.feed_logs)}",
                f"  Breeding records    : {len(st.session_state.breed_logs)}",
                "",
                "DATASETS",
            ]
            for name, info in all_datasets().items():
                if info["loaded"]:
                    d, _ = load_dataset(info["filename"])
                    if d is not None:
                        lines.append(f"  {name}: {len(d)} rows × {len(d.columns)} cols")
            if st.session_state.milk_logs:
                df_m = pd.DataFrame(st.session_state.milk_logs)
                lines.append(f"\nMILK SUMMARY\n  Total litres: {df_m.litres.sum():.1f}")
            if st.session_state.health_logs:
                df_h = pd.DataFrame(st.session_state.health_logs)
                lines.append(f"\nHEALTH SUMMARY\n  Sick animals: {len(df_h[df_h.status=='Sick'])}")
            lines.append("\n" + "="*60)
            report = "\n".join(lines)
            st.text_area("Report", report, height=400)
            st.download_button("📥 Download Report", report,
                               f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")

    with t2:
        modules = {
            "Animals":   st.session_state.animals,
            "Health Logs": st.session_state.health_logs,
            "Milk Logs":   st.session_state.milk_logs,
            "Feed Logs":   st.session_state.feed_logs,
            "Breeding":    st.session_state.breed_logs,
        }
        for name, data in modules.items():
            if data:
                df = pd.DataFrame(data)
                c1,c2 = st.columns([3,1])
                with c1: st.write(f"**{name}** — {len(df)} records")
                with c2:
                    st.download_button(f"📥 CSV", df.to_csv(index=False),
                                       f"{name.lower().replace(' ','_')}.csv",
                                       key=f"dl_{name}")
        for name, info in all_datasets().items():
            if info["loaded"]:
                d, _ = load_dataset(info["filename"])
                if d is not None:
                    c1,c2 = st.columns([3,1])
                    with c1: st.write(f"**{name}** (Kaggle) — {len(d)} rows")
                    with c2:
                        st.download_button("📥 CSV", d.to_csv(index=False),
                                           info["filename"], key=f"dl_ds_{name}")

# ─────────────────────────────────────────
# NAVIGATION JUMP HANDLER
# ─────────────────────────────────────────
if st.session_state.pending_nav:
    st.session_state["nav"] = st.session_state.pending_nav
    st.session_state.pending_nav = ""

# ─────────────────────────────────────────
# LOGIN GATE
# ─────────────────────────────────────────
if not st.session_state.logged_in:
    login_page()
    st.stop()

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center;padding:.5rem 0'>
        <img src='https://img.icons8.com/color/96/cow.png' width=70/>
        <h3 style='margin:.4rem 0 0'>Smart Farm ML</h3>
        <span style='color:#7f8c8d;font-size:13px'>Animal Husbandry AI</span>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    ds = all_datasets()
    loaded_n = sum(1 for d in ds.values() if d["loaded"])
    st.metric("Datasets", f"{loaded_n}/{len(ds)}")
    st.progress(loaded_n / len(ds))

    for name, info in ds.items():
        icon = "✅" if info["loaded"] else "❌"
        bg   = "#d4edda" if info["loaded"] else "#fdecea"
        fg   = "#155724" if info["loaded"] else "#611a15"
        st.markdown(f"<div style='background:{bg};color:{fg};border-radius:6px;"
                    f"padding:4px 8px;margin-bottom:4px;font-size:12px'>"
                    f"{icon} {name}</div>", unsafe_allow_html=True)

    st.markdown("---")

    with st.expander("📥 Upload / Replace Dataset"):
        slot = st.selectbox("Dataset slot", list(DATASET_MAP.keys()), key="upload_slot")
        up   = st.file_uploader("Upload CSV", type=["csv"], key="uploader")
        if up:
            os.makedirs("data", exist_ok=True)
            with open(f"data/{DATASET_MAP[slot]}", "wb") as f:
                f.write(up.read())
            st.success("Uploaded!"); load_dataset.clear(); st.rerun()

    a1,a2 = st.columns(2)
    with a1:
        if st.button("♻️ Cache", use_container_width=True):
            st.cache_data.clear(); st.cache_resource.clear()
            st.toast("Cache cleared", icon="✅"); st.rerun()
    with a2:
        if st.button("🔁 Reload", use_container_width=True):
            st.rerun()

    st.markdown("---")

    page = st.radio("Navigation", [
        "🏠 Home",
        "🐄 Animal Records",
        "🏥 Health Monitor",
        "🥛 Milk Production",
        "🌾 Feeding Management",
        "🐮 Breeding Management",
        "🦠 Disease Prediction",
        "🏥 Health Analysis",
        "📊 Data Explorer",
        "📈 Advanced Analytics",
        "📄 Reports",
    ], key="nav")

    st.markdown("---")
    st.caption(f"👤 {st.session_state.username}")
    if st.button("🚪 Logout", use_container_width=True):
        for k in ["logged_in","username"]:
            st.session_state[k] = False if k=="logged_in" else ""
        st.rerun()
    st.caption("🐄 Animal Husbandry ML System")

# ─────────────────────────────────────────
# PAGE ROUTING
# ─────────────────────────────────────────
PAGE_FN = {
    "🏠 Home":               page_home,
    "🐄 Animal Records":     page_animals,
    "🏥 Health Monitor":     page_health,
    "🥛 Milk Production":    page_milk,
    "🌾 Feeding Management": page_feeding,
    "🐮 Breeding Management":page_breeding,
    "🦠 Disease Prediction": page_disease,
    "🏥 Health Analysis":    page_health_ml,
    "📊 Data Explorer":      page_explorer,
    "📈 Advanced Analytics": page_analytics,
    "📄 Reports":            page_reports,
}
PAGE_FN.get(page, page_home)()

# Footer
st.markdown("---")
st.caption("🐄 Animal Husbandry ML System | Streamlit + Scikit-learn | © 2025")
