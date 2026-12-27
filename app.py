"""Weather pattern classification for Khanapur using K-Means.
Run:  streamlit run app.py
"""
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

API = "https://api.weatherapi.com/v1"
PLACE = "15.64,74.51"  # Khanapur, Belagavi district, Karnataka
CACHE = "khanapur_weather.csv"
FEATURES = ["temp_c", "humidity"]

st.set_page_config(page_title="Khanapur Weather Patterns", page_icon="🌦️", layout="wide")


def call_api(endpoint, key, **params):
    r = requests.get(f"{API}/{endpoint}.json",
                     params={"key": key, "q": PLACE, **params}, timeout=20)
    data = r.json()
    if "error" in data:
        raise RuntimeError(data["error"]["message"])
    r.raise_for_status()
    return data


@st.cache_data(ttl=1800, show_spinner="Fetching weather data...")
def fetch(key):
    """Return (hourly data, current weather, warning message)."""
    forecast = call_api("forecast", key, days=3)
    days = forecast["forecast"]["forecastday"]
    warning = None
    yesterday = datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=1)
    try:
        history = call_api("history", key, dt=yesterday.isoformat())
        days = history["forecast"]["forecastday"] + days
    except (RuntimeError, requests.RequestException):
        warning = "History was not available, so only forecast data is used."

    now = forecast["location"]["localtime_epoch"]
    rows = [{"time": h["time"], "temp_c": h["temp_c"], "humidity": h["humidity"],
             "source": "past" if h["time_epoch"] <= now else "forecast"}
            for d in days for h in d["hour"]]
    return pd.DataFrame(rows), forecast["current"], warning


def save_past(df):
    """Keep past hours in a CSV so the dataset grows each day you run the app."""
    past = df[df.source == "past"]
    if os.path.exists(CACHE):
        past = pd.concat([pd.read_csv(CACHE), past])
    past = past.drop_duplicates("time", keep="last").sort_values("time")
    past.to_csv(CACHE, index=False)
    return past


def describe(temp, hum):
    t = "Hot" if temp >= 32 else "Warm" if temp >= 25 else "Mild" if temp >= 18 else "Cool"
    h = "Humid" if hum >= 70 else "Moderate" if hum >= 40 else "Dry"
    return f"{t} and {h}"


st.title("🌦️ Khanapur weather pattern classification")
st.caption("K-Means clustering on hourly temperature and humidity, data from WeatherAPI.com")

try:
    default_key = st.secrets.get("WEATHERAPI_KEY", "")
except FileNotFoundError:
    default_key = ""
key = st.sidebar.text_input("WeatherAPI key", value=default_key, type="password",
                            help="Copy it from https://www.weatherapi.com/my/")
k = st.sidebar.slider("Number of clusters (K)", 2, 6, 3)
use_forecast = st.sidebar.checkbox("Include forecast hours", value=True)

if not key:
    st.info("Enter your WeatherAPI key in the sidebar to begin.")
    st.stop()

try:
    live, current, warning = fetch(key.strip())
except (RuntimeError, requests.RequestException, ValueError) as e:
    # request errors can contain the URL with the key, so hide it
    st.error(f"Could not fetch data: {str(e).replace(key.strip(), '***')}")
    st.stop()

if warning:
    st.warning(warning)

past = save_past(live)
df = past
if use_forecast:
    df = pd.concat([past, live[live.source == "forecast"]])
df = df.drop_duplicates("time").dropna(subset=FEATURES).reset_index(drop=True)

if len(df) < 10:
    st.error("Not enough data. Tick 'Include forecast hours'.")
    st.stop()

# ---- K-Means ----
scaler = StandardScaler()
X = scaler.fit_transform(df[FEATURES])
model = KMeans(n_clusters=k, n_init=10, random_state=42)
df["cluster"] = model.fit_predict(X)

centres = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
names = [describe(r.temp_c, r.humidity) for r in centres.itertuples()]
names = [f"{n} (group {i + 1})" if names.count(n) > 1 else n for i, n in enumerate(names)]
df["pattern"] = df.cluster.map(dict(enumerate(names)))

# ---- Current weather ----
now_x = pd.DataFrame([[current["temp_c"], current["humidity"]]], columns=FEATURES)
now_cluster = model.predict(scaler.transform(now_x))[0]
c1, c2, c3 = st.columns(3)
c1.metric("Temperature now", f"{current['temp_c']} °C")
c2.metric("Humidity now", f"{current['humidity']} %")
c3.metric("Current pattern", names[now_cluster])

# ---- Results ----
st.subheader("Clusters")
st.scatter_chart(df, x="temp_c", y="humidity", color="pattern",
                 x_label="Temperature (°C)", y_label="Humidity (%)")

summary = centres.round(1)
summary.insert(0, "pattern", names)
summary["hours"] = [int((df.cluster == i).sum()) for i in range(k)]
st.dataframe(summary, hide_index=True)

st.subheader("Temperature and humidity over time")
st.line_chart(df.sort_values("time").set_index("time")[FEATURES])

st.subheader("Choosing K")
scores = []
for n in range(2, 7):
    m = KMeans(n_clusters=n, n_init=10, random_state=42).fit(X)
    scores.append({"K": n, "Inertia": m.inertia_,
                   "Silhouette": silhouette_score(X, m.labels_)})
scores = pd.DataFrame(scores).set_index("K")
left, right = st.columns(2)
left.write("Elbow method (look for the bend)")
left.line_chart(scores["Inertia"])
right.write("Silhouette score (higher is better)")
right.line_chart(scores["Silhouette"])

with st.expander("Data"):
    st.dataframe(df, hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False),
                       "khanapur_clusters.csv", "text/csv")