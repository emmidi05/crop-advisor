# app.py - AI Crop Advisory Platform (dashboard style)
# Live weather, crop recommendation, soil health bars, suitability score,
# explanations and fertilizer advice.

import streamlit as st
import pandas as pd
import joblib
import requests
import urllib3
import altair as alt

st.set_page_config(page_title="AI Crop Advisor", page_icon="🌱", layout="wide")

# ---------- Look and feel ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(180deg, #E8F4E1 0%, #F8FBF5 100%); }
.block-container { padding-top: 1.5rem; max-width: 1150px; }
#MainMenu, footer { visibility: hidden; }

.hero {
    background: linear-gradient(135deg, #1B5E20 0%, #4CAF50 100%);
    border-radius: 22px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;
    box-shadow: 0 8px 22px rgba(27, 94, 32, 0.25);
}
.hero h1 { color: white; margin: 0; padding: 0; font-size: 2rem; }
.hero p { color: #E8F5E9; margin: 0.3rem 0 0 0; }
.pill {
    display: inline-block; background: rgba(255,255,255,0.2); color: white;
    padding: 0.2rem 0.8rem; border-radius: 999px; font-size: 0.85rem; margin-top: 0.6rem;
}

.card {
    background: white; border-radius: 18px; padding: 1rem 1.2rem;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06); margin-bottom: 1rem;
}
.card h3 { margin: 0 0 0.6rem 0; font-size: 1.05rem; color: #1B5E20; }
.stat-label { color: #6B7F6B; font-size: 0.85rem; }
.stat-value { color: #1B5E20; font-size: 1.7rem; font-weight: 700; line-height: 1.2; }
.stat-sub { color: #8AA08A; font-size: 0.8rem; }

.crop-card {
    background: linear-gradient(135deg, #2E7D32 0%, #66BB6A 100%);
    border-radius: 20px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;
    display: flex; align-items: center; gap: 1.2rem;
    box-shadow: 0 8px 20px rgba(46, 125, 50, 0.3);
}
.crop-emoji { font-size: 3.6rem; }
.crop-sub { color: #E8F5E9; font-size: 0.9rem; }
.crop-name { color: white; font-size: 2.2rem; font-weight: 700; line-height: 1.1; }
.crop-conf { color: #E8F5E9; font-size: 0.95rem; }

.bar-row { display: flex; align-items: center; gap: 0.7rem; margin: 0.55rem 0; }
.bar-label { width: 70px; font-weight: 600; color: #37503A; font-size: 0.9rem; }
.bar-track { flex: 1; height: 12px; background: #E8F0E5; border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.bar-value { width: 90px; text-align: right; font-size: 0.85rem; color: #37503A; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Model and constants ----------
model = joblib.load("crop_model.pkl")

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
NAMES = {
    "N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
    "temperature": "Temperature", "humidity": "Humidity",
    "ph": "Soil pH", "rainfall": "Rainfall",
}
UNITS = {"N": "", "P": "", "K": "", "temperature": " °C",
         "humidity": " %", "ph": "", "rainfall": " mm"}

CROP_EMOJI = {
    "rice": "🌾", "maize": "🌽", "banana": "🍌", "mango": "🥭", "grapes": "🍇",
    "watermelon": "🍉", "muskmelon": "🍈", "apple": "🍎", "orange": "🍊",
    "papaya": "🍈", "coconut": "🥥", "coffee": "☕", "cotton": "🌿",
    "jute": "🌿", "pomegranate": "🍎", "lentil": "🫘", "chickpea": "🫘",
    "kidneybeans": "🫘", "pigeonpeas": "🫘", "mothbeans": "🫘",
    "mungbean": "🫘", "blackgram": "🫘",
}

ADVICE = {
    "N": {
        "low": "Nitrogen is low. Add urea, compost or farmyard manure.",
        "high": "Nitrogen is high. Skip nitrogen fertilizer this season to avoid waste.",
    },
    "P": {
        "low": "Phosphorus is low. Add single super phosphate (SSP) or DAP.",
        "high": "Phosphorus is high. Skip phosphate fertilizer this season.",
    },
    "K": {
        "low": "Potassium is low. Add muriate of potash (MOP) or compost.",
        "high": "Potassium is high. No potash is needed this season.",
    },
    "ph": {
        "low": "Soil is more acidic than this crop prefers. Apply agricultural lime and organic matter.",
        "high": "Soil is more alkaline than this crop prefers. Add gypsum or compost to bring pH down.",
    },
}


def fmt(feature, value):
    return f"{value:.1f}" if feature == "ph" else f"{value:.0f}"


@st.cache_data
def load_crop_ranges():
    """Typical range (10th to 90th percentile) of each value for every crop."""
    df = pd.read_csv("Crop_recommendation.csv")
    low = df.groupby("label")[FEATURES].quantile(0.10)
    high = df.groupby("label")[FEATURES].quantile(0.90)
    return low, high


# ---------- Weather helpers ----------
def fetch_json(url, params):
    """Download JSON from a web API (retries without SSL check on strict networks)."""
    try:
        response = requests.get(url, params=params, timeout=10)
    except requests.exceptions.SSLError:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        response = requests.get(url, params=params, timeout=10, verify=False)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=600)
def get_weather(city):
    """Current weather and a 3-day forecast for a city (None if not found)."""
    geo = fetch_json(GEO_URL, {"name": city, "count": 1})
    if not geo.get("results"):
        return None
    place = geo["results"][0]

    data = fetch_json(
        FORECAST_URL,
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m",
            "daily": "temperature_2m_max,precipitation_sum,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 3,
        },
    )
    daily = data["daily"]
    forecast = pd.DataFrame(
        {
            "Date": daily["time"],
            "Max Temp (°C)": daily["temperature_2m_max"],
            "Rain (mm)": daily["precipitation_sum"],
            "Rain chance (%)": daily["precipitation_probability_max"],
        }
    )
    name_parts = [place.get("name"), place.get("admin1"), place.get("country")]
    return {
        "place": ", ".join(p for p in name_parts if p),
        "temperature": data["current"]["temperature_2m"],
        "humidity": data["current"]["relative_humidity_2m"],
        "forecast": forecast,
    }


def irrigation_advice(weather):
    forecast = weather["forecast"]
    max_chance = forecast["Rain chance (%)"].fillna(0).max()
    total_rain = forecast["Rain (mm)"].fillna(0).sum()
    max_temp = forecast["Max Temp (°C)"].max()

    advice = []
    if max_chance >= 60 or total_rain >= 10:
        advice.append(("warning", "🌧️ Rain expected in the next 3 days. Delay irrigation and "
                                  "fertilizer spraying, and keep field drainage clear."))
    if max_temp >= 38:
        advice.append(("warning", "🔥 Heat alert. Irrigate early morning or evening and "
                                  "use mulch to reduce water loss."))
    if not advice:
        if total_rain < 1 and weather["humidity"] < 50:
            advice.append(("info", "☀️ Dry spell ahead. Plan regular irrigation for your crop."))
        else:
            advice.append(("success", "✅ Weather looks normal. Continue your usual irrigation schedule."))
    return advice


# ---------- HTML helpers ----------
def stat_card(icon, label, value, sub=""):
    return (
        f'<div class="card"><div class="stat-label">{icon} {label}</div>'
        f'<div class="stat-value">{value}</div><div class="stat-sub">{sub}</div></div>'
    )


def nutrient_bar(label, value, max_value, status):
    width = min(value / max_value * 100, 100)
    color = {"ok": "#43A047", "low": "#FB8C00", "high": "#E53935"}[status]
    text = {"ok": "Good", "low": "Low", "high": "High"}[status]
    return (
        f'<div class="bar-row"><div class="bar-label">{label}</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{width:.0f}%;background:{color}"></div></div>'
        f'<div class="bar-value">{value} <b style="color:{color}">{text}</b></div></div>'
    )


# ---------- Sidebar: farm inputs ----------
with st.sidebar:
    st.markdown("### 🌱 Farm Inputs")
    city = st.text_input("📍 City / village", value="Chennai")

weather, weather_error = None, None
try:
    weather = get_weather(city.strip())
    if weather is None:
        weather_error = "City not found. Try a nearby town or check the spelling."
except Exception:
    weather_error = "Could not fetch the weather. Check your internet connection."

with st.sidebar:
    st.markdown("**Soil nutrients**")
    N = st.slider("Nitrogen (N)", 0, 140, 90)
    P = st.slider("Phosphorus (P)", 5, 145, 42)
    K = st.slider("Potassium (K)", 5, 205, 43)
    ph = st.slider("Soil pH", 3.5, 9.9, 6.5, 0.1)

    st.markdown("**Climate**")
    rainfall = st.slider("Rainfall (mm)", 20, 300, 203)

    use_live = st.checkbox("Use live temperature and humidity", value=weather is not None,
                           disabled=weather is None)
    if use_live and weather:
        temperature = float(min(max(weather["temperature"], 8.0), 44.0))
        humidity = float(min(max(weather["humidity"], 14.0), 100.0))
        st.caption(f"Using live values: {temperature:.1f} °C, {humidity:.0f} % humidity")
    else:
        temperature = st.slider("Temperature (°C)", 8.0, 44.0, 25.0, 0.5)
        humidity = st.slider("Humidity (%)", 14.0, 100.0, 70.0, 1.0)

# ---------- Prediction ----------
values = {"N": N, "P": P, "K": K, "temperature": temperature,
          "humidity": humidity, "ph": ph, "rainfall": rainfall}
farm = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)

best_crop = model.predict(farm)[0]
probabilities = model.predict_proba(farm)[0]
top3 = sorted(zip(model.classes_, probabilities), key=lambda x: x[1], reverse=True)[:3]

try:
    low, high = load_crop_ranges()
except FileNotFoundError:
    low, high = None, None


def status_of(feature):
    if low is None:
        return "ok"
    v = values[feature]
    if v < low.loc[best_crop, feature]:
        return "low"
    if v > high.loc[best_crop, feature]:
        return "high"
    return "ok"


statuses = {f: status_of(f) for f in FEATURES}
score = round(sum(1 for s in statuses.values() if s == "ok") / len(FEATURES) * 100)

# ---------- Header ----------
place_text = f"📍 {weather['place']}" if weather else "📍 Location not set"
st.markdown(
    f"""
<div class="hero">
<h1>🌱 AI Crop Advisory Platform</h1>
<p>Smart crop recommendations and live weather advice for every farm.</p>
<span class="pill">{place_text}</span>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- Weather stat cards ----------
if weather_error:
    st.warning(weather_error)

if weather:
    forecast = weather["forecast"]
    rain_chance = int(forecast["Rain chance (%)"].fillna(0).max())
    total_rain = float(forecast["Rain (mm)"].fillna(0).sum())
    max_temp = float(forecast["Max Temp (°C)"].max())

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(stat_card("🌡️", "Temperature", f"{weather['temperature']}°C", "right now"),
                unsafe_allow_html=True)
    c2.markdown(stat_card("💧", "Humidity", f"{weather['humidity']}%", "right now"),
                unsafe_allow_html=True)
    c3.markdown(stat_card("🌧️", "Rain chance", f"{rain_chance}%", "next 3 days (max)"),
                unsafe_allow_html=True)
    c4.markdown(stat_card("☔", "Expected rain", f"{total_rain:.1f} mm", f"max temp {max_temp:.0f}°C"),
                unsafe_allow_html=True)

# ---------- Main dashboard ----------
left, right = st.columns([3, 2])

with left:
    emoji = CROP_EMOJI.get(best_crop, "🌱")
    best_prob = top3[0][1] * 100
    st.markdown(
        f"""
<div class="crop-card">
<div class="crop-emoji">{emoji}</div>
<div>
<div class="crop-sub">Best crop for your farm</div>
<div class="crop-name">{best_crop.upper()}</div>
<div class="crop-conf">{best_prob:.0f}% model confidence</div>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="card"><h3>📊 Top 3 crop suggestions</h3></div>', unsafe_allow_html=True)
    chart_df = pd.DataFrame(
        {"Crop": [c.capitalize() for c, _ in top3],
         "Match (%)": [round(p * 100, 1) for _, p in top3]}
    )
    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=8, color="#43A047", size=28)
        .encode(
            x=alt.X("Match (%):Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Crop:N", sort="-x", title=None),
            tooltip=["Crop", "Match (%)"],
        )
        .properties(width="container", height=140)
    )
    st.altair_chart(bars)

with right:
    st.markdown('<div class="card"><h3>🎯 Farm suitability score</h3></div>', unsafe_allow_html=True)
    ring_df = pd.DataFrame({"part": ["Suitable", "Gap"], "value": [score, 100 - score]})
    ring = (
        alt.Chart(ring_df)
        .mark_arc(innerRadius=60, outerRadius=85)
        .encode(
            theta="value:Q",
            color=alt.Color(
                "part:N",
                scale=alt.Scale(domain=["Suitable", "Gap"], range=["#2E7D32", "#DCEDC8"]),
                legend=None,
            ),
        )
    )
    label = (
        alt.Chart(pd.DataFrame({"t": [f"{score}%"]}))
        .mark_text(size=30, fontWeight="bold", color="#1B5E20")
        .encode(text="t:N")
    )
    st.altair_chart((ring + label).properties(width="container", height=210))
    st.caption(f"Share of your 7 inputs that fit {best_crop} well.")

    bars_html = '<div class="card"><h3>🧪 Soil health</h3>'
    bars_html += nutrient_bar("N", N, 140, statuses["N"])
    bars_html += nutrient_bar("P", P, 145, statuses["P"])
    bars_html += nutrient_bar("K", K, 205, statuses["K"])
    bars_html += nutrient_bar("pH", ph, 10, statuses["ph"])
    bars_html += "</div>"
    st.markdown(bars_html, unsafe_allow_html=True)

# ---------- Explanation and advice ----------
tab1, tab2, tab3 = st.tabs(["🔍 Why this crop?", "🧴 Fertilizer & soil advice", "🌦️ Weather advisory"])

with tab1:
    if low is None:
        st.info("Add Crop_recommendation.csv next to app.py to see explanations.")
    else:
        for f in FEATURES:
            lo, hi, v = low.loc[best_crop, f], high.loc[best_crop, f], values[f]
            rng = f"{fmt(f, lo)} to {fmt(f, hi)}{UNITS[f]}"
            if statuses[f] == "low":
                st.write(f"⬇️ **{NAMES[f]}**: {fmt(f, v)}{UNITS[f]} is below the usual range for "
                         f"{best_crop} ({rng})")
            elif statuses[f] == "high":
                st.write(f"⬆️ **{NAMES[f]}**: {fmt(f, v)}{UNITS[f]} is above the usual range for "
                         f"{best_crop} ({rng})")
            else:
                st.write(f"✅ **{NAMES[f]}**: {fmt(f, v)}{UNITS[f]} suits {best_crop} (usual range {rng})")

with tab2:
    tips = [ADVICE[f][s] for f, s in statuses.items() if f in ADVICE and s != "ok"]
    for tip in tips:
        st.warning(tip)
    if statuses["rainfall"] == "low":
        st.info("💧 Rainfall is lower than usual for this crop. Plan extra irrigation.")
    if statuses["rainfall"] == "high":
        st.info("💧 Rainfall is higher than usual for this crop. Keep drainage clear.")
    if not tips:
        st.success("Your soil nutrients and pH are well suited for this crop.")
    st.caption("General guidance based on typical crop requirements. "
               "Confirm with a soil test or your local agriculture officer.")

with tab3:
    if weather:
        for kind, message in irrigation_advice(weather):
            if kind == "warning":
                st.warning(message)
            elif kind == "success":
                st.success(message)
            else:
                st.info(message)
        st.write("**3-day forecast**")
        st.table(weather["forecast"].set_index("Date"))
    else:
        st.info("Enter a valid city in the sidebar to see the weather advisory.")
