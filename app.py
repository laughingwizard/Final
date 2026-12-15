import pandas as pd
from sklearn.neural_network import MLPRegressor
import streamlit as st

st.title("You are DYING to get a houseplant!")

@st.cache_resource
def load_and_train():
    url = "https://huggingface.co/datasets/Ichlibitiche/floradb-houseplants-care-sample/resolve/main/floradb_sample.csv"
    df = pd.read_csv(url).dropna(how="all")

    # 1. Window direction / Light
    light_map = {
        "Low": [0.1],
        "Medium": [0.4, 0.7],
        "Indirect": [0.4, 0.7],
        "Bright": [1.0],
        "Direct": [1.0],
    }

    def match_light(val):
        matches = [v for k, vals in light_map.items() if k.lower() in str(val).lower() for v in vals]
        return sorted(set(matches)) if matches else [0.4]

    df["light"] = df["light_requirement_level"].apply(match_light)

    # Humidity
    hum_pct = pd.to_numeric(df["ideal_humidity_percent"], errors = "coerce").fillna(50)
    df["humid"] = 0.0
    df.loc[hum_pct > 50, "humid"] = 1.0

    # Expertise
    water = pd.to_numeric(df["watering_frequency_days"], errors="coerce").fillna(7)
    df["diff"] = 0.5
    df.loc[water < 7, "diff"] = 1.0   # Expert
    df.loc[water >= 10, "diff"] = 0.0  # Beginner

    # Toxicity
    df["pet_safe"] = (df["is_toxic_to_dogs"] == 0) & (df["is_toxic_to_cats"] == 0)

    # Neural Network Training
    u = pd.MultiIndex.from_product(
        [[0.1, 0.4, 0.7, 1.0], [0.0, 1.0], [0.0, 0.5, 1.0]], names = ["ul", "uh", "ue"]
    ).to_frame(index = False)
    p = pd.MultiIndex.from_product(
        [[0.1, 0.4, 0.7, 1.0], [0.0, 1.0], [0.0, 0.5, 1.0]], names = ["pl", "ph", "pe"]
    ).to_frame(index = False)
    grid = u.merge(p, how = "cross")

    penalty = (
        (grid["ul"] - grid["pl"]).abs() * 2.0
        + (grid["uh"] - grid["ph"]).abs() * 2.0
        + (grid["ue"] - grid["pe"]).abs() * 2.0
    )
    y = (1.0 - penalty / 6.0).clip(lower=0.0)

    nn = MLPRegressor(hidden_layer_sizes = (16, 8), solver = "lbfgs", max_iter = 1000, random_state = 42).fit(grid, y)
    return df[["common_name", "light", "humid", "diff", "pet_safe"]].drop_duplicates(subset = ["common_name"]), nn

plants_df, nn = load_and_train()

# User Inputs
window = st.selectbox("Where does the intended window face?", ["North", "East", "South", "West"])
climate = st.selectbox("How humid is it inside of the room?", ["Humid", "Dry"])
experience = st.selectbox("What is your experience level?", ["Beginner", "Intermediate", "Expert"])
has_pets = st.checkbox("🐾 I have pets (show non-toxic plants only)")

if st.button("Give me options!"):
    u_l = {"North": 0.1, "East": 0.4, "West": 0.7, "South": 1.0}[window]
    u_h = {"Dry": 0.0, "Humid": 1.0}[climate]
    u_e = {"Beginner": 0.0, "Intermediate": 0.5, "Expert": 1.0}[experience]

    pool = plants_df[plants_df["pet_safe"]].copy() if has_pets else plants_df.copy()

    pool["best_light"] = pool["light"].apply(
        lambda allowed: u_l if u_l in allowed else min(allowed, key = lambda x: abs(x - u_l))
    )

    X_pred = pd.DataFrame({
        "ul": u_l,
        "uh": u_h,
        "ue": u_e,
        "pl": pool["best_light"],
        "ph": pool["humid"],
        "pe": pool["diff"],
    })
    pool["score"] = nn.predict(X_pred)
    pool["rounded_score"] = pool["score"].round(2)

    top_10 = (
        pool.sample(frac = 1)
        .sort_values("rounded_score", ascending = False, kind = "mergesort")
        .head(10)
    )

    st.subheader("There you go:")
    for row in top_10.itertuples():
        mismatches = []
        if row.best_light != u_l:
            light_labels = {0.1: "North", 0.4: "East", 0.7: "West", 1.0: "South"}
            mismatches.append(f"{light_labels[row.best_light]}")
        if row.humid != u_h:
            humid_labels = {0.0: "Dry", 1.0: "Humid"}
            mismatches.append(f"{humid_labels[row.humid]}")
        if row.diff > u_e:
            diff_labels = {0.0: "Beginner", 0.5: "Intermediate", 1.0: "Expert"}
            mismatches.append(f"{diff_labels[row.diff]}")

        note = f" ⚠️ {' ⚠️ '.join(mismatches)}" if mismatches else ""
        pet_badge = " 🐾" if row.pet_safe else ""
        pct = min(max(row.score, 0), 1)
        st.write(f"🌿 **{row.common_name}**{pet_badge} {note}")
