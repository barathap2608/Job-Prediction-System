import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
data = pd.read_csv("HR_Job_Placement_Dataset.csv")
df = pd.DataFrame(data)
df["ssc_percentage"].fillna(df["ssc_percentage"].mean(), inplace = True)
df["hsc_percentage"].fillna(df["hsc_percentage"].mean(), inplace = True)
df["career_switch_willingness"].fillna("Not Willing", inplace = True)
df["relevant_experience"].fillna("Relevant", inplace = True)
df["job_role_match"].fillna("Matched", inplace = True)
df['notice_period_days'].fillna(df['notice_period_days'].mode()[0], inplace=True)
df["layoff_history"].fillna("yes", inplace = True)
df['employment_gap_months'].fillna(df['employment_gap_months'].mode()[0], inplace=True)
df["relocation_willingness"].fillna("Not Willing", inplace = True)
df.drop_duplicates(keep='last', inplace=True)
le = LabelEncoder()
for col in df.select_dtypes(include=['object', 'category']).columns:
    df[col] = le.fit_transform(df[col].astype(str))
encoded_cols = [col for col in df.select_dtypes(include=np.number).columns 
                if df[col].nunique() <= 10]  # adjust threshold as needed
true_numerical_cols = [col for col in df.select_dtypes(include=np.number).columns 
                       if col not in encoded_cols]
for col in true_numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)
scaler = StandardScaler()
df[true_numerical_cols] = scaler.fit_transform(df[true_numerical_cols])
def categorize_experience(years):
    if years == 0:
        return 'Fresher'
    elif years <= 3:
        return 'Junior'
    else:
        return 'Senior'
df['experience_category'] = df['years_of_experience'].apply(categorize_experience)
def academic_band(row):
    avg = (row['ssc_percentage'] + row['hsc_percentage'] + row['degree_percentage']) / 3
    if avg >= 75:
        return 'High'
    elif avg >= 55:
        return 'Medium'
    else:
        return 'Low'
df['academic_performance_band'] = df.apply(academic_band, axis=1)
def skills_match_level(percentage):
    if percentage >= 75:
        return 'High'
    elif percentage >= 50:
        return 'Medium'
    else:
        return 'Low'
df['skills_match_level'] = df['skills_match_percentage'].apply(skills_match_level)
def interview_performance(row):
    avg_score = (row['technical_score'] + row['aptitude_score'] + row['communication_score']) / 3
    if avg_score >= 75:
        return 'Excellent'
    elif avg_score >= 55:
        return 'Good'
    elif avg_score >= 40:
        return 'Average'
    else:
        return 'Poor'
df['interview_performance_category'] = df.apply(interview_performance, axis=1)
def placement_probability(row):
    score = 0
    academic_avg = (row['ssc_percentage'] + row['hsc_percentage'] + row['degree_percentage']) / 3
    score += (academic_avg / 100) * 20
    interview_avg = (row['technical_score'] + row['aptitude_score'] + row['communication_score']) / 3
    score += (interview_avg / 100) * 25
    score += (row['skills_match_percentage'] / 100) * 20
    score += min(row['certifications_count'] * 2, 10)
    score += 10 if row['internship_experience'] == 'yes' else 0
    score += 5 if row['job_role_match'] == 'Matched' else 0
    score += 5 if row['relevant_experience'] == 'Relevant' else 0
    score -= min(row['employment_gap_months'] * 0.5, 5)
    score -= 3 if row['layoff_history'] == 'yes' else 0
    return round(np.clip(score, 0, 100), 2)
df['placement_probability_score'] = df.apply(placement_probability, axis=1)
df['placement_probability_score'] = df['placement_probability_score'].clip(0, 1)
new_categorical_cols = ['experience_category', 'academic_performance_band',
                        'skills_match_level', 'interview_performance_category']
for col in new_categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))
X = df.drop(columns=['status'])
Y = df['status']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)
st.title("Job Prediction System")
st.divider()
st.header("Academic Scores vs Placement Outcome")
if st.button("Click to View", key="academic_plot_btn"):
    df["ssc_band"]    = pd.cut(df["ssc_percentage"],    bins=[0,40,55,70,85,100],
                               labels=["0-40","40-55","55-70","70-85","85-100"])
    df["hsc_band"]    = pd.cut(df["hsc_percentage"],    bins=[0,40,55,70,85,100],
                               labels=["0-40","40-55","55-70","70-85","85-100"])
    df["degree_band"] = pd.cut(df["degree_percentage"], bins=[0,40,55,70,85,100],
                               labels=["0-40","40-55","55-70","70-85","85-100"])
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    band_pairs = [
        ("ssc_band",    "SSC Percentage"),
        ("hsc_band",    "HSC Percentage"),
        ("degree_band", "Degree Percentage"),
    ]
    for ax, (band_col, title) in zip(axes, band_pairs):
        ct     = pd.crosstab(df[band_col], df["status"])
        labels = ct.index.tolist()
        x      = np.arange(len(labels))
        width  = 0.35
        col_names = ct.columns.tolist()
        bars1 = ax.bar(x - width/2, ct[col_names[0]], width,
                       label="Placed",     color="steelblue", edgecolor="white")
        bars2 = ax.bar(x + width/2, ct[col_names[1]], width,
                       label="Not Placed", color="tomato",    edgecolor="white")
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(int(bar.get_height())), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(int(bar.get_height())), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")
        ax.set_title(title,          fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Score Range", fontsize=12)
        ax.set_ylabel("Count",       fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels,   fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle("Academic Scores vs Placement Outcome",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
st.divider()
st.header("Skills Match vs Interview Performance")
if st.button("Click to View", key="skills_plot_btn"):
    df["skills_band"] = pd.cut(df["skills_match_percentage"], bins=[0,25,50,75,100],
                                labels=["0-25","25-50","50-75","75-100"])
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    score_pairs = [
        ("technical_score",     "Technical Score"),
        ("aptitude_score",      "Aptitude Score"),
        ("communication_score", "Communication Score"),
    ]
    for ax, (score_col, title) in zip(axes, score_pairs):
        df["score_band"] = pd.cut(df[score_col], bins=[0,25,50,75,100],
                                  labels=["0-25","25-50","50-75","75-100"])
        ct     = pd.crosstab(df["skills_band"], df["score_band"])
        labels = ct.index.tolist()
        x      = np.arange(len(labels))
        width  = 0.2
        for i, (col, color) in enumerate(zip(ct.columns,
                                             ["steelblue","tomato","seagreen","darkorange"])):
            bars = ax.bar(x + i * width, ct[col], width,
                          label=str(col), color=color, edgecolor="white")
            for bar in bars:
                if bar.get_height() > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                            str(int(bar.get_height())), ha="center", va="bottom",
                            fontsize=9, fontweight="bold")
        ax.set_title(title,                      fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Skills Match Range",      fontsize=12)
        ax.set_ylabel("Count",                   fontsize=12)
        ax.set_xticks(x + width)
        ax.set_xticklabels(labels,               fontsize=11)
        ax.legend(title="Interview Score Range", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Skills Match vs Interview Performance",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
st.divider()
st.header("Certification Impact on Job Acceptance")
if st.button("Click to View", key="cert_plot_btn"):
    df["cert_band"] = pd.cut(df["certifications_count"], bins=[-1, 0, 2, 4, 6, 100],
                              labels=["0", "1-2", "3-4", "5-6", "7+"])
    ct     = pd.crosstab(df["cert_band"], df["status"])
    labels = ct.index.tolist()
    x      = np.arange(len(labels))
    width  = 0.35
    col_names = ct.columns.tolist()
    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x - width/2, ct[col_names[0]], width,
                   label="Placed",     color="steelblue", edgecolor="white")
    bars2 = ax.bar(x + width/2, ct[col_names[1]], width,
                   label="Not Placed", color="tomato",    edgecolor="white")
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_title("Certification Impact on Job Acceptance",
                 fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Number of Certifications", fontsize=13)
    ax.set_ylabel("Count",                    fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels,                fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
st.divider()
st.header("Acceptance Rate by Company Tier")
if st.button("Click to View", key="tier_plot_btn"):
    ct     = pd.crosstab(df["company_tier"], df["status"])
    labels = ct.index.tolist()
    x      = np.arange(len(labels))
    width  = 0.35
    col_names = ct.columns.tolist()
    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x - width/2, ct[col_names[0]], width,
                   label="Placed",     color="steelblue", edgecolor="white")
    bars2 = ax.bar(x + width/2, ct[col_names[1]], width,
                   label="Not Placed", color="tomato",    edgecolor="white")
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_title("Acceptance Rate by Company Tier",
                 fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Company Tier", fontsize=13)
    ax.set_ylabel("Count",        fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels,    fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
st.divider()
st.header("Experience vs Placement Success")
if st.button("Click to View", key="experience_plot_btn"):
    df["experience_band"] = pd.cut(df["years_of_experience"], bins=[-1, 0, 2, 5, 8, 100],
                                    labels=["0", "1-2", "3-5", "6-8", "9+"])
    ct     = pd.crosstab(df["experience_band"], df["status"])
    labels = ct.index.tolist()
    x      = np.arange(len(labels))
    width  = 0.35
    col_names = ct.columns.tolist()
    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x - width/2, ct[col_names[0]], width,
                   label="Placed",     color="steelblue", edgecolor="white")
    bars2 = ax.bar(x + width/2, ct[col_names[1]], width,
                   label="Not Placed", color="tomato",    edgecolor="white")
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.set_title("Experience vs Placement Success",
                 fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Years of Experience", fontsize=13)
    ax.set_ylabel("Count",               fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels,           fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
st.divider()
st.header("Interview Score vs Placement Probability")
if st.button("Click to View", key="interview_plot_btn"):
    df["technical_band"]     = pd.cut(df["technical_score"],     bins=[0,25,50,75,100],
                                       labels=["0-25","25-50","50-75","75-100"])
    df["aptitude_band"]      = pd.cut(df["aptitude_score"],      bins=[0,25,50,75,100],
                                       labels=["0-25","25-50","50-75","75-100"])
    df["communication_band"] = pd.cut(df["communication_score"], bins=[0,25,50,75,100],
                                       labels=["0-25","25-50","50-75","75-100"])
    df["probability_band"]   = pd.cut(df["placement_probability_score"], bins=[0,0.25,0.50,0.75,1.0],
                                       labels=["0-0.25","0.25-0.50","0.50-0.75","0.75-1.0"])
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    score_pairs = [
        ("technical_band",     "Technical Score"),
        ("aptitude_band",      "Aptitude Score"),
        ("communication_band", "Communication Score"),
    ]
    for ax, (score_col, title) in zip(axes, score_pairs):
        ct     = pd.crosstab(df[score_col], df["probability_band"])
        labels = ct.index.tolist()
        x      = np.arange(len(labels))
        width  = 0.2
        for i, (col, color) in enumerate(zip(ct.columns,
                                             ["steelblue","tomato","seagreen","darkorange"])):
            bars = ax.bar(x + i * width, ct[col], width,
                          label=str(col), color=color, edgecolor="white")
            for bar in bars:
                if bar.get_height() > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                            str(int(bar.get_height())), ha="center", va="bottom",
                            fontsize=9, fontweight="bold")
        ax.set_title(title,                          fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Interview Score Range",        fontsize=12)
        ax.set_ylabel("Count",                        fontsize=12)
        ax.set_xticks(x + width)
        ax.set_xticklabels(labels,                    fontsize=11)
        ax.legend(title="Placement Probability Range", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle("Interview Score vs Placement Probability",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
st.divider()
st.header("Employability Test Score Analysis")
if st.button("Click to View", key="employability_plot_btn"):
    df["technical_band"]     = pd.cut(df["technical_score"],     bins=[0,25,50,75,100],
                                       labels=["0-25","25-50","50-75","75-100"])
    df["aptitude_band"]      = pd.cut(df["aptitude_score"],      bins=[0,25,50,75,100],
                                       labels=["0-25","25-50","50-75","75-100"])
    df["communication_band"] = pd.cut(df["communication_score"], bins=[0,25,50,75,100],
                                       labels=["0-25","25-50","50-75","75-100"])
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    score_pairs = [
        ("technical_band",     "Technical Score"),
        ("aptitude_band",      "Aptitude Score"),
        ("communication_band", "Communication Score"),
    ]
    for ax, (band_col, title) in zip(axes, score_pairs):
        ct     = pd.crosstab(df[band_col], df["status"])
        labels = ct.index.tolist()
        x      = np.arange(len(labels))
        width  = 0.35
        col_names = ct.columns.tolist()
        bars1 = ax.bar(x - width/2, ct[col_names[0]], width,
                       label="Placed",     color="steelblue", edgecolor="white")
        bars2 = ax.bar(x + width/2, ct[col_names[1]], width,
                       label="Not Placed", color="tomato",    edgecolor="white")
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(int(bar.get_height())), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(int(bar.get_height())), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")
        ax.set_title(title,          fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Score Range", fontsize=12)
        ax.set_ylabel("Count",       fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels,   fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle("Employability Test Score Analysis",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
st.divider()
st.header("Total Candidates")
if st.button("Click to View", key="total_candidates_btn"):
    st.metric("Total Candidates", len(df))
st.divider()
st.header("Placement Rate (%)")
if st.button("Click to View", key="placement_rate_btn"):
    placement_rate = (df["status"].value_counts().get(1, 0) / len(df)) * 100
    st.metric("Placement Rate (%)", f"{placement_rate:.2f}%")
st.divider()
st.header("Job Acceptance Rate (%)")
if st.button("Click to View", key="job_acceptance_rate_btn"):
    job_acceptance_rate = (df["job_role_match"].value_counts().get(1, 0) / len(df)) * 100
    st.metric("Job Acceptance Rate (%)", f"{job_acceptance_rate:.2f}%")
st.divider()
st.header("Average Interview Score")
if st.button("Click to View", key="avg_interview_score_btn"):
    avg_interview_score = (df["technical_score"] + df["aptitude_score"] + df["communication_score"]).mean() / 3
    st.metric("Average Interview Score", f"{avg_interview_score:.2f}")
st.divider()
st.header("Average Skills Match %")
if st.button("Click to View", key="avg_skills_match_btn"):
    avg_skills_match = df["skills_match_percentage"].mean()
    st.metric("Average Skills Match %", f"{avg_skills_match:.2f}%")
st.divider()
st.header("Offer Dropout Rate")
if st.button("Click to View", key="offer_dropout_rate_btn"):
    offer_dropout_rate = (df["status"].value_counts().get(0, 0) / len(df)) * 100
    st.metric("Offer Dropout Rate", f"{offer_dropout_rate:.2f}%")
st.divider()
st.header("High-Risk Candidate Percentage")
if st.button("Click to View", key="high_risk_btn"):
    high_risk = df[
        (df["placement_probability_score"] < 0.4) &
        (df["skills_match_percentage"]     < 50)  &
        (df["technical_score"]             < 50)
    ]
    high_risk_pct = (len(high_risk) / len(df)) * 100
    st.metric("High-Risk Candidate Percentage", f"{high_risk_pct:.2f}%")