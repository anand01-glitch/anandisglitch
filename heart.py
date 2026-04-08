import pandas as pd
import gradio as gr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. Load Data (Assumes CSV is in the same directory as this script)
try:
    df = pd.read_csv("heart_failure_clinical_records_dataset.csv")
except FileNotFoundError:
    print("Error: 'heart_failure_clinical_records_dataset.csv' not found in the current directory.")
    exit()

# 2. Preprocessing & Clustering
# Define the features used for the model
features = [
    'age', 'anaemia', 'creatinine_phosphokinase', 'diabetes', 
    'ejection_fraction', 'high_blood_pressure', 'platelets', 
    'serum_creatinine', 'serum_sodium', 'sex', 'smoking'
]

x = df[features]

# Scale the data
scaler = StandardScaler()
scaled_features = scaler.fit_transform(x)

# KMeans clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(scaled_features)

# 3. Prediction Function
def predict_cluster(age, anaemia, cpk, diabetes, ef, hbp, platelets, serum_creat, serum_sod, sex, smoking, time, death_event):
    """
    Predicts the cluster for a single input record.
    Note: 'time' and 'death_event' are accepted but not used in the 11-feature model.
    """
    # Prepare input data for scaling (matching the 11 features used in training)
    input_data = pd.DataFrame([[
        age, anaemia, cpk, diabetes, ef, hbp, 
        platelets, serum_creat, serum_sod, sex, smoking
    ]], columns=features)
    
    scaled_input = scaler.transform(input_data)
    cluster = kmeans.predict(scaled_input)[0]

    # Cluster Labeling
    mapping = {0: "Healthy", 1: "Low risk", 2: "High risk"}
    return mapping.get(cluster, "Unidentified")

# 4. Gradio Interface
demo = gr.Interface(
    fn=predict_cluster,
    inputs=[
        gr.Number(label="Age"),
        gr.Slider(0, 1, step=1, label="Anaemia (0 or 1)"),
        gr.Number(label="Creatinine Phosphokinase"),
        gr.Slider(0, 1, step=1, label="Diabetes (0 or 1)"),
        gr.Number(label="Ejection Fraction"),
        gr.Slider(0, 1, step=1, label="High Blood Pressure (0 or 1)"),
        gr.Number(label="Platelets"),
        gr.Number(label="Serum Creatinine"),
        gr.Number(label="Serum Sodium"),
        gr.Slider(0, 1, step=1, label="Sex (0=F, 1=M)"),
        gr.Slider(0, 1, step=1, label="Smoking (0 or 1)"),
        gr.Number(label="Time (Follow-up period)"),
        gr.Number(label="DEATH_EVENT (0 or 1)")
    ],
    outputs=gr.Textbox(label="Predicted Cluster"),
    title="Heart Failure Risk Clustering",
    description="Enter patient clinical records to determine risk group (K-Means Clustering)."
)

if __name__ == "__main__":
    # In VS Code, this will launch a local server
    demo.launch(share=False)