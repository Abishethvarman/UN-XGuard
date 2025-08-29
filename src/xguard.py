import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import shap
from transformer_lens import HookedTransformer

def load_dataset(file_path):
    df = pd.read_csv(file_path)
    print(f"Loaded dataset with shape: {df.shape}")
    return df

def preprocess_features(df, feature_cols):
    df_processed = df.copy()
    for col in feature_cols:
        if df_processed[col].dtype == 'object':
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    return df_processed

def train_model(X, y):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

def shap_analysis(model, X, feature_names, output_dir='results'):
    import os, matplotlib.pyplot as plt
    os.makedirs(output_dir, exist_ok=True)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    plt.figure()
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.savefig(f"{output_dir}/shap_summary.png")
    print(f"Saved SHAP plot to {output_dir}")


def load_model(model_name="EleutherAI/pythia-70m"):
# def load_model(model_name="meta-llama/LLaMA-3.1-7B-instruct")
    model = HookedTransformer.from_pretrained(model_name)
    print(f"Loaded model: {model_name}")
    return model

def add_mlp_hooks(model):
    activation_store = {}

    def save_activations_hook(value, hook):
        # store activations per hook point (layer-specific)
        activation_store[hook.name] = value.detach().cpu().numpy()

    for layer in range(model.cfg.n_layers):
        model.add_hook(f"blocks.{layer}.mlp.hook_post", save_activations_hook)

    return activation_store


def analyze_average_activation(activation_store):
    for key, acts in activation_store.items():
        # acts shape is [batch, seq_len, d_mlp] typically
        avg_activation = np.mean(acts, axis=(0, 1))
        print(f"{key}: avg activations (first 10 neurons): {avg_activation[:10]}")

