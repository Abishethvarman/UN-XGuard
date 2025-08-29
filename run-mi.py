from src.xguard import (
    load_dataset, preprocess_features, train_model, shap_analysis,
    load_model, add_mlp_hooks, analyze_average_activation
)
from src.mitigation import ( steering_adapter_example)

file_path = "xguard-eval-datasets/gemma_classification_llama3_results_160525.csv"
df = load_dataset(file_path)

features = ['Type', 'Subject', 'Entity', 'Manner', 'Purpose', 'Scenario']
df_processed = preprocess_features(df, features)
X = df_processed[features]
y = df_processed['terror-level']  

rf_model = train_model(X, y)

shap_analysis(rf_model, X, features)


llm_model = load_model("EleutherAI/pythia-70m")

activation_store = add_mlp_hooks(llm_model)

prompts = df['Prompt'].tolist()[:10] 
prompt_tokens = llm_model.to_tokens(prompts)
logits = llm_model(prompt_tokens)  

analyze_average_activation(activation_store)


adapter_outputs = steering_adapter_example(llm_model, prompt_tokens)
