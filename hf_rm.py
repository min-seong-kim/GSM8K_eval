from huggingface_hub import HfApi

api = HfApi()

repos = [
    "kmseong/Llama-3.2-3B-Instruct-SN-Tune_20251208_225036",
    "kmseong/Llama-3.2-3B-Instruct-RSN-Tune_20251208_235354",
    "kmseong/Llama-3.2-3B-Instruct-SN-Tune_20251212_162302",
    "kmseong/Llama-3.2-3B-Instruct-RSN-Tune_20251212_163935",
    "kmseong/RSN-GSM8K-SFT-Model",
    "kmseong/SN-GSM8K-SFT-Model",
    "kmseong/Llama3.2-3b-instruct-GSM8K-SFT-Model-fullparams",
    "kmseong/Llama-3.2-3B-Instruct-SN-Tune-freeze_20251222_173958",
    "kmseong/Llama-3.2-3B-Instruct-RSN-Tune-freeze_20251222_174218"
]

for repo in repos:
    try:
        api.delete_repo(repo_id=repo, repo_type="model")
        print(f"✅ Deleted: {repo}")
    except Exception as e:
        print(f"❌ Failed to delete {repo}: {e}")
