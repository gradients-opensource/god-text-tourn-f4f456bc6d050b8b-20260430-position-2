import os
import subprocess
import re
import glob
import shutil
import json

from huggingface_hub import HfApi
from huggingface_hub import login


def patch_model_metadata(output_dir: str, base_model_id: str):
    try:
        adapter_config_path = os.path.join(output_dir, "adapter_config.json")

        if os.path.exists(adapter_config_path):
            with open(adapter_config_path, "r") as f:
                config = json.load(f)

            config["base_model_name_or_path"] = base_model_id

            with open(adapter_config_path, "w") as f:
                json.dump(config, f, indent=2)

            print(f"Updated adapter_config.json with base_model: {base_model_id}", flush=True)
        else:
            print("adapter_config.json not found, skipping patch.", flush=True)

        readme_path = os.path.join(output_dir, "README.md")

        if os.path.exists(readme_path):
            with open(readme_path, "r") as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                if line.strip().startswith("base_model:"):
                    new_lines.append(f"base_model: {base_model_id}\n")
                else:
                    new_lines.append(line)

            with open(readme_path, "w") as f:
                f.writelines(new_lines)

            print(f"Updated README.md with base_model: {base_model_id}", flush=True)
        else:
            print("README.md not found, skipping patch.", flush=True)

    except Exception as e:
        print(f"Error updating metadata: {e}", flush=True)
        pass


def sync_wandb_logs(cache_dir: str):
    try:
        import wandb
    except ImportError:
        print("wandb not installed, skipping log sync.", flush=True)
        return

    sync_root = os.path.join(cache_dir, "wandb")
    run_dirs = glob.glob(os.path.join(sync_root, "offline-run-*"))

    if not run_dirs:
        print("No offline W&B runs found.", flush=True)
        return

    for run_dir in run_dirs:
        run_id = os.path.basename(run_dir).split("-")[-1]
        print(f"Syncing run: {run_dir}", flush=True)

        try:
            proc = subprocess.run(
                ["wandb", "sync", "--include-offline", run_dir],
                check=True,
                capture_output=True,
                text=True
            )
            output = proc.stdout + proc.stderr
            match = re.search(r"https://wandb\.ai/\S+", output)
            run_url = match.group(0) if match else None

            if run_url:
                print(f"Synced W&B Run: {run_url}", flush=True)

            print(f"Synced Run: {run_id}", flush=True)
            shutil.rmtree(run_dir)
            print(f"Deleted synced folder: {run_dir}", flush=True)

        except Exception as e:
            print(f"Failed to sync {run_dir}: {e}", flush=True)


def main():
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    hf_user = os.getenv("HUGGINGFACE_USERNAME")
    wandb_token = os.getenv("WANDB_TOKEN")
    task_id = os.getenv("TASK_ID")
    repo_name = os.getenv("EXPECTED_REPO_NAME")
    local_folder = os.getenv("LOCAL_FOLDER")
    model = os.getenv("MODEL", "")
    repo_subfolder = os.getenv("HF_REPO_SUBFOLDER", None)
    wandb_logs_path = os.getenv("WANDB_LOGS_PATH", None)

    if repo_subfolder:
        repo_subfolder = repo_subfolder.strip("/")

    if not all([hf_token, hf_user, task_id, repo_name, local_folder]):
        raise RuntimeError("Missing one or more required environment variables: HUGGINGFACE_TOKEN, HUGGINGFACE_USERNAME, TASK_ID, EXPECTED_REPO_NAME, LOCAL_FOLDER")

    login(token=hf_token)

    repo_id = f"{hf_user}/{repo_name}"

    if not os.path.isdir(local_folder):
        raise FileNotFoundError(f"Local folder {local_folder} does not exist")

    if model:
        patch_model_metadata(local_folder, model)

    print(f"Creating repo {repo_id}...", flush=True)
    api = HfApi()
    api.create_repo(repo_id=repo_id, token=hf_token, exist_ok=True, private=False)

    print(f"Uploading contents of {local_folder} to {repo_id}", flush=True)
    if repo_subfolder:
        print(f"Uploading into subfolder: {repo_subfolder}", flush=True)

    api.upload_folder(
        repo_id=repo_id,
        folder_path=local_folder,
        path_in_repo=repo_subfolder if repo_subfolder else None,
        commit_message=f"Upload task output {task_id}",
        token=hf_token,
    )

    print(f"Uploaded successfully to https://huggingface.co/{repo_id}", flush=True)

    if wandb_token and wandb_logs_path:
        try:
            import wandb
            wandb.login(key=wandb_token)
            sync_wandb_logs(cache_dir=wandb_logs_path)
        except Exception as e:
            print(f"Failed to sync W&B logs: {e}", flush=True)


if __name__ == "__main__":
    main()
