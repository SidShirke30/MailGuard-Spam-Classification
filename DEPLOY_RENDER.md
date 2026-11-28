# Deploy MailGuard on Render

1. Push this project folder to a GitHub repository.
2. In Render, choose **New +** → **Web Service** and connect the repository.
3. Use these settings:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`
4. Deploy the service.
5. Open the deployed URL and test the analyzer and `/dashboard` route.

## Important dataset note

The app reads `data/messages.csv` at startup. If you want the real UCI dataset in your deployed service, run `python download_dataset.py` locally before pushing the project so the downloaded CSV is included in the repository. Check the dataset's license and attribution requirements before redistributing it. Do not rely on a one-off local download that is not committed to the deployment repository.

The project evaluates models when the app starts, so deployment startup can take longer than a simple static site. For larger datasets, move model training to a separate build/training step and load the saved model at runtime.
